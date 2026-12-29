#!/usr/bin/env python3
"""QuantFunc PC Engine installer, resolver, zero-CUDA host guard, and sidecar preload rules
end to end against a FAKE release server.

PC Engine layout (O1 + O6):
  - Consumer 4 SMs ONLY: sm75, sm86, sm89, sm120a (server SMs 80/90/100/103 are refused).
  - Linux & Windows: zero-CUDA host libquantfunc(-12).so / quantfunc(-12).dll + per-SM class folder
    sm{75,86,89,120a}/libquantfunc_kernels(-12).{so,dll} (no cu13/ or cu12/ subdir; Linux pair shares .qf_pair_id).
  - No libquantfunc_attention.so; no libquantfunc_kernels_cuda_sm*.so.
"""
import base64
import contextlib
import errno as _errno
import hashlib
import http.client
import importlib.util
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.response

_PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from _source_map import read_logical_source as _read_logical_source  # noqa: E402
_spec = importlib.util.spec_from_file_location("qfe_install_test", os.path.join(_PLUGIN, "qf_engine.py"))
qfe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qfe)

HOSTS = {13: "libquantfunc.so", 12: "libquantfunc-12.so"}
CONSUMER_SETS = {"sm75": [75], "sm86": [86], "sm89": [89], "sm120a": [120]}
WIN_DLLS = {13: "quantfunc.dll", 12: "quantfunc-12.dll"}
bad = 0


def kernel_for(sm=89, major=13, win=False):
    suffix = "-12" if major == 12 else ""
    ext = "dll" if win else "so"
    return f"libquantfunc_kernels{suffix}.{ext}"


def check(label, ok, detail=""):
    global bad
    print(f"  [{'OK ' if ok else 'FAIL'}] {label}{(' -> ' + str(detail)) if detail else ''}")
    bad += not ok


def sha(b):
    return hashlib.sha256(b).hexdigest()


class _Resp(io.BytesIO):
    def __init__(self, data, final_url):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}
        self._url = final_url

    def geturl(self):
        return self._url


_TEST_REL_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")


class Release:
    """Fake PC Engine release repo serving Ed25519-signed manifests + zero-CUDA host & per-SM kernel plugins."""

    def __init__(self, version="0.0.14", plugin_req="0.0.08", sets=CONSUMER_SETS):
        self.files, self.fetched, self.offline = {}, [], False
        self.version = version
        self.plugin_req = plugin_req
        self.sets = sets
        self.is_win = False
        self.extra_versions = {}
        self.manifest = {"schema": 2, "linux": {}}
        for major in (13, 12):
            h = f"HOST-{version}-cu{major}".encode()
            self.files[f"{version}/linux/{HOSTS[major]}"] = h
            for gset in (sets or CONSUMER_SETS):
                kname = kernel_for(None, major)
                k = f"KERNEL-{version}-{gset}-cu{major}".encode()
                self.files[f"{version}/linux/{gset}/{kname}"] = k
        self.publish()

    def _build_signed_doc(self, ver, plugin_req):
        plat_key = "win32" if self.is_win else "linux"
        plat_subdir = "windows" if self.is_win else "linux"
        hosts_map = WIN_DLLS if self.is_win else HOSTS
        sets_map = self.sets or CONSUMER_SETS
        majors = {}
        for major in (13, 12):
            hname = hosts_map[major]
            hrel = f"{ver}/{plat_subdir}/{hname}"
            hdata = self.files.get(hrel, b"placeholder-host")
            kname = kernel_for(None, major, win=self.is_win)
            kernels = {}
            for gset in sets_map:
                krel = f"{ver}/{plat_subdir}/{gset}/{kname}"
                kdata = self.files.get(krel)
                if kdata is not None:
                    kernels[gset] = {
                        "filename": kname,
                        "asset_name": f"quantfunc-{ver}-{plat_key}-{gset}-cu{major}-{kname}",
                        "rel_path": krel,
                        "sha256": self.manifest.get(plat_key, {}).get(f"{gset}/{kname}", sha(kdata)),
                        "size_bytes": len(kdata),
                    }
            if not kernels:
                krel = f"{ver}/{plat_subdir}/sm89/{kname}"
                kernels["sm89"] = {
                    "filename": kname,
                    "asset_name": f"quantfunc-{ver}-{plat_key}-sm89-cu{major}-{kname}",
                    "rel_path": krel,
                    "sha256": sha(b"placeholder-kernel"),
                    "size_bytes": 18,
                }
            majors[str(major)] = {
                "host": {
                    "filename": hname,
                    "asset_name": f"quantfunc-{ver}-{plat_key}-cu{major}-{hname}",
                    "rel_path": hrel,
                    "sha256": self.manifest.get(plat_key, {}).get(hname, sha(hdata)),
                    "size_bytes": len(hdata),
                },
                "kernels": kernels,
            }
        r2_b = (getattr(self, "base_url", None) or qfe._ENGINE_SOURCES["r2"]).rstrip("/")
        other_key = "linux" if self.is_win else "win32"
        other_subdir = "linux" if self.is_win else "windows"
        other_hosts = HOSTS if self.is_win else WIN_DLLS
        other_majors = {}
        for major in (13, 12):
            oh = other_hosts[major]
            ok_name = kernel_for(None, major, win=not self.is_win)
            other_majors[str(major)] = {
                "host": {
                    "filename": oh,
                    "asset_name": f"quantfunc-{ver}-{other_key}-cu{major}-{oh}",
                    "rel_path": f"{ver}/{other_subdir}/{oh}",
                    "sha256": sha(b"placeholder-host"),
                    "size_bytes": 16,
                },
                "kernels": {
                    gset: {
                        "filename": ok_name,
                        "asset_name": f"quantfunc-{ver}-{other_key}-{gset}-cu{major}-{ok_name}",
                        "rel_path": f"{ver}/{other_subdir}/{gset}/{ok_name}",
                        "sha256": sha(b"placeholder-kernel"),
                        "size_bytes": 18,
                    }
                    for gset in sets_map
                },
            }
        return {
            "schema": 2,
            "status": "RELEASED",
            "engine_version": ver,
            "min_comfy_version": plugin_req,
            "min_sdk_version": "0.0.08",
            "release_tag": f"engine-{ver}",
            "release_notes_url": f"{r2_b}/{ver}/RELEASE_NOTES.md",
            "sets": {k: list(v) for k, v in sets_map.items()},
            "sources": {"r2_base": r2_b, "cn_base": None, "mirror_order": {"global": ["r2"], "cn": ["cn", "r2"]}},
            "windows_authenticode": {
                "required": False,
                "subject_org": "MYNDEER LLC",
                "require_chain": True,
                "require_timestamp": True,
            },
            "platforms": {plat_key: {"cuda_majors": majors}, other_key: {"cuda_majors": other_majors}},
        }

    def publish(self):
        if "_TEST_ED25519_SIGN" not in globals():
            return
        doc = self._build_signed_doc(self.version, self.plugin_req)
        env_bytes = _make_signed_envelope(doc, _TEST_REL_SEED)
        self.files["latest_manifest.json"] = env_bytes
        self.files[f"{self.version}/signed_manifest.json"] = env_bytes
        for extra_ver, extra_req in self.extra_versions.items():
            edoc = self._build_signed_doc(extra_ver, extra_req)
            self.files[f"{extra_ver}/signed_manifest.json"] = _make_signed_envelope(edoc, _TEST_REL_SEED)

    def open(self, url):
        if self.offline:
            raise OSError("network is unreachable")
        prefixes = [qfe._ENGINE_BASE_URL] + list(qfe._ENGINE_SOURCES.values())
        custom_base = getattr(self, "base_url", None)
        if custom_base:
            prefixes.insert(0, custom_base.rstrip("/"))
        rel = None
        for pfx in prefixes:
            if url.startswith(pfx + "/"):
                rel = url[len(pfx) + 1:]
                break
        assert rel is not None, url
        self.fetched.append(rel)
        if rel not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Resp(self.files[rel], "https://cdn.example/" + rel)


class WinRelease(Release):
    """Windows consumer zero-CUDA host DLL + per-SM kernel DLL release layout."""

    def __init__(self, version="0.0.14", plugin_req="0.0.08"):
        self.files, self.fetched, self.offline, self.version = {}, [], False, version
        self.plugin_req = plugin_req
        self.sets = CONSUMER_SETS
        self.is_win = True
        self.extra_versions = {}
        self.manifest = {"schema": 2, "win32": {}}
        self.add(version, plugin_req)

    def add(self, version, plugin_req="0.0.08", tamper=None):
        self.version = version
        self.plugin_req = plugin_req
        body = {}
        for major, dll in WIN_DLLS.items():
            hdata = f"WINHOST-{version}-cu{major}".encode()
            self.files[f"{version}/windows/{dll}"] = hdata
            body[dll] = sha(b"tampered" if tamper == dll else hdata)
            for gset in CONSUMER_SETS:
                kname = kernel_for(None, major, win=True)
                kdata = f"WINKERNEL-{version}-{gset}-cu{major}".encode()
                self.files[f"{version}/windows/{gset}/{kname}"] = kdata
                body[f"{gset}/{kname}"] = sha(
                    b"tampered" if tamper == f"{gset}/{kname}" else kdata)
        self.manifest["win32"] = body
        self.publish()


class _FakeMsvcrt(types.ModuleType):
    LK_UNLCK, LK_LOCK, LK_NBLCK = 0, 1, 2

    def __init__(self):
        super().__init__("msvcrt")
        self.calls, self.fail = [], []

    def locking(self, fd, mode, nbytes):
        self.calls.append(({self.LK_UNLCK: "unlock", self.LK_NBLCK: "nblck"}.get(mode, "lock"), nbytes))
        if mode != self.LK_UNLCK and self.fail:
            code = self.fail.pop(0) if mode == self.LK_NBLCK else (
                self.fail.pop(0), getattr(_errno, "EDEADLOCK", _errno.EDEADLK))[1]
            raise OSError(code, os.strerror(code))


@contextlib.contextmanager
def windows():
    saved = qfe._BIN_SUBDIR, qfe._LIB_BASENAME, sys.modules.get("msvcrt")
    fake = _FakeMsvcrt()
    qfe._BIN_SUBDIR, qfe._LIB_BASENAME, sys.modules["msvcrt"] = "windows", "quantfunc.dll", fake
    try:
        yield fake
    finally:
        qfe._BIN_SUBDIR, qfe._LIB_BASENAME = saved[0], saved[1]
        if saved[2] is None:
            sys.modules.pop("msvcrt", None)
        else:
            sys.modules["msvcrt"] = saved[2]


def fake_needed(path):
    """PC Engine O1: host has ZERO CUDA DT_NEEDED; per-SM kernel plugin links CUDA."""
    try:
        data = open(path, "rb").read()
    except OSError:
        return []
    if data.startswith(b"HOST-"):
        return ["libstdc++.so.6", "libpthread.so.0"]
    for major in (13, 12):
        if data.startswith(b"KERNEL-") and data.endswith(f"-cu{major}".encode()):
            return [f"libcudart.so.{major}", f"libcublas.so.{major}"]
    return []


def fake_pair_id(path):
    try:
        parts = open(path, "rb").read().decode().split("-")
    except (OSError, UnicodeDecodeError):
        return None
    return sha(f"{parts[1]}-{parts[-1]}".encode())[:32] if parts[0] in ("HOST", "KERNEL") and len(parts) > 2 else None


def mk_elf(sections):
    names = list(sections) + [".shstrtab"]
    shstr = b"\0" + b"".join(n.encode() + b"\0" for n in names)
    body, offs, name_at, at = b"", {}, {}, 1
    for n in names:
        name_at[n], at = at, at + len(n) + 1
        offs[n] = 64 + len(body)
        body += sections[n] if n in sections else shstr
    head = bytearray(64)
    head[0:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<Q", head, 0x28, 64 + len(body))
    struct.pack_into("<HHH", head, 0x3a, 64, len(names) + 1, len(names))
    shdrs = bytes(64)
    for n in names:
        sh = bytearray(64)
        struct.pack_into("<II", sh, 0, name_at[n], 3 if n == ".shstrtab" else 1)
        struct.pack_into("<QQ", sh, 0x18, offs[n], len(sections[n]) if n in sections else len(shstr))
        shdrs += bytes(sh)
    return bytes(head) + body + shdrs


_ORIG_PE_PAIR_ID = qfe.pe_pair_id


def fake_win_pair_id(path):
    real_pid = _ORIG_PE_PAIR_ID(path)
    if real_pid is not None:
        return real_pid
    try:
        raw = open(path, "rb").read().decode()
    except (OSError, UnicodeDecodeError):
        return None
    parts = raw.split("-")
    if parts[0] in ("WINHOST", "WINKERNEL") and len(parts) > 2:
        return sha(f"{parts[1]}-{parts[-1]}".encode())[:64]
    if len(parts) >= 3 and parts[0] == "MZ" and parts[1] in ("HOST", "KERN"):
        return sha(f"MZ-{'-'.join(parts[2:])}".encode())[:64]
    return None


_STUBBED = ("_engine_http_open", "_torch_cuda_major", "_driver_cuda_major", "_gpu_sm", "_engine_bin_dir",
            "_elf_needed", "_elf_pair_id", "pe_pair_id", "install_engine", "_ENGINE_DEVICE", "_MANIFEST_VERIFY_PUBKEYS",
            "_load_bundled_manifest_info")


class Env:
    """Isolated temp bin/ inside a dedicated sandbox parent + stubbed hardware/network."""

    def __init__(self, release, torch_major=13, driver_major=13, sm=89, plugin_version="0.0.08", machine="x86_64"):
        self.release = release
        self.parent = tempfile.mkdtemp(prefix="qf_engine_install_root_")
        self.dir = os.path.join(self.parent, "bin")
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "version.json"), "w", encoding="utf-8") as f:
            json.dump({"comfy": plugin_version}, f)
        self._saved = {n: (dict(getattr(qfe, n)) if n == "_MANIFEST_VERIFY_PUBKEYS" else getattr(qfe, n)) for n in _STUBBED}
        self._machine = qfe.platform.machine
        self._override = os.environ.pop(qfe._ENV_SO_OVERRIDE, None)
        self._auto_update = os.environ.pop(qfe._ENV_AUTO_UPDATE, None)
        self._env_base_url = os.environ.pop(qfe._ENV_ENGINE_BASE_URL, None)
        self._env_allow_priv = os.environ.pop(qfe._ENV_ALLOW_PRIVATE_MIRROR, None)
        self._env_mirror = os.environ.pop(qfe._ENV_ENGINE_MIRROR, None)
        self._env_offline_mf = os.environ.pop(qfe._ENV_OFFLINE_MANIFEST, None)
        qfe._engine_http_open = release.open
        qfe._torch_cuda_major = lambda: torch_major
        qfe._driver_cuda_major = lambda: driver_major
        qfe._gpu_sm = (lambda device_idx=0: sm[int(device_idx)]) if isinstance(sm, dict) else (lambda device_idx=0: sm)
        qfe._engine_bin_dir = lambda: self.dir
        qfe._elf_needed = fake_needed
        qfe._elf_pair_id = fake_pair_id
        qfe.pe_pair_id = fake_win_pair_id
        qfe.platform.machine = lambda: machine
        qfe._ENGINE_DEVICE = 0
        if "latest_manifest.json" not in release.files and hasattr(release, "publish"):
            release.publish()
        qfe._MANIFEST_VERIFY_PUBKEYS = {
            "qf-manifest-ed25519-2026-v1": _TEST_ED25519_PUB(_TEST_REL_SEED).hex()
        }
        qfe._load_bundled_manifest_info = lambda: (
            {"status": "PENDING_STAGE1_RELEASE", "engine_version": "0.0.08"},
            False,
            None,
        )
        qfe._engine_status("idle")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for n, v in self._saved.items():
            setattr(qfe, n, v)
        qfe.platform.machine = self._machine
        for key, prev in (
            (qfe._ENV_SO_OVERRIDE, self._override),
            (qfe._ENV_AUTO_UPDATE, self._auto_update),
            (qfe._ENV_ENGINE_BASE_URL, self._env_base_url),
            (qfe._ENV_ALLOW_PRIVATE_MIRROR, self._env_allow_priv),
            (qfe._ENV_ENGINE_MIRROR, self._env_mirror),
            (qfe._ENV_OFFLINE_MANIFEST, self._env_offline_mf),
        ):
            os.environ.pop(key, None)
            if prev is not None:
                os.environ[key] = prev
        shutil.rmtree(self.parent, ignore_errors=True)

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def read(self, *parts):
        p = self.path(*parts)
        return open(p, "rb").read() if os.path.isfile(p) else None

    def marker(self, gset="sm89", major=13):
        raw = self.read(f".engine-{gset}-cu{major}.json")
        return json.loads(raw) if raw is not None else None

    def pairs(self):
        return sorted(d for d in os.listdir(self.dir) if qfe._ENGINE_PAIR_RE.fullmatch(d))

    def leftovers(self):
        return sorted(os.path.join(r, f) for r, _, fs in os.walk(self.dir) for f in fs if ".part" in f)


def _build_static_manifest(
    version="0.0.28",
    *,
    r2_base=None,
    cn_base=None,
    linux_host_bytes=None,
    linux_kernel_bytes=None,
    win_host_bytes=None,
    win_kernel_bytes=None,
    linux_host_sha=None,
    linux_kernel_sha=None,
    win_host_sha=None,
    win_kernel_sha=None,
    tamper_sha=None,
    min_comfy="0.0.22",
    min_sdk="0.1.9",
    status="RELEASED",
    release_notes_url=None,
):
    lh = linux_host_bytes if linux_host_bytes is not None else f"HOST-{version}-cu13".encode()
    lk = linux_kernel_bytes if linux_kernel_bytes is not None else f"KERNEL-{version}-sm89-cu13".encode()
    wh = win_host_bytes if win_host_bytes is not None else f"WINHOST-{version}-cu13".encode()
    wk = win_kernel_bytes if win_kernel_bytes is not None else f"WINKERNEL-{version}-sm89-cu13".encode()
    l_hname = HOSTS[13]
    l_kname = kernel_for(89, 13)
    w_hname = WIN_DLLS[13]
    w_kname = kernel_for(89, 13, win=True)
    payloads = {
        "linux_host": lh,
        "linux_kernel": lk,
        "win_host": wh,
        "win_kernel": wk,
    }
    lh_sha = linux_host_sha or sha(b"tamper-lh" if tamper_sha == "linux_host" else lh)
    lk_sha = linux_kernel_sha or sha(b"tamper-lk" if tamper_sha == "linux_kernel" else lk)
    wh_sha = win_host_sha or sha(b"tamper-wh" if tamper_sha == "win_host" else wh)
    wk_sha = win_kernel_sha or sha(b"tamper-wk" if tamper_sha == "win_kernel" else wk)
    r2_b = (r2_base or qfe._ENGINE_SOURCES["r2"]).rstrip("/")
    cn_b = cn_base.rstrip("/") if isinstance(cn_base, str) and cn_base.strip() else None
    tag = f"engine-{version}"
    rel_notes = release_notes_url if release_notes_url is not None else f"{r2_b}/{version}/RELEASE_NOTES.md"
    manifest = {
        "schema": 2,
        "status": status,
        "engine_version": version,
        "min_comfy_version": min_comfy,
        "min_sdk_version": min_sdk,
        "release_tag": tag,
        "release_notes_url": rel_notes,
        "sets": {"sm89": [89]},
        "sources": {
            "r2_base": r2_b,
            "cn_base": cn_b,
            "mirror_order": {
                "global": ["r2"],
                "cn": ["cn", "r2"],
            },
        },
        "windows_authenticode": {
            "required": True,
            "subject_org": "MYNDEER LLC",
            "require_chain": True,
            "require_timestamp": True,
        },
        "platforms": {
            "linux": {
                "cuda_majors": {
                    "13": {
                        "host": {
                            "filename": l_hname,
                            "asset_name": f"quantfunc-{version}-linux-cu13-{l_hname}",
                            "rel_path": f"{version}/linux/{l_hname}",
                            "sha256": lh_sha,
                            "size_bytes": len(lh),
                        },
                        "kernels": {
                            "sm89": {
                                "filename": l_kname,
                                "asset_name": f"quantfunc-{version}-linux-sm89-cu13-{l_kname}",
                                "rel_path": f"{version}/linux/sm89/{l_kname}",
                                "sha256": lk_sha,
                                "size_bytes": len(lk),
                            }
                        },
                    }
                }
            },
            "win32": {
                "cuda_majors": {
                    "13": {
                        "host": {
                            "filename": w_hname,
                            "asset_name": f"quantfunc-{version}-win32-cu13-{w_hname}",
                            "rel_path": f"{version}/windows/{w_hname}",
                            "sha256": wh_sha,
                            "size_bytes": len(wh),
                        },
                        "kernels": {
                            "sm89": {
                                "filename": w_kname,
                                "asset_name": f"quantfunc-{version}-win32-sm89-cu13-{w_kname}",
                                "rel_path": f"{version}/windows/sm89/{w_kname}",
                                "sha256": wk_sha,
                                "size_bytes": len(wk),
                            }
                        },
                    }
                }
            },
        },
    }
    url_map = {}
    for plat_k in ("linux", "win32"):
        cm = manifest["platforms"][plat_k]["cuda_majors"]["13"]
        h_e = cm["host"]
        k_e = cm["kernels"]["sm89"]
        h_bytes = payloads[f"{'win' if plat_k == 'win32' else 'linux'}_host"]
        k_bytes = payloads[f"{'win' if plat_k == 'win32' else 'linux'}_kernel"]
        for e, data in ((h_e, h_bytes), (k_e, k_bytes)):
            url_map[f"{r2_b}/{e['rel_path']}"] = data
            if cn_b is not None:
                url_map[f"{cn_b}/{e['rel_path']}"] = data
    return manifest, url_map, payloads


def _test_ed25519_ops():
    """Pure-stdlib RFC 8032 Ed25519 test signer helpers (test-only; never in production client)."""
    p = (1 << 255) - 19
    order_l = (1 << 252) + 27742317777372353535851937790883648493
    d = (-121665 * pow(121666, -1, p)) % p
    by = (4 * pow(5, -1, p)) % p
    b_pt = qfe._ed25519_decode_point(by.to_bytes(32, "little"))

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

    def _encode_pt(pt):
        zinv = pow(pt[2], -1, p)
        x = (pt[0] * zinv) % p
        y = (pt[1] * zinv) % p
        return (y | ((x & 1) << 255)).to_bytes(32, "little")

    def _clamp(h32):
        a = int.from_bytes(h32, "little")
        a &= (1 << 254) - 8
        a |= 1 << 254
        return a

    def pubkey_from_seed(seed):
        a = _clamp(hashlib.sha512(seed).digest()[:32])
        return _encode_pt(_pt_mul(b_pt, a))

    def sign(seed, msg):
        h = hashlib.sha512(seed).digest()
        a = _clamp(h[:32])
        prefix = h[32:]
        pub = _encode_pt(_pt_mul(b_pt, a))
        r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % order_l
        r_b = _encode_pt(_pt_mul(b_pt, r))
        k = int.from_bytes(hashlib.sha512(r_b + pub + msg).digest(), "little") % order_l
        s = (r + k * a) % order_l
        return r_b + s.to_bytes(32, "little")

    return pubkey_from_seed, sign, p, order_l


_TEST_ED25519_PUB, _TEST_ED25519_SIGN, _ED_P, _ED_L = _test_ed25519_ops()


def _make_signed_envelope(manifest_doc, seed, *, key_id="qf-manifest-ed25519-2026-v1", signed_at="2026-04-20T12:00:00Z"):
    raw_manifest = json.dumps(manifest_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = _TEST_ED25519_SIGN(seed, qfe._MANIFEST_SIGNING_DOMAIN + raw_manifest)
    env = {
        "schema": 1,
        "alg": "ed25519",
        "domain": "QF-ENGINE-MANIFEST-V2",
        "key_id": key_id,
        "signed_at_utc": signed_at,
        "manifest_sha256": sha(raw_manifest),
        "sig_hex": sig.hex(),
        "manifest_b64": base64.b64encode(raw_manifest).decode("ascii"),
    }
    return json.dumps(env).encode("utf-8")


class _RangeResp:
    """Configurable HTTP response double supporting 200/206, ETags, Content-Range, early EOF & mid-stream faults."""

    def __init__(self, data, url, *, status=200, headers=None, raise_after=None, raise_exc=None):
        self._buf = io.BytesIO(data)
        self._url = url
        self.status = status
        self.headers = dict(headers) if headers is not None else {"Content-Length": str(len(data))}
        self._raise_after = raise_after
        self._raise_exc = raise_exc
        self._served = 0

    def getcode(self):
        return self.status

    def geturl(self):
        return self._url

    def read(self, n=-1):
        if self._raise_after is not None and self._served >= self._raise_after:
            exc = self._raise_exc or http.client.IncompleteRead(b"", 1)
            self._raise_after = None
            raise exc
        if self._raise_after is not None:
            rem = self._raise_after - self._served
            take = rem if (n is None or n < 0) else min(n, rem)
            chunk = self._buf.read(take)
            self._served += len(chunk)
            return chunk
        chunk = self._buf.read(n)
        self._served += len(chunk)
        return chunk

    def close(self):
        self._buf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _test_r2_ed25519_and_rotation():
    """§4 #11: RFC 8032 §7.1 official vectors + 5 malleability/torsion rejections + dual key_id rotation + pinned prod key."""
    expected_prod_pub = "2fe961c957bfbedb431f111b20c706d1156db7d95a0606e7b9cebafc4f7ea42b"
    prod_key_ok = (
        qfe._MANIFEST_VERIFY_PUBKEYS.get("qf-manifest-ed25519-2026-v1") == expected_prod_pub
        and qfe._active_manifest_verify_pubkeys() == {"qf-manifest-ed25519-2026-v1": expected_prod_pub}
    )
    vectors = (
        (
            bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
            bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
            b"",
            bytes.fromhex(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
            ),
        ),
        (
            bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
            bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
            bytes.fromhex("72"),
            bytes.fromhex(
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
            ),
        ),
        (
            bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
            bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
            bytes.fromhex("af82"),
            bytes.fromhex(
                "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
            ),
        ),
    )
    vec_ok = True
    for seed, exp_pub, msg, exp_sig in vectors:
        got_pub = _TEST_ED25519_PUB(seed)
        got_sig = _TEST_ED25519_SIGN(seed, msg)
        if got_pub != exp_pub or got_sig != exp_sig or not qfe._ed25519_verify(exp_pub, msg, exp_sig):
            vec_ok = False
        if qfe._ed25519_verify(exp_pub, msg + b"\x00", exp_sig):
            vec_ok = False

    seed1, pub1, msg1, sig1 = vectors[0]
    s_val = int.from_bytes(sig1[32:], "little")
    bad_s_sig = sig1[:32] + (s_val + _ED_L).to_bytes(32, "little")
    noncanon_y_p = _ED_P.to_bytes(32, "little")
    noncanon_zero_sign = (1 | (1 << 255)).to_bytes(32, "little")
    i_root = pow(2, (_ED_P - 1) // 4, _ED_P)
    torsion_pts = (
        (1).to_bytes(32, "little"),  # order-1 identity (0, 1)
        (_ED_P - 1).to_bytes(32, "little"),  # order-2 (0, p - 1)
        (0 | ((i_root & 1) << 255)).to_bytes(32, "little"),  # order-4 (I, 0)
    )
    zero_s = (0).to_bytes(32, "little")
    boundary_ok = (
        not qfe._ed25519_verify(pub1, msg1, bad_s_sig)
        and not qfe._ed25519_verify(noncanon_y_p, msg1, sig1)
        and not qfe._ed25519_verify(pub1, msg1, noncanon_y_p + sig1[32:])
        and not qfe._ed25519_verify(noncanon_zero_sign, msg1, sig1)
        and not qfe._ed25519_verify(pub1, msg1, noncanon_zero_sign + sig1[32:])
        and all(not qfe._ed25519_verify(tp, b"forge", torsion_pts[0] + zero_s) for tp in torsion_pts)
        and all(not qfe._ed25519_verify(pub1, b"forge", tp + zero_s) for tp in torsion_pts)
    )

    # Dual key_id rotation
    seed2 = vectors[1][0]
    pub2 = vectors[1][1]
    mf28, _, _ = _build_static_manifest("0.0.28")
    env_k1 = _make_signed_envelope(mf28, seed1, key_id="qf-manifest-ed25519-2026-v1")
    env_k2 = _make_signed_envelope(mf28, seed2, key_id="qf-manifest-ed25519-2026-v2")
    env_wrong_kid = _make_signed_envelope(mf28, seed2, key_id="qf-manifest-ed25519-2026-v1")
    rot_keys = {
        "qf-manifest-ed25519-2026-v1": pub1.hex(),
        "qf-manifest-ed25519-2026-v2": pub2.hex(),
    }
    doc1 = qfe.verify_signed_manifest_envelope(env_k1, pubkeys=rot_keys)
    doc2 = qfe.verify_signed_manifest_envelope(env_k2, pubkeys=rot_keys)
    wrong_kid_rejected = False
    try:
        qfe.verify_signed_manifest_envelope(env_wrong_kid, pubkeys=rot_keys)
    except RuntimeError:
        wrong_kid_rejected = True
    check("R2-#11 RFC 8032 vectors, 5 malleability/torsion rejections, dual key_id rotation & pinned prod pubkey",
          prod_key_ok and vec_ok and boundary_ok and doc1["engine_version"] == "0.0.28" and doc2["engine_version"] == "0.0.28" and wrong_kid_rejected,
          (prod_key_ok, vec_ok, boundary_ok, wrong_kid_rejected))


def _test_r2_state3_and_version_rollback():
    """§4 #12: State 3 single-GET hot update + explicit --version R2 signed_manifest rollback + substitution attack refusal."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    mf28, urls28, _ = _build_static_manifest("0.0.28")
    mf29, urls29, _ = _build_static_manifest("0.0.29")
    mf27, _, _ = _build_static_manifest("0.0.27")
    env28 = _make_signed_envelope(mf28, seed)
    env29 = _make_signed_envelope(mf29, seed)
    env27 = _make_signed_envelope(mf27, seed)
    r2_base = qfe._ENGINE_SOURCES["r2"]

    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22") as env:
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        server = {
            **urls28,
            **urls29,
            f"{r2_base}/latest_manifest.json": env29,
            f"{r2_base}/0.0.28/signed_manifest.json": env28,
        }
        hits = []

        def _open(url):
            hits.append(url)
            if url not in server:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return _Resp(server[url], url)

        qfe._engine_http_open = _open
        chk = qfe.check_engine_update(0)
        chk_single_get = (
            hits == [f"{r2_base}/latest_manifest.json"]
            and chk["status"] == "update_available"
            and chk["latest_version"] == "0.0.29"
            and chk["manifest_source"] == "remote:r2"
            and chk["release_notes_url"] == f"{r2_base}/0.0.29/RELEASE_NOTES.md"
        )
        m29 = qfe.install_engine(0)
        up_ok = (m29 is not None and m29["version"] == "0.0.29" and env.marker()["version"] == "0.0.29")

        # Explicit --version 0.0.28 rollback via signed_manifest.json
        hits.clear()
        m28 = qfe.install_engine(0, version="0.0.28")
        rb_ok = (
            f"{r2_base}/0.0.28/signed_manifest.json" in hits
            and m28 is not None and m28["version"] == "0.0.28"
            and env.marker()["version"] == "0.0.28"
        )

        # Substitution attack: 0.0.28/signed_manifest.json carries validly signed 0.0.27 envelope -> fail-closed
        server[f"{r2_base}/0.0.28/signed_manifest.json"] = env27
        sub_rejected = False
        try:
            qfe.install_engine(0, version="0.0.28")
        except RuntimeError as exc:
            sub_rejected = "mismatch" in str(exc).lower() or "substitution" in str(exc).lower()
        check("R2-#12 State 3 single-GET hot update, --version R2 signed_manifest rollback & substitution refusal",
              chk_single_get and up_ok and rb_ok and sub_rejected,
              (chk_single_get, up_ok, rb_ok, sub_rejected))


def _test_r2_sources_cn_hotswitch_and_base_url():
    """§4 #13: Non-empty _ENGINE_SOURCES, deferred --source cn hotswitch/refusals, --mirror auto/QF_ENGINE_MIRROR, retired sources & --base-url R2 mirror."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    r2_base = qfe._ENGINE_SOURCES["r2"]
    cn_base = "https://cn-edge.example/engine"

    sources_clean = (
        qfe._ENGINE_SOURCES == {"r2": "https://releases.quantfunc.com/engine"}
        and all(isinstance(v, str) and v for v in qfe._ENGINE_SOURCES.values())
    )

    # Retired sources fail closed with R2 migration message
    retired_ok = True
    for bad_s in ("github", "modelscope", "GITHUB"):
        try:
            qfe._resolve_engine_sources(source=bad_s)
            retired_ok = False
        except ValueError as exc:
            if "releases.quantfunc.com" not in str(exc):
                retired_ok = False

    # Symmetric _normalize_mirror with QF_ENGINE_MIRROR
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        os.environ[qfe._ENV_ENGINE_MIRROR] = "cn"
        mir_ok = (
            qfe._normalize_mirror(None) == "cn"
            and qfe._normalize_mirror("auto") == "cn"
            and qfe._normalize_mirror("global") == "global"
        )
        os.environ.pop(qfe._ENV_ENGINE_MIRROR, None)
        mir_ok = mir_ok and qfe._normalize_mirror("auto") == "global" and qfe._normalize_mirror(None) == "global"

    # Zero-release deferred --source cn hotswitch vs cn_base=None refusal vs auto+mirror=cn smooth R2 fallback
    mf_cn, urls_cn, _ = _build_static_manifest("0.0.28", cn_base=cn_base)
    mf_nocn, urls_nocn, _ = _build_static_manifest("0.0.28", cn_base=None)
    env_cn = _make_signed_envelope(mf_cn, seed)
    env_nocn = _make_signed_envelope(mf_nocn, seed)

    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        # Bypass #5 (empty pubkeys + PENDING_STAGE1_RELEASE) -> --source cn raises ValueError with 0 HTTP calls
        qfe._MANIFEST_VERIFY_PUBKEYS = {}
        hits_bp5 = []
        qfe._engine_http_open = lambda u: (hits_bp5.append(u), _Resp(b"{}", u))[1]
        cn_bp5_refused = False
        try:
            qfe.install_engine(0, source="cn")
        except ValueError:
            cn_bp5_refused = not hits_bp5

        # Active pubkeys + remote cn_base populated -> --source cn routes downloads strictly to cn_base
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        server_cn = {**urls_cn, f"{r2_base}/latest_manifest.json": env_cn}
        hits_cn = []
        qfe._engine_http_open = lambda u: (hits_cn.append(u), _Resp(server_cn[u], u))[1]
        chk_cn = qfe.check_engine_update(0, source="cn")
        qfe.install_engine(0, source="cn")
        cn_bin_urls = [u for u in hits_cn if u.endswith(".so")]
        hotswitch_ok = (
            chk_cn["manifest_source"] == "remote:cn"
            and chk_cn["source"] == "cn"
            and len(cn_bin_urls) == 2
            and all(u.startswith(cn_base + "/") for u in cn_bin_urls)
        )

        # Active pubkeys + remote cn_base=None -> --source cn raises ValueError; --source auto --mirror cn succeeds via R2
        server_nocn = {**urls_nocn, f"{r2_base}/latest_manifest.json": env_nocn}
        hits_nocn = []
        qfe._engine_http_open = lambda u: (hits_nocn.append(u), _Resp(server_nocn[u], u))[1]
        cn_null_refused = False
        try:
            qfe.check_engine_update(0, source="cn")
        except ValueError:
            cn_null_refused = True
        auto_cn_ok = qfe.check_engine_update(0, source="auto", mirror="cn")["source"] == "r2"

    # Enterprise --base-url R2 mirror (intranet isolation, tamper zero fallback, 404 legacy fallback)
    corp_base = "https://10.0.0.50/corp-engine"
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        corp_urls = {
            f"{corp_base}/latest_manifest.json": env_nocn,
            f"{corp_base}/0.0.28/linux/{HOSTS[13]}": urls_nocn[f"{r2_base}/0.0.28/linux/{HOSTS[13]}"],
            f"{corp_base}/0.0.28/linux/sm89/{kernel_for(89, 13)}": urls_nocn[f"{r2_base}/0.0.28/linux/sm89/{kernel_for(89, 13)}"],
        }
        corp_hits = []

        def _corp_open(url):
            corp_hits.append(url)
            if url not in corp_urls:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return _Resp(corp_urls[url], url)

        qfe._engine_http_open = _corp_open
        chk_corp = qfe.check_engine_update(0, base_url=corp_base, allow_private_mirror=True)
        qfe.install_engine(0, base_url=corp_base, allow_private_mirror=True)
        corp_isolated = (
            chk_corp["manifest_source"] == "remote:custom"
            and all(u.startswith(corp_base + "/") for u in corp_hits)
            and not any("releases.quantfunc.com" in u for u in corp_hits)
        )

        # Tampered envelope on --base-url fails closed with 0 version.json fallback
        tampered_env = json.loads(env_nocn.decode("utf-8"))
        tampered_env["sig_hex"] = "00" * 64
        corp_urls[f"{corp_base}/latest_manifest.json"] = json.dumps(tampered_env).encode("utf-8")
        corp_hits.clear()
        corp_tamper_closed = False
        try:
            qfe.install_engine(0, base_url=corp_base, allow_private_mirror=True, force=True)
        except RuntimeError:
            corp_tamper_closed = not any("version.json" in u for u in corp_hits)

        # 404 on <corp_base>/latest_manifest.json with non-finalized bundled fails closed (zero version.json)
        del corp_urls[f"{corp_base}/latest_manifest.json"]
        corp_hits.clear()
        corp_leg_ok = False
        try:
            qfe.check_engine_update(0, base_url=corp_base, allow_private_mirror=True)
        except RuntimeError as exc:
            corp_leg_ok = ("retired" in str(exc).lower() and corp_hits == [f"{corp_base}/latest_manifest.json"])

    check("R2-#13 _ENGINE_SOURCES non-empty, --source cn hotswitch/refusals, --mirror auto/env, retired sources & --base-url R2 mirror",
          sources_clean and retired_ok and mir_ok and cn_bp5_refused and hotswitch_ok and cn_null_refused
          and auto_cn_ok and corp_isolated and corp_tamper_closed and corp_leg_ok,
          (sources_clean, retired_ok, mir_ok, cn_bp5_refused, hotswitch_ok, cn_null_refused, auto_cn_ok, corp_isolated, corp_tamper_closed, corp_leg_ok))


def _test_r2_state1_state2_and_bypasses():
    """§4 #14: State 1/2, all bypasses, and strict zero-network QF_ENGINE_OFFLINE_MANIFEST=1 air-gap."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    mf28, _, _ = _build_static_manifest("0.0.28")

    # State 1: PENDING_STAGE1_RELEASE + 404 remote -> fails closed (legacy endpoint retired, zero version.json)
    rel14 = Release("0.0.14")
    with Env(rel14, sm=89, plugin_version="0.0.22"):
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        qfe._engine_http_open = lambda u: (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "Not Found", {}, None))
        s1_ok = False
        try:
            qfe.check_engine_update(0)
        except RuntimeError as exc:
            s1_ok = "retired" in str(exc).lower()

    # State 2: Finalized bundled manifest + 404 remote -> bundled (also verify real on-disk finalized manifest)
    saved_bundled = qfe._load_bundled_manifest_info
    real_doc, real_fin, real_ver = saved_bundled()
    real_bundled_ok = (
        real_fin is True
        and real_ver == "0.0.31"
        and isinstance(real_doc, dict)
        and real_doc.get("status") == "RELEASED"
        and (real_doc.get("windows_authenticode") or {}).get("required") is False
    )
    try:
        with Env(Release("0.0.14"), sm=89, plugin_version="0.0.22"):
            qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
            qfe._load_bundled_manifest_info = lambda: (mf28, True, "0.0.28")
            qfe._engine_http_open = lambda u: (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "Not Found", {}, None))
            chk_s2 = qfe.check_engine_update(0)
            s2_ok = chk_s2["manifest_source"] == "bundled" and chk_s2["latest_version"] == "0.0.28"

        # Bypass #2 (explicit manifest=), Bypass #3 (_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]), Bypass #5 (empty pubkeys) -> 0 remote pointer HTTP calls
        with Env(Release("0.0.14"), sm=89, plugin_version="0.0.22"):
            ptr_hits = []
            qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
            qfe._engine_http_open = lambda u: (ptr_hits.append(u), (_ for _ in ()).throw(AssertionError(u)))[1]
            chk_exp = qfe.check_engine_update(0, manifest=mf28)
            bp2_ok = (chk_exp["manifest_source"] == "explicit" and not ptr_hits)

            saved_base = qfe._ENGINE_BASE_URL
            try:
                qfe._ENGINE_BASE_URL = "https://hook-override.example/engine"
                rel_hook = Release("0.0.14")
                qfe._engine_http_open = rel_hook.open
                bp3_ok = False
                try:
                    qfe.check_engine_update(0)
                except RuntimeError as exc:
                    bp3_ok = ("retired" in str(exc).lower() and not rel_hook.fetched)
            finally:
                qfe._ENGINE_BASE_URL = saved_base

        # Strict zero-network air-gap: QF_ENGINE_OFFLINE_MANIFEST=1
        with Env(Release("0.0.14"), sm=89, plugin_version="0.0.22"):
            os.environ[qfe._ENV_OFFLINE_MANIFEST] = "1"
            qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
            airgap_hits = []
            qfe._engine_http_open = lambda u: (airgap_hits.append(u), _Resp(b"{}", u))[1]

            # (a) Finalized bundled -> succeeds offline with 0 HTTP calls
            qfe._load_bundled_manifest_info = lambda: (mf28, True, "0.0.28")
            chk_air_ok = qfe.check_engine_update(0)
            air_pos_ok = chk_air_ok["manifest_source"] == "bundled" and not airgap_hits

            # (b) Finalized bundled 0.0.28 + --version 0.0.99 -> RuntimeError with 0 HTTP calls
            air_ver_refused = False
            try:
                qfe.check_engine_update(0, version="0.0.99")
            except RuntimeError:
                air_ver_refused = not airgap_hits

            # (c) PENDING_STAGE1_RELEASE bundled -> RuntimeError with 0 HTTP calls (never falls back to version.json)
            qfe._load_bundled_manifest_info = lambda: (
                {"status": "PENDING_STAGE1_RELEASE", "engine_version": "0.0.28"},
                False,
                "0.0.28",
            )
            air_pending_refused = False
            try:
                qfe.check_engine_update(0)
            except RuntimeError:
                air_pending_refused = not airgap_hits
            air_pending_inst_refused = False
            try:
                qfe.install_engine(0)
            except RuntimeError:
                air_pending_inst_refused = not airgap_hits

            # (d) Missing bundled manifest -> RuntimeError with 0 HTTP calls
            qfe._load_bundled_manifest_info = lambda: (None, False, None)
            air_missing_refused = False
            try:
                qfe.check_engine_update(0)
            except RuntimeError:
                air_missing_refused = not airgap_hits
    finally:
        qfe._load_bundled_manifest_info = saved_bundled

    check("R2-#14 State 1/2, finalized on-disk manifest, bypasses (#2/#3/#5) & strict zero-network QF_ENGINE_OFFLINE_MANIFEST=1 air-gap",
          real_bundled_ok and s1_ok and s2_ok and bp2_ok and bp3_ok and air_pos_ok and air_ver_refused
          and air_pending_refused and air_pending_inst_refused and air_missing_refused,
          (real_bundled_ok, s1_ok, s2_ok, bp2_ok, bp3_ok, air_pos_ok, air_ver_refused, air_pending_refused, air_pending_inst_refused, air_missing_refused))


def _test_r2_state4_security_strict_downgrade_and_compat():
    """§4 #15: 10 State 4a security rejections + strict dual-floor downgrade (--force NOT exempt) + State 4b plugin_update_required."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    r2_base = qfe._ENGINE_SOURCES["r2"]
    mf28, _, _ = _build_static_manifest("0.0.28")
    valid_env = _make_signed_envelope(mf28, seed)
    valid_obj = json.loads(valid_env.decode("utf-8"))

    # 10 State 4a security failure envelopes
    e1 = dict(valid_obj)
    raw_dec = bytearray(base64.b64decode(e1["manifest_b64"]))
    raw_dec[0] ^= 0x01
    e1["manifest_b64"] = base64.b64encode(bytes(raw_dec)).decode("ascii")

    e2 = dict(valid_obj)
    e2["sig_hex"] = ("0" if e2["sig_hex"][0] != "0" else "1") + e2["sig_hex"][1:]

    e3 = dict(valid_obj, domain="WRONG-DOMAIN")
    e4 = dict(valid_obj, key_id="unknown-key-id")
    e6 = dict(valid_obj, manifest_b64="!!!not-valid-base64!!!")
    e7 = dict(valid_obj, manifest_sha256="f" * 64)
    e8_raw = b" " * (qfe._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES + 1)

    mf_pend, _, _ = _build_static_manifest("0.0.28", status="PENDING_STAGE1_RELEASE")
    e9_raw = _make_signed_envelope(mf_pend, seed)

    mf_r2dev, _, _ = _build_static_manifest("0.0.28", r2_base="https://pub-deadbeef.r2.dev/engine")
    e10a_raw = _make_signed_envelope(mf_r2dev, seed)
    mf_ghapi, _, _ = _build_static_manifest("0.0.28", r2_base="https://" + "api." + "github.com/engine")
    e10b_raw = _make_signed_envelope(mf_ghapi, seed)

    # Gate #5: direct verify_signed_manifest_envelope with empty pubkeys fails closed
    empty_pk_refused = False
    try:
        qfe.verify_signed_manifest_envelope(valid_env, pubkeys={})
    except RuntimeError:
        empty_pk_refused = True

    sec_cases = [
        ("tamper_1b", json.dumps(e1).encode()),
        ("bad_sig", json.dumps(e2).encode()),
        ("bad_domain", json.dumps(e3).encode()),
        ("unknown_kid", json.dumps(e4).encode()),
        ("bad_b64", json.dumps(e6).encode()),
        ("bad_sha", json.dumps(e7).encode()),
        ("oversize", e8_raw),
        ("remote_pending", e9_raw),
        ("r2_dev", e10a_raw),
        ("gh_api", e10b_raw),
    ]
    sec_failed = []
    with Env(Release("0.0.14"), sm=89, plugin_version="0.0.22") as env:
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        for label, bad_raw in sec_cases:
            seen = []
            qfe._engine_http_open = lambda u, _raw=bad_raw, _s=seen: (_s.append(u), _Resp(_raw, u))[1]
            rejected = False
            try:
                qfe.install_engine(0)
            except RuntimeError:
                rejected = True
            if not rejected or any("version.json" in u for u in seen) or env.marker() is not None:
                sec_failed.append((label, rejected, seen))

    # Strict dual-floor anti-downgrade (bundled floor + installed floor even with force=True!)
    mf27, _, _ = _build_static_manifest("0.0.27")
    mf29, urls29, _ = _build_static_manifest("0.0.29")
    env27 = _make_signed_envelope(mf27, seed)
    env28 = _make_signed_envelope(mf28, seed)
    env29 = _make_signed_envelope(mf29, seed)

    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22") as env:
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        qfe._load_bundled_manifest_info = lambda: (
            {"status": "PENDING_STAGE1_RELEASE", "engine_version": "0.0.28"},
            False,
            "0.0.28",
        )
        # Bundled floor is 0.0.28 -> remote 0.0.27 rejected
        qfe._engine_http_open = lambda u: _Resp(env27, u)
        bundled_dg_refused = False
        try:
            qfe.check_engine_update(0)
        except RuntimeError as exc:
            bundled_dg_refused = "downgrade" in str(exc).lower()

        # Install 0.0.29 intact, then serve validly signed 0.0.28 -> rejected for BOTH force=False and force=True!
        srv29 = {**urls29, f"{r2_base}/latest_manifest.json": env29}
        qfe._engine_http_open = lambda u: _Resp(srv29[u], u)
        qfe.install_engine(0)
        qfe._engine_http_open = lambda u: _Resp(env28, u)
        inst_dg_noforce = inst_dg_force = False
        try:
            qfe.install_engine(0, force=False)
        except RuntimeError as exc:
            inst_dg_noforce = "downgrade" in str(exc).lower()
        try:
            qfe.install_engine(0, force=True)
        except RuntimeError as exc:
            inst_dg_force = "downgrade" in str(exc).lower()

        # State 4b: min_comfy_version=0.0.30 > installed 0.0.22 -> plugin_update_required / EngineNotInstallable
        mf35, _, _ = _build_static_manifest("0.0.35", min_comfy="0.0.30")
        env35 = _make_signed_envelope(mf35, seed)
        qfe._engine_http_open = lambda u: _Resp(env35, u)
        chk_4b = qfe.check_engine_update(0)
        inst_4b_refused = False
        try:
            qfe.install_engine(0)
        except qfe.EngineNotInstallable as exc:
            inst_4b_refused = "0.0.30" in str(exc) and "python update.py" in str(exc)
        compat_4b_ok = (
            chk_4b["status"] == "plugin_update_required"
            and chk_4b["update_available"] is False
            and chk_4b["required_plugin_version"] == "0.0.30"
            and chk_4b["release_notes_url"] == f"{r2_base}/0.0.35/RELEASE_NOTES.md"
            and inst_4b_refused
            and env.marker()["version"] == "0.0.29"
        )

    check("R2-#15 10 State 4a security rejections, strict dual-floor downgrade (--force NOT exempt) & State 4b plugin_update_required",
          empty_pk_refused and not sec_failed and bundled_dg_refused and inst_dg_noforce and inst_dg_force and compat_4b_ok,
          (empty_pk_refused, sec_failed, bundled_dg_refused, inst_dg_noforce, inst_dg_force, compat_4b_ok))

    # Independent patched 0.0.29 bundled-floor anti-downgrade & 0.0.30 upgrade subtest
    mf30, urls30, _ = _build_static_manifest("0.0.30")
    env30 = _make_signed_envelope(mf30, seed)
    with Env(Release("0.0.29"), sm=89, plugin_version="0.0.24") as env29_floor:
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        qfe._load_bundled_manifest_info = lambda: (mf29, True, "0.0.29")
        qfe._engine_http_open = lambda u: _Resp(env28, u)
        floor29_chk_refused = floor29_inst_refused = False
        try:
            qfe.check_engine_update(0)
        except RuntimeError as exc:
            floor29_chk_refused = "downgrade" in str(exc).lower()
        try:
            qfe.install_engine(0, force=True)
        except RuntimeError as exc:
            floor29_inst_refused = "downgrade" in str(exc).lower()

        srv29_floor = {**urls29, f"{r2_base}/latest_manifest.json": env29}
        qfe._engine_http_open = lambda u: _Resp(srv29_floor[u], u)
        qfe.install_engine(0)
        inst29_ok = (env29_floor.marker() is not None and env29_floor.marker()["version"] == "0.0.29")

        srv30 = {**urls30, f"{r2_base}/latest_manifest.json": env30}
        qfe._engine_http_open = lambda u: _Resp(srv30[u], u)
        chk30 = qfe.check_engine_update(0)
        qfe.install_engine(0)
        floor29_upgrade30_ok = (
            inst29_ok
            and chk30["latest_version"] == "0.0.30"
            and chk30["update_available"] is True
            and env29_floor.marker() is not None
            and env29_floor.marker()["version"] == "0.0.30"
        )
    check(
        "R2-#15b Patched 0.0.29 bundled floor rejects 0.0.28 downgrade (--force NOT exempt) & upgrades cleanly to 0.0.30",
        qfe._TARGET_ENGINE_VERSION == "0.0.31"
        and qfe._ENGINE_HTTP_USER_AGENT == "QuantFunc-ComfyUI/0.0.31"
        and floor29_chk_refused
        and floor29_inst_refused
        and floor29_upgrade30_ok,
        (
            qfe._TARGET_ENGINE_VERSION,
            qfe._ENGINE_HTTP_USER_AGENT,
            floor29_chk_refused,
            floor29_inst_refused,
            floor29_upgrade30_ok,
        ),
    )


def _test_r2_range206_hardened_and_backoff():
    """§4 #16: Hardened _engine_fetch_to (single-arg compat, strong/weak ETag, expected_size, 416, 4th-attempt completed guard, backoff & tamper)."""
    payload = b"QUANTFUNC-ENGINE-BINARY-" * 128  # 3072 bytes
    half = len(payload) // 2
    want_sha = sha(payload)
    url = "https://releases.quantfunc.com/engine/0.0.28/linux/libquantfunc.so"

    with tempfile.TemporaryDirectory(prefix="qf_range206_") as td:
        saved_open = qfe._engine_http_open
        try:
            # 1) Single-arg _engine_http_open(url) compatibility on attempt 1
            p1 = os.path.join(td, "f1.part")
            qfe._engine_http_open = lambda u: _Resp(payload, u)
            s1_ok = (qfe._engine_fetch_to(url, p1, "f1", expected_size=len(payload)) == want_sha)

            # 2) Strong ETag 206 resume after early EOF + whole-file seek(0) SHA-256
            p2 = os.path.join(td, "f2.part")
            calls2, sleeps2 = [], []

            def _open_strong_206(u, headers=None):
                calls2.append(headers)
                if len(calls2) == 1:
                    return _RangeResp(
                        payload[:half], u, status=200,
                        headers={"Content-Length": str(len(payload)), "ETag": '"strong-v28"'},
                    )
                return _RangeResp(
                    payload[half:], u, status=206,
                    headers={
                        "Content-Length": str(len(payload) - half),
                        "Content-Range": f"bytes {half}-{len(payload) - 1}/{len(payload)}",
                        "ETag": '"strong-v28"',
                    },
                )

            qfe._engine_http_open = _open_strong_206
            got2 = qfe._engine_fetch_to(url, p2, "f2", expected_size=len(payload), _sleep=sleeps2.append)
            strong_206_ok = (
                got2 == want_sha
                and calls2 == [None, {"Range": f"bytes={half}-"}]
                and sleeps2 == [1.0]
            )

            # 3) Weak ETag (W/) and missing ETag forbid Range -> reset to 0 & single-arg retry
            weak_ok = True
            for etag_hdr in ('W/"weak-v28"', None):
                pw = os.path.join(td, f"fw_{'weak' if etag_hdr else 'none'}.part")
                cw, sw = [], []

                def _open_weak(u, headers=None, _eh=etag_hdr, _cw=cw):
                    _cw.append(headers)
                    hdrs = {"Content-Length": str(len(payload))}
                    if _eh is not None:
                        hdrs["ETag"] = _eh
                    if len(_cw) == 1:
                        return _RangeResp(payload[:half], u, status=200, headers=hdrs)
                    return _RangeResp(payload, u, status=200, headers=hdrs)

                qfe._engine_http_open = _open_weak
                gw = qfe._engine_fetch_to(url, pw, "fw", expected_size=len(payload), _sleep=sw.append)
                if gw != want_sha or cw != [None, None] or sw != [1.0]:
                    weak_ok = False

            # 4) expected_size hard cap (Content-Length oversize & chunked stream oversize -> 0 retries, .part deleted)
            p4a, p4b = os.path.join(td, "f4a.part"), os.path.join(td, "f4b.part")
            c4a, s4a = [], []
            qfe._engine_http_open = lambda u: (c4a.append(1), _RangeResp(payload, u, headers={"Content-Length": str(len(payload) + 1)}))[1]
            cap_cl_ok = False
            try:
                qfe._engine_fetch_to(url, p4a, "f4a", expected_size=len(payload), _sleep=s4a.append)
            except RuntimeError:
                cap_cl_ok = (len(c4a) == 1 and s4a == [] and not os.path.exists(p4a))

            c4b, s4b = [], []
            qfe._engine_http_open = lambda u: (c4b.append(1), _RangeResp(payload + b"Z", u, headers={}))[1]
            cap_stream_ok = False
            try:
                qfe._engine_fetch_to(url, p4b, "f4b", expected_size=len(payload), _sleep=s4b.append)
            except RuntimeError:
                cap_stream_ok = (len(c4b) == 1 and s4b == [] and not os.path.exists(p4b))

            # 5) Priority 416 matching offset == total == expected_total == expected_size -> completes cleanly
            p5 = os.path.join(td, "f5.part")
            c5 = []

            def _open_416_ok(u, headers=None):
                c5.append(headers)
                if len(c5) == 1:
                    return _RangeResp(
                        payload, u, status=200,
                        headers={"Content-Length": str(len(payload)), "ETag": '"etag-416"'},
                        raise_after=len(payload),
                        raise_exc=http.client.IncompleteRead(b"", 0),
                    )
                raise urllib.error.HTTPError(u, 416, "Range Not Satisfiable", {"Content-Range": f"bytes */{len(payload)}"}, None)

            qfe._engine_http_open = _open_416_ok
            r416_exact_ok = (
                qfe._engine_fetch_to(url, p5, "f5", expected_size=len(payload), _sleep=lambda _t: None) == want_sha
                and c5 == [None, {"Range": f"bytes={len(payload)}-"}]
            )

            # 6) 4th-attempt (final attempt) terminal `completed` guard:
            #    (a) 4th-attempt early EOF truncation -> deletes .part & raises IncompleteRead, sleeps == [1.0, 2.0, 4.0]
            p6a = os.path.join(td, "f6a.part")
            s6a = []
            qfe._engine_http_open = lambda u, headers=None: _RangeResp(
                payload[:half], u, status=200, headers={"Content-Length": str(len(payload)), "ETag": '"eof-4"'}
            )
            eof4_ok = False
            try:
                qfe._engine_fetch_to(url, p6a, "f6a", expected_size=len(payload), _sleep=s6a.append)
            except http.client.IncompleteRead:
                eof4_ok = (s6a == [1.0, 2.0, 4.0] and not os.path.exists(p6a))

            #    (b) 4th-attempt 416 mismatch reset -> deletes .part & raises IncompleteRead
            p6b = os.path.join(td, "f6b.part")
            c6b, s6b = [], []

            def _open_416_final(u, headers=None):
                c6b.append(headers)
                if len(c6b) in (1, 3):
                    return _RangeResp(payload[:half], u, status=200, headers={"Content-Length": str(len(payload)), "ETag": '"etag-bad416"'})
                raise urllib.error.HTTPError(u, 416, "Range Not Satisfiable", {"Content-Range": "bytes */999999"}, None)

            qfe._engine_http_open = _open_416_final
            r416_final_ok = False
            try:
                qfe._engine_fetch_to(url, p6b, "f6b", expected_size=len(payload), _sleep=s6b.append)
            except http.client.IncompleteRead:
                r416_final_ok = (len(c6b) == 4 and s6b == [1.0, 2.0, 4.0] and not os.path.exists(p6b))

            #    (c) 4th-attempt 206 ETag mismatch reset -> deletes .part & raises IncompleteRead
            p6c = os.path.join(td, "f6c.part")
            c6c, s6c = [], []

            def _open_etag_final(u, headers=None):
                c6c.append(headers)
                if len(c6c) in (1, 3):
                    return _RangeResp(payload[:half], u, status=200, headers={"Content-Length": str(len(payload)), "ETag": '"etag-orig"'})
                return _RangeResp(
                    payload[half:], u, status=206,
                    headers={
                        "Content-Length": str(len(payload) - half),
                        "Content-Range": f"bytes {half}-{len(payload) - 1}/{len(payload)}",
                        "ETag": '"etag-CHANGED"',
                    },
                )

            qfe._engine_http_open = _open_etag_final
            etag_final_ok = False
            try:
                qfe._engine_fetch_to(url, p6c, "f6c", expected_size=len(payload), _sleep=s6c.append)
            except http.client.IncompleteRead:
                etag_final_ok = (len(c6c) == 4 and s6c == [1.0, 2.0, 4.0] and not os.path.exists(p6c))

            # 7) Non-retryable 404 / PermissionError -> 1 attempt, 0 sleeps, .part deleted
            p7a, p7b = os.path.join(td, "f7a.part"), os.path.join(td, "f7b.part")
            c7a, s7a = [], []
            qfe._engine_http_open = lambda u: (c7a.append(1), (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "NF", {}, None)))[1]
            nr_404_ok = False
            try:
                qfe._engine_fetch_to(url, p7a, "f7a", _sleep=s7a.append)
            except urllib.error.HTTPError:
                nr_404_ok = (len(c7a) == 1 and s7a == [] and not os.path.exists(p7a))

            c7b, s7b = [], []
            qfe._engine_http_open = lambda u: (c7b.append(1), (_ for _ in ()).throw(PermissionError("denied")))[1]
            nr_perm_ok = False
            try:
                qfe._engine_fetch_to(url, p7b, "f7b", _sleep=s7b.append)
            except PermissionError:
                nr_perm_ok = (len(c7b) == 1 and s7b == [] and not os.path.exists(p7b))
        finally:
            qfe._engine_http_open = saved_open

    # 8) End-to-end mirror failover proof: 4th-attempt EOF IncompleteRead on CN mirror cleanly fails over to R2!
    cn_base = "https://cn-flaky.example/engine"
    mf_fo, urls_fo, _ = _build_static_manifest("0.0.28", cn_base=cn_base)
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        saved_sleep = qfe.time.sleep
        qfe.time.sleep = lambda _t: None
        cn_tries, r2_tries = [], []

        def _flaky_router(u, headers=None):
            if u.startswith(cn_base + "/"):
                cn_tries.append(u)
                real_b = urls_fo[u]
                return _RangeResp(real_b[:4], u, status=200, headers={"Content-Length": str(len(real_b)), "ETag": '"flaky"'})
            r2_tries.append(u)
            return _Resp(urls_fo[u], u)

        qfe._engine_http_open = _flaky_router
        try:
            res_fo = qfe.install_engine(0, source="auto", mirror="cn", manifest=mf_fo)
        finally:
            qfe.time.sleep = saved_sleep
        failover_ok = (res_fo is not None and res_fo["version"] == "0.0.28" and len(cn_tries) >= 4 and len(r2_tries) == 2)

    check("R2-#16 hardened _engine_fetch_to (single-arg, strong/weak ETag, cap, 416, 4th-attempt completed guard, backoff & CN->R2 failover)",
          s1_ok and strong_206_ok and weak_ok and cap_cl_ok and cap_stream_ok and r416_exact_ok
          and eof4_ok and r416_final_ok and etag_final_ok and nr_404_ok and nr_perm_ok and failover_ok,
          (s1_ok, strong_206_ok, weak_ok, cap_cl_ok, cap_stream_ok, r416_exact_ok, eof4_ok, r416_final_ok, etag_final_ok, nr_404_ok, nr_perm_ok, failover_ok))


def _test_r2_mutations_all_8_guards(compile_mutant):
    """§4 #19: 8-arm real-source AST mutation suite proving every R2 security & transport guard turns RED when weakened."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    mf28, _, _ = _build_static_manifest("0.0.28")
    valid_env = _make_signed_envelope(mf28, seed)

    # (a) Drop Ed25519 verify in verify_signed_manifest_envelope -> tampered sig falsely accepted
    bad_sig_obj = json.loads(valid_env.decode("utf-8"))
    bad_sig_obj["sig_hex"] = "00" * 64
    bad_sig_raw = json.dumps(bad_sig_obj).encode("utf-8")
    mut_a = compile_mutant(
        "verify_signed_manifest_envelope",
        lambda s: s.replace("if not _qf_pe_verify._ed25519_verify(pubkey_bytes, _qf_pe_verify._MANIFEST_SIGNING_DOMAIN + raw_manifest_bytes, sig_bytes):", "if False:"),
    )
    m_a_ok = mut_a(bad_sig_raw, pubkeys={"qf-manifest-ed25519-2026-v1": pub_hex})["engine_version"] == "0.0.28"

    # (b) Drop y >= p check in _ed25519_decode_point -> non-canonical y == p falsely decodes
    noncanon_y_p = _ED_P.to_bytes(32, "little")
    mut_b = compile_mutant("_ed25519_decode_point", lambda s: s.replace("if y >= p:", "if False:"))
    m_b_ok = qfe._ed25519_decode_point(noncanon_y_p) is None and mut_b(noncanon_y_p) is not None

    # (c) Drop x == 0 && sign == 1 check in _ed25519_decode_point -> non-canonical zero point falsely decodes
    noncanon_zero = (1 | (1 << 255)).to_bytes(32, "little")
    mut_c = compile_mutant("_ed25519_decode_point", lambda s: s.replace("if sign:", "if False:"))
    m_c_ok = qfe._ed25519_decode_point(noncanon_zero) is None and mut_c(noncanon_zero) is not None

    # (d) Drop 8*P == O torsion check in _ed25519_verify -> forged (A=O, R=O, S=0) returns True!
    ident_b = (1).to_bytes(32, "little")
    zero_s = (0).to_bytes(32, "little")
    mut_d = compile_mutant(
        "_ed25519_verify",
        lambda s: s.replace("if _pt_eq(_pt_mul(a_pt, 8), ident) or _pt_eq(_pt_mul(r_pt, 8), ident):", "if False:"),
    )
    m_d_ok = (not qfe._ed25519_verify(ident_b, b"forge", ident_b + zero_s)) and (mut_d(ident_b, b"forge", ident_b + zero_s) is True)

    # (e) Drop installed_ver downgrade floor in _resolve_effective_manifest -> downgrade 0.0.29 -> 0.0.28 slips through
    mut_e = compile_mutant(
        "_resolve_effective_manifest",
        lambda s: s.replace("if installed_ver is not None and _cs._version_key(remote_ver) < _cs._version_key(installed_ver):", "if False:"),
    )
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        qfe._MANIFEST_VERIFY_PUBKEYS = {"qf-manifest-ed25519-2026-v1": pub_hex}
        qfe._engine_http_open = lambda u: _Resp(valid_env, u)
        doc_e, _, _ = mut_e(installed_ver="0.0.29")
        m_e_ok = doc_e is not None and doc_e["engine_version"] == "0.0.28"

    # (f) Drop min_comfy_version gate in _install_pair_from_manifest -> incompatible min_comfy=0.0.99 installs!
    mf_incompat, urls_incompat, _ = _build_static_manifest("0.0.35", min_comfy="0.0.99")
    mut_f = compile_mutant(
        "_install_pair_from_manifest",
        lambda s: s.replace("if _cs._ENGINE_VERSION_RE.fullmatch(min_comfy) and _cs._version_key(plugin_version) < _cs._version_key(min_comfy):", "if False:"),
    )
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22") as env:
        qfe._engine_http_open = lambda u: _Resp(urls_incompat[u], u)
        res_f = mut_f(env.dir, 0, mf_incompat)
        m_f_ok = res_f is not None and res_f["version"] == "0.0.35"

    # (g) Drop `not completed` guard & ETag match in _engine_fetch_to -> truncated 4th-attempt & swapped-ETag 206 escape!
    payload = b"ABCDEFGH" * 16
    half = len(payload) // 2
    mut_g1 = compile_mutant("_engine_fetch_to", lambda s: s.replace("if not completed:", "if False:"))
    mut_g2 = compile_mutant("_engine_fetch_to", lambda s: s.replace("and resp_etag == pinned_etag", "and True"))
    with tempfile.TemporaryDirectory(prefix="qf_mut_g_") as td:
        saved_open = qfe._engine_http_open
        try:
            qfe._engine_http_open = lambda u, headers=None: _RangeResp(
                payload[:half], u, status=200, headers={"Content-Length": str(len(payload)), "ETag": '"g1"'}
            )
            g1_digest = mut_g1("https://releases.quantfunc.com/engine/x.so", os.path.join(td, "g1.part"), "g1", expected_size=len(payload), _sleep=lambda _t: None)
            m_g1_ok = (g1_digest == sha(payload[:half]) and g1_digest != sha(payload))

            g2_calls = []

            def _open_g2(u, headers=None):
                g2_calls.append(headers)
                if len(g2_calls) == 1:
                    return _RangeResp(payload[:half], u, status=200, headers={"Content-Length": str(len(payload)), "ETag": '"old"'})
                return _RangeResp(
                    b"Z" * (len(payload) - half), u, status=206,
                    headers={
                        "Content-Length": str(len(payload) - half),
                        "Content-Range": f"bytes {half}-{len(payload) - 1}/{len(payload)}",
                        "ETag": '"NEW-SWAPPED"',
                    },
                )

            qfe._engine_http_open = _open_g2
            g2_digest = mut_g2("https://releases.quantfunc.com/engine/x.so", os.path.join(td, "g2.part"), "g2", expected_size=len(payload), _sleep=lambda _t: None)
            m_g2_ok = (g2_digest == sha(payload[:half] + b"Z" * (len(payload) - half)))
        finally:
            qfe._engine_http_open = saved_open

    # (h) Allow *.r2.dev in validate_engine_manifest -> pub-*.r2.dev slips through
    mf_r2dev, _, _ = _build_static_manifest("0.0.28", r2_base="https://pub-deadbeef.r2.dev/engine")
    real_rejects_r2dev = False
    try:
        qfe.validate_engine_manifest(mf_r2dev, require_hashes=True)
    except ValueError:
        real_rejects_r2dev = True
    mut_h = compile_mutant(
        "validate_engine_manifest",
        lambda s: s.replace("if _qf_pe_verify._FORBIDDEN_R2_DEV_SUFFIX in raw_lower:", "if False:").replace(
            "_qf_pe_verify._assert_not_r2_dev_or_gh_api(", "# _qf_pe_verify._assert_not_r2_dev_or_gh_api("
        ),
    )
    m_h_ok = real_rejects_r2dev and mut_h(mf_r2dev, require_hashes=True)["engine_version"] == "0.0.28"

    check("R2-#19 8-arm AST mutation suite (Ed25519, y>=p, x=0/sign=1, 8-torsion, downgrade, min_comfy, ETag/completed, *.r2.dev)",
          m_a_ok and m_b_ok and m_c_ok and m_d_ok and m_e_ok and m_f_ok and m_g1_ok and m_g2_ok and m_h_ok,
          (m_a_ok, m_b_ok, m_c_ok, m_d_ok, m_e_ok, m_f_ok, m_g1_ok, m_g2_ok, m_h_ok))


def _test_r2_hardening_and_coverage_gaps():
    """6-group P0 security & coverage suite: bundled anti-downgrade, State 4b cn refusal, limited GET DoS, Gate 4/pubkey hex, missing --version 404, Branch B SO override."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    kid = "qf-manifest-ed25519-2026-v1"
    mf28, urls28, _ = _build_static_manifest("0.0.28")
    mf29, urls29, _ = _build_static_manifest("0.0.29")

    def _raises_downgrade(fn):
        try:
            fn()
            return False
        except RuntimeError as exc:
            return "downgrade" in str(exc).lower()

    # 1) State 2 / Air-gap / Bypass #3/#5 / Custom 404 bundled fallback MUST refuse implicit downgrade (0.0.29 -> 0.0.28)
    saved_bundled = qfe._load_bundled_manifest_info
    try:
        with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22") as env:
            qfe._engine_http_open = lambda u: _Resp(urls29[u], u)
            qfe.install_engine(0, manifest=mf29)
            qfe._load_bundled_manifest_info = lambda: (mf28, True, "0.0.28")
            qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}

            # State 2 selective 503 & TimeoutError on latest_manifest.json
            qfe._engine_http_open = lambda u: (_ for _ in ()).throw(
                urllib.error.HTTPError(u, 503, "Service Unavailable", {}, None)
            )
            g1_s2_503 = (
                _raises_downgrade(lambda: qfe.check_engine_update(0))
                and _raises_downgrade(lambda: qfe.install_engine(0))
                and _raises_downgrade(lambda: qfe.install_engine(0, force=True))
                and env.marker()["version"] == "0.0.29"
            )
            qfe._engine_http_open = lambda _u: (_ for _ in ()).throw(TimeoutError("dropped"))
            g1_s2_timeout = (
                _raises_downgrade(lambda: qfe.check_engine_update(0))
                and _raises_downgrade(lambda: qfe.install_engine(0))
                and env.marker()["version"] == "0.0.29"
            )

            # Air-gap QF_ENGINE_OFFLINE_MANIFEST=1 refuses implicit downgrade, allows explicit --version 0.0.28
            os.environ[qfe._ENV_OFFLINE_MANIFEST] = "1"
            g1_offline = (
                _raises_downgrade(lambda: qfe.check_engine_update(0))
                and _raises_downgrade(lambda: qfe.install_engine(0))
                and qfe.check_engine_update(0, version="0.0.28")["latest_version"] == "0.0.28"
                and env.marker()["version"] == "0.0.29"
            )
            os.environ.pop(qfe._ENV_OFFLINE_MANIFEST, None)

            # Bypass #5 (empty pubkeys) and Bypass #3 (_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]) refuse implicit downgrade
            qfe._MANIFEST_VERIFY_PUBKEYS = {}
            g1_bp5 = (
                _raises_downgrade(lambda: qfe.check_engine_update(0))
                and _raises_downgrade(lambda: qfe.install_engine(0))
            )
            qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
            saved_base = qfe._ENGINE_BASE_URL
            try:
                qfe._ENGINE_BASE_URL = "https://hook-downgrade.example/engine"
                g1_bp3 = (
                    _raises_downgrade(lambda: qfe.check_engine_update(0))
                    and _raises_downgrade(lambda: qfe.install_engine(0))
                )
            finally:
                qfe._ENGINE_BASE_URL = saved_base

            # Custom --base-url 404 bundled fallback refuses implicit downgrade, preserves intact 0.0.29
            corp_base = "https://10.0.0.55/corp-engine"
            qfe._engine_http_open = lambda u: (_ for _ in ()).throw(
                urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            )
            g1_custom_404 = (
                _raises_downgrade(lambda: qfe.check_engine_update(0, base_url=corp_base, allow_private_mirror=True))
                and _raises_downgrade(lambda: qfe.install_engine(0, base_url=corp_base, allow_private_mirror=True))
                and env.marker()["version"] == "0.0.29"
            )

            # Explicit --version 0.0.28 rollback succeeds cleanly
            qfe._engine_http_open = lambda u: _Resp(urls28[u], u)
            m28 = qfe.install_engine(0, version="0.0.28")
            g1_explicit_rb = (m28 is not None and m28["version"] == "0.0.28" and env.marker()["version"] == "0.0.28")
    finally:
        qfe._load_bundled_manifest_info = saved_bundled

    # 2) State 4b (plugin_update_required) + source="cn" + cn_base=None refuses with ValueError in both check & install
    mf35_nocn, _, _ = _build_static_manifest("0.0.35", min_comfy="0.0.30", cn_base=None)
    env35_nocn = _make_signed_envelope(mf35_nocn, seed)
    with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
        qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
        qfe._engine_http_open = lambda u: _Resp(env35_nocn, u)
        chk_cn_4b = inst_cn_4b = False
        try:
            qfe.check_engine_update(0, source="cn")
        except ValueError:
            chk_cn_4b = True
        try:
            qfe.install_engine(0, source="cn")
        except ValueError:
            inst_cn_4b = True
        g2_state4b_cn_refused = chk_cn_4b and inst_cn_4b

    # 3) _engine_http_get_limited anti-DoS cap (Content-Length oversize, chunked stream oversize, exact boundary)
    saved_open = qfe._engine_http_open
    try:
        qfe._engine_http_open = lambda u: _RangeResp(b"SHORT", u, headers={"Content-Length": "1025"})
        g3_cl_cap = False
        try:
            qfe._engine_http_get_limited("https://releases.quantfunc.com/engine/latest_manifest.json", 1024)
        except RuntimeError as exc:
            g3_cl_cap = "content-length" in str(exc).lower()

        qfe._engine_http_open = lambda u: _RangeResp(b"A" * 1025, u, headers={})
        g3_stream_cap = False
        try:
            qfe._engine_http_get_limited("https://releases.quantfunc.com/engine/latest_manifest.json", 1024)
        except RuntimeError as exc:
            g3_stream_cap = "exceeded maximum" in str(exc).lower()

        qfe._engine_http_open = lambda u: _RangeResp(b"B" * 1024, u, headers={})
        g3_exact_ok = (
            qfe._engine_http_get_limited("https://releases.quantfunc.com/engine/latest_manifest.json", 1024)
            == b"B" * 1024
        )
    finally:
        qfe._engine_http_open = saved_open

    # 4) Gate 4 inner 256 KiB decoded manifest cap + _active_manifest_verify_pubkeys invalid hex rejection
    big_raw = b"{" + (b" " * (qfe._REMOTE_MANIFEST_MAX_BYTES - 1)) + b"}"
    big_sig = _TEST_ED25519_SIGN(seed, qfe._MANIFEST_SIGNING_DOMAIN + big_raw)
    big_env = json.dumps({
        "schema": 1,
        "alg": "ed25519",
        "domain": "QF-ENGINE-MANIFEST-V2",
        "key_id": kid,
        "signed_at_utc": "2026-04-20T12:00:00Z",
        "manifest_sha256": sha(big_raw),
        "sig_hex": big_sig.hex(),
        "manifest_b64": base64.b64encode(big_raw).decode("ascii"),
    }).encode("utf-8")
    g4_inner_cap = False
    if len(big_env) <= qfe._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES:
        try:
            qfe.verify_signed_manifest_envelope(big_env, pubkeys={kid: pub_hex})
        except RuntimeError as exc:
            g4_inner_cap = "decoded manifest size" in str(exc).lower()

    g4_valid_pk = qfe._active_manifest_verify_pubkeys({kid: pub_hex.upper(), "empty-slot": ""}) == {kid: pub_hex}
    g4_bad_pk_valerr = True
    for bad_pk in ("not-hex", "abcd", "g" * 64, 12345):
        try:
            qfe._active_manifest_verify_pubkeys({kid: bad_pk})
            g4_bad_pk_valerr = False
        except ValueError:
            pass
    g4_bad_pk_env = False
    try:
        qfe.verify_signed_manifest_envelope(_make_signed_envelope(mf28, seed), pubkeys={kid: "zzzz"})
    except RuntimeError:
        g4_bad_pk_env = True

    # 5) Finalized bundled manifest + explicit --version <missing> remote 404 raises EngineNotInstallable
    try:
        with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22"):
            qfe._load_bundled_manifest_info = lambda: (mf28, True, "0.0.28")
            qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
            qfe._engine_http_open = lambda u: (_ for _ in ()).throw(
                urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            )
            chk_404_eni = inst_404_eni = False
            try:
                qfe.check_engine_update(0, version="0.0.99")
            except qfe.EngineNotInstallable:
                chk_404_eni = True
            try:
                qfe.install_engine(0, version="0.0.99")
            except qfe.EngineNotInstallable:
                inst_404_eni = True
            g5_missing_ver_404 = chk_404_eni and inst_404_eni
    finally:
        qfe._load_bundled_manifest_info = saved_bundled

    # 6) Branch B (no PyTorch CUDA): QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1 + QF_NATIVE_SO_PATH resolves cleanly
    saved_allow_unv = os.environ.pop(qfe._ENV_ALLOW_UNVERIFIED_TOOLCHAIN, None)
    try:
        with Env(Release("0.0.28"), torch_major=None, driver_major=None, sm=None) as env:
            so_dir = env.path("0.0.28-sm89-cu13")
            os.makedirs(so_dir, exist_ok=True)
            so_file = os.path.join(so_dir, HOSTS[13])
            with open(so_file, "wb") as fh:
                fh.write(b"HOST-0.0.28-cu13")
            no_override_fails = False
            try:
                qfe.resolve_so_path()
            except RuntimeError:
                no_override_fails = True
            os.environ[qfe._ENV_ALLOW_UNVERIFIED_TOOLCHAIN] = "1"
            os.environ[qfe._ENV_SO_OVERRIDE] = so_file
            g6_branch_b_so_path = (
                no_override_fails
                and qfe.resolve_so_path() == os.path.realpath(so_file)
                and qfe.assert_toolchain_compatible(so_file) is None
            )
    finally:
        os.environ.pop(qfe._ENV_ALLOW_UNVERIFIED_TOOLCHAIN, None)
        if saved_allow_unv is not None:
            os.environ[qfe._ENV_ALLOW_UNVERIFIED_TOOLCHAIN] = saved_allow_unv

    check(
        "R2-#20 P0 bundled anti-downgrade (State2/offline/bypasses/custom404), State4b+cn, limited-GET DoS, Gate4/pubkey-hex, missing-version-404 & Branch-B SO override",
        all((
            g1_s2_503, g1_s2_timeout, g1_offline, g1_bp5, g1_bp3, g1_custom_404, g1_explicit_rb,
            g2_state4b_cn_refused,
            g3_cl_cap, g3_stream_cap, g3_exact_ok,
            g4_inner_cap, g4_valid_pk, g4_bad_pk_valerr, g4_bad_pk_env,
            g5_missing_ver_404,
            g6_branch_b_so_path,
        )),
        (
            g1_s2_503, g1_s2_timeout, g1_offline, g1_bp5, g1_bp3, g1_custom_404, g1_explicit_rb,
            g2_state4b_cn_refused,
            g3_cl_cap, g3_stream_cap, g3_exact_ok,
            g4_inner_cap, g4_valid_pk, g4_bad_pk_valerr, g4_bad_pk_env,
            g5_missing_ver_404,
            g6_branch_b_so_path,
        ),
    )

    # R2-#21: Python 3.12+/3.13+ compatibility for _SafeHTTPSHandler (no removed _check_hostname attr)
    h_default = qfe._SafeHTTPSHandler(allow_private_mirror=False)
    h_explicit_false = qfe._SafeHTTPSHandler(allow_private_mirror=False, check_hostname=False)
    # Simulate Python 3.12+/3.13+ HTTPSHandler where _check_hostname does not exist on self
    if hasattr(h_default, "_check_hostname"):
        delattr(h_default, "_check_hostname")
    captured_open_kw = {}

    def _fake_do_open(factory, req, **kw):
        captured_open_kw.update(kw)
        return "OPEN_OK"

    h_default.do_open = _fake_do_open
    r21_res = h_default.https_open(urllib.request.Request("https://releases.quantfunc.com/engine/latest_manifest.json"))
    # Verify _engine_http_open sends a custom QuantFunc-ComfyUI/* User-Agent (avoids Cloudflare 403 on bare Python-urllib)
    ua_seen = {}

    class _CaptureOpener:
        def __init__(self):
            self.addheaders = []

        def open(self, req_obj, timeout=None):
            ua_seen["addheaders"] = list(self.addheaders)
            ua_seen["req_type"] = type(req_obj).__name__
            if isinstance(req_obj, str):
                url_str = req_obj
            else:
                url_str = req_obj.full_url
                ua_seen["req_ua"] = req_obj.get_header("User-agent")
                ua_seen["req_custom_hdr"] = req_obj.get_header("Range")

            class _FakeR:
                def geturl(self):
                    return url_str

                def close(self):
                    pass

            return _FakeR()

    saved_build_opener = qfe.urllib.request.build_opener
    try:
        qfe.urllib.request.build_opener = lambda *h: _CaptureOpener()
        qfe._engine_http_open("https://releases.quantfunc.com/engine/latest_manifest.json", headers={"Range": "bytes=0-1"})
        ua_default_ok = (
            ua_seen.get("req_custom_hdr") == "bytes=0-1"
            and any(
                k.lower() == "user-agent" and v.startswith("QuantFunc-ComfyUI/") and "python-urllib" not in v.lower()
                for k, v in ua_seen.get("addheaders", [])
            )
        )
        ua_seen.clear()
        qfe._engine_http_open("https://releases.quantfunc.com/engine/latest_manifest.json")
        ua_plain_ok = (
            ua_seen.get("req_type") == "str"
            and any(k.lower() == "user-agent" and v.startswith("QuantFunc-ComfyUI/") for k, v in ua_seen.get("addheaders", []))
        )
        ua_seen.clear()
        qfe._engine_http_open("https://releases.quantfunc.com/engine/latest_manifest.json", headers={"User-Agent": "Custom-Agent/1.0"})
        ua_override_ok = ua_seen.get("req_ua") == "Custom-Agent/1.0"
    finally:
        qfe.urllib.request.build_opener = saved_build_opener

    check(
        "R2-#21 _SafeHTTPSHandler Python 3.12+/3.13+ compat & Cloudflare-safe custom User-Agent",
        r21_res == "OPEN_OK"
        and "check_hostname" not in captured_open_kw
        and captured_open_kw.get("context") is h_default._context
        and h_default._context.check_hostname is True
        and h_explicit_false._context.check_hostname is False
        and ua_default_ok
        and ua_plain_ok
        and ua_override_ok,
        (r21_res, captured_open_kw, h_default._context.check_hostname, h_explicit_false._context.check_hostname, ua_default_ok, ua_plain_ok, ua_override_ok),
    )


def _test_r2_windows_authenticode_policy():
    """Stage-2A signed-manifest-driven Windows Authenticode policy (fail-closed default True, strict is False waiver, org validation & legacy verify.json enforcement)."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    kid = "qf-manifest-ed25519-2026-v1"
    r2_base = qfe._ENGINE_SOURCES["r2"]

    # (a) Helper unit checks: _validate_windows_authenticode_org & _resolve_windows_authenticode_policy (strict `is False`)
    org_ok = (
        qfe._validate_windows_authenticode_org("MYNDEER LLC") == "MYNDEER LLC"
        and qfe._validate_windows_authenticode_org("  myndeer LLC  ") == "myndeer LLC"
        and qfe._validate_windows_authenticode_org("A" * 128) == "A" * 128
    )
    bad_orgs_rejected = True
    for bad_org in ("", "   ", "A" * 129, "MYNDEER\nLLC", "MYNDEER\tLLC", "MYNDEER\x00LLC", "MYNDEER\x7fLLC", "MYNDEER\u2122", None, 123):
        try:
            qfe._validate_windows_authenticode_org(bad_org)
            bad_orgs_rejected = False
        except ValueError:
            pass

    policy_fail_closed = all(
        qfe._resolve_windows_authenticode_policy(p) == (True, qfe._WINDOWS_AUTH_ORG)
        for p in (None, {}, [], "false", {"required": 0}, {"required": ""}, {"required": "false"}, {"required": None}, {"required": True})
    )
    policy_org_ok = (
        qfe._resolve_windows_authenticode_policy({"required": True, "subject_org": "myndeer LLC"}) == (True, "myndeer LLC")
        and qfe._resolve_windows_authenticode_policy({"required": False, "subject_org": "myndeer LLC"}) == (False, "myndeer LLC")
        and qfe._resolve_windows_authenticode_policy({"required": False, "subject_org": "bad\x00org"}) == (False, qfe._WINDOWS_AUTH_ORG)
    )

    # (b) validate_engine_manifest fail-closed schema validation for windows_authenticode
    mf_base, _, _ = _build_static_manifest("0.0.28")
    mf_valid_false = json.loads(json.dumps(mf_base))
    mf_valid_false["windows_authenticode"] = {
        "required": False,
        "subject_org": "myndeer LLC",
        "require_chain": True,
        "require_timestamp": True,
    }
    qfe.validate_engine_manifest(mf_valid_false, require_hashes=True)

    mf_valid_omitted = json.loads(json.dumps(mf_base))
    mf_valid_omitted.pop("windows_authenticode", None)
    qfe.validate_engine_manifest(mf_valid_omitted, require_hashes=True)

    bad_wa_configs = (
        "skip",
        {"required": 0, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": True},
        {"required": "false", "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": True},
        {"required": None, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": True},
        {"required": True, "subject_org": "MYNDEER LLC", "require_chain": False, "require_timestamp": True},
        {"required": True, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": False},
        {"subject_org": "MYNDEER LLC", "require_chain": False, "require_timestamp": True},
        {"subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": False},
        {"required": True, "subject_org": "MYNDEER LLC", "require_chain": "true", "require_timestamp": True},
        {"required": True, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": 1},
        {"required": True, "subject_org": " MYNDEER LLC ", "require_chain": True, "require_timestamp": True},
        {"required": True, "subject_org": "", "require_chain": True, "require_timestamp": True},
        {"required": True, "subject_org": "A" * 129, "require_chain": True, "require_timestamp": True},
        {"required": True, "subject_org": "MYNDEER\nLLC", "require_chain": True, "require_timestamp": True},
        {"required": True, "subject_org": None, "require_chain": True, "require_timestamp": True},
    )
    bad_wa_rejected = True
    for bad_wa in bad_wa_configs:
        mf_bad = json.loads(json.dumps(mf_base))
        mf_bad["windows_authenticode"] = bad_wa
        try:
            qfe.validate_engine_manifest(mf_bad, require_hashes=True)
            bad_wa_rejected = False
        except ValueError:
            pass

    # (c) Positive: signed remote manifest with required=False skips WinVerifyTrust on Windows,
    #     while STILL enforcing PE zero-CUDA host guard and SHA-256!
    mf_skip, urls_skip, _ = _build_static_manifest("0.0.28")
    mf_skip["windows_authenticode"]["required"] = False
    env_skip = _make_signed_envelope(mf_skip, seed)
    skip_install_ok = skip_pe_guard_ok = skip_sha_guard_ok = False
    with windows():
        with Env(WinRelease(), sm=89, machine="AMD64", plugin_version="0.0.22") as env:
            qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
            srv_skip = {**urls_skip, f"{r2_base}/latest_manifest.json": env_skip}
            qfe._engine_http_open = lambda u: _Resp(srv_skip[u], u)
            saved_auth = qfe.verify_windows_authenticode
            saved_pe = qfe._host_forbidden_cuda_pe
            auth_calls = []
            pe_calls = []
            try:
                qfe.verify_windows_authenticode = lambda p, expected_org=qfe._WINDOWS_AUTH_ORG, **_kw: (
                    auth_calls.append((p, expected_org)),
                    (False, "unsigned"),
                )[1]
                qfe._host_forbidden_cuda_pe = lambda p: (pe_calls.append(p), [])[1]
                res_skip = qfe.install_engine(0)
                skip_install_ok = (
                    res_skip is not None
                    and res_skip["version"] == "0.0.28"
                    and env.marker("sm89", 13)["version"] == "0.0.28"
                    and auth_calls == []
                    and len(pe_calls) == 1
                )

                # PE zero-CUDA host guard MUST still fail closed even when required=False
                qfe._host_forbidden_cuda_pe = lambda _p: ["cudart64_13.dll"]
                try:
                    qfe.install_engine(0, force=True)
                except RuntimeError as exc:
                    skip_pe_guard_ok = "zero cuda pe imports" in str(exc).lower()

                # SHA-256 guard MUST still fail closed even when required=False (same-length tamper bypasses size cap)
                qfe._host_forbidden_cuda_pe = lambda _p: []
                win_host_url = f"{r2_base}/0.0.28/windows/{WIN_DLLS[13]}"
                orig_wh = srv_skip[win_host_url]
                srv_tamper = dict(srv_skip)
                srv_tamper[win_host_url] = orig_wh[:-1] + (b"X" if orig_wh[-1:] != b"X" else b"Y")
                qfe._engine_http_open = lambda u: _Resp(srv_tamper[u], u)
                try:
                    qfe.install_engine(0, force=True)
                except RuntimeError as exc:
                    skip_sha_guard_ok = "sha-256" in str(exc).lower()
            finally:
                qfe.verify_windows_authenticode = saved_auth
                qfe._host_forbidden_cuda_pe = saved_pe

    # (d) Negative fail-closed: required=True uses manifest subject_org (incl. custom casing),
    #     omitted windows_authenticode defaults to required=True + MYNDEER LLC,
    #     and legacy verify.json ALWAYS enforces Authenticode fail-closed!
    mf_req_case, urls_req_case, _ = _build_static_manifest("0.0.28")
    mf_req_case["windows_authenticode"] = {
        "required": True,
        "subject_org": "myndeer LLC",
        "require_chain": True,
        "require_timestamp": True,
    }
    mf_omitted, urls_omitted, _ = _build_static_manifest("0.0.28")
    mf_omitted.pop("windows_authenticode", None)

    req_true_refused = req_true_custom_org_ok = omitted_refused = legacy_refused = False
    with windows():
        with Env(WinRelease("0.0.18"), sm=89, machine="AMD64", plugin_version="0.0.22") as env:
            saved_auth = qfe.verify_windows_authenticode
            try:
                seen_orgs = []
                qfe.verify_windows_authenticode = lambda _p, expected_org=qfe._WINDOWS_AUTH_ORG, **_kw: (
                    seen_orgs.append(expected_org),
                    (False, "unsigned"),
                )[1]
                qfe._engine_http_open = lambda u: _Resp(urls_req_case[u], u)
                try:
                    qfe.install_engine(0, manifest=mf_req_case)
                except RuntimeError as exc:
                    req_true_refused = ("untrusted windows binary" in str(exc).lower() and seen_orgs == ["myndeer LLC"])

                seen_orgs.clear()
                qfe.verify_windows_authenticode = lambda _p, expected_org=qfe._WINDOWS_AUTH_ORG, **_kw: (
                    seen_orgs.append(expected_org),
                    ((True, "trusted") if expected_org == "myndeer LLC" else (False, "wrong org")),
                )[1]
                res_case = qfe.install_engine(0, manifest=mf_req_case)
                req_true_custom_org_ok = (
                    res_case is not None
                    and res_case["version"] == "0.0.28"
                    and env.marker("sm89", 13)["version"] == "0.0.28"
                    and seen_orgs == ["myndeer LLC", "myndeer LLC"]
                )

                # Omitted windows_authenticode defaults fail-closed to required=True + MYNDEER LLC
                seen_orgs.clear()
                qfe.verify_windows_authenticode = lambda _p, expected_org=qfe._WINDOWS_AUTH_ORG, **_kw: (
                    seen_orgs.append(expected_org),
                    (False, "unsigned"),
                )[1]
                qfe._engine_http_open = lambda u: _Resp(urls_omitted[u], u)
                try:
                    qfe.install_engine(0, manifest=mf_omitted, force=True)
                except RuntimeError as exc:
                    omitted_refused = ("untrusted windows binary" in str(exc).lower() and seen_orgs == [qfe._WINDOWS_AUTH_ORG])
            finally:
                qfe.verify_windows_authenticode = saved_auth

        # Retired legacy version.json/verify.json-only mirror fails closed with zero legacy hits
        with Env(WinRelease("0.0.18"), sm=120, machine="AMD64", plugin_version="0.0.22"):
            leg_hits = []
            def _leg_open(u):
                leg_hits.append(u)
                if u.endswith(("/version.json", "/verify.json", "/sets.json")):
                    return _Resp(b'{"schema":1}', u)
                raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            qfe._engine_http_open = _leg_open
            try:
                qfe.install_engine(0, base_url="https://10.0.0.60/legacy", allow_private_mirror=True)
            except RuntimeError as exc:
                legacy_refused = ("retired" in str(exc).lower() and leg_hits == ["https://10.0.0.60/legacy/latest_manifest.json"])

    check(
        "R2-#22 signed-manifest windows_authenticode policy (required=False waiver keeps PE/SHA guards, fail-closed defaults, org casing & legacy verify.json)",
        all((
            org_ok, bad_orgs_rejected, policy_fail_closed, policy_org_ok, bad_wa_rejected,
            skip_install_ok, skip_pe_guard_ok, skip_sha_guard_ok,
            req_true_refused, req_true_custom_org_ok, omitted_refused, legacy_refused,
        )),
        (
            org_ok, bad_orgs_rejected, policy_fail_closed, policy_org_ok, bad_wa_rejected,
            skip_install_ok, skip_pe_guard_ok, skip_sha_guard_ok,
            req_true_refused, req_true_custom_org_ok, omitted_refused, legacy_refused,
        ),
    )


def main():
    print("=== PC Engine installer + resolver + zero-CUDA host guard ===")

    # 1) All 4 consumer SMs x CUDA 13 & 12: pair lands in its own folder, per-SM kernel before host, marker LAST
    for sm, gset in ((75, "sm75"), (86, "sm86"), (89, "sm89"), (120, "sm120a")):
        for major in (13, 12):
            rel = Release()
            kname = kernel_for(sm, major)
            with Env(rel, torch_major=major, driver_major=13, sm=sm) as env:
                order, real_replace = [], os.replace
                qfe.os.replace = lambda a, b: (order.append(os.path.basename(b)), real_replace(a, b))[1]
                try:
                    qfe.install_engine()
                finally:
                    qfe.os.replace = real_replace
                pair = f"0.0.14-{gset}-cu{major}"
                h = rel.files[f"0.0.14/linux/{HOSTS[major]}"]
                k = rel.files[f"0.0.14/linux/{gset}/{kname}"]
                want = {"version": "0.0.14", "set": gset, "cuda": major, "sms": [sm], "host": HOSTS[major],
                        "kernel": kname, "sha256": {HOSTS[major]: sha(h), kname: sha(k)}}
                m = env.marker(gset, major)
                ok = (env.read(pair, HOSTS[major]) == h and env.read(pair, kname) == k and m == want
                      and order == [kname, HOSTS[major], f".engine-{gset}-cu{major}.json"]
                      and env.read(HOSTS[major]) is None and not env.leftovers())
                check(f"SM {sm} x CUDA {major}: {gset} pair ({kname}), kernel before host, marker LAST", ok,
                      f"order={order} marker={m}")

    # 1b) O1 zero-CUDA host guard at install time: a host ELF linking libcudart/libcublas is REFUSED
    for leaked in ("libcudart.so.13", "libcublas.so.13"):
        rel = Release()
        with Env(rel, sm=89) as env:
            qfe._elf_needed = lambda p, leak=leaked: [leak] if ".libquantfunc.so" in os.path.basename(p) else []
            try:
                qfe.install_engine()
                msg = "installed!"
            except RuntimeError as e:
                msg = str(e)
            check(f"O1 install guard refuses host linking {leaked} (zero CUDA DT_NEEDED required)",
                  "zero CUDA DT_NEEDED" in msg and env.marker() is None and not env.leftovers(), msg[:80])

    # 2) Server SMs (80/90/100/103) and unsupported SMs (61/87/110/121) are REFUSED (consumer 4-SM scope O6)
    rel_with_server = Release(sets={**CONSUMER_SETS, "sm80": [80], "sm90a": [90], "sm100a": [100], "sm103a": [103]})
    refused_sms = {}
    for sm in (61, 80, 87, 90, 100, 103, 110, 121):
        with Env(rel_with_server, sm=sm) as env:
            try:
                qfe.install_engine()
                refused_sms[sm] = "installed!"
            except qfe.EngineNotInstallable as e:
                refused_sms[sm] = f"SM {sm // 10}.{sm % 10}" in str(e) and not env.pairs()
    check("O6 consumer-only scope: server SMs (80/90/100/103) and unsupported SMs (61/87/110/121) are refused",
          all(v is True for v in refused_sms.values()), refused_sms)

    # 2b) Old driver / CPU torch / non-x86_64
    rel = Release()
    with Env(rel, torch_major=13, driver_major=12) as env:
        try:
            qfe.install_engine()
            check("driver older than torch CUDA installs nothing", False, "installed!")
        except qfe.EngineNotInstallable as e:
            check("driver older than torch CUDA installs nothing", "update the driver" in str(e) and not rel.fetched)
    rel = Release()
    with Env(rel, torch_major=None, driver_major=12) as env:
        try:
            qfe.install_engine()
            got = "installed"
        except qfe.EngineNotInstallable as e:
            got = str(e)
        check("torch CUDA unknown: nothing installed", "CUDA build of PyTorch" in got and not rel.fetched)
    rel = Release()
    with Env(rel, machine="aarch64") as env:
        try:
            qfe.install_engine()
            got_arm = "installed!"
        except qfe.EngineNotInstallable as e:
            got_arm = str(e)
        try:
            qfe.check_engine_update()
            got_chk = "checked!"
        except qfe.EngineNotInstallable as e:
            got_chk = str(e)
        check("aarch64 machine installs/checks nothing and fails closed with arch detail",
              "aarch64" in got_arm and "aarch64" in got_chk and not rel.fetched and not env.pairs(),
              (got_arm, got_chk))

    # 3) Signed manifest validation replaces legacy sets.json validation (missing/traversal/schema)
    rel = Release(sets=None)
    with Env(rel) as env:
        bad_mf = rel._build_signed_doc("0.0.14", "0.0.08")
        bad_mf["sets"] = {"../x": [89]}
        # validate_engine_manifest checks set keys when resolving download plans; reject traversal set key
        plan_err = False
        try:
            qfe.resolve_manifest_download_plan(bad_mf, plat_key="linux", major=13, gpu_set="../x")
        except (ValueError, qfe.EngineNotInstallable):
            plan_err = True
        check("traversal gpu_set refused by resolve_manifest_download_plan", plan_err)
    res = {}
    for label, schema in (("schema 1", 1), ("float 2.0", 2.0)):
        bad_mf = Release()._build_signed_doc("0.0.14", "0.0.08")
        bad_mf["schema"] = schema
        try:
            qfe.validate_engine_manifest(bad_mf, require_hashes=True)
            res[label] = "accepted!"
        except ValueError:
            res[label] = True
    check("signed manifest schema != int 2 refused", res == {"schema 1": True, "float 2.0": True}, res)

    # 4) Present + matching: nothing re-downloaded
    rel = Release()
    with Env(rel) as env:
        qfe.install_engine()
        rel.fetched.clear()
        qfe.install_engine()
        check("present + matching: nothing re-downloaded",
              rel.fetched == ["latest_manifest.json"], rel.fetched)

    # 5) Upgrade, corrupt download refusal, removing older-than-previous pair
    old = Release("0.0.14")
    with Env(old) as env:
        qfe.install_engine()
        new = Release("0.0.15")
        new.files[f"0.0.15/linux/{HOSTS[13]}"] = b"X" * len(new.files[f"0.0.15/linux/{HOSTS[13]}"])
        qfe._engine_http_open = new.open
        try:
            qfe.install_engine()
            check("corrupt download refused", False)
        except RuntimeError as e:
            check("corrupt download refused; installed pair & marker untouched",
                  "SHA-256" in str(e) and env.marker()["version"] == "0.0.14" and not env.leftovers())
        qfe._engine_http_open = Release("0.0.15").open
        qfe.install_engine()
        after15 = (env.marker()["version"], env.pairs())
        qfe._engine_http_open = Release("0.0.16").open
        qfe.install_engine()
        after16 = (env.marker()["version"], env.pairs())
        check("upgrade keeps 1 previous pair and removes older",
              after15 == ("0.0.15", ["0.0.14-sm89-cu13", "0.0.15-sm89-cu13"])
              and after16 == ("0.0.16", ["0.0.15-sm89-cu13", "0.0.16-sm89-cu13"]), f"{after15} {after16}")

    # 6) All-or-nothing on missing kernel; offline handling; traversal version; HTTPS only
    rel = Release()
    with Env(rel) as env:
        del rel.files[f"0.0.14/linux/sm89/{kernel_for(89, 13)}"]
        try:
            qfe.install_engine()
            check("missing kernel installs nothing", False)
        except (OSError, urllib.error.HTTPError):
            check("missing kernel installs nothing (no marker, no host, no temp)",
                  env.marker() is None and env.read("0.0.14-sm89-cu13", HOSTS[13]) is None and not env.leftovers())
    for installed in (True, False):
        rel = Release()
        with Env(rel) as env:
            if installed:
                qfe.install_engine()
                rel.fetched.clear()
            rel.offline = True
            if installed:
                so_p = qfe.resolve_so_path()
                check("offline with installed engine resolves cleanly with 0 network",
                      so_p == os.path.realpath(env.path("0.0.14-sm89-cu13", HOSTS[13])) and not rel.fetched)
            else:
                try:
                    qfe.resolve_so_path()
                    msg_off = "resolved!"
                except RuntimeError as e:
                    msg_off = str(e)
                check("offline without installed engine refuses with manual update command and 0 network",
                      "python update.py --engine-only" in msg_off and not rel.fetched, msg_off)
            try:
                qfe.install_engine()
                inst_err = "installed!"
            except RuntimeError as e:
                inst_err = str(e)
            check(f"manual install_engine while offline ({'installed' if installed else 'missing'}) fails closed",
                  "retired" in inst_err, inst_err)
    rel = Release()
    with Env(rel) as env:
        try:
            qfe.install_engine(version="../../../tmp/x")
            outcome = "installed!"
        except Exception as e:  # noqa: BLE001
            outcome = f"{type(e).__name__}: {e}"
        check("traversal version refused", outcome.startswith("ValueError") and not env.pairs())

    import email.message

    def _mk_http_resp(url, code=200, body=b"{}", location=None):
        hdrs = email.message.Message()
        if location is not None:
            hdrs["Location"] = location
        r = urllib.response.addinfourl(io.BytesIO(body), hdrs, url, code=code)
        r.msg = "Found" if code == 302 else "OK"
        return r

    http_calls, https_calls = [], []
    routes = {
        "https://hop.example/downgrade": (302, b"", "http://evil.example/version.json"),
        "https://hop.example/bounce": (302, b"", "http://mitm.example/mid"),
        "http://mitm.example/mid": (302, b"", "https://hop.example/ok"),
        "https://hop.example/good-redir": (302, b"", "https://hop.example/ok"),
        "https://hop.example/rel-redir": (302, b"", "/ok"),
        "https://hop.example/ok": (200, b'{"ok":true}', None),
    }

    class _StubHTTP(urllib.request.HTTPHandler):
        def http_open(self, req):
            http_calls.append(req.full_url)
            code, body, loc = routes.get(req.full_url, (200, b"PLAINTEXT", None))
            return _mk_http_resp(req.full_url, code, body, loc)

    class _StubHTTPS(urllib.request.HTTPSHandler):
        def https_open(self, req):
            https_calls.append(req.full_url)
            code, body, loc = routes.get(req.full_url, (404, b"", None))
            return _mk_http_resp(req.full_url, code, body, loc)

    real_build = urllib.request.build_opener
    try:
        def _stub_build_opener(*handlers):
            kept = [h for h in handlers if not isinstance(h, qfe._SafeHTTPSHandler)]
            return real_build(_StubHTTP, _StubHTTPS, *kept)
        urllib.request.build_opener = _stub_build_opener
        refused = []
        for url in ("http://www.modelscope.cn/x", "https://hop.example/downgrade", "https://hop.example/bounce"):
            try:
                qfe._engine_http_open(url)
                refused.append(False)
            except RuntimeError as e:
                refused.append("non-HTTPS" in str(e))
        with qfe._engine_http_open("https://hop.example/good-redir") as r1:
            good_body = r1.read()
        with qfe._engine_http_open("https://hop.example/rel-redir") as r2:
            rel_body = r2.read()
        check("hop-by-hop HTTPS guard blocks http://, 302->http, and 302->http->302->https before any plaintext request",
              refused == [True, True, True] and http_calls == []
              and good_body == b'{"ok":true}' and rel_body == b'{"ok":true}',
              f"refused={refused} http_calls={http_calls}")
    finally:
        urllib.request.build_opener = real_build

    # 7) Tampered marker ignored; float cuda rejected; reinstall-once bound; symlinked bin dir
    rel = Release()
    with Env(rel) as env:
        qfe.install_engine()
        mpath, good = env.path(".engine-sm89-cu13.json"), env.marker()
        tampered = {
            "host": dict(good, host="../../evil.so"),
            "version": dict(good, version="../../x"),
            "kernel_legacy": dict(good, kernel="libquantfunc_kernels_cuda_sm89.so"),
            "kernel_wrong_cu": dict(good, kernel="libquantfunc_kernels-12.so"),
            "kernel_traversal": dict(good, kernel="../libquantfunc_kernels.so"),
            "sha256": dict(good, sha256={good["host"]: "zz", good["kernel"]: "zz"}),
            "set": dict(good, set="sm86"),
            "cuda": dict(good, cuda=12),
            "cuda_float": dict(good, cuda=13.0),
            "sms": dict(good, sms=["89"]),
        }
        followed = [f for f, m in tampered.items()
                    if (open(mpath, "w", encoding="utf-8").write(json.dumps(m)),
                        qfe._read_marker(mpath) is not None)[1]]
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(good, f)
        cu12_mpath = env.path(".engine-sm89-cu12.json")
        with open(cu12_mpath, "w", encoding="utf-8") as f:
            json.dump(dict(good, cuda=12, host=HOSTS[12], kernel=kernel_for(89, 13),
                           sha256={HOSTS[12]: good["sha256"][HOSTS[13]],
                                   kernel_for(89, 13): good["sha256"][good["kernel"]]}), f)
        if qfe._read_marker(cu12_mpath) is not None:
            followed.append("cu12_with_cu13_kernel")
        os.remove(cu12_mpath)
        check("tampered marker (including legacy/mismatched kernel name & float cuda) ignored",
              not followed and qfe._installed_pair() == (mpath, good), followed)

        host = env.path("0.0.14-sm89-cu13", HOSTS[13])
        rel.fetched.clear()
        msg1 = qfe._engine_load_failed(host, OSError("undefined symbol: qf_x"))
        qfe._engine_load_ok(host)
        check("failed load performs 0 auto-reinstall, keeps marker, points to manual --force reinstall",
              "python update.py --engine-only --force" in msg1 and "re-downloaded" not in msg1
              and env.marker() is not None and not rel.fetched
              and not hasattr(qfe, "start_engine_install") and not hasattr(qfe, "_ENGINE_REINSTALLED"),
              msg1)

    # 8) Sidecar preloads: only non-engine DT_NEEDED sidecar preloaded (never per-SM kernel, other host, stray, backup; no libquantfunc_attention.so)
    d = tempfile.mkdtemp(prefix="qf_preload_")
    k89, k89_12 = kernel_for(89, 13), kernel_for(89, 12)
    needed = {
        HOSTS[13]: [k89, "libopencv_core.so.4.6", HOSTS[12]],
        HOSTS[12]: [k89_12, "libopencv_core.so.4.6", HOSTS[13]],
    }
    for f in (HOSTS[13], HOSTS[12], k89, k89_12, "libopencv_core.so.4.6", "libfoo.so", "libquantfunc-deadbeef.so", "notes.txt"):
        open(os.path.join(d, f), "wb").close()
    o_needed = qfe._elf_needed
    qfe._elf_needed = lambda p: needed.get(os.path.basename(p), [])
    saved = (qfe.resolve_so_path, qfe.assert_toolchain_compatible, qfe._engine_cuda_needs,
             qfe.ctypes.CDLL, qfe._bind, qfe._engine_load_ok, qfe._log_lib_fingerprint)
    calls = []
    try:
        got13 = qfe._sidecar_preloads(os.path.join(d, HOSTS[13]))
        got12 = qfe._sidecar_preloads(os.path.join(d, HOSTS[12]))
        check("sidecar preloads (cu13 & cu12): only non-engine DT_NEEDED sidecar (never kernel plugin, other host, stray)",
              got13 == ["libopencv_core.so.4.6"] and got12 == ["libopencv_core.so.4.6"], (got13, got12))
        qfe.assert_toolchain_compatible = lambda p: None
        qfe._engine_cuda_needs = lambda p: set()
        qfe.ctypes.CDLL = lambda p, mode=0: (calls.append(os.path.basename(p)), object())[1]
        qfe._bind = lambda lib: types.SimpleNamespace(qf_set_log_level=lambda level: None)
        qfe._engine_load_ok = lambda p: None
        qfe._log_lib_fingerprint = lambda lib, p, ident: None
        for host_name in (HOSTS[13], HOSTS[12]):
            calls.clear()
            qfe._LIB = None
            qfe.resolve_so_path = lambda hn=host_name: os.path.join(d, hn)
            qfe.load_lib()
            check(f"load_lib ({host_name}) preloads only non-engine sidecar before host (no libquantfunc_attention.so)",
                  calls == ["libopencv_core.so.4.6", host_name], list(calls))
    finally:
        (qfe.resolve_so_path, qfe.assert_toolchain_compatible, qfe._engine_cuda_needs,
         qfe.ctypes.CDLL, qfe._bind, qfe._engine_load_ok, qfe._log_lib_fingerprint) = saved
        qfe._elf_needed, qfe._LIB = o_needed, None
        shutil.rmtree(d, ignore_errors=True)

    # 9) Two consumer GPU classes in one folder (SM 89 + SM 86), device_idx routing, & single-arch process guard
    rel = Release()
    with Env(rel, sm={0: 89, 1: 86}) as env:
        qfe.install_engine(0)
        qfe.install_engine(1)
        resolved = {}
        for dev in (0, 1):
            qfe._ENGINE_DEVICE = dev
            folder = os.path.dirname(qfe.resolve_so_path())
            resolved[dev] = os.path.basename(folder)
        qfe._ENGINE_DEVICE = 0
        for v in ("0.0.15", "0.0.16"):
            qfe._engine_http_open = Release(v).open
            qfe.install_engine(0)
        check("two consumer GPU classes (sm89 + sm86): isolated folders & updates",
              resolved == {0: "0.0.14-sm89-cu13", 1: "0.0.14-sm86-cu13"}
              and env.marker("sm86")["version"] == "0.0.14" and "0.0.14-sm86-cu13" in env.pairs())
        got_arch = {}
        for dev in (0, 1):
            try:
                qfe.make_create_params(weights_path="/m.safetensors", device_id=dev)
                got_arch[dev] = "ok"
            except RuntimeError as e:
                got_arch[dev] = (
                    "refused"
                    if "PAR_HETEROG_SM" in str(e) and "Homogeneous GPUs" in str(e) and "SM 8.6" in str(e)
                    else str(e)
                )
        check("second GPU architecture in one process refused loudly", got_arch == {0: "ok", 1: "refused"}, got_arch)

    # 10) Local build lock, dev override, .qf_pair_id verification + real ELF section reader
    rel = Release()
    with Env(rel) as env:
        open(env.path(HOSTS[13]), "wb").write(b"LOCAL-BUILD")
        open(env.path(qfe._ENGINE_LOCAL_BUILD_LOCK), "w", encoding="utf-8").close()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ret_local = qfe.install_engine()
            chk_local = qfe.check_engine_update()
        check("locked local build survives install_engine & check_engine_update with 0 fetches",
              ret_local is None and chk_local["status"] == "local"
              and not rel.fetched and qfe.engine_install_status()[0] == "local"
              and qfe.resolve_so_path() == os.path.realpath(env.path(HOSTS[13])),
              (ret_local, chk_local))
        os.remove(env.path(qfe._ENGINE_LOCAL_BUILD_LOCK))
        os.environ[qfe._ENV_SO_OVERRIDE] = env.path(HOSTS[13])
        check("dev override takes precedence", qfe.resolve_so_path() == os.path.realpath(env.path(HOSTS[13])))
        os.environ[qfe._ENV_SO_OVERRIDE] = env.path("missing.so")
        try:
            qfe.resolve_so_path()
            missing = "loaded!"
        except RuntimeError as e:
            missing = str(e)
        check("missing override refuses loud", "not a file" in missing)
        os.environ.pop(qfe._ENV_SO_OVERRIDE)
        qfe.install_engine()
        check("unlocked bin/linux/libquantfunc.so ignored in favor of installed pair",
              qfe.resolve_so_path() == os.path.realpath(env.path("0.0.14-sm89-cu13", HOSTS[13])))

    with Env(Release(), torch_major=12, driver_major=13, sm=89) as env:
        open(env.path(qfe._ENGINE_LOCAL_BUILD_LOCK), "w", encoding="utf-8").close()
        open(env.path(HOSTS[13]), "wb").write(b"LOCAL-CU13")
        fallback_12 = qfe.resolve_so_path()
        open(env.path(HOSTS[12]), "wb").write(b"LOCAL-CU12")
        open(env.path(kernel_for(89, 12)), "wb").write(b"LOCAL-KERN-12")
        prefer_12 = qfe.resolve_so_path()
        check("local .dev_lib_lock under CUDA 12 prefers libquantfunc-12.so and falls back to libquantfunc.so when absent",
              fallback_12 == os.path.realpath(env.path(HOSTS[13]))
              and prefer_12 == os.path.realpath(env.path(HOSTS[12])), (fallback_12, prefer_12))

    rel = Release()
    k89 = kernel_for(89, 13)
    other = b"KERNEL-0.0.13-sm89-cu13"
    rel.files[f"0.0.14/linux/sm89/{k89}"] = other
    rel.manifest["linux"][f"sm89/{k89}"] = sha(other)
    rel.publish()
    with Env(rel) as env:
        try:
            qfe.install_engine()
            msg = "installed!"
        except RuntimeError as e:
            msg = str(e)
        check("mismatched .qf_pair_id installs nothing", "not one build" in msg and env.marker() is None and not env.leftovers())

    d = tempfile.mkdtemp(prefix="qf_pairid_")
    pid = "0123456789abcdef0123456789abcdef"
    cases = {"good": (mk_elf({".text": b"\x90" * 8, ".qf_pair_id": pid.encode() + b"\0"}), pid),
             "absent": (mk_elf({".text": b"\x90" * 8}), None),
             "uppercase": (mk_elf({".qf_pair_id": pid.upper().encode() + b"\0"}), None),
             "short": (mk_elf({".qf_pair_id": pid[:31].encode() + b"\0"}), None),
             "not ELF": (b"MZ" + bytes(200), None),
             "empty": (b"", None)}
    got = {}
    try:
        for label, (image, _) in cases.items():
            p = os.path.join(d, label.replace(" ", "_"))
            open(p, "wb").write(image)
            got[label] = qfe._elf_pair_id(p)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    check(".qf_pair_id real ELF section reader", got == {k: v for k, (_, v) in cases.items()}, got)

    # 11) Process-bound loaded_so_path, atomic _LIB_PATH before _LIB, concurrent single load
    rel = Release()
    saved = (qfe.assert_toolchain_compatible, qfe.ctypes.CDLL, qfe._bind, qfe._LIB, qfe._LIB_PATH, qfe._FINGERPRINT_PENDING)
    try:
        with Env(rel) as env:
            qfe.install_engine()
            qfe._LIB = qfe._LIB_PATH = None
            qfe.assert_toolchain_compatible = lambda p: None
            qfe.ctypes.CDLL = lambda p, mode=0: object()
            qfe._bind = lambda lib: types.SimpleNamespace(qf_set_log_level=lambda level: None)
            first = qfe.load_lib()
            loaded = qfe.loaded_so_path()
            qfe._engine_http_open = Release("0.0.15").open
            qfe.install_engine()
            moved = qfe.resolve_so_path()
            check("loaded_so_path stays pinned after background upgrade",
                  loaded == os.path.realpath(env.path("0.0.14-sm89-cu13", HOSTS[13]))
                  and moved == os.path.realpath(env.path("0.0.15-sm89-cu13", HOSTS[13]))
                  and qfe.loaded_so_path() == loaded and qfe.load_lib() is first)
            calls_c, got_c = [], []
            slow_real = qfe.resolve_so_path

            def slow_resolve():
                calls_c.append(threading.get_ident())
                time.sleep(0.1)
                return slow_real()
            qfe.resolve_so_path = slow_resolve
            qfe._LIB = qfe._LIB_PATH = None
            try:
                ts = [threading.Thread(target=lambda: got_c.append(qfe.load_lib())) for _ in range(4)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
            finally:
                qfe.resolve_so_path = slow_real
            check("concurrent first load_lib resolves once and shares one handle",
                  len(calls_c) == 1 and len(got_c) == 4 and all(g is got_c[0] for g in got_c))
    finally:
        (qfe.assert_toolchain_compatible, qfe.ctypes.CDLL, qfe._bind, qfe._LIB, qfe._LIB_PATH,
         qfe._FINGERPRINT_PENDING) = saved

    # 12) Disk tamper detected at resolve_so_path (0 auto-download); CUDA 13 -> 12 -> 13 coexistence
    rel = Release()
    with Env(rel) as env:
        qfe.install_engine()
        rel.fetched.clear()
        with open(env.path("0.0.14-sm89-cu13", kernel_for(89, 13)), "ab") as f:
            f.write(b"x")
        try:
            qfe.resolve_so_path()
            msg = "loaded!"
        except RuntimeError as e:
            msg = str(e)
        check("disk tamper refused at resolve_so_path, marker dropped, offline_corrupt, 0 downloads",
              "does not match the SHA-256" in msg and "python update.py --engine-only --force" in msg
              and env.marker() is None and qfe.engine_install_status()[0] == "offline_corrupt"
              and not rel.fetched, msg)

    with Env(Release(), sm=89) as env:
        qfe.install_engine()
        qfe._torch_cuda_major = lambda: 12
        qfe.install_engine()
        both_m = (env.marker("sm89", 13) is not None, env.marker("sm89", 12) is not None)
        qfe._torch_cuda_major = lambda: 13
        before = len(env.release.fetched)
        qfe.install_engine()
        refetched = [f for f in env.release.fetched[before:] if f.endswith(".so")]
        check("torch CUDA 13 -> 12 -> 13 keeps both markers and re-downloads nothing",
              both_m == (True, True) and not refetched
              and os.path.relpath(qfe.resolve_so_path(), env.dir) == f"0.0.14-sm89-cu13/{HOSTS[13]}")

    # 13) Windows: all 4 consumer SMs x CUDA 13/12 (zero-CUDA host + per-SM kernel DLL), O1 PE guard, lock wait/error
    got, want = {}, {}
    for sm, gset in ((75, "sm75"), (86, "sm86"), (89, "sm89"), (120, "sm120a")):
        for major, dll in WIN_DLLS.items():
            rel = WinRelease()
            kname = kernel_for(sm, major, win=True)
            with windows() as ms, Env(rel, torch_major=major, driver_major=13, sm=sm, machine="AMD64") as env:
                m = qfe.install_engine() or {}
                folder = f"0.0.14-{gset}-cu{major}"
                got[(sm, major)] = (m.get("set"), m.get("host"), m.get("kernel"),
                                    os.path.relpath(qfe.resolve_so_path(), env.dir), ms.calls, env.leftovers())
                want[(sm, major)] = (gset, dll, kname, f"{folder}/{dll}", [("nblck", 1), ("unlock", 1)], [])
    check("Windows: all 4 consumer SMs x CUDA 13/12 install zero-CUDA host + per-SM kernel DLL, lock, and resolve",
          got == want, {k: v for k, v in got.items() if v != want[k]} or "all 8")
    with windows(), Env(WinRelease(), torch_major=13, sm=89, machine="AMD64") as env:
        o_pe = qfe._pe_imports
        qfe._pe_imports = lambda p: ["cudart64_13.dll"] if ".quantfunc.dll" in os.path.basename(p) else []
        try:
            qfe.install_engine()
            win_o1 = "installed!"
        except RuntimeError as e:
            win_o1 = str(e)
        finally:
            qfe._pe_imports = o_pe
        check("Windows O1 install guard refuses quantfunc.dll importing cudart64_13.dll",
              "zero CUDA PE imports" in win_o1 and env.marker("sm89", 13) is None and not env.leftovers(), win_o1[:80])

    real_sleep, slept = qfe.time.sleep, []
    qfe.time.sleep = slept.append
    try:
        with windows() as ms, Env(WinRelease(), torch_major=12, sm=89, machine="AMD64") as env:
            ms.fail = [_errno.EACCES, _errno.EACCES]
            waited = (qfe.install_engine() or {}).get("set"), [c[0] for c in ms.calls], slept[:]
        with windows() as ms, Env(WinRelease(), torch_major=12, sm=89, machine="AMD64") as env:
            ms.fail = [_errno.EINVAL]
            try:
                qfe.install_engine()
                non_eacces = False
            except OSError as e:
                non_eacces = e.errno == _errno.EINVAL and not env.pairs()
    finally:
        qfe.time.sleep = real_sleep
    check("Windows install lock waits only on EACCES and fails loudly on EINVAL",
          waited == ("sm89", ["nblck", "nblck", "nblck", "unlock"], [1, 1]) and non_eacces)

    # 14) Signed manifest rejects path traversal in asset filenames (legacy add-on path retired)
    bad_rel_doc = Release()._build_signed_doc("0.0.14", "0.0.08")
    bad_rel_doc["platforms"]["linux"]["cuda_majors"]["13"]["host"]["filename"] = "../escape.so"
    try:
        qfe.validate_engine_manifest(bad_rel_doc, require_hashes=True)
        trav_ok = False
    except ValueError:
        trav_ok = True
    check("signed manifest rejects traversal filename", trav_ok)

    # 15) Canonical 0.0.18 signed-manifest layout (cu13 & cu12): download paths, SHA-256, zero-CUDA host, real .qf_pair_id
    good_names = ("libquantfunc_kernels.so", "libquantfunc_kernels-12.so")
    bad_names = ("libquantfunc_kernels_cuda_sm89.so", "../libquantfunc_kernels.so",
                 "sm89/libquantfunc_kernels.so", "libquantfunc_kernels-13.so",
                 "libquantfunc_kernels.dll", "libquantfunc.so", "libquantfunc_attention.so")
    check("_ENGINE_KERNEL_RE accepts canonical 0.0.17/0.0.18 Linux names and rejects unexpected/traversal",
          all(qfe._ENGINE_KERNEL_RE.fullmatch(n) for n in good_names)
          and not any(qfe._ENGINE_KERNEL_RE.fullmatch(n) for n in bad_names))

    for major, hname, kname in ((13, "libquantfunc.so", "libquantfunc_kernels.so"),
                                (12, "libquantfunc-12.so", "libquantfunc_kernels-12.so")):
        pid = sha(f"0.0.18-cu{major}".encode())[:32]
        other_pid = sha(f"0.0.18-other-cu{major}".encode())[:32]
        elf_h = mk_elf({".text": b"\x90" * 8, ".qf_pair_id": pid.encode() + b"\0"})
        elf_k = mk_elf({".text": b"\xc3" * 8, ".qf_pair_id": pid.encode() + b"\0"})
        elf_k_mismatch = mk_elf({".text": b"\xc3" * 8, ".qf_pair_id": other_pid.encode() + b"\0"})
        elf_k_nopid = mk_elf({".text": b"\xc3" * 8})

        rel = Release("0.0.18")
        rel.files[f"0.0.18/linux/{hname}"] = elf_h
        rel.files[f"0.0.18/linux/sm89/{kname}"] = elf_k
        rel.manifest["linux"][hname] = sha(elf_h)
        rel.manifest["linux"][f"sm89/{kname}"] = sha(elf_k)
        rel.publish()
        with Env(rel, torch_major=major, driver_major=13, sm=89) as env:
            qfe._elf_pair_id = env._saved["_elf_pair_id"]
            m = qfe.install_engine()
            want_fetched = ["latest_manifest.json", f"0.0.18/linux/{hname}", f"0.0.18/linux/sm89/{kname}"]
            pair = f"0.0.18-sm89-cu{major}"
            check(f"0.0.18 cu{major}: exact download, SHA-256, zero-CUDA host, real .qf_pair_id",
                  rel.fetched == want_fetched and m["host"] == hname and m["kernel"] == kname
                  and env.read(pair, hname) == elf_h and env.read(pair, kname) == elf_k
                  and qfe._pair_intact(m) and env.marker("sm89", major) == m, rel.fetched)

        for target_label, rel_path in (("host", f"0.0.18/linux/{hname}"), ("kernel", f"0.0.18/linux/sm89/{kname}")):
            bad_rel = Release("0.0.18")
            bad_rel.files[f"0.0.18/linux/{hname}"] = elf_h
            bad_rel.files[f"0.0.18/linux/sm89/{kname}"] = elf_k
            bad_rel.manifest["linux"][hname] = sha(elf_h)
            bad_rel.manifest["linux"][f"sm89/{kname}"] = sha(elf_k)
            bad_rel.publish()
            bad_rel.files[rel_path] = b"X" * len(bad_rel.files[rel_path])
            with Env(bad_rel, torch_major=major, driver_major=13, sm=89) as env:
                qfe._elf_pair_id = env._saved["_elf_pair_id"]
                try:
                    qfe.install_engine()
                    msg = "installed!"
                except RuntimeError as e:
                    msg = str(e)
                check(f"0.0.18 cu{major}: tampered {target_label} SHA-256 refused",
                      "SHA-256" in msg and env.marker("sm89", major) is None and not env.leftovers(), msg[:80])

        leak_rel = Release("0.0.18")
        leak_rel.files[f"0.0.18/linux/{hname}"] = elf_h
        leak_rel.files[f"0.0.18/linux/sm89/{kname}"] = elf_k
        leak_rel.manifest["linux"][hname] = sha(elf_h)
        leak_rel.manifest["linux"][f"sm89/{kname}"] = sha(elf_k)
        leak_rel.publish()
        with Env(leak_rel, torch_major=major, driver_major=13, sm=89) as env:
            qfe._elf_pair_id = env._saved["_elf_pair_id"]
            qfe._elf_needed = lambda p, hn=hname, m=major: [f"libcudart.so.{m}"] if f".{hn}." in os.path.basename(p) else []
            try:
                qfe.install_engine()
                msg = "installed!"
            except RuntimeError as e:
                msg = str(e)
            check(f"0.0.18 cu{major}: zero-CUDA host guard refuses {hname} linking libcudart.so.{major}",
                  "zero CUDA DT_NEEDED" in msg and env.marker("sm89", major) is None and not env.leftovers(), msg[:80])

        for pid_label, bad_k in (("mismatched", elf_k_mismatch), ("missing", elf_k_nopid)):
            pid_rel = Release("0.0.18")
            pid_rel.files[f"0.0.18/linux/{hname}"] = elf_h
            pid_rel.files[f"0.0.18/linux/sm89/{kname}"] = bad_k
            pid_rel.manifest["linux"][hname] = sha(elf_h)
            pid_rel.manifest["linux"][f"sm89/{kname}"] = sha(bad_k)
            pid_rel.publish()
            with Env(pid_rel, torch_major=major, driver_major=13, sm=89) as env:
                qfe._elf_pair_id = env._saved["_elf_pair_id"]
                try:
                    qfe.install_engine()
                    msg = "installed!"
                except RuntimeError as e:
                    msg = str(e)
                check(f"0.0.18 cu{major}: real ELF {pid_label} .qf_pair_id refused",
                      "not one build" in msg and env.marker("sm89", major) is None and not env.leftovers(), msg[:80])

    # Legacy cu13/ subdir or cross-CUDA fallback is retired; verify signed manifest rejects missing kernel entry
    cu12_missing_doc = Release("0.0.18")._build_signed_doc("0.0.18", "0.0.08")
    del cu12_missing_doc["platforms"]["linux"]["cuda_majors"]["12"]["kernels"]["sm89"]
    with Env(Release("0.0.18"), torch_major=12, sm=89) as env:
        qfe._engine_http_open = lambda u: _Resp(_make_signed_envelope(cu12_missing_doc, _TEST_REL_SEED), u)
        try:
            qfe.install_engine()
            msg = "installed!"
        except (qfe.EngineNotInstallable, RuntimeError) as e:
            msg = str(e)
        check("cu12 without sm89 kernel entry refused (never falls back to cu13)",
              "no sm89 entry" in msg.lower() and env.marker("sm89", 12) is None and not env.pairs(), msg[:80])

    # 16) T1: POSIX umask 0002 fresh install hardens bin_dir, pair, host, kernel, and .part pre-replace
    old_umask = os.umask(0o002)
    try:
        rel_u = Release()
        with Env(rel_u, sm=89) as env:
            os.chmod(env.dir, 0o775)
            pre_modes, real_replace = [], os.replace
            qfe.os.replace = lambda a, b: (
                pre_modes.append((os.path.basename(b), os.stat(a).st_mode & 0o777)),
                real_replace(a, b),
            )[1]
            try:
                qfe.install_engine()
            finally:
                qfe.os.replace = real_replace
            pair = "0.0.14-sm89-cu13"
            kname = kernel_for(89, 13)
            mpath = env.path(".engine-sm89-cu13.json")
            modes_ok = (
                (os.stat(env.dir).st_mode & 0o777) == 0o755
                and (os.stat(env.path(pair)).st_mode & 0o777) == 0o755
                and (os.stat(env.path(pair, HOSTS[13])).st_mode & 0o777) == 0o755
                and (os.stat(env.path(pair, kname)).st_mode & 0o777) == 0o755
                and (os.stat(mpath).st_mode & 0o777) == 0o644
                and pre_modes == [(kname, 0o755), (HOSTS[13], 0o755), (".engine-sm89-cu13.json", 0o644)]
            )
            check("T1a umask 0002: fresh install hardens dir/.so to 0755, marker to 0644, .part pre-replace",
                  modes_ok, pre_modes)
    finally:
        os.umask(old_umask)

    # 17) T2: 0775/0664 self-heal on skip branch & resolve_so_path; _harden_posix_mode O_NOFOLLOW/OSError/nt; symlink fail-closed
    rel_heal = Release()
    with Env(rel_heal, sm=89) as env:
        qfe.install_engine()
        pair = "0.0.14-sm89-cu13"
        kname = kernel_for(89, 13)
        mpath = env.path(".engine-sm89-cu13.json")
        os.chmod(env.path(pair), 0o775)
        for fn in (HOSTS[13], kname):
            os.chmod(env.path(pair, fn), 0o664)
        os.chmod(mpath, 0o664)
        rel_heal.fetched.clear()
        qfe.install_engine()
        skip_healed = (
            not any(f.endswith(".so") for f in rel_heal.fetched)
            and (os.stat(env.path(pair)).st_mode & 0o777) == 0o755
            and all((os.stat(env.path(pair, fn)).st_mode & 0o777) == 0o755 for fn in (HOSTS[13], kname))
            and (os.stat(mpath).st_mode & 0o777) == 0o644
        )
        check("T2a already-matching skip branch heals 0775/0664 dir/.so/marker with 0 binary fetches",
              skip_healed, rel_heal.fetched)

        os.chmod(env.dir, 0o775)
        os.chmod(env.path(pair), 0o775)
        os.chmod(env.path(pair, HOSTS[13]), 0o664)
        os.chmod(env.path(pair, kname), 0o664)
        qfe.resolve_so_path()
        res_healed = (
            (os.stat(env.dir).st_mode & 0o777) == 0o755
            and (os.stat(env.path(pair)).st_mode & 0o777) == 0o755
            and (os.stat(env.path(pair, HOSTS[13])).st_mode & 0o777) == 0o755
            and (os.stat(env.path(pair, kname)).st_mode & 0o777) == 0o755
        )
        check("T2b offline resolve_so_path heals managed 0775/0664 dirs & .so to 0755", res_healed)

        # _harden_posix_mode O_NOFOLLOW symlink refusal, OSError swallow, Windows no-op
        sym_target = os.path.join(env.parent, "sym_target.so")
        open(sym_target, "wb").write(b"X")
        os.chmod(sym_target, 0o664)
        sym_link = os.path.join(env.parent, "sym_link.so")
        os.symlink(sym_target, sym_link)
        qfe._harden_posix_mode(sym_link, 0o755)
        sym_untouched = (os.stat(sym_target).st_mode & 0o777) == 0o664

        saved_fchmod, saved_name, saved_open = qfe.os.fchmod, qfe.os.name, qfe.os.open
        try:
            qfe.os.fchmod = lambda fd, mode: (_ for _ in ()).throw(PermissionError("ro fs"))
            qfe._harden_posix_mode(sym_target, 0o755)
            ro_ok = True
        except OSError:
            ro_ok = False
        finally:
            qfe.os.fchmod = saved_fchmod

        open_calls = []
        try:
            qfe.os.name = "nt"
            qfe.os.open = lambda *a, **k: (open_calls.append(a), saved_open(*a, **k))[1]
            qfe._harden_posix_mode(sym_target, 0o755)
            nt_noop = open_calls == []
        finally:
            qfe.os.name = saved_name
            qfe.os.open = saved_open
        check("T2c _harden_posix_mode refuses symlink via O_NOFOLLOW, swallows OSError, no-op on Windows",
              sym_untouched and ro_ok and nt_noop, (sym_untouched, ro_ok, nt_noop))

    # Symlinked bin_dir and symlinked pair dir must fail closed
    with Env(Release(), sm=89) as env:
        real_bin = os.path.join(env.parent, "real_bin")
        shutil.move(env.dir, real_bin)
        os.symlink(real_bin, env.dir)
        sym_bin_errs = []
        for fn in (qfe.install_engine, qfe.resolve_so_path):
            try:
                fn()
                sym_bin_errs.append("ok!")
            except RuntimeError as e:
                sym_bin_errs.append("refusing symlinked engine bin" in str(e))
        check("T2d symlinked bin_dir rejected fail-closed by install_engine & resolve_so_path",
              sym_bin_errs == [True, True] and not qfe.has_ready_so(), sym_bin_errs)

    with Env(Release(), sm=89) as env:
        qfe.install_engine()
        pair_path = env.path("0.0.14-sm89-cu13")
        real_pair = os.path.join(env.parent, "real_pair")
        shutil.move(pair_path, real_pair)
        os.symlink(real_pair, pair_path)
        sym_pair_errs = []
        for fn in (qfe.install_engine, qfe.resolve_so_path):
            try:
                fn()
                sym_pair_errs.append("ok!")
            except RuntimeError as e:
                sym_pair_errs.append("refusing symlinked engine pair" in str(e))
        check("T2e symlinked pair dir rejected fail-closed by install_engine & resolve_so_path",
              sym_pair_errs == [True, True] and not qfe.has_ready_so(), sym_pair_errs)

    # 18) T3: Non-managed paths (QF_NATIVE_SO_PATH, .dev_lib_lock, QF_KERNEL_PLUGIN_DIR) ZERO chmod/fchmod
    with Env(Release(), sm=89) as env:
        unm_dir = os.path.join(env.parent, "unmanaged")
        os.makedirs(unm_dir, exist_ok=True)
        os.chmod(unm_dir, 0o775)
        unm_host = os.path.join(unm_dir, HOSTS[13])
        unm_kern = os.path.join(unm_dir, kernel_for(89, 13))
        open(unm_host, "wb").write(b"UNM-HOST")
        open(unm_kern, "wb").write(b"UNM-KERN")
        os.chmod(unm_host, 0o664)
        os.chmod(unm_kern, 0o664)
        os.chmod(env.dir, 0o775)
        dev_host = env.path(HOSTS[13])
        open(dev_host, "wb").write(b"DEV-HOST")
        os.chmod(dev_host, 0o664)
        open(env.path(qfe._ENGINE_LOCAL_BUILD_LOCK), "w", encoding="utf-8").close()

        chmod_log = []
        real_chmod, real_fchmod = qfe.os.chmod, qfe.os.fchmod
        qfe.os.chmod = lambda p, m: (chmod_log.append(("chmod", p, m)), real_chmod(p, m))[1]
        qfe.os.fchmod = lambda fd, m: (chmod_log.append(("fchmod", fd, m)), real_fchmod(fd, m))[1]
        saved_kdir = os.environ.get(qfe._ENV_KERNEL_PLUGIN_DIR)
        try:
            os.environ[qfe._ENV_SO_OVERRIDE] = unm_host
            r1 = qfe.resolve_so_path()
            os.environ.pop(qfe._ENV_SO_OVERRIDE, None)

            r2 = qfe.resolve_so_path()

            os.environ[qfe._ENV_KERNEL_PLUGIN_DIR] = unm_dir
            r3 = qfe._select_kernel_plugin(unm_host)

            unm_ok = (
                chmod_log == []
                and r1 == os.path.realpath(unm_host)
                and r2 == os.path.realpath(dev_host)
                and r3 == unm_kern
                and (os.stat(unm_dir).st_mode & 0o777) == 0o775
                and (os.stat(unm_host).st_mode & 0o777) == 0o664
                and (os.stat(unm_kern).st_mode & 0o777) == 0o664
                and (os.stat(env.dir).st_mode & 0o777) == 0o775
                and (os.stat(dev_host).st_mode & 0o777) == 0o664
            )
            check("T3 unmanaged paths (QF_NATIVE_SO_PATH, .dev_lib_lock, QF_KERNEL_PLUGIN_DIR): 0 chmod/fchmod calls",
                  unm_ok, chmod_log)
        finally:
            qfe.os.chmod, qfe.os.fchmod = real_chmod, real_fchmod
            os.environ.pop(qfe._ENV_SO_OVERRIDE, None)
            if saved_kdir is None:
                os.environ.pop(qfe._ENV_KERNEL_PLUGIN_DIR, None)
            else:
                os.environ[qfe._ENV_KERNEL_PLUGIN_DIR] = saved_kdir

    # 19) T4: Same-version SHA reinstall pre-replace failure, mid-replace rollback, and rollback failure
    def _new_sha_release(tag="v2"):
        r = Release("0.0.14")
        h2 = f"HOST-0.0.14-{tag}-cu13".encode()
        k2 = f"KERNEL-0.0.14-sm89-{tag}-cu13".encode()
        r.files[f"0.0.14/linux/{HOSTS[13]}"] = h2
        r.files[f"0.0.14/linux/sm89/{kernel_for(89, 13)}"] = k2
        r.manifest["linux"][HOSTS[13]] = sha(h2)
        r.manifest["linux"][f"sm89/{kernel_for(89, 13)}"] = sha(k2)
        r.publish()
        return r

    def _no_bak_left(env_obj):
        return not any(".part" in f or ".bak-" in f for _r, _d, fs in os.walk(env_obj.dir) for f in fs)

    with Env(Release("0.0.14"), sm=89) as env:
        qfe.install_engine()
        pair = "0.0.14-sm89-cu13"
        kname = kernel_for(89, 13)
        orig_h = env.read(pair, HOSTS[13])
        orig_k = env.read(pair, kname)
        orig_m = env.marker()

        # Pre-replace failure (tampered SHA on new download) preserves old files & marker verbatim
        bad_r = _new_sha_release("badsha")
        bad_r.files[f"0.0.14/linux/{HOSTS[13]}"] = b"X" * len(bad_r.files[f"0.0.14/linux/{HOSTS[13]}"])
        qfe._engine_http_open = bad_r.open
        try:
            qfe.install_engine()
            msg = "installed!"
        except RuntimeError as e:
            msg = str(e)
        check("T4a same-version pre-replace failure preserves old binaries & marker",
              "existing installation was preserved" in msg
              and env.read(pair, HOSTS[13]) == orig_h
              and env.read(pair, kname) == orig_k
              and env.marker() == orig_m
              and _no_bak_left(env), msg[:100])

        # Mid-replace failure: os.replace(host) fails AFTER os.replace(kernel) succeeded
        qfe._engine_http_open = _new_sha_release("midhost").open
        real_replace = qfe.os.replace

        def _fail_host_replace(src, dst):
            if os.path.basename(dst) == HOSTS[13] and ".part" in os.path.basename(src):
                raise OSError("injected host replace failure")
            return real_replace(src, dst)

        qfe.os.replace = _fail_host_replace
        try:
            qfe.install_engine()
            msg = "installed!"
        except RuntimeError as e:
            msg = str(e)
        finally:
            qfe.os.replace = real_replace
        check("T4b mid-replace os.replace(host) failure rolls back kernel & preserves marker",
              "existing installation was preserved" in msg
              and env.read(pair, HOSTS[13]) == orig_h
              and env.read(pair, kname) == orig_k
              and env.marker() == orig_m
              and _no_bak_left(env), msg[:100])

        # Mid-replace failure: _claim() fails AFTER BOTH kernel and host were replaced
        qfe._engine_http_open = _new_sha_release("midclaim").open
        real_write = qfe._engine_write_file

        def _fail_claim_write(path, data):
            if os.path.basename(path) == ".engine-sm89-cu13.json":
                raise OSError("injected claim failure")
            return real_write(path, data)

        qfe._engine_write_file = _fail_claim_write
        try:
            qfe.install_engine()
            msg = "installed!"
        except RuntimeError as e:
            msg = str(e)
        finally:
            qfe._engine_write_file = real_write
        check("T4c mid-replace _claim() failure rolls back both kernel & host and preserves marker",
              "existing installation was preserved" in msg
              and env.read(pair, HOSTS[13]) == orig_h
              and env.read(pair, kname) == orig_k
              and env.marker() == orig_m
              and _no_bak_left(env), msg[:100])

        # Rollback failure: os.replace(host) fails AND restoring kernel backup fails -> removes stale marker
        qfe._engine_http_open = _new_sha_release("rbfail").open

        def _fail_host_and_rollback(src, dst):
            if os.path.basename(dst) == HOSTS[13] and ".part" in os.path.basename(src):
                raise OSError("injected host replace failure")
            if ".bak-" in os.path.basename(src):
                raise OSError("injected rollback failure")
            return real_replace(src, dst)

        qfe.os.replace = _fail_host_and_rollback
        try:
            qfe.install_engine()
            msg = "installed!"
        except RuntimeError as e:
            msg = str(e)
        finally:
            qfe.os.replace = real_replace
        check("T4d rollback failure deletes stale marker and never claims preserved",
              "rollback failed; stale marker removed" in msg
              and "existing installation was preserved" not in msg
              and env.marker() is None
              and _no_bak_left(env), msg[:120])

    # Fresh-install (bak is None) mid-replace failure removes half-installed kernel and leaves no marker
    with Env(Release("0.0.14"), sm=89) as env:
        real_replace = qfe.os.replace

        def _fail_fresh_host_replace(src, dst):
            if os.path.basename(dst) == HOSTS[13] and ".part" in os.path.basename(src):
                raise OSError("injected fresh host replace failure")
            return real_replace(src, dst)

        qfe.os.replace = _fail_fresh_host_replace
        try:
            qfe.install_engine()
            fresh_rb = False
        except OSError as e:
            fresh_rb = "injected fresh host replace failure" in str(e)
        finally:
            qfe.os.replace = real_replace
        pair_dir = env.path("0.0.14-sm89-cu13")
        leftover = os.listdir(pair_dir) if os.path.isdir(pair_dir) else []
        check("T4e fresh-install mid-replace removes half-installed kernel & leaves no marker",
              fresh_rb and leftover == [] and env.marker() is None and _no_bak_left(env),
              (fresh_rb, leftover, env.marker()))

    # 20) T8: Real (unmocked) has_ready_so(device_id) 6+ paths & headless heterogeneous multi-GPU load_lib(device_id=1)
    with Env(Release(), sm={0: 89, 1: 86}) as env:
        qfe.install_engine(1)  # only sm86 installed
        saved_lib = (qfe._LIB, qfe._LIB_PATH, qfe._FINGERPRINT_PENDING, qfe._ENGINE_DEVICE,
                     qfe._engine_platform, qfe.assert_toolchain_compatible, qfe._engine_cuda_needs,
                     qfe.ctypes.CDLL, qfe._bind, qfe._engine_load_ok, qfe._log_lib_fingerprint)
        try:
            qfe._LIB = object()
            p_loaded = qfe.has_ready_so() is True
            qfe._LIB = None

            os.environ[qfe._ENV_SO_OVERRIDE] = env.path("does_not_exist.so")
            p_override_miss = qfe.has_ready_so(device_id=1) is False
            os.environ[qfe._ENV_SO_OVERRIDE] = env.path("0.0.14-sm86-cu13", HOSTS[13])
            p_override_hit = qfe.has_ready_so(device_id=1) is True
            os.environ.pop(qfe._ENV_SO_OVERRIDE, None)

            orig_plat = qfe._engine_platform
            qfe._engine_platform = lambda: None
            p_plat_none_miss = qfe.has_ready_so(device_id=1) is False
            local_p = env.path(HOSTS[13])
            open(local_p, "wb").write(b"LOCAL")
            p_plat_none_hit = qfe.has_ready_so(device_id=1) is True
            os.remove(local_p)
            qfe._engine_platform = orig_plat

            lock_p = env.path(qfe._ENGINE_LOCAL_BUILD_LOCK)
            open(lock_p, "w", encoding="utf-8").close()
            p_lock_miss = qfe.has_ready_so(device_id=1) is False
            local_p = env.path(HOSTS[13])
            open(local_p, "wb").write(b"LOCAL")
            p_lock_hit = qfe.has_ready_so(device_id=1) is True
            os.remove(local_p)
            os.remove(lock_p)

            p_dev0 = qfe.has_ready_so(device_id=0) is False
            p_dev1 = qfe.has_ready_so(device_id=1) is True

            # Tamper sm86 kernel -> has_ready_so returns False, NEVER deletes marker, NEVER fetches
            env.release.fetched.clear()
            k86_path = env.path("0.0.14-sm86-cu13", kernel_for(86, 13))
            orig_k86 = open(k86_path, "rb").read()
            open(k86_path, "wb").write(b"TAMPERED")
            p_tamper = qfe.has_ready_so(device_id=1) is False
            p_no_side_fx = env.marker("sm86") is not None and env.release.fetched == []
            open(k86_path, "wb").write(orig_k86)

            # OSError inside probe -> False
            orig_bindir = qfe._engine_bin_dir
            qfe._engine_bin_dir = lambda: (_ for _ in ()).throw(OSError("io fail"))
            p_oserr = qfe.has_ready_so(device_id=1) is False
            qfe._engine_bin_dir = orig_bindir

            check("T8a real has_ready_so all paths (loaded, override-miss/hit, plat-none, lock-miss/hit, multi-gpu, tamper, OSError)",
                  all((p_loaded, p_override_miss, p_override_hit, p_plat_none_miss, p_plat_none_hit,
                       p_lock_miss, p_lock_hit, p_dev0, p_dev1, p_tamper, p_no_side_fx, p_oserr)),
                  (p_loaded, p_override_miss, p_override_hit, p_plat_none_miss, p_plat_none_hit,
                   p_lock_miss, p_lock_hit, p_dev0, p_dev1, p_tamper, p_no_side_fx, p_oserr))

            # Headless heterogeneous multi-GPU load_lib(device_id=1) when _ENGINE_DEVICE == 0
            qfe._ENGINE_DEVICE = 0
            qfe._LIB = qfe._LIB_PATH = None
            qfe.assert_toolchain_compatible = lambda p: None
            qfe._engine_cuda_needs = lambda p: set()
            loaded_paths = []
            qfe.ctypes.CDLL = lambda p, mode=0: (loaded_paths.append(p), object())[1]
            qfe._bind = lambda lib: types.SimpleNamespace(qf_set_log_level=lambda level: None)
            qfe._engine_load_ok = lambda p: None
            qfe._log_lib_fingerprint = lambda lib, p, ident: None

            qfe.load_lib(device_id=1)
            dev1_ok = (
                qfe._ENGINE_DEVICE == 1
                and len(loaded_paths) == 1
                and os.path.basename(os.path.dirname(loaded_paths[0])) == "0.0.14-sm86-cu13"
            )

            # Failure rollback of _ENGINE_DEVICE when load_lib(device_id=1) raises
            qfe._LIB = qfe._LIB_PATH = None
            qfe._ENGINE_DEVICE = 0
            qfe.ctypes.CDLL = lambda p, mode=0: (_ for _ in ()).throw(OSError("dlopen fail"))
            try:
                qfe.load_lib(device_id=1)
                rb_ok = False
            except RuntimeError:
                rb_ok = qfe._ENGINE_DEVICE == 0
            check("T8b multi-GPU load_lib(device_id=1) resolves sm86 and rolls back _ENGINE_DEVICE on error",
                  dev1_ok and rb_ok, (dev1_ok, rb_ok, loaded_paths, qfe._ENGINE_DEVICE))
        finally:
            os.environ.pop(qfe._ENV_SO_OVERRIDE, None)
            (qfe._LIB, qfe._LIB_PATH, qfe._FINGERPRINT_PENDING, qfe._ENGINE_DEVICE,
             qfe._engine_platform, qfe.assert_toolchain_compatible, qfe._engine_cuda_needs,
             qfe.ctypes.CDLL, qfe._bind, qfe._engine_load_ok, qfe._log_lib_fingerprint) = saved_lib

    # 21) T19: Exact 35-symbol qf_capi.py standalone & package re-export verification
    capi_spec = importlib.util.spec_from_file_location("qf_capi_check", os.path.join(_PLUGIN, "qf_capi.py"))
    capi_mod = importlib.util.module_from_spec(capi_spec)
    capi_spec.loader.exec_module(capi_mod)
    pkg_tmp = types.ModuleType("qf_pkg_capi_test")
    pkg_tmp.__path__ = [_PLUGIN]
    sys.modules[pkg_tmp.__name__] = pkg_tmp
    try:
        pkg_qfe = __import__(f"{pkg_tmp.__name__}.qf_engine", fromlist=["qf_engine"])
        all_35 = list(capi_mod.__all__)
        check("T19 qf_capi exposes exact 35 symbols across standalone & package qf_engine plus library_identity",
              len(all_35) == 35
              and all(hasattr(qfe, s) and hasattr(pkg_qfe, s) for s in all_35)
              and callable(getattr(qfe, "library_identity", None))
              and callable(getattr(pkg_qfe, "library_identity", None)),
              (len(all_35), [s for s in all_35 if not (hasattr(qfe, s) and hasattr(pkg_qfe, s))]))
    finally:
        sys.modules.pop(pkg_tmp.__name__, None)
        sys.modules.pop(f"{pkg_tmp.__name__}.qf_engine", None)
        sys.modules.pop(f"{pkg_tmp.__name__}.qf_capi", None)

    # 22) T20: Same-version marker matches remote verify.json, but file on disk is corrupted OR missing -> install_engine self-heals;
    #     AND symlinked pair_have dir is refused BEFORE _sha256_of is ever called.
    rel_heal = Release("0.0.14")
    with Env(rel_heal, sm=89) as env:
        qfe.install_engine()
        pair = "0.0.14-sm89-cu13"
        orig_k = env.read(pair, kernel_for(89, 13))
        # (a) Corrupt kernel on disk while marker JSON still matches remote verify.json
        with open(env.path(pair, kernel_for(89, 13)), "wb") as f:
            f.write(b"CORRUPTED-ON-DISK")
        rel_heal.fetched.clear()
        qfe.install_engine()
        healed_corrupt = (
            env.read(pair, kernel_for(89, 13)) == orig_k
            and qfe._pair_intact(env.marker("sm89", 13))
            and f"0.0.14/linux/sm89/{kernel_for(89, 13)}" in rel_heal.fetched
        )
        # (b) Delete kernel on disk while marker JSON still matches remote verify.json
        os.remove(env.path(pair, kernel_for(89, 13)))
        rel_heal.fetched.clear()
        qfe.install_engine()
        healed_missing = (
            env.read(pair, kernel_for(89, 13)) == orig_k
            and qfe._pair_intact(env.marker("sm89", 13))
            and f"0.0.14/linux/sm89/{kernel_for(89, 13)}" in rel_heal.fetched
        )
        # (c) Symlinked pair_have dir MUST be refused BEFORE _sha256_of reads any file
        real_pair = env.path(pair)
        moved_pair = os.path.join(env.dir, "elsewhere-pair")
        shutil.move(real_pair, moved_pair)
        os.symlink(moved_pair, real_pair)
        sha_calls = []
        orig_sha = qfe._sha256_of
        def _spy_sha(p):
            sha_calls.append(p)
            return orig_sha(p)
        qfe._sha256_of = _spy_sha
        sym_refused = False
        try:
            qfe.install_engine()
        except RuntimeError as e:
            sym_refused = "symlink" in str(e).lower()
        finally:
            qfe._sha256_of = orig_sha
        check("T20 install_engine self-heals corrupted/missing disk files and refuses symlink pair before hashing",
              healed_corrupt and healed_missing and sym_refused and len(sha_calls) == 0,
              (healed_corrupt, healed_missing, sym_refused, sha_calls))

    # 23) T21: Windows locked-DLL rename-aside, stale cleanup, non-Windows/fresh-install guards, and fail-closed rollback
    def _win_rel_bytes(hdata, kdata, addons=None):
        _ = addons
        wr = WinRelease("0.0.18")
        wr.files["0.0.18/windows/quantfunc.dll"] = hdata
        wr.files["0.0.18/windows/sm120a/libquantfunc_kernels.dll"] = kdata
        wr.manifest["win32"]["quantfunc.dll"] = sha(hdata)
        wr.manifest["win32"]["sm120a/libquantfunc_kernels.dll"] = sha(kdata)
        wr.publish()
        return wr

    # (a) Non-Windows PermissionError on os.replace MUST NOT rename aside
    rel_lin_perm = Release("0.0.14")
    with Env(rel_lin_perm, sm=89) as env:
        qfe.install_engine()
        pair = "0.0.14-sm89-cu13"
        os.remove(env.path(pair, kernel_for(89, 13)))
        real_replace = os.replace
        def lin_perm(src, dst):
            if os.path.basename(dst) == HOSTS[13]:
                raise PermissionError(13, "POSIX EACCES", dst)
            return real_replace(src, dst)
        qfe.os.replace = lin_perm
        lin_perm_refused = False
        try:
            qfe.install_engine()
        except (PermissionError, RuntimeError) as e:
            lin_perm_refused = "PermissionError" in str(e) or isinstance(e, PermissionError)
        finally:
            qfe.os.replace = real_replace
        no_stale_linux = not any(".stale-" in fn for fn in os.listdir(env.path(pair)))
        check("T21a Linux PermissionError does not trigger Windows rename-aside",
              lin_perm_refused and no_stale_linux, (lin_perm_refused, no_stale_linux))

    with windows():
        # (b) Windows fresh install (dst does not exist) PermissionError MUST NOT rename aside
        wrel_fresh = _win_rel_bytes(b"MZ-HOST-F", b"MZ-KERN-F")
        with Env(wrel_fresh, sm=120, torch_major=13, driver_major=13, machine="AMD64") as env:
            real_replace = os.replace
            def fresh_perm(src, dst):
                if os.path.basename(dst) == "libquantfunc_kernels.dll":
                    raise PermissionError(13, "WinError 5 fresh", dst)
                return real_replace(src, dst)
            qfe.os.replace = fresh_perm
            fresh_perm_raised = False
            try:
                qfe.install_engine()
            except PermissionError:
                fresh_perm_raised = True
            finally:
                qfe.os.replace = real_replace
            check("T21b Windows fresh-install PermissionError (no existing dst) propagates without rename-aside",
                  fresh_perm_raised, fresh_perm_raised)

        # (c) Positive rename-aside with locked stale survivor, legitimate add-on containing '.stale-',
        #     stale symlink/dir immunity, skip-branch & update-branch cleanup, and locked-stale OSError tolerance
        wrel1 = _win_rel_bytes(b"MZ-HOST-V1", b"MZ-KERN-V1")
        with Env(wrel1, sm=120, torch_major=13, driver_major=13, machine="AMD64") as env:
            qfe.install_engine()
            pair = "0.0.18-sm120a-cu13"
            pair_dir = env.path(pair)
            marker_path = os.path.join(env.dir, ".engine-sm120a-cu13.json")
            with open(os.path.join(pair_dir, "helper.stale-1.dll"), "wb") as af:
                af.write(b"ADDON-OK")

            wrel2 = _win_rel_bytes(b"MZ-HOST-V2", b"MZ-KERN-V2")
            qfe._engine_http_open = wrel2.open
            real_replace = os.replace
            real_remove = os.remove
            seen_perm = {"count": 0}
            locked_stales = set()

            def win_locked_replace(src, dst):
                if os.path.exists(dst) and os.path.basename(dst) in ("quantfunc.dll", "libquantfunc_kernels.dll"):
                    seen_perm["count"] += 1
                    raise PermissionError(13, "WinError 5 locked DLL", dst)
                return real_replace(src, dst)

            def block_stale_remove(p):
                if ".stale-" in os.path.basename(p):
                    locked_stales.add(os.path.basename(p))
                    raise PermissionError(13, "WinError 5 still mapped", p)
                return real_remove(p)

            qfe.os.replace = win_locked_replace
            qfe.os.remove = block_stale_remove
            try:
                qfe.install_engine()
            finally:
                qfe.os.replace = real_replace
                qfe.os.remove = real_remove
            # Create an unrelated symlink & dir matching stale regex to confirm _cleanup_stale ignores both
            victim_file = os.path.join(env.dir, "outside-victim.bin")
            with open(victim_file, "wb") as vf:
                vf.write(b"KEEP")
            stale_sym = os.path.join(pair_dir, ".quantfunc.dll.stale-999-abcdef01")
            os.symlink(victim_file, stale_sym)
            stale_sub = os.path.join(pair_dir, ".quantfunc.dll.stale-998-abcdef02")
            os.makedirs(stale_sub, exist_ok=True)

            win_rename_ok = (
                seen_perm["count"] == 2
                and len(locked_stales) == 2
                and env.read(pair, "quantfunc.dll") == b"MZ-HOST-V2"
                and env.read(pair, "libquantfunc_kernels.dll") == b"MZ-KERN-V2"
                and env.read(pair, "helper.stale-1.dll") == b"ADDON-OK"
                and qfe._pair_intact(env.marker("sm120a", 13))
            )

            # Skip branch while stale files still locked -> tolerates OSError; then unlocked -> cleans only real stale files
            qfe.os.remove = block_stale_remove
            try:
                qfe.install_engine()
            finally:
                qfe.os.remove = real_remove
            still_has_locked = all(os.path.exists(os.path.join(pair_dir, s)) for s in locked_stales)
            qfe.install_engine()
            skip_cleaned_ok = (
                still_has_locked
                and not any(os.path.exists(os.path.join(pair_dir, s)) for s in locked_stales)
                and os.path.exists(os.path.join(pair_dir, "helper.stale-1.dll"))
                and os.path.exists(victim_file)
                and os.path.islink(stale_sym)
                and os.path.isdir(stale_sub)
            )
            os.unlink(stale_sym)
            os.rmdir(stale_sub)

            # Update branch cleans pre-existing unlocked stale file
            pre_stale = os.path.join(pair_dir, ".quantfunc.dll.stale-777-deadbeef")
            with open(pre_stale, "wb") as sf:
                sf.write(b"OLD-STALE")
            wrel2b = _win_rel_bytes(b"MZ-HOST-V2B", b"MZ-KERN-V2B")
            qfe._engine_http_open = wrel2b.open
            qfe.install_engine()
            update_cleaned_ok = (
                not os.path.exists(pre_stale)
                and env.read(pair, "quantfunc.dll") == b"MZ-HOST-V2B"
                and env.read(pair, "helper.stale-1.dll") == b"ADDON-OK"
            )

            # (d) Negative rollback 1: kernel renamed aside, then host fails -> restores kernel V2B
            wrel3 = _win_rel_bytes(b"MZ-HOST-V3", b"MZ-KERN-V3")
            qfe._engine_http_open = wrel3.open
            def win_fail_host_after_kernel_stale(src, dst):
                if os.path.basename(dst) == "libquantfunc_kernels.dll" and os.path.exists(dst):
                    raise PermissionError(13, "WinError 5 locked kernel", dst)
                if os.path.basename(dst) == "quantfunc.dll":
                    raise OSError("disk full on host")
                return real_replace(src, dst)
            qfe.os.replace = win_fail_host_after_kernel_stale
            rb1_ok = False
            try:
                qfe.install_engine()
            except RuntimeError as e:
                rb1_ok = "existing installation was preserved" in str(e)
            finally:
                qfe.os.replace = real_replace
            rb1_ok = rb1_ok and env.read(pair, "quantfunc.dll") == b"MZ-HOST-V2B" and env.read(pair, "libquantfunc_kernels.dll") == b"MZ-KERN-V2B"

            # (e) Negative rollback 2: BOTH kernel & host renamed aside, then _claim fails -> restores BOTH
            orig_claim = qfe._claim
            def fail_claim(*args, **kwargs):
                raise OSError("simulated claim failure")
            qfe.os.replace = win_locked_replace
            qfe._claim = fail_claim
            rb2_ok = False
            try:
                qfe.install_engine()
            except RuntimeError as e:
                rb2_ok = "existing installation was preserved" in str(e)
            finally:
                qfe.os.replace = real_replace
                qfe._claim = orig_claim
            rb2_ok = rb2_ok and env.read(pair, "quantfunc.dll") == b"MZ-HOST-V2B" and env.read(pair, "libquantfunc_kernels.dll") == b"MZ-KERN-V2B"

            # (f) Negative rollback 3: rename dst->stale succeeds, retry replace fails, outer rollback restores dst
            retry_calls = {"k": 0}
            def fail_retry_replace(src, dst):
                if os.path.basename(dst) == "libquantfunc_kernels.dll":
                    retry_calls["k"] += 1
                    if retry_calls["k"] == 1:
                        raise PermissionError(13, "WinError 5 locked", dst)
                    raise OSError("AV locked .part on retry")
                return real_replace(src, dst)
            qfe.os.replace = fail_retry_replace
            rb3_ok = False
            try:
                qfe.install_engine()
            except RuntimeError as e:
                rb3_ok = "existing installation was preserved" in str(e)
            finally:
                qfe.os.replace = real_replace
            rb3_ok = rb3_ok and env.read(pair, "libquantfunc_kernels.dll") == b"MZ-KERN-V2B" and os.path.exists(marker_path)

            # (g) Negative rollback 4 (fail-closed): rename dst->stale succeeds, retry replace fails, AND rename(stale,dst) fails
            #     MUST set rollback_failed=True, remove marker, and NEVER claim "existing installation was preserved"!
            retry_calls["k"] = 0
            real_rename = os.rename
            def fail_restore_rename(src, dst):
                if ".stale-" in os.path.basename(src):
                    raise OSError("simulated restore rename failure")
                return real_rename(src, dst)
            qfe.os.replace = fail_retry_replace
            qfe.os.rename = fail_restore_rename
            rb4_ok = False
            try:
                qfe.install_engine()
            except RuntimeError as e:
                msg = str(e)
                rb4_ok = ("rollback failed" in msg) and ("existing installation was preserved" not in msg)
            finally:
                qfe.os.replace = real_replace
                qfe.os.rename = real_rename
            rb4_ok = rb4_ok and (not os.path.exists(marker_path))

            check("T21c-g Windows rename-aside, stale cleanup, add-on preservation & fail-closed rollback all pass",
                  win_rename_ok and skip_cleaned_ok and update_cleaned_ok and rb1_ok and rb2_ok and rb3_ok and rb4_ok,
                  (win_rename_ok, skip_cleaned_ok, update_cleaned_ok, rb1_ok, rb2_ok, rb3_ok, rb4_ok))

    # 24) C09: Shipped bin/{linux,windows}/version.json & signed-manifest min_comfy_version compatibility matrix
    shipped_ver = {}
    for plat_dir in ("linux", "windows"):
        vpath = os.path.join(_PLUGIN, "bin", plat_dir, "version.json")
        with open(vpath, encoding="utf-8") as vf:
            shipped_ver[plat_dir] = json.load(vf)
    check("C09 shipped bin/{linux,windows}/version.json equal {'comfy': '0.0.26'}",
          shipped_ver == {"linux": {"comfy": "0.0.26"}, "windows": {"comfy": "0.0.26"}}, shipped_ver)

    rel27 = Release("0.0.28", plugin_req="0.0.08")
    e2e_lin27 = {}
    for major in (13, 12):
        for pver in ("0.0.25", "0.0.09", "0.0.08"):
            with Env(rel27, torch_major=major, driver_major=major, sm=89, plugin_version=pver) as env:
                qfe.install_engine()
                e2e_lin27[(pver, major)] = env.marker("sm89", major)["version"]
        with Env(rel27, torch_major=major, driver_major=major, sm=89, plugin_version="0.0.07") as env:
            try:
                qfe.install_engine()
                e2e_lin27[("0.0.07", major)] = "installed!"
            except RuntimeError as exc:
                e2e_lin27[("0.0.07", major)] = type(exc).__name__
    check("C09 Linux install_engine: 0.0.25, 0.0.09 & 0.0.08 install 0.0.28, 0.0.07 refuses (cu12/cu13)",
          all(e2e_lin27[(p, m)] == "0.0.28" for p in ("0.0.25", "0.0.09", "0.0.08") for m in (13, 12))
          and all(e2e_lin27[("0.0.07", m)] == "EngineNotInstallable" for m in (13, 12)), e2e_lin27)

    with windows():
        wr27 = WinRelease("0.0.28", plugin_req="0.0.08")
        e2e_win27 = {}
        for major in (13, 12):
            for pver in ("0.0.25", "0.0.09", "0.0.08"):
                with Env(wr27, torch_major=major, driver_major=major, sm=120,
                         plugin_version=pver, machine="AMD64") as env:
                    qfe.install_engine()
                    e2e_win27[(pver, major)] = env.marker("sm120a", major)["version"]
            with Env(wr27, torch_major=major, driver_major=major, sm=120,
                     plugin_version="0.0.07", machine="AMD64") as env:
                try:
                    qfe.install_engine()
                    e2e_win27[("0.0.07", major)] = "installed!"
                except RuntimeError as exc:
                    e2e_win27[("0.0.07", major)] = type(exc).__name__
        check("C09 Windows install_engine: 0.0.25, 0.0.09 & 0.0.08 install 0.0.28, 0.0.07 refuses (cu12/cu13)",
              all(e2e_win27[(p, m)] == "0.0.28" for p in ("0.0.25", "0.0.09", "0.0.08") for m in (13, 12))
              and all(e2e_win27[("0.0.07", m)] == "EngineNotInstallable" for m in (13, 12)), e2e_win27)

    # 25) Track D5 Rev 3 (C02..C13 + M-C2/M-C2b/M-C5/M-C6):
    #     Manual-only engine updates, zero auto-pull, preflight zero-FS-side-effect validation,
    #     multi-source single-origin fallback, IP+DNS Anti-SSRF, dual-stack IPv4 fallback,
    #     HTTPS_PROXY tunnel checks, private mirror proxy bypass, atomic exclusive writes & mutants.
    import ast as _ast
    import errno as _e
    import socket as _sock

    # C02 + C03 + C06: Zero auto-pull API removal, QF_AUTO_UPDATE=0/1 deprecated no-op, missing fail-closed
    rel_c02 = Release("0.0.14")
    with Env(rel_c02, sm=89) as env:
        no_auto_syms = (
            not hasattr(qfe, "start_engine_install")
            and not hasattr(qfe, "_auto_update_enabled")
            and not hasattr(qfe, "_ENGINE_REINSTALLED")
        )
        # Missing engine with QF_AUTO_UPDATE=1 still refuses offline with 0 HTTP and manual command
        os.environ[qfe._ENV_AUTO_UPDATE] = "1"
        c03_msg = ""
        try:
            qfe.resolve_so_path()
        except RuntimeError as exc:
            c03_msg = str(exc)
        c03_ok = (
            "python update.py --engine-only" in c03_msg
            and qfe._ENV_SO_OVERRIDE in c03_msg
            and "automatically" not in c03_msg.lower()
            and rel_c02.fetched == []
        )
        # QF_AUTO_UPDATE=0 is a harmless deprecated no-op: manual install_engine() still installs!
        os.environ[qfe._ENV_AUTO_UPDATE] = "0"
        m_c06 = qfe.install_engine(0)
        rel_c02.fetched.clear()
        so_c02 = qfe.resolve_so_path()
        check("C02/C03/C06 zero auto-pull symbols removed, missing fails closed, QF_AUTO_UPDATE=0 manual install succeeds",
              no_auto_syms and c03_ok and m_c06 is not None and env.marker() is not None
              and so_c02 == os.path.realpath(env.path("0.0.14-sm89-cu13", HOSTS[13]))
              and rel_c02.fetched == [],
              (no_auto_syms, c03_msg, rel_c02.fetched))

    # C03b: qfe.load_lib(device_id=1) offline missing & corrupt end-to-end fails closed, 0 HTTP, rolls back _ENGINE_DEVICE
    rel_c03b = Release("0.0.14")
    saved_lib_pair = (qfe._LIB, qfe._LIB_PATH)
    try:
        with Env(rel_c03b, sm={0: 89, 1: 86}) as env:
            qfe._LIB = qfe._LIB_PATH = None
            qfe._ENGINE_DEVICE = 0
            msg_miss = ""
            try:
                qfe.load_lib(device_id=1)
            except RuntimeError as exc:
                msg_miss = str(exc)
            dev_after_miss = qfe._ENGINE_DEVICE
            # Install dev 1 then corrupt it
            qfe.install_engine(1)
            rel_c03b.fetched.clear()
            with open(env.path("0.0.14-sm86-cu13", HOSTS[13]), "wb") as fh:
                fh.write(b"CORRUPT-HOST")
            msg_corrupt = ""
            try:
                qfe.load_lib(device_id=1)
            except RuntimeError as exc:
                msg_corrupt = str(exc)
            dev_after_corrupt = qfe._ENGINE_DEVICE
            check("C03b load_lib(device_id=1) offline missing/corrupt fails closed with 0 HTTP and restores _ENGINE_DEVICE",
                  "python update.py --engine-only" in msg_miss
                  and "SHA-256" in msg_corrupt and "python update.py --engine-only --force" in msg_corrupt
                  and rel_c03b.fetched == []
                  and dev_after_miss == 0 and dev_after_corrupt == 0,
                  (msg_miss, msg_corrupt, dev_after_miss, dev_after_corrupt, rel_c03b.fetched))
    finally:
        qfe._LIB, qfe._LIB_PATH = saved_lib_pair

    # C04 + C05: Runtime tamper state consistency (2 consecutive calls) + _engine_load_failed keeps marker
    def _run_c04_scenario(resolve_fn=None):
        rel_c4 = Release("0.0.14")
        with Env(rel_c4, sm=89) as env:
            qfe.install_engine(0)
            rel_c4.fetched.clear()
            host_p = env.path("0.0.14-sm89-cu13", HOSTS[13])
            with open(host_p, "rb") as fh:
                orig_b = bytearray(fh.read())
            orig_b[0] ^= 0xFF
            with open(host_p, "wb") as fh:
                fh.write(bytes(orig_b))
            ready_before = qfe.has_ready_so(0)
            marker_after_probe = env.marker()
            fn = resolve_fn or qfe.resolve_so_path
            msg1 = msg2 = ""
            try:
                fn()
            except RuntimeError as exc:
                msg1 = str(exc)
            marker_after_1 = env.marker()
            st1 = qfe.engine_install_status()
            try:
                fn()
            except RuntimeError as exc:
                msg2 = str(exc)
            return {
                "ready_before": ready_before,
                "marker_after_probe": marker_after_probe,
                "marker_after_1": marker_after_1,
                "st1": st1,
                "msg1": msg1,
                "msg2": msg2,
                "fetched": list(rel_c4.fetched),
            }

    def _c04_passes(res):
        return (
            res["ready_before"] is False
            and res["marker_after_probe"] is not None
            and res["marker_after_1"] is None
            and res["st1"][0] == "offline_corrupt"
            and "SHA-256" in res["msg1"]
            and "python update.py --engine-only --force" in res["msg1"]
            and "offline_corrupt" in res["msg2"]
            and res["fetched"] == []
        )

    c04_res = _run_c04_scenario()
    check("C04 disk tamper: has_ready_so read-only, 1st resolve drops marker & sets offline_corrupt, 2nd stays consistent, 0 HTTP",
          _c04_passes(c04_res), c04_res)

    # C07: Error messages across _bind, assert_engine_supports_cond_select, assert_engine_supports_dual_xfm
    c07_msgs = []
    with Env(Release("0.0.14"), sm=89):
        qfe.install_engine(0)
        try:
            qfe._bind(types.SimpleNamespace())
        except RuntimeError as exc:
            c07_msgs.append(str(exc))
    try:
        qfe.assert_engine_supports_cond_select(types.SimpleNamespace(qf_version=lambda: b"0.0.25"))
    except RuntimeError as exc:
        c07_msgs.append(str(exc))
    try:
        qfe.assert_engine_supports_dual_xfm(types.SimpleNamespace(qf_version=lambda: b"0.0.26"))
    except RuntimeError as exc:
        c07_msgs.append(str(exc))
    check("C07 error guidance points to manual `python update.py --engine-only` without stale auto-install wording",
          len(c07_msgs) == 3
          and all("python update.py --engine-only" in m and "auto-install" not in m.lower() for m in c07_msgs),
          c07_msgs)

    # C08 + C09: check_engine_update readonly matrix, cross-card --cuda/--sm override, driver skip, zero-FS-side-effect preflight
    rel_c08 = Release("0.0.14")
    with Env(rel_c08, torch_major=None, driver_major=None, sm=None) as env:
        # Cross-card check without local GPU/torch
        chk_missing = qfe.check_engine_update(cuda_major="cu130", sm="sm89")
        # Install explicitly with normalized strings & no local GPU
        qfe.install_engine(cuda_major="13.0", sm="8.9")
        chk_uptodate = qfe.check_engine_update(cuda_major=13, sm=89)
        # Upgrade available check (read-only)
        rel_c08_new = Release("0.0.15")
        qfe._engine_http_open = rel_c08_new.open
        chk_avail = qfe.check_engine_update(cuda_major=13, sm=89)
        marker_unchanged = env.marker("sm89", 13)["version"] == "0.0.14"
        check("C08 check_engine_update read-only matrix & cross-card --cuda/--sm lookup",
              chk_missing["status"] == "update_available" and chk_missing["installed_version"] is None
              and chk_uptodate["status"] == "up_to_date" and chk_uptodate["installed_version"] == "0.0.14"
              and chk_avail["status"] == "update_available" and chk_avail["latest_version"] == "0.0.15"
              and marker_unchanged,
              (chk_missing, chk_uptodate, chk_avail, marker_unchanged))

    # C09: Explicit cuda_major skips driver check; invalid args fail BEFORE creating non-existent bin_dir or lockfile
    rel_c09 = Release("0.0.14")
    with Env(rel_c09, torch_major=13, driver_major=12, sm=89) as env:
        # Explicit cuda_major=13 bypasses driver_major=12 block
        m_explicit = qfe.install_engine(cuda_major="cu130", sm="sm120a")
        explicit_ok = (m_explicit is not None and m_explicit["set"] == "sm120a" and m_explicit["cuda"] == 13)
        # Fresh non-existent bin_dir for zero-FS-side-effect preflight validation
        fresh_bin = os.path.join(env.parent, "nonexistent_bin_preflight")
        qfe._engine_bin_dir = lambda: fresh_bin
        rel_c09.fetched.clear()
        preflight_bad = []
        for bad_kw in (
            {"device_idx": -1},
            {"device_idx": True},
            {"sm": 100},
            {"cuda_major": 11},
            {"version": "../bad"},
            {"source": "bogus"},
            {"base_url": "http://insecure.example/engine"},
        ):
            raised_ok = False
            try:
                qfe.install_engine(**bad_kw)
            except (ValueError, qfe.EngineNotInstallable):
                raised_ok = True
            if not raised_ok or os.path.exists(fresh_bin) or rel_c09.fetched:
                preflight_bad.append((bad_kw, raised_ok, os.path.exists(fresh_bin), list(rel_c09.fetched)))
        check("C09 explicit --cuda/--sm normalization + invalid args create 0 dirs/locks/HTTP",
              explicit_ok and not preflight_bad, (explicit_ok, preflight_bad))

    # C10 + C10b: Explicit --version install/refusal + force=True reinstall + rollback on tamper
    rel_c10 = Release("0.0.14")
    rel_c10_15 = Release("0.0.15")
    rel_c10.files.update({k: v for k, v in rel_c10_15.files.items() if k != "latest_manifest.json"})
    rel_c10.extra_versions = {"0.0.15": "0.0.08", "0.0.99": "0.0.99"}
    rel_c10.files[f"0.0.99/linux/{HOSTS[13]}"] = b"HOST-0.0.99-cu13"
    rel_c10.files[f"0.0.99/linux/sm89/{kernel_for(89, 13)}"] = b"KERNEL-0.0.99-sm89-cu13"
    rel_c10.publish()
    with Env(rel_c10, sm=89) as env:
        qfe.install_engine(version="0.0.14")
        pinned_14 = env.marker()["version"] == "0.0.14"
        bad_vers = []
        for bv in ("../0.0.14", "9.9.9", "0.0.99"):
            try:
                qfe.install_engine(version=bv)
                bad_vers.append((bv, "installed!"))
            except (ValueError, qfe.EngineNotInstallable):
                pass
        # force=False skips binary download; force=True re-downloads
        rel_c10.fetched.clear()
        qfe.install_engine(version="0.0.14", force=False)
        no_redl = not any(f.endswith(".so") for f in rel_c10.fetched)
        rel_c10.fetched.clear()
        qfe.install_engine(version="0.0.14", force=True)
        did_redl = sum(1 for f in rel_c10.fetched if f.endswith(".so")) == 2
        # force=True tamper rollback preserves intact pair & marker
        orig_host_bytes = env.read("0.0.14-sm89-cu13", HOSTS[13])
        rel_c10.files[f"0.0.14/linux/{HOSTS[13]}"] = b"X" * len(rel_c10.files[f"0.0.14/linux/{HOSTS[13]}"])
        force_rolled_back = False
        try:
            qfe.install_engine(version="0.0.14", force=True)
        except RuntimeError as exc:
            force_rolled_back = (
                "SHA-256" in str(exc)
                and env.read("0.0.14-sm89-cu13", HOSTS[13]) == orig_host_bytes
                and env.marker()["version"] == "0.0.14"
                and not env.leftovers()
            )
        check("C10/C10b explicit --version pin/refusals, force=True reinstall & tamper rollback",
              pinned_14 and not bad_vers and no_redl and did_redl and force_rolled_back,
              (pinned_14, bad_vers, no_redl, did_redl, force_rolled_back))

    # C11: Dual-source R2/CN fallback (network error falls back from CN to R2 with 100% single-origin URLs; tamper & pinned source NEVER fall back)
    c11_cn_base = "https://cn-mirror.example/engine"
    c11_r2_base = qfe._ENGINE_SOURCES["r2"]
    c11_mf, c11_urls, c11_payloads = _build_static_manifest("0.0.28", r2_base=c11_r2_base, cn_base=c11_cn_base)
    cn_prefix = c11_cn_base + "/"
    r2_prefix = c11_r2_base + "/"

    def _run_c11_fallback(tamper_primary=False, source="auto", mirror="cn", manifest_install_fn=None):
        cn_hits, r2_hits = [], []
        primary_is_r2 = (mirror in (None, "global")) and source != "cn"

        def _router(url):
            for is_primary, prefix, hits, label in (
                (not primary_is_r2, cn_prefix, cn_hits, "cn"),
                (primary_is_r2, r2_prefix, r2_hits, "r2"),
            ):
                if url.startswith(prefix):
                    rel_part = url[len(prefix):]
                    hits.append(rel_part)
                    if is_primary:
                        if tamper_primary:
                            if rel_part.endswith(HOSTS[13]):
                                # Exact same byte length as real host so transfer succeeds and trips SHA-256 guard
                                return _Resp(b"X" * len(c11_payloads["linux_host"]), url)
                            return _Resp(c11_urls[url], url)
                        raise urllib.error.URLError(f"{label} timeout")
                    return _Resp(c11_urls[url], url)
            raise AssertionError(f"unexpected url: {url}")

        with Env(Release("0.0.28"), sm=89, plugin_version="0.0.22") as env:
            qfe._engine_http_open = _router
            saved_mf_inst = qfe._install_pair_from_manifest
            saved_sleep = qfe.time.sleep
            qfe.time.sleep = lambda _t: None
            if manifest_install_fn is not None:
                qfe._install_pair_from_manifest = manifest_install_fn
            err = None
            try:
                qfe.install_engine(0, source=source, mirror=mirror, manifest=c11_mf)
            except Exception as exc:  # noqa: BLE001
                err = exc
            finally:
                qfe._install_pair_from_manifest = saved_mf_inst
                qfe.time.sleep = saved_sleep
            return {
                "cn_hits": cn_hits,
                "r2_hits": r2_hits,
                "marker": env.marker(),
                "err": type(err).__name__ + ":" + str(err) if err else None,
            }

    c11_auto = _run_c11_fallback(tamper_primary=False, source="auto", mirror="cn")
    c11_tamper = _run_c11_fallback(tamper_primary=True, source="auto", mirror="cn")
    c11_pinned = _run_c11_fallback(tamper_primary=False, source="cn", mirror="cn")
    c11_global_tamper = _run_c11_fallback(tamper_primary=True, source="auto", mirror="global")
    check("C11 source=auto falls back cn->r2 on URLError; tamper & pinned source=cn never fall back",
          c11_auto["err"] is None
          and len(c11_auto["cn_hits"]) >= 1
          and any(h.endswith(HOSTS[13]) for h in c11_auto["r2_hits"])
          and any(h.endswith(kernel_for(89, 13)) for h in c11_auto["r2_hits"])
          and c11_tamper["err"] is not None and "SHA-256" in c11_tamper["err"] and c11_tamper["r2_hits"] == []
          and c11_pinned["err"] is not None and c11_pinned["r2_hits"] == []
          and c11_global_tamper["err"] is not None and "SHA-256" in c11_global_tamper["err"] and c11_global_tamper["cn_hits"] == [],
          (c11_auto, c11_tamper, c11_pinned, c11_global_tamper))

    # C12: IP + DNS Anti-SSRF + dual-stack IPv6->IPv4 fallback + HTTPS_PROXY tunnel + private mirror ProxyHandler({})
    blocked_default_urls = (
        "http://example.com/engine",
        "https://user:pass@example.com/engine",
        "https://example.com/engine?foo=1",
        "https://example.com/engine#frag",
        "https://localhost/engine",
        "https://mirror.local/engine",
        "https://host.internal/engine",
        "https://metadata.google.internal/engine",
        "https://127.0.0.1/engine",
        "https://[::1]/engine",
        "https://169.254.169.254/latest/meta-data",
        "https://100.100.100.200/latest/meta-data",
        "https://100.64.0.1/engine",
        "https://[::ffff:127.0.0.1]/engine",
        "https://[::ffff:100.100.100.200]/engine",
        "https://[2002:a9fe:a9fe::1]/engine",
        "https://10.0.0.1/engine",
        "https://[fc00::1]/engine",
        "https://2130706433/engine",
        "https://0x7f000001/engine",
    )
    ssrf_missed = []
    for bad_u in blocked_default_urls:
        try:
            qfe.validate_https_url(bad_u, allow_private_mirror=False)
            ssrf_missed.append(bad_u)
        except ValueError:
            pass

    # Private mirror allows RFC1918 & 127.0.0.1 over HTTPS, NEVER IMDS or HTTP
    priv_ok = True
    for ok_u in ("https://10.0.0.5/engine", "https://127.0.0.1:8443/engine"):
        try:
            qfe.validate_https_url(ok_u, allow_private_mirror=True)
        except ValueError:
            priv_ok = False
    for still_bad in (
        "http://10.0.0.5/engine",
        "https://169.254.169.254/engine",
        "https://100.100.100.200/engine",
        "https://[fd00:ec2::254]/engine",
    ):
        try:
            qfe.validate_https_url(still_bad, allow_private_mirror=True)
            priv_ok = False
        except ValueError:
            pass

    # DNS Anti-SSRF + Dual-stack [AAAA, A] fallback + HTTPS_PROXY tunnel checks
    orig_getaddrinfo = _sock.getaddrinfo
    orig_socket = _sock.socket
    orig_http_connect = qfe.http.client.HTTPConnection.connect
    try:
        # (a) DNS returning blocked IP or mixed [public, private] aborts with 0 TCP connects
        dns_bad_ok = True
        for dns_ips in (["127.0.0.1"], ["169.254.169.254"], ["100.100.100.200"],
                        ["::ffff:100.100.100.200"], ["8.8.8.8", "10.0.0.5"]):
            tcp_calls = []
            _sock.getaddrinfo = lambda h, p, type=0, _ips=dns_ips: [
                (_sock.AF_INET6 if ":" in ip else _sock.AF_INET, _sock.SOCK_STREAM, 6, "", (ip, p))
                for ip in _ips
            ]
            _sock.socket = lambda *a, **k: (tcp_calls.append(1), None)[1]
            conn = qfe._SafeHTTPSConnection("pub.example.com", 443, allow_private_mirror=False)
            try:
                conn.connect()
                dns_bad_ok = False
            except RuntimeError:
                if tcp_calls:
                    dns_bad_ok = False

        # (b) Dual-stack [AAAA, A] fallback: IPv6 fails ENETUNREACH -> IPv4 succeeds & SNI == host
        attempts, wrapped_sni = [], []
        _sock.getaddrinfo = lambda h, p, type=0: [
            (_sock.AF_INET6, _sock.SOCK_STREAM, 6, "", ("2606:4700::1", p, 0, 0)),
            (_sock.AF_INET, _sock.SOCK_STREAM, 6, "", ("93.184.216.34", p)),
        ]

        class _FakeSock:
            def __init__(self, fam, stype, proto):
                self.fam = fam
                self.closed = False

            def settimeout(self, t):
                pass

            def setsockopt(self, *a):
                pass

            def connect(self, sa):
                attempts.append(sa[0])
                if self.fam == _sock.AF_INET6:
                    raise OSError(_e.ENETUNREACH, "network unreachable")

            def close(self):
                self.closed = True

        _sock.socket = lambda fam, stype, proto=0: _FakeSock(fam, stype, proto)
        conn_ds = qfe._SafeHTTPSConnection("cdn.example.com", 443, allow_private_mirror=False)
        conn_ds._context = types.SimpleNamespace(
            wrap_socket=lambda s, server_hostname=None: (wrapped_sni.append(server_hostname), s)[1]
        )
        conn_ds.connect()
        dualstack_ok = (attempts == ["2606:4700::1", "93.184.216.34"] and wrapped_sni == ["cdn.example.com"])

        # (c) HTTPS_PROXY tunnel: allows public tunnel target (even via 127.0.0.1 proxy) with SNI=tunnel_host; blocks private/IMDS target
        proxy_conns, proxy_sni = [], []
        _sock.getaddrinfo = lambda h, p, type=0: [(_sock.AF_INET, _sock.SOCK_STREAM, 6, "", ("140.82.121.4", p))]
        qfe.http.client.HTTPConnection.connect = lambda self_c: (proxy_conns.append((self_c.host, self_c._tunnel_host)), setattr(self_c, "sock", object()))
        conn_px = qfe._SafeHTTPSConnection("127.0.0.1", 7890, allow_private_mirror=False)
        conn_px.set_tunnel("github.com", 443)
        conn_px._context = types.SimpleNamespace(
            wrap_socket=lambda s, server_hostname=None: (proxy_sni.append(server_hostname), s)[1]
        )
        conn_px.connect()
        proxy_pub_ok = (proxy_conns == [("127.0.0.1", "github.com")] and proxy_sni == ["github.com"])

        proxy_blocked_ok = True
        for bad_tgt in ("169.254.169.254", "100.100.100.200", "10.0.0.5"):
            proxy_conns.clear()
            c_bad = qfe._SafeHTTPSConnection("127.0.0.1", 7890, allow_private_mirror=False)
            c_bad.set_tunnel(bad_tgt, 443)
            try:
                c_bad.connect()
                proxy_blocked_ok = False
            except RuntimeError:
                if proxy_conns:
                    proxy_blocked_ok = False

        # (d) allow_private_mirror=True passes ProxyHandler({}) into build_opener
        seen_handlers = []
        orig_bo = urllib.request.build_opener
        try:
            class _DummyOpener:
                def open(self, u, timeout=0):
                    return _Resp(b"{}", u)

            def _capture_bo(*hs):
                seen_handlers.extend(hs)
                return _DummyOpener()

            urllib.request.build_opener = _capture_bo
            with qfe._private_mirror_scope(True):
                with qfe._engine_http_open("https://10.0.0.5/engine/version.json"):
                    pass
        finally:
            urllib.request.build_opener = orig_bo
        proxy_bypass_ok = any(isinstance(h, urllib.request.ProxyHandler) and h.proxies == {} for h in seen_handlers)
        # (e) RFC 2544 TUN Fake-IP (198.18.0.0/15, e.g. Clash/Mihomo/sing-box):
        # allowed ONLY when resolved via DNS for a validated public hostname (both direct TUN and HTTPS_PROXY),
        # while IP literal https://198.18.0.192/... and IPv6-mapped ::ffff:198.18.0.192 remain fail-closed rejected.
        fake_tun_attempts, fake_tun_sni = [], []
        _sock.getaddrinfo = lambda h, p, type=0: [(_sock.AF_INET, _sock.SOCK_STREAM, 6, "", ("198.18.0.192", p))]

        class _FakeTunSock:
            def __init__(self, fam, stype, proto=0):
                pass
            def settimeout(self, t):
                pass
            def setsockopt(self, *a):
                pass
            def connect(self, sa):
                fake_tun_attempts.append(sa[0])
            def close(self):
                pass

        _sock.socket = lambda fam, stype, proto=0: _FakeTunSock(fam, stype, proto)
        conn_tun = qfe._SafeHTTPSConnection("releases.quantfunc.com", 443, allow_private_mirror=False)
        conn_tun._context = types.SimpleNamespace(
            wrap_socket=lambda s, server_hostname=None: (fake_tun_sni.append(server_hostname), s)[1]
        )
        conn_tun.connect()
        proxy_conns.clear()
        proxy_sni.clear()
        conn_tun_px = qfe._SafeHTTPSConnection("127.0.0.1", 7891, allow_private_mirror=False)
        conn_tun_px.set_tunnel("releases.quantfunc.com", 443)
        conn_tun_px._context = types.SimpleNamespace(
            wrap_socket=lambda s, server_hostname=None: (proxy_sni.append(server_hostname), s)[1]
        )
        conn_tun_px.connect()
        fake_ip_literal_blocked = False
        try:
            qfe.validate_https_url("https://198.18.0.192/engine/latest_manifest.json", allow_private_mirror=False)
        except ValueError:
            fake_ip_literal_blocked = True
        fake_ip_default_blocked = False
        try:
            qfe._assert_allowed_ip(qfe.ipaddress.ip_address("198.18.0.192"), allow_private_mirror=False)
        except ValueError:
            fake_ip_default_blocked = True
        fake_ip_v6mapped_blocked = False
        _sock.getaddrinfo = lambda h, p, type=0: [
            (_sock.AF_INET6, _sock.SOCK_STREAM, 6, "", ("::ffff:198.18.0.192", p, 0, 0))
        ]
        try:
            qfe._resolve_and_validate_host_ips("releases.quantfunc.com", 443, allow_private_mirror=False)
        except RuntimeError:
            fake_ip_v6mapped_blocked = True
        fake_ip_mut_blocked = False
        _sock.getaddrinfo = lambda h, p, type=0: [(_sock.AF_INET, _sock.SOCK_STREAM, 6, "", ("198.18.0.192", p))]
        _orig_tun_net = qfe._TUN_FAKE_IP_V4
        try:
            qfe._TUN_FAKE_IP_V4 = qfe.ipaddress.IPv4Network("0.0.0.0/32")
            try:
                qfe._resolve_and_validate_host_ips("releases.quantfunc.com", 443, allow_private_mirror=False)
            except RuntimeError:
                fake_ip_mut_blocked = True
        finally:
            qfe._TUN_FAKE_IP_V4 = _orig_tun_net
        tun_fake_ip_ok = (
            fake_tun_attempts == ["198.18.0.192"]
            and fake_tun_sni == ["releases.quantfunc.com"]
            and proxy_conns == [("127.0.0.1", "releases.quantfunc.com")]
            and proxy_sni == ["releases.quantfunc.com"]
            and fake_ip_literal_blocked
            and fake_ip_default_blocked
            and fake_ip_v6mapped_blocked
            and fake_ip_mut_blocked
        )
    finally:
        _sock.getaddrinfo = orig_getaddrinfo
        _sock.socket = orig_socket
        qfe.http.client.HTTPConnection.connect = orig_http_connect

    check("C12 IP+DNS Anti-SSRF, dual-stack IPv6->IPv4 fallback, HTTPS_PROXY tunnel, RFC2544 TUN Fake-IP & private mirror",
          not ssrf_missed and priv_ok and dns_bad_ok and dualstack_ok
          and proxy_pub_ok and proxy_blocked_ok and proxy_bypass_ok and tun_fake_ip_ok,
          (ssrf_missed, priv_ok, dns_bad_ok, dualstack_ok, proxy_pub_ok, proxy_blocked_ok, proxy_bypass_ok, tun_fake_ip_ok))

    # C12b: Parent bin/ symlink refusal + atomic containment checks
    rel_c12b = Release("0.0.14")
    with Env(rel_c12b, sm=89) as env:
        real_root = os.path.join(env.parent, "real_parent_root")
        os.makedirs(os.path.join(real_root, "linux"))
        link_parent = os.path.join(env.parent, "symlinked_bin_parent")
        os.symlink(real_root, link_parent)
        qfe._engine_bin_dir = lambda: os.path.join(link_parent, "linux")
        sym_inst_refused = sym_res_refused = False
        try:
            qfe.install_engine(0)
        except RuntimeError as exc:
            sym_inst_refused = "symlink" in str(exc).lower()
        try:
            qfe.resolve_so_path()
        except RuntimeError as exc:
            sym_res_refused = "symlink" in str(exc).lower()
        sym_ready_false = qfe.has_ready_so(0) is False
        escape_refused = False
        try:
            qfe._assert_contained(env.dir, os.path.join(env.parent, "outside.so"))
        except RuntimeError as exc:
            escape_refused = "escapes" in str(exc)
        check("C12b parent bin/ symlink refused by install/resolve/has_ready_so + containment blocks escape",
              sym_inst_refused and sym_res_refused and sym_ready_false and escape_refused and not rel_c12b.fetched,
              (sym_inst_refused, sym_res_refused, sym_ready_false, escape_refused))

    # C13: Windows double PermissionError (locked DLL) rollback + clear guidance
    with windows():
        rel_w13 = WinRelease("0.0.14")
        with Env(rel_w13, sm=89, machine="AMD64") as env:
            qfe.install_engine(0)
            rel_w13_new = WinRelease("0.0.15")
            qfe._engine_http_open = rel_w13_new.open
            # Force double PermissionError during replace/rename on in-place force reinstall
            rel_w13_force = WinRelease("0.0.14")
            qfe._engine_http_open = rel_w13_force.open
            real_replace = qfe.os.replace
            real_rename = qfe.os.rename
            qfe.os.replace = lambda a, b: (_ for _ in ()).throw(PermissionError("locked"))
            qfe.os.rename = lambda a, b: (_ for _ in ()).throw(PermissionError("locked"))
            w13_msg = ""
            try:
                qfe.install_engine(0, force=True)
            except PermissionError as exc:
                w13_msg = str(exc)
            finally:
                qfe.os.replace = real_replace
                qfe.os.rename = real_rename
            check("C13 Windows locked DLL double PermissionError gives Close ComfyUI guidance & cleans up",
                  "Close ComfyUI" in w13_msg and "python update.py --engine-only" in w13_msg
                  and not env.leftovers() and env.marker()["version"] == "0.0.14",
                  w13_msg)

    # Real-source mutation kills: M-C2, M-C5, M-C6
    _qfe_src = _read_logical_source(_PLUGIN, "qf_engine.py")

    def _compile_qfe_func_mutant(func_name, transform):
        tree = _ast.parse(_qfe_src)
        fn_node = next(n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == func_name)
        seg = _ast.get_source_segment(_qfe_src, fn_node)
        mut_seg = transform(seg)
        assert mut_seg != seg, f"mutant transform did not modify {func_name}"
        real_fn = getattr(qfe, func_name, None)
        ns = getattr(real_fn, "__globals__", None)
        if not isinstance(ns, dict):
            ns = qfe.__dict__
        local_ns = {}
        exec(compile(mut_seg, f"<mutant:{func_name}>", "exec"), ns, local_ns)
        return local_ns[func_name]

    # M-C2: drop _engine_status("offline_corrupt", ...) in resolve_so_path -> C04 turns RED
    mut_r_nostatus = _compile_qfe_func_mutant(
        "resolve_so_path",
        lambda s: s.replace('"offline_corrupt"', '"idle"'),
    )
    m_c2_res = _run_c04_scenario(mut_r_nostatus)
    check("M-C2 resolve_so_path mutant dropping offline_corrupt status turns C04 RED",
          not _c04_passes(m_c2_res) and m_c2_res["st1"][0] == "idle", m_c2_res["st1"])

    # M-C5: weaken _assert_allowed_ip (drop IPv6->IPv4 mapped/6to4/teredo unpack) ->
    # 6to4-tunnelled AWS/Alibaba IMDS (2002:a9fe:a9fe::1 / 2002:6464:64c8::1) slips past
    # allow_private_mirror=True across Python 3.10..3.13 (real function rejects both).
    real_rejects_6to4_imds = True
    for _imds_v6 in ("2002:a9fe:a9fe::1", "2002:6464:64c8::1"):
        try:
            qfe._assert_allowed_ip(qfe.ipaddress.ip_address(_imds_v6), allow_private_mirror=True)
            real_rejects_6to4_imds = False
        except ValueError:
            pass
    mut_ip = _compile_qfe_func_mutant(
        "_assert_allowed_ip",
        lambda s: s.replace("if isinstance(ip, ipaddress.IPv6Address):", "if False:"),
    )
    mut_ip_missed_imds = True
    for _imds_v6 in ("2002:a9fe:a9fe::1", "2002:6464:64c8::1"):
        try:
            mut_ip(qfe.ipaddress.ip_address(_imds_v6), allow_private_mirror=True)
        except ValueError:
            mut_ip_missed_imds = False
    check("M-C5 mutant dropping IPv6->IPv4 unpack allows tunnelled IMDS under allow_private_mirror=True (turns C12 RED)",
          real_rejects_6to4_imds and mut_ip_missed_imds,
          (real_rejects_6to4_imds, mut_ip_missed_imds))

    # M-C6: weaken _install_pair_from_manifest fallback to catch RuntimeError (SHA-256 tamper) -> C11 turns RED
    mut_mf_inst = _compile_qfe_func_mutant(
        "_install_pair_from_manifest",
        lambda s: s.replace("_is_transport_error(exc)", "isinstance(exc, Exception)"),
    )
    m_c6_res = _run_c11_fallback(tamper_primary=True, source="auto", mirror="cn", manifest_install_fn=mut_mf_inst)
    check("M-C6 mutant falling back on SHA-256 tamper turns C11 RED",
          m_c6_res["err"] is None and len(m_c6_res["cn_hits"]) > 0 and len(m_c6_res["r2_hits"]) > 0, m_c6_res)

    # 21) T9 (v0.0.28 ABI v17 C-API bindings, allowlists, rounding, hardware/license, manifest & ID46_NC_ONLY)
    import ctypes as _ct
    _capi_spec = importlib.util.spec_from_file_location("qfe_capi_t9", os.path.join(_PLUGIN, "qf_capi.py"))
    qfc = importlib.util.module_from_spec(_capi_spec)
    _capi_spec.loader.exec_module(qfc)

    struct_sizes_ok = (
        _ct.sizeof(qfc.QFEnhanceFlowLockParams) > 0
        and _ct.sizeof(qfc.QFHardwareIdsInfo) > 0
        and _ct.sizeof(qfc.QFLicenseTierInfo) > 0
        and len(qfc.ALL_OPTIONAL_V028_CAPI_SIGNATURES) >= 25
    )
    partial_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.27")
    full_opt_lib = types.SimpleNamespace(**{name: (lambda *_a, **_k: 0) for name, _, _ in qfc.ALL_OPTIONAL_V028_CAPI_SIGNATURES})
    bind_partial = qfc.bind_optional_signatures(partial_lib, qfc.ALL_OPTIONAL_V028_CAPI_SIGNATURES, cache_attr="_t9_flag")
    bind_full = qfc.bind_optional_signatures(full_opt_lib, qfc.ALL_OPTIONAL_V028_CAPI_SIGNATURES, cache_attr="_t9_flag")
    check("T9a ALL_OPTIONAL_V028_CAPI_SIGNATURES / bind_optional_signatures / ABI v17 structs",
          struct_sizes_ok and bind_partial is False and getattr(partial_lib, "_t9_flag") is False
          and bind_full is True and getattr(full_opt_lib, "_t9_flag") is True,
          (struct_sizes_ok, bind_partial, bind_full))

    round_exact = (
        qfe.compute_refine_step_count(2.5e-6, 40000000) == 2
        and qfe.compute_refine_step_count(32.142, 28) == 9
        and qfe.compute_refine_step_count(16.1, 1000) == 161
        and qfe.compute_refine_step_count(0.0, 28) == 0
        and qfe.compute_refine_step_count(100.0, 28) == 28
    )
    round_bad = False
    try:
        qfe.compute_refine_step_count(-1.0, 28)
    except ValueError:
        round_bad = True
    check("T9b compute_refine_step_count half-away-from-zero matches Lock §3.5 / std::llround",
          round_exact and round_bad,
          (qfe.compute_refine_step_count(2.5e-6, 40000000),
           qfe.compute_refine_step_count(32.142, 28),
           qfe.compute_refine_step_count(16.1, 1000)))

    inv_exact = True
    for total_n in (*range(1, 65), 100, 1000, 100000):
        sample_ks = range(0, total_n + 2) if total_n <= 64 else (0, 1, 2, 3, total_n // 2, total_n - 1, total_n, total_n + 5)
        for k in sample_ks:
            pct = qfe.refine_steps_to_pct(k, total_n)
            got = qfe.compute_refine_step_count(pct, total_n)
            want = min(total_n, max(0, k))
            if got != want:
                inv_exact = False
                break
        if not inv_exact:
            break
    inv_edge = (
        qfe.refine_steps_to_pct(0, 10) == 0.0
        and qfe.refine_steps_to_pct(-3, 10) == 0.0
        and qfe.refine_steps_to_pct(1, 0) == 0.0
        and qfe.refine_steps_to_pct(1, -5) == 0.0
        and qfe.refine_steps_to_pct(4, 4) == 100.0
        and qfe.refine_steps_to_pct(8, 4) == 100.0
        and qfe.refine_steps_to_pct(1, 4) == 12.5
        and qfe.refine_steps_to_pct(2, 8) == 18.75
    )
    inv_bad_rejected = True
    for bad_args in ((True, 4), (False, 4), (1.5, 4), ("1", 4), (1, True), (1, 4.0)):
        try:
            qfe.refine_steps_to_pct(*bad_args)
            inv_bad_rejected = False
        except ValueError:
            pass
    norm_steps_ok = (
        qfe.normalize_refine_options({"refine_steps": 0}) == {"refine_steps": 0}
        and qfe.normalize_refine_options({"refine_steps": 1}) == {"refine_steps": 1}
        and qfe.normalize_refine_options({"refine_steps": qfe.MAX_REFINE_STEPS}) == {"refine_steps": qfe.MAX_REFINE_STEPS}
    )
    for bad_steps in (-1, qfe.MAX_REFINE_STEPS + 1, True, False, 1.5, "1"):
        try:
            qfe.normalize_refine_options({"refine_steps": bad_steps})
            norm_steps_ok = False
        except ValueError as exc:
            if "CA_OPT_RSTEPS" not in str(exc):
                norm_steps_ok = False
    check("T9b-inv refine_steps_to_pct lossless inverse & normalize_refine_options(refine_steps) bounds",
          inv_exact and inv_edge and inv_bad_rejected and norm_steps_ok,
          (inv_exact, inv_edge, inv_bad_rejected, norm_steps_ok))

    hw_uuid_val = b"GPU-11112222-3333-4444-5555-666677778888"
    hw_fp_val = b"ab" * 32
    trust_lib = types.SimpleNamespace(
        qf_last_error=lambda: b"",
        qf_query_hardware_ids=lambda dev_id, out_p: (
            setattr(out_p._obj, "queried_device_id", int(dev_id)),
            setattr(out_p._obj, "visible_gpu_count", 2),
            setattr(out_p._obj, "physical_gpu_count", 2),
            setattr(out_p._obj, "used_nvml", 1),
            setattr(out_p._obj, "matched_physical_index", 0),
            setattr(out_p._obj, "machine_gpu_uuid", hw_uuid_val),
            setattr(out_p._obj, "machine_fingerprint_sha256", hw_fp_val),
            setattr(out_p._obj, "entry_count", 1),
            setattr(out_p._obj.entries[0], "physical_index", 0),
            setattr(out_p._obj.entries[0], "sm_arch", 89),
            setattr(out_p._obj.entries[0], "gpu_class", 1),
            setattr(out_p._obj.entries[0], "device_name", b"NVIDIA L40S"),
            setattr(out_p._obj.entries[0], "uuid_str", hw_uuid_val),
            0,
        )[-1],
        qf_get_license_tier_info=lambda dev_id, lp_b, out_p: (
            setattr(out_p._obj, "valid", 1),
            setattr(out_p._obj, "in_grace_period", 0),
            setattr(out_p._obj, "days_until_hard_cutoff", 29),
            setattr(out_p._obj, "gpu_count_bound", 2),
            setattr(out_p._obj, "allow_pro_cards", 1),
            setattr(out_p._obj, "tier", b"vip"),
            setattr(out_p._obj, "mode", b"offline_lease"),
            setattr(out_p._obj, "status_code", b"OK"),
            0,
        )[-1],
    )
    hw_info = qfe.query_hardware_ids(lib=trust_lib, device_id=0)
    lic_info = qfe.get_license_tier_info(lib=trust_lib, device_id=0, license_path="/tmp/test.qf_license")
    missing_trust_refused = False
    try:
        qfe.query_hardware_ids(lib=types.SimpleNamespace(), device_id=0)
    except RuntimeError:
        missing_trust_refused = True
    check("T9c query_hardware_ids & get_license_tier_info roundtrip + missing symbol refusal",
          hw_info["machine_gpu_uuid"] == hw_uuid_val.decode()
          and hw_info["entries"][0]["sm_arch"] == 89
          and lic_info["tier"] == "vip" and lic_info["valid"] is True
          and missing_trust_refused,
          (hw_info, lic_info))

    allowlist_counts = (
        len(qfe.CREATE_CONFIG_ALLOWLIST) == 23
        and len(qfe.SESSION_OPTIONS_ALLOWLIST) == 50
        and len(qfe._FORBIDDEN_CREATE_KEYS) == 27
        and "ref_mask_flag" in qfe.SESSION_OPTIONS_ALLOWLIST
        and "step_cache_diff_beta" in qfe.SESSION_OPTIONS_ALLOWLIST
        and "step_cache_diff_beta" in qfe._FORBIDDEN_CREATE_KEYS
        and "ref_mask_flag" in qfe._FORBIDDEN_CREATE_KEYS
    )
    bad_create_refused = False
    try:
        qfe.make_create_params(weights_path="/tmp/w.safetensors", config_json={"family": "bad_key"})
    except ValueError:
        bad_create_refused = True
    bad_xfm_create_refused = False
    try:
        bad_p = qfe.QFXfmCreateParams(
            struct_size=_ct.sizeof(qfe.QFXfmCreateParams),
            weights_path=b"/tmp/w.safetensors",
            device_id=0,
            config_json=b'{"not_in_allowlist": 1}',
        )
        qfe.create_transformer(trust_lib, create_params=bad_p)
    except ValueError:
        bad_xfm_create_refused = True
    bad_sess_refused = False
    try:
        qfe.validate_session_options({"bogus_session_opt": 1})
    except ValueError:
        bad_sess_refused = True
    bad_algo_refused = False
    try:
        qfe.validate_session_options({"refine_step_pct": 25.0, "refine_algo": "2xq4", "refine_step_anchor": "first"})
    except ValueError:
        bad_algo_refused = True
    norm_sess = qfe.validate_session_options({"refine_step_pct": 25.0, "refine_algo": "INT8CONVROT", "refine_step_anchor": "LAST"})
    norm_ends = qfe.validate_session_options({"refine_step_pct": 25.0, "refine_step_anchor": "ENDS"})
    check("T9d CREATE_CONFIG_ALLOWLIST (23), SESSION_OPTIONS_ALLOWLIST (50) & _FORBIDDEN_CREATE_KEYS (27) fail-closed guards (2xq4 rejected, ends accepted)",
          allowlist_counts and bad_create_refused and bad_xfm_create_refused and bad_sess_refused and bad_algo_refused
          and qfe.VALID_REFINE_ALGOS == frozenset({"int8convrot"})
          and qfe.VALID_REFINE_STEP_ANCHORS == frozenset({"auto", "first", "last", "ends"})
          and qfe.DEFAULT_REFINE_ALGO == "int8convrot"
          and norm_sess["refine_algo"] == "int8convrot" and norm_sess["refine_step_anchor"] == "last"
          and norm_ends["refine_step_anchor"] == "ends" and "refine_algo" not in norm_ends,
          (len(qfe.CREATE_CONFIG_ALLOWLIST), len(qfe.SESSION_OPTIONS_ALLOWLIST), len(qfe._FORBIDDEN_CREATE_KEYS), norm_sess, norm_ends))

    disk_mf = qfe._active_static_manifest(None)
    disk_mf_ok = (
        isinstance(disk_mf, dict)
        and disk_mf.get("status") == "RELEASED"
        and disk_mf.get("engine_version") == "0.0.31"
        and (disk_mf.get("windows_authenticode") or {}).get("required") is False
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as pend_tmp:
        json.dump({"schema": 2, "status": "PENDING_STAGE1_RELEASE", "engine_version": "0.0.28"}, pend_tmp)
        pend_tmp_path = pend_tmp.name
    saved_load_mf = qfe.load_engine_manifest
    try:
        qfe.load_engine_manifest = lambda _p=None: saved_load_mf(pend_tmp_path)
        pending_mf = qfe._active_static_manifest(None)
    finally:
        qfe.load_engine_manifest = saved_load_mf
        os.unlink(pend_tmp_path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as mf_tmp:
        json.dump(
            {
                "schema": 2,
                "status": "RELEASED",
                "engine_version": "0.0.28",
                "min_comfy_version": "0.0.22",
                "release_tag": "v0.0.28",
                "sets": {"sm89": [89]},
                "platforms": {"linux": {"cuda_majors": {"13": {
                    "host": {"asset_name": "h.so", "sha256": "a" * 64},
                    "kernels": {"sm89": {"asset_name": "k.so", "sha256": "b" * 64}},
                }}}},
            },
            mf_tmp,
        )
        mf_tmp_path = mf_tmp.name
    try:
        loaded_rel_mf = qfe._active_static_manifest(mf_tmp_path)
    finally:
        os.unlink(mf_tmp_path)
    check("T9e _active_static_manifest loads finalized on-disk manifest, skips PENDING_STAGE1_RELEASE & accepts explicit manifest",
          disk_mf_ok and pending_mf is None and isinstance(loaded_rel_mf, dict) and loaded_rel_mf["status"] == "RELEASED",
          (disk_mf_ok, pending_mf, loaded_rel_mf))

    id46_lib = types.SimpleNamespace(
        qf_last_error=lambda: b"ID46_NC_ONLY: ideogram46 commercial or sealed models forbidden",
        qf_xfm_create=lambda _p, _h: qfe.QF_ERR_UNSUPPORTED,
    )
    id46_msg = ""
    try:
        qfe.create_transformer(id46_lib, weights_path="/tmp/id46.safetensors", device_id=0, config_json={"model_arch": "ideogram46"})
    except RuntimeError as exc:
        id46_msg = str(exc)
    check("T9f ID46_NC_ONLY refusal emits explicit non-commercial Official BYO guidance",
          "Official BYO non-commercial" in id46_msg and "ID46_NC_ONLY" in id46_msg,
          id46_msg)

    # T9g-T9k + M-C7: Static R2 engine_manifest.json end-to-end validation, planning,
    # atomic install, SHA-256 tamper refusal, Windows locked-DLL .stale-* fallback, rollback cleanup,
    # and Win32 Authenticode struct layout parity.
    # T9g: validate_engine_manifest filename/asset_name/rel_path traversal rejection & R2/CN plan order
    mf_ok, mf_urls, mf_payloads = _build_static_manifest("0.0.28", cn_base="https://cn-mirror.example/engine")
    qfe.validate_engine_manifest(mf_ok, require_hashes=True)
    bad_fname_rejected = []
    for bad_fn in ("../evil.so", "sub/evil.so", "sub\\evil.dll", "a..b.so", ""):
        bad_mf = json.loads(json.dumps(mf_ok))
        bad_mf["platforms"]["linux"]["cuda_majors"]["13"]["host"]["filename"] = bad_fn
        try:
            qfe.validate_engine_manifest(bad_mf, require_hashes=True)
        except ValueError:
            bad_fname_rejected.append(bad_fn)
    bad_rel_rejected = False
    bad_rel_mf = json.loads(json.dumps(mf_ok))
    bad_rel_mf["platforms"]["linux"]["cuda_majors"]["13"]["kernels"]["sm89"]["rel_path"] = "v/..\\evil.so"
    try:
        qfe.resolve_manifest_download_plan(bad_rel_mf, plat_key="linux", major=13, gpu_set="sm89")
    except ValueError:
        bad_rel_rejected = True
    bad_part_rejected = True
    with tempfile.TemporaryDirectory() as ptmp:
        for bad_pname in ("../escape.so", "sub/escape.so", "sub\\escape.dll", "a..b.so", ""):
            try:
                qfe._make_part_path(ptmp, bad_pname)
                bad_part_rejected = False
            except RuntimeError:
                pass
    plan_cn = qfe.resolve_manifest_download_plan(mf_ok, plat_key="linux", major=13, gpu_set="sm89", mirror="cn")
    plan_gl = qfe.resolve_manifest_download_plan(mf_ok, plat_key="linux", major=13, gpu_set="sm89", mirror="global")
    check("T9g validate_engine_manifest rejects filename/rel_path traversal & _make_part_path enforces containment",
          len(bad_fname_rejected) == 5 and bad_rel_rejected and bad_part_rejected
          and [s for s, _, _ in plan_cn["host"]["urls"]] == ["cn", "r2"]
          and [s for s, _, _ in plan_gl["host"]["urls"]] == ["r2"],
          (bad_fname_rejected, bad_rel_rejected, bad_part_rejected))

    # T9h: check_engine_update(manifest=...) + install_engine(manifest=...) + skip + trimming + SHA-256 tamper rejection
    with Env(Release(), sm=89, plugin_version="0.0.22") as env:
        mf_bad_fresh, mf_bad_fresh_urls, _ = _build_static_manifest("0.0.28", tamper_sha="linux_host")
        qfe._engine_http_open = lambda url: _Resp(mf_bad_fresh_urls[url], url)
        fresh_tamper_msg = ""
        try:
            qfe.install_engine(0, manifest=mf_bad_fresh)
        except RuntimeError as exc:
            fresh_tamper_msg = str(exc)

        mf_fetched = []

        def _mf_open(url):
            mf_fetched.append(url)
            if url not in mf_urls:
                raise OSError(f"404 {url}")
            return _Resp(mf_urls[url], url)

        qfe._engine_http_open = _mf_open
        upd1 = qfe.check_engine_update(0, manifest=mf_ok)
        swap_order = []
        real_replace = qfe.os.replace
        qfe.os.replace = lambda a, b: (swap_order.append(os.path.basename(b)), real_replace(a, b))[1]
        try:
            res_m = qfe.install_engine(0, manifest=mf_ok)
        finally:
            qfe.os.replace = real_replace
        upd2 = qfe.check_engine_update(0, manifest=mf_ok)
        mf_fetched.clear()
        res_skip = qfe.install_engine(0, manifest=mf_ok)
        pair28 = "0.0.28-sm89-cu13"
        marker_mode_ok = ((os.stat(env.path(".engine-sm89-cu13.json")).st_mode & 0o777) == 0o644) if os.name != "nt" else True

        # Tampered manifest binary fails SHA-256 check, leaves zero leftovers, and preserves installed v0.0.28
        mf_bad_sha, mf_bad_urls, _ = _build_static_manifest("0.0.28", tamper_sha="linux_host")
        mf_bad_urls.update(mf_urls)
        qfe._engine_http_open = lambda url: _Resp(mf_bad_urls[url], url)
        tamper_msg = ""
        try:
            qfe.install_engine(0, manifest=mf_bad_sha)
        except RuntimeError as exc:
            tamper_msg = str(exc)
        preserved_host_after_tamper = env.read(pair28, HOSTS[13])

        # Upgrade to 0.0.29 and 0.0.30 removes 0.0.28 automatically
        mf29, urls29, _ = _build_static_manifest("0.0.29")
        mf30, urls30, _ = _build_static_manifest("0.0.30")
        all_urls = {**mf_urls, **urls29, **urls30}
        qfe._engine_http_open = lambda url: _Resp(all_urls[url], url)
        qfe.install_engine(0, manifest=mf29)
        qfe.install_engine(0, manifest=mf30)

        check("T9h static manifest update check, install, kernel-before-host, tamper preservation & old-pair cleanup",
              upd1["update_available"] is True and upd1["latest_version"] == "0.0.28"
              and res_m["version"] == "0.0.28"
              and swap_order == [kernel_for(89, 13), HOSTS[13], ".engine-sm89-cu13.json"]
              and marker_mode_ok
              and upd2["status"] == "up_to_date" and upd2["update_available"] is False
              and res_skip["version"] == "0.0.28" and not mf_fetched
              and "does not match its manifest SHA-256" in fresh_tamper_msg
              and "existing installation was preserved" in tamper_msg
              and preserved_host_after_tamper == mf_payloads["linux_host"]
              and env.pairs() == ["0.0.29-sm89-cu13", "0.0.30-sm89-cu13"]
              and not env.leftovers(),
              (upd1, swap_order, upd2, fresh_tamper_msg, tamper_msg, env.pairs()))

    # T9i: Windows static manifest install + locked-DLL .stale-* rename fallback & double PermissionError rollback
    with windows():
        mf_w1, urls_w1, _ = _build_static_manifest("0.0.28")
        mf_w2_h = b"WINHOST-0.0.28-locked-v2-cu13"
        mf_w2_k = b"WINKERNEL-0.0.28-locked-v2-sm89-cu13"
        mf_w2, urls_w2, _ = _build_static_manifest(
            "0.0.28", win_host_bytes=mf_w2_h, win_kernel_bytes=mf_w2_k
        )
        with Env(WinRelease(), sm=89, machine="AMD64", plugin_version="0.0.22") as env:
            saved_auth = qfe.verify_windows_authenticode
            qfe.verify_windows_authenticode = lambda _p, **_kw: (True, "trusted")
            try:
                qfe._engine_http_open = lambda url: _Resp(urls_w1[url], url)
                qfe.install_engine(0, manifest=mf_w1)

                # Single PermissionError on os.replace(dst) succeeds via .stale-* rename + cleans .stale-*
                qfe._engine_http_open = lambda url: _Resp(urls_w2[url], url)
                real_replace = qfe.os.replace
                locked_once = set()

                def _win_stale_replace(src, dst):
                    bn = os.path.basename(dst)
                    if bn.endswith(".dll") and ".part-" in os.path.basename(src) and bn not in locked_once:
                        locked_once.add(bn)
                        raise PermissionError("simulated locked DLL")
                    return real_replace(src, dst)

                qfe.os.replace = _win_stale_replace
                try:
                    qfe.install_engine(0, manifest=mf_w2, force=True)
                finally:
                    qfe.os.replace = real_replace
                w_pair = "0.0.28-sm89-cu13"
                stale_ok = (
                    locked_once == {WIN_DLLS[13], kernel_for(89, 13, win=True)}
                    and env.read(w_pair, WIN_DLLS[13]) == mf_w2_h
                    and env.read(w_pair, kernel_for(89, 13, win=True)) == mf_w2_k
                    and not env.leftovers()
                    and not any(".stale-" in f or ".bak-" in f for _r, _d, fs in os.walk(env.dir) for f in fs)
                )

                # Double PermissionError (both replace & rename locked) emits guidance & rolls back cleanly
                qfe._engine_http_open = lambda url: _Resp(urls_w1[url], url)
                real_rename = qfe.os.rename
                qfe.os.replace = lambda _a, _b: (_ for _ in ()).throw(PermissionError("locked replace"))
                qfe.os.rename = lambda _a, _b: (_ for _ in ()).throw(PermissionError("locked rename"))
                dbl_msg = ""
                try:
                    qfe.install_engine(0, manifest=mf_w1, force=True)
                except PermissionError as exc:
                    dbl_msg = str(exc)
                finally:
                    qfe.os.replace = real_replace
                    qfe.os.rename = real_rename
                check("T9i Windows manifest locked-DLL .stale-* recovery & double-PermissionError guidance",
                      stale_ok
                      and "Close ComfyUI" in dbl_msg
                      and "python update.py --engine-only" in dbl_msg
                      and env.read(w_pair, WIN_DLLS[13]) == mf_w2_h
                      and not env.leftovers(),
                      (stale_ok, dbl_msg))
            finally:
                qfe.verify_windows_authenticode = saved_auth

    # T9j: Manifest installer mid-replace rollback preservation + rollback_failed stale-marker deletion
    with Env(Release(), sm=89, plugin_version="0.0.22") as env:
        mf_a, urls_a, payloads_a = _build_static_manifest("0.0.28")
        new_h = b"HOST-0.0.28-new-cu13"
        new_k = b"KERNEL-0.0.28-new-sm89-cu13"
        mf_b, urls_b, _ = _build_static_manifest("0.0.28", linux_host_bytes=new_h, linux_kernel_bytes=new_k)

        qfe._engine_http_open = lambda url: _Resp(urls_a[url], url)
        qfe.install_engine(0, manifest=mf_a)
        orig_m = env.marker()
        pair28 = "0.0.28-sm89-cu13"

        qfe._engine_http_open = lambda url: _Resp(urls_b[url], url)
        real_replace = qfe.os.replace

        def _mf_fail_host(src, dst):
            if os.path.basename(dst) == HOSTS[13] and ".part-" in os.path.basename(src):
                raise OSError("injected manifest host swap error")
            return real_replace(src, dst)

        qfe.os.replace = _mf_fail_host
        rb_msg_ok = ""
        try:
            qfe.install_engine(0, manifest=mf_b)
        except RuntimeError as exc:
            rb_msg_ok = str(exc)
        finally:
            qfe.os.replace = real_replace
        after_ok_kernel = env.read(pair28, kernel_for(89, 13))
        after_ok_host = env.read(pair28, HOSTS[13])
        after_ok_marker = env.marker()

        def _mf_fail_both(src, dst):
            if os.path.basename(dst) == HOSTS[13] and ".part-" in os.path.basename(src):
                raise OSError("injected manifest host swap error")
            if ".bak-" in os.path.basename(src):
                raise OSError("injected manifest backup restore error")
            return real_replace(src, dst)

        qfe.os.replace = _mf_fail_both
        rb_msg_fail = ""
        try:
            qfe.install_engine(0, manifest=mf_b)
        except RuntimeError as exc:
            rb_msg_fail = str(exc)
        finally:
            qfe.os.replace = real_replace

        check("T9j manifest installer rollback restores kernel+marker & rollback_failed removes stale marker",
              "existing installation was preserved" in rb_msg_ok
              and after_ok_kernel == payloads_a["linux_kernel"]
              and after_ok_host == payloads_a["linux_host"]
              and after_ok_marker == orig_m
              and "rollback failed; stale marker removed" in rb_msg_fail
              and "existing installation was preserved" not in rb_msg_fail
              and env.marker() is None
              and not any(".bak-" in f or ".part-" in f for _r, _d, fs in os.walk(env.dir) for f in fs),
              (rb_msg_ok, rb_msg_fail, orig_m, after_ok_marker))

    # T9k: Win32 Authenticode standalone fallback structs align cleanly with scripts/verify_integrity.py
    _qfe_tree = _ast.parse(_qfe_src)
    _auth_fn_node = next(n for n in _qfe_tree.body if isinstance(n, _ast.FunctionDef) and n.name == "verify_windows_authenticode")
    _auth_fn_seg = _ast.get_source_segment(_qfe_src, _auth_fn_node)
    check("T9k qf_engine standalone Win32 Authenticode structs match full _CERT_PUBLIC_KEY_INFO/_CRYPT_BIT_BLOB layout",
          "_CertPublicKeyInfo" in _auth_fn_seg and "_CryptBitBlob" in _auth_fn_seg
          and "_FileTime" in _auth_fn_seg and "c_byte * 32" not in _auth_fn_seg,
          "checked verify_windows_authenticode AST")

    # M-C7: Mutating manifest filename validation & rollback_failed marker removal fails T9g / T9j RED
    mut_fn_validate = _compile_qfe_func_mutant(
        "validate_engine_manifest",
        lambda s: s.replace('if not _VALID_MANIFEST_NAME_RE.fullmatch(fname) or ".." in fname:', "if False:"),
    )
    bad_fn_accepted = False
    bad_fn_mf = json.loads(json.dumps(mf_ok))
    bad_fn_mf["platforms"]["linux"]["cuda_majors"]["13"]["host"]["filename"] = "../evil.so"
    try:
        mut_fn_validate(bad_fn_mf, require_hashes=True)
        bad_fn_accepted = True
    except ValueError:
        bad_fn_accepted = False
    mut_commit_fn = _compile_qfe_func_mutant(
        "_commit_installed_pair",
        lambda s: s.replace("os.remove(marker)", "pass"),
    )
    stale_marker_left = False
    with Env(Release(), sm=89, plugin_version="0.0.22") as env:
        qfe._engine_http_open = lambda url: _Resp(urls_a[url], url)
        qfe.install_engine(0, manifest=mf_a)
        saved_commit = qfe._commit_installed_pair
        qfe._commit_installed_pair = mut_commit_fn
        qfe._engine_http_open = lambda url: _Resp(urls_b[url], url)
        real_replace = qfe.os.replace
        qfe.os.replace = _mf_fail_both
        try:
            try:
                qfe.install_engine(0, manifest=mf_b)
            except RuntimeError:
                pass
            stale_marker_left = env.marker() is not None
        finally:
            qfe.os.replace = real_replace
            qfe._commit_installed_pair = saved_commit
    check("M-C7 manifest filename & stale-marker rollback mutations caught",
          bad_fn_accepted and stale_marker_left,
          (bad_fn_accepted, stale_marker_left))

    # Plan R2-A full positive, negative, boundary & 8-arm AST mutation suite (all registered explicitly in main())
    _test_r2_ed25519_and_rotation()
    _test_r2_state3_and_version_rollback()
    _test_r2_sources_cn_hotswitch_and_base_url()
    _test_r2_state1_state2_and_bypasses()
    _test_r2_state4_security_strict_downgrade_and_compat()
    _test_r2_range206_hardened_and_backoff()
    _test_r2_mutations_all_8_guards(_compile_qfe_func_mutant)
    _test_r2_hardening_and_coverage_gaps()
    _test_r2_windows_authenticode_policy()
    _test_device_id_probe_and_announce(_compile_qfe_func_mutant)
    _test_track_5a_sunset_and_hardening(_compile_qfe_func_mutant)
    test_engine_supports_v030_and_ends_anchor_gate()
    _test_windows_e2e_pair_id_dir_resolution()
    _test_corrupt_active_json_disallows_legacy_fallback()

    print("ENGINE_INSTALL:", "PASS" if bad == 0 else f"FAIL ({bad} wrong)")
    return 1 if bad else 0


def _test_track_5a_sunset_and_hardening(compile_mutant):
    """Track 5a: offline 0-HTTP, forced CN + R2 failover, 3 URL trajectories, manifest conflict, typed 404, retired server, zero legacy symbols & mutations."""
    seed = _TEST_REL_SEED
    pub_hex = _TEST_ED25519_PUB(seed).hex()
    kid = "qf-manifest-ed25519-2026-v1"
    host_b = b"HOST-0.0.30-cu13"
    kern_b = b"KERNEL-0.0.30-sm89-cu13"
    mf30, urls30, _ = _build_static_manifest(
        "0.0.30", linux_host_bytes=host_b, linux_kernel_bytes=kern_b, min_comfy="0.0.22"
    )
    cn_base = "https://cn-edge.quantfunc.com/engine"
    r2_base = qfe._ENGINE_SOURCES["r2"]
    mf_cn, urls_cn, _ = _build_static_manifest(
        "0.0.31", cn_base=cn_base, linux_host_bytes=host_b, linux_kernel_bytes=kern_b, min_comfy="0.0.22"
    )
    env_cn = _make_signed_envelope(mf_cn, seed)

    # 1) 5a-03 & M-5a-2: Strict offline 0-HTTP (complete cache OK; missing/corrupt/force refuse with byte-identical assets & marker)
    with Env(Release("0.0.30"), sm=89, plugin_version="0.0.25") as env:
        qfe._load_bundled_manifest_info = lambda: (mf30, True, "0.0.30")
        qfe._engine_http_open = lambda u: _Resp(urls30[u], u)
        qfe.install_engine(0, manifest=mf30)
        mpath = env.path(".engine-sm89-cu13.json")
        hpath = env.path("0.0.30-sm89-cu13", HOSTS[13])
        kpath = env.path("0.0.30-sm89-cu13", kernel_for(89, 13))
        orig_m, orig_h, orig_k = open(mpath, "rb").read(), open(hpath, "rb").read(), open(kpath, "rb").read()

        hits = []
        qfe._engine_http_open = lambda u: (hits.append(u), (_ for _ in ()).throw(AssertionError(u)))[1]
        os.environ[qfe._ENV_OFFLINE_MANIFEST] = "1"
        ok_reuse = qfe.install_engine(0)["version"] == "0.0.30" and hits == [] and open(mpath, "rb").read() == orig_m

        force_refused = False
        try:
            qfe.install_engine(0, force=True)
        except RuntimeError:
            force_refused = (
                hits == [] and open(mpath, "rb").read() == orig_m
                and open(hpath, "rb").read() == orig_h and open(kpath, "rb").read() == orig_k
                and not env.leftovers()
            )
        corrupt_bytes = b"CORRUPT-OFFLINE"
        open(kpath, "wb").write(corrupt_bytes)
        corrupt_refused = False
        try:
            qfe.install_engine(0)
        except RuntimeError:
            corrupt_refused = (
                hits == [] and open(mpath, "rb").read() == orig_m
                and open(kpath, "rb").read() == corrupt_bytes and not env.leftovers()
            )
        os.remove(mpath)
        shutil.rmtree(env.path("0.0.30-sm89-cu13"))
        miss_refused = False
        try:
            qfe.install_engine(0)
        except RuntimeError:
            miss_refused = (
                hits == [] and not env.leftovers() and not env.pairs()
                and not any(f.endswith((".so", ".dll")) for f in os.listdir(env.dir))
            )
        # M-5a-2 mutation: dropping `if eff_offline:` in _install_pair_from_manifest attempts outbound HTTP
        mut_ipm = compile_mutant("_install_pair_from_manifest", lambda s: s.replace("if eff_offline:", "if False:"))
        mut_hits = []
        saved_fetch = qfe._engine_fetch_to
        try:
            qfe._engine_fetch_to = lambda u, *_a, **_kw: (mut_hits.append(u), (_ for _ in ()).throw(RuntimeError("hit net")))[1]
            mut_ipm(env.dir, 0, mf30, offline=True)
            m5a2_ok = False
        except RuntimeError as exc:
            m5a2_ok = "hit net" in str(exc) and len(mut_hits) == 1
        finally:
            qfe._engine_fetch_to = saved_fetch
        os.environ.pop(qfe._ENV_OFFLINE_MANIFEST, None)
    check("5a-03/M-5a-2 strict offline 0-HTTP reuse, missing/corrupt/force byte-exact refusal & mutation",
          ok_reuse and force_refused and corrupt_refused and miss_refused and m5a2_ok,
          (ok_reuse, force_refused, corrupt_refused, miss_refused, m5a2_ok))

    # 2) 5a-04: Forced CN actual fetch success & auto/cn->r2 failover (separate envelope_reqs vs asset_reqs)
    env_reqs, asset_reqs = [], []
    cn_fail = {"on": False}
    def _cn_router(u):
        if u.endswith(("/latest_manifest.json", "/signed_manifest.json")):
            env_reqs.append(u)
            if u == f"{r2_base}/latest_manifest.json":
                return _Resp(env_cn, u)
            raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
        asset_reqs.append(u)
        if cn_fail["on"] and u.startswith(cn_base):
            raise urllib.error.HTTPError(u, 503, "CN down", {}, None)
        return _Resp(urls_cn[u], u)

    with Env(Release("0.0.31"), sm=89, plugin_version="0.0.25") as env:
        qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
        qfe._engine_http_open = _cn_router
        res_cn = qfe.install_engine(0, source="cn")
        cn_direct_ok = (
            res_cn["version"] == "0.0.31"
            and env_reqs == [f"{r2_base}/latest_manifest.json"]
            and asset_reqs == [
                f"{cn_base}/0.0.31/linux/{HOSTS[13]}",
                f"{cn_base}/0.0.31/linux/sm89/{kernel_for(89, 13)}",
            ]
        )
    env_reqs.clear()
    asset_reqs.clear()
    cn_fail["on"] = True
    saved_sleep = qfe.time.sleep
    qfe.time.sleep = lambda _t: None
    try:
        with Env(Release("0.0.31"), sm=89, plugin_version="0.0.25") as env:
            qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
            qfe._engine_http_open = _cn_router
            res_fo = qfe.install_engine(0, source="auto", mirror="cn")
            cn_fo_ok = (
                res_fo["version"] == "0.0.31"
                and env_reqs == [f"{r2_base}/latest_manifest.json"]
                and asset_reqs[0] == f"{cn_base}/0.0.31/linux/{HOSTS[13]}"
                and f"{r2_base}/0.0.31/linux/{HOSTS[13]}" in asset_reqs
                and f"{r2_base}/0.0.31/linux/sm89/{kernel_for(89, 13)}" in asset_reqs
            )
    finally:
        qfe.time.sleep = saved_sleep
    check("5a-04 forced CN actual fetch success & CN->R2 failover (envelope vs asset tracking)",
          cn_direct_ok and cn_fo_ok, (cn_direct_ok, cn_fo_ok))

    # 3) 5a-05/06/M-5a-3/M-5a-4: 3 URL trajectories, manifest conflict, typed 404, official latest 503/timeout fallback & anti-downgrade mutant
    corp_base = "https://10.0.0.88/corp"
    req_log = []
    fault = {"exc": None}
    def _corp_router(u):
        req_log.append(u)
        if fault["exc"] is not None:
            raise fault["exc"]
        if u.endswith(("/latest_manifest.json", "/signed_manifest.json")):
            raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
        if u == f"{corp_base}/0.0.30/linux/{HOSTS[13]}":
            return _Resp(host_b, u)
        if u == f"{corp_base}/0.0.30/linux/sm89/{kernel_for(89, 13)}":
            return _Resp(kern_b, u)
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    with Env(Release("0.0.30"), sm=89, plugin_version="0.0.25") as env:
        qfe._MANIFEST_VERIFY_PUBKEYS = {kid: pub_hex}
        qfe._load_bundled_manifest_info = lambda: (mf30, True, "0.0.30")
        qfe._engine_http_open = _corp_router

        req_log.clear()
        chk_t1 = qfe.check_engine_update(0, base_url=corp_base, allow_private_mirror=True)
        t1_ok = req_log == [f"{corp_base}/latest_manifest.json"] and chk_t1["manifest_source"] == "bundled"

        req_log.clear()
        inst_t2 = qfe.install_engine(0, base_url=corp_base, allow_private_mirror=True, version="0.0.30")
        t2_ok = req_log[0] == f"{corp_base}/0.0.30/signed_manifest.json" and inst_t2["version"] == "0.0.30"

        req_log.clear()
        t3_ok = False
        try:
            qfe.install_engine(0, base_url=corp_base, allow_private_mirror=True, version="0.0.18")
        except qfe.EngineNotInstallable:
            t3_ok = req_log == [f"{corp_base}/0.0.18/signed_manifest.json"]

        # Explicit Python API manifest= vs version= conflict
        mf_conflict_ok = False
        try:
            qfe.check_engine_update(0, manifest=mf30, version="0.0.18")
        except ValueError:
            mf_conflict_ok = True

        # Non-404 errors containing "404" must NEVER trigger custom 404 fallback
        non404_ok = True
        for bad_exc in (
            http.client.IncompleteRead(b"x" * 404, 1000),
            urllib.error.URLError("timeout on port 4040"),
            urllib.error.HTTPError(f"{corp_base}/latest_manifest.json", 503, "Down", {}, None),
            TimeoutError("drop"),
        ):
            fault["exc"] = bad_exc
            try:
                qfe.check_engine_update(0, base_url=corp_base, allow_private_mirror=True)
                non404_ok = False
            except RuntimeError as exc:
                if "retired" not in str(exc).lower():
                    non404_ok = False
        # Official R2 latest 503/timeout STILL falls back to bundled 0.0.30
        fault["exc"] = urllib.error.HTTPError(f"{r2_base}/latest_manifest.json", 503, "Down", {}, None)
        off_503_ok = qfe.check_engine_update(0)["manifest_source"] == "bundled"
        fault["exc"] = TimeoutError("r2 timeout")
        off_to_ok = qfe.check_engine_update(0)["manifest_source"] == "bundled"
        fault["exc"] = None

        # M-5a-3 mutation: restoring `"404" in str(exc)` misclassifies IncompleteRead(404) as HTTP 404
        mut_404 = compile_mutant(
            "_is_http_404",
            lambda s: s.replace(
                "isinstance(exc, urllib.error.HTTPError) and exc.code == 404",
                "(isinstance(exc, urllib.error.HTTPError) and exc.code == 404) or ('404' in str(exc))",
            ),
        )
        m5a3_ok = mut_404(urllib.error.URLError("timeout on port 4040")) is True and qfe._is_http_404(urllib.error.URLError("timeout on port 4040")) is False

        # M-5a-4 mutation: removing _assert_no_bundled_downgrade in State C2 custom 404 permits 0.0.32 -> 0.0.30
        mut_res = compile_mutant(
            "_resolve_effective_manifest",
            lambda s: s.replace(
                "_assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)\n                return bundled_doc, \"bundled\", custom_base",
                "return bundled_doc, \"bundled\", custom_base",
            ),
        )
        mut_doc, mut_src, _ = mut_res(
            requested_version=None, installed_ver="0.0.32",
            base_url=corp_base, allow_private_mirror=True,
        )
        m5a4_ok = mut_src == "bundled" and mut_doc["engine_version"] == "0.0.30"
    check("5a-05/06/M-5a-3/M-5a-4 3 URL trajectories, manifest conflict, typed 404, official fallback & mutations",
          all((t1_ok, t2_ok, t3_ok, mf_conflict_ok, non404_ok, off_503_ok, off_to_ok, m5a3_ok, m5a4_ok)),
          (t1_ok, t2_ok, t3_ok, mf_conflict_ok, non404_ok, off_503_ok, off_to_ok, m5a3_ok, m5a4_ok))

    # 4) 5a-08: Zero deleted legacy symbols, retained symbols present, zero legacy literals in prod .py
    deleted = (
        "_engine_http_get", "_engine_pick_version", "_manifest_key", "_resolve_kernel_for_set",
        "_engine_sets", "_install_addons", "_select_release_version", "_install_pair",
        "_ENGINE_ADDON_RE", "_ENGINE_VERIFY_SCHEMA_MAX",
    )
    missing_deleted = all(not hasattr(qfe, s) for s in deleted)
    has_retained = all(hasattr(qfe, s) for s in ("_read_plugin_version", "_cleanup_stale", "_active_static_manifest"))
    forbidden = ("verify.json", "QuantFunc/plugin", "QuantFunc/Plugin", "sets.json", "legacy_fallback")
    prod_hits = []
    for sub in (os.path.join(_PLUGIN, "qf_internal"),):
        for root, _, fnames in os.walk(sub):
            for fn in fnames:
                if not fn.endswith(".py"):
                    continue
                fp = os.path.join(root, fn)
                txt = open(fp, encoding="utf-8").read()
                for tok in forbidden:
                    if tok in txt:
                        prod_hits.append((fp, tok))
    for single in (os.path.join(_PLUGIN, "qf_engine.py"), os.path.join(_PLUGIN, "update.py")):
        txt = open(single, encoding="utf-8").read()
        for tok in forbidden:
            if tok in txt:
                prod_hits.append((single, tok))
    check("5a-08 zero deleted legacy symbols, retained symbols intact & zero legacy literals in prod .py",
          missing_deleted and has_retained and not prod_hits, (missing_deleted, has_retained, prod_hits))


def test_engine_supports_v030_and_ends_anchor_gate():
    """UT-A2-09: engine_supports_v030 and assert_engine_supports_v030 gate 'ends' on >= (0, 0, 30)."""
    lib_30 = types.SimpleNamespace(qf_version=lambda: b"0.0.30")
    lib_31 = types.SimpleNamespace(qf_version=lambda: b"0.0.31")
    lib_29 = types.SimpleNamespace(qf_version=lambda: b"0.0.29")
    lib_legacy = types.SimpleNamespace(qf_version=lambda: b"0.0.0-pc")
    lib_bad = types.SimpleNamespace(qf_version=lambda: b"garbage")
    raised_29 = raised_leg = raised_bad = False
    try:
        qfe.assert_engine_supports_v030(lib_29, "refine_step_anchor='ends'")
    except RuntimeError as exc:
        raised_29 = "0.0.30" in str(exc) and "python update.py --engine-only" in str(exc)
    try:
        qfe.assert_engine_supports_v030(lib_legacy, "refine_step_anchor='ends'")
    except RuntimeError as exc:
        raised_leg = "0.0.30" in str(exc)
    try:
        qfe.assert_engine_supports_v030(lib_bad, "refine_step_anchor='ends'")
    except RuntimeError as exc:
        raised_bad = "0.0.30" in str(exc)
    qfe.assert_engine_supports_v030(lib_30, "refine_step_anchor='ends'")
    qfe.assert_engine_supports_v030(lib_31, "refine_step_anchor='ends'")
    check(
        "UT-A2-09 engine_supports_v030 and assert_engine_supports_v030 gate >=0.0.30 and fail closed on 0.0.29/legacy/unparseable",
        qfe.engine_supports_v030(lib_30)
        and qfe.engine_supports_v030(lib_31)
        and not qfe.engine_supports_v030(lib_29)
        and not qfe.engine_supports_v030(lib_legacy)
        and not qfe.engine_supports_v030(lib_bad)
        and raised_29 and raised_leg and raised_bad,
        (raised_29, raised_leg, raised_bad),
    )


def _test_device_id_probe_and_announce(compile_mutant):
    """Positive, negative, and mutation checks for anonymous Device ID probing & one-shot startup announcement."""
    # 1. Golden G1/G2 parity (case-insensitive, GPU- prefix strip, dedup, order-independent)
    g1_uuid, g1_sha, g1_sorted = qfe.compute_machine_gpu_uuid([
        "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210",
        "11223344-5566-7788-99aa-bbccddeeff00",
        "gpu-9f8e7d6c-5b4a-3210-fedc-ba9876543210",
    ])
    g2_uuid, g2_sha, g2_sorted = qfe.compute_machine_gpu_uuid(["01234567-89ab-cdef-0123-456789abcdef"])
    check(
        "D1 compute_machine_gpu_uuid matches canonical G1/G2 golden vectors",
        g1_uuid == "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
        and g1_sha == "3a0e12957e34ecb3344a2f1e391e5be14214d82cb5494f1b90b646eecc5777c5"
        and g1_sorted == ["11223344-5566-7788-99aa-bbccddeeff00", "9f8e7d6c-5b4a-3210-fedc-ba9876543210"]
        and g2_uuid == "9a6c01e9-a43f-5a24-b81c-f83e09777484"
        and g2_sha == "9a6c01e9a43f9a24b81cf83e097774843061ee3970110f62b99e73e7e3d47b0b"
        and g2_sorted == ["01234567-89ab-cdef-0123-456789abcdef"],
        (g1_uuid, g2_uuid),
    )

    saved_lib = qfe._LIB
    saved_cache = qfe._CACHED_MACHINE_GPU_UUID
    saved_ann = qfe._DEVICE_ID_ANNOUNCED
    saved_find = qfe._find_nvidia_smi
    saved_co = qfe.subprocess.check_output
    saved_say = qfe.say
    saved_qhw = qfe.query_hardware_ids
    saved_trust = qfe.has_native_trust_api
    try:
        # 2. Offline nvidia-smi fallback + cache + one-shot announce_device_id
        qfe._LIB = None
        qfe._CACHED_MACHINE_GPU_UUID = None
        qfe._DEVICE_ID_ANNOUNCED = False
        qfe._find_nvidia_smi = lambda: "/usr/bin/nvidia-smi"
        qfe.subprocess.check_output = lambda *_a, **_kw: (
            "GPU-9F8E7D6C-5B4A-3210-FEDC-BA9876543210\n"
            "11223344-5566-7788-99aa-bbccddeeff00\n"
        )
        spoken = []
        qfe.say = lambda msg, flush=True: spoken.append(msg)
        dev1 = qfe.announce_device_id()
        dev2 = qfe.announce_device_id()
        check(
            "D2 probe_machine_gpu_uuid & announce_device_id emit canonical UUID once via nvidia-smi fallback",
            dev1 == g1_uuid and dev2 == g1_uuid and len(spoken) == 1
            and g1_uuid in spoken[0] and "https://www.quantfunc.com/account" in spoken[0],
            (dev1, dev2, spoken),
        )

        # 3. Native _LIB path preferred and strictly rejects OS hostname / non-UUID strings
        qfe._LIB = object()
        qfe._CACHED_MACHINE_GPU_UUID = None
        qfe.has_native_trust_api = lambda _l: True
        qfe.query_hardware_ids = lambda lib=None, device_id=0: {"machine_gpu_uuid": g2_uuid.upper()}
        dev_native = qfe.probe_machine_gpu_uuid(force_refresh=True)
        qfe._CACHED_MACHINE_GPU_UUID = None
        qfe.query_hardware_ids = lambda lib=None, device_id=0: {"machine_gpu_uuid": "DESKTOP-ALICE.local"}
        qfe._find_nvidia_smi = lambda: None
        dev_host_rejected = qfe.probe_machine_gpu_uuid(force_refresh=True)
        check(
            "D3 probe_machine_gpu_uuid prefers native UUID and rejects OS hostname / non-UUID strings",
            dev_native == g2_uuid and dev_host_rejected == "",
            (dev_native, dev_host_rejected),
        )

        # 3b. Non-ASCII garbled AND plain ASCII non-UUID nvidia-smi outputs degrade cleanly to "" without caching
        bad_smi_results = []
        for bad_smi in ("无法初始化 GPU\ufffd\n", "No devices were found\n", "[Not Supported]\n", "N/A\n"):
            qfe._LIB = None
            qfe._CACHED_MACHINE_GPU_UUID = None
            qfe._find_nvidia_smi = lambda: "/usr/bin/nvidia-smi"
            qfe.subprocess.check_output = lambda *_a, _b=bad_smi, **_kw: _b
            bad_smi_results.append((qfe.probe_machine_gpu_uuid(force_refresh=True), qfe._CACHED_MACHINE_GPU_UUID))
        check(
            "D3b non-ASCII and ASCII non-UUID nvidia-smi outputs degrade cleanly without forging/caching UUID",
            all(res == ("", None) for res in bad_smi_results),
            bad_smi_results,
        )

        # 3c. _format_license_auth_error forwards probed device_id and survives probe errors
        saved_ak = qfe._qf_api_key
        saved_probe = qfe.probe_machine_gpu_uuid
        try:
            fwd_calls = []

            def _fake_fmt(detail, *, keyfile_hint="", emit_event=False, device_id=None):
                fwd_calls.append((detail, keyfile_hint, emit_event, device_id))
                return "formatted-ok"

            qfe._qf_api_key = types.SimpleNamespace(format_license_auth_error=_fake_fmt)
            qfe.probe_machine_gpu_uuid = lambda: g1_uuid
            r_ok = qfe._format_license_auth_error("auth err", "bin/linux/config.json", emit_event=True)
            qfe.probe_machine_gpu_uuid = lambda: (_ for _ in ()).throw(RuntimeError("probe boom"))
            r_err = qfe._format_license_auth_error("auth err 2", "bin/linux/config.json", emit_event=True)
            check(
                "D3c _format_license_auth_error forwards device_id and tolerates probe failure",
                r_ok == "formatted-ok" and r_err == "formatted-ok"
                and fwd_calls[0][3] == g1_uuid and fwd_calls[1][3] is None,
                fwd_calls,
            )
        finally:
            qfe._qf_api_key = saved_ak
            qfe.probe_machine_gpu_uuid = saved_probe

        # 3d. Real load_lib() invokes announce_device_id ONCE outside _LIB_LOCK, ignores announce errors, and skips on 2nd call
        saved_sync = qfe._sync_host_reserved_vram_env
        saved_resolve = qfe.resolve_so_path
        saved_toolchain = qfe.assert_toolchain_compatible
        saved_needs = qfe._engine_cuda_needs
        saved_sidecars = qfe._sidecar_preloads
        saved_plan = qfe._torch_cuda_plan
        saved_ident = qfe._file_identity
        saved_cdll = qfe.ctypes.CDLL
        saved_load_ok = qfe._engine_load_ok
        saved_cuda_fam = qfe._assert_torch_cuda_family
        saved_bind = qfe._bind
        saved_marker_ver = qfe._managed_marker_version
        saved_emit_fp = qfe._emit_fingerprint
        saved_announce_fn = qfe.announce_device_id
        saved_lib_path = qfe._LIB_PATH
        saved_eng_dev = qfe._ENGINE_DEVICE
        try:
            ann_events = []
            qfe._LIB = None
            qfe._LIB_PATH = None
            qfe._sync_host_reserved_vram_env = lambda: None
            qfe.resolve_so_path = lambda: "/tmp/fake_libquantfunc.so"
            qfe.assert_toolchain_compatible = lambda *_a, **_kw: None
            qfe._engine_cuda_needs = lambda _p: []
            qfe._sidecar_preloads = lambda _p: []
            qfe._torch_cuda_plan = lambda *_a, **_kw: ([], [], [])
            qfe._file_identity = lambda _p: None
            qfe.ctypes.CDLL = lambda *_a, **_kw: object()
            qfe._engine_load_ok = lambda _p: None
            qfe._assert_torch_cuda_family = lambda *_a, **_kw: None
            fake_bound = types.SimpleNamespace(qf_set_log_level=lambda _lvl: None)
            qfe._bind = lambda _raw: fake_bound
            qfe._managed_marker_version = lambda _p: (0, 0, 28)
            qfe._emit_fingerprint = lambda: None

            def _spy_announce(device_id=0):
                ann_events.append((device_id, qfe._LIB_LOCK.locked()))
                raise RuntimeError("non-fatal announce failure")

            qfe.announce_device_id = _spy_announce
            l1 = qfe.load_lib(device_id=0)
            l2 = qfe.load_lib(device_id=0)
            check(
                "D3d load_lib calls announce_device_id once outside _LIB_LOCK and survives announce errors",
                l1 is fake_bound and l2 is fake_bound and ann_events == [(0, False)],
                ann_events,
            )
        finally:
            qfe._sync_host_reserved_vram_env = saved_sync
            qfe.resolve_so_path = saved_resolve
            qfe.assert_toolchain_compatible = saved_toolchain
            qfe._engine_cuda_needs = saved_needs
            qfe._sidecar_preloads = saved_sidecars
            qfe._torch_cuda_plan = saved_plan
            qfe._file_identity = saved_ident
            qfe.ctypes.CDLL = saved_cdll
            qfe._engine_load_ok = saved_load_ok
            qfe._assert_torch_cuda_family = saved_cuda_fam
            qfe._bind = saved_bind
            qfe._managed_marker_version = saved_marker_ver
            qfe._emit_fingerprint = saved_emit_fp
            qfe.announce_device_id = saved_announce_fn
            qfe._LIB_PATH = saved_lib_path
            qfe._ENGINE_DEVICE = saved_eng_dev

        # 4. Mutations: (a) relaxing _DEVICE_ID_UUID_RE leaks hostname; (b) dropping nvidia-smi line UUID filter forges UUID
        qfe._LIB = object()
        qfe.has_native_trust_api = lambda _l: True
        qfe.query_hardware_ids = lambda lib=None, device_id=0: {"machine_gpu_uuid": "DESKTOP-ALICE.local"}
        qfe._find_nvidia_smi = lambda: None
        mut_probe = compile_mutant(
            "probe_machine_gpu_uuid",
            lambda s: s.replace("if _DEVICE_ID_UUID_RE.fullmatch(cand):", "if bool(cand):"),
        )
        qfe._CACHED_MACHINE_GPU_UUID = None
        leaked = mut_probe(force_refresh=True)

        qfe._LIB = None
        qfe._CACHED_MACHINE_GPU_UUID = None
        qfe._find_nvidia_smi = lambda: "/usr/bin/nvidia-smi"
        qfe.subprocess.check_output = lambda *_a, **_kw: "No devices were found\n"
        mut_smi_probe = compile_mutant(
            "probe_machine_gpu_uuid",
            lambda s: s.replace(
                "and _DEVICE_ID_UUID_RE.fullmatch(norm_u) is not None",
                "",
            ),
        )
        forged_from_ascii = mut_smi_probe(force_refresh=True)
        check(
            "D4 mutations relaxing native UUID or nvidia-smi line UUID guard are caught",
            leaked == "desktop-alice.local" and bool(qfe._DEVICE_ID_UUID_RE.fullmatch(forged_from_ascii)),
            (leaked, forged_from_ascii),
        )
    finally:
        qfe._LIB = saved_lib
        qfe._CACHED_MACHINE_GPU_UUID = saved_cache
        qfe._DEVICE_ID_ANNOUNCED = saved_ann
        qfe._find_nvidia_smi = saved_find
        qfe.subprocess.check_output = saved_co
        qfe.say = saved_say
        qfe.query_hardware_ids = saved_qhw
        qfe.has_native_trust_api = saved_trust


def _test_windows_e2e_pair_id_dir_resolution():
    """Item 6: windows_install_e2e resolves immutable releases/<ver>-<set>-cu<major>-<pid[:12]>/ with pair_id."""
    pid = "713aab0b8682c8d1de628477b85d569e"
    e2e_src = (pathlib.Path(__file__).resolve().parent / "windows_install_e2e.py").read_text(encoding="utf-8")
    old_expr = "os.path.join(qfe._engine_bin_dir(), f\"{m['version']}-{m['set']}-cu{m['cuda']}\")"
    new_expr = "qfe._installed_pair_dir_for_marker(qfe._engine_bin_dir(), m, read_pair_id_fn=qfe.pe_pair_id)"
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = pathlib.Path(tmp) / "stage"
        host_src = stage_dir / "quantfunc.dll"
        kern_src = stage_dir / "libquantfunc_kernels.dll"
        rt1_src = stage_dir / "cudart64_13.dll"
        rt2_src = stage_dir / "cublas64_13.dll"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for fp, body in (
            (host_src, b"HOST"),
            (kern_src, b"KERN"),
            (rt1_src, b"RT1"),
            (rt2_src, b"RT2"),
        ):
            fp.write_bytes(body)
        file_map = {p.name: str(p) for p in (host_src, kern_src, rt1_src, rt2_src)}
        sha_map = {name: sha(pathlib.Path(p).read_bytes()) for name, p in file_map.items()}
        imm_dir, rel_dir = qfe.stage_and_commit_immutable_release(
            tmp,
            version="0.0.31",
            gpu_set="sm89",
            cuda_major=13,
            pair_id=pid,
            file_map=file_map,
            sha256_map=sha_map,
        )
        m = {
            "version": "0.0.31",
            "set": "sm89",
            "cuda": 13,
            "host": "quantfunc.dll",
            "kernel": "libquantfunc_kernels.dll",
        }
        old_fn = qfe.pe_pair_id
        try:
            qfe.pe_pair_id = lambda _p: pid
            resolved = qfe._installed_pair_dir_for_marker(tmp, m, read_pair_id_fn=qfe.pe_pair_id)
        finally:
            qfe.pe_pair_id = old_fn
        expected_dir = str(pathlib.Path(tmp) / "releases" / f"0.0.31-sm89-cu13-{pid[:12]}")
        all_four_present = all(os.path.isfile(os.path.join(resolved, fn)) for fn in file_map)
        legacy_dir_missing = not os.path.exists(os.path.join(tmp, "0.0.31-sm89-cu13"))
        check(
            "WIN-E2E-PAIRID resolves releases/<ver>-<set>-cu<major>-<pid[:12]>/ with all 4 DLLs when un-suffixed dir is absent",
            old_expr not in e2e_src
            and new_expr in e2e_src
            and resolved == expected_dir
            and resolved == str(imm_dir)
            and rel_dir.endswith(f"-{pid[:12]}")
            and all_four_present
            and legacy_dir_missing,
            (resolved, expected_dir, all_four_present, legacy_dir_missing),
        )


def _test_corrupt_active_json_disallows_legacy_fallback():
    """Corrupt/traversal active.json coexisting with a hash-matching legacy dir must report _pair_intact=False and allow self-heal."""
    host_b = b"HOST-0.0.31-cu13"
    kern_b = b"KERNEL-0.0.31-sm89-cu13"
    mf, urls, _ = _build_static_manifest(
        "0.0.31", linux_host_bytes=host_b, linux_kernel_bytes=kern_b, min_comfy="0.0.22"
    )
    host_name = HOSTS[13]
    kern_name = kernel_for(89, 13)
    with Env(Release("0.0.31"), sm=89, plugin_version="0.0.25") as env:
        qfe._load_bundled_manifest_info = lambda: (mf, True, "0.0.31")
        hits = []
        qfe._engine_http_open = lambda u: (hits.append(u), _Resp(urls[u], u))[1]
        legacy_dir = pathlib.Path(env.dir) / "0.0.31-sm89-cu13"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / host_name).write_bytes(host_b)
        (legacy_dir / kern_name).write_bytes(kern_b)
        m = {
            "version": "0.0.31",
            "set": "sm89",
            "cuda": 13,
            "sms": [89],
            "host": host_name,
            "kernel": kern_name,
            "sha256": {host_name: sha(host_b), kern_name: sha(kern_b)},
        }
        (pathlib.Path(env.dir) / ".engine-sm89-cu13.json").write_text(json.dumps(m), encoding="utf-8")
        check(
            "ACTIVE-CORRUPT baseline legacy dir intact when active.json is absent",
            qfe._pair_intact(m) is True and qfe.has_ready_so() is True,
            (qfe._pair_intact(m), qfe.has_ready_so()),
        )
        active_p = pathlib.Path(env.dir) / "active.json"
        corrupt_cases = [
            ("invalid-json", lambda: active_p.write_bytes(b"{not-json")),
            (
                "traversal",
                lambda: active_p.write_bytes(
                    json.dumps(
                        {
                            "rel_dir": "../escape",
                            "version": "0.0.31",
                            "gpu_set": "sm89",
                            "cuda_major": 13,
                            "pair_id": "a" * 32,
                        }
                    ).encode("utf-8")
                ),
            ),
        ]
        if hasattr(os, "symlink"):
            corrupt_cases.append(
                ("dangling-symlink", lambda: os.symlink(pathlib.Path(env.dir) / "missing_target.json", active_p))
            )
        for label, corrupt_fn in corrupt_cases:
            active_p.unlink(missing_ok=True)
            corrupt_fn()
            pair_res = qfe._installed_pair_dir_for_marker(env.dir, m)
            intact = qfe._pair_intact(m)
            ready = qfe.has_ready_so()
            check(
                f"ACTIVE-CORRUPT ({label}) refuses legacy fallback and matches has_ready_so()==False",
                pair_res is None and intact is False and ready is False,
                (pair_res, intact, ready),
            )
            upd = qfe.check_engine_update(manifest=mf, device_idx=0, cuda_major=13, sm=89)
            check(
                f"ACTIVE-CORRUPT ({label}) check_engine_update treats damaged install as needing repair",
                upd.get("status") == "update_available"
                and upd.get("update_available") is True
                and "corrupted" in str(upd.get("detail", "")),
                upd,
            )
            hits.clear()
            healed = qfe._install_pair_from_manifest(env.dir, 0, mf, force=False, allow_private_mirror=False)
            check(
                f"ACTIVE-CORRUPT ({label}) install(force=False) self-heals without TypeError",
                isinstance(healed, dict)
                and healed.get("version") == "0.0.31"
                and len(hits) > 0
                and not os.path.islink(active_p)
                and qfe.has_ready_so() is True
                and qfe._pair_intact(healed) is True
                and qfe._pair_intact(m) is True,
                (healed, len(hits), os.path.islink(active_p), qfe.has_ready_so(), qfe._pair_intact(m)),
            )
            hits.clear()
            reused = qfe.install_engine(0, force=False, manifest=mf, allow_private_mirror=False, cuda_major=13, sm=89)
            check(
                f"ACTIVE-CORRUPT ({label}) second install_engine(force=False) reuses repaired dir with 0 downloads",
                isinstance(reused, dict)
                and reused.get("version") == "0.0.31"
                and len(hits) == 0
                and qfe.has_ready_so() is True
                and qfe._pair_intact(reused) is True,
                (reused, len(hits), qfe.has_ready_so()),
            )


if __name__ == "__main__":
    sys.exit(main())
