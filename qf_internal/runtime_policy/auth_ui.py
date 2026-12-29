"""L1 authentication, hardware-ID, license, and cached bundle synchronization."""
from collections import OrderedDict
import contextlib
import copy
import ctypes
import hashlib
import json
import operator
import os
import re
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
import types
import weakref

from .. import _facade as _qf_fac
from ..capi import runtime_state as _rs
from ..capi import structs as _cs
from ..capi import version_probe as _vp
from ..capi import bindings as _cb
from ..installer import manifest_updater as _mu
from ..installer import dll_loader as _dl

_qf_api_key = _qf_fac.import_root_module('qf_api_key', __name__)

def resolve_license_path(config_json=None, *, keyfile=None):
    """Resolve optional local license file path from config or environment."""
    if isinstance(config_json, dict) and config_json.get("license_path"):
        return str(config_json["license_path"])
    env_lp = os.environ.get(_cs._ENV_LICENSE_PATH, "").strip()
    if env_lp:
        return env_lp
    base = keyfile or os.path.join(_mu._engine_bin_dir(), _cs._KEYFILE_BASENAME)
    cand = os.path.join(os.path.dirname(os.path.abspath(base)), ".qf_license")
    return cand if os.path.isfile(cand) else None


_DEVICE_ID_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_CACHED_MACHINE_GPU_UUID = None
_DEVICE_ID_ANNOUNCED = False
_DEVICE_ID_LOCK = threading.Lock()
_DEVICE_ID_COND = threading.Condition(_DEVICE_ID_LOCK)
_DEVICE_ID_STATE = types.SimpleNamespace(rank=0, gen=0, inflight=0)


def _normalize_gpu_uuid(raw):
    cleaned = str(raw or "").strip().lower()
    if cleaned.startswith("gpu-"):
        cleaned = cleaned[4:]
    return cleaned


def compute_machine_gpu_uuid(raw_uuids):
    """Compute canonical anonymous device ID (UUIDv5) from physical GPU UUIDs."""
    normalized = sorted({_normalize_gpu_uuid(u) for u in raw_uuids if str(u or "").strip()})
    domain_prefix = b"".join((b"QF", b"-MACHINE-", b"GPU-V1\x00"))
    buf = bytearray(domain_prefix)
    buf.extend(struct.pack("<I", len(normalized)))
    for u in normalized:
        ub = u.encode("ascii")
        buf.extend(struct.pack("<I", len(ub)))
        buf.extend(ub)
    digest = hashlib.sha256(buf).digest()
    raw16 = bytearray(digest[:16])
    raw16[6] = (raw16[6] & 0x0F) | 0x50
    raw16[8] = (raw16[8] & 0x3F) | 0x80
    hx = raw16.hex()
    uuid_str = f"{hx[0:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:32]}"
    return uuid_str, digest.hex(), normalized


def _find_nvidia_smi():
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        for cand in (
            os.path.join(sys_root, "System32", "nvidia-smi.exe"),
            os.path.join(prog_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
        ):
            if os.path.isfile(cand):
                return cand
    return None


def probe_machine_gpu_uuid(device_id=0, *, force_refresh=False):
    """Best-effort offline anonymous device ID lookup without network calls or OS hostname."""
    global _CACHED_MACHINE_GPU_UUID
    with _DEVICE_ID_LOCK:
        if not _CACHED_MACHINE_GPU_UUID:
            _DEVICE_ID_STATE.rank = 0
        if not force_refresh and _CACHED_MACHINE_GPU_UUID:
            return _CACHED_MACHINE_GPU_UUID
        if force_refresh:
            _DEVICE_ID_STATE.gen += 1
        my_gen = _DEVICE_ID_STATE.gen
        lib_snap = _rs._LIB
    dev = 0 if device_id is None else max(0, int(device_id))
    if lib_snap is not None and (_dl.has_native_trust_api(lib_snap) or _cb._bind_optional_trust(lib_snap)):
        try:
            hw = query_hardware_ids(lib=lib_snap, device_id=dev)
            cand = str(hw.get("machine_gpu_uuid") or "").strip().lower()
            if _DEVICE_ID_UUID_RE.fullmatch(cand):
                with _DEVICE_ID_LOCK:
                    if my_gen >= _DEVICE_ID_STATE.gen or _DEVICE_ID_STATE.rank < 2:
                        _CACHED_MACHINE_GPU_UUID = cand
                        _DEVICE_ID_STATE.rank = 2
                        _DEVICE_ID_STATE.gen = max(_DEVICE_ID_STATE.gen, my_gen) + 1
                        _DEVICE_ID_COND.notify_all()
                        return cand
                    if _CACHED_MACHINE_GPU_UUID:
                        return _CACHED_MACHINE_GPU_UUID
        except Exception:  # noqa: BLE001
            pass
    owned_inflight = False
    with _DEVICE_ID_LOCK:
        if not _CACHED_MACHINE_GPU_UUID:
            _DEVICE_ID_STATE.rank = 0
        if not force_refresh:
            if _CACHED_MACHINE_GPU_UUID:
                return _CACHED_MACHINE_GPU_UUID
            deadline = time.monotonic() + _mu._NVSMI_WAIT_TIMEOUT_S
            while _DEVICE_ID_STATE.inflight > 0 and not _CACHED_MACHINE_GPU_UUID:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                _DEVICE_ID_COND.wait(timeout=rem)
            if _CACHED_MACHINE_GPU_UUID:
                return _CACHED_MACHINE_GPU_UUID
        _DEVICE_ID_STATE.inflight += 1
        owned_inflight = True
    cand = ""
    try:
        nvsmi = _find_nvidia_smi()
        if nvsmi:
            popen_kwargs = {}
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            out = subprocess.check_output(
                [nvsmi, "--query-gpu=uuid", "--format=csv,noheader"],
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=5,
                **popen_kwargs,
            )
            uuids = [
                norm_u
                for line in out.splitlines()
                if (norm_u := _normalize_gpu_uuid(line)) and _DEVICE_ID_UUID_RE.fullmatch(norm_u) is not None
            ]
            if uuids:
                computed, _, _ = compute_machine_gpu_uuid(uuids)
                if _DEVICE_ID_UUID_RE.fullmatch(computed):
                    cand = computed
    except Exception:  # noqa: BLE001
        cand = ""
    finally:
        with _DEVICE_ID_LOCK:
            if owned_inflight:
                _DEVICE_ID_STATE.inflight = max(0, _DEVICE_ID_STATE.inflight - 1)
            if not _CACHED_MACHINE_GPU_UUID:
                _DEVICE_ID_STATE.rank = 0
            if cand and _DEVICE_ID_STATE.gen == my_gen and _DEVICE_ID_STATE.rank < 2:
                _CACHED_MACHINE_GPU_UUID = cand
                _DEVICE_ID_STATE.rank = 1
            result = _CACHED_MACHINE_GPU_UUID or ""
            _DEVICE_ID_COND.notify_all()
    return result


def announce_device_id(device_id=0):
    """Print the anonymous device ID once per process so users can match it in their account portal."""
    global _DEVICE_ID_ANNOUNCED
    if sys is None or sys.is_finalizing():
        return ""
    dev_id = probe_machine_gpu_uuid(device_id=device_id)
    if sys is None or sys.is_finalizing():
        return dev_id
    should_say = False
    with _DEVICE_ID_LOCK:
        if dev_id and not _DEVICE_ID_ANNOUNCED:
            _DEVICE_ID_ANNOUNCED = True
            should_say = True
    if should_say:
        try:
            _cb.say(
                f"[QuantFunc] Device ID: {dev_id} "
                "(match this anonymous ID at https://www.quantfunc.com/account)",
                flush=True,
            )
        except (ValueError, OSError):
            pass
    return dev_id


def query_hardware_ids(lib=None, device_id=0):
    """Query whole-machine hardware UUID & GPU inventory via ABI v17 #84 qf_query_hardware_ids."""
    target = _dl.load_lib() if lib is None else lib
    if target is None or not (_dl.has_native_trust_api(target) or _cb._bind_optional_trust(target)):
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with qf_query_hardware_ids (#84) is required; "
            "run 'python update.py --engine-only' to upgrade."
        )
    info = _cs.QFHardwareIdsInfo(struct_size=ctypes.sizeof(_cs.QFHardwareIdsInfo))
    st = int(target.qf_query_hardware_ids(int(device_id), ctypes.byref(info)))
    if st != _cs.QF_OK:
        raise RuntimeError(f"qf_query_hardware_ids failed (status {st}): {_cb.last_err(target)}")
    entries = []
    cap = min(int(info.entry_count), len(info.entries))
    for i in range(cap):
        ent = info.entries[i]
        entries.append({
            "physical_index": int(ent.physical_index),
            "sm_arch": int(ent.sm_arch),
            "gpu_class": int(ent.gpu_class),
            "device_name": ent.device_name.decode("utf-8", "replace").rstrip("\x00"),
            "uuid_str": ent.uuid_str.decode("utf-8", "replace").rstrip("\x00"),
        })
    return {
        "queried_device_id": int(info.queried_device_id),
        "visible_gpu_count": int(info.visible_gpu_count),
        "physical_gpu_count": int(info.physical_gpu_count),
        "used_nvml": bool(info.used_nvml),
        "matched_physical_index": int(info.matched_physical_index),
        "machine_gpu_uuid": info.machine_gpu_uuid.decode("utf-8", "replace").rstrip("\x00"),
        "machine_fingerprint_sha256": info.machine_fingerprint_sha256.decode("utf-8", "replace").rstrip("\x00"),
        "entries": entries,
    }


def get_license_tier_info(lib=None, device_id=0, license_path=None):
    """Query local license entitlement summary via ABI v17 #85 qf_get_license_tier_info."""
    target = _dl.load_lib() if lib is None else lib
    if target is None or not (_dl.has_native_trust_api(target) or _cb._bind_optional_trust(target)):
        raise RuntimeError(
            "QuantFunc PC Engine (>= 0.0.28) with qf_get_license_tier_info (#85) is required; "
            "run 'python update.py --engine-only' to upgrade."
        )
    out = _cs.QFLicenseTierInfo(struct_size=ctypes.sizeof(_cs.QFLicenseTierInfo))
    lp_bytes = _cs._enc(os.fspath(license_path)) if license_path else None
    st = int(target.qf_get_license_tier_info(int(device_id), lp_bytes, ctypes.byref(out)))
    if st != _cs.QF_OK:
        raise RuntimeError(f"qf_get_license_tier_info failed (status {st}): {_cb.last_err(target)}")
    return {
        "valid": bool(out.valid),
        "in_grace_period": bool(out.in_grace_period),
        "days_until_hard_cutoff": int(out.days_until_hard_cutoff),
        "gpu_count_bound": int(out.gpu_count_bound),
        "allow_pro_cards": bool(out.allow_pro_cards),
        "binding_epoch": int(out.binding_epoch),
        "lease_seq": int(out.lease_seq),
        "last_verified_at": int(out.last_verified_at),
        "soft_refresh_at": int(out.soft_refresh_at),
        "hard_expire_at": int(out.hard_expire_at),
        "entitlement_end_at": int(out.entitlement_end_at),
        "feature_mask": int(out.feature_mask),
        "model_allow_mask": int(out.model_allow_mask),
        "tier": out.tier.decode("utf-8", "replace").rstrip("\x00"),
        "mode": out.mode.decode("utf-8", "replace").rstrip("\x00"),
        "status_code": out.status_code.decode("utf-8", "replace").rstrip("\x00"),
    }


_FEATURE_WATERMARKED_FREE = 0x10
_FREE_WM_NOTIFIED = False
_FREE_WM_NOTIFY_LOCK = threading.Lock()


def is_free_wm_license_info(info):
    """Return True iff license info is valid and represents the Perpetual Free (Watermarked) tier."""
    if not isinstance(info, dict) or info.get("valid") is not True:
        return False
    tier = str(info.get("tier") or "").strip().lower()
    if tier == "free_wm":
        return True
    try:
        mask = int(info.get("feature_mask") or 0)
    except (TypeError, ValueError):
        return False
    return (mask & _FEATURE_WATERMARKED_FREE) != 0


def session_key_epoch():
    """Return the monotonic process API key epoch from qf_api_key (0 if unavailable)."""
    fn = getattr(_qf_api_key, "session_key_epoch", None)
    if callable(fn):
        try:
            return int(fn())
        except Exception:  # noqa: BLE001
            return 0
    return 0


def reset_free_wm_notice_state():
    """Reset the one-time Perpetual Free (Watermarked) notice flag (for tests)."""
    global _FREE_WM_NOTIFIED
    with _FREE_WM_NOTIFY_LOCK:
        _FREE_WM_NOTIFIED = False


def maybe_log_free_wm_notice(lib, device_id=0, license_path=None):
    """Emit a single non-blocking notice after model load when running Perpetual Free (Watermarked)."""
    global _FREE_WM_NOTIFIED
    if lib is None:
        return False
    with _FREE_WM_NOTIFY_LOCK:
        if _FREE_WM_NOTIFIED:
            return False
    if not (_dl.has_native_trust_api(lib) or _cb._bind_optional_trust(lib)):
        return False
    try:
        info = get_license_tier_info(lib=lib, device_id=device_id, license_path=license_path)
    except Exception:  # noqa: BLE001
        return False
    if not is_free_wm_license_info(info):
        return False
    with _FREE_WM_NOTIFY_LOCK:
        if _FREE_WM_NOTIFIED:
            return False
        _FREE_WM_NOTIFIED = True
    try:
        _cb.say(
            "[QuantFunc] Perpetual Free (Watermarked) tier active: outputs include a translucent "
            "QuantFunc watermark.",
            flush=True,
        )
    except (ValueError, OSError):
        pass
    return True


class _AuthRuntimeError(RuntimeError):
    """Auth failure already enriched with structured guidance."""


def _format_license_auth_error(detail, keyfile_hint, *, emit_event=False):
    """Build user-actionable auth guidance without leaking internal details."""
    if _qf_api_key is not None and callable(getattr(_qf_api_key, "format_license_auth_error", None)):
        try:
            dev_id = probe_machine_gpu_uuid()
        except Exception:  # noqa: BLE001
            dev_id = ""
        return _qf_api_key.format_license_auth_error(
            detail, keyfile_hint=keyfile_hint, emit_event=emit_event, device_id=dev_id or None
        )
    safe_detail = re.sub(
        r"qf_[A-Za-z0-9_-]{8,}",
        "qf_***",
        re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\r\n\t]+",
            " ",
            re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", str("" if detail is None else detail)),
        ),
    )
    low_detail = safe_detail.lower()
    if "LIC_FILE_SECURITY" in safe_detail:
        return (
            "QuantFunc local file security check failed: verify ownership and permissions on your QuantFunc "
            f"config directory (see https://www.quantfunc.com/install or https://www.quantfunc.com/account) "
            f"({safe_detail})."
        )
    if "API_KEY_REQUIRED" in safe_detail or "KM_NEED_KEY" in safe_detail:
        return (
            "QuantFunc API key required: sign in at https://www.quantfunc.com/account to get an API key "
            "(https://www.quantfunc.com/#pricing), and enter it (qf_...) in the loader's api_key field, "
            f"set QUANTFUNC_API_KEY, or update {keyfile_hint} ({safe_detail})."
        )
    if "SUBSCRIPTION_PAST_DUE" in safe_detail:
        return (
            "QuantFunc subscription payment is past due: update your payment method at "
            f"https://www.quantfunc.com/account?tab=billing (https://www.quantfunc.com/#pricing) ({safe_detail})."
        )
    explicit_invalid = any(tok in low_detail for tok in ("invalid", "expired")) or bool(re.search(r"\b401\b", low_detail))
    if not explicit_invalid and (
        "SUBSCRIPTION_REQUIRED" in safe_detail
        or "subscription" in low_detail
        or "multi-gpu" in low_detail
        or "license required" in low_detail
    ):
        return (
            "QuantFunc subscription is inactive or required: manage your subscription at "
            "https://www.quantfunc.com/account (https://www.quantfunc.com/#pricing), or enter an API key (qf_...) "
            f"in the loader's api_key field, set QUANTFUNC_API_KEY, or update {keyfile_hint} ({safe_detail})."
        )
    return (
        f"Your QuantFunc API key is invalid or expired. Please sign in at https://www.quantfunc.com/account "
        f"to purchase a valid license (https://www.quantfunc.com/#pricing), or enter a valid API key (qf_...) "
        f"in the loader's api_key field, set QUANTFUNC_API_KEY, or update {keyfile_hint} ({safe_detail})."
    )


_CONFIG_JSON_CACHE = OrderedDict()
_CONFIG_JSON_CACHE_LOCK = threading.Lock()


def clear_config_json_cache():
    """Clear the bounded in-process config JSON cache."""
    with _CONFIG_JSON_CACHE_LOCK:
        _CONFIG_JSON_CACHE.clear()


def _read_json_dict_best_effort(path):
    if not path:
        return {}
    try:
        st_pre = os.stat(path)
    except OSError:
        return {}
    if not stat.S_ISREG(st_pre.st_mode):
        return {}
    if st_pre.st_ino != 0 and st_pre.st_size <= _mu._MAX_CONFIG_JSON_CACHE_BYTES:
        cache_key = (_mu._canon_cache_path(path), *_mu._stat4(st_pre))
        with _CONFIG_JSON_CACHE_LOCK:
            cached = _CONFIG_JSON_CACHE.get(cache_key)
            if cached is not None:
                _CONFIG_JSON_CACHE.move_to_end(cache_key)
                return copy.deepcopy(cached)
    try:
        fh, fst_pre = _mu._open_regular_ro_nonblock(path)
        with fh:
            raw = fh.read()
            fst_post = os.fstat(fh.fileno())
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    if (
        fst_pre.st_ino != 0
        and fst_pre.st_size <= _mu._MAX_CONFIG_JSON_CACHE_BYTES
        and _mu._stat4(st_pre) == _mu._stat4(fst_pre)
        and _mu._stat4(fst_pre) == _mu._stat4(fst_post)
        and len(raw) == fst_pre.st_size
    ):
        store_key = (_mu._canon_cache_path(path), *_mu._stat4(fst_pre))
        with _CONFIG_JSON_CACHE_LOCK:
            if store_key not in _CONFIG_JSON_CACHE:
                while len(_CONFIG_JSON_CACHE) >= _mu._CONFIG_JSON_CACHE_MAX_ENTRIES:
                    _CONFIG_JSON_CACHE.popitem(last=False)
            _CONFIG_JSON_CACHE[store_key] = copy.deepcopy(doc)
            _CONFIG_JSON_CACHE.move_to_end(store_key)
    return copy.deepcopy(doc)


def _default_cache_dir():
    """Resolve default QuantFunc cache directory matching C++ TrustedCacheFile and Python SDK."""
    env_cache = os.environ.get("QF_CACHE_DIR", "").strip()
    if env_cache:
        return env_cache
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return os.path.join(local_app, "quantfunc")
    else:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg_cache:
            return os.path.join(xdg_cache, "quantfunc")
    try:
        home = os.path.expanduser("~")
    except Exception:  # noqa: BLE001
        home = ""
    if home and home != "~":
        return os.path.join(home, ".cache", "quantfunc")
    return os.path.join(_qf_fac.PLUGIN_ROOT, "cache")


_BUNDLE_SYNC_MARKER = ".qf_bundle_sync_v1"
_BUNDLE_SYNC_CUTOFF_TS = 1797519000.0
_BUNDLE_SYNC_IDS = (
    "9852fd34-b82e-4abb-85ca-b9b842e5d802",
    "d0e9272a-50fa-4a2c-915f-ad608bbc4423",
    "8da7946a-22f8-4f41-94aa-216377b9e3e5",
    "fa7a1438-8238-4161-ba1e-27bd26f0abee",
)


def _refresh_stale_cached_bundles(cache_dir):
    """One-time, symlink-safe refresh of stale local cached model bundle entries."""
    if (
        os.environ.get(_cs._ENV_OFFLINE_MANIFEST, "").strip().lower() in _mu._TRUTHY_ENV
        or os.environ.get("QF_OFFLINE_MANIFEST", "").strip().lower() in _mu._TRUTHY_ENV
    ):
        return 0
    if not isinstance(cache_dir, str):
        return 0
    raw_dir = cache_dir.strip()
    if not raw_dir:
        return 0
    norm_dir = raw_dir.rstrip("/\\")
    if not norm_dir:
        norm_dir = raw_dir[0]
    elif len(norm_dir) == 2 and norm_dir[1] == ":" and raw_dir[2:3] in ("/", "\\"):
        norm_dir = raw_dir[:3]
    try:
        dir_st = os.lstat(norm_dir)
    except OSError:
        return 0
    if not stat.S_ISDIR(dir_st.st_mode):
        return 0
    use_dir_fd = (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and os.lstat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.open in os.supports_dir_fd
        and os.replace in os.supports_dir_fd
    )
    dir_fd = None
    if use_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            dir_fd = os.open(norm_dir, dir_flags)
        except OSError:
            return 0
    try:
        if dir_fd is not None:
            def _lstat_entry(name):
                return os.lstat(name, dir_fd=dir_fd)

            def _unlink_entry(name):
                os.unlink(name, dir_fd=dir_fd)

            def _open_entry(name, flags):
                return os.open(name, flags, 0o600, dir_fd=dir_fd)

            def _replace_entry(src, dst):
                os.replace(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            def _lstat_entry(name):
                return os.lstat(os.path.join(norm_dir, name))

            def _unlink_entry(name):
                os.unlink(os.path.join(norm_dir, name))

            def _open_entry(name, flags):
                return os.open(os.path.join(norm_dir, name), flags, 0o600)

            def _replace_entry(src, dst):
                os.replace(os.path.join(norm_dir, src), os.path.join(norm_dir, dst))

        try:
            _lstat_entry(_BUNDLE_SYNC_MARKER)
            return 0
        except FileNotFoundError:
            pass
        except OSError:
            return 0

        removed = 0
        had_unlink_error = False
        for mid in _BUNDLE_SYNC_IDS:
            fname = f"km_{mid}.env"
            try:
                st = _lstat_entry(fname)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:
                try:
                    _unlink_entry(fname)
                    removed += 1
                except OSError:
                    had_unlink_error = True

        if had_unlink_error:
            return removed

        tmp_name = f"{_BUNDLE_SYNC_MARKER}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = None
        created_tmp = False
        try:
            fd = _open_entry(tmp_name, flags)
            created_tmp = True
            try:
                os.write(fd, b"1\n")
            finally:
                os.close(fd)
                fd = None
            _replace_entry(tmp_name, _BUNDLE_SYNC_MARKER)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if created_tmp:
                try:
                    _unlink_entry(tmp_name)
                except OSError:
                    pass
        return removed
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass


_BUNDLE_SYNCED_DIRS = OrderedDict()
_BUNDLE_SYNCED_LOCK = threading.Lock()


def clear_bundle_sync_cache():
    """Clear the bounded in-process bundle-sync directory cache."""
    with _BUNDLE_SYNCED_LOCK:
        _BUNDLE_SYNCED_DIRS.clear()


def _refresh_stale_cached_bundles_cached(cache_dir):
    """Stat-keyed cache around _refresh_stale_cached_bundles with marker lstat and reparse-point guards."""
    if (
        os.environ.get(_cs._ENV_OFFLINE_MANIFEST, "").strip().lower() in _mu._TRUTHY_ENV
        or os.environ.get("QF_OFFLINE_MANIFEST", "").strip().lower() in _mu._TRUTHY_ENV
    ):
        return 0
    if not isinstance(cache_dir, str):
        return 0
    raw_dir = cache_dir.strip()
    if not raw_dir:
        return 0
    norm_dir = raw_dir.rstrip("/\\")
    if not norm_dir:
        norm_dir = raw_dir[0]
    elif len(norm_dir) == 2 and norm_dir[1] == ":" and raw_dir[2:3] in ("/", "\\"):
        norm_dir = raw_dir[:3]
    try:
        dir_st = os.lstat(norm_dir)
    except OSError:
        return 0
    if not stat.S_ISDIR(dir_st.st_mode) or _mu._is_reparse_point(dir_st):
        return 0
    canon_dir = _mu._canon_cache_path(norm_dir)
    dir_sig = (dir_st.st_dev, dir_st.st_ino, dir_st.st_mtime_ns)
    marker_path = os.path.join(norm_dir, _BUNDLE_SYNC_MARKER)
    if dir_st.st_ino != 0:
        with _BUNDLE_SYNCED_LOCK:
            cached_sig = _BUNDLE_SYNCED_DIRS.get(canon_dir)
        if cached_sig == dir_sig:
            marker_ok = False
            try:
                mk_st = os.lstat(marker_path)
                marker_ok = stat.S_ISREG(mk_st.st_mode) and not _mu._is_reparse_point(mk_st)
            except OSError:
                marker_ok = False
            if marker_ok:
                with _BUNDLE_SYNCED_LOCK:
                    if _BUNDLE_SYNCED_DIRS.get(canon_dir) == dir_sig:
                        _BUNDLE_SYNCED_DIRS.move_to_end(canon_dir)
                return 0
            with _BUNDLE_SYNCED_LOCK:
                if _BUNDLE_SYNCED_DIRS.get(canon_dir) == dir_sig:
                    _BUNDLE_SYNCED_DIRS.pop(canon_dir, None)
    removed = _refresh_stale_cached_bundles(cache_dir)
    try:
        post_dir_st = os.lstat(norm_dir)
        if (
            stat.S_ISDIR(post_dir_st.st_mode)
            and not _mu._is_reparse_point(post_dir_st)
            and post_dir_st.st_ino != 0
        ):
            post_mk_st = os.lstat(marker_path)
            if stat.S_ISREG(post_mk_st.st_mode) and not _mu._is_reparse_point(post_mk_st):
                post_sig = (post_dir_st.st_dev, post_dir_st.st_ino, post_dir_st.st_mtime_ns)
                with _BUNDLE_SYNCED_LOCK:
                    if canon_dir not in _BUNDLE_SYNCED_DIRS:
                        while len(_BUNDLE_SYNCED_DIRS) >= _mu._BUNDLE_SYNCED_DIRS_MAX_ENTRIES:
                            _BUNDLE_SYNCED_DIRS.popitem(last=False)
                    _BUNDLE_SYNCED_DIRS[canon_dir] = post_sig
                    _BUNDLE_SYNCED_DIRS.move_to_end(canon_dir)
    except OSError:
        pass
    return removed


def _read_auth_config_docs():
    override = _cs._resolve_keyfile_override_env()
    raw_keyfile = override or os.path.join(_mu._engine_bin_dir(), _cs._KEYFILE_BASENAME)
    user_doc = _read_json_dict_best_effort(raw_keyfile)
    default_doc = _read_json_dict_best_effort(os.path.join(os.path.dirname(raw_keyfile), "config.default.json"))
    return user_doc, default_doc


def _read_fallback_endpoints_defaults():
    """Read effective fallback_endpoints list (env > user config key > default config key > [])."""
    user_doc, default_doc = _read_auth_config_docs()
    return _cs._resolve_fallback_endpoints(user_doc, default_doc)


def _read_auth_config_defaults():
    user_doc, default_doc = _read_auth_config_docs()
    eff_fn = getattr(_qf_api_key, "effective_api_key", None) if _qf_api_key is not None else None
    mem_key = eff_fn() if callable(eff_fn) else None
    if isinstance(mem_key, str):
        eff_key = mem_key
    else:
        env_key = os.environ.get("QUANTFUNC_API_KEY", "").strip()
        file_key = user_doc.get("api_key", "") if isinstance(user_doc.get("api_key"), str) else ""
        if not file_key.strip() and isinstance(default_doc.get("api_key"), str):
            file_key = default_doc.get("api_key", "")
        eff_key = env_key or file_key.strip()

    env_url = os.environ.get("QF_SERVER_URL", "").strip()
    u_url = user_doc.get("server_url", "") if isinstance(user_doc.get("server_url"), str) else ""
    d_url = default_doc.get("server_url", "") if isinstance(default_doc.get("server_url"), str) else ""
    eff_url = env_url or u_url.strip() or d_url.strip() or "https://service.quantfunc.com"

    cache_dir = _default_cache_dir()
    if not os.path.isdir(cache_dir):
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError:
            pass
    return eff_key, eff_url, cache_dir


def _extract_auth_overrides_from_config(config_json):
    if not config_json:
        return None, None, None
    doc = config_json
    if isinstance(doc, (bytes, bytearray)):
        try:
            doc = bytes(doc).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return None, None, None
    if isinstance(doc, str):
        s = doc.strip()
        if not s:
            return None, None, None
        try:
            doc = json.loads(s)
        except ValueError:
            return None, None, None
    if not isinstance(doc, dict):
        return None, None, None
    ak = doc.get("api_key")
    su = doc.get("server_url")
    cd = doc.get("cache_dir")
    return (
        ak.strip() if isinstance(ak, str) and ak.strip() else None,
        su.strip() if isinstance(su, str) and su.strip() else None,
        cd.strip() if isinstance(cd, str) and cd.strip() else None,
    )


def _resolve_api_key_override(api_key_override):
    """Resolve explicit loader/session key or qfk token ref via qf_api_key."""
    if not isinstance(api_key_override, str):
        return None
    raw = api_key_override.strip()
    if not raw:
        return None
    if _qf_api_key is not None and raw.startswith(getattr(_qf_api_key, "REF_PREFIX", "qfk:")):
        field_fn = getattr(_qf_api_key, "field_key", None)
        if callable(field_fn):
            return field_fn(raw)
    return raw


_PLUGIN_CODE_LOCK = threading.Lock()
_EXPLICIT_PLUGIN_CODE = None


def set_plugin_code(code):
    """Set or clear the process-wide plugin promo code (silent None on empty/invalid input)."""
    global _EXPLICIT_PLUGIN_CODE
    norm = _cs._normalize_plugin_promo_code(code)
    value = norm if norm else None
    with _PLUGIN_CODE_LOCK:
        _EXPLICIT_PLUGIN_CODE = value
    return value


def get_plugin_code():
    """Return the effective normalized 8-char plugin promo code, or None if unset/invalid."""
    with _PLUGIN_CODE_LOCK:
        explicit = _EXPLICIT_PLUGIN_CODE
    if explicit:
        return explicit
    env_code = _cs._resolve_env_plugin_promo_code()
    return env_code if env_code else None


_AUTH_SYNC_CACHE = OrderedDict()
_AUTH_SYNC_INFLIGHT = {}
_AUTH_SYNC_STATE = types.SimpleNamespace(seq=0, epoch=0)
_AUTH_SYNC_LOCK = threading.Lock()
_LOADED_AUTH_LIBS = weakref.WeakSet()
_LOADED_AUTH_LIBS_LOCK = threading.Lock()


def _register_loaded_auth_lib(lib):
    if lib is None:
        return
    try:
        with _LOADED_AUTH_LIBS_LOCK:
            _LOADED_AUTH_LIBS.add(lib)
    except TypeError:
        pass


def _snapshot_loaded_auth_libs():
    seen = set()
    out = []
    with _LOADED_AUTH_LIBS_LOCK:
        candidates = list(_LOADED_AUTH_LIBS)
    rs_lib = getattr(_rs, "_LIB", None)
    if rs_lib is not None:
        candidates.append(rs_lib)
    for lib in candidates:
        if lib is None:
            continue
        lid = id(lib)
        if lid in seen:
            continue
        seen.add(lid)
        out.append(lib)
    return out


def refresh_loaded_native_auth(*, api_key=None, clear=False):
    """Invalidate Python caches and push the saved key (or empty string on clear) to live native libs."""
    clear_config_json_cache()
    clear_auth_sync_cache()
    refreshed = 0
    for lib in _snapshot_loaded_auth_libs():
        fn = getattr(lib, "qf_auth_configure", None)
        if fn is None or not callable(fn):
            continue
        try:
            if clear:
                _def_key, def_url, def_cache = _read_auth_config_defaults()
                eff_fallbacks_json = _cs._serialize_fallback_endpoints(_read_fallback_endpoints_defaults())
                eff_promo = str(get_plugin_code() or "")
                cfg, bound_fn = _cs._bind_and_build_auth_config(
                    lib,
                    server_url=str(def_url or ""),
                    api_key="",
                    cache_dir=str(def_cache or ""),
                    device_id=0,
                    plugin_promo_code=eff_promo,
                    fallback_endpoints=eff_fallbacks_json,
                    engine_version_fn=_vp.engine_version_tuple,
                )
                with auth_sync_external_bypass(lib):
                    rc = int(bound_fn(ctypes.byref(cfg)))
                if rc == _cs.QF_OK:
                    refreshed += 1
                else:
                    try:
                        _cb.say(
                            f"[QuantFunc] warning: qf_auth_configure(clear) returned status {rc}: {_cb.last_err(lib)}",
                            flush=True,
                        )
                    except (ValueError, OSError):
                        pass
            else:
                if _sync_native_auth_config(lib, api_key_override=api_key):
                    refreshed += 1
        except Exception:  # noqa: BLE001
            continue
    return refreshed


def _sweep_dead_auth_refs_locked():
    for k in [k for k, (ref, _fp) in _AUTH_SYNC_CACHE.items() if ref() is None]:
        _AUTH_SYNC_CACHE.pop(k, None)
    for k in [k for k, entry in _AUTH_SYNC_INFLIGHT.items() if entry[0]() is None]:
        _AUTH_SYNC_INFLIGHT.pop(k, None)


def clear_auth_sync_cache(lib=None):
    """Clear auth-sync deduplication state globally or for a single native library handle."""
    with _AUTH_SYNC_LOCK:
        _sweep_dead_auth_refs_locked()
        _AUTH_SYNC_STATE.seq += 1
        _AUTH_SYNC_STATE.epoch += 1
        if lib is None:
            _AUTH_SYNC_CACHE.clear()
            for entry in _AUTH_SYNC_INFLIGHT.values():
                entry[1] = _AUTH_SYNC_STATE.epoch
                entry[3] = True
        else:
            lid = id(lib)
            _AUTH_SYNC_CACHE.pop(lid, None)
            entry = _AUTH_SYNC_INFLIGHT.get(lid)
            if entry is not None and entry[0]() is lib:
                entry[1] = _AUTH_SYNC_STATE.epoch
                entry[3] = True


@contextlib.contextmanager
def auth_sync_external_bypass(lib):
    """Invalidate auth cache and taint any overlapping sync calls during direct qf_auth_configure."""
    if lib is None or not isinstance(lib, ctypes.CDLL):
        yield
        return
    lid = id(lib)
    try:
        lib_ref = weakref.ref(lib)
    except TypeError:
        lib_ref = None
    ext_gen = 0
    with _AUTH_SYNC_LOCK:
        _sweep_dead_auth_refs_locked()
        _AUTH_SYNC_CACHE.pop(lid, None)
        _AUTH_SYNC_STATE.seq += 1
        _AUTH_SYNC_STATE.epoch += 1
        ext_gen = _AUTH_SYNC_STATE.seq
        if lib_ref is not None:
            prev = _AUTH_SYNC_INFLIGHT.get(lid)
            if prev is not None and prev[0]() is lib:
                prev[1] = _AUTH_SYNC_STATE.epoch
                prev[2].add(ext_gen)
                prev[3] = True
            else:
                _AUTH_SYNC_INFLIGHT[lid] = [lib_ref, _AUTH_SYNC_STATE.epoch, {ext_gen}, True]
    try:
        yield
    finally:
        with _AUTH_SYNC_LOCK:
            _sweep_dead_auth_refs_locked()
            _AUTH_SYNC_CACHE.pop(lid, None)
            _AUTH_SYNC_STATE.epoch += 1
            cur = _AUTH_SYNC_INFLIGHT.get(lid)
            if lib_ref is not None and cur is not None and cur[0]() is lib:
                cur[1] = _AUTH_SYNC_STATE.epoch
                cur[2].discard(ext_gen)
                cur[3] = True
                if not cur[2]:
                    _AUTH_SYNC_INFLIGHT.pop(lid, None)


_UNSET_EFFECTIVE_API_KEY = object()


def resolve_effective_api_key(api_key_override=None):
    """Resolve the single effective API key string once (explicit override -> session override -> env/config default -> '')."""
    ov_key = _resolve_api_key_override(api_key_override)
    if ov_key:
        return str(ov_key)
    eff_fn = getattr(_qf_api_key, "effective_api_key", None) if _qf_api_key is not None else None
    mem_key = eff_fn() if callable(eff_fn) else None
    if isinstance(mem_key, str):
        return mem_key
    def_key, _def_url, _def_cache = _read_auth_config_defaults()
    return str(def_key or "")


def _sync_native_auth_config(
    lib,
    *,
    api_key_override=None,
    server_url=None,
    cache_dir=None,
    device_id=0,
    plugin_promo_code=None,
    fallback_endpoints=None,
    resolved_effective_api_key=_UNSET_EFFECTIVE_API_KEY,
):
    """Push effective auth configuration via single-channel #6 qf_auth_configure (CDLL fail-closed, mock-safe)."""
    if lib is None:
        return False
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    fn = getattr(lib, "qf_auth_configure", None)
    if fn is None or not callable(fn):
        if is_real_cdll:
            raise RuntimeError("QuantFunc engine library is missing qf_auth_configure")
        return False
    _register_loaded_auth_lib(lib)
    def_key, def_url, def_cache = _read_auth_config_defaults()
    eff_fallbacks = (
        _cs._normalize_fallback_endpoints(fallback_endpoints)
        if fallback_endpoints is not None
        else _read_fallback_endpoints_defaults()
    )
    eff_fallbacks_json = _cs._serialize_fallback_endpoints(eff_fallbacks)
    if resolved_effective_api_key is not _UNSET_EFFECTIVE_API_KEY:
        eff_key = str(resolved_effective_api_key or "")
    else:
        ov_key = _resolve_api_key_override(api_key_override)
        eff_key = str((ov_key if ov_key else def_key) or "")
    eff_url = str((server_url.strip() if isinstance(server_url, str) and server_url.strip() else def_url) or "")
    eff_cache = str((os.fspath(cache_dir).strip() if cache_dir else def_cache) or "")
    try:
        _refresh_stale_cached_bundles_cached(eff_cache)
    except Exception:  # noqa: BLE001
        pass
    eff_dev = max(0, operator.index(device_id))
    eff_promo = str((_cs._normalize_plugin_promo_code(plugin_promo_code) or (get_plugin_code() or "")) or "")
    cfg, fn = _cs._bind_and_build_auth_config(
        lib,
        server_url=eff_url,
        api_key=eff_key,
        cache_dir=eff_cache,
        device_id=eff_dev,
        plugin_promo_code=eff_promo,
        fallback_endpoints=eff_fallbacks_json,
        engine_version_fn=_vp.engine_version_tuple,
    )
    lid = id(lib)
    lib_ref = None
    fp = None
    my_gen = 0
    my_epoch = 0
    if is_real_cdll:
        fp = (
            eff_url,
            hashlib.sha256(eff_key.encode("utf-8")).hexdigest(),
            eff_cache,
            eff_dev,
            eff_promo,
            eff_fallbacks_json,
            int(cfg.struct_size),
        )
        try:
            lib_ref = weakref.ref(lib)
        except TypeError:
            lib_ref = None
        while True:
            wait_ev = None
            with _AUTH_SYNC_LOCK:
                _sweep_dead_auth_refs_locked()
                cached = _AUTH_SYNC_CACHE.get(lid)
                if cached is not None and cached[0]() is lib and cached[1] == fp:
                    _AUTH_SYNC_CACHE.move_to_end(lid)
                    return True
                prev = _AUTH_SYNC_INFLIGHT.get(lid)
                if (
                    prev is not None
                    and prev[0]() is lib
                    and len(prev) >= 6
                    and prev[4] == fp
                    and not prev[3]
                    and prev[5] is not None
                ):
                    wait_ev = prev[5]
                else:
                    _AUTH_SYNC_CACHE.pop(lid, None)
                    _AUTH_SYNC_STATE.seq += 1
                    my_gen = _AUTH_SYNC_STATE.seq
                    if lib_ref is not None:
                        if prev is not None and prev[0]() is lib:
                            prev[2].add(my_gen)
                            prev[3] = True
                            if len(prev) >= 6 and prev[5] is not None:
                                prev[5].set()
                                prev[5] = None
                            my_epoch = prev[1]
                        else:
                            _AUTH_SYNC_STATE.epoch += 1
                            my_epoch = _AUTH_SYNC_STATE.epoch
                            _AUTH_SYNC_INFLIGHT[lid] = [lib_ref, my_epoch, {my_gen}, False, fp, threading.Event()]
                    break
            if wait_ev is not None:
                wait_ev.wait(timeout=10.0)
                with _AUTH_SYNC_LOCK:
                    _sweep_dead_auth_refs_locked()
                    cached = _AUTH_SYNC_CACHE.get(lid)
                    if cached is not None and cached[0]() is lib and cached[1] == fp:
                        _AUTH_SYNC_CACHE.move_to_end(lid)
                        return True
                    # Leader failed or diverged: loop to register our own sync.
                    cur_after = _AUTH_SYNC_INFLIGHT.get(lid)
                    if cur_after is not None and len(cur_after) >= 6 and cur_after[5] is wait_ev:
                        # Avoid spinning if wait timed out on a wedged leader: proceed with own call.
                        _AUTH_SYNC_CACHE.pop(lid, None)
                        _AUTH_SYNC_STATE.seq += 1
                        my_gen = _AUTH_SYNC_STATE.seq
                        if lib_ref is not None:
                            cur_after[2].add(my_gen)
                            cur_after[3] = True
                            my_epoch = cur_after[1]
                        break
    st = None
    try:
        st = int(fn(ctypes.byref(cfg)))
    finally:
        if is_real_cdll:
            with _AUTH_SYNC_LOCK:
                _sweep_dead_auth_refs_locked()
                cur = _AUTH_SYNC_INFLIGHT.get(lid)
                cur_matches_lib = lib_ref is not None and cur is not None and cur[0]() is lib
                if cur_matches_lib:
                    cur[2].discard(my_gen)
                if st != _cs.QF_OK:
                    _AUTH_SYNC_CACHE.pop(lid, None)
                    _AUTH_SYNC_STATE.epoch += 1
                    if cur_matches_lib:
                        cur[1] = _AUTH_SYNC_STATE.epoch
                        cur[3] = True
                elif (
                    cur_matches_lib
                    and cur[1] == my_epoch
                    and not cur[3]
                    and len(cur[2]) == 0
                ):
                    if lid not in _AUTH_SYNC_CACHE:
                        while len(_AUTH_SYNC_CACHE) >= _mu._AUTH_SYNC_CACHE_MAX_ENTRIES:
                            _AUTH_SYNC_CACHE.popitem(last=False)
                    _AUTH_SYNC_CACHE[lid] = (lib_ref, fp)
                    _AUTH_SYNC_CACHE.move_to_end(lid)
                else:
                    _AUTH_SYNC_CACHE.pop(lid, None)
                if cur_matches_lib and not cur[2]:
                    ev_done = cur[5] if len(cur) >= 6 else None
                    _AUTH_SYNC_INFLIGHT.pop(lid, None)
                    if ev_done is not None:
                        ev_done.set()
    if st != _cs.QF_OK:
        detail = _cb.last_err(lib)
        if st == _cs.QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(detail, f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
            )
        raise RuntimeError(f"qf_auth_configure failed (status {st}): {detail}")
    return True


def enforce_multigpu_entitlement(lib, world_size, device_id=0, *, api_key_override=None):
    """Enforce section 8.7 multi-GPU entitlement for world_size > 1 via qf_upscale_plan_tiles."""
    eff_world = int(world_size)
    if eff_world <= 1:
        return
    eff_dev = max(0, operator.index(device_id))
    _sync_native_auth_config(lib, api_key_override=api_key_override, device_id=eff_dev)
    if lib is None:
        return
    is_real_cdll = isinstance(lib, ctypes.CDLL)
    plan_fn = getattr(lib, "qf_upscale_plan_tiles", None)
    if plan_fn is None or not callable(plan_fn):
        if is_real_cdll:
            raise RuntimeError("QuantFunc engine library is missing qf_upscale_plan_tiles for multi-GPU authorization")
        return
    def_fn = getattr(lib, "qf_default_upscale_tile_plan_params", None)
    p = def_fn() if callable(def_fn) else _cs.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(_cs.QFUpscaleTilePlanParams))
    if getattr(p, "struct_size", 0) == 0:
        p.struct_size = ctypes.sizeof(_cs.QFUpscaleTilePlanParams)
    out_tiles = ctypes.c_int32(0)
    p.full_height = 64
    p.full_width = 64
    p.num_frames = 1
    p.scale_factor = 2
    p.align_multiple = 16
    p.rank = 0
    p.world_size = eff_world
    p.flags = int(getattr(p, "flags", 0) or 0) | _cs.QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD
    p.out_tiles = None
    p.out_tiles_cap = 0
    p.out_num_tiles = ctypes.pointer(out_tiles)
    st = int(plan_fn(ctypes.byref(p)))
    if st != _cs.QF_OK:
        detail = _cb.last_err(lib)
        if st == _cs.QF_ERR_AUTH:
            raise _AuthRuntimeError(
                _format_license_auth_error(detail, f"bin/{_cs._BIN_SUBDIR}/{_cs._KEYFILE_BASENAME}", emit_event=True)
            )
        raise RuntimeError(f"QuantFunc multi-GPU authorization failed (status {st}): {detail}")


def _on_post_load_announce(lib, device_id=None):
    _register_loaded_auth_lib(lib)
    announce_device_id(device_id=device_id)

if _on_post_load_announce not in _rs.POST_LOAD_HOOKS:
    _rs.POST_LOAD_HOOKS.append(_on_post_load_announce)
