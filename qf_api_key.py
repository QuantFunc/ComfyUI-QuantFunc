"""The API key a QuantFunc loader takes from its own field (a valid key typed there wins; config.json is
then not read).

ComfyUI saves every widget value into the workflow (saved and exported files, copy/paste, the browser's autosave, the
`workflow` text of every image and video) and every prompt input into the `prompt` text of every image and video, its
history and "Export (API)". It has no secret widget a custom node can use: its only secret channel is hardcoded to the
two comfy.org keys (execution.SENSITIVE_EXTRA_DATA_KEYS). So the key is never a widget value or a prompt value:

  * web/quantfunc_api_key.js: the field is ComfyUI's native text row, never saved (serialize = false) and showing only
    "" (default) or the shortened key. It POSTs a typed key to /quantfunc/api_key and queues only the reference it gets
    back (or POSTs {"key": "", "clear": true} to clear a previously saved personal key);
  * this module keeps the key in this ComfyUI process, behind that reference, and turns the reference back into the key
    for the loader (field_key). A reference means nothing to another process, or after a restart.
User config.json is where a personal key persists: a well-formed key the field POSTs is saved there,
and a field with nothing typed shows only the user's own config.json key, shortened (GET, empty by default when no
personal key is saved - never config.default.json's starter key). The whole key never goes back to the browser.
Every QuantFunc loader gets the hidden `api_key` input from add_api_key_input, in the same post-registration loop that
gives it `log_level`; the field's script draws the field on exactly the QuantFunc nodes that declare it.
"""
import functools
import hashlib
import hmac
import inspect
import json
import logging
import os
import re
import sys
import tempfile
import threading
from urllib.parse import urlsplit


class _ConsoleSafe(logging.Filter):
    """Fallback console-safe filter when qf_api_key is imported without qf_engine."""

    def filter(self, record):
        try:
            text = record.getMessage()
        except (TypeError, ValueError):
            return True
        enc = getattr(sys.stderr, "encoding", None) or getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            text.encode(enc)
        except LookupError:
            text = text.encode("ascii", "backslashreplace").decode("ascii")
        except UnicodeEncodeError:
            text = text.encode(enc, "backslashreplace").decode(enc, "replace")
        record.msg, record.args = text, None
        return True


def _get_logger():
    """Return this module's console-safe logger without creating a bare logger on import."""
    qfe_mod = (
        sys.modules.get(f"{__package__}.qf_engine") if __package__ else None
    ) or sys.modules.get("qf_engine")
    if qfe_mod is not None and callable(getattr(qfe_mod, "logger", None)):
        return qfe_mod.logger(__name__)
    log = logging.getLogger(__name__)
    if not any(type(f).__name__ == "_ConsoleSafe" for f in log.filters):
        log.addFilter(_ConsoleSafe())
    return log

# QuantFunc API keys follow the format "qf_" + 64 lowercase hex digits (32 random bytes).
# Any other shape is treated as a typo and refused locally, never sent.
KEY_FORMAT = re.compile(r"qf_[0-9a-f]{64}")
REF_PREFIX = "qfk:"
_REF_HEX = 32          # 128 bits of an HMAC-SHA256: unguessable
_MAX_FIELD = 1024      # longer than any key: the route refuses it, which also bounds what one request can store
_SECRET = os.urandom(32)   # per process, so a reference found in an image names nothing another process holds
_KEYS = {}                 # reference -> the text the field POSTed
_SESSION_KEY_EPOCH = 0
_SESSION_KEY_OVERRIDE = None  # str (in-memory key or "" when disk persist failed), else None
_SESSION_KEY_EPOCH_LOCK = threading.Lock()


def session_key_epoch():
    """Return the monotonic process epoch incremented whenever the API key is saved or cleared."""
    with _SESSION_KEY_EPOCH_LOCK:
        return _SESSION_KEY_EPOCH


def effective_api_key():
    """Return the in-memory session key override (str, incl. '') if disk persist failed, else None."""
    with _SESSION_KEY_EPOCH_LOCK:
        return _SESSION_KEY_OVERRIDE


def set_session_key_override(value):
    """Set or clear (None) the in-memory session key override."""
    global _SESSION_KEY_OVERRIDE
    with _SESSION_KEY_EPOCH_LOCK:
        _SESSION_KEY_OVERRIDE = value if isinstance(value, str) else None


def bump_session_key_epoch():
    """Advance and return the process API key epoch."""
    global _SESSION_KEY_EPOCH
    with _SESSION_KEY_EPOCH_LOCK:
        _SESSION_KEY_EPOCH += 1
        return _SESSION_KEY_EPOCH


def _notify_auth_key_changed(*, api_key=None, clear=False):
    """Invalidate cached config/auth state and refresh loaded native libraries after key save/clear."""
    bump_session_key_epoch()
    pkg = __package__
    mod_name = f"{pkg}.qf_internal.runtime_policy.auth_ui" if pkg else "qf_internal.runtime_policy.auth_ui"
    auth_ui = sys.modules.get(mod_name) or sys.modules.get("qf_internal.runtime_policy.auth_ui")
    if auth_ui is None:
        return 0
    refresh_fn = getattr(auth_ui, "refresh_loaded_native_auth", None)
    if callable(refresh_fn):
        try:
            return refresh_fn(api_key=api_key, clear=clear)
        except Exception:  # noqa: BLE001
            pass
    for fn_name in ("clear_config_json_cache", "clear_auth_sync_cache"):
        fn = getattr(auth_ui, fn_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass
    return 0
# The plugin ships its defaults (server_url, a starter key) as config.default.json and never ships config.json, the
# user's file: ComfyUI-Manager's update stashes a modified tracked file and never restores it, which would drop a saved
# key at every update.
DEFAULTS_NAME = "config.default.json"
# Keeps one entry per distinct text POSTed while this process runs, never evicted. Only someone who can queue
# prompts on this ComfyUI can grow it; cap it if that ever matters.


def remember(key):
    """Keep `key` in this process; return the reference a prompt may carry instead of it. The same key gives the same
    reference for the whole process, so an unchanged field leaves the loader's inputs, and ComfyUI's cache, unchanged."""
    ref = REF_PREFIX + hmac.new(_SECRET, key.encode("utf-8"), hashlib.sha256).hexdigest()[:_REF_HEX]
    _KEYS[ref] = key
    return ref


def field_key(value):
    """The loader field's key, from the value its prompt carries: None when the field is empty (or absent: without the
    field's script there is no field), which leaves the key to QUANTFUNC_API_KEY / config.json as before. Anything else
    that is not a reference to a well-formed key is refused loud; no message ever contains the value."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise RuntimeError("qf_native: this loader's api_key input is not text. Leave it to the loader's API key field.")
    key = _KEYS.get(value.strip())
    if key is None and value.strip().startswith(REF_PREFIX):
        raise RuntimeError("qf_native: this prompt's API key was entered in another ComfyUI session (the key is kept "
                           "only in memory, never in the prompt). Enter the key in the loader's API key field again and "
                           "queue the prompt again.")
    if key is None:
        raise RuntimeError("qf_native: this prompt carries an API key as plain text. A key in a prompt is saved into "
                           "every image and video the prompt makes, so it is not used. Enter the key in the loader's "
                           "API key field (it is kept out of saved workflows and images), or put it in config.json. A "
                           "script can POST {\"key\": ...} to /quantfunc/api_key and send the reference it returns.")
    if not KEY_FORMAT.fullmatch(key):
        raise RuntimeError("qf_native: the text in this loader's API key field is not a QuantFunc API key (a key is "
                           "qf_ followed by 64 characters 0-9 and a-f). Paste the whole key from your QuantFunc account, "
                           "or empty the field to use the key in config.json.")
    return key


def shortened(key):
    """All of a key the browser may see (masked preview): qf_ and the first and last 4 characters after it."""
    head = "qf_" if key.startswith("qf_") else ""
    body = key[len(head):]
    return "" if not key else f"{head}{body[:4]}\u2026{body[-4:]}" if len(body) > 8 else f"{head}\u2026"


def _defaults_path(keyfile):
    return os.path.join(os.path.dirname(keyfile), DEFAULTS_NAME)


def config_to_read(keyfile):
    """The user's config.json, or before the first save the shipped defaults beside it."""
    default = _defaults_path(keyfile)
    return default if not os.path.exists(keyfile) and os.path.exists(default) else keyfile


def _load(path):
    """The JSON object in `path`: {} when there is no file, None when it is unreadable or not an object."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)
    except (OSError, ValueError):
        return None
    return c if isinstance(c, dict) else None


def load_defaults(keyfile):
    """The shipped defaults JSON object beside `keyfile`, or {} when absent or unreadable."""
    return _load(_defaults_path(keyfile)) or {}


def saved_key(keyfile):
    """Only the user's own config.json api_key (never the shipped starter key in config.default.json),
    so loader nodes default to an empty api_key field until the user explicitly saves a personal key."""
    key = (_load(keyfile) or {}).get("api_key", "")
    return key.strip() if isinstance(key, str) else ""


def clear_key(keyfile):
    """Clear api_key in an existing user config.json, keeping every other field. No-op when absent."""
    if not os.path.exists(keyfile):
        return False
    return save_key(keyfile, "")


def save_key(keyfile, key):
    """Make `key` config.json's api_key, keeping every other field (the shipped defaults' when there is no config.json
    yet). Atomic: a temp file beside it, then os.replace. False, and nothing written, when the file cannot be read."""
    c = _load(config_to_read(keyfile))
    if c is None:
        return False
    c["api_key"] = key
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(keyfile) or ".", prefix=".config.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(c, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, keyfile)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return True


def add_api_key_input(cls, published):
    """Give a loader node the hidden `api_key` input (hidden: ComfyUI never makes a widget for it, so nothing is saved by
    position). Running the node resolves the value first (field_key: an unusable value raises before the loader runs),
    then runs the loader with the key published in `published` (a ContextVar; None = no field key), which the family
    build hands to every lazy engine it makes. The node function keeps its name, docstring and parameters (plus a
    keyword-only `api_key`) for anything that inspects it; the node's own spec dicts are never modified."""
    base_inputs = cls.INPUT_TYPES      # bound to cls
    run = getattr(cls, cls.FUNCTION)

    def INPUT_TYPES(_cls):
        spec = dict(base_inputs())
        spec["hidden"] = {**spec.get("hidden", {}), "api_key": ("STRING", {})}
        return spec

    @functools.wraps(run)
    def _run(self, *args, api_key="", **kwargs):
        token = published.set(field_key(api_key))
        try:
            return run(self, *args, **kwargs)
        finally:
            published.reset(token)

    sig = inspect.signature(run)
    params = list(sig.parameters.values())
    at = next((i for i, p in enumerate(params) if p.kind is inspect.Parameter.VAR_KEYWORD), len(params))
    params.insert(at, inspect.Parameter("api_key", inspect.Parameter.KEYWORD_ONLY, default=""))
    _run.__signature__ = sig.replace(parameters=params)
    cls.INPUT_TYPES = classmethod(INPUT_TYPES)
    setattr(cls, cls.FUNCTION, _run)
    return cls


def register_route(routes, keyfile, device_id_getter=None):
    """Add /quantfunc/api_key to ComfyUI's route table (PromptServer.instance.routes); `keyfile()` is config.json's path.
    GET -> {"shown": user config.json's key shortened, or "" when unset} (plus "device_id" when `device_id_getter` is
    provided). POST {"key": text, "clear": bool?} -> {"ref": reference ("" for an empty key), "saved": whether
    config.json was updated (true for a well-formed key or an explicit clear: true on an existing config.json),
    "shown": ...}; contradictory clear: true with non-empty key -> 400. Neither ever answers with, or logs, the whole
    key."""
    from aiohttp import web

    async def get_key(request):
        body = {"shown": shortened(saved_key(keyfile()))}
        if callable(device_id_getter):
            try:
                dev_id = sanitize_device_id(device_id_getter())
            except Exception:  # noqa: BLE001
                dev_id = ""
            body["device_id"] = dev_id
        return web.json_response(body)

    async def post_key(request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        key = body.get("key") if isinstance(body, dict) else None
        clear_flag = body.get("clear", False) if isinstance(body, dict) else False
        if not isinstance(key, str) or len(key) > _MAX_FIELD or not isinstance(clear_flag, bool):
            return web.json_response({"error": 'expected a JSON object {"key": "<the API key>"}'}, status=400)
        key = key.strip()
        if clear_flag and key:
            return web.json_response({"error": "clear cannot be combined with a non-empty key"}, status=400)
        saved = False
        if clear_flag:
            kf = keyfile()
            exists_before = False
            persist_failed = False
            try:
                try:
                    os.stat(kf)
                    exists_before = True
                except FileNotFoundError:
                    exists_before = False
                saved = clear_key(kf)
                if exists_before and not saved:
                    persist_failed = True
            except OSError:
                persist_failed = True
            set_session_key_override("" if persist_failed else None)
            _notify_auth_key_changed(clear=True)
        elif KEY_FORMAT.fullmatch(key):
            persist_failed = False
            try:
                saved = save_key(keyfile(), key)
                if not saved:
                    persist_failed = True
            except OSError:
                persist_failed = True            # keep in-memory key for this session even if disk write failed
            set_session_key_override(key if persist_failed else None)
            _notify_auth_key_changed(api_key=key)
        return web.json_response({"ref": remember(key) if key else "", "saved": saved,
                                  "shown": shortened(saved_key(keyfile()))})

    routes.get("/quantfunc/api_key")(get_key)
    routes.post("/quantfunc/api_key")(post_key)


_DEFAULT_UPGRADE_URL = "https://www.quantfunc.com/#pricing"
_DEFAULT_ACCOUNT_URL = "https://www.quantfunc.com/account"
_DEFAULT_INSTALL_URL = "https://www.quantfunc.com/install"
_DEFAULT_BILLING_URL = "https://www.quantfunc.com/account?tab=billing"
_GUIDANCE_URL_MAX_LEN = 256
_ALLOWED_GUIDANCE_HOSTS = frozenset(("www.quantfunc.com", "quantfunc.com"))
_GUIDANCE_URL_SUFFIX_RE = re.compile(r"^/[A-Za-z0-9._~/?#=&-]*$")
_GUIDANCE_PREFIX_RE = re.compile(
    r"^\[QF_GUIDANCE:([A-Z0-9_]{1,64})\]\s*(.*?)\s*\(pricing:\s*(\S+)\s*\|\s*account:\s*(\S+)\)\s*$"
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_API_KEY_ANY_RE = re.compile(r"qf_[A-Za-z0-9_-]{8,}")
_DEVICE_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def sanitize_device_id(value):
    """Return canonical lowercase anonymous device UUID, or '' for non-UUID / malformed values."""
    if not isinstance(value, str):
        return ""
    cleaned = value.strip().lower()
    return cleaned if _DEVICE_ID_RE.fullmatch(cleaned) is not None else ""

_GUIDANCE_CODE_DEFAULTS = {
    "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED": {
        "http_status": 403,
        "requires_api_key": True,
        "action": "subscribe_and_set_api_key",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "API_KEY_REQUIRED": {
        "http_status": 401,
        "requires_api_key": True,
        "action": "set_api_key",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "INVALID_API_KEY": {
        "http_status": 401,
        "requires_api_key": True,
        "action": "check_api_key",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "SUBSCRIPTION_REQUIRED": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "subscribe",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "SUBSCRIPTION_PAST_DUE": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "update_payment_method",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_BILLING_URL,
    },
    "MACHINE_LIMIT_REACHED": {
        "http_status": 409,
        "requires_api_key": False,
        "action": "unbind_or_upgrade",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "UPGRADE_REQUIRED": {
        "http_status": 426,
        "requires_api_key": False,
        "action": "upgrade_client",
        "upgrade_url": _DEFAULT_INSTALL_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "PRO_CARD_NOT_ALLOWED": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "upgrade",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "GPU_COUNT_LIMIT_EXCEEDED": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "upgrade",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "BINDING_OFFLINE_LOCKED": {
        "http_status": 409,
        "requires_api_key": False,
        "action": "manage_devices",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "K_SM120_USE_NVFP4": {
        "http_status": 400,
        "requires_api_key": False,
        "action": "use_nvfp4",
        "upgrade_url": _DEFAULT_INSTALL_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "TRIAL_ACCOUNT_LOGIN_REQUIRED": {
        "http_status": 403,
        "requires_api_key": True,
        "action": "sign_in_and_set_api_key",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "EMAIL_VERIFICATION_REQUIRED": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "verify_email",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "DISPOSABLE_EMAIL_NOT_ALLOWED": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "use_standard_email",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "LICENSE_USER_MISMATCH": {
        "http_status": 403,
        "requires_api_key": True,
        "action": "check_api_key",
        "upgrade_url": _DEFAULT_UPGRADE_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
    "LIC_FILE_SECURITY": {
        "http_status": 403,
        "requires_api_key": False,
        "action": "fix_license_file_permissions",
        "upgrade_url": _DEFAULT_INSTALL_URL,
        "account_url": _DEFAULT_ACCOUNT_URL,
    },
}


def plan_tiers():
    """Return QuantFunc Plan A tier specification (weighted GPU seats, 4-SM consumer & workstation tiers)."""
    return {
        "free": {
            "price_usd_mo": 0,
            "seats": 0,
            "non_int4_offline": True,
            "int4_trial_days": 7,
            "excluded_families": ("ideogram46", "fibo2", "qwenimage21", "flux2_dev", "flux2_klein_9b"),
        },
        "vip": {
            "price_usd_mo": 12,
            "price_usd_yr": 120,
            "seats": 1,
            "max_gpus_per_machine": 2,
            "allow_pro_cards": False,
            "plan_code": "pc-vip",
            "uid_only": True,
        },
        "studio": {
            "price_usd_mo": 69,
            "price_usd_yr": 690,
            "seats": 6,
            "max_gpus_per_machine": 4,
            "allow_pro_cards": True,
            "plan_code": "pc-studio",
            "uid_only": True,
        },
        "team": {
            "price_usd_mo": 219,
            "price_usd_yr": 2190,
            "seats": 20,
            "max_gpus_per_machine": 8,
            "allow_pro_cards": True,
            "plan_code": "pc-team",
            "uid_only": True,
        },
    }


def is_allowed_guidance_url(url):
    """Strict safe-charset URL allowlist for official QuantFunc pricing/account links."""
    if not isinstance(url, str) or not (1 <= len(url) <= _GUIDANCE_URL_MAX_LEN):
        return False
    if not url.startswith("https://"):
        return False
    rest = url[len("https://"):]
    cut = len(rest)
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1 and idx < cut:
            cut = idx
    authority = rest[:cut]
    suffix = rest[cut:]
    if authority not in _ALLOWED_GUIDANCE_HOSTS:
        return False
    if suffix:
        if _GUIDANCE_URL_SUFFIX_RE.fullmatch(suffix) is None:
            return False
        if suffix.count("?") > 1 or suffix.count("#") > 1:
            return False
        if "?" in suffix and "#" in suffix and suffix.index("?") > suffix.index("#"):
            return False
        path_only = suffix.split("#", 1)[0].split("?", 1)[0]
        if ".." in path_only.split("/"):
            return False
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc in _ALLOWED_GUIDANCE_HOSTS


def sanitize_guidance_url(url, default=_DEFAULT_ACCOUNT_URL):
    """Return `url` when strictly allowlisted, else safe fallback QuantFunc URL."""
    if is_allowed_guidance_url(url):
        return url
    return default if is_allowed_guidance_url(default) else _DEFAULT_ACCOUNT_URL


def redact_api_keys(text):
    """Strip ANSI/control characters and redact QuantFunc API keys (`qf_...`)."""
    if text is None:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(text))
    cleaned = _CTRL_CHARS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    return _API_KEY_ANY_RE.sub("qf_***", cleaned)


def parse_auth_guidance(detail):
    """Parse head-anchored `[QF_GUIDANCE:<CODE>]` structured payload from native error text."""
    raw = str(detail or "").rstrip()
    m = _GUIDANCE_PREFIX_RE.match(raw)
    if m is None:
        return None
    code = m.group(1)
    msg = re.sub(r"\[QF_GUIDANCE:[^\]]*\]", "", redact_api_keys(m.group(2)))
    msg = re.sub(r"\s{2,}", " ", msg).strip()
    meta = _GUIDANCE_CODE_DEFAULTS.get(code)
    if meta is None:
        def_up = _DEFAULT_UPGRADE_URL
        def_acc = _DEFAULT_ACCOUNT_URL
        known = False
        http_status = 0
        requires_api_key = False
        action = ""
    else:
        def_up = meta["upgrade_url"]
        def_acc = meta["account_url"]
        known = True
        http_status = meta["http_status"]
        requires_api_key = meta["requires_api_key"]
        action = meta["action"]
    out = {
        "error_code": code,
        "known_code": known,
        "http_status": http_status,
        "requires_api_key": requires_api_key,
        "action": action,
        "message": msg,
        "upgrade_url": sanitize_guidance_url(m.group(3), default=def_up),
        "account_url": sanitize_guidance_url(m.group(4), default=def_acc),
    }
    used_m = re.search(r'"?slots_used"?\s*[:=]\s*(\d+)', msg)
    lim_m = re.search(r'"?slots_limit"?\s*[:=]\s*(\d+)', msg)
    if not (used_m and lim_m):
        pair_m = re.search(r"\b(\d+)/(\d+)\s+(?:seats?|devices?)\b", msg)
        if pair_m:
            out["slots_used"] = int(pair_m.group(1))
            out["slots_limit"] = int(pair_m.group(2))
    else:
        out["slots_used"] = int(used_m.group(1))
        out["slots_limit"] = int(lim_m.group(1))
    ended_m = re.search(r'"?trial_ended_at"?\s*[:=]\s*([^\s,;\)]+)', msg)
    if ended_m:
        out["trial_ended_at"] = ended_m.group(1)
    return out


def emit_auth_guidance(guidance):
    """Best-effort publish structured auth guidance over ComfyUI PromptServer WebSocket."""
    if not isinstance(guidance, dict):
        return False
    srv_mod = sys.modules.get("server")
    ps = getattr(srv_mod, "PromptServer", None) if srv_mod is not None else None
    srv = getattr(ps, "instance", None) if ps is not None else None
    send_sync = getattr(srv, "send_sync", None) if srv is not None else None
    if not callable(send_sync):
        return False
    code = str(guidance.get("error_code") or "")
    meta = _GUIDANCE_CODE_DEFAULTS.get(code)
    payload = dict(guidance)
    payload["upgrade_url"] = sanitize_guidance_url(
        payload.get("upgrade_url"),
        default=meta["upgrade_url"] if meta else _DEFAULT_UPGRADE_URL,
    )
    payload["account_url"] = sanitize_guidance_url(
        payload.get("account_url"),
        default=meta["account_url"] if meta else _DEFAULT_ACCOUNT_URL,
    )
    if payload.get("message") is not None:
        payload["message"] = redact_api_keys(str(payload["message"]))
    if "device_id" in payload:
        clean_dev = sanitize_device_id(payload.get("device_id"))
        if clean_dev:
            payload["device_id"] = clean_dev
        else:
            payload.pop("device_id", None)
    try:
        send_sync("quantfunc.auth_guidance", payload)
        return True
    except Exception:  # noqa: BLE001
        return False


def _log_auth_guidance(message, device_id=""):
    """Emit a redacted actionable guidance warning to the ComfyUI server console."""
    clean_msg = redact_api_keys(str(message or "")).strip()
    if not clean_msg:
        return
    clean_dev = sanitize_device_id(device_id)
    log = _get_logger()
    if clean_dev:
        log.warning("[QuantFunc] %s (Device ID: %s)", clean_msg, clean_dev)
    else:
        log.warning("[QuantFunc] %s", clean_msg)


def format_license_auth_error(detail, *, keyfile_hint="bin/linux/config.json", emit_event=False, device_id=None):
    """Format actionable license/auth guidance without exposing internal details."""
    clean_dev = sanitize_device_id(device_id)
    parsed = parse_auth_guidance(detail)
    if parsed is not None:
        if parsed["error_code"] == "INVALID_API_KEY":
            base_msg = str(parsed.get("message") or "").strip()
            if "purchase a valid license" not in base_msg.lower():
                inv_lead = (
                    f"Your QuantFunc API key is invalid or expired. Please sign in at {_DEFAULT_ACCOUNT_URL} "
                    "to purchase a valid license, or update your API key."
                )
                parsed["message"] = f"{inv_lead} ({base_msg})" if base_msg else inv_lead
        out = (
            f"[QF_GUIDANCE:{parsed['error_code']}] {parsed['message']} "
            f"(pricing: {parsed['upgrade_url']} | account: {parsed['account_url']})"
        )
        if emit_event:
            ev = dict(parsed)
            if clean_dev:
                ev["device_id"] = clean_dev
            emit_auth_guidance(ev)
        _log_auth_guidance(out, clean_dev)
        return out

    msg = redact_api_keys(detail)
    low = msg.lower()
    if "K_SM120_USE_NVFP4" in msg:
        meta = _GUIDANCE_CODE_DEFAULTS["K_SM120_USE_NVFP4"]
        body = (
            "Please select the NVFP4 (*_nvfp4.safetensors) checkpoint "
            "for RTX 50 / Blackwell (SM120) GPUs instead of generic 4-bit weights."
        )
        out = (
            f"[QF_GUIDANCE:K_SM120_USE_NVFP4] {body} "
            f"(pricing: {meta['upgrade_url']} | account: {meta['account_url']})"
        )
        if emit_event:
            ev = {
                "error_code": "K_SM120_USE_NVFP4",
                "known_code": True,
                "http_status": meta["http_status"],
                "requires_api_key": meta["requires_api_key"],
                "action": meta["action"],
                "message": body,
                "upgrade_url": meta["upgrade_url"],
                "account_url": meta["account_url"],
            }
            if clean_dev:
                ev["device_id"] = clean_dev
            emit_auth_guidance(ev)
        _log_auth_guidance(out, clean_dev)
        return out
    if "426" in msg or "UPGRADE_REQUIRED" in msg or "KM_UPGRADE_REQUIRED" in msg:
        out = (
            "QuantFunc plugin/engine upgrade required (HTTP 426 UPGRADE_REQUIRED): "
            f"run `python update.py` to update to the latest version ({msg})."
        )
        if emit_event:
            meta = _GUIDANCE_CODE_DEFAULTS["UPGRADE_REQUIRED"]
            ev = {
                "error_code": "UPGRADE_REQUIRED",
                "known_code": True,
                "http_status": meta["http_status"],
                "requires_api_key": meta["requires_api_key"],
                "action": meta["action"],
                "message": out,
                "upgrade_url": meta["upgrade_url"],
                "account_url": meta["account_url"],
            }
            if clean_dev:
                ev["device_id"] = clean_dev
            emit_auth_guidance(ev)
        _log_auth_guidance(out, clean_dev)
        return out
    if re.search(r"\b409\b", msg) or "MACHINE_LIMIT_REACHED" in msg or "slots_used" in low:
        used_m = re.search(r'"?slots_used"?\s*[:=]\s*(\d+)', msg)
        lim_m = re.search(r'"?slots_limit"?\s*[:=]\s*(\d+)', msg)
        slot_txt = (
            f" ({used_m.group(1)}/{lim_m.group(1)} seats used)"
            if (used_m and lim_m)
            else " (account seat quota reached; quotas: Personal 1 seat / <=2 consumer GPUs, Studio 6 seats / <=4 GPUs, Team 20 seats / <=8 GPUs)"
        )
        out = (
            f"QuantFunc seat quota reached{slot_txt}: weighted GPU seats follow your QuantFunc account. "
            f"Release an unused machine seat or upgrade your plan at {_DEFAULT_ACCOUNT_URL} / {_DEFAULT_UPGRADE_URL} ({msg})."
        )
        if emit_event:
            meta = _GUIDANCE_CODE_DEFAULTS["MACHINE_LIMIT_REACHED"]
            ev = {
                "error_code": "MACHINE_LIMIT_REACHED",
                "known_code": True,
                "http_status": meta["http_status"],
                "requires_api_key": meta["requires_api_key"],
                "action": meta["action"],
                "message": out,
                "upgrade_url": meta["upgrade_url"],
                "account_url": meta["account_url"],
            }
            if used_m and lim_m:
                ev["slots_used"] = int(used_m.group(1))
                ev["slots_limit"] = int(lim_m.group(1))
            if clean_dev:
                ev["device_id"] = clean_dev
            emit_auth_guidance(ev)
        _log_auth_guidance(out, clean_dev)
        return out
    def _emit_and_log(code, text):
        if emit_event:
            meta = _GUIDANCE_CODE_DEFAULTS[code]
            ev = {
                "error_code": code,
                "known_code": True,
                "http_status": meta["http_status"],
                "requires_api_key": meta["requires_api_key"],
                "action": meta["action"],
                "message": text,
                "upgrade_url": meta["upgrade_url"],
                "account_url": meta["account_url"],
            }
            if clean_dev:
                ev["device_id"] = clean_dev
            emit_auth_guidance(ev)
        _log_auth_guidance(text, clean_dev)
        return text

    if "LIC_FILE_SECURITY" in msg:
        return _emit_and_log(
            "LIC_FILE_SECURITY",
            f"QuantFunc local file security check failed: verify ownership and permissions on your QuantFunc "
            f"config directory (see {_DEFAULT_INSTALL_URL} or {_DEFAULT_ACCOUNT_URL}) ({msg}).",
        )
    if "API_KEY_REQUIRED" in msg or "KM_NEED_KEY" in msg:
        return _emit_and_log(
            "API_KEY_REQUIRED",
            f"QuantFunc API key required: sign in at {_DEFAULT_ACCOUNT_URL} to get an API key "
            f"({_DEFAULT_UPGRADE_URL}), and enter it (qf_...) in the loader's api_key field, "
            f"set QUANTFUNC_API_KEY, or update {keyfile_hint} ({msg}).",
        )
    if "SUBSCRIPTION_PAST_DUE" in msg:
        return _emit_and_log(
            "SUBSCRIPTION_PAST_DUE",
            f"QuantFunc subscription payment is past due: update your payment method at "
            f"{_DEFAULT_BILLING_URL} ({_DEFAULT_UPGRADE_URL}) ({msg}).",
        )
    explicit_invalid = any(tok in low for tok in ("invalid", "expired")) or bool(re.search(r"\b401\b", low))
    if not explicit_invalid and (
        "SUBSCRIPTION_REQUIRED" in msg
        or "subscription inactive" in low
        or "subscription required" in low
        or "multi-gpu" in low
        or "license required" in low
    ):
        return _emit_and_log(
            "SUBSCRIPTION_REQUIRED",
            f"QuantFunc subscription is inactive or required: manage your subscription at "
            f"{_DEFAULT_ACCOUNT_URL} ({_DEFAULT_UPGRADE_URL}), or enter an API key (qf_...) "
            f"in the loader's api_key field, set QUANTFUNC_API_KEY, or update {keyfile_hint} ({msg}).",
        )
    lead = (
        f"Your QuantFunc API key is invalid or expired. Please sign in at {_DEFAULT_ACCOUNT_URL} to purchase "
        f"a valid license ({_DEFAULT_UPGRADE_URL})"
    )
    if "LIC_" in msg or "license" in low or "QF_ERR_AUTH" in msg:
        return _emit_and_log(
            "INVALID_API_KEY",
            f"{lead}, or enter a valid API key (qf_...) in the loader's api_key "
            f"field / QUANTFUNC_API_KEY / {keyfile_hint}. "
            f"Official formats and community-standard 4-bit weights stay free and offline on single-GPU ({msg}).",
        )
    return _emit_and_log(
        "INVALID_API_KEY",
        f"{lead}, or enter a valid API key (qf_...) in the loader's api_key "
        f"field, set QUANTFUNC_API_KEY, or update {keyfile_hint} ({msg}).",
    )
