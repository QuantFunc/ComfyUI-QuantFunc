"""L0 optional C-API symbol binding and console-safe diagnostics."""
import builtins
import functools
import inspect
import logging
import math
import os
import sys
import traceback
import types

from . import constants as _qf_capi_ext
from . import runtime_state as _rs
from . import structs as _cs

def make_status_runtime_error(msg, status):
    """Tag a RuntimeError with integer C-API status code (survives QF_DIAG_STRIPPED=1)."""
    exc = RuntimeError(msg)
    exc.qf_status = int(status)
    return exc


def _sync_host_reserved_vram_env():
    """Propagate ComfyUI extra_reserved_memory() and explicitness to QF_HOST_RESERVED_VRAM_* env vars."""
    if os.environ.get(_cs._ENV_HOST_RESERVED_VRAM_MB, "").strip():
        if not os.environ.get(_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT, "").strip():
            os.environ[_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT] = "1"
        return False

    def _clear_explicit():
        os.environ.pop(_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT, None)

    _sys = sys
    if _sys is None:
        _clear_explicit()
        return False
    cmm = _sys.modules.get("comfy.model_management")
    if cmm is None:
        comfy_pkg = _sys.modules.get("comfy")
        cmm = getattr(comfy_pkg, "model_management", None) if comfy_pkg is not None else None
    fn = getattr(cmm, "extra_reserved_memory", None)
    if not callable(fn):
        _clear_explicit()
        return False
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        _clear_explicit()
        return False
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        _clear_explicit()
        return False
    if isinstance(raw, float) and not math.isfinite(raw):
        _clear_explicit()
        return False
    if raw < 0:
        _clear_explicit()
        return False
    cli_args_mod = _sys.modules.get("comfy.cli_args")
    if cli_args_mod is None:
        comfy_pkg = _sys.modules.get("comfy")
        cli_args_mod = getattr(comfy_pkg, "cli_args", None) if comfy_pkg is not None else None
    cli_args = getattr(cli_args_mod, "args", None) if cli_args_mod is not None else None
    raw_arg = getattr(cli_args, "reserve_vram", None) if cli_args is not None else None
    explicit_cli = (
        raw_arg is not None
        and not isinstance(raw_arg, bool)
        and isinstance(raw_arg, (int, float))
        and math.isfinite(raw_arg)
        and raw_arg >= 0
    )
    os.environ[_cs._ENV_HOST_RESERVED_VRAM_MB] = str(int(raw) >> 20)
    os.environ[_cs._ENV_HOST_RESERVED_VRAM_EXPLICIT] = "1" if explicit_cli else "0"
    return True


def _bind_optional_vae(lib):
    """Non-intrusively probe and bind all 11 optional qf_vae_* symbols; sets lib._qf_has_vae_api."""
    fns = []
    for name, restype, argtypes in _cs._OPTIONAL_VAE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_vae_api = True
    except (AttributeError, TypeError):
        pass
    return True


def _bind_optional_vae_encode(lib):
    """Non-intrusively probe and bind all 4 optional qf_vae_encode* symbols; sets lib._qf_has_vae_encode_api."""
    fns = []
    for name, restype, argtypes in _cs._OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_encode_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_vae_encode_api = True
    except (AttributeError, TypeError):
        pass
    return True


def _bind_optional_enhance(lib):
    """Non-intrusively probe and bind all 4 optional qf_enhance_* symbols; sets lib._qf_has_enhance_api."""
    fns = []
    for name, restype, argtypes in _cs._OPTIONAL_ENHANCE_CAPI_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_enhance_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_enhance_api = True
    except (AttributeError, TypeError):
        pass
    return True


def _bind_optional_audio(lib):
    """Probe and bind Audio VAE lifecycle symbols (#43..#52)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_AUDIO_CAPI_SIGNATURES, cache_attr="_qf_has_audio_api")


def _bind_optional_audio_ex(lib):
    """Probe and bind ABI v17 Audio VAE Extended symbols (#58..#63)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_AUDIO_EX_CAPI_SIGNATURES, cache_attr="_qf_has_audio_ex_api")


def _bind_optional_upscaler(lib):
    """Probe and bind ABI v17 unified LatentResizer3D/2D upscaler symbols (#64..#71)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_UPSCALER_CAPI_SIGNATURES, cache_attr="_qf_has_upscaler_api")


def _bind_optional_openh3(lib):
    """Probe and bind ABI v17 Open-H3 Sharp/RoI/PSSR symbols (#72..#74)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_OPENH3_CAPI_SIGNATURES, cache_attr="_qf_has_openh3_api")


def _bind_optional_vsr(lib):
    """Probe and bind ABI v17 VSR symbols (#75..#82)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_VSR_CAPI_SIGNATURES, cache_attr="_qf_has_vsr_api")


def _bind_optional_flow_lock(lib):
    """Probe and bind ABI v17 Face Refine v2 PyrLK flow-lock symbol (#83)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES, cache_attr="_qf_has_flow_lock_api")


def _bind_optional_trust(lib):
    """Probe and bind ABI v17 hardware UUID & license tier query symbols (#84..#85)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_TRUST_CAPI_SIGNATURES, cache_attr="_qf_has_trust_api")


def _bind_optional_clip(lib):
    """Probe and bind ABI v17 Universal Fast CLIP symbols (#86..#94)."""
    return _cs.bind_optional_signatures(lib, _cs._OPTIONAL_CLIP_CAPI_SIGNATURES, cache_attr="_qf_has_clip_api")


def _bind_optional_introspection(lib):
    """Probe and bind optional v0.0.30 introspection symbols (#95..#96) with cached negative sentinel."""
    if lib is None:
        return False
    all_bound = _cs.bind_optional_signatures(
        lib,
        _qf_capi_ext._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES,
        cache_attr="_qf_has_introspection_capi",
    )
    bound_syms = []
    for _name, _restype, _argtypes in _qf_capi_ext._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES:
        _fn = getattr(lib, _name, None)
        if _fn is not None and callable(_fn):
            bound_syms.append(_name)
    try:
        setattr(lib, "_qf_introspection_bound_syms", frozenset(bound_syms))
        setattr(lib, "_qf_introspection_bound", True)
    except (AttributeError, TypeError):
        pass
    return all_bound
_LOG_INFO = 2


def info(msg, *args, flush=True):
    """Plugin detail line; printed only when log level is info or lower."""
    if _rs._LOG_LEVEL is not None and _rs._LOG_LEVEL <= _LOG_INFO:
        say(msg % args if args else msg, flush=flush)


# ── Console-safe output & exception boundary ─────────────────────────────────

def console_safe(text):
    """Escape characters that stdout/stderr code pages cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        if enc:
            try:
                text = text.encode(enc, "backslashreplace").decode(enc)
            except LookupError:
                text = text.encode("ascii", "backslashreplace").decode("ascii")
    return text


def say(msg, flush=True):
    """print() for plugin lines: never raises on the console's code page."""
    print(console_safe(msg), flush=flush)


class _ConsoleSafe(logging.Filter):
    """Ensure plugin log records are printable on the active console code page."""

    def filter(self, record):
        try:
            text = record.getMessage()
        except (TypeError, ValueError):
            return True
        if record.exc_info:
            text += "\n" + "".join(traceback.format_exception(*record.exc_info)).rstrip("\n")
            record.exc_info = record.exc_text = None
        if record.stack_info:
            text += "\n" + record.stack_info
            record.stack_info = None
        record.msg, record.args = console_safe(text), None
        return True


def logger(name):
    """logging.getLogger(name) with _ConsoleSafe filter attached."""
    log = logging.getLogger(name)
    if not any(isinstance(f, _ConsoleSafe) for f in log.filters):
        log.addFilter(_ConsoleSafe())
    return log


def _console_safe_one(exc):
    fields = (("strerror", "filename", "filename2") if isinstance(exc, OSError) else
              ("msg", "filename", "text") if isinstance(exc, SyntaxError) else ())
    args, values, notes = exc.args, [getattr(exc, a, None) for a in fields], getattr(exc, "__notes__", None)
    if isinstance(notes, list):
        exc.__notes__ = [console_safe(n) if isinstance(n, str) else n for n in notes]
    try:
        text = str(exc)
    except Exception:  # noqa: BLE001
        return True
    if console_safe(text) == text:
        return True
    exc.args = tuple(console_safe(a) if isinstance(a, str) else a for a in args)
    for attr, value in zip(fields, values):
        if isinstance(value, str):
            setattr(exc, attr, console_safe(value))
    try:
        now = str(exc)
    except Exception:  # noqa: BLE001
        now = ""
    if console_safe(now) == now:
        try:
            exc.qf_console_original = text
        except (AttributeError, TypeError):
            pass
        return True
    exc.args = args
    for attr, value in zip(fields, values):
        if isinstance(value, str):
            setattr(exc, attr, value)
    if isinstance(notes, list):
        exc.__notes__ = notes
    return False


def _group_members(e):
    return e.exceptions if isinstance(e, getattr(builtins, "BaseExceptionGroup", ())) else ()


def _stand_in(e):
    safe = RuntimeError(console_safe("".join(traceback.format_exception_only(type(e), e)).strip()))
    safe.qf_console_original = e
    safe.__cause__ = e.__cause__ if e.__cause__ is not None or e.__suppress_context__ else e.__context__
    safe.__context__ = e.__context__
    safe.__suppress_context__ = e.__suppress_context__
    return safe.with_traceback(e.__traceback__)


def console_safe_exception(exc):
    """Make an exception tree printable on the console code page while preserving types/chains."""
    order, pending, seen = [], [exc], set()
    while pending:
        e = pending.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        order.append((e, _console_safe_one(e)))
        pending += [e.__cause__, e.__context__, *_group_members(e)]
    unsafe = {id(e) for e, ok in order if not ok}
    grown = True
    while grown:
        grown = False
        for e, _ in order:
            if id(e) not in unsafe and any(id(m) in unsafe for m in _group_members(e)):
                unsafe.add(id(e))
                grown = True
    stand = {id(e): _stand_in(e) for e, _ in order if id(e) in unsafe}
    for e in [e for e, _ in order if id(e) not in unsafe] + list(stand.values()):
        for attr in ("__cause__", "__context__"):
            link = getattr(e, attr)
            if link is not None and id(link) in stand:
                setattr(e, attr, stand[id(link)])
    return stand.get(id(exc), exc)


def console_safe_errors(fn):
    """Wrap a ComfyUI entry point so any raised exception is console-safe."""
    if getattr(fn, "__qf_console_safe__", False):
        return fn

    @functools.wraps(fn)
    def wrapper(*args, _safe_exc=console_safe_exception, _is_finalizing=sys.is_finalizing, **kwargs):
        safe = None
        try:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if _safe_exc is None or (_is_finalizing is not None and _is_finalizing()):
                    raise
                safe = _safe_exc(exc)
                if safe is exc:
                    safe = None
                    raise
            raise safe
        finally:
            safe = None
    wrapper.__qf_console_safe__ = True
    try:
        wrapper.__signature__ = inspect.signature(fn)
    except (TypeError, ValueError):
        pass
    return wrapper


def _console_safe_attr(cls, name):
    raw = inspect.getattr_static(cls, name)
    if isinstance(raw, (classmethod, staticmethod)):
        setattr(cls, name, type(raw)(console_safe_errors(raw.__func__)))
    elif isinstance(raw, property):
        fns = (f and console_safe_errors(f) for f in (raw.fget, raw.fset, raw.fdel))
        setattr(cls, name, property(*fns, raw.__doc__))
    elif isinstance(raw, types.FunctionType):
        setattr(cls, name, console_safe_errors(raw))


def console_safe_methods(cls):
    """Wrap every ComfyUI-facing method/property and __init__ of cls."""
    for name in list(vars(cls)):
        if name == "__init__" or not (name.startswith("__") and name.endswith("__")):
            _console_safe_attr(cls, name)
    return cls


_NODE_ENTRY_POINTS = ("INPUT_TYPES", "VALIDATE_INPUTS", "IS_CHANGED", "check_lazy_status")


def console_safe_nodes(mapping):
    """Wrap every registered ComfyUI node class's FUNCTION and lifecycle hooks."""
    for cls in mapping.values():
        for name in (getattr(cls, "FUNCTION", None), *_NODE_ENTRY_POINTS):
            if isinstance(name, str) and hasattr(cls, name):
                _console_safe_attr(cls, name)
    return mapping


def last_err(lib):
    """Engine's last error text, console-safe."""
    e = lib.qf_last_error()
    return console_safe(e.decode("utf-8", "replace")) if e else "(none)"
