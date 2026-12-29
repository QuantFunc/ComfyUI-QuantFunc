"""L0 engine runtime version probing and capability predicates."""
import ctypes
import re

from . import runtime_state as _rs
from . import structs as _cs

def _normalize_version_tuple(val):
    if isinstance(val, tuple) and len(val) >= 3:
        return tuple(int(x) for x in val[:3])
    if isinstance(val, str):
        s = val.strip()
        if _cs._ENGINE_VERSION_RE.fullmatch(s):
            return _cs._version_key(s)
    return None


def _raw_engine_version_str(lib):
    if lib is None:
        return None
    fn = getattr(lib, "qf_version", None)
    if not callable(fn):
        return None
    if isinstance(fn, ctypes._CFuncPtr):
        try:
            fn.restype = ctypes.c_char_p
            fn.argtypes = []
        except (AttributeError, TypeError):
            pass
    try:
        raw = fn()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    if not isinstance(raw, str):
        return None
    return raw.strip()


def _parse_runtime_engine_version(raw_s):
    if not raw_s:
        return None
    stripped = raw_s.strip()
    body = re.sub(r"^quantfunc\s+", "", stripped)
    if body.endswith("-pc"):
        return _cs._LEGACY_PLACEHOLDER_VERSION
    m = _cs._STRICT_RUNTIME_VERSION_RE.fullmatch(stripped)
    if m is None:
        return None
    return tuple(int(g) for g in m.groups())


def engine_version_tuple(lib):
    """Strict (major, minor, patch) engine version tuple, returning legacy (0,0,0) for *-pc or None if invalid."""
    if lib is None:
        return None
    override = _normalize_version_tuple(getattr(lib, "_qf_engine_version", None))
    if override is not None:
        return override
    marker_ver = _normalize_version_tuple(getattr(lib, "_qf_marker_version", None))
    runtime_ver = _parse_runtime_engine_version(_raw_engine_version_str(lib))
    if runtime_ver is None:
        return None
    if marker_ver is not None:
        return min(marker_ver, runtime_ver)
    return runtime_ver


def options_use_audio_cond_select(opts):
    """Return True when session options carry any audio condition-selection wire field."""
    if not isinstance(opts, dict):
        return False
    av_conds = opts.get("av_conds")
    if isinstance(av_conds, (list, tuple)):
        for cond in av_conds:
            if isinstance(cond, dict) and cond.get("audio_keep_mask_b64") is not None:
                return True
    return False


def options_use_cond_select(opts):
    """Return True when session options carry any condition-selection wire field."""
    if not isinstance(opts, dict):
        return False
    if any(k in opts and opts[k] is not None for k in _cs._COND_SELECT_SESSION_KEYS):
        return True
    av_conds = opts.get("av_conds")
    if isinstance(av_conds, (list, tuple)):
        for cond in av_conds:
            if isinstance(cond, dict) and (
                cond.get("keep_mask_b64") is not None or cond.get("audio_keep_mask_b64") is not None
            ):
                return True
    return False


def engine_supports_audio_cond_select(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_AUDIO_COND_SELECT (0.0.27)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _cs._LEGACY_PLACEHOLDER_VERSION
        and ver >= _cs._MIN_ENGINE_VERSION_AUDIO_COND_SELECT
    )


def engine_supports_dual_xfm(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_DUAL_XFM (0.0.27)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(ver is not None and ver >= _cs._MIN_ENGINE_VERSION_DUAL_XFM)


def assert_engine_supports_dual_xfm(lib, feature="dual-transformer weight handoff"):
    """Fail closed when loaded engine library is older than _MIN_ENGINE_VERSION_DUAL_XFM."""
    ver = engine_version_tuple(lib)
    min_ver = _cs._MIN_ENGINE_VERSION_DUAL_XFM
    min_str = ".".join(str(x) for x in min_ver)
    if ver is None or ver == _cs._LEGACY_PLACEHOLDER_VERSION or ver < min_ver:
        ver_str = "unknown" if ver is None else ".".join(str(x) for x in ver)
        raise RuntimeError(
            f"QuantFunc PC Engine {ver_str} does not support {feature}; "
            f"run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )


def _assert_min_engine_version(lib, min_ver, feature):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < min_ver version."""
    ver = engine_version_tuple(lib)
    min_str = ".".join(str(x) for x in min_ver)
    raw_s = _raw_engine_version_str(lib)
    marker_ver = _normalize_version_tuple(getattr(lib, "_qf_marker_version", None))
    if ver is None:
        detail = f"unparseable qf_version={raw_s!r}" if raw_s else "missing or empty qf_version"
        raise RuntimeError(
            f"QuantFunc PC Engine version could not be determined ({detail}) "
            f"and cannot safely enable {feature}; run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )
    if ver == _cs._LEGACY_PLACEHOLDER_VERSION:
        raw_label = repr(raw_s) if raw_s else "'0.0.0'"
        marker_note = f", marker={'.'.join(str(x) for x in marker_ver)}" if marker_ver is not None else ""
        raise RuntimeError(
            f"QuantFunc PC Engine legacy build (qf_version={raw_label}{marker_note}) "
            f"does not support {feature}; run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )
    if ver < min_ver:
        ver_str = ".".join(str(x) for x in ver)
        raise RuntimeError(
            f"QuantFunc PC Engine {ver_str} does not support {feature}; "
            f"run 'python update.py --engine-only' to upgrade QuantFunc PC Engine to >= {min_str}."
        )


def assert_engine_supports_cond_select(lib, feature="condition selection"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 26) version."""
    _assert_min_engine_version(lib, _cs._MIN_ENGINE_VERSION_COND_SELECT, feature)


def assert_engine_supports_audio_cond_select(lib, feature="audio condition selection"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 27) version."""
    _assert_min_engine_version(lib, _cs._MIN_ENGINE_VERSION_AUDIO_COND_SELECT, feature)


def is_real_or_versioned_engine_lib(lib):
    """Return True for a real ctypes.CDLL or any handle carrying version metadata or callable qf_version."""
    if lib is None:
        return False
    return bool(
        isinstance(lib, ctypes.CDLL)
        or callable(getattr(lib, "qf_version", None))
        or getattr(lib, "_qf_engine_version", None) is not None
        or getattr(lib, "_qf_marker_version", None) is not None
    )


def engine_supports_v028(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_V028 (0.0.28)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _cs._LEGACY_PLACEHOLDER_VERSION
        and ver >= _cs._MIN_ENGINE_VERSION_V028
    )


def assert_engine_supports_v028(lib, feature="step-level precision refinement"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 28) version."""
    _assert_min_engine_version(lib, _cs._MIN_ENGINE_VERSION_V028, feature)


def engine_supports_v030(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_V030 (0.0.30)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _cs._LEGACY_PLACEHOLDER_VERSION
        and ver >= _cs._MIN_ENGINE_VERSION_V030
    )


def assert_engine_supports_v030(lib, feature="step-level 'ends' refinement anchor"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 30) version."""
    _assert_min_engine_version(lib, _cs._MIN_ENGINE_VERSION_V030, feature)


def engine_supports_v031(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_V031 (0.0.31)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _cs._LEGACY_PLACEHOLDER_VERSION
        and ver >= _cs._MIN_ENGINE_VERSION_V031
    )


def assert_engine_supports_v031(lib, feature="v0.0.31 session option"):
    """Fail closed when loaded engine library reports missing/unparseable, legacy *-pc, or < (0, 0, 31) version."""
    _assert_min_engine_version(lib, _cs._MIN_ENGINE_VERSION_V031, feature)


def engine_supports_cfg_context_pairs(lib=None):
    """Return True iff loaded engine version is >= _MIN_ENGINE_VERSION_CFG_CONTEXT_PAIRS (0.0.30)."""
    target = _rs._LIB if lib is None else lib
    ver = engine_version_tuple(target)
    return bool(
        ver is not None
        and ver != _cs._LEGACY_PLACEHOLDER_VERSION
        and ver >= _cs._MIN_ENGINE_VERSION_CFG_CONTEXT_PAIRS
    )
