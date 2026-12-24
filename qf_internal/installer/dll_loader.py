"""L0 native library resolution, toolchain validation, and dynamic loader."""
import ctypes
import glob
import hashlib
import os
import platform
import stat
import sys
import time

from .. import _facade as _qf_fac
from ..capi import runtime_state as _rs
from ..capi import structs as _cs
from ..capi import bindings as _cb
from . import atomic_store as _qf_atomic_store
from . import pe_elf_verify as _qf_pe_verify
from . import manifest_updater as _mu

def has_native_vae_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 11 qf_vae_* symbols."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vae_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_VAE_CAPI_SIGNATURES)


def has_native_vae_encode_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 4 qf_vae_encode* symbols."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vae_encode_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_VAE_ENCODE_CAPI_SIGNATURES)


def has_native_enhance_api(lib=None):
    """Return True iff lib (or the process-wide loaded _LIB) exposes all 4 qf_enhance_* symbols."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_enhance_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_ENHANCE_CAPI_SIGNATURES)


def require_native_enhance_api(lib=None):
    """Return lib (or load_lib() if None) guaranteed to expose all 4 qf_enhance_* symbols, or fail closed."""
    target = load_lib() if lib is None else lib
    if target is None:
        raise RuntimeError(
            "QuantFunc PC Engine library is unavailable; "
            "install or update QuantFunc PC Engine (run 'python update.py --engine-only')."
        )
    if not has_native_enhance_api(target) and not _cb._bind_optional_enhance(target):
        missing = [
            name for name, _, _ in _cs._OPTIONAL_ENHANCE_CAPI_SIGNATURES
            if not callable(getattr(target, name, None))
        ]
        detail = f" (missing: {', '.join(missing)})" if missing else ""
        raise RuntimeError(
            f"Loaded QuantFunc PC Engine does not expose the native enhancement API "
            f"(qf_enhance_*){detail}; upgrade QuantFunc PC Engine "
            f"(run 'python update.py --engine-only')."
        )
    return target


def has_native_audio_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 10 qf_audio_vae_* lifecycle symbols (#43..#52)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_audio_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_AUDIO_CAPI_SIGNATURES)


def has_native_audio_ex_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 6 qf_audio_vae_* extended symbols (#58..#63)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_audio_ex_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_AUDIO_EX_CAPI_SIGNATURES)


def has_native_upscaler_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 8 qf_upscaler_* symbols (#64..#71)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_upscaler_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_UPSCALER_CAPI_SIGNATURES)


def has_native_openh3_api(lib=None):
    """Return True iff lib (or _LIB) exposes Open-H3 / PSSR ABI v17 symbols (#72..#74)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_openh3_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_OPENH3_CAPI_SIGNATURES)


def has_native_vsr_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 8 VSR ABI v17 symbols (#75..#82)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_vsr_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_VSR_CAPI_SIGNATURES)


def has_native_flow_lock_api(lib=None):
    """Return True iff lib (or _LIB) exposes qf_enhance_flow_lock (#83)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_flow_lock_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_FLOW_LOCK_CAPI_SIGNATURES)


def has_native_trust_api(lib=None):
    """Return True iff lib (or _LIB) exposes qf_query_hardware_ids & qf_get_license_tier_info (#84..#85)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_trust_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_TRUST_CAPI_SIGNATURES)


def has_native_clip_api(lib=None):
    """Return True iff lib (or _LIB) exposes all 9 qf_clip_* symbols (#86..#94)."""
    target = _rs._LIB if lib is None else lib
    if target is None:
        return False
    cached = getattr(target, "_qf_has_clip_api", None)
    if isinstance(cached, bool):
        return cached
    return all(callable(getattr(target, name, None)) for name, _, _ in _cs._OPTIONAL_CLIP_CAPI_SIGNATURES)


def _bind(lib):
    missing = [name for name, _, _ in _cs._CAPI_SIGNATURES if not hasattr(lib, name)]
    if missing:
        installed = _mu._markers() and not _mu._engine_local_choice()
        hint = "; run 'python update.py --engine-only' to update the engine" if installed else ""
        raise RuntimeError(
            f"QuantFunc engine/plugin mismatch: library lacks PC Engine C-API symbol(s) "
            f"{', '.join(missing[:5])}{hint}")
    for name, restype, argtypes in _cs._CAPI_SIGNATURES:
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    for _hook in list(_rs.POST_BIND_HOOKS):
        _hook(lib)
    _cb._bind_optional_vae(lib)
    _cb._bind_optional_vae_encode(lib)
    _cb._bind_optional_enhance(lib)
    _cb._bind_optional_audio(lib)
    _cb._bind_optional_audio_ex(lib)
    _cb._bind_optional_upscaler(lib)
    _cb._bind_optional_openh3(lib)
    _cb._bind_optional_vsr(lib)
    _cb._bind_optional_flow_lock(lib)
    _cb._bind_optional_trust(lib)
    _cb._bind_optional_clip(lib)
    _cb._bind_optional_introspection(lib)
    return lib


def set_log_level(level):
    """Engine console detail, process-wide. Never triggers library loading."""
    pass  # mutated on owning module
    _rs._LOG_LEVEL = int(level)
    if _rs._LIB is not None:
        _rs._LIB.qf_set_log_level(_rs._LOG_LEVEL)
    _emit_fingerprint()


def loaded_so_path():
    """The engine library path loaded in this process, or None before load_lib."""
    return _rs._LIB_PATH


def _emit_fingerprint():
    pass  # mutated on owning module
    if _rs._FINGERPRINT_PENDING is not None and _rs._LOG_LEVEL is not None and _rs._LOG_LEVEL <= _cb._LOG_INFO:
        lib, path, ident = _rs._FINGERPRINT_PENDING
        _rs._FINGERPRINT_PENDING = None
        _log_lib_fingerprint(lib, path, ident)


def resolve_so_path():
    """Resolve the engine library path offline without any automatic network downloads."""
    pkg = _qf_fac.PLUGIN_ROOT
    bin_dir = _mu._engine_bin_dir()
    override = os.environ.get(_cs._ENV_SO_OVERRIDE, "").strip()
    if override:
        if not os.path.isfile(override):
            raise RuntimeError(f"qf_native: {_cs._ENV_SO_OVERRIDE} names {override!r}, which is not a file")
        return os.path.realpath(override)
    plat = _mu._engine_platform()
    local = os.path.exists(os.path.join(bin_dir, _mu._ENGINE_LOCAL_BUILD_LOCK))
    if local or plat is None:
        names = _mu._local_host_names(plat)
        for name in names:
            for d in (bin_dir, pkg):
                c = os.path.join(d, name)
                if os.path.isfile(c):
                    return os.path.realpath(c)
        missing = " or ".join(f"bin/{_cs._BIN_SUBDIR}/{n}" for n in names)
        raise RuntimeError(
            "qf_native: no engine library found: "
            + (f"bin/{_cs._BIN_SUBDIR}/{_mu._ENGINE_LOCAL_BUILD_LOCK} marks a local build, but "
               f"{missing} is not there" if local else
               f"put {_cs._LIB_BASENAME} in the package bin/{_cs._BIN_SUBDIR}/, or set {_cs._ENV_SO_OVERRIDE}=<abs path>"))
    _mu._refuse_symlink_bin_tree(bin_dir)
    active_host_names = tuple(_mu._local_host_names(plat))
    active_res = _qf_atomic_store.validate_active_json_release(
        bin_dir,
        host_filenames=active_host_names,
        read_pair_id_fn=_qf_pe_verify.pe_pair_id if _cs._BIN_SUBDIR == "windows" else _qf_pe_verify._elf_pair_id,
    )
    if active_res is not None:
        rel_dir_path, active_doc = active_res
        sha_map = active_doc.get("sha256") if isinstance(active_doc, dict) else None
        if not (isinstance(sha_map, dict) and sha_map):
            _, marker_m = _mu._installed_pair()
            if (
                isinstance(marker_m, dict)
                and _mu._immutable_release_dir_for_marker(bin_dir, marker_m) == str(rel_dir_path)
                and isinstance(marker_m.get("sha256"), dict)
            ):
                sha_map = marker_m["sha256"]
        if isinstance(sha_map, dict) and sha_map:
            for fn, want_sha in sha_map.items():
                fp = os.path.join(str(rel_dir_path), fn)
                if _qf_atomic_store.is_link_or_reparse(fp) or not os.path.isfile(fp) or _mu._sha256_of(fp) != want_sha:
                    ver_lbl = active_doc.get("version", "?") if isinstance(active_doc, dict) else "?"
                    _mu._engine_status(
                        "offline_corrupt",
                        f"installed engine {ver_lbl} integrity check failed",
                    )
                    raise RuntimeError(
                        f"qf_native: the installed QuantFunc engine {ver_lbl} does not match the SHA-256 "
                        f"recorded when it was installed (a file changed on disk), so it is NOT loaded. "
                        f"Run 'python update.py --engine-only --force' to reinstall it."
                    )
        try:
            _qf_atomic_store.gc_stale_releases(
                bin_dir,
                active_rel_dir=active_doc.get("rel_dir"),
                is_windows=(_cs._BIN_SUBDIR == "windows"),
            )
        except Exception:  # noqa: BLE001
            pass
        for name in active_host_names:
            cand = os.path.join(str(rel_dir_path), name)
            if _qf_atomic_store.is_link_or_reparse(cand):
                raise RuntimeError(f"qf_native: refusing symlinked or reparse host binary {cand}")
            if os.path.isfile(cand):
                return os.path.realpath(cand)
        raise RuntimeError(f"qf_native: active.json release {active_doc.get('rel_dir')!r} lacks host binary")
    mpath, m = _mu._installed_pair()
    if m:
        pair = os.path.join(bin_dir, _mu._pair_dir(m))
        _mu._refuse_symlink_dir(pair, "engine pair")
        if _mu._pair_intact(m):
            _mu._harden_posix_mode(bin_dir, 0o755)
            _mu._harden_posix_mode(pair, 0o755)
            for n in m["sha256"]:
                _mu._harden_posix_mode(os.path.join(pair, n), 0o755)
            return os.path.realpath(os.path.join(pair, m["host"]))
        try:
            os.remove(mpath)
        except OSError:
            pass
        _mu._engine_status(
            "offline_corrupt",
            f"installed engine {m['version']} integrity check failed",
        )
        raise RuntimeError(
            f"qf_native: the installed QuantFunc engine {m['version']} does not match the SHA-256 "
            f"recorded when it was installed (a file changed on disk), so it is NOT loaded. "
            f"Run 'python update.py --engine-only --force' to reinstall it.")
    state, detail = _mu.engine_install_status()
    if state in ("checking", "downloading"):
        raise RuntimeError(
            f"qf_native: the QuantFunc engine library is still downloading ({detail}). Queue the prompt "
            f"again when the console says the engine is installed.")
    raise RuntimeError(
        f"qf_native: no QuantFunc engine is installed for this GPU ({state}: {detail or 'not installed'}). "
        f"Run 'python update.py --engine-only' from the ComfyUI-QuantFunc directory to install it, "
        f"or set {_cs._ENV_SO_OVERRIDE}=<abs path> to use a local engine library.")


_pe_pair_id = _qf_pe_verify.pe_pair_id


def assert_toolchain_compatible(so_path):
    """Fail-closed CUDA toolchain guard (host library isolation + per-SM kernel plugin match).

    On both Linux and Windows:
      1. Host library (libquantfunc.so / quantfunc.dll) MUST have zero direct CUDA runtime imports.
      2. The selected per-SM kernel plugin (libquantfunc_kernels(?:-12)?.{so,dll}) MUST
         exist beside the host and link the same CUDA major as torch.
    """
    if os.environ.get(_cs._ENV_ALLOW_UNVERIFIED_TOOLCHAIN, "").strip().lower() in ("1", "true", "yes"):
        return
    torch_major = _mu._torch_cuda_major()
    is_elf, is_pe = _qf_pe_verify._is_elf(so_path), _qf_pe_verify._is_pe(so_path)
    if not is_elf and not is_pe:
        raise RuntimeError(
            f"qf_native: REFUSING to load - the CUDA-toolchain compatibility check reads Linux (ELF) and "
            f"Windows (PE) engine libraries only, and the engine binary ({so_path}) is a "
            f"{platform.system() or 'non-Linux'} binary whose CUDA version cannot be read here. torch is built for "
            f"CUDA {torch_major or 'none / CPU-only'}. Ensure your torch and the engine binary use the SAME CUDA "
            f"major, then set {_cs._ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 to proceed.")
    leaked = _qf_pe_verify._host_forbidden_cuda(so_path) if is_elf else _qf_pe_verify._host_forbidden_cuda_pe(so_path)
    if leaked:
        kind = "DT_NEEDED" if is_elf else "PE"
        raise RuntimeError(
            f"qf_native: REFUSING to load - host library ({so_path}) links CUDA ({', '.join(leaked)}). "
            f"QuantFunc PC Engine host library must have zero CUDA {kind} imports; CUDA belongs "
            f"exclusively in the per-SM kernel plugin.")
    target_bin = _mu._select_kernel_plugin(so_path)
    if target_bin is None:
        want_name = _mu._kernel_filename(_qf_pe_verify._host_cuda_major(so_path, is_pe), is_pe)
        raise RuntimeError(
            f"qf_native: REFUSING to load - missing consumer CUDA kernel plugin "
            f"({want_name}) beside {so_path}. Place the plugin for your "
            f"GPU architecture (SM 7.5/8.6/8.9/12.0) and torch CUDA {torch_major or 'none / CPU-only'} in "
            f"that folder, run 'python update.py --engine-only' to install, or set {_cs._ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1.")
    if _qf_atomic_store.is_link_or_reparse(target_bin):
        raise RuntimeError(
            f"qf_native: REFUSING to load - kernel plugin ({target_bin}) is a symlink or NTFS reparse point."
        )
    so_major = _qf_pe_verify._so_cuda_major(target_bin)
    if is_pe:
        host_pid = _qf_pe_verify.pe_pair_id(so_path)
        kdlls = _qf_pe_verify._discover_windows_kernel_dlls(so_path) or [target_bin]
        for kdll in kdlls:
            if _qf_atomic_store.is_link_or_reparse(kdll):
                raise RuntimeError(
                    f"qf_native: REFUSING to load - Windows kernel plugin ({kdll}) is a symlink or NTFS reparse point."
                )
        k_pids = [(kdll, _qf_pe_verify.pe_pair_id(kdll)) for kdll in kdlls]
        has_any_pid = (host_pid is not None) or any(kp is not None for _, kp in k_pids)
        so_parent = os.path.dirname(os.path.realpath(so_path))
        is_managed_win = (
            _mu._marker_of(so_path)[1] is not None
            or os.path.isfile(os.path.join(os.path.dirname(so_parent), _qf_atomic_store.ACTIVE_JSON_NAME))
            or os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(so_parent)), _qf_atomic_store.ACTIVE_JSON_NAME))
        )
        if has_any_pid or is_managed_win:
            if host_pid is None:
                raise RuntimeError(
                    f"qf_native: REFUSING to load - Windows host DLL ({so_path}) is missing required .qfpid pair_id."
                )
            for kdll, k_pid in k_pids:
                if k_pid is None or k_pid != host_pid:
                    raise RuntimeError(
                        f"qf_native: REFUSING to load - Windows host/kernel DLL pair_id missing or mismatch "
                        f"({so_path} pair_id={host_pid!r} != {kdll} pair_id={k_pid!r})."
                    )
        if torch_major is not None:
            for kdll in kdlls:
                kmaj = _qf_pe_verify._so_cuda_major(kdll)
                if kmaj is None:
                    raise RuntimeError(
                        f"qf_native: REFUSING to load - cannot verify the engine's CUDA toolchain matches torch's "
                        f"(torch CUDA={torch_major}, Windows kernel plugin CUDA major=undeterminable from {kdll})."
                    )
                if kmaj != torch_major:
                    raise RuntimeError(
                        f"qf_native: REFUSING to load - CUDA toolchain MISMATCH. torch is built for CUDA "
                        f"{torch_major} but discovered Windows kernel plugin ({kdll}) links CUDA {kmaj}."
                    )
    if torch_major is None or so_major is None:
        raise RuntimeError(
            f"qf_native: REFUSING to load - cannot verify the engine's CUDA toolchain matches torch's "
            f"(torch CUDA={torch_major or 'none / CPU-only'}, engine library CUDA major="
            f"{so_major if so_major is not None else 'undeterminable'} from {target_bin}). "
            f"Install a torch + engine built for the SAME CUDA major, "
            f"or set {_cs._ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1 if you KNOW this combination is safe.")
    if torch_major != so_major:
        raise RuntimeError(
            f"qf_native: REFUSING to load - CUDA toolchain MISMATCH. torch is built for CUDA {torch_major} "
            f"but the engine kernel plugin ({target_bin}) links CUDA {so_major}. Use an engine built for "
            f"CUDA {torch_major}, or a torch built for CUDA {so_major}. "
            f"(Override only if you know it is safe: {_cs._ENV_ALLOW_UNVERIFIED_TOOLCHAIN}=1.)")


def _sidecar_preloads(so_path):
    """Non-engine sidecar libraries in so_path's folder reachable via host DT_NEEDED."""
    d = os.path.dirname(so_path)
    try:
        present = set(os.listdir(d))
    except OSError:
        return []
    never = set((_mu._engine_platform() or {}).get("hosts", {}).values()) | {os.path.basename(so_path)}
    want, todo = set(), [os.path.basename(so_path)]
    while todo:
        for n in _qf_pe_verify._elf_needed(os.path.join(d, todo.pop())):
            if n in present and n not in want and n not in never and not _mu._ENGINE_KERNEL_RE.fullmatch(n):
                want.add(n)
                todo.append(n)
    return sorted(want)


def _linker_path(soname):
    if _cs._BIN_SUBDIR != "linux":
        return None
    try:
        lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
        dlinfo = ctypes.CDLL(None).dlinfo
    except (OSError, AttributeError):
        return None
    dlinfo.argtypes, dlinfo.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int
    lm = ctypes.POINTER(_cs._LinkMap)()
    if dlinfo(lib._handle, _qf_pe_verify._RTLD_DI_LINKMAP, ctypes.byref(lm)) != 0 or not lm or not lm.contents.l_name:
        return None
    return os.fsdecode(lm.contents.l_name)


def _engine_cuda_needs(so_path):
    """CUDA toolkit sonames needed by the selected per-SM kernel plugin and local sidecar closure."""
    seeds = [so_path]
    plugin = _mu._select_kernel_plugin(so_path)
    if plugin is not None:
        seeds.append(plugin)
    seen = {os.path.realpath(p) for p in seeds}
    todo = list(seeds)
    cuda = set()
    while todo:
        cur = todo.pop()
        cur_dir = os.path.dirname(cur)
        for n in _qf_pe_verify._elf_needed(cur):
            if _qf_pe_verify._CUDA_LIB_RE.fullmatch(n):
                cuda.add(n)
            else:
                cand = os.path.join(cur_dir, n)
                rp = os.path.realpath(cand)
                if rp not in seen and os.path.isfile(cand):
                    seen.add(rp)
                    todo.append(cand)
    return cuda


def _torch_cuda_plan(needs, linker, major):
    if major is None:
        return set(), set(), []
    anchors = {
        os.path.dirname(os.path.realpath(p))
        for p in (
            linker(f"libcudart.so.{major}"),
            linker(f"libcublas.so.{major}"),
            linker(f"libcublasLt.so.{major}"),
        )
        if p
    }
    dirs = set(anchors)
    parents = [os.path.dirname(os.path.dirname(a)) for a in anchors if os.path.basename(a) == "lib"]
    for parent in {p for p in parents if parents.count(p) > 1}:
        dirs.update(os.path.realpath(d) for d in glob.glob(os.path.join(parent, "*", "lib")))
    provided, preloads = set(), []
    for soname in sorted(needs):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) in dirs:
            provided.add(soname)
            continue
        path = next((os.path.join(d, soname) for d in sorted(dirs) if os.path.exists(os.path.join(d, soname))), None)
        if path:
            provided.add(soname)
            if not bound:
                preloads.append(path)
            dirs.add(os.path.dirname(os.path.realpath(path)))
    return dirs, provided, preloads


def _assert_torch_cuda_family(provided, dirs, linker):
    for soname in sorted(provided):
        bound = linker(soname)
        if bound and os.path.dirname(os.path.realpath(bound)) not in dirs:
            raise RuntimeError(
                f"qf_native: REFUSING the engine - it links {soname}, and this process resolves it to "
                f"{os.path.realpath(bound)}, which is not torch's copy (torch's CUDA libraries are in "
                f"{', '.join(sorted(dirs))}). One process must use one cuBLAS/cuSOLVER set.")


def load_lib(device_id=None):
    """Load and bind the 25-symbol PC Engine host library once per process."""
    pass  # mutated on owning module
    _cb._sync_host_reserved_vram_env()
    if _rs._LIB is not None:
        return _rs._LIB
    with _rs._LIB_LOCK:
        if _rs._LIB is not None:
            return _rs._LIB
        prev_dev = _rs._ENGINE_DEVICE
        if device_id is not None:
            _rs._ENGINE_DEVICE = int(device_id)
        try:
            so_path = resolve_so_path()
            assert_toolchain_compatible(so_path)
            cuda_dirs, cuda_provided = set(), set()
            if os.name != "nt":
                torch_major = _mu._torch_cuda_major() if "torch" in sys.modules else None
                cuda_dirs, cuda_provided, cuda_preloads = _torch_cuda_plan(
                    _engine_cuda_needs(so_path), _linker_path, torch_major)
                for p in cuda_preloads:
                    try:
                        ctypes.CDLL(p, mode=ctypes.RTLD_LOCAL)
                    except OSError as e:
                        raise RuntimeError(f"qf_native: could not load torch's own {p}: {e}") from e
                so_dir = os.path.dirname(so_path)
                pending = [f for f in _sidecar_preloads(so_path) if f not in cuda_provided]
                for _ in range(max(1, len(pending))):
                    still = []
                    for f in pending:
                        try:
                            ctypes.CDLL(os.path.join(so_dir, f), mode=ctypes.RTLD_LOCAL)
                        except OSError:
                            still.append(f)
                    if not still:
                        break
                    pending = still
            else:
                _qf_pe_verify._register_windows_dll_dirs(so_path)
            ident = _file_identity(so_path)
            try:
                if os.name == "nt":
                    lib = ctypes.CDLL(so_path)
                else:
                    lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                raise RuntimeError(f"qf_native: {_mu._engine_load_failed(so_path, e)}") from e
            _mu._engine_load_ok(so_path)
            if os.name != "nt":
                _assert_torch_cuda_family(cuda_provided, cuda_dirs, _linker_path)
            bound = _bind(lib)
            marker_ver = _mu._managed_marker_version(so_path)
            if marker_ver is not None:
                try:
                    setattr(bound, "_qf_marker_version", marker_ver)
                except (AttributeError, TypeError):
                    pass
            _rs._LIB_PATH = so_path
            _rs._LIB = bound
            if _rs._LOG_LEVEL is not None:
                _rs._LIB.qf_set_log_level(_rs._LOG_LEVEL)
            _rs._FINGERPRINT_PENDING = (_rs._LIB, so_path, ident if _file_identity(so_path) == ident else None)
            _emit_fingerprint()
        except BaseException:
            _rs._ENGINE_DEVICE = prev_dev
            raise
    for _hook in list(_rs.POST_LOAD_HOOKS):
        try:
            _hook(_rs._LIB, device_id)
        except Exception:  # noqa: BLE001
            pass
    return _rs._LIB


def _file_identity(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _mu._stat4(st)


def _log_lib_fingerprint(lib, so_path, ident):
    try:
        read_start_ns = time.time_ns()
        st_pre = os.stat(so_path)
        if not stat.S_ISREG(st_pre.st_mode) or ident is None or _mu._stat4(st_pre) != ident:
            raise RuntimeError("the file at this path changed after the engine loaded it")
        md5_hex = None
        if st_pre.st_ino != 0 and _mu._digest_cache_age_ok(read_start_ns, st_pre):
            key = (_mu._canon_cache_path(so_path), *ident)
            with _mu._FILE_DIGEST_CACHE_LOCK:
                cached = _mu._FILE_DIGEST_CACHE.get(key)
                if cached is not None and cached[1] is not None:
                    _mu._FILE_DIGEST_CACHE.move_to_end(key)
                    md5_hex = cached[1]
        if md5_hex is None:
            fh, fst_pre = _mu._open_regular_ro_nonblock(so_path)
            with fh:
                if _mu._stat4(fst_pre) != ident:
                    raise RuntimeError("the file at this path changed after the engine loaded it")
                sha_h = hashlib.sha256()
                md5_h = hashlib.md5()
                total_read = 0
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    total_read += len(chunk)
                    sha_h.update(chunk)
                    md5_h.update(chunk)
                fst_post = os.fstat(fh.fileno())
            if _mu._stat4(fst_post) != ident:
                raise RuntimeError("the file at this path changed after the engine loaded it")
            md5_hex = md5_h.hexdigest()
            if (
                fst_pre.st_ino != 0
                and total_read == fst_pre.st_size
                and _mu._digest_cache_age_ok(read_start_ns, fst_post)
            ):
                _mu._store_file_digest_cache((_mu._canon_cache_path(so_path), *ident), sha_h.hexdigest(), md5_hex)
        ver = "?"
        try:
            ver = (lib.qf_version() or b"?").decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
        _cb.info("[qf_native] engine lib: %s  size=%d  mtime=%s  md5=%s  qf_version=%s"
             % (so_path, st_pre.st_size, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st_pre.st_mtime)),
                md5_hex, ver), flush=True)
    except Exception as e:  # noqa: BLE001
        _cb.info("[qf_native] engine lib: %s (fingerprint unavailable: %r)" % (so_path, e), flush=True)
