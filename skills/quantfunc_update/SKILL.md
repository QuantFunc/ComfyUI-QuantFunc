---
name: quantfunc_update
description: "Safely update ComfyUI-QuantFunc GitHub code and Cloudflare R2 compiled engine binaries with dirty-worktree protection, 3-branch compatibility routing, CUDA 12/13 runtime dependency consistency checks, ephemeral-port ComfyUI startup verification, exact PID teardown, and verified rollback instructions."
---

# ComfyUI-QuantFunc Safe Automated Update Skill

Use this skill to safely update **ComfyUI-QuantFunc** (GitHub plugin repository) and/or the **QuantFunc PC Engine** (Cloudflare R2 `https://releases.quantfunc.com/engine` — **Live now (`v0.0.29`)**: verified offline via cryptographically signed single-file release pointers against pinned release public keys + anti-downgrade + strong-ETag HTTP Range resume (206 Partial Content) + whole-file SHA-256; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required)) without overwriting user edits and with mandatory end-to-end startup verification.

---

## Step 1: Locate Plugin Directory, Target Python & Previous Engine Version

Identify `<COMFYUI_ROOT>`, `<PLUGIN_DIR>` (`<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc`), and the exact target `<python>` interpreter:
- **Windows ComfyUI Portable:** `..\..\..\python_embeded\python.exe` (run inside `<PLUGIN_DIR>`).
- **Linux / Windows `venv` or `conda`:** the Python executable that starts ComfyUI.

### Protect Dirty Working Trees (Never Discard Local Edits)

Before any Git update, inspect `<PLUGIN_DIR>` with:

```bash
cd "<PLUGIN_DIR>"
git status --porcelain
```

- **Never** run `git reset --hard`, `git checkout --`, or `git clean`.
- Tracked modified files (lines not starting with `??`) indicate local edits:
  - Do **not** overwrite them.
  - Inform the user of the modified tracked files and either:
    - proceed with engine-only update (`<python> update.py --engine-only`) if the plugin version is already compatible, or
    - ask the user to commit/stash their changes before running a full two-phase `update.py`.
- Untracked files (such as `bin/<os>/<ver>-<sm>-cu<12|13>/`) are safe and preserved by `update.py`.

---

## Step 2: Read-Only Update Check & 3-Branch Routing

Run a zero-write check and capture the JSON output (also record `<prev_ver> = engine.installed_version` for rollback guidance):

```bash
cd "<PLUGIN_DIR>"
<python> update.py --check --json
```

If using a CN mirror preference, pass `--mirror cn` (or set `QF_ENGINE_MIRROR=cn`). If checking an internal mirror, pass `--base-url <https://...> --allow-private-mirror`.

Route strictly on `payload["engine"]["status"]` (and display `payload["engine"].get("release_notes_url")` whenever present):

1. **Branch 1: `status == "up_to_date"`** (and `payload["git"]["status"] == "up_to_date"` when Git check ran):
   - Report that both plugin and native engine are already current (`installed_version == latest_version`).
   - Do not re-download unless the user explicitly requested a repair reinstall (`--force`).
   - Still proceed to Step 4 verification if the user requested a health check.

2. **Branch 2: `status == "update_available"`** (compatible engine-only release — no plugin upgrade required):
   - Show the version delta (`installed_version -> latest_version`) and `release_notes_url` (if present).
   - Run the fast engine-only update (downloads from `https://releases.quantfunc.com/engine` with strong-ETag HTTP Range resume (206 Partial Content) & 4-attempt backoff):
     ```bash
     # Linux / standard Python
     <python> update.py --engine-only

     # Windows ComfyUI Portable
     ..\..\..\python_embeded\python.exe update.py --engine-only
     ```
   - On Windows, if a running ComfyUI holds a lock on `.dll` files (`PermissionError`), instruct the user to close ComfyUI completely and re-run `update.py --engine-only`.

3. **Branch 3: `status == "plugin_update_required"`** (new engine requires newer `min_comfy_version`):
   - Display `required_plugin_version`, `latest_version`, and `release_notes_url`.
   - Confirm Step 1 showed zero dirty tracked files (if dirty, stop and ask the user to commit/stash first — never force-overwrite).
   - Run the two-phase updater so Phase 1 executes `git pull --ff-only` and re-execs Phase 2 with the newly pulled `update.py`, `qf_engine.py`, and `configs/engine_manifest.json`:
     ```bash
     # Linux / standard Python
     <python> update.py

     # Windows ComfyUI Portable
     ..\..\..\python_embeded\python.exe update.py
     ```
   - For non-Git ZIP installations, explain that the user must replace the plugin files from the latest release before re-running `<python> update.py --engine-only`.

---

## Step 3: Verify `cu12` / `cu13` Runtime Dependency Consistency

After updating, verify that runtime dependencies match the updated engine pair (`cu12` vs `cu13`) and that no stale duplicate cuBLAS auxiliary CUDA runtime files exist:
- Check `<python> update.py --check --json` to confirm `status == "up_to_date"` and note `cuda_major` (`12` or `13`).
- Confirm PyTorch's CUDA major matches `cuda_major` (Branch A: zero duplicate `libcudart.so.*`/`libcublas.so.*`/`libcublasLt.so.*` or `cudart64_*.dll`/`cublas64_*.dll`/`cublasLt64_*.dll` inside `<ENGINE_DIR>`; only remove stale regular non-symlink auxiliary CUDA runtime files inside `<ENGINE_DIR>` matching that exact whitelist).
- If running without matching PyTorch CUDA (Branch B) or if CUDA libraries are missing/mismatched after an upgrade (e.g., switching `cu12` <-> `cu13`), chain into **`skills/quantfunc_install/SKILL.md` Step 4** to pull and SHA-256-verify the exact official NVIDIA wheels (never legacy dependency bundles, never `cuDNN 9.x`, never `-cu13`-suffixed PyPI placeholder names, and keep CUDA 12 `nvidia-cublas-cu12` pinned at `12.8.4.1`). For standalone C-API probing without PyTorch CUDA, set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` **and** `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<libquantfunc.so|quantfunc.dll>` (or `libquantfunc-12.so` / `quantfunc-12.dll` for `cu12`), otherwise `qf_engine.resolve_so_path()` reports no engine installed without `torch` auto-detection.

---

## Step 4: Mandatory End-to-End Startup Verification & Exact PID Cleanup

Always validate the updated installation end to end on an isolated temporary loopback port before reporting success:

1. Allocate `<free_port>` with `socket.bind(("127.0.0.1", 0))` — **never touch the user's persistent ComfyUI port (`:8188`)**.
2. Launch ComfyUI headlessly inside `try ... finally`:
   `<python> main.py --listen 127.0.0.1 --port <free_port> --disable-auto-launch`.
3. Poll `http://127.0.0.1:<free_port>/object_info` up to 120 s:
   - Assert `proc.poll() is None` on **every poll iteration** (fast failure on startup crash).
   - Confirm the captured startup log explicitly binds `<free_port>` (proves port ownership).
   - Confirm `HTTP 200`, zero `IMPORT FAILED` lines for `ComfyUI-QuantFunc` (filtering to lines containing both `IMPORT FAILED` and `QuantFunc` so unrelated optional `comfy_extras` warnings do not cause false positives), and at least one QuantFunc node registered in `/object_info` (`len(qf_nodes) >= 1`).
4. Run the **Dual-Library Native Probe**:
   - **Host library:** `qf_engine.load_lib().qf_version()` returns the expected updated version (e.g., `"0.0.29"`).
   - **Kernel plugin:** load the active `libquantfunc_kernels*.{so,dll}` via independent `ctypes.CDLL` and assert `qf_kernel_plugin_abi_version() == 17`.
5. In `finally:` (unconditional even on timeout or failure):
   - Terminate **ONLY `proc.pid`** (Linux `SIGTERM` -> wait -> `SIGKILL` strictly on `proc.pid`; Windows `taskkill /PID <proc.pid> /T /F` strictly on `proc.pid`).
   - Confirm `<free_port>` is released and delete temporary verification log files.

```python
import ctypes, json, platform, socket, subprocess, sys, time, urllib.request
from pathlib import Path

comfy_root = Path("<COMFYUI_ROOT>").resolve()
plugin_dir = comfy_root / "custom_nodes" / "ComfyUI-QuantFunc"
py_exe = sys.executable

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]

log_path = plugin_dir / f".verify_update_{free_port}.log"
proc = None
try:
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [py_exe, str(comfy_root / "main.py"), "--listen", "127.0.0.1", "--port", str(free_port), "--disable-auto-launch"],
            cwd=str(comfy_root),
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 120.0
        obj_info = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"ComfyUI verification process exited early (rc={proc.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/object_info", timeout=3) as resp:
                    if resp.status == 200:
                        obj_info = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                time.sleep(1.0)
        if obj_info is None:
            raise RuntimeError(f"Timed out waiting for ComfyUI on 127.0.0.1:{free_port}")
    boot_log = log_path.read_text(encoding="utf-8", errors="replace")
    assert str(free_port) in boot_log, "Startup log did not confirm ownership of ephemeral port"
    qf_import_failed = [
        ln for ln in boot_log.splitlines()
        if "IMPORT FAILED" in ln and "QuantFunc" in ln
    ]
    assert not qf_import_failed, f"ComfyUI-QuantFunc failed to import: {qf_import_failed}"
    qf_nodes = [k for k in obj_info if k.startswith("QuantFunc")]
    assert len(qf_nodes) >= 1, "No QuantFunc nodes registered in /object_info"

    sys.path.insert(0, str(plugin_dir))
    import qf_engine
    host_lib = qf_engine.load_lib()
    ver = host_lib.qf_version()
    ver_s = ver.decode("utf-8") if isinstance(ver, bytes) else str(ver)
    assert ver_s, "Empty host qf_version"
    pair_dir = Path(qf_engine.resolve_so_path()).parent
    k_ext = "dll" if platform.system() == "Windows" else "so"
    k_matches = sorted(pair_dir.glob(f"libquantfunc_kernels*.{k_ext}"))
    assert len(k_matches) == 1, f"Expected 1 kernel plugin in {pair_dir}, found {k_matches}"
    k_lib = ctypes.CDLL(str(k_matches[0]))
    k_lib.qf_kernel_plugin_abi_version.restype = ctypes.c_int32
    abi = int(k_lib.qf_kernel_plugin_abi_version())
    assert abi == 17, f"Unexpected kernel ABI version: {abi}"
    print(f"UPDATE_VERIFY_PASS port={free_port} nodes={len(qf_nodes)} host_version={ver_s} kernel_abi={abi}")
finally:
    if proc is not None and proc.poll() is None:
        if platform.system() == "Windows":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=False, capture_output=True)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    try:
        log_path.unlink(missing_ok=True)
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk:
        chk.settimeout(1.0)
        assert chk.connect_ex(("127.0.0.1", free_port)) != 0, f"Port {free_port} still occupied after teardown"
```

---

## Step 5: Report, Rollback Guidance & Restart Reminder

Report to the user:
1. Updated plugin commit / version and native engine version (`<prev_ver> -> <new_ver>`), plus `release_notes_url` if available.
2. Verification summary (ComfyUI `/object_info` registered nodes, Host `qf_version`, Kernel `qf_kernel_plugin_abi_version == 17`, clean PID teardown & port release).
3. **Verified Rollback Command** (fetches and cryptographically verifies immutable `<prev_ver>/signed_manifest.json` from Cloudflare R2):
   ```bash
   # Linux / standard Python
   <python> update.py --engine-only --version <prev_ver>

   # Windows ComfyUI Portable
   ..\..\..\python_embeded\python.exe update.py --engine-only --version <prev_ver>
   ```
   *(Note: `--force` never bypasses anti-downgrade protection; rolling back to an earlier release always requires an explicit `--version <prev_ver>`.)*
4. **Restart Reminder:** If the user has a persistent ComfyUI server running (e.g., on `:8188`), remind them to restart ComfyUI so the newly updated plugin and native engine take effect.
