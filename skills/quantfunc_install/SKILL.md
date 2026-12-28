---
name: quantfunc_install
description: "Install ComfyUI-QuantFunc, fetch the verified QuantFunc PC Engine from https://releases.quantfunc.com/engine, configure official NVIDIA CUDA 12/13 runtime dependencies (zero legacy dependency bundles and zero cuDNN 9.x), and verify end-to-end ComfyUI startup with clean process teardown."
---

# ComfyUI-QuantFunc Automated Installation & Runtime Dependency Skill

Use this skill to install **ComfyUI-QuantFunc** and the **QuantFunc PC Engine** (`0.0.29`, ABI v17) on **Linux (`x86_64`)** or **Windows (`AMD64`)**, configure official NVIDIA CUDA 12 / 13 runtime libraries from authoritative sources, and perform an isolated end-to-end ComfyUI startup verification before cleanly terminating the temporary verification process.

> **Architecture Notice (Engine 0.0.29+):**
> - Official compiled engine binaries are distributed exclusively from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** — **Live now (`v0.0.29`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys, strict anti-downgrade, strong-ETag HTTP Range resume (206 Partial Content), and whole-file SHA-256; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required).
> - **Legacy monolithic CUDA math/vision runtime archives and `cuDNN 9.x` are completely retired.** Engine 0.0.29 has zero `cuDNN 9.x` requirement. Never download legacy third-party runtime archives.
> - **ComfyUI startup never auto-downloads engine binaries.** Installation is always performed explicitly via `update.py`.

---

## Step 1: Probe Host Environment & Target Python

Locate `<COMFYUI_ROOT>` and the exact Python interpreter that runs ComfyUI:
- **Windows ComfyUI Portable:** `<COMFYUI_ROOT>\python_embeded\python.exe` (inside `<COMFYUI_ROOT>\custom_nodes\ComfyUI-QuantFunc`, invoke as `..\..\..\python_embeded\python.exe`).
- **Linux / Windows `venv` or `conda`:** `<VENV_OR_CONDA_PYTHON>` (verify `sys.executable` matches ComfyUI's environment).

Run a read-only probe with `<python>` to inspect OS, architecture, NVIDIA driver, GPU compute capability (`SM`), and PyTorch CUDA major:

```bash
<python> -c '
import ctypes, json, platform, sys
info = {"os": platform.system(), "arch": platform.machine(), "python": sys.executable}
try:
    import torch
    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        maj, minor = torch.cuda.get_device_capability(0)
        info["sm"] = maj * 10 + minor
        info["gpu_name"] = torch.cuda.get_device_name(0)
except Exception as exc:
    info["torch_error"] = str(exc)
try:
    drv = ctypes.CDLL("nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1")
    v = ctypes.c_int(0)
    if drv.cuDriverGetVersion(ctypes.byref(v)) == 0:
        info["driver_cuda_major"] = v.value // 1000
        info["driver_cuda_minor"] = (v.value % 1000) // 10
except Exception as exc:
    info["driver_error"] = str(exc)
print(json.dumps(info, indent=2))
'
```

Verify hardware compatibility before continuing:
- **OS / Arch:** Linux `x86_64` or Windows `AMD64`.
- **Consumer & Workstation 4-SM Targets:** `SM 75` (Turing), `SM 86` (Ampere), `SM 89` (Ada), `SM 120` (Blackwell GeForce & Workstation).
- **NVIDIA Driver Floor:** `>= 575` for CUDA 12 (`cu12`), `>= 580` for CUDA 13 (`cu13`).
- **Target CUDA Major:** Must match `torch.version.cuda` major (`12` or `13`) when PyTorch CUDA is installed; otherwise choose `13` (if driver `>= 580`) or `12` (if driver `>= 575`).

---

## Step 2: Install the `ComfyUI-QuantFunc` Plugin

If `<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc` does not exist yet:

```bash
cd "<COMFYUI_ROOT>/custom_nodes"
git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
```

Verify `<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc/update.py` and `configs/engine_manifest.json` exist.

---

## Step 3: Download & Verify the Native Engine from R2

Run `update.py --engine-only` inside `<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc`:

- **Branch A (PyTorch CUDA is installed and visible):**
  ```bash
  # Linux / standard Python
  <python> update.py --engine-only

  # Windows ComfyUI Portable (run inside ComfyUI\custom_nodes\ComfyUI-QuantFunc)
  ..\..\..\python_embeded\python.exe update.py --engine-only
  ```
- **Branch B (No PyTorch CUDA / CPU-only Python / offline pre-staging):**
  Explicitly pass `--cuda` and `--sm` so `update.py` does not rely on `torch` auto-detection:
  ```bash
  <python> update.py --engine-only --cuda <12|13> --sm <75|86|89|120>
  ```

Optional flags:
- `--mirror cn` or `QF_ENGINE_MIRROR=cn`: prefers an official CN mirror when enabled in the signed release manifest and transparently uses Cloudflare R2 (`https://releases.quantfunc.com/engine`) otherwise.
- `--base-url <https://...> --allow-private-mirror`: enterprise internal HTTPS mirror.
- `--version <X.Y.Z>`: pin a specific signed engine release.

The engine pair is atomically installed into:
- Linux: `<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc/bin/linux/<ver>-<sm_set>-cu<12|13>/`
- Windows: `<COMFYUI_ROOT>/custom_nodes/ComfyUI-QuantFunc/bin/windows/<ver>-<sm_set>-cu<12|13>/`

Call this managed pair directory `<ENGINE_DIR>`.

---

## Step 4: Anti-Duplicate-cuBLAS Decision Tree & Official Runtime Dependencies

Because Linux binaries resolve sibling shared objects via `$ORIGIN` and Windows loads sibling DLLs via `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`, placing duplicate CUDA libraries beside the engine when PyTorch already ships the same CUDA major can cause dual-cuBLAS symbol conflicts and toolchain guard mismatches.

### Decision Tree

1. **Branch A — Target Python HAS matching PyTorch CUDA (`torch.version.cuda` starts with `13.` for `cu13` or `12.` for `cu12`) AND PyTorch's CUDA runtime + cuBLAS libraries are intact:**
   - **DO NOT** copy or extract any CUDA `.so` or `.dll` files into `<ENGINE_DIR>`. PyTorch's CUDA runtime and cuBLAS are already loaded into the process.
   - **Stale auxiliary CUDA runtime file cleanup (strict whitelist, managed `<ENGINE_DIR>` ONLY):** If a prior manual installation placed leftover CUDA libraries inside `<ENGINE_DIR>`, remove **only regular, non-symlink files inside `<ENGINE_DIR>`** matching this exact basename whitelist:
     - Linux: `libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so.*`
     - Windows: `cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`
   - **NEVER** modify or delete files inside `torch/lib`, Python `site-packages`, or system library directories.

2. **Branch B — Target Python has NO PyTorch CUDA (or portable Python lacks matching cuBLAS/cudart):**
   - Download **ONLY** the exact authoritative official NVIDIA wheels for your OS and CUDA major from the table below, verify the exact SHA-256 digest before extraction (fail-closed on any mismatch), and extract **ONLY** the listed library files flat by basename into `<ENGINE_DIR>` using Python's standard-library `zipfile` with path-traversal and symlink refusal.
   - When verifying standalone C-API loading without PyTorch CUDA present, you **must set both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` **and** `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<libquantfunc.so|quantfunc.dll>` (or `libquantfunc-12.so` / `quantfunc-12.dll` for `cu12`) during the isolated probe; otherwise `qf_engine.resolve_so_path()` cannot auto-detect CUDA/SM without `torch` and reports no engine installed.

### Authoritative 4-Combination Official Dependency Table (Modal Clean-Container Verified)

> **CRITICAL Package-Selection Warnings:**
> 1. **CUDA 13 packages DO NOT use a `-cu13` suffix!** PyPI names with a `-cu13` suffix are `0.0.1` empty placeholder stubs and **must never be used**. Always use the exact unsuffixed official packages `nvidia-cuda-runtime==13.0.96` and `nvidia-cublas==13.1.0.3`.
> 2. **CUDA 12 `nvidia-cublas-cu12` MUST stay pinned at `12.8.4.1`** (newer `12.9.*` releases omit `win_amd64` wheels; `12.8.4.1` ships verified wheels for both Linux and Windows).
> 3. **Windows `cu13` needs ONLY 1 wheel** (`nvidia-cublas==13.1.0.3`), whose members live under an extra `x86_64/` subdirectory (`nvidia/cu13/bin/x86_64/`); extract flat by basename into `<ENGINE_DIR>`.
> 4. **Mirror SHA-256 Rule:** Whether downloading from `https://pypi.org/simple`, optional China mirrors (`https://pypi.tuna.tsinghua.edu.cn/simple`, `https://mirrors.aliyun.com/pypi/simple`), or NVIDIA direct redistrib manifests (`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`, `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json`), **always verify the wheel SHA-256 against the official digest below before extracting (fail-closed)**.

| Combination | Official PyPI Package (Author: `Nvidia CUDA Installer Team`) | Wheel Tag & Exact Size | Official SHA-256 Digest | Exact Wheel Member Path(s) -> Flatten to `<ENGINE_DIR>` |
|---|---|---|---|---|
| **Linux `cu13`** | `nvidia-cuda-runtime==13.0.96` | `manylinux2014_x86_64` (`2,243,632 B`) | `7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548` | `nvidia/cu13/lib/libcudart.so.13` |
| **Linux `cu13`** | `nvidia-cublas==13.1.0.3` | `manylinux_2_27_x86_64` (`423,133,236 B`) | `ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171` | `nvidia/cu13/lib/libcublas.so.13`<br>`nvidia/cu13/lib/libcublasLt.so.13` |
| **Windows `cu13`** | `nvidia-cublas==13.1.0.3` *(only 1 package needed)* | `win_amd64` (`404,355,960 B`) | `2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be` | `nvidia/cu13/bin/x86_64/cublas64_13.dll`<br>`nvidia/cu13/bin/x86_64/cublasLt64_13.dll` |
| **Linux `cu12`** | `nvidia-cuda-runtime-cu12==12.8.90` | `manylinux2014_x86_64` (`954,765 B`) | `adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90` | `nvidia/cuda_runtime/lib/libcudart.so.12` |
| **Linux `cu12`** | `nvidia-cublas-cu12==12.8.4.1` | `manylinux_2_27_x86_64` (`594,346,921 B`) | `8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142` | `nvidia/cublas/lib/libcublas.so.12`<br>`nvidia/cublas/lib/libcublasLt.so.12` |
| **Windows `cu12`** | `nvidia-cuda-runtime-cu12==12.8.90` | `win_amd64` (`944,318 B`) | `c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8` | `nvidia/cuda_runtime/bin/cudart64_12.dll` |
| **Windows `cu12`** | `nvidia-cublas-cu12==12.8.4.1` | `win_amd64` (`567,544,208 B`) | `47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af` | `nvidia/cublas/bin/cublas64_12.dll`<br>`nvidia/cublas/bin/cublasLt64_12.dll` |

#### Safe Pure-Python Wheel Extraction Template (Branch B Only)

```python
import hashlib, os, posixpath, shutil, stat, tempfile, urllib.request, zipfile
from pathlib import Path

def download_verify_and_extract_flat(wheel_url: str, expected_sha256: str, member_paths: list[str], engine_dir: Path) -> None:
    engine_real = engine_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="qf_wheel_") as td:
        whl_path = Path(td) / "pkg.whl"
        h = hashlib.sha256()
        with urllib.request.urlopen(wheel_url, timeout=180) as resp, open(whl_path, "wb") as out:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                out.write(chunk)
                h.update(chunk)
        got = h.hexdigest()
        if got != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {wheel_url}: expected {expected_sha256}, got {got}")
        with zipfile.ZipFile(whl_path, "r") as zf:
            names = set(zf.namelist())
            for member in member_paths:
                if member not in names:
                    raise RuntimeError(f"Missing expected wheel member: {member}")
                zi = zf.getinfo(member)
                if stat.S_ISLNK(zi.external_attr >> 16):
                    raise RuntimeError(f"Refusing symlink member inside wheel: {member}")
                norm = posixpath.normpath(member)
                if norm.startswith("/") or norm.startswith("..") or "/../" in f"/{norm}/":
                    raise RuntimeError(f"Refusing path-traversal member: {member}")
                base = posixpath.basename(norm)
                dst = (engine_real / base).resolve()
                if dst.parent != engine_real:
                    raise RuntimeError(f"Destination escapes engine_dir: {dst}")
                tmp_dst = engine_real / f".{base}.tmp"
                with zf.open(zi, "r") as src, open(tmp_dst, "wb") as dst_f:
                    shutil.copyfileobj(src, dst_f, length=1 << 20)
                if os.name == "posix":
                    os.chmod(tmp_dst, 0o755)
                os.replace(tmp_dst, dst)
```

### OS-Level Dependencies (Both Branches)

- **Linux:** Ensure `libcurl4` and `libssl3` are present (`sudo apt-get install -y libcurl4 libssl3`, or on Ubuntu 24.04 `libcurl4t64 libssl3t64`; on RHEL/Fedora `sudo dnf install -y libcurl openssl-libs`).
  - **Container / non-`sudo` environments:** If you do not have `root`/`sudo` privileges, do not attempt blind privilege escalation — report the exact missing system package(s) and provide the Dockerfile `RUN apt-get update && apt-get install -y ...` line to the user.
- **Windows:** Ensure **Microsoft Visual C++ 2015–2022 Redistributable (x64)** is installed (`vcruntime140_1.dll` / `msvcp140.dll`).
  - Official download URL: `https://aka.ms/vs/17/release/vc_redist.x64.exe`
  - **Mandatory Signature Verification Before Execution:** Verify the downloaded `vc_redist.x64.exe` carries a valid Authenticode signature issued to **`Microsoft Corporation`** before running it (for example via `scripts/verify_integrity.py`'s native `verify_windows_authenticode(path, expected_org="Microsoft Corporation")`, refusing execution if invalid).
  - **UAC Notice:** Running `vc_redist.x64.exe /install /passive /norestart` requires Windows Administrator / UAC elevation; warn the user before triggering a UAC prompt.

---

## Step 5: Mandatory End-to-End Startup Verification & Exact PID Cleanup

Never declare installation complete from exit codes alone. Always verify that ComfyUI boots cleanly with `ComfyUI-QuantFunc` loaded AND that both native libraries (Host + Kernel Plugin) pass ABI verification, then **terminate ONLY the verification subprocess PID** and confirm zero leftovers.

1. **Allocate an ephemeral loopback port** via `socket.bind(("127.0.0.1", 0))` — **NEVER touch the user's running ComfyUI on `:8188`**.
2. **Launch ComfyUI headlessly inside `try ... finally`** on `<free_port>` (`--listen 127.0.0.1 --port <free_port> --disable-auto-launch`).
3. **Poll `http://127.0.0.1:<free_port>/object_info`** with a bounded timeout (e.g., 120 s):
   - On **every poll iteration**, assert `proc.poll() is None` (fails fast if the ComfyUI process crashed).
   - Verify the captured startup log explicitly binds `<free_port>` (proves `/object_info` belongs to our spawned child process and not an unrelated listener).
   - Verify **zero `IMPORT FAILED`** lines for `ComfyUI-QuantFunc` in the startup log (filtering to lines containing both `IMPORT FAILED` and `QuantFunc` so unrelated optional `comfy_extras` modules cannot cause false failures).
   - Verify `/object_info` returns `HTTP 200` and registers at least one QuantFunc node (`len(qf_nodes) >= 1`, e.g., `QuantFuncFastVAE`, `QuantFuncH3Loader`).
4. **Run the isolated Dual-Library Native Probe**:
   - **Host library:** `qf_engine.load_lib()` -> call `qf_version()` and assert `"0.0.29"` (and `qf_query_hardware_ids` succeeds when a GPU is visible).
   - **Kernel plugin:** locate the installed `libquantfunc_kernels*.{so,dll}` inside `<ENGINE_DIR>`, load it via an independent `ctypes.CDLL`, call `qf_kernel_plugin_abi_version()`, and assert `== 17`.
5. **Unconditional Exact PID Teardown in `finally:`**:
   - Terminate **ONLY `proc.pid`** (Linux: `proc.terminate()` -> wait -> `proc.kill()` strictly on `proc.pid`; Windows: `taskkill /PID <proc.pid> /T /F` strictly on `proc.pid`). **Never run broad `pkill` or `taskkill /IM python.exe`.**
   - Verify `<free_port>` accepts no connections and zero leftover temporary files or child processes remain.

```python
import ctypes, glob, json, os, platform, socket, subprocess, sys, time, urllib.request
from pathlib import Path

comfy_root = Path("<COMFYUI_ROOT>").resolve()
plugin_dir = comfy_root / "custom_nodes" / "ComfyUI-QuantFunc"
py_exe = sys.executable

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]

log_path = plugin_dir / f".verify_comfy_{free_port}.log"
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

    # Dual-library native probe (Host qf_version == "0.0.29" + Kernel qf_kernel_plugin_abi_version() == 17)
    sys.path.insert(0, str(plugin_dir))
    import qf_engine
    host_lib = qf_engine.load_lib()
    ver = host_lib.qf_version()
    ver_s = ver.decode("utf-8") if isinstance(ver, bytes) else str(ver)
    assert ver_s == "0.0.29", f"Unexpected host qf_version: {ver_s!r}"
    pair_dir = Path(qf_engine.resolve_so_path()).parent
    k_ext = "dll" if platform.system() == "Windows" else "so"
    k_matches = sorted(pair_dir.glob(f"libquantfunc_kernels*.{k_ext}"))
    assert len(k_matches) == 1, f"Expected 1 kernel plugin in {pair_dir}, found {k_matches}"
    k_lib = ctypes.CDLL(str(k_matches[0]))
    k_lib.qf_kernel_plugin_abi_version.restype = ctypes.c_int32
    abi = int(k_lib.qf_kernel_plugin_abi_version())
    assert abi == 17, f"Unexpected kernel ABI version: {abi}"
    print(f"INSTALL_VERIFY_PASS port={free_port} nodes={len(qf_nodes)} host_version={ver_s} kernel_abi={abi}")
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
    # Confirm ephemeral port is released
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk:
        chk.settimeout(1.0)
        assert chk.connect_ex(("127.0.0.1", free_port)) != 0, f"Port {free_port} still occupied after teardown"
```

---

## Step 6: Report to User

Summarize concisely:
- Installed plugin path & target Python executable
- Installed engine version (`0.0.29`), CUDA major (`12`/`13`), GPU target (`SM 75`/`86`/`89`/`120`), and `<ENGINE_DIR>`
- Dependency branch taken (Branch A PyTorch CUDA reused vs Branch B official verified wheels extracted)
- Verification evidence (QuantFunc node count on ephemeral port, Host `qf_version == "0.0.29"`, Kernel `qf_kernel_plugin_abi_version == 17`, clean PID teardown & port release)
- Remind the user to restart their normal ComfyUI server (e.g. `:8188`) to start using QuantFunc.
