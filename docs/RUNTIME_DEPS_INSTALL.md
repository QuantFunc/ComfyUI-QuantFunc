# ComfyUI-QuantFunc Installation, Runtime Dependencies & Update Guide (EN / 中文)

[Back to README](../README.md) · [User Guide](USER_GUIDE.md) · [Network Policy](NETWORK.md)

Official QuantFunc PC Engine binaries (`0.0.29`, ABI v17) are distributed over HTTPS from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** — **Live now (`v0.0.29`)**: **cryptographically signed single-file release pointer verified offline against pinned release public keys**, strict anti-downgrade, strong-ETag HTTP Range resume (206 Partial Content) with exponential backoff, and whole-file SHA-256 checksums; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required).

> **Important Change in Engine 0.0.28+:**
> - **Zero legacy monolithic CUDA math/vision runtime archives & zero `cuDNN 9.x`:** Engine `0.0.28` retires all legacy monolithic CUDA math/vision runtime archives and has zero `cuDNN 9.x` requirement. Only NVIDIA CUDA Runtime (`cudart`) and `cuBLAS` (`cublas` + `cublasLt`) are needed — and if your ComfyUI Python environment already ships matching PyTorch CUDA (`12.x` or `13.x`), **zero extra CUDA downloads are required**.
> - **Zero background auto-downloads:** ComfyUI startup never contacts the network. Always install or update explicitly via `update.py` or the bundled AI Agent Skills below.

---

## 1. One-Step AI Agent Skills (Recommended)

If you use an AI coding assistant (Claude Code, Codex, Cursor, etc.), point it directly to the repository's self-contained Agent Skills:

- **Install & runtime setup:** [`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md)
  - Automatically probes OS/arch, ComfyUI Python (including Windows portable `..\..\..\python_embeded\python.exe`), NVIDIA driver, GPU SM (`75/86/89/120`), and PyTorch CUDA (`12`/`13`).
  - Installs the plugin and verified R2 engine, applies the anti-duplicate-cuBLAS decision tree, verifies SHA-256 digests on any needed official NVIDIA wheels, and validates ComfyUI startup on an isolated ephemeral port (never touching `:8188`) with exact PID cleanup.
- **Safe update & rollback:** [`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md)
  - Protects dirty Git worktrees (`git status --porcelain`), runs `update.py --check --json`, routes cleanly across `up_to_date` / `update_available` / `plugin_update_required`, checks CUDA 12/13 runtime parity, verifies ComfyUI startup + dual-library ABI, and provides verified rollback commands.

---

## 2. Standard Manual Installation & Update (`update.py`)

### Linux / Standard Python (`venv` / `conda`)

```bash
cd <COMFYUI_ROOT>/custom_nodes
git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
cd ComfyUI-QuantFunc

# 1. Install or update only the verified native engine from https://releases.quantfunc.com/engine
python3 update.py --engine-only

# 2. Check for plugin + engine updates without modifying disk
python3 update.py --check

# 3. Update both plugin code (git pull --ff-only) and native engine
python3 update.py

# 4. Roll back to an earlier verified release explicitly (anti-downgrade rejects implicit rollback)
python3 update.py --engine-only --version 0.0.28
```

### Windows ComfyUI Portable (`python_embeded`)

Run inside `<COMFYUI_ROOT>\custom_nodes\ComfyUI-QuantFunc`:

```bat
..\..\..\python_embeded\python.exe update.py --engine-only
..\..\..\python_embeded\python.exe update.py --check
..\..\..\python_embeded\python.exe update.py
```

### Key CLI Flags & Mirrors

- `--source auto|r2|cn` (default `auto`; `--source r2` pins Cloudflare R2; `--source cn` uses an official CN mirror when enabled in the signed manifest; retired legacy source names fail closed with migration guidance).
- `--mirror auto|global|cn` (when omitted or `auto`, honors `QF_ENGINE_MIRROR=cn|global`, defaulting to `global`).
- `--cuda 12|13 --sm 75|86|89|120` (required when pre-staging or running without PyTorch CUDA auto-detection).
- `--base-url <https://...> --allow-private-mirror` (enterprise internal HTTPS R2 mirror).
- `QF_ENGINE_OFFLINE_MANIFEST=1` (strict zero-network air-gapped mode).

---

## 3. CUDA 12 / 13 Runtime Dependencies & Anti-Duplicate-cuBLAS Rule

### Branch A — Standard ComfyUI with Matching PyTorch CUDA (Most Users)

If your ComfyUI Python already has PyTorch built for CUDA `12.x` (matching a `cu12` engine) or CUDA `13.x` (matching a `cu13` engine):

1. **Do NOT copy duplicate CUDA `.so` / `.dll` files into `bin/<os>/<ver>-<sm>-cu<12|13>/`.** Because Linux resolves `$ORIGIN` and Windows searches the DLL's own folder first, duplicate `libcublas` / `cublas64` copies conflict with PyTorch's loaded cuBLAS.
2. If you previously placed manual CUDA copies inside the managed engine folder `bin/<os>/<ver>-<sm>-cu<12|13>/`, delete **only** those regular files inside that managed folder (`libcudart.so.*`, `libcublas.so.*`, `libcublasLt.so.*`, `cudart64_*.dll`, `cublas64_*.dll`, `cublasLt64_*.dll`) — never touch `torch/lib` or system directories.
3. Ensure OS prerequisites are installed:
   - **Linux:** `libcurl4` + `libssl3` (`libcurl4t64 libssl3t64` on Ubuntu 24.04; `libcurl openssl-libs` on RHEL/Fedora).
   - **Windows:** [Microsoft Visual C++ 2015–2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) — verify its `Microsoft Corporation` Authenticode signature before running (UAC elevation required).

### Branch B — Standalone / No-PyTorch-CUDA Environments

If your Python environment does not provide matching CUDA runtime / cuBLAS libraries, install the engine with explicit `--cuda <12|13> --sm <75|86|89|120>`, then download the exact official NVIDIA wheels below, **verify the SHA-256 digest before extracting**, and extract only the listed shared libraries flat into `<ENGINE_DIR>` (`bin/{linux,windows}/<ver>-<sm>-cu{12,13}/`):

> **Version & Naming Guardrails:**
> - CUDA 13 official PyPI packages use **unsuffixed** names (`nvidia-cuda-runtime==13.0.96` and `nvidia-cublas==13.1.0.3`); do **not** add a `-cu13` suffix (those are `0.0.1` empty stubs).
> - CUDA 12 `nvidia-cublas-cu12` must stay pinned at **`12.8.4.1`** (later `12.9.*` releases omit `win_amd64` wheels).
> - Windows `cu13` requires **only** `nvidia-cublas==13.1.0.3` (whose DLLs sit under `nvidia/cu13/bin/x86_64/`).
> - Optional China PyPI mirrors (`https://pypi.tuna.tsinghua.edu.cn/simple`, `https://mirrors.aliyun.com/pypi/simple`) and direct NVIDIA redistrib manifests (`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`, `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json`) are supported — **always verify the official SHA-256 below before extraction**.

| Target | Official NVIDIA PyPI Package | Platform Tag & Size | Official SHA-256 | Wheel Member Path(s) -> `<ENGINE_DIR>` |
|---|---|---|---|---|
| **Linux `cu13`** | `nvidia-cuda-runtime==13.0.96` | `manylinux2014_x86_64` (`2,243,632 B`) | `7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548` | `nvidia/cu13/lib/libcudart.so.13` |
| **Linux `cu13`** | `nvidia-cublas==13.1.0.3` | `manylinux_2_27_x86_64` (`423,133,236 B`) | `ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171` | `nvidia/cu13/lib/libcublas.so.13`, `nvidia/cu13/lib/libcublasLt.so.13` |
| **Windows `cu13`** | `nvidia-cublas==13.1.0.3` | `win_amd64` (`404,355,960 B`) | `2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be` | `nvidia/cu13/bin/x86_64/cublas64_13.dll`, `nvidia/cu13/bin/x86_64/cublasLt64_13.dll` |
| **Linux `cu12`** | `nvidia-cuda-runtime-cu12==12.8.90` | `manylinux2014_x86_64` (`954,765 B`) | `adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90` | `nvidia/cuda_runtime/lib/libcudart.so.12` |
| **Linux `cu12`** | `nvidia-cublas-cu12==12.8.4.1` | `manylinux_2_27_x86_64` (`594,346,921 B`) | `8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142` | `nvidia/cublas/lib/libcublas.so.12`, `nvidia/cublas/lib/libcublasLt.so.12` |
| **Windows `cu12`** | `nvidia-cuda-runtime-cu12==12.8.90` | `win_amd64` (`944,318 B`) | `c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8` | `nvidia/cuda_runtime/bin/cudart64_12.dll` |
| **Windows `cu12`** | `nvidia-cublas-cu12==12.8.4.1` | `win_amd64` (`567,544,208 B`) | `47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af` | `nvidia/cublas/bin/cublas64_12.dll`, `nvidia/cublas/bin/cublasLt64_12.dll` |

For standalone C-API verification without PyTorch CUDA loaded, set **both** `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` **and** `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<libquantfunc.so|quantfunc.dll>` (or `libquantfunc-12.so` / `quantfunc-12.dll` for `cu12`); otherwise `qf_engine.resolve_so_path()` cannot auto-detect CUDA/SM via `torch` and reports no engine installed.

---

## 4. Verification & Troubleshooting

### Dual-Library Native Verification

Verify both the Host engine library (`qf_version() == "0.0.29"`) and the per-SM Kernel plugin (`qf_kernel_plugin_abi_version() == 17`) *(in Branch B without PyTorch CUDA, export both `QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1` and `QF_NATIVE_SO_PATH=<ENGINE_DIR>/<libquantfunc.so|quantfunc.dll>` first)*:

```bash
python3 -c '
import ctypes, platform
from pathlib import Path
import qf_engine
lib = qf_engine.load_lib()
print("host qf_version:", lib.qf_version().decode())
pair_dir = Path(qf_engine.resolve_so_path()).parent
k = sorted(pair_dir.glob("libquantfunc_kernels*." + ("dll" if platform.system() == "Windows" else "so")))[0]
klib = ctypes.CDLL(str(k))
klib.qf_kernel_plugin_abi_version.restype = ctypes.c_int32
print("kernel ABI:", klib.qf_kernel_plugin_abi_version())
'
```

### Common Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `Engine source 'github' / 'modelscope' was retired` | Engine binaries moved to Cloudflare R2 (`https://releases.quantfunc.com/engine`). Use `--source auto` (default) or `--source r2`. |
| `plugin_update_required` from `update.py --check` | The latest engine requires a newer plugin version (`min_comfy_version`). Run two-phase `python3 update.py` (or `..\..\..\python_embeded\python.exe update.py` on Windows). |
| `PermissionError` on Windows update | ComfyUI currently holds a lock on `quantfunc.dll`. Close ComfyUI completely and re-run `update.py --engine-only`. |
| Dual cuBLAS / CUDA toolchain mismatch | Remove any manually copied `libcudart`/`libcublas`/`cudart64`/`cublas64` files from `<ENGINE_DIR>` when PyTorch CUDA is installed. |
| Missing `libcurl.so.4` / `libssl.so.3` on Linux | Install `libcurl4 libssl3` (`libcurl4t64 libssl3t64` on Ubuntu 24.04) or add them to your container image Dockerfile. |

---

## 5. 中文快速指南（安装、官方依赖与更新）

- **AI Agent 一键安装与更新（推荐）：** 直接让您的 AI 助手读取并执行仓库内的独立 Skill：
  - 安装与官方依赖配置：[`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md)
  - 安全更新插件与引擎：[`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md)
- **核心变更（Engine 0.0.28+）：**
  - 编译产物统一托管于 **Cloudflare R2（`https://releases.quantfunc.com/engine`）** —— **现已上线（`v0.0.29`）**：通过离线固定公钥验签的单文件加密签名发布指针 + 严防降级 + 强 `ETag` HTTP 字节区间断点续传（206 Partial Content）与 4 次指数退避重试 + 全文件 SHA-256；**Coming soon（下个版本上线）**：由 **Google Cloud 与 SSL.com** 联合签发认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳，签名清单开启后客户端自动通过原生 Win32 `WinVerifyTrust` 强制校验，无需升级客户端）。
  - **彻底告别历史大体积依赖压缩包与 `cuDNN 9.x`**：若您的 ComfyUI Python 环境已安装对应主版本（CUDA 12 或 CUDA 13）的 PyTorch CUDA，**无需下载任何额外 CUDA 动态库**，且**严禁**向 `bin/<os>/<ver>-<sm>-cu<12|13>/` 重复复制 `libcublas` / `cublas64`（以免触发双 cuBLAS 冲突）。
  - 无 PyTorch CUDA 或独立环境时，请严格按上表 4 组合官方 NVIDIA PyPI 包（Linux/Windows × `cu12`/`cu13`）下载并在解压前强制校验表内官方 SHA-256；注意 CUDA 13 使用无后缀包名（`nvidia-cuda-runtime==13.0.96`、`nvidia-cublas==13.1.0.3`），CUDA 12 请钉选 `nvidia-cublas-cu12==12.8.4.1`（兼容 Linux 与 Windows）。
- **常用手动命令：**
  - Linux / 标准 Python：`python3 update.py --engine-only`（仅装/更新引擎）、`python3 update.py --check`（只读检查）、`python3 update.py`（双阶段更新代码 + 引擎）、`python3 update.py --engine-only --version <版本号>`（显式验签回退）。
  - Windows 整合包（在 `ComfyUI\custom_nodes\ComfyUI-QuantFunc` 内运行）：`..\..\..\python_embeded\python.exe update.py --engine-only` 或 `..\..\..\python_embeded\python.exe update.py`。
  - Windows 系统请确保已安装微软官方 [Visual C++ 2015–2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)（运行前请核验 `Microsoft Corporation` 有效数字签名并按提示通过 UAC 授权）。
