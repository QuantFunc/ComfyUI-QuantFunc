# Network, Offline Policy & Privacy (`ComfyUI-QuantFunc`)

QuantFunc is designed to run **offline-first with zero background auto-pull and zero telemetry**. This document specifies every condition under which the plugin, updater CLI, or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Behavior |
|---|---:|---:|---|
| **ComfyUI Startup / Plugin Import** | **Never (0 requests)** | **No** | Zero background threads, zero startup update polling, zero engine auto-downloads. Uses locally installed engine or fails closed with instructions to run `python update.py --engine-only`. |
| **Manual Install / Update (`update.py`)** *(Auditable Python CLI)* | **Explicit CLI only** | **No** | Runs only when explicitly invoked by the user (`python update.py`). Performs `git pull --ff-only` (Phase 1) and downloads verified native binaries over HTTPS from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** (or an official CN mirror when enabled in the signed manifest via `--mirror cn`, or an explicit `--base-url`) (Phase 2). **Live now (`v0.0.28`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys + static `configs/engine_manifest.json` (zero `api.github.com` and zero `*.r2.dev` dependency), strict anti-downgrade, strong-ETag HTTP Range resume (206 Partial Content) with exponential backoff, and whole-file SHA-256 verification. **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required). Supports `--check`, `--dry-run`, `--engine-only`, `--git-only`, `--version`, `--mirror auto|global|cn`, `--source auto|r2|cn`, `--base-url`, `--allow-private-mirror`, `--cuda`, `--sm`, `--force`, `--print-gpu-id`, and `--json` (plus `QF_ENGINE_OFFLINE_MANIFEST=1` for strict zero-network air-gapped verification). |
| **Single-GPU Official & Community-Standard / Non-Commercial 4-bit Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`, community-standard / legacy free 4-bit for `LTX-2.5` / `Krea-2`, and 4-bit builds of strictly non-commercial models: `Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) | **Never (100% Offline)** | **No** | Runs permanently free (`$0`) and 100% offline with zero network requests, zero checks, zero hostname collection, and no API key required (users remain responsible for upstream non-commercial / community license terms). |
| **`QuantFunc Pro 4-bit` & Multi-GPU Parallel Inference** (`QuantFuncMultiGPUConfig` / `world_size > 1`; SM75 / SM86 / SM89 / SM120) | **7-day keyless trial + periodic online renewal** | Trial / Subscription | New CUDA machines get an automatic **7-day API-key-free GPU-hardware-bound trial** (up to `1.6–1.8×` consumer multi-GPU speedup). After trial, weighted GPU seats (`1 seat = up to 2 GPUs`, `slots_consumed = max(1, ceil(gpu_count / 2))`) apply across **Personal** (`$12/mo` · `$120/yr`, 1 seat, `<= 2` consumer GPUs incl. GeForce RTX 20/30/40/50 & Tesla T4), **Studio** (`$69/mo` · `$690/yr`, 6 seats, `<= 4` GPUs incl. 4-SM workstation/pro cards & 30-day offline slot lock), **Team** (`$219/mo` · `$2,190/yr`, 20 seats, `<= 8` GPUs + all pro capabilities), and **Enterprise** (custom datacenter & large-cluster licensing). Self-service unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account), with zero background inference telemetry. |

## Device Identification (`machine_name`) & Ephemeral Cloud Leases (`QF_LICENSE_MODE=cloud_lease`)

- **Optional Machine Hostname Disclosure (`machine_name`):** Single-GPU official weights and community-standard / non-commercial free models perform zero network requests and **never** read or upload your hostname. Only during network-authenticated license activation, trial verification, binding, or renewal for **`QuantFunc Pro 4-bit`** or **Multi-GPU parallel inference**, the client optionally sends your OS hostname (`machine_name`, control-character sanitized and truncated to `<= 128` UTF-8 bytes) strictly so the [Account Portal](https://www.quantfunc.com/account) and seat-limit messages can show which physical machine is bound for accurate self-service unbinding.
- **Ephemeral Cloud GPU Containers (`QF_LICENSE_MODE=cloud_lease`):** When running on stateless/ephemeral cloud GPU rentals (e.g., **AutoDL**, **RunPod**, or **Modal**), set `QF_LICENSE_MODE=cloud_lease` alongside `QUANTFUNC_API_KEY`. The backend issues temporary cloud leases that automatically release seats upon expiration without consuming your permanent device unbind quota.
- **Supported 4-SM Hardware Boundary (`v0.0.28`):** Standard desktop/workstation tiers cover **SM75 (Turing) / SM86 (Ampere) / SM89 (Ada) / SM120 (Blackwell GeForce & Workstation)**. Professional 4-SM cards (`RTX PRO 6000/5000/4500/4000/2000`, `L40S/L40/L20/L4/L2`, `RTX 6000/5880/5000/4500/4000/2000 Ada`, `A40/A10/A10G/A16/A2`, `RTX A / Quadro RTX`) require **Studio** or **Team** (`allow_pro_cards=true`); consumer **Personal** covers GeForce RTX 20/30/40/50 (incl. 4090D/5090D) and entry cloud Tesla T4 (`<= 2` GPUs). Datacenter GPU architectures & large clusters require **Enterprise (Custom)** via `quantfunc@myndeer.net`.

> **Deprecated Environment Variable (`QF_AUTO_UPDATE=0`):** Because automatic startup/background engine pulling has been permanently removed in Plugin `0.0.21`+ / Engine `0.0.27`+, setting `QF_AUTO_UPDATE=0` is no longer necessary and is kept only as a harmless no-op for backward compatibility with older scripts.

---

## Transport Security & Mirror Safety (`qf_engine.py` & `update.py`)

- **HTTPS-Only & Strict SSRF Protection:** All engine metadata and binary downloads enforce HTTPS (`https://`) and reject loopback, RFC1918 private networks, link-local, carrier-grade NAT, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`, `metadata.goog`), IPv4-mapped/6to4/Teredo IPv6 addresses, and credentials-in-URL.
- **`HTTPS_PROXY` Tunnel Safety:** When `HTTPS_PROXY` is configured, the tunnel target host is validated before issuing `CONNECT`, and TLS SNI + certificate verification always bind to the tunnel target hostname.
- **Dual-Stack IPv4 Fallback:** Hosts that resolve to both IPv6 (`AAAA`) and IPv4 (`A`) addresses transparently fall back across validated candidate IPs if IPv6 is unreachable.
- **Intranet / Private Mirrors:** Internal HTTPS mirrors are supported only via explicit `--base-url <https://...> --allow-private-mirror` (or `QF_ALLOW_PRIVATE_MIRROR=1`), which also bypasses ambient `HTTPS_PROXY` to connect directly to the mirror while still blocking cloud metadata endpoints unconditionally.
- **Atomic Integrity, Signed Release Pointer & Authenticode Policy:** All downloaded manifests and binaries are written to private temporary files with `O_NOFOLLOW` / symlink refusal on `bin/`. **Live now (`v0.0.28`)**: verified via a cryptographically signed single-file release pointer verified offline against pinned release public keys, strict anti-downgrade protection, and whole-file SHA-256 verification after strong-ETag HTTP Range resume (206 Partial Content) transfer. **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` / `CryptQueryObject` once enabled in the signed release manifest — zero PowerShell subprocesses and no client update required). See [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md) and [`scripts/verify_integrity.py`](../scripts/verify_integrity.py).

---

## Chinese Summary / 网络与离线说明（中文）

- **ComfyUI 启动零后台联网**：从 Plugin `0.0.21` / Engine `0.0.27` 起，启动 ComfyUI 导入插件**绝不发起任何网络请求、绝不后台自动拉取引擎或轮询更新**（旧环境变量 `QF_AUTO_UPDATE=0` 仅保留为无副作用兼容项）。
- **显式手动更新（`update.py`）**：仅当用户主动执行 `python3 update.py`（Windows 整合包执行 `..\..\..\python_embeded\python.exe update.py`）时，才通过开源可审计的两阶段脚本执行 `git pull --ff-only` 与 HTTPS 引擎下载安装（支持 `--check`、`--dry-run`、`--engine-only`、`--git-only`、`--version`、`--mirror auto|global|cn`、`--source auto|r2|cn`、`--base-url`、`--allow-private-mirror`、`--cuda`、`--sm`、`--force`、`--print-gpu-id`、`--json` 及严格零外网 `QF_ENGINE_OFFLINE_MANIFEST=1`）。引擎二进制统一托管于 **Cloudflare R2（`https://releases.quantfunc.com/engine`）**（零 `api.github.com`、零 `*.r2.dev` 依赖）—— **现已上线（`v0.0.28`）**：离线通过固定发布公钥验签的单文件加密签名发布指针 + 严格防降级 + 强 `ETag` HTTP 字节区间断点续传（206 Partial Content） + 全文件 SHA-256；**Coming soon（下个版本上线）**：由 **Google Cloud 与 SSL.com** 联合签发认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳，签名发布清单开启后客户端自动通过原生 Win32 `WinVerifyTrust` 强制核验，无需升级客户端）。详见 [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md)。
- **单卡官方格式与社区标准 / 严格非商用 4-bit 模型**：包括 `INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4`、稠密 `BF16/FP16`、社区标准 / 既有免费 4-bit（`LTX-2.5`、`Krea-2`）以及 4 大严格非商用上游协议模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` 与 `[klein] 9B`），**全程永久免费（`$0`）、纯离线零校验、无需 API Key、零主机名采集**（仍须遵守各自上游非商/社区协议）。
- **`QuantFunc Pro 4-bit` 与多卡并行推理（`QuantFuncMultiGPUConfig` / `world_size > 1`）**：新机器自带 **7 天免 API Key GPU 硬件绑定免费试用**；正式订阅采用加权 GPU 席位制（`1 席 = 最多 2 张 GPU`，消耗席位 `max(1, ceil(gpu_count / 2))`）：**Personal 个人版** `$12/月`（`$120/年`，1 席，`<= 2` 张消费级 GPU 含 RTX 20/30/40/50 及入门 T4）、**Studio 工作室版** `$69/月`（`$690/年`，6 席，`<= 4` 卡含全部 4-SM 专业工作站卡与最长 30 天锁槽离线运行）、**Team 团队版** `$219/月`（`$2,190/年`，20 席，`<= 8` 卡，含全部专业卡与离线能力）及 **Enterprise 企业定制**，支持通过 [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) 自助解绑设备，推理期零遥测、零后台心跳。
- **主机名隐私透明披露（`machine_name`）与无状态云租卡模式（`QF_LICENSE_MODE=cloud_lease`）**：单卡免费模型**绝不联网、绝不采集或上传主机名**；仅在 `QuantFunc Pro 4-bit` 或多卡并行需联网鉴权/试用/绑机/续签时，随请求附带经清洗且截断至 `<= 128` 字节的可选 OS 主机名（`machine_name`），**仅用于在账户门户与超限提示中帮助您精准识别并自助解绑机器**。在 AutoDL / RunPod / Modal 等无状态云容器中，设置 `QF_LICENSE_MODE=cloud_lease` + `QUANTFUNC_API_KEY` 即可使用到期自动释放席位、不耗永久解绑配额的临时云租约。

---

## What Is Never Sent

QuantFunc **never** transmits, logs remotely, or collects:
- Your prompts, negative prompts, seeds, or workflow graphs
- Input or generated images, videos, audio, or LoRA weights
- Local file paths or usage telemetry

---

## Full Air-Gapped / Offline Deployment (3 Ways)

1. **Pre-staged Engine Folder (Recommended):** Run `python3 update.py --engine-only --cuda 13 --sm 120` (matching your target machine's CUDA major and SM) on a connected host and copy `ComfyUI-QuantFunc/bin/<linux|windows>/` onto the air-gapped machine.
2. **Explicit Local Binary (`QF_NATIVE_SO_PATH`):** Set `QF_NATIVE_SO_PATH` to the absolute path of `libquantfunc.so` (Linux) or `quantfunc.dll` (Windows) alongside `libquantfunc_kernels.{so,dll}` to bypass `bin/` discovery completely.
3. **Internal HTTPS Mirror:** Host the release tree on an internal HTTPS server and run `python3 update.py --engine-only --base-url https://mirror.corp.example/quantfunc --allow-private-mirror`.
