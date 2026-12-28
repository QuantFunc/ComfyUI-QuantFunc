# Network, Offline Policy & Privacy (`ComfyUI-QuantFunc`)

QuantFunc is designed to run **offline-first with zero background auto-pull and zero telemetry**. This document specifies every condition under which the plugin, updater CLI, or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Behavior |
|---|---:|---:|---|
| **ComfyUI Startup / Plugin Import** | **Never (0 requests)** | **No** | Zero background threads, zero startup update polling, zero engine auto-downloads. Uses locally installed engine or fails closed with instructions to run `python update.py --engine-only`. |
| **Local Read-Only Diagnostics (`GET /quantfunc/telemetry`)** | **Never (Local ComfyUI server only)** | **No** | Read-only local endpoint on the ComfyUI web server returning current GPU/host memory state (`?device_id=<int>&format=json\|summary`) with `Cache-Control: no-store`; never sends outbound network requests. |
| **Manual Install / Update (`update.py`)** *(Auditable Python CLI)* | **Explicit CLI only** | **No** | Runs only when explicitly invoked by the user (`python update.py`). Performs `git pull --ff-only` (Phase 1) and downloads verified native binaries over HTTPS from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** (or an official CN mirror when enabled in the signed manifest via `--mirror cn`, or an explicit `--base-url`) (Phase 2). **Live now (`v0.0.31`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys + static `configs/engine_manifest.json` (zero `api.github.com` and zero `*.r2.dev` dependency), strict anti-downgrade, strong-ETag HTTP Range resume (206 Partial Content) with exponential backoff, and whole-file SHA-256 verification. **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required). Supports `--check`, `--dry-run`, `--engine-only`, `--git-only`, `--version`, `--mirror auto|global|cn`, `--source auto|r2|cn`, `--base-url`, `--allow-private-mirror`, `--cuda`, `--sm`, `--force`, `--print-gpu-id`, and `--json` (plus `QF_ENGINE_OFFLINE_MANIFEST=1` for strict zero-network air-gapped verification). |
| **Single-GPU Official & Community-Standard / Non-Commercial 4-bit Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`, community-standard / legacy free 4-bit for `LTX-2.5` / `Krea-2`, and 4-bit builds of strictly non-commercial models: `Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) | **Never (100% Offline)** | **No** | Runs permanently free (`$0`) and 100% offline with zero network requests, zero checks, zero hostname collection, and no API key required (users remain responsible for upstream non-commercial / community license terms). |
| **`QuantFunc Pro 4-bit` & Multi-GPU Parallel Inference** (`QuantFuncMultiGPUConfig` / `world_size > 1`; SM75 / SM86 / SM89 / SM120) | **7-day keyless trial + periodic online renewal** | Trial / Subscription | New CUDA machines get an automatic **7-day API-key-free GPU-hardware-bound trial** (up to `1.6–1.8×` consumer multi-GPU speedup). After trial, weighted GPU seats (`1 seat = up to 2 GPUs`, `slots_consumed = max(1, ceil(gpu_count / 2))`) apply across **Personal** (`$12/mo` · `$120/yr`, 1 seat, `<= 2` consumer GPUs incl. GeForce RTX 20/30/40/50 & Tesla T4), **Studio** (`$69/mo` · `$690/yr`, 6 seats, `<= 4` GPUs incl. 4-SM workstation/pro cards & 30-day offline slot lock), **Team** (`$219/mo` · `$2,190/yr`, 20 seats, `<= 8` GPUs + all pro capabilities), and **Enterprise** (custom datacenter & large-cluster licensing). Self-service unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account), with zero background inference telemetry. |

## Anonymous Device Identification (`[QuantFunc] Device ID`) & Ephemeral Cloud Leases (`QF_LICENSE_MODE=cloud_lease`)

- **Anonymous GPU-Hardware Device ID (Zero OS Hostname Collection):** QuantFunc **never** collects, reads, or transmits OS hostnames on any path. Single-GPU official weights and community-standard / non-commercial free models perform zero network requests. During network-authenticated license activation, trial verification, binding, or renewal for **`QuantFunc Pro 4-bit`** or **Multi-GPU parallel inference**, only an anonymous GPU-hardware-derived UUID (printed locally on startup as `[QuantFunc] Device ID: <uuid>`) is used so you can match and unbind machines accurately in the [Account Portal](https://www.quantfunc.com/account).
- **Ephemeral Cloud GPU Containers (`QF_LICENSE_MODE=cloud_lease`):** When running on stateless/ephemeral cloud GPU rentals (e.g., **AutoDL**, **RunPod**, or **Modal**), set `QF_LICENSE_MODE=cloud_lease` alongside `QUANTFUNC_API_KEY`. The backend issues temporary cloud leases that automatically release seats upon expiration without consuming your permanent device unbind quota.
- **Supported 4-SM Hardware Boundary (`v0.0.31`):** Standard desktop/workstation tiers cover **SM75 (Turing) / SM86 (Ampere) / SM89 (Ada) / SM120 (Blackwell GeForce & Workstation)**. Professional 4-SM cards (`RTX PRO 6000/5000/4500/4000/2000`, `L40S/L40/L20/L4/L2`, `RTX 6000/5880/5000/4500/4000/2000 Ada`, `A40/A10/A10G/A16/A2`, `RTX A / Quadro RTX`) require **Studio** or **Team** (`allow_pro_cards=true`); consumer **Personal** covers GeForce RTX 20/30/40/50 (incl. 4090D/5090D) and entry cloud Tesla T4 (`<= 2` GPUs). Datacenter GPU architectures & large clusters require **Enterprise (Custom)** via `quantfunc@myndeer.net`.

> **Deprecated Environment Variable (`QF_AUTO_UPDATE=0`):** Because automatic startup/background engine pulling has been permanently removed in Plugin `0.0.21`+ / Engine `0.0.27`+, setting `QF_AUTO_UPDATE=0` is no longer necessary and is kept only as a harmless no-op for backward compatibility with older scripts.

---

## Transport Security & Mirror Safety (`qf_engine.py` & `update.py`)

- **HTTPS-Only & Strict SSRF Protection:** All engine metadata and binary downloads enforce HTTPS (`https://`) and reject loopback, RFC1918 private networks, link-local, carrier-grade NAT, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`, `metadata.goog`), IPv4-mapped/6to4/Teredo IPv6 addresses, and credentials-in-URL.
- **`HTTPS_PROXY` Tunnel Safety:** When `HTTPS_PROXY` is configured, the tunnel target host is validated before issuing `CONNECT`, and TLS SNI + certificate verification always bind to the tunnel target hostname.
- **Dual-Stack IPv4 Fallback:** Hosts that resolve to both IPv6 (`AAAA`) and IPv4 (`A`) addresses transparently fall back across validated candidate IPs if IPv6 is unreachable.
- **Intranet / Private Mirrors:** Internal HTTPS mirrors are supported only via explicit `--base-url <https://...> --allow-private-mirror` (or `QF_ALLOW_PRIVATE_MIRROR=1`), which also bypasses ambient `HTTPS_PROXY` to connect directly to the mirror while still blocking cloud metadata endpoints unconditionally.
- **Atomic Integrity, Signed Release Pointer & Authenticode Policy:** All downloaded manifests and binaries are written to private temporary files with `O_NOFOLLOW` / symlink refusal on `bin/`. **Live now (`v0.0.31`)**: verified via a cryptographically signed single-file release pointer verified offline against pinned release public keys, strict anti-downgrade protection, and whole-file SHA-256 verification after strong-ETag HTTP Range resume (206 Partial Content) transfer. **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` / `CryptQueryObject` once enabled in the signed release manifest — zero PowerShell subprocesses and no client update required). See [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md) and [`scripts/verify_integrity.py`](../scripts/verify_integrity.py).

### Network Endpoints & Regional Fallback

- **Primary endpoint (`server_url`):** `https://service.quantfunc.com` (routed through Cloudflare global edge).
- **Optional regional relay (`fallback_endpoints`):** Declared transparently in shipped plaintext `bin/<os>/config.default.json` (`https://service.quantfunc.cn`). It routes to the exact same **AWS US server** with identical TLS certificate pinning and cryptographic signature verification, and is used **only** when Cloudflare is unreachable (e.g., Mainland China / restricted networks). Only strict HTTPS origin-only URLs (no path/query/fragment/userinfo) are accepted.
- **How to disable completely:** Set `"fallback_endpoints": []` in `bin/<os>/config.json` (or remove the entry from `config.default.json`), or set `QF_FALLBACK_ENDPOINTS=""` (also accepts `"[]"` or `"none"`). Saving or clearing your API key in the ComfyUI UI preserves `"fallback_endpoints"` and `"_comment"`.

---

## Chinese Summary / 网络与离线说明（中文）

- **ComfyUI 启动零后台联网**：从 Plugin `0.0.21` / Engine `0.0.27` 起，启动 ComfyUI 导入插件**绝不发起任何网络请求、绝不后台自动拉取引擎或轮询更新**（旧环境变量 `QF_AUTO_UPDATE=0` 仅保留为无副作用兼容项）。
- **本地只读显存查询（`GET /quantfunc/telemetry`）**：仅在本地 ComfyUI 服务暴露只读显存与主机内存状态接口（支持 `device_id`、`format=json|summary`，返回 `Cache-Control: no-store`），**绝不外发任何网络请求**。
- **显式手动更新（`update.py`）**：仅当用户主动执行 `python3 update.py`（Windows 整合包执行 `..\..\..\python_embeded\python.exe update.py`）时，才通过开源可审计的两阶段脚本执行 `git pull --ff-only` 与 HTTPS 引擎下载安装（支持 `--check`、`--dry-run`、`--engine-only`、`--git-only`、`--version`、`--mirror auto|global|cn`、`--source auto|r2|cn`、`--base-url`、`--allow-private-mirror`、`--cuda`、`--sm`、`--force`、`--print-gpu-id`、`--json` 及严格零外网 `QF_ENGINE_OFFLINE_MANIFEST=1`）。引擎二进制统一托管于 **Cloudflare R2（`https://releases.quantfunc.com/engine`）**（零 `api.github.com`、零 `*.r2.dev` 依赖）—— **现已上线（`v0.0.31`）**：离线通过固定发布公钥验签的单文件加密签名发布指针 + 严格防降级 + 强 `ETag` HTTP 字节区间断点续传（206 Partial Content） + 全文件 SHA-256；**Coming soon（下个版本上线）**：由 **Google Cloud 与 SSL.com** 联合签发认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳，签名发布清单开启后客户端自动通过原生 Win32 `WinVerifyTrust` 强制核验，无需升级客户端）。详见 [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md)。
- **单卡官方格式与社区标准 / 严格非商用 4-bit 模型**：包括 `INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4`、稠密 `BF16/FP16`、社区标准 / 既有免费 4-bit（`LTX-2.5`、`Krea-2`）以及 4 大严格非商用上游协议模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` 与 `[klein] 9B`），**全程永久免费（`$0`）、纯离线零校验、无需 API Key、零主机名采集**（仍须遵守各自上游非商/社区协议）。
- **`QuantFunc Pro 4-bit` 与多卡并行推理（`QuantFuncMultiGPUConfig` / `world_size > 1`）**：新机器自带 **7 天免 API Key GPU 硬件绑定免费试用**；正式订阅采用加权 GPU 席位制（`1 席 = 最多 2 张 GPU`，消耗席位 `max(1, ceil(gpu_count / 2))`）：**Personal 个人版** `$12/月`（`$120/年`，1 席，`<= 2` 张消费级 GPU 含 RTX 20/30/40/50 及入门 T4）、**Studio 工作室版** `$69/月`（`$690/年`，6 席，`<= 4` 卡含全部 4-SM 专业工作站卡与最长 30 天锁槽离线运行）、**Team 团队版** `$219/月`（`$2,190/年`，20 席，`<= 8` 卡，含全部专业卡与离线能力）及 **Enterprise 企业定制**，支持通过 [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) 自助解绑设备，推理期零遥测、零后台心跳。
- **匿名设备 ID（零 OS 主机名采集）与无状态云租卡模式（`QF_LICENSE_MODE=cloud_lease`）**：QuantFunc 在所有路径均**绝不采集或上传本机 OS 主机名**；单卡免费模型全程零联网；仅在 `QuantFunc Pro 4-bit` 或多卡并行需联网鉴权/试用/绑机/续签时，使用基于 GPU 硬件派生的匿名 UUID（启动日志打印为 `[QuantFunc] Device ID: <uuid>`），用于与官网账户门户精确对应并自助解绑机器。在 AutoDL / RunPod / Modal 等无状态云容器中，设置 `QF_LICENSE_MODE=cloud_lease` + `QUANTFUNC_API_KEY` 即可使用到期自动释放席位、不耗永久解绑配额的临时云租约。
- **网络端点与区域中继（`fallback_endpoints`）**：主节点 `server_url`（`https://service.quantfunc.com`）走 Cloudflare 全球边缘；随包明文 `bin/<os>/config.default.json` 透明声明可选区域中继 `fallback_endpoints`（`https://service.quantfunc.cn`），回源同一 **AWS 美国服务器** 并执行同等 TLS 证书钉扎与加密签名校验，仅接受严格 HTTPS origin-only URL 且仅在 Cloudflare 不可达时启用。设 `"fallback_endpoints": []` 或 `QF_FALLBACK_ENDPOINTS=""` / `"[]"` / `"none"` 即可彻底关闭；界面保存/清除 API Key 会完整保留该配置。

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
