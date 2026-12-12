# Network, Offline Policy & Privacy (`ComfyUI-QuantFunc`)

QuantFunc is designed to run **offline-first with zero background auto-pull and zero telemetry**. This document specifies every condition under which the plugin, updater CLI, or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Behavior |
|---|---:|---:|---|
| **ComfyUI Startup / Plugin Import** | **Never (0 requests)** | **No** | Zero background threads, zero `version.json` polling, zero engine auto-downloads on startup. Uses locally installed engine or fails closed with instructions to run `python update.py --engine-only`. |
| **Manual Install / Update (`update.py`)** *(Auditable Python CLI)* | **Explicit CLI only** | **No** | Runs only when explicitly invoked by the user (`python update.py`). Performs `git pull --ff-only` (Phase 1) and downloads SHA-256-verified engine artifacts over HTTPS from ModelScope/GitHub or an explicit `--base-url` (Phase 2). Supports `--check`, `--dry-run`, `--engine-only`, `--git-only`, `--source`, `--base-url`, `--allow-private-mirror`, `--cuda`, `--sm`, `--force`, and `--json`. |
| **Official / Standard Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`) | **Never (100% Offline)** | **No** | Runs completely offline from first load through inference — zero network requests, zero metadata downloads. |
| **QuantFunc INT4 Models** *(First Load Only)* | **One-time on first load** | Optional / Configured | Downloads and locally caches the model's required metadata once on first load. |
| **QuantFunc INT4 Models** *(Subsequent Loads & Inference)* | **Never (100% Offline)** | **No** | Loads directly from the local metadata cache and runs 100% offline — zero background heartbeats or periodic re-checks. |

> **Deprecated Environment Variable (`QF_AUTO_UPDATE=0`):** Because automatic startup/background engine pulling has been permanently removed in Plugin `0.0.21` / Engine `0.0.27`, setting `QF_AUTO_UPDATE=0` is no longer necessary and is kept only as a harmless no-op for backward compatibility with older scripts.

---

## Transport Security & Mirror Safety (`qf_engine.py` & `update.py`)

- **HTTPS-Only & Strict SSRF Protection:** All engine metadata and binary downloads enforce HTTPS (`https://`) and reject loopback, RFC1918 private networks, link-local, carrier-grade NAT, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`, `metadata.goog`), IPv4-mapped/6to4/Teredo IPv6 addresses, and credentials-in-URL.
- **`HTTPS_PROXY` Tunnel Safety:** When `HTTPS_PROXY` is configured, the tunnel target host is validated before issuing `CONNECT`, and TLS SNI + certificate verification always bind to the tunnel target hostname.
- **Dual-Stack IPv4 Fallback:** Hosts that resolve to both IPv6 (`AAAA`) and IPv4 (`A`) addresses transparently fall back across validated candidate IPs if IPv6 is unreachable.
- **Intranet / Private Mirrors:** Internal HTTPS mirrors are supported only via explicit `--base-url <https://...> --allow-private-mirror` (or `QF_ALLOW_PRIVATE_MIRROR=1`), which also bypasses ambient `HTTPS_PROXY` to connect directly to the mirror while still blocking cloud metadata endpoints unconditionally.
- **Atomic Integrity Verification:** All downloaded manifests, checksums, and binaries are written to temporary files with `O_NOFOLLOW` / symlink refusal on `bin/` and atomically replaced only after SHA-256 verification against `verify.json`.

---

## Chinese Summary / 网络与离线说明（中文）

- **ComfyUI 启动零后台联网**：从 Plugin `0.0.21` / Engine `0.0.27` 起，启动 ComfyUI 导入插件**绝不发起任何网络请求、绝不后台自动拉取引擎或轮询 `version.json`**（旧环境变量 `QF_AUTO_UPDATE=0` 仅保留为无副作用兼容项）。
- **显式手动更新（`update.py`）**：仅当用户主动执行 `python3 update.py`（Windows 整合包执行 `..\..\..\python_embeded\python.exe update.py`）时，才通过开源可审计的两阶段脚本执行 `git pull --ff-only` 与 HTTPS + SHA-256 校验引擎安装；支持 `--check`、`--dry-run`、`--engine-only`、`--git-only`、`--source`、`--base-url`、`--allow-private-mirror`、`--cuda`、`--sm`、`--force`、`--json`。
- **官方及通用格式模型（`INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4` 等）**：**模型加载与推理全程 100% 离线运行**，无需联网、无需 API Key、无任何运行期网络请求。
- **QuantFunc 自研 INT4 系列模型**：**仅在首次加载时**通过 HTTPS 一次性下载并本地缓存模型所需的 `metadata`；缓存完成后，后续加载与推理均**全程离线运行**，无后台心跳、无周期性联网校验。

---

## What Is Never Sent

QuantFunc **never** transmits, logs remotely, or collects:
- Your prompts, negative prompts, seeds, or workflow graphs
- Input or generated images, videos, audio, or LoRA weights
- Local file paths, model filenames outside first-load INT4 metadata lookup, or usage telemetry

---

## Full Air-Gapped / Offline Deployment (3 Ways)

1. **Pre-staged Engine Folder (Recommended):** Run `python3 update.py --engine-only --cuda 13 --sm 120` (matching your target machine's CUDA major and SM) on a connected host and copy `ComfyUI-QuantFunc/bin/<linux|windows>/` onto the air-gapped machine.
2. **Explicit Local Binary (`QF_NATIVE_SO_PATH`):** Set `QF_NATIVE_SO_PATH` to the absolute path of `libquantfunc.so` (Linux) or `quantfunc.dll` (Windows) alongside `libquantfunc_kernels.{so,dll}` to bypass `bin/` discovery completely.
3. **Internal HTTPS Mirror:** Host the release tree on an internal HTTPS server and run `python3 update.py --engine-only --base-url https://mirror.corp.example/quantfunc --allow-private-mirror`.
