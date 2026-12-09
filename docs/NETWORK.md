# Network, Offline Policy & Privacy (`ComfyUI-QuantFunc`)

QuantFunc is designed to run **offline-first with zero telemetry**. This document specifies every condition under which the plugin or native engine accesses the network.

---

## Summary Matrix

| Model / Operation | Network Required? | API Key Required? | Behavior |
|---|---:|---:|---|
| **Official / Standard Models** (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`) | **Never (100% Offline)** | **No** | Runs completely offline from first load through inference — zero network requests, zero metadata downloads. |
| **QuantFunc INT4 Models** *(First Load Only)* | **One-time on first load** | Optional / Configured | Downloads and locally caches the model's required metadata once on first load. |
| **QuantFunc INT4 Models** *(Subsequent Loads & Inference)* | **Never (100% Offline)** | **No** | Loads directly from the local metadata cache and runs 100% offline — zero background heartbeats or periodic re-checks. |
| **Native Engine Auto-Install / Startup Update Check** *(Auditable Python)* | Startup background check *(falls back offline if already installed)* | **No** | On ComfyUI startup, fetches public static `version.json` (and SHA-256-verified engine binaries when installing/updating); sends no API key or user data. If offline and an engine is already installed locally, falls back silently to `offline` mode without blocking startup or inference. Disabled completely via `QF_AUTO_UPDATE=0` or `QF_NATIVE_SO_PATH`. |

---

## Chinese Summary / 网络与离线说明（中文）

- **官方及通用格式模型（`INT8 ConvRot`、`A8W4 ConvRot`、`SM120 NVFP4` 等）**：**模型加载与推理全程 100% 离线运行**，无需联网、无需 API Key、无任何运行期网络请求。
- **QuantFunc 自研 INT4 系列模型**：**仅在首次加载时**通过 HTTPS 一次性下载并本地缓存模型所需的 `metadata`；缓存完成后，后续加载与推理均**全程离线运行**，无后台心跳、无周期性联网校验。
- **插件启动时的引擎自动安装 / 更新检查**：ComfyUI 启动导入插件时，开源可审计的 Python 模块会在后台非阻塞地拉取公开静态 `version.json`（不发送 API Key 或任何用户数据）以自动安装或校验 SHA-256 更新本地引擎库：
  - **断网自动回退**：若本地已装好引擎，断网环境会自动捕获网络异常并切入 `offline` 状态继续使用本地引擎，**不会阻断启动或推理**；
  - **纯内网 / 气隙彻底静默**：设置环境变量 `QF_AUTO_UPDATE=0`（复用本地已安装引擎）或设置 `QF_NATIVE_SO_PATH` 指向本地引擎库，即可**连启动时的 `version.json` 检查也 100% 关闭**（Python SDK 用户亦可传入 `auto_install=False`）。

---

## What Is Never Sent

QuantFunc **never** transmits, logs remotely, or collects:
- Your prompts, negative prompts, seeds, or workflow graphs
- Input or generated images, videos, audio, or LoRA weights
- Local file paths, model filenames outside first-load INT4 metadata lookup, or usage telemetry

---

## Full Air-Gapped / Offline Deployment

1. Ensure the verified native engine binaries (`libquantfunc.so` + `libquantfunc_kernels.so` on Linux, or `quantfunc.dll` + `libquantfunc_kernels.dll` on Windows) are already installed locally (or staged in a local folder).
2. To disable even the non-blocking startup `version.json` check completely, either:
   - Set `QF_AUTO_UPDATE=0` (uses the already-installed local engine with zero network requests), **or**
   - Set `QF_NATIVE_SO_PATH` to the absolute path of `libquantfunc.so` / `quantfunc.dll` (and `auto_install=False` in the Python SDK).
3. Official `INT8 ConvRot`, `A8W4 ConvRot`, and `SM120 NVFP4` checkpoints run immediately with zero network access and **no API key**; QuantFunc INT4 checkpoints run 100% offline once their one-time first-load metadata cache is populated.
