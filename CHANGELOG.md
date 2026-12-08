# Changelog / 更新日志

All notable changes to `ComfyUI-QuantFunc` are documented in this file.
本文件记录 `ComfyUI-QuantFunc` 的主要版本更新内容。

---

## [0.0.15] - 2026-12-08 (Engine 0.0.25)

### English
- **Node Display Name (`QuantFunc Fast VAE`):** Renamed `QuantFuncH3VAE` display name from `QuantFunc MiniMax-H3 VAE` to **`QuantFunc Fast VAE`** (keeping internal class key `QuantFuncH3VAE` and S&R name unchanged for 100% workflow backward compatibility); updated all 8 MiniMax-H3 video workflow node titles to `QuantFunc Fast VAE (video)` (audio VAE stays `Load VAE (audio)` / `VAELoader`) and refreshed MiniMax-H3-Image workflow notes & docs.
- **ComfyUI Core Note:** Restart ComfyUI after updating the plugin to register `QuantFuncH3VAE` (`QuantFunc Fast VAE`), `QuantFuncH3ImageLoader`, and `QuantFuncMOSSImageLoader`. The new `MiniMax-H3-Image` and `MOSS-Image` example workflows also rely on stock upstream ComfyUI nodes/enums (`MiniMaxH3ImageConditioning`, `TextEncodeMOSSImageEdit`, `CLIPLoader` type `moss_image`) — update ComfyUI core (e.g., `v0.47.0`+) if those appear missing.
- **Backward Compatibility:** Reuses Engine `0.0.25` (ABI `12u`, no re-download needed if already installed); compatible with Plugin `0.0.08`–`0.0.15` & SDK `0.0.08`+.

### 简体中文
- **节点显示名优化（`QuantFunc Fast VAE`）：** 将 `QuantFuncH3VAE` 的 UI 显示名由 `QuantFunc MiniMax-H3 VAE` 调整为 **`QuantFunc Fast VAE`**（保留内部类名与 S&R 名称 `QuantFuncH3VAE`，100% 兼容既有工作流）；同步将全部 8 个 MiniMax-H3 视频工作流的视频 VAE 节点标题更新为 `QuantFunc Fast VAE (video)`（音频 VAE 保持 `Load VAE (audio)` / 原生 `VAELoader`），并更新 MiniMax-H3-Image 工作流说明与文档。
- **ComfyUI 升级提示：** 更新插件后需重启 ComfyUI 以加载新节点（`QuantFuncH3VAE` / `QuantFunc Fast VAE`、`QuantFuncH3ImageLoader`、`QuantFuncMOSSImageLoader`）。新增的 `MiniMax-H3-Image` 与 `MOSS-Image` 工作流同时依赖新版 ComfyUI 官方内置节点/枚举（`MiniMaxH3ImageConditioning`、`TextEncodeMOSSImageEdit`、`CLIPLoader` 的 `moss_image` 类型）；若提示这些节点缺失，请同步更新 ComfyUI 本体（如 `v0.47.0`+）。
- **向后兼容：** 直接复用 Engine `0.0.25`（ABI `12u`，已安装无需重复下载）；持续兼容 Plugin `0.0.08`–`0.0.15` 与 SDK `0.0.08`+。

---

## [0.0.14] - 2026-12-08 (Engine 0.0.25)

### English
- **New Models (100% Offline, Zero API Key):** Native 4-SM support (SM75 / SM86 / SM89 / SM120) for **MOSS-Image** (`INT8 ConvRot` / `A8W4`) and **MiniMax-H3-Image** (`INT8 ConvRot` / `A8W4`) with bundled example workflows (`t2i` & `edit`).
- **Native C++ 4-SM MiniMax-H3 Video & Image VAE (`QuantFunc Fast VAE` / `QuantFuncH3VAE`):** Clean single-dropdown node aligned with official `VAELoader` style, wired into all 10 MiniMax workflows (while audio VAE stays on stock `VAELoader`); verified 4-SM parity (`acceptance_merged_4sm` vs untiled same-arch Python baseline, and `PyTorch` tiled baseline): **24L Sol INT8** (`1.31×–6.24×` faster decode, `52.47–54.83 dB` PSNR vs untiled Python; `3.18×–7.14×`, `53.5–56.7 dB` vs `PyTorch` tiled baseline), **36L Native** (`1.07×–1.33×` faster, `52.72–55.75 dB` PSNR, `1.95×–2.15×` lower peak VRAM via default `16×16` tiling vs untiled Python; `3.19×–6.93×`, `51.1–54.5 dB`, `2.7–3.4×` lower VRAM vs `PyTorch` tiled baseline), and **Image 24L `ViT2D`** (`54.77–71.5 dB` PSNR, `−14.4%` to `−19.0%` peak VRAM vs Python across SM120 `−14.39%`, SM89 `−15.28%`, SM86 `−17.29%`, SM75 `−18.96%`); also supports **36L `PH3-ViT`**; exact `unload -> 0 -> reload` (`max_abs = 0.0`).
- **Universal 6 GB+ VRAM & Zero-OOM Second Run:** `11/11` full models including 20 GB H3 INT8 + `1.87 GiB` LoRA verified zero-OOM at `5.5 GiB` free VRAM (`UserLoRABank` block-streaming offload saves **`4,207 MiB`**, `max_abs = 0.0`); second-run full VRAM reclaim, cooperative cancellation (`0.269 s` cancel latency), `M=220k` 64-bit chunking, and canonical checkpoint header preflight.
- **Lossless Engine Performance Upgrades (`ABI 12u`):** Tensor Core FP16/BF16 FlashAttention-2, lock-free `cublasLtMatmul` (`FAST_ACCUM=0`), native BSHD attention epilogue, generic fused gated MLP (`Glu` & `Situ`), fused UserLoRA, `ActivationArena`, adaptive CAS batching, and zero-sync schedule lookup; Windows RTX 5060 Ti 8 GiB E2E speedups vs `0.0.24`: `h3_fl2va_a8w4_mixed` **−45.3% (`1.83×`)**, `ltx25_int8_convrot` **−17.1% (`1.21×`)**, `h3_fl2va_flex_6step` 640p 124f **−11.7% (`1.13×`)**, `qi21_int8_convrot` **−10.9% (`1.12×`)**.
- **LTX-2.5 & MiniMax-H3 Audio Quality Fixes:** Protected all 4 dense `32×64` LTX-2.5 audio & AV-cross attention slots (`0.89%` FLOPs) in `INT8` under `4-bit / auto` mode (reducing 4s speech audio latent `rel_l2` error by **`−65.6%`** on SM89, **`−30.1%`** on SM120, and **`−28.7%`** on SM75 with `-1.13%..+0.47%` 121f step latency parity; verified clean on all 4 consumer SMs + physical Windows RTX 5060 Ti 8 GiB across `sparse=off` and `sparse=fast`).
- **Backward Compatibility:** Engine `0.0.25` keeps all 25 legacy C-API exports (38 total, ABI `12u`) and stays compatible with Plugin `0.0.08`–`0.0.14` & SDK `0.0.08`+.

### 简体中文
- **新增模型系列（100% 离线、无需 API Key）：** 原生 4 消费级架构（SM75 / SM86 / SM89 / SM120）支持 **MOSS-Image**（`INT8 ConvRot` / `A8W4`）与 **MiniMax-H3-Image**（`INT8 ConvRot` / `A8W4`），配套提供 `t2i` 与 `edit` 示例工作流。
- **原生 C++ 4 架构 MiniMax-H3 视频与图像 VAE（`QuantFunc Fast VAE` / `QuantFuncH3VAE`）：** 对齐官方 `VAELoader` 的简洁单下拉框样式并接入全部 10 个 MiniMax 工作流（音频 VAE 保持原生 `VAELoader`）；4 消费级 SM 实测（对比同架构未分块 Python 基线与 `PyTorch` 分块基线）：**24L Sol INT8**（对比未分块 Python 解码提速 `1.31×–6.24×`、`52.47–54.83 dB` PSNR；对比 `PyTorch` 分块基线 `3.18×–7.14×`、`53.5–56.7 dB`）、**36L Native**（对比未分块 Python 提速 `1.07×–1.33×`、`52.72–55.75 dB` PSNR、默认 `16×16` 分块峰值显存降低 `1.95×–2.15×`；对比 `PyTorch` 分块基线 `3.19×–6.93×`、`51.1–54.5 dB`、显存降低 `2.7–3.4×`）以及 **Image 24L `ViT2D`**（`54.77–71.5 dB` PSNR，峰值显存较 Python 降低 `14.4%–19.0%`：SM120 `−14.39%`、SM89 `−15.28%`、SM86 `−17.29%`、SM75 `−18.96%`）；另支持 **36L `PH3-ViT`**；支持精确 `unload -> 0 -> reload`（`max_abs = 0.0`）。
- **全模型 6 GB+ 低显存与二次运行零 OOM：** `11/11` 全模型（含 20 GB H3 INT8 + `1.87 GiB` LoRA）在 `5.5 GiB` 可用显存下实测零 OOM（`UserLoRABank` 块流式卸载节省 **`4,207 MiB`**，`max_abs = 0.0`）；新增二次运行全量显存回收、协同取消（`0.269 s` 取消延迟）、`M=220k` 64 位分块与规范化 checkpoint header 预检。
- **无损引擎性能优化（`ABI 12u`）：** Tensor Core FP16/BF16 FlashAttention-2、无锁 `cublasLtMatmul`（`FAST_ACCUM=0`）、原生 BSHD 注意力尾声融合、通用融合门控 MLP（`Glu` & `Situ`）、融合 UserLoRA、`ActivationArena`、自适应 CAS 批处理与零同步调度表查找；Windows RTX 5060 Ti 8 GiB 实测较 `0.0.24` 端到端提速：`h3_fl2va_a8w4_mixed` **−45.3%（`1.83×`）**、`ltx25_int8_convrot` **−17.1%（`1.21×`）**、`h3_fl2va_flex_6step` 640p 124 帧 **−11.7%（`1.13×`）**、`qi21_int8_convrot` **−10.9%（`1.12×`）**。
- **LTX-2.5 与 MiniMax-H3 音频质量修复：** 在 `4-bit / auto` 模式下保护全部 4 个稠密 `32×64` LTX-2.5 音频与音视频交叉注意力槽位（仅占 `0.89%` FLOPs）以 `INT8` 执行，将 4 秒人声音频潜变量 `rel_l2` 误差在 SM89 上降低 **`−65.6%`**、SM120 上降低 **`−30.1%`**、SM75 上降低 **`−28.7%`**，121 帧单步延迟持平（`-1.13%..+0.47%`）；已在全部 4 代消费级 SM 与物理机 Windows RTX 5060 Ti 8 GiB（`sparse=off` 与 `sparse=fast`）验证通过。
- **向后兼容：** Engine `0.0.25` 保留全部 25 个传统 C-API 导出符号（共 38 个，ABI `12u`），持续兼容 Plugin `0.0.08`–`0.0.14` 与 SDK `0.0.08`+。

---

## [0.0.13] - 2026-12-06 (Engine 0.0.24)

### English
- Native 4-SM support for official ComfyUI `INT8 ConvRot`, `A8W4` (Mixed & Asymmetric), and SM120 `NVFP4` across **MiniMax-H3**, **LTX-2.5**, **Krea-2**, and **Qwen-Image-2.1** (`1.09×–4.26×` E2E, up to `−11.0 GiB` VRAM, 17/17 GEMM, 48/48 attention), 100% offline with zero API key; verified 6 GB+ low-VRAM streaming (`2.19–3.61 GiB` across Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV); backward compatible with Plugin `0.0.08`–`0.0.12` & SDK `0.0.08`.

### 简体中文
- 四代 GPU 原生支持 ComfyUI 官方 `INT8 ConvRot`、`A8W4`（混合与非对称）与 SM120 `NVFP4`，覆盖 4 大模型系列（端到端 `1.09×–4.26×`、最高省 `11.0 GiB` 显存、17/17 GEMM、48/48 注意力），全程 100% 离线、无需 API Key；通过 6 GB+ 低显存流式实测（`2.19–3.61 GiB` 覆盖 Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV）；向后兼容 Plugin `0.0.08`–`0.0.12` 与 SDK `0.0.08`。

---

## [0.0.12] - 2026-12-05 (Engine 0.0.23)

### English
- Integrated native `QuantFuncH3LatentUpscale` (`LBH 2D v1` pure-latent upscaler + `two_stage_sharp`), transparent post-decode clarity restoration, and FP32 TimeEmbedder island.

### 简体中文
- 内置 `QuantFuncH3LatentUpscale` 纯潜空间神经超分（`LBH 2D v1` + `two_stage_sharp`）、解码后自动清晰度增强与 FP32 TimeEmbedder 精度岛。

---

## [0.0.11] - 2026-12-04

### English
- Added `QuantFuncVideoResolution` & `QuantFuncH3FlexScheduler` across all video workflows.

### 简体中文
- 全部视频工作流接入 `QuantFuncVideoResolution` 与 `QuantFuncH3FlexScheduler`。

---

## [0.0.10] - 2026-12-03

### English
- Unified `sparse_attn` presets (`off` / `quality` / `balanced` / `fast`) across SM75–SM120.

### 简体中文
- 全平台统一 `sparse_attn` 档位（`off` / `quality` / `balanced` / `fast`）。
