<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  <strong>最快的 ComfyUI 扩散模型推理引擎 —— 最高 14.5× 加速，6 GB 以上显存即可运行，零 Python 模型依赖</strong>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">官网</a> &nbsp;|&nbsp;
  📘 <a href="https://www.quantfunc.com/docs/comfyui">文档</a> &nbsp;|&nbsp;
  🐍 <a href="https://www.quantfunc.com/docs/python-sdk">Python SDK</a> &nbsp;|&nbsp;
  📊 <a href="https://www.quantfunc.com/methodology">评测方法</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">微信群</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#quantfunc-int4-v3">INT4 v3</a> &nbsp;·&nbsp;
  <a href="#安装与更新">安装与更新</a> &nbsp;·&nbsp;
  <a href="#支持的模型与核心能力">支持模型 (18 系列 / 40 款)</a> &nbsp;·&nbsp;
  <a href="#性能基准测试">性能基准</a> &nbsp;·&nbsp;
  <a href="#画质与音视频实测">画质实测</a> &nbsp;·&nbsp;
  <a href="#支持的格式与模型">支持格式</a> &nbsp;·&nbsp;
  <a href="#minimax-h3-工作流">工作流</a> &nbsp;·&nbsp;
  <a href="#网络离线模式与用户条款">离线与条款</a>
</p>

---

# ComfyUI-QuantFunc

## 核心亮点

原生 C++/CUDA ComfyUI 扩散推理引擎 —— **零 Python 模型依赖**，覆盖 **SM75 / SM86 / SM89 / SM120**（Linux & Windows，CUDA 12/13），单加载器覆盖 **18 大系列 / 架构、共 40 款细分模型**（**13 大扩散生成系列 · 27 款模型** + **5 大原生视频超分/4K 架构 · 13 款模型**），配套全 **13/13 原生 FastVAE**、**12 款具名 FastCLIP 文本编码器（7 大原生架构）**与 **44 份即拖即跑工作流**。

| 模块 | 核心实测数据 | 关键亮点 |
|---|---|---|
| **`QuantFunc INT4 v3`** *（新一代算法与内核）* | **`1.41×–2.12×`** DiT 分块 vs `INT8` · **`1,007.5 TFLOPS`** GEMM（`36/36`）· **`1,065 TFLOPS`** 注意力（`48/48`） | 单份统一 4-SM 权重；持平/反超 SM120 `NVFP4`；**旧版 `INT4 v2` 已淘汰** |
| **18 大系列 / 40 款模型（端到端）** *（27 扩散 + 13 超分/4K）* | 最高 **`14.5×`**（`SM75`）/ **`23.46×`**（`Klein 9B`）· 官方 `INT8`/`A8W4`/`NVFP4` **`1.09×–4.26×`** | 33B MiniMax-H3 仅 **`13.8–14.6 GiB`**；最高省 **`13.5 GiB`**；**`6 GB+`** 零 OOM |
| **12 款 FastCLIP 与 13/13 FastVAE（`0.0.28`）** | **`1.87×–29.41×`** FastCLIP（`7` 大原生架构，4-SM）· **`13/13`** FastVAE（`LTX-2.5` 3-VAE SM86 `1.26×–1.43×`） | `Gemma3-12B` T4 **`881 ms`** 零 OOM；6 GB 流式仅 **`1.11–1.39 GiB`** |
| **5 大超分 / 4K（13 款）与多卡** | **`1.32×–7.98×`** 超分/4K（`Open-H3 4K` / `PS-SR` / `SeedVR2` / `RelayVSR` / `FlashVSR`）· **`1.85×`**（`2× L40S`） | `6 GB+` 零 OOM 流式 + Face Refine v2 + 4-SM `LatentResizer3D` |
| **离线优先与 R2 签名分发** | **`0`** 启动联网 · **`$0`** 单卡官方格式永久免费离线 | 签名 `releases.quantfunc.com` 清单 + SHA-256 *（Google Cloud & SSL.com Windows Authenticode：Coming soon）*；Pro 4-bit 与多卡享 **7 天免 Key 试用** |

<a id="quantfunc-int4-v3"></a>

### `QuantFunc INT4 v3` — 新一代 INT4 量化算法与原生 CUDA 内核性能突破

- **纯 INT4 性能突破（`QuantFunc INT4 v3`）：** 单份统一 4-SM 权重（`SM75` / `SM86` / `SM89` / `SM120`）彻底消除旧代额外辅助分支开销 —— 4-bit DiT 分块较 `INT8 ConvRot` 提速 **`1.41×–2.12×`**，GEMM 达 **`1,007.5 TFLOPS`**（`36/36`），量化注意力达 **`1,065 TFLOPS`**（`48/48`，较 ComfyUI `INT8` 快 **`1.75×`** / 较 SDPA 快 **`5.33×`**），保持近无损 `INT8 ConvRot` 级音画质。
- **旧版 `QuantFunc INT4 v2` 淘汰说明：** 早期第一代 **`QuantFunc INT4 v2`** 系列权重已**进入淘汰阶段，后续版本不再提供支持**；所有新发布及后续 4-bit 权重均统一升级至 **`QuantFunc INT4 v3`**。
- **参数切换零重载：** 切换 `quality_enhance`、注意力、缓存或 LoRA 均原地复用权重（仅更换底模或切换 `pinned_memory` 时重载）。

---

<a id="快速开始"></a>

## 安装与更新

> **零后台自动下载：** ComfyUI 启动绝不自动联网或下载二进制文件。Engine `0.0.29` 仅在你显式运行更新脚本时从 **Cloudflare R2（`https://releases.quantfunc.com/engine`）** 拉取，并通过离线签名清单与全文件 SHA-256 校验。

### 首次安装

1. 克隆到 `ComfyUI/custom_nodes`：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   cd ComfyUI-QuantFunc
   ```
2. 一键安装经签名与 SHA-256 校验的原生引擎（`0.0.29`，自动匹配显卡架构与 CUDA 12/13）：
   ```bash
   # Linux / 标准 Python 环境
   python3 update.py --engine-only

   # 国内镜像优先（当签名清单启用国内镜像时直切国内源，否则自动使用 R2）
   python3 update.py --engine-only --mirror cn

   # Windows ComfyUI 整合包（在 ComfyUI\custom_nodes\ComfyUI-QuantFunc 目录内运行）
   ..\..\..\python_embeded\python.exe update.py --engine-only
   ```
3. 重启 ComfyUI —— 启动日志会打印本机匿名设备 ID（`[QuantFunc] Device ID: <uuid>`，与 [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) 对应，零主机名展示）。将模型放入 `ComfyUI/models/diffusion_models/` 并导入 **44 份 [示例工作流](example_workflows/)** 之一（带参考图工作流请将 [内置参考图](example_workflows/assets/README.md) 放入 `ComfyUI/input`）。

### 一键更新与版本回退

```bash
# Linux / 标准 Python —— 同时更新插件代码（git pull --ff-only）与原生引擎
python3 update.py

# Windows ComfyUI 整合包
..\..\..\python_embeded\python.exe update.py

# 常用参数：只读检查 / 预演 / 仅更新引擎 / 国内镜像 / 签名版本回退
python3 update.py --check
python3 update.py --dry-run
python3 update.py --engine-only --mirror cn
python3 update.py --engine-only --version 0.0.28
```

- **AI Agent Skills（一键自动安装与安全更新）：** 直接让 Claude Code / Codex / Cursor 读取执行 [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md)（自动安装 + 官方 CUDA 12/13 依赖校验 + 临时端口启动验收）或 [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)（安全更新 + 验签回退）。
- **环境要求与完整文档：** **6 GB 以上显存** NVIDIA GPU（SM75 / SM86 / SM89 / SM120）、Linux 或 Windows、CUDA 12/13（无需 `cuDNN 9.x`）。详见 [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md)（官方 CUDA 12/13 依赖、自定义镜像源、离线部署）及 [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)。

---

## 支持的模型与核心能力

### 1. 全 13 大原生扩散生成系列

全部 **13 大原生扩散系列** 均配备专属加载器（`QuantFunc*Loader`）、自动 safetensors 核验、`QuantFuncFastVAE`（`13/13`）、`QuantFuncFastCLIP`（覆盖 7 大原生加速文本编码器架构并自动回退未加速格式）与即拖即跑工作流（[`example_workflows/`](example_workflows/)）：

| 模型系列 | 关键变体与任务 | ComfyUI 加载器节点 | 高速 VAE 与高速文本编码器 |
|---|---|---|---|
| **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** / **`Dev` (32B)** — 文生图 + 多图参考编辑 + `refs_speedup` | `QuantFuncFlux2Loader` | `QuantFuncFastVAE`（`flux2-vae`）· `QuantFuncFastCLIP`（`Qwen3-4B/8B`、`Mistral-Small-3.1-24B`） |
| **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — 文生图 + 多图参考编辑 + `refs_speedup` | `QuantFuncFlux3Loader` | `QuantFuncFastVAE`（`flux2-vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-4B`） |
| **MiniMax-H3** *(33B AV)* | **`Ref2VA`** 与 **`FL2VA`**（4 步 / 6 步 Flex、渐进无重启双采、多卡并行） | `QuantFuncH3Loader` | `QuantFuncFastVAE`（`minimax_h3_video_vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-32B`） |
| **MiniMax-H3-Image** | 文生图与多图参考编辑（`refs_speedup`） | `QuantFuncH3ImageLoader` | `QuantFuncFastVAE`（`minimax_h3_image_vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-4B`） |
| **MOSS-Image** | **`T2I`** / **`Edit`**（4 步 / 20 步、Control 适配器、`refs_speedup`） | `QuantFuncMOSSImageLoader` | `QuantFuncFastVAE`（`flux2-vae`）· `QuantFuncFastCLIP`（`Qwen3.5-9B`，Phase 1 自动透明回退 ComfyUI 原生加载） |
| **LTX-2.5** *(22B AV)* | 音视频联合生成 + 96 层量化 Connectors、多卡并行 | `QuantFuncLTXLoader` | `QuantFuncFastVAE`（**完整 3-VAE**：Video NA + Video Conv + 48 kHz Audio VAE & HiFi-GAN BWE）· `QuantFuncFastCLIP`（`Gemma-3-12B` / `Gemma-4-12B`） |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` 文生图、`Edit 2509` / **`2511`**、Layered（`refs_speedup`） | `QuantFuncQwenImageLoader` | `QuantFuncFastVAE`（`qwen_image_vae`）· `QuantFuncFastCLIP`（`Qwen2.5-VL-7B`） |
| **Qwen-Image-2.1** | 文生图、RGBA 透明通道、单图与多图编辑（`refs_speedup`） | `QuantFuncQwenImage21Loader` | `QuantFuncFastVAE`（`qwen_image_2.1_vae` · RGBA）· `QuantFuncFastCLIP`（`Qwen3-VL-8B`） |
| **Krea-2** | **`Turbo`** / **`Base`** 文生图（单采 / 两阶段） | `QuantFuncKrea2Loader` | `QuantFuncFastVAE`（`qwen_image_vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-4B`） |
| **Wan 2.2** *(14B 双专家)* | **`A14B` 高/低噪双专家**（零停顿无缝切换、T2V/I2V、多卡并行）与 **`TI2V-5B`** *（仅支持 Wan 2.2）* | `QuantFuncWan22Loader` | `QuantFuncFastVAE`（`wan_2.1_vae` / `wan2.2_vae`）· `QuantFuncFastCLIP`（`UMT5-XXL`） |
| **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** 多图编辑（`refs_speedup`） | `QuantFuncZImageLoader` | `QuantFuncFastVAE`（`ae.safetensors`）· `QuantFuncFastCLIP`（`Qwen3-4B`） |
| **Ideogram 4.6 dev** | 12 步免 CFG 文生图 + 多图编辑 + `QuantFuncIdeogram46Scheduler`（`refs_speedup`） | `QuantFuncIdeogram46Loader` | `QuantFuncFastVAE`（`flux2-vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-8B`） |
| **FIBO 2.0** | **`dev`**（50 步文生图 + `text_render`）与 **`edit-turbo`**（4 步，`refs_speedup`） | `QuantFuncFibo2Loader` | `QuantFuncFastVAE`（`flux2-vae`）· `QuantFuncFastCLIP`（`Qwen3-VL-4B`） |

### 2. 全 5 大视频超分与 4K 放大模型（Engine 0.0.28 新增）

全系原生覆盖 **SM75 / SM86 / SM89 / SM120**，支持 **`6 GB+`** 零 OOM 流式运行、模块化多卡并行（`QuantFuncMultiGPUConfig`）与无损 RGBA / 音轨透传 *（完整 4-SM 实测提速、PSNR/SSIM 与 6 GB 峰值见 [性能基准 §6](#engine-0028-benchmarks)）*：

| 视频超分 / 4K 放大模型 | 支持模式与变体 | ComfyUI 节点与工作流 |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **原生 `4K`**（`3840×2160`）分块重绘 + 4-SM **`LatentResizer3D`** | `QuantFuncOpenH3Regenerate` · [2K-IC](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [原生 4K](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json) |
| **`PS-SR`** | **`fast`**（1 步极速）/ **`quality`**（4 步 Base+Draft 精修）双模式视频超分 | `QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale` · [PSSR 视频超分](example_workflows/QuantFunc-PSSR-VideoUpscale.json) |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** 一步视频与图像扩散超分 | `QuantFuncSeedVR2*` · [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) |
| **`RelayVSR`** | **`x2`** / **`x4`** 稀疏关键帧高清视频超分 | `QuantFuncRelayVSR*` · [RelayVSR 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + 原生 **`TCDecoder`** | `QuantFuncFlashVSR*` · [FlashVSR 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) |

### 3. 通用核心加速模块（Engine 0.0.28 全面升级）

| 模块 | 覆盖范围与关键能力 | 核心实测数据 *（详见 [§6](#engine-0028-benchmarks)）* |
|---|---|---|
| **`QuantFuncFastCLIP`** | **7 大原生架构**（`Qwen3`/`Qwen3-VL`、`Qwen2.5-VL`、`Mistral`、`Llama`、`Gemma-3/4`、`UMT5-XXL`；其余自动回退）、`INT8`/`A8W4`/`NVFP4`、稀疏注意力、`scripts/qf_clip_convert.py` | 四代卡 **`1.87×–29.41×`**；`Gemma3-12B` T4 **`881 ms`** 零 OOM；6 GB 流式 **`1.11–1.39 GiB`** |
| **`QuantFuncFastVAE`** | 单 `vae_name` 选择框全覆盖 **13/13** 系列，含 **LTX-2.5 完整 3-VAE**（Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE）、分块解码与 `parallel_config` | LTX-2.5 3-VAE SM86 实测 **`1.26×–1.43×`**（`<= 5,632 MiB`）；SM75/89/120 合并实测待补齐 |
| **Face Refine v2** | `QuantFuncFaceDetect` + `QuantFuncRegionRefine`：多人物 1:1 参考图锁脸、远景小脸自适应精细修复、RePaint 融边、多卡调度 | `2× L40S` **`1.15×`**（`99.0 dB`）；单卡零退化（默认静音 `mode: 2` 零开销） |
| **多卡并行与 `LatentResizer3D`** | 纯连线 `QuantFuncMultiGPUConfig`（`auto`/`ulysses_sp`/`cfg_parallel`/`stage_split`）+ 4-SM 原生 3D 潜空间放大（`1.5×`/`2.0×`） | 消费级多卡最高 **`1.6–1.8×`**（`2× L40S` H3 FL2VA **`1.85×`**、PS-SR **`1.27×`**） |

---

## 性能基准测试

### 1. 全 13 大模型系列 × 四代 GPU（SM75/SM86/SM89/SM120）端到端实测对比 Stock ComfyUI（Engine 0.0.28 + QuantFuncFastVAE）

> **版本提示：** 下表已发布的 4 款 4-bit 端到端数据为早期 **QuantFunc INT4 v2** 系列基准；老版 v2 后续不再支持，请重点留意下方 [**QuantFunc INT4 v3 对比实测表**](#quantfunc-int4-v3-comparison) 与后续 v3 权重发布！

> **核心结论 —— 全 13 大模型系列 × 四代 GPU 实测总览（共 14 项，Engine 0.0.28 + QuantFuncFastVAE）：**
> - **4 款已发布旧版 `QuantFunc INT4 v2` 系列（4 项）**（**MiniMax-H3 FL2VA**、**LTX-2.5**、**Qwen-Image-2.1**、**Krea-2 Turbo**）结合 **`QuantFuncFastVAE`** 在已实测平台上全线胜出 Stock ComfyUI：SM120 / SM89 / SM86 端到端提速 **`1.26×–1.81×`**，**SM75 T4 (16 GB)** 提速高达 **`5.20×`**（MiniMax-H3 `55.09 s` vs `286.30 s`），端到端显存最高直降 **`6.9 GiB`**（LTX-2.5 沿用已验证 v0.0.26 四平台 DiT 实测，峰值显存直降 **`13.5 GiB`**）。
> - **其余 9 大系列 / 10 项（新增与非 INT4 系列）**（*适用模型 `QuantFunc INT4 v3`：敬请期待；`FLUX.2 Klein 9B`、`FIBO 2.0` 与 `Ideogram 4.6 dev`：`免费 ($0 非商)`*）：**已完成实测的 9 项中有 8 项**（`MOSS-Image`、`FLUX.2 Klein 4B`、**`FLUX.2 Klein 9B` 最高 `23.46×`**、`FLUX.3`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)`、`Wan 2.2`、`Z-Image`、`FIBO 2.0`）基于原生量化核函数 + `QuantFuncFastVAE` + `refs_speedup` 在四代显卡全线提速 —— SM120 / SM89 / SM86 提速 **`1.10×–23.46×`**，**SM75 T4 (16 GB)** 提速高达 **`1.76×–11.30×`**，将原生 ComfyUI 在 T4 上因 CPU 卸载导致的极慢耗时（`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`、`Wan 2.2` `407.30 s`）变为流畅 GPU 执行（`96.78 s`、`14.68 s`、`230.42 s`）；**`MiniMax-H3-Image`** 实测为 **`1.49×`**（SM120）/ **`1.36×`**（SM89）/ **`0.80×`**（SM86，`4.89 s` vs `3.93 s`）/ **`0.99×`**（SM75，`19.47 s` vs `19.33 s`）；**`Ideogram 4.6 dev`**（第 10 项）四平台端到端耗时待最终实测补齐。

同口径暖启动端到端耗时（**DiT + VAE 解码**，QuantFunc 对比 Stock ComfyUI）与峰值显存（**SM120 RTX PRO 6000 / SM89 L40S / SM86 A10G / SM75 T4 16 GB**）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="165">模型系列</th>
      <th align="center" width="115"><code>QF INT4</code></th>
      <th align="center" width="100">高速 VAE</th>
      <th align="right" width="155">SM120 · RTX PRO 6000</th>
      <th align="right" width="155">SM89 · L40S</th>
      <th align="right" width="155">SM86 · A10G</th>
      <th align="right" width="165">SM75 · T4 (16 GB)³</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73 帧 · 4 步 v2)</i></td>
      <td align="center"><b>✅ 已发布 (v3 已上线；本行 = v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)¹</b><br><i>(768×512×49 帧 · 4 步)</i></td>
      <td align="center"><b>✅ 已发布 (v2)</b></td>
      <td align="center"><code>FastVAE</code> *(音视频)*</td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(vs 1.18 s · 16.6 G)¹</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.44\textsf{ s} \cdot 1.78\times}}$<br><i>(vs 2.56 s · INT8)¹</i></td>
      <td align="right"><b>4.71 s</b><br><i>(3.5 G 流式)¹</i></td>
      <td align="right"><b>13.30 s</b><br><i>(3.6 G 流式)¹</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6 步)</i></td>
      <td align="center"><b>✅ 已发布 (v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8 步)</i></td>
      <td align="center"><b>✅ 已发布 (v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6 步 INT8)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20 步 INT8)</i></td>
      <td align="center"><b>✅ 已发布 (v3；本行 = INT8)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right"><b>48.89 s · 1.76×</b><br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.49 s · 1.96×</b><br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right"><b>0.76 s · 1.94×</b><br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right"><b>2.43 s · 1.88×</b><br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right"><b>6.58 s · 2.58×</b><br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4 步 · <code>refs_on</code> · FastVAE · 仅限非商用)</i></td>
      <td align="center"><i>免费 v3 (<code>$0</code>)</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s [原生回退] · 16.51 峰值 / 10.04 GiB 增量 vs 原生 10.83 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 峰值 / 10.02 GiB 增量 vs 原生 10.57 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 峰值 / 10.04 GiB 增量 vs 原生 10.20 GiB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 峰值 / 8.79 GiB 增量 vs 原生 10.59 GiB)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.56 s · 1.51×</b><br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right"><b>0.86 s · 1.54×</b><br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right"><b>2.80 s · 1.55×</b><br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right"><b>7.88 s · 2.27×</b><br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B 双专家)</b><br><i>(双主干零停顿切换)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>15.24 s · 1.58×</b><br><i>(vs 24.03 s · 23.0 G)</i></td>
      <td align="right"><b>27.22 s · 1.58×</b><br><i>(vs 43.06 s · 22.8 G)</i></td>
      <td align="right"><b>84.28 s · 1.41×</b><br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right"><b>230.42 s · 1.77×</b><br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.98 s · 1.85×</b><br><i>(vs 1.81 s · 10.1 G)</i></td>
      <td align="right"><b>1.54 s · 1.84×</b><br><i>(vs 2.83 s · 9.9 G)</i></td>
      <td align="right"><b>5.10 s · 1.74×</b><br><i>(vs 8.85 s · 9.7 G)</i></td>
      <td align="right"><b>15.63 s · 2.24×</b><br><i>(vs 34.95 s · 10.3 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (dev/turbo)</b><br><i>(A8W4 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>免费 v3 (<code>$0</code> 非商)</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.99 s · 1.83×</b><br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right"><b>1.66 s · 1.88×</b><br><i>(vs 3.13 s · 10.3 G)</i></td>
      <td align="right"><b>5.23 s · 1.80×</b><br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev²</b><br><i>(12 步免 CFG)</i></td>
      <td align="center"><i>仅支持自备官方权重（非商协议）</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
    </tr>
  </tbody>
</table>

- *¹ **LTX-2.5 (22B AV)** 现已原生接入 `QuantFuncFastVAE`（完整加速 Video NA、Video Conv 与 48 kHz Audio VAE & HiFi-GAN BWE 及分块解码），`QuantFunc-LTX25-t2v.json` 已切换 `QuantFuncFastVAE`；上表保留经核验的 v0.0.26 四平台真机 DiT 实测数据（SM120 `QF INT4` `0.83 s` vs Stock `INT8` `1.18 s`、省 `13.5 G`；SM89 `QF INT8` `1.44 s` vs `2.56 s`；SM86 A10 与 SM75 T4 6 GB+ `pinned_memory` 流式 `4.71 s` 与 `13.30 s`，峰值仅 `3.49–3.61 G`），全 3 套 VAE 端到端合并实测：待最终实测补齐。*
- *² **Ideogram 4.6 dev** 官方权重受 Ideogram 4.6 非商业许可协议（`Ideogram 4.6 Non-Commercial License`）约束（**仅支持自备官方权重** —— 本插件仅提供本地加载与加速代码，不分发商业化 Ideogram 4.6 衍生权重）；四平台端到端实测数据将在后续补充（`QuantFuncIdeogram46Loader`、`QuantFuncIdeogram46Scheduler` 与 `QuantFuncFastVAE` 已随包出货并通过单测）。*
- *³ **SM75 (T4 16 GB)、Qwen-Image-Edit 2511 实测口径与同格式 `INT8` 全面领先：** `Qwen-Image / Qwen-Image-Edit 2511 (60L)` 行基准测试采用 `qwen_image_edit_2511_int8_convrot.safetensors` 配合 `refs_speedup` 实测，原生兼容 Qwen-Image 60L 与 Qwen-Image-Edit 架构。在 16 GB T4 上，原生 ComfyUI 对大模型回退重度 CPU 卸载 / FP32（`MiniMax-H3` `286.30 s`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`、`Wan 2.2` `407.30 s`），而 QuantFunc 原生运行 SM75 FP16 + INT4/INT8 Tensor Core（`5.20×`、`7.94×`、`11.30×`、`1.77×`）。即使使用同一份官方 `INT8` 权重配合 `QuantFuncFastVAE`，QuantFunc 在四代 GPU 上同样全面胜出 Stock ComfyUI：**MiniMax-H3** `1.41× / 1.48× / 1.32× / 4.34×`、**Qwen-Image-2.1** `1.28× / 1.28× / 1.23× / 2.23×`、**Krea-2 Turbo** `1.68× / 1.76× / 1.52× / 1.51×`（SM120 / SM89 / SM86 / SM75）。*

<a id="quantfunc-int4-v3-comparison"></a>

#### `QuantFunc INT4 v3` 对比 `INT4 v2` / `INT8 ConvRot`（全 4 代卡真机实测）

| GPU 平台 | `QuantFunc INT4 v2` *（旧版 · MiniMax-H3 DiT vs `INT8`）* | **`QuantFunc INT4 v3`** *（新一代 · 全量 DiT 分块 vs `INT8 ConvRot` · Engine `0.0.28`）* | `v3` 突破与发布状态 |
|---|---|---|---|
| **SM75 · Tesla T4 (16 GB)** | `44.0 s`（`1.52×` vs QF `INT8` / `14.5×` vs 原生 FP32） | **`1.53×–2.12×`** | 彻底消除旧代额外辅助分支开销；单份 4-SM 统一权重 |
| **SM86 · NVIDIA A10 / A10G** | `15.47 s`（`1.48×` vs QF `INT8` / `1.56×` vs 原生 `INT8`） | **`1.41×–1.93×`** | 同一权重直通 SM75 / SM86 / SM89 / SM120 |
| **SM89 · NVIDIA L40S** | `5.38 s`（`1.44×` vs `INT8`） | **`1.47×–1.80×`** | 旧版 `v2` 已淘汰（后续版本不再支持） |
| **SM120 · RTX PRO 6000** | `3.13 s`（`1.44×` vs 原生 `INT8`；快于原生 `NVFP4` `4.06 s`） | **`1.49×–1.84×`** *（4-bit / `NVFP4` 路径）* | 随 `v3` 权重发布同步补齐各模型端到端实测 |

### 2. 四款已发布 `QuantFunc INT4` 模型全格式对比（`INT4` / `INT8` / `A8W4` / `NVFP4`，SM120）

> **核心结论 —— 全模型全格式更快、更省显存：**
> **QuantFunc INT4** 对比 Stock ComfyUI `INT8 ConvRot` 全线快 **`1.09×–1.74×`** 且峰值显存直降最高 **`13.5 GiB`**（LTX-2.5 `16.6` vs `30.1 GiB`、Krea-2 `10.4` vs `19.4 GiB`、MiniMax-H3 `15.8` vs `23.0 GiB`）。即使直接跑同一份官方 ComfyUI **`INT8 ConvRot`**、**`A8W4`** 与 **`NVFP4`** 权重，QuantFunc 依然 4/4 端到端胜出（`INT8`/`A8W4` **`1.09×–1.66×`**，`NVFP4` **`1.32×–4.26×`**，最高省 **`11.0 GiB`**），且全程 100% 离线、无需 API Key。

**RTX PRO 6000 Blackwell (SM120)** 同种子、同提示词、同潜空间与同 LoRA 4 步 DiT 稳态实测（`cudaMemGetInfo` 峰值显存）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">模型 <i>(测试规格)</i></th>
      <th align="right" width="185"><b>QF <code>INT4</code></b><br><i>(对比 ComfyUI <code>INT8</code>)</i></th>
      <th align="right" width="210">官方 <code>INT8</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="210">官方 <code>A8W4</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="215">官方 <code>NVFP4</code> · SM120<br><i>(QF vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>LTX-2.5 22B AV</b><br><i>(768×512, 49 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 G · <b>省 13.5 G</b>)</i></td>
      <td align="right"><b>0.75 s</b> vs 1.18 s (<b>1.59×</b>)<br><i>(22.2 vs 30.1 G · <b>省 7.9 G</b>)</i></td>
      <td align="right"><b>0.79 s</b> vs 1.30 s (<b>1.66×</b>)<br><i>(22.2 vs 33.1 G · 30.8 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.57\textsf{ s} \cdot 4.26\times}}$ <i>(vs 2.44 s)</i><br><i>(13.4 vs 24.4 G · <b>省 11.0 G</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024×1024)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.64\textsf{ s} \cdot 1.58\times}}$<br><i>(10.4 G · <b>省 9.0 G</b>)</i></td>
      <td align="right"><b>0.72 s</b> vs 1.01 s (<b>1.40×</b>)<br><i>(14.9 vs 19.4 G · <b>省 4.5 G</b>)</i></td>
      <td align="right"><b>0.77 s</b> vs 1.06 s (<b>1.38×</b>)<br><i>(14.9 vs 22.7 G · <b>省 7.8 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.52\textsf{ s} \cdot 1.63\times}}$ <i>(vs 0.84 s)</i><br><i>(9.7 vs 17.7 G · <b>+1.8 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² + LoRA)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.09\times}}$<br><i>(6.4 G · <b>省 1.7 G</b>)</i></td>
      <td align="right"><b>0.49 s</b> vs 0.53 s (<b>1.09×</b>)<br><i>(8.9 vs 8.1 G)</i></td>
      <td align="right"><b>0.52 s</b> vs 0.59 s (<b>1.12×</b>)<br><i>(8.8 vs 13.3 G · <b>省 4.5 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.35\textsf{ s} \cdot 1.39\times}}$ <i>(vs 0.48 s)</i><br><i>(6.1 vs 10.4 G · <b>+1.3 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640², 124 帧)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.21\textsf{ s} \cdot 1.74\times}}$<br><i>(15.8 G · <b>省 7.2 G</b>)</i></td>
      <td align="right"><b>7.75 s</b> vs 9.06 s (<b>1.17×</b>)<br><i>(27.8 dB / 0.839 SSIM)</i></td>
      <td align="right"><b>7.78 s</b> vs 9.40 s (<b>1.21×</b>)<br><i>(21.8 vs 21.9 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.34\textsf{ s} \cdot 1.32\times}}$ <i>(vs 8.36 s)</i><br><i>(<b>+1.64 dB</b> · 清晰配乐)</i></td>
    </tr>
  </tbody>
</table>

- **跨代官方权重全胜（SM89 · L40S，4/4 模型）：** **LTX-2.5 22B AV** `INT8` **1.44 s vs 2.56 s（`1.78×`）** · **Qwen-Image-2.1** `INT8` **0.80 s vs 1.13 s（`1.42×`）**、`A8W4` **0.85 s vs 0.88 s（`1.03×`）** · **Krea-2 Turbo** `INT8` **1.31 s vs 1.75 s（`1.33×`）**。
- **6 GB 以上低显存流式实测（`pinned_memory`，SM75 T4 / SM86 A10）：** **Qwen-Image-2.1 `A8W4`** 峰值仅 **`2.19–2.29 GiB`**（A10 `2.80 s` / T4 `7.40 s`） · **Krea-2 `INT8`** 仅 **`2.97–3.03 GiB`**（A10 `4.46 s` / T4 `12.16 s`） · **LTX-2.5 22B AV（含 96 层 Connectors）`INT8`** 仅 **`3.49–3.61 GiB`**（A10 `4.71 s` / T4 `13.30 s`）。

### 3. MiniMax-H3 FL2VA 四平台端到端 DiT 延迟与峰值显存

> **核心结论 —— 四代 GPU 全线领先，16 GB 显卡即可全量驻留运行：**
> **QuantFunc INT4** 较 Stock ComfyUI `INT8` 提速 **`1.44×–14.5×`** 且峰值显存仅 **`13.8–14.6 GiB`**；同权重官方 `INT8`、`A8W4` 与 `NVFP4` 亦全平台更快。

<p align="center">
  <img src="assets/fig_4sm_h3_vs_comfyui.png" width="100%" alt="MiniMax-H3 4-Platform End-to-End DiT Latency and Peak VRAM vs Stock ComfyUI">
</p>

同口径 `640×640`、73 帧、4 步 DiT 稳态耗时与 `cudaMemGetInfo` 峰值显存：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">平台</th>
      <th align="right" width="125">ComfyUI <code>INT8</code></th>
      <th align="right" width="195"><b>QF <code>INT4</code></b> <i>(极速 / 稠密)</i></th>
      <th align="right" width="155">QF <code>INT8</code></th>
      <th align="right" width="185">QF <code>A8W4</code> <i>(对比 ComfyUI)</i></th>
      <th align="right" width="165">QF <code>NVFP4</code> <i>(对比 ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · T4</b> (16 GB)*</td>
      <td align="right">637.6 s<br><i>(14.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{44.0\textsf{ s} \cdot 14.5\times}}$ / 47.9 s<br><i>(13.9 G 全驻留)</i></td>
      <td align="right"><b>67.0 s · 9.52×</b><br><i>(14.6 G 流式)</i></td>
      <td align="right"><b>67.0 s · 7.20×</b><br><i>(vs 482.5 s · 14.6 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · A10</b> (24 GB)</td>
      <td align="right">24.13 s<br><i>(21.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.47\textsf{ s} \cdot 1.56\times}}$ / 17.55 s<br><i>(13.8 G 全驻留)</i></td>
      <td align="right"><b>22.90 s · 1.05×</b><br><i>(22.1 G)</i></td>
      <td align="right"><b>22.83 s · 1.07×</b><br><i>(vs 24.39 s · 21.9 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · L40S</b> (48 GB)</td>
      <td align="right">7.74 s<br><i>(21.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.38\textsf{ s} \cdot 1.44\times}}$ / 6.03 s<br><i>(14.1 G 全驻留)</i></td>
      <td align="right"><b>7.76 s · 1.00×</b><br><i>(冷启 1.02× · 26.3 G)</i></td>
      <td align="right"><b>7.80 s · 1.01×</b><br><i>(vs 7.90 s · 21.7 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">4.50 s<br><i>(21.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.13\textsf{ s} \cdot 1.44\times}}$ / 3.32 s<br><i>(14.6 G 全驻留)</i></td>
      <td align="right"><b>4.33 s · 1.04×</b><br><i>(冷启 2.82× · 25.2 G)</i></td>
      <td align="right"><b>4.39 s · 1.10×</b><br><i>(vs 4.85 s · 20.8 G)</i></td>
      <td align="right"><b>3.45 s · 1.18×</b><br><i>(vs 4.06 s · 17.1 G)</i></td>
    </tr>
  </tbody>
</table>

*\*SM75（T4）上 Stock ComfyUI 的 MiniMax-H3 未支持 FP16 且 Turing 无原生 BF16 Tensor Core，回退 FP32 + 128 层 CPU 卸载（`637.6 s`）；QuantFunc 直接运行 SM75 FP16 + INT4/INT8 Tensor Core（`44.0 s` 全驻留 / `67.0 s` 流式）。*

### 4. 四平台量化 GEMM（`17 / 17` 胜出 Stock ComfyUI）

> **核心结论 —— 全平台全格式核函数领先：**
> **QuantFunc INT4** 拿下 **36/36 单形状全胜（`1.30×–1.43×`，最高 `1,008 TFLOPS`）**；官方 `INT8`、`A8W4` 与 SM120 原生 `NVFP4`（`1.36×` / **`1,421 TFLOPS`**）同样全面领先 `comfy-kitchen 0.2.40`。

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

9 个生产级 DiT 线性层形状、64 MiB L2 冲刷、CUDA Event 中位延迟（`QuantFunc INT4` 对比 ComfyUI `INT8 ConvRot`）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU 平台</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4</code></b></th>
      <th align="right" width="145">QF <code>INT8</code></th>
      <th align="right" width="170">QF <code>A8W4</code> <i>(混合 / 非对称)</i></th>
      <th align="right" width="145">QF <code>NVFP4</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · Tesla T4</b></td>
      <td align="right">50.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.36\times \cdot 58.5\textsf{ T}}}$</td>
      <td align="right"><b>1.20×</b> (48.8 T)</td>
      <td align="right"><b>1.13×</b> / <b>7.28×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · NVIDIA A10</b></td>
      <td align="right">174.3 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.30\times \cdot 195.9\textsf{ T}}}$</td>
      <td align="right"><b>1.15×</b> (175.3 T)</td>
      <td align="right"><b>1.17×</b> / <b>1.15×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · NVIDIA L40S</b></td>
      <td align="right">423.9 T</td>
      <td align="right">$\color{#D92D20}{\mathbf{1.43\times \cdot 586.7\textsf{ T}}}$</td>
      <td align="right"><b>1.31×</b> (493.0 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.27×</b></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">656.3 T <i>(NVFP4 1,003 T)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.37\times \cdot 1,007.5\textsf{ T}}}$</td>
      <td align="right"><b>1.16×</b> (766.9 T)</td>
      <td align="right"><b>1.19×</b> / <b>1.21×</b></td>
      <td align="right"><b>1.36×</b> (1,421 T)</td>
    </tr>
  </tbody>
</table>

### 5. 四平台量化注意力（`48 / 48` 全胜 · 性能与精度）

> **核心结论 —— 较 ComfyUI `INT8` 快至 `1.75×`（较 SDPA `5.33×`），余弦相似度 `0.9999+`：**
> **QF `i4`** 峰值达 **`1,065 TFLOPS`**（L2 `1.10%`），**`i4xi8`** 全平台提速 **`1.35×–1.55×`** 且 L2 误差全程 **`<= 0.98%`**，**`i8`** 全平台胜出（`1.05×–1.24×`）且 L2 误差低至 **`0.25%–0.71%`**。

<p align="center">
  <img src="assets/fig_4sm_attn_vs_comfyui.png" width="100%" alt="4-Platform QuantFunc Attention i8, i4xi8, i4 vs ComfyUI INT8 Attention Speed and Accuracy">
</p>

4 个 DiT 长度（`S = 4K–32K`、`D = 128`，对比 `comfy_kitchen.int8_attention`）；TFLOPS 取 `H=42, S=32K`；精度在含离群点 DiT Q/K/V（`S = 16K`）上对比精确 FP32 SDPA：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">平台</th>
      <th align="right" width="210">ComfyUI <code>INT8</code> <i>(SDPA)</i></th>
      <th align="right" width="205"><b>QF <code>i4</code></b> <i>(4-bit)</i></th>
      <th align="right" width="205"><b>QF <code>i4xi8</code></b> <i>(4b×8b)</i></th>
      <th align="right" width="200"><b>QF <code>i8</code></b> <i>(8-bit)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · T4</b></td>
      <td align="right">44.4 T <i>(13.2 T)</i><br><i>(cos 1.0000 · L2 0.07%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.75\times \cdot 81.7\textsf{ T}}}$<br><i>(cos 0.99946 · L2 3.29%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.55\times \cdot 68.4\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.24× · 52.8 T</b><br><i>(cos 0.99998 · L2 0.71%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · A10G</b></td>
      <td align="right">115.4 T <i>(64.2 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.34\times \cdot 159.9\textsf{ T}}}$<br><i>(cos 0.99989 · L2 1.46%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.35\times \cdot 159.7\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.95%)</i></td>
      <td align="right"><b>1.05× · 121.1 T</b><br><i>(cos 0.99999 · L2 0.45%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · L40S</b></td>
      <td align="right">407.5 T <i>(218.8 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.22\times \cdot 495.1\textsf{ T}}}$<br><i>(cos 0.99993 · L2 1.16%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.45\times \cdot 584.6\textsf{ T}}}$<br><i>(cos 0.99996 · L2 0.90%)</i></td>
      <td align="right"><b>1.11× · 430.5 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">621.8 T <i>(346.6 T)</i><br><i>(cos 1.0000 · L2 0.18%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.65\times \cdot 1,065\textsf{ T}}}$<br><i>(cos 0.99994 · L2 1.10%)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.38\times \cdot 888.5\textsf{ T}}}$<br><i>(cos 0.99995 · L2 0.98%)</i></td>
      <td align="right"><b>1.18× · 717.2 T</b><br><i>(cos 0.999997 · L2 0.25%)</i></td>
    </tr>
  </tbody>
</table>

<a id="engine-0028-benchmarks"></a>

### 6. Engine 0.0.28 已验证基准测试（FastCLIP 全 4 代卡、4-bit DiT 分块、视频超分 / 4K、LTX-2.5 3-VAE 与多卡并行）

以下均为 **SM120（RTX PRO 6000）**、**SM89（L40S）**、**SM86（A10G / A10）** 与 **SM75（Tesla T4 16 GB）** 上同权重同调度真机实测数据 *（未实测单元格均明确标为待补齐或 `UNVERIFIED:`，绝不外推）*：

#### 6a. 通用高速文本编码器 `QuantFuncFastCLIP`（7 大原生架构 · 全 4 代卡同权重热编码对比 Stock ComfyUI）

| 文本编码器（格式） | 对应模型系列 | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · T4 (16 GB) | 最小余弦与 6 GB 增量峰值 |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-8B`（`INT8`）** | FLUX.2 Klein / Qwen-Image-2.1 / Z-Image | **`7.09×`**（`24.5` vs `173.8 ms`） | **`8.91×`**（`37.4` vs `333.5 ms`） | **`10.58×`**（`76.1` vs `804.9 ms`） | **`9.11×`**（`207.5` vs `1889.9 ms`） | `0.999992–0.999995` · 零 OOM |
| **`Qwen3-8B`（`A8W4`）** | FLUX.2 Klein / Qwen-Image-2.1 / Z-Image | **`8.88×`**（`27.0` vs `239.9 ms`） | **`10.46×`**（`45.3` vs `473.8 ms`） | **`10.13×`**（`100.3` vs `1016.3 ms`） | **`8.70×`**（`267.0` vs `2321.7 ms`） | `1.23–1.33 GiB`（6 GB 零 OOM） |
| **`Qwen3-VL-32B`（`INT8`）** | MiniMax-H3 / Image | **`9.75×`**（`26.9` vs `262.2 ms`） | **`13.02×`**（`46.6` vs `606.6 ms`） | **`5.82×`**（`200.9` vs `1169.0 ms`） | **`1.87×`**（`1958.8` vs `3657.3 ms`） | `0.999967–0.999972` · `1.21 GiB` |
| **`Qwen3-VL-32B`（`NVFP4`）** | MiniMax-H3 / Image *（SM120）* | **`14.57×`**（`18.2` vs `265.6 ms`） | — | — | — | `0.999932` · `1.23 GiB` |
| **`Gemma3-12B`（`INT8`）** | LTX-2.5 | **`3.76×`**（`150.9` vs `567.2 ms`） | **`3.72×`**（`268.7` vs `1000.3 ms`） | **`5.09×`**（`468.1` vs `2383.6 ms`） | **`881.2 ms` 零 OOM** *（原生 OOM）* | `0.999966`（3 平台）· `1.11 GiB` |
| **`Mistral3-24B`（`INT8`）** | FLUX.2 Dev | **`9.93×`**（`19.9` vs `198.0 ms`） | **`11.22×`**（`33.4` vs `374.4 ms`） | **`15.92×`**（`48.7` vs `775.5 ms`） | **`2.80×`**（`812.0` vs `2269.6 ms`） | `0.999861–0.999919` · `1.39 GiB` |
| **`UMT5-XXL`（`INT8`）** | Wan 2.2 | **`13.07×`**（`8.8` vs `114.7 ms`） | **`16.78×`**（`12.8` vs `214.6 ms`） | **`29.41×`**（`18.0` vs `528.8 ms`） | **`29.26×`**（`41.9` vs `1226.3 ms`） | `0.998216–0.998217` · `1.15–1.16 GiB` |

#### 6b. 全 5 大视频超分 / 4K 放大架构（全 4 代卡同权重 A/B 对比官方插件）

| 超分 / 4K 模型（规格） | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · T4 (16 GB) | 画质指标（PSNR / SSIM / LPIPS） | 6 GB 压测门槛 |
|---|---:|---:|---:|---:|---|---|
| **`PS-SR`**（`21f × 1440²`） | **`1.90×`** 热 / `3.56×` 冷（`6.85` vs `13.01 s`） | **`2.02×`** 热 / `2.62×` 冷（`11.73` vs `23.67 s`） | **`30.36 s` 零 OOM** *（官方 OOM）* | **`73.79 s` 零 OOM** *（官方 OOM）* | **`40.70 dB`** / `0.9840` / `0.0077` *（SM89 `39.78 dB` / `0.9817`）* | **`3.24–3.95 GiB`**（4/4 SM 通过） |
| **`RelayVSR (x4)`**（`21f × 2048²`） | **`1.57×`** 热 / `2.67×` 冷（`0.58` vs `0.91 s`） | **`1.36×`** 热 / `8.12×` 冷（`0.90` vs `1.22 s`） | **`1.32×`** 热 / `2.33×` 冷（`2.74` vs `3.61 s`） | **`1.57×`** 热 / `1.75×` 冷（`7.68` vs `12.04 s`） | **`45.18–47.03 dB`** / `0.9911–0.9928` / `0.0053` | **`5.35–5.55 GiB`**（4/4 SM 通过） |
| **`SeedVR2 (3B)`**（`17f × 1088²`） | **`2.63×`** 热 / `2.42×` 冷（`4.58` vs `12.06 s`） | **`2.72×`** 热 / `2.58×` 冷（`7.09` vs `19.29 s`） | **`1.09×`** 热 / `1.38×` 冷（`29.93` vs `32.71 s`） | **`96.74 s` 零 OOM** *（官方 OOM）* | **`32.13 dB`** / `0.9247` / `0.0476` *（SM89 `32.07 dB` / `0.9231`）* | **`4.83–5.55 GiB`**（4/4 SM 通过：`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `6000 5.55`） |
| **`FlashVSR`**（`21f × 2048²`） | **`7.98×`** 热 / `4.66×` 冷（`10.03` vs `80.06 s`） | **`4.66×`** 热 / `4.75×` 冷（`13.73` vs `63.96 s`） | **`31.60 s` 零 OOM** *（官方 OOM）* | **`55.17 s` 零 OOM** *（官方 OOM）* | `26.31 dB` / `0.7770–0.7825` / `0.108–0.109` | **`4.47–5.08 GiB`**（SM86/89/120 通过；T4 `5.77 GiB` 零 OOM） |
| **`Open-H3-Regenerate 原生 4K`**（`56f × 1440×2560`） | **`1.74×`** 热 / `1.67×` 冷（`36.81` vs `63.99 s`） | **`1.57×`** 热 / `1.44×` 冷（`73.93` vs `115.97 s`；48 GB 双分块 VAE） | **`226.39 s` 零 OOM** *（官方 OOM）* | `UNVERIFIED:` *（原生 OOM；T4 超出 40m 上限）* | **`27.97 dB`** / `0.9402` / `0.0297` *（SM89 `25.78 dB` / `0.8962` / `0.054`）* | SM120 **`5.43 GiB`** / SM86 **`5.32 GiB`** 通过；SM89 `4.78` 增量 / `5.75 GiB` 零 OOM |

#### 6c. 4-bit DiT 分块、LTX-2.5 3-VAE 与 `2× L40S` 多卡并行汇总

| 评测项 | 已验证实测结果与范围 |
|---|---|
| **`QuantFunc INT4 v3`（`Pro 4-bit`）DiT 分块** *（对比 `INT8 ConvRot`）* | SM75 **`1.53×–2.12×`** · SM86 **`1.41×–1.93×`** · SM89 **`1.47×–1.80×`** · SM120 `NVFP4` **`1.49×–1.84×`** *（`MOSS-Image` 与 `MiniMax-H3` 新版 4-bit 全流程端到端实测待最终补齐）* |
| **LTX-2.5 全 3-VAE（`QuantFuncFastVAE`）** | **SM86 (A10 24 GB)** 实测 **`1.26×–1.43×`** 且峰值显存 **`<= 5,632 MiB`** *（SM75 / SM89 / SM120 合并实测待最终补齐）* |
| **多卡并行（`QuantFuncMultiGPUConfig`，`2× L40S`，无需 NVLink）** | 消费级多卡最高 **`1.6–1.8×`** —— 已实测 **`MiniMax-H3 FL2VA`** **`1.85×`**（`4.87` vs `9.01 s`）、**`PS-SR`** **`1.27×`**（`4.42` vs `5.62 s`，**`47.00 dB`**，显存 `16.48` vs `19.37 GiB`）与 **`Face Refine v2`** **`1.15×`**（`763.4` vs `877.8 ms`，`99.0 dB` PSNR）*（`Open-H3 4K` 双卡扩展实测待最终补齐）* |

---

## 画质与音视频实测

> **核心结论 —— 完整 124 帧 360° 动态音视频画质与配乐双双过关：**
> **QuantFunc INT4** 以 **`5.21 s`（快 `1.74×`）**与 **`15.8 GiB`** 输出流畅 360° 运镜、清晰发丝刺绣与 105 BPM 配乐（`20.9 dB`；稠密模式 `21.8 dB`）。官方权重上 `INT8` 达 **`27.8 dB`**、`A8W4` 持平（`21.8` vs `21.9 dB`）、SM120 `NVFP4` 高 **`+1.64 dB`** 且完整保留清晰配乐（`0.26` vs ComfyUI `0.06` 电流底噪）。

<p align="center">
  <img src="assets/fig_h3_visual_comparison.png" width="100%" alt="MiniMax-H3 FL2VA Real 360-Degree Orbit Visual Comparison Across Official INT8 ConvRot, QuantFunc INT4, A8W4 ConvRot, and SM120 NVFP4">
</p>

5 组输出同种子、同正式 360° 环绕提示词、同首尾帧与同 VAE（RTX PRO 6000，`640×640`、124 帧 / 5.2 s、4 步；上行 = 第 62 帧 180° 背面，下行 = 第 93 帧 270° 转身）。

---

## 支持的格式与模型

格式由 `.safetensors` 元数据 **100% 自动识别**，直接拖入对应 `QuantFunc*Loader` 即可：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="260">权重格式</th>
      <th align="center" width="75">SM75</th>
      <th align="center" width="75">SM86</th>
      <th align="center" width="75">SM89</th>
      <th align="center" width="95">SM120</th>
      <th align="left" width="420">支持的模型系列</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>QuantFunc INT4 v3</b><br><i>（旧版 <code>INT4 v2</code> 已淘汰）</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left"><b>已发布（<code>v3</code> · <code>QuantFunc Pro 4-bit</code>）：</b>MiniMax-H3（4 步与 6 步 FL2VA / Ref2VA 及 4-bit 视频 VAE）及 MOSS-Image（4 步 T2I / Edit），提供 <code>INT4</code>（SM75–SM89）与 <code>NVFP4</code>（SM120）双格式。<br><b>旧版 <code>v2</code>（保留 3 款 · 免费 <code>$0</code>）：</b>LTX-2.5 与 Krea-2<i>（社区标准 / 既有免费 4-bit <code>$0</code>）</i>；Qwen-Image-2.1<i>（免费 <code>$0</code> 非商）</i>。<br><b>免费 <code>v3</code>（<code>$0</code> 非商）：</b>FIBO 2.0、Ideogram 4.6 dev、FLUX.2 <code>[dev]</code>/<code>[klein] 9B</code><i>（无订阅，需遵守各自上游非商协议）</i>。<br><b><code>QuantFunc Pro 4-bit</code>（<code>v3</code>）敬请期待：</b>FLUX.3 及其他可商业化系列。<br><b>旧版淘汰说明：</b>早期第一代 <code>QuantFunc INT4 v2</code> 权重已进入淘汰阶段，后续版本不再支持；所有新发布及后续 4-bit 权重均统一采用 <code>QuantFunc INT4 v3</code>。</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code></b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">全部 13 大系列（MiniMax-H3、MiniMax-H3-Image、LTX-2.5 含 Connectors、Krea-2、Qwen-Image-2.1、MOSS-Image、FLUX.2、FLUX.3、Qwen-Image / Qwen-Image-Edit 2511 (60L)、Wan 2.2、Ideogram 4.6 dev、Z-Image、FIBO 2.0）</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>A8W4 ConvRot</code></b> <i>(混合与非对称)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">全部 13 大系列（自动逐层识别格式）</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ 原生</td>
      <td align="left">全部 13 大系列（Blackwell SM120 原生 FP4 加速）</td>
    </tr>
  </tbody>
</table>

> **需要将 BF16/FP16/FP32 浮点、FP8 或社区非标 INT8 转为标准 `INT8 ConvRot`（或 4D/5D VAE `int8_tensorwise`）？** 使用内置独立工具 [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py)（[使用指南 →](docs/checkpoint-convert.md)）—— 支持零 `torch` 1 ms `--inspect` 诊断、全部 13 大 Transformer 家族 + LTX Connectors + 通用/H3 VAE、无损方言规范化与 `--verify` 数值校验。

---

## MiniMax-H3 工作流

<table width="100%">
  <tr>
    <td align="center" width="500"><img src="example_workflows/assets/minimax_h3_fl2va_beach_reference.png" width="260" alt="FL2VA beach reference"><br><strong>首尾帧参考图</strong></td>
    <td align="center" width="500"><img src="example_workflows/assets/reference_subject.png" width="260" alt="Ref2VA armor reference"><br><strong>参考图</strong></td>
  </tr>
</table>

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="260">工作流</th>
      <th align="left" width="740">说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json">FL2VA · 4 步</a></td>
      <td align="left">首尾帧音视频生成：QuantFunc 4-bit <code>INT4</code>（<code>minimax_h3_fl2va_4step_quantfunc_int4.safetensors</code>）+ 右侧默认静音 SM120 <code>NVFP4</code> 双加载器 + Bypass（<code>mode: 4</code>）<code>QuantFuncNativeLoRA</code> 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE（<code>minimax_h3_video_vae_36L_quantfunc_int4.safetensors</code> + 静音 SM120 <code>NVFP4</code>），<code>lcm</code> + <code>QuantFuncH3FlexScheduler</code> <code>standard</code>，预置 <code>attention_backend = int8</code>、<code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>&lt;= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code></td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json">FL2VA · 4 步双采</a></td>
      <td align="left">2+2 渐进纯潜空间双采（<code>QuantFuncH3ProgressiveSampler</code> 接入 <code>KSamplerSelect</code> [默认 <code>lcm</code>，支持断开自动回退] + 单流无重启音频衔接 + FP32 2D 神经超分 <code>sharpness = 1</code>，QuantFunc 4-bit <code>INT4</code> <code>minimax_h3_fl2va_4step_quantfunc_int4.safetensors</code> + 静音 SM120 <code>NVFP4</code> 双加载器 + Bypass LoRA 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE，<code>lcm</code> + <code>standard</code>，预置 <code>attention_backend = int8</code>、<code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>；默认 2D <code>1.5×</code> [<code>896×512 -&gt; 1344×768</code>]，<code>QuantFuncH3LatentUpscale</code> 同样支持 3D <code>2.0×</code>；首帧默认启用、尾帧默认 Bypass）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-4step.json">Ref2VA · 4 步</a></td>
      <td align="left">QuantFunc 4-bit <code>INT4</code>（<code>minimax_h3_ref2va_4step_quantfunc_int4.safetensors</code>）+ 右侧默认静音 SM120 <code>NVFP4</code> 双加载器 + Bypass（<code>mode: 4</code>）<code>QuantFuncNativeLoRA</code> 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE（<code>minimax_h3_video_vae_36L_quantfunc_int4.safetensors</code> + 静音 SM120 <code>NVFP4</code>），<code>res_multistep</code> + <code>QuantFuncH3FlexScheduler</code> <code>simple</code>，预置 <code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>&lt;= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code></td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json">Ref2VA · 4 步双采</a></td>
      <td align="left">2+2 渐进纯潜空间双采（<code>QuantFuncH3ProgressiveSampler</code> 接入 <code>KSamplerSelect</code> [默认 <code>res_multistep</code>，支持断开自动回退] + 单流无重启音频衔接 + FP32 2D 神经超分 <code>sharpness = 1</code>，QuantFunc 4-bit <code>INT4</code> + 静音 SM120 <code>NVFP4</code> 双加载器 + Bypass LoRA 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE，<code>res_multistep</code> + <code>standard</code>，预置 <code>attention_backend = int8</code>、<code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>；默认 2D <code>1.5×</code> [<code>896×512 -&gt; 1344×768</code>]，<code>QuantFuncH3LatentUpscale</code> 同样支持 3D <code>2.0×</code>）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json">FL2VA · Flex 6 步</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json">Ref2VA · Flex 6 步</a></td>
      <td align="left">QuantFunc 4-bit <code>INT4</code>（<code>minimax_h3_{fl2va,ref2va}_6step_quantfunc_int4.safetensors</code>）+ 右侧默认静音 SM120 <code>NVFP4</code> 双加载器 + Bypass（<code>mode: 4</code>）<code>QuantFuncNativeLoRA</code> 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE（<code>minimax_h3_video_vae_36L_quantfunc_int4.safetensors</code> + 静音 SM120 <code>NVFP4</code>），<code>lcm</code> + <code>QuantFuncH3FlexScheduler</code> 4/6/7/8/9/10 步下拉，预置 <code>attention_backend = int8</code>、<code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>&lt;= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code></td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json">FL2VA · Flex 6 步双采</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json">Ref2VA · Flex 6 步双采</a></td>
      <td align="left">3+3 渐进纯潜空间双采（<code>QuantFuncH3ProgressiveSampler</code> 接入 <code>KSamplerSelect</code> [默认 <code>lcm</code>，支持断开自动回退] + 单流无重启音频衔接 + FP32 2D 神经超分 <code>sharpness = 1</code>，QuantFunc 4-bit <code>INT4</code> + 静音 SM120 <code>NVFP4</code> 双加载器 + Bypass LoRA 演示位 + <code>QuantFuncFastVAE</code> 4-bit 视频 VAE，预置 <code>attention_backend = int8</code>、<code>sparse_attn = fast</code>、<code>quality_enhance = true</code>、<code>refs_speedup = true</code>，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>；FL2VA 与 Ref2VA 统一默认 2D <code>1.5×</code> [<code>896×512 -&gt; 1344×768</code>]，<code>QuantFuncH3LatentUpscale</code> 同样支持 3D <code>2.0×</code>）</td>
    </tr>
  </tbody>
</table>

**双采 FP32 2D/3D 神经超分模型与 `QuantFuncVideoResolution` 档位：** 下载 [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors)（Apache-2.0，[模型仓库](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)）至 `ComfyUI/models/latent_upscale_models/`。`QuantFuncH3ProgressiveSampler`（用于全部 4 份双采工作流 — 4 步 `2+2` 与 Flex 6 步 `3+3` — 确保音画单流无重启）与独立 `QuantFuncH3LatentUpscale` 均全 **FP32** 执行、自动识别 **2D / 3D** 权重、支持 **`1.5×` / `2.0×`**（全部 4 份双采工作流统一默认 2D **`1.5×`** [`896×512 -> 1344×768`]，亦可选切换 3D `2.0×`）、默认 `sharpness = 1`（零 VAE 解码/重编码，解码后自动清晰度增强），设为 `none` 可回退 `nearest-exact`；`QuantFuncVideoResolution` 统一收拢 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p` / `2k` / `4k`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method`。[查看全部示例工作流 →](example_workflows/)

**工作流内按需静音 + 独立人脸 / 区域精修（`QuantFuncFaceDetect` → `QuantFuncRegionRefine`）：** 全部 **8 份 MiniMax-H3 视频生成工作流**右侧内置蓝色 **`Optional Face Refine`** 分组，默认静音屏蔽（`mode: 2`，日常出片零额外开销），100% 复用当前工作流已加载的模型、`QuantFuncFastVAE`、条件与音轨（零重复加载器）；如需继续修脸，右键分组选择 **Set Group Nodes to Always**（或按 `Ctrl+M` 取消静音）即可并排输出 `_face_refined` 视频（将上游种子设为 `fixed` 可复用 ComfyUI 缓存直接精修而无需重新扩散）。其余 28 份生成工作流保持纯净，同时保留 2 份独立后处理工作流处理磁盘已有素材：[`QuantFunc-FaceRefine-Video.json`](example_workflows/QuantFunc-FaceRefine-Video.json)（`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> SaveVideo`，完整无损保留原片 `audio`/`fps`/`bit_depth`/`color_space`，默认 `QuantFuncH3Loader` Ref2VA 4 步 INT4 + 静音 SM120 NVFP4 双加载器与 4-bit 视频 VAE，可自由换 6 步 Flex / Wan 2.2 / LTX-2.5）与 [`QuantFunc-FaceRefine-Image.json`](example_workflows/QuantFunc-FaceRefine-Image.json)（`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`，RGBA 透明通道无损保留，默认 `QuantFuncH3ImageLoader`，可自由换 MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0）。请下载纯 ONNX 检测权重 [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx)（~3.3 MB 推荐 SCRFD-2.5G；备用官方包 [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) 内 `det_2.5g.onnx` 与可选特征权重 `w600k_mbf.onnx`；零自动下载；兼容 `.pt` 仅限本地可信权重）并放入 `ComfyUI/models/facedetection/2.5g_bnkps.onnx`（若启用特征识别将 `w600k_mbf.onnx` 放入 `ComfyUI/models/insightface/`）。**InsightFace 许可提示：** InsightFace 代码遵循 MIT 协议，但其默认预训练 ONNX 权重（`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G 及 `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`）严格仅限**非商业研究用途（Non-Commercial Research Only）**；商业生产部署需自行获取上游授权、替换为可商用授权权重，或使用插件内置 256 维 OKLab 服饰/顺序匹配模式。内置硬切分镜（`shot_cut_detect`）、自适应清晰度降噪（`adaptive_denoise`）、同视频近景自锚定及可选 `ref_images` 身份锚定（`identity_anchor`）与时域分块（`chunk_frames`/`overlap_frames`）。

**全系通用高速 VAE（38/38 DiT 工作流全覆盖 `QuantFuncFastVAE`）、`QuantFuncFastCLIP` 与 MiniMax-H3（NVFP4）/ MOSS（GPTQ）原生 `CLIPLoader`、以及 INT4 / SM120 NVFP4 双加载器：** 全部 10 份 MiniMax-H3 工作流（8 份视频 + 2 份图像）、LTX-2.5（视频与 48 kHz 音频 VAE）、2 份独立人脸精修工作流、MOSS-Image、Krea-2、Qwen-Image-2.1 及全部 16 份 v0.0.27 工作流均统一接入 **QuantFunc Universal Fast VAE**（`QuantFuncFastVAE`）——与原生 `VAELoader` 同样只需选择 VAE 文件，内置与 `QuantFuncH3VAE` 一致的默认最优加速配方、无需手动调参（并支持纯连线 `parallel_config`）；仅 MiniMax-H3 音频 VAE 保留原生 `VAELoader`。其余非 MOSS/MiniMax 文本编码工作流接入 **QuantFunc Fast CLIP**（`QuantFuncFastCLIP`，原生加速 LTX-2.5 `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`、Krea-2 等量化权重，官方 BF16/FP8 及非 SM120 NVFP4 自动透明回退）；MiniMax-H3 / 人脸精修 / OpenH3 工作流统一使用原生 `CLIPLoader` 挂载 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（覆盖 RTX 20/30/40/50 全系列卡），MOSS-Image 保留原生 `CLIPLoader` 挂载 GPTQ `qwen3.5_9b_w4a8_gptq.safetensors`。全部 8 份 MiniMax-H3 视频工作流与 `QuantFunc-FaceRefine-Video.json` 默认启用 QuantFunc 4-bit **INT4** DiT（兼容 SM75 / SM86 / SM89 / SM120）与 4-bit 标准视频 VAE（`minimax_h3_video_vae_36L_quantfunc_int4.safetensors`，另可选轻量高速版 `minimax_h3_fast_vae_24L_quantfunc_int4.safetensors`），并在右侧附带默认静音（`mode: 2`）且含完整下载清单的 **SM120 NVFP4** 备用节点（RTX 50 / SM120 用户推荐直接在左侧已连线节点下拉框切换 `_nvfp4.safetensors`，无需重新连线），并保留 `QuantFuncNativeLoRA` 默认 **Bypass（`mode: 4`）** 作为接入演示。2 份 MOSS-Image 工作流同步升级为 4 步 / `CFG 1.0` + `INT4`/`NVFP4` 双加载器（默认 `refine_steps = 1`、`refine_step_anchor = first`）。

**加载器显式步级精修控件（`qf_layout: 10`）：** 全部 **13** 款 DiT 加载器末尾提供整数步数精修控件 `refine_steps`（`0–64`，步长 `1`）与 `refine_step_anchor`（`auto` / `first` / `last`），MOSS 默认 `1` / `first`，其余 12 款与全部非 MOSS 工作流保持 `0` / `auto`（自动无损迁移 `qf_layout: 7`、`8` 与 `9` 旧工作流；启用非零精修需 Engine `>= 0.0.28`）。

> **调优提示：** 全部视频工作流（`LTX-2.5`、`Wan 2.2`、`MiniMax-H3` 4 步/6 步、人脸精修与 `Open-H3`）均统一预置 `attention_backend = int8`、`sparse_attn = fast` 并默认开启 `quality_enhance`（**武戏**与高动态场景推荐保持开启，**文戏**或追求提速时可按需关闭且无需重载模型），同时在全部支持参考加速的视频加载器上开启 `refs_speedup = true`；全部图像工作流同样预置 `attention_backend = int8`（裸加载器默认保持 `auto`，可按需切回 `auto` 提速或切 `fp16` 获参考精度）。追求极限画质可将 `attention_backend` 调为 `int8`/`fp16`、`sparse_attn` 调为 `quality`/`off`，并在全部 13 款加载器上关闭 `block_cache`/`step_cache`（`0.0`）。

**参考条件加速（`refs_speedup`）：** 全部 **10** 款支持参考条件加速的加载器（`MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1`、`MOSS-Image`、`FLUX.2`、`FLUX.3`、`Qwen-Image 60L`、`Ideogram 4.6 dev`、`Z-Image`、`FIBO 2.0`）默认 `refs_speedup = False`，而仓库内置全部 **21** 份参考/编辑/视频示例工作流默认开启 `refs_speedup = True`，按参考连线顺序自动提速（MiniMax-H3 4 步与 Flex 6 步尾步恢复全量参考）；需要自定义蒙版或手动调参时，可串联可选的独立 `QuantFuncConditionSelect` 节点完全接管。

### 多卡并行、4K 极速超分与 FaceRefine v2 工作流（全仓共 44 份）

在全部 **38 份 DiT 与人脸精修工作流**（100% 接入 `QuantFuncFastVAE`）基础上，v0.0.22+ 配套 **6 份 2K/4K 视频超分与重绘工作流**、纯连线 **`QuantFuncMultiGPUConfig`**（`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`）以及 **FaceRefine v2**（`refine_mode` + `face_id_model`）：

| 模型系列 / 超分器 / 新特性 | 官方开箱工作流（`example_workflows/`） |
|---|---|
| **PSSR（Fast / Quality 4K 超分）** | [PSSR 视频超分](example_workflows/QuantFunc-PSSR-VideoUpscale.json)（`QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale`，支持 480p → 1080p / 2K / 4K） |
| **Open-H3 重绘（2K / 原生 4K）** | [Open-H3 2K IC 重绘](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [Open-H3 原生 4K 重绘](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json)（`QuantFuncOpenH3Regenerate`） |
| **Top-3 扩散视频超分** | [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) · [RelayVSR x2/x4 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) · [FlashVSR / FlashVSR+ 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) *（无损保留 RGBA 与音轨）* |
| **独立人脸精修 v2** | [视频人脸精修（无损音轨）](example_workflows/QuantFunc-FaceRefine-Video.json) · [图像人脸精修（无损 RGBA）](example_workflows/QuantFunc-FaceRefine-Image.json) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | [文生图 (2512)](example_workflows/QuantFunc-QwenImage-t2i.json) · [多图参考编辑 (2511)](example_workflows/QuantFunc-QwenImage-edit.json) |
| **Wan 2.2 专用** | [T2V 14B（高+低噪双模型）](example_workflows/QuantFunc-Wan22-t2v-14B.json) · [I2V 14B（高+低噪双模型）](example_workflows/QuantFunc-Wan22-i2v-14B.json) · [TI2V 5B（48ch）](example_workflows/QuantFunc-Wan22-ti2v-5B.json) |
| **FLUX.2 Klein / Dev** | [Klein 文生图](example_workflows/QuantFunc-Flux2-Klein-t2i.json) · [Klein 多图参考编辑](example_workflows/QuantFunc-Flux2-Klein-edit.json) |
| **FLUX.3 Image** | [FLUX.3 文生图](example_workflows/QuantFunc-Flux3-t2i.json) · [FLUX.3 多图参考编辑](example_workflows/QuantFunc-Flux3-edit.json) |
| **Ideogram 4.6 dev** | [Ideogram 4.6 文生图](example_workflows/QuantFunc-Ideogram46-t2i.json) · [Ideogram 4.6 多图参考编辑](example_workflows/QuantFunc-Ideogram46-edit.json) |
| **Z-Image** | [Z-Image Turbo 文生图](example_workflows/QuantFunc-ZImage-Turbo-t2i.json) · [Z-Image Omni 多图编辑](example_workflows/QuantFunc-ZImage-Omni-edit.json) |
| **FIBO 2.0** | [FIBO 2.0 Dev 文生图](example_workflows/QuantFunc-Fibo2-t2i.json) · [FIBO 2.0 Edit-Turbo（4 步）](example_workflows/QuantFunc-Fibo2-edit-turbo.json) · [FIBO 2.0 多图参考编辑](example_workflows/QuantFunc-Fibo2-edit-multi-reference.json) |

> **Face Refine v2 人脸精修预训练权重下载提示：** `QuantFuncFaceDetect` / `QuantFuncRegionRefine` 绝不自动下载人脸模型。若您自行下载并放入 InsightFace 预训练 ONNX 权重（`2.5g_bnkps.onnx` SCRFD-2.5G 检测模型 / `w600k_mbf.onnx` ArcFace 识别模型 / `buffalo_m.zip`），请注意：InsightFace **源码为 MIT 协议**，但其默认**预训练权重严格遵循 Non-Commercial Research Only（仅限非商业研究）许可**；商业生产使用请自行向上游获取商用授权或替换为商用许可权重（详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

---

## 网络、离线模式与用户条款

> **核心结论 —— 启动零后台拉取、离线优先、零遥测：**
> ComfyUI 启动导入插件**零网络请求**，仅在用户主动运行 `python update.py` 时才执行更新下载。单卡官方权重（`INT8 ConvRot` / `A8W4` / `NVFP4` / 稠密）、社区标准 / 既有免费 4-bit（`LTX-2.5`、`Krea-2`）及 4 大严格非商用协议模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` & `[klein] 9B`）**全程永久免费（`$0`）、纯离线零校验、零主机名采集、无需 API Key**；**`QuantFunc Pro 4-bit`** 与 **多卡并行推理**（`QuantFuncMultiGPUConfig` / `world_size > 1`，消费卡最高提速 **`1.6–1.8×`**）自带 **7 天免 API Key GPU 硬件绑定试用**，正式订阅采用 **Plan A 加权 GPU 席位制（`1 席 = 最多 2 张 GPU`）**，支持通过 [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) 自助解绑设备及 `QF_LICENSE_MODE=cloud_lease` 临时云租约。

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">使用场景 / 订阅档位</th>
      <th align="left" width="200">网络行为</th>
      <th align="left" width="530">详细说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>ComfyUI 启动 / 插件加载</b></td>
      <td align="left"><b>绝不联网（0 请求）</b></td>
      <td align="left">彻底移除后台自动下载线程与启动联网检查，零遥测、零心跳；<code>QF_AUTO_UPDATE=0</code> 保留为兼容弃用项（已默认恒为关闭）。</td>
    </tr>
    <tr>
      <td align="left"><b>手动一键安装 / 更新（<code>python update.py</code>）</b></td>
      <td align="left"><b>仅命令行显式触发</b></td>
      <td align="left">Cloudflare R2 签名清单更新器（<code>https://releases.quantfunc.com/engine</code>，零 <code>api.github.com</code> 与零 <code>*.r2.dev</code> 依赖）—— <b>现已上线（<code>v0.0.29</code>）：</b>离线通过内置固定发布公钥验签单文件加密签名发布指针，强制防降级、强 <code>ETag</code> HTTP 字节区间断点续传（206 Partial Content）与全文件 SHA-256；<b>Coming soon（下个版本上线）：</b>由 <b>Google Cloud 与 SSL.com</b> 联合签发认证的 Windows Authenticode 代码签名（<code>MYNDEER LLC</code> + RFC 3161 时间戳，签名清单开启后客户端自动通过原生 Win32 <code>WinVerifyTrust</code> 强制校验，无需升级客户端）。支持 <code>git pull --ff-only</code>、<code>--source auto|r2|cn</code>、<code>--mirror auto|global|cn</code>、自定义 <code>--base-url</code>、SSRF 防护、严格离线 <code>QF_ENGINE_OFFLINE_MANIFEST=1</code> 与 <code>--check</code> / <code>--dry-run</code> / <code>--engine-only</code> / <code>--version</code> / <code>--print-gpu-id</code>。</td>
    </tr>
    <tr>
      <td align="left"><b>免费 / 社区版（<code>$0</code> · 单卡官方权重、社区标准 4-bit 与非商模型）</b></td>
      <td align="left"><b>100% 纯离线（零校验）</b></td>
      <td align="left">全程永久免费（<code>$0</code>）、零网络请求、零主机名采集、无需 API Key，覆盖单卡官方 <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / 稠密权重、既有免费 4-bit（<code>LTX-2.5</code>、<code>Krea-2</code>）及 4 大严格非商用协议模型（<code>Ideogram 4.6 dev</code>、<code>Bria FIBO 2.0</code>、<code>Qwen-Image-2.1</code>、<code>FLUX.2 [dev]</code> &amp; <code>[klein] 9B</code>；须遵守各自上游许可）。新机器默认自带 <b>7 天免 API Key GPU 硬件绑定免费试用</b>，可完整体验 <code>QuantFunc Pro 4-bit</code> 与多卡并行推理。</td>
    </tr>
    <tr>
      <td align="left"><b><code>QuantFunc Pro 4-bit</code> 与多卡并行（<code>world_size &gt; 1</code>）· Plan A 加权席位制</b></td>
      <td align="left"><b>7 天免 Key 试用 + 定期在线续签（支持离线）</b></td>
      <td align="left">加权 GPU 席位（<code>1 席 = 最多 2 张 GPU</code>，消耗 <code>max(1, ceil(gpu_count / 2))</code> 席）：<br>• <b>Personal 个人版：</b><b>$12/月</b>（$120/年）· <b>1 席</b> · 单机 <code>&lt;= 2</code> 张消费级 GPU（GeForce RTX 20/30/40/50 含 4090D/5090D + 入门 Tesla T4；不含专业卡）。<br>• <b>Studio 工作室版：</b><b>$69/月</b>（$690/年）· <b>6 席</b> · 单机 <code>&lt;= 4</code> 卡 · 支持全部 4-SM 专业工作站卡（RTX PRO 6000–2000、L40S/L40/L20/L4/L2、RTX Ada、A40/A10/A10G/A16/A2、RTX A / Quadro RTX）与 30 天锁槽离线运行。<br>• <b>Team 团队版：</b><b>$219/月</b>（$2,190/年）· <b>20 席</b> · 单机 <code>&lt;= 8</code> 卡（8 卡机占 4 席），含 Studio 全部专业卡与离线能力。<br>• <b>Enterprise 企业定制：</b>数据中心 GPU 架构与大规模集群定制授权（<code>quantfunc@myndeer.net</code>）。</td>
    </tr>
    <tr>
      <td align="left"><b>无状态云容器（<code>cloud_lease</code>）与匿名设备 ID 隐私</b></td>
      <td align="left"><b>仅限联网鉴权路径</b></td>
      <td align="left"><b>云租卡模式（<code>QF_LICENSE_MODE=cloud_lease</code>）：</b>在 AutoDL / RunPod / Modal 等无状态容器设置该环境变量及 <code>QUANTFUNC_API_KEY</code>，可获到期自动释放席位、不耗永久解绑配额的临时云租约。<br><b>匿名设备 ID（零 OS 主机名采集）：</b>QuantFunc <b>绝不采集或上传</b>本机 OS 主机名；仅在 <code>QuantFunc Pro 4-bit</code> 或多卡并行的联网鉴权/试用/绑机/续签请求中使用基于 GPU 硬件生成的匿名 UUID（本机日志打印为 <code>[QuantFunc] Device ID: &lt;uuid&gt;</code>），用于在 <a href="https://www.quantfunc.com/account">官网账户门户</a> 精准识别并自助解绑设备；单卡免费/社区模型绝不联网，推理期零遥测。</td>
    </tr>
  </tbody>
</table>

完整网络规范：[`docs/NETWORK.md`](docs/NETWORK.md) · 更新日志：[`CHANGELOG.md`](CHANGELOG.md) · 使用条款：[`LICENSE`](LICENSE) / [官网条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · 安全说明：[`SECURITY.md`](SECURITY.md)

---

## 近期更新与致谢

### Engine 0.0.29 · Plugin 0.0.23

- **新增 MiniMax-H3 FL2VA 4 步工作流（全仓共 44 份）：** 新增 [`QuantFunc-MiniMaxH3-fl2va-4step.json`](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json)（单采 `480p 1:1` = `640×640`）与 [`QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json`](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json)（`2+2` 渐进双采 `768p 16:9` = `896×512 -> 1344×768`，接入 `QuantFuncH3ProgressiveSampler` 2D FP32 神经超分 `1.5×`、`sharpness = 1` 与单流无重启音频衔接），配套公开发布的 `minimax_h3_fl2va_4step_quantfunc_{int4,nvfp4}.safetensors` 双加载器权重与 4-bit 视频 VAE（`minimax_h3_video_vae_36L_quantfunc_{int4,nvfp4}.safetensors`），默认 `lcm` + `QuantFuncH3FlexScheduler`（`steps = "4"`、`schedule = "standard"`）、Bypass `QuantFuncNativeLoRA` 演示位与静音 `Optional Face Refine` 分组（`42 -> 44` 份工作流）。
- **整数步数精修控件（`refine_steps`，`qf_layout: 10`）：** 全 13 款 DiT 加载器末尾将百分比精修 `refine_step_pct` 替换为直观的整数步数控件 `refine_steps`（`0–64`，步长 `1`；MOSS 默认 `1` / `first`，其余 12 款及全部非 MOSS 工作流保持 `0` / `auto`），会话启动时无损反算步数（直接兼容 Engine `0.0.29` / `>= 0.0.28`，无需重编引擎），保留 Python `refine_step_pct` 兼容，支持 `QuantFuncH3ProgressiveSampler` 共享单加载器按需开启精修时的 Stage 1 / Stage 2 全局步数切分，并支持 `qf_layout: 7/8/9 -> 10` 前端自动迁移。
- **插件归因码静默透传（`QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` 与 `qf_engine.set_plugin_code()` / `get_plugin_code()`）：** 在联网鉴权与授权请求中支持经严格格式校验的 8 位归因码通过 HTTP 请求头（`X-QF-Plugin-Code`）透传（`Engine 0.0.29` / `Plugin 0.0.23`），保持 `Engine 0.0.28` 与 `0.0.29` 间 `40B`/`48B` `QFAuthConfig` 双向 ABI 兼容，空值或非法值自动静默忽略且绝不阻断推理。
- **工作站 / 专业卡席位保护预检（`has_pro_card`）：** 在封装模型信封请求中新增硬件类别预检，Personal 订阅在专业工作站卡首次鉴权时会在绑定机器席位前直接提示拒绝，避免误消耗席位，且零 OS 主机名或型号隐私上传。
- **Engine `0.0.29` 稳定性更新与 ABI v17 兼容：** 对应 Engine `0.0.29`（覆盖 `SM75` / `SM86` / `SM89` / `SM120`，Linux & Windows，CUDA 12/13，冻结 ABI v17），同步纳入多代 GPU 推理稳定性与画面空间一致性改进，并向后兼容 `Plugin 0.0.22` 与 `SDK 0.1.9`。

### Engine 0.0.28 · Plugin 0.0.22

- **通用高速文本编码器（`QuantFuncFastCLIP` —— 7 大原生架构，全 4 代卡实测 `1.87×–29.41×`）与离线转换工具：** 单引擎原生加速 **7 大原生文本编码器架构**（`Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`；`Qwen3.5-9B` 等自动透明回退原生），支持 INT8 注意力、可选精度（`NVFP4` / `INT8 ConvRot` / `A8W4`）、可选稀疏注意力（`off` / `balanced` / `fast`）、6 GB 以上低显存流式运行（`1.11–1.39 GiB` 6 GB 增量峰值，零 OOM）及非 NVFP4 权重离线一键转换工具 `scripts/qf_clip_convert.py`，覆盖 SM75 / SM86 / SM89 / SM120 全四代 GPU 提速 **`1.87×–29.41×`**（`Gemma3-12B` 在 T4 上 `881.2 ms` 跑通且零 OOM，原生 ComfyUI OOM）。
- **LTX-2.5 完整 3-VAE 原生加速（`13/13` FastVAE 全覆盖）与 4-SM 原生 `LatentResizer3D`：** **`QuantFuncFastVAE`** 原生接入 LTX-2.5 Video NA、Video Conv 与 48 kHz Audio VAE（含 HiFi-GAN BWE、分块解码及纯连线 `parallel_config`；SM86 A10 实测提速 **`1.26×–1.43×`** 且峰值显存 `<= 5,632 MiB`，SM75/SM89/SM120 合并实测待最终实测补齐），并统一 4-SM 原生 3D 潜空间放大（`LatentResizer3D`：`QuantFuncH3LatentUpscale` 支持 `1.5×`/`2.0×`，ComfyUI FL2VA 与 Ref2VA 双采工作流统一默认 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` 与 `1.5×` [`896×512 -> 1344×768`]，亦可选切换 3D `2.0×`）。
- **模块化多显卡并行（`QuantFuncMultiGPUConfig`）：** 纯连线多卡并行推理覆盖 MiniMax-H3、LTX-2.5、Wan 2.2、全 5 大视频超分/4K 放大模型、`QuantFuncFastVAE`、`QuantFuncH3LatentUpscale` 与 `QuantFuncRegionRefine`（`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`），消费级无 NVLink 多卡最高提速 **`1.6–1.8×`**（`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`** `47.00 dB`、Face Refine v2 **`1.15×`** `99.0 dB`；`Open-H3 4K` 双卡待最终实测补齐）。
- **全 5 大视频超分与 4K 放大模型（新增 6 份工作流，全仓共 42 份）：** 新增 **NVIDIA `Open-H3-Regenerate`**（`2K` / `2K-IC` / 原生空间分块 `4K`，已验证 SM120/SM89/SM86：SM120 **`1.74×`** 热启 / **`1.67×`** 冷启、SM89 **`1.57×`** 热启 [`1.44×` 冷启、`73.93 s` vs `115.97 s`、`25.78 dB` PSNR / `0.8962` SSIM / `0.054` LPIPS，48 GB 双分块 VAE 解码，6 GB `4.78 GiB` 增量 / `5.75 GiB` 总峰值 零 OOM]、SM86 `226.39 s` 零 OOM；SM75 `UNVERIFIED:` [原生 OOM 且 T4 超出 40m 上限]）、**`PS-SR`**（`fast` / `quality`，SM120 **`1.90×`** / SM89 **`2.02×`**，单卡 **`40.70 dB`** / `2× L40S` **`47.00 dB`** PSNR，SM86/SM75 零 OOM）、**`SeedVR2`**（`3B` / `7B` / `7B-sharp`，SM120 **`2.63×`** / SM89 **`2.72×`** / SM86 **`1.09×` 热启（`1.38×` 冷启）** / SM75 `96.74 s` 零 OOM，4/4 SM 6 GB **`4.83–5.55 GiB`** 通过）、**`RelayVSR`**（`x2` / `x4`，`x4` 全 4 代卡热启 **`1.32×–1.57×` / 冷启 `1.75×–8.12×`**，最高 **`47.03 dB`** PSNR）与 **`FlashVSR` / `FlashVSR+`**（`tiny_long` / `full` + 原生 `TCDecoder`，SM120 **`7.98×`** / SM89 **`4.66×`**，SM86/SM75 零 OOM），内置安全权重转换护栏、`2k`/`4k` 预设与无损音轨/RGBA 透传。
- **0.0.22 热修补丁 —— 显式步级精修控件（`qf_layout: 9`）、`QuantFuncFastCLIP` 与 MiniMax-H3（NVFP4）/ MOSS 原生 `CLIPLoader`、2D 潜空间超分（`1.5×`）、4-bit H3 视频 VAE 与双加载器工作流（全仓共 42 份）：** 全 13 款 DiT 加载器提供 `refine_step_pct` / `refine_step_anchor`（MOSS 默认 `5.0` / `first`，支持 `qf_layout: 7/8 -> 9` 自动迁移与 `< 0.0.28` 版本门禁）；`QuantFuncFastCLIP` 精简为 5 控件面板并迁入 24 份非 MOSS/MiniMax 文本编码工作流（补齐 `torch.inference_mode()` 兼容、多模态真实词表查表及 `<SM120` NVFP4 自动回退），全部 12 份 MiniMax-H3 / 人脸精修 / OpenH3 工作流统一使用原生 `CLIPLoader` 挂载 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（覆盖 RTX 20/30/40/50 全系列卡）；3 份 MiniMax-H3 双采工作流统一采用 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` 与 `1.5×` 默认（`896×512 -> 1344×768`，并接入 `KSamplerSelect`：4 步默认 `res_multistep` [单采 `simple` / 双采 `standard`]，Flex 6 步默认 `lcm`）；`QuantFuncFastVAE` / `QuantFuncH3VAE` 补齐封装与未封装 4-bit MiniMax-H3 视频 VAE 原生路由、Fail-Closed 保护、`I8` 次级缩放因子校验与共享鉴权透传；6 份 MiniMax-H3 视频工作流、`QuantFunc-FaceRefine-Video.json` 与 2 份 MOSS-Image 工作流（4 步、`CFG 1.0`）升级为激活 `INT4` + 静音 SM120 `NVFP4` 双加载器及 4-bit 视频 VAE；退役下架的 2 份 `fl2va-4step` 工作流（`44 -> 42`）。
- **Face Refine v2（`QuantFuncFaceDetect` / `QuantFuncRegionRefine`）：** 升级多人物 1:1 参考图锁脸、远景小脸自适应精细修复、RePaint 时域接缝混合、15 控件面板（`refine_mode`、`face_id_model`）及多卡并行调度（`2× L40S` **`1.15×`**），保持单卡性能零退化与默认静音（`mode: 2`）零开销。
- **Plan A 加权席位授权、云租卡模式、匿名设备 ID、Cloudflare R2 签名更新器、AI Agent Skills、FLUX.2 Klein 9B（全 4 代卡实测）与合规完善：** 官方编译产物全面迁至 **Cloudflare R2（`https://releases.quantfunc.com/engine`）** —— **现已上线（`v0.0.28`）**：离线固定公钥验签单文件加密签名发布指针 + 严防降级 + 强 `ETag` HTTP 字节区间断点续传（206 Partial Content） + 全文件 SHA-256 + `--source auto|r2|cn` + `--mirror auto|global|cn` + `--version` 验签回退 + `--print-gpu-id`；**Coming soon（下个版本上线）**：由 **Google Cloud 与 SSL.com** 联合签发认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳，签名清单开启后即自动通过原生 Win32 `WinVerifyTrust` 强制核验，无需升级客户端）—— 配套推出独立 AI Agent Skills（[`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md)、[`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)）与完整安装更新手册 [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md)；将 **`QuantFunc Pro 4-bit`** 与 **多卡并行推理** 升级为 **Plan A 加权 GPU 席位制**（`1 席 = 最多 2 张 GPU`；新机器自带 **7 天免 API Key GPU 硬件绑定免费试用**；**免费 `$0`** / **Personal `$12/月` (`$120/年`) 1 席 `<= 2` 张消费卡含 T4** / **Studio `$69/月` (`$690/年`) 6 席 `<= 4` 卡含 4-SM 专业卡与 30 天锁槽离线运行** / **Team `$219/月` (`$2,190/年`) 20 席 `<= 8` 卡** / **Enterprise 企业定制**），支持无状态云租卡（`QF_LICENSE_MODE=cloud_lease`）与基于 GPU 硬件派生的匿名 `[QuantFunc] Device ID` 标识（零 OS 主机名采集与上传；单卡官方权重、既有免费 4-bit 与 4 大严格非商用模型保持全程永久免费、纯离线零校验、无需 API Key）；补齐步级精修透传、**`FLUX.2 Klein 9B`** 全四代 GPU 实测（**`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120）与 4-bit DiT 分块实测提速（`1.41×–2.12×` 对比 `INT8 ConvRot`），并在 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 完善全部第三方许可与 InsightFace 预训练权重披露。

### Engine 0.0.27 · Plugin 0.0.21

- **新增 7 大扩散模型系列（共 13 大系列）：** 跨 SM75/SM86/SM89/SM120 原生支持 **FLUX.2**（Klein 4B/9B 与 Dev 32B）、**FLUX.3 Image**（5.6B Base 与蒸馏版）、**Qwen-Image / Qwen-Image-Edit 60L**（`2512`/`2511`/`2509`/Layered）、**Wan 2.2 专用**（A14B 高/低噪双专家 T2V/I2V 与 TI2V-5B 48ch）、**Ideogram 4.6 dev**（12 步免 CFG + `QuantFuncIdeogram46Scheduler`）、**Z-Image**（Turbo/Base/Omni 含 `refs_speedup`）与 **FIBO 2.0**（`dev` 与 `edit-turbo`），同步交付 **16 份生成 + 2 份独立人脸精修工作流（全仓共 38 份）**。
- **独立与工作流内按需人脸精修、远近景一致性、FP32 2D/3D 超分与音画无重启渐进双采：** 新增 **`QuantFuncFaceDetect`**（推荐纯 ONNX `2.5g_bnkps.onnx` SCRFD-2.5G，硬切分镜 `shot_cut_detect` + 5 点几何门控，零自动下载）→ **`QuantFuncRegionRefine`**（移除冗余开关、空轨零拷贝直通、自适应清晰度降噪 `adaptive_denoise`、同视频自锚定与可选 `ref_images` 身份锚定 `identity_anchor` 及按模型时域分块），既提供独立后处理工作流（`QuantFunc-FaceRefine-Video.json` 与 `QuantFunc-FaceRefine-Image.json`），又在全部 8 份 MiniMax-H3 视频生成工作流右侧融合默认静音（`mode: 2`）单链路按需修脸分组（100% 复用已有 Loader/VAE/条件/音轨，其余 28 份生成工作流保持未触碰）；**`QuantFuncH3LatentUpscale`** 升级全 **FP32** + 2D/3D 权重自动识别与默认 `sharpness = 1`；新增 **`QuantFuncH3ProgressiveSampler`** 赋能全部 4 份 MiniMax-H3 双采工作流（4 步 `2+2` 与 Flex 6 步 `3+3`）单流无重启音频衔接，并将 4 步工作流升级至 `euler` + `QuantFuncH3FlexScheduler`（`curved_4step`）。
- **全 13 款加载器统一 5 大通用加速控件（`qf_layout=7`）：** 全部视频与图像加载器现已完整暴露 5 项运行期加速参数（`attention_backend`、`sparse_attn`、`step_cache`、`block_cache` 与 `quality_enhance`，其中 `step_cache` / `block_cache` 默认均为 `0.0` 保证完整画质，可按需开启且原地复用权重不重载），并同步支持全部 38 份工作流的 `qf_layout=6 -> 7` 无损迁移。
- **通用高速 VAE（`QuantFuncFastVAE`）：** 新增 **`QuantFunc Universal Fast VAE`**（`QuantFuncFastVAE`），仅需选择 `vae_name`、内置默认最优加速配方并覆盖全部 37/38 份支持工作流（同时原生加速 MiniMax-H3 视频/图像 VAE 及 2D/3D 通用 Conv-ResNet VAE：`flux2-vae`、`ae.safetensors`、`qwen_image_vae`、`wan_2.1_vae`、`wan2.2_vae` 的解码与编码，对未支持 VAE 透明回退）；旧版 **`QuantFunc Fast VAE`**（`QuantFuncH3VAE`）保留注册以兼容历史工作流。
- **双 Transformer 零停顿显存切换：** 面向多模型串联场景（如 Wan 2.2 14B 高+低噪双专家）新增暖缓存协同与末步显存交接，避免单次运行内切换主干时的重复磁盘重载。
- **彻底取消后台自动拉取 + 一键 `update.py`：** 移除所有启动期/后台引擎下载逻辑，提供跨平台两阶段手动更新脚本 `update.py`（支持 `--check` / `--dry-run` / `--engine-only` / `--git-only` / `--source` / `--base-url` / `--allow-private-mirror` / `--cuda` / `--sm` / `--force` / `--json`），强化 HTTPS/SSRF 校验、双栈 IPv4 回退与原子落盘。
- **权重与 LoRA 转换工具同步扩展：** `scripts/qf_checkpoint_convert.py` 扩展支持全部 13 大 Transformer 家族与 4D/5D 通用 VAE `int8_tensorwise` + `--verify`，`scripts/qf_lora_convert.py` 同步覆盖全部新模型家族。

<details><summary>历史版本与第三方致谢（详见 CHANGELOG.md）</summary>
  <ul>
    <li><strong>Engine 0.0.26 · Plugin 0.0.20：</strong> 多 SM 核函数加速、带 ComfyUI 进度条与机械硬盘预读保护的并行冷加载、6–24 GB 显卡 <code>&gt;=90%</code> 显存利用与零 OOM、Windows 热启动 WDDM 余量与 <code>POST /free</code> 孤立显存回收、<code>&gt;512</code> 高秩 LoRA 原生支持、一键 <code>refs_speedup</code> 与独立 <code>QuantFuncConditionSelect</code>，以及 4 步 MiniMax-H3（<code>1+3</code>）工作流与 <code>qf_layout=6</code> 无感迁移。</li>
    <li><strong>Engine 0.0.25 · Plugin 0.0.14–0.0.19：</strong> 全部 8 份 MiniMax-H3 视频示例工作流切换官方 <code>INT8 ConvRot</code> 并为 4 份非 6 步工作流接入 LightX2V 4 步 LoRA（<code>0.0.19</code>）；全系默认关闭 <code>pinned_memory</code> 与 <code>QF_AUTO_UPDATE=0</code> 离线控制（<code>0.0.18</code>）；新增独立转换工具 <code>scripts/qf_checkpoint_convert.py</code>（<code>0.0.17</code>）；极速按需加载 <code>QuantFunc Fast VAE</code>（<code>QuantFuncH3VAE</code>，<code>0.0.15</code>–<code>0.0.16</code>）；新增 <strong>MOSS-Image</strong> 与 <strong>MiniMax-H3-Image</strong>、<code>11/11</code> 全模型 <code>5.5 GiB</code> 零 OOM、Windows RTX 5060 Ti 提速最高 <strong>1.83×</strong> 及 LTX-2.5 音频优化（<code>0.0.14</code>）。</li>
    <li><strong>Engine 0.0.24 · Plugin 0.0.13：</strong> 四代 GPU 原生支持 ComfyUI 官方 <code>INT8 ConvRot</code>、<code>A8W4</code>（混合与非对称）与 SM120 <code>NVFP4</code>，覆盖全部 4 大模型系列（端到端 <strong>1.09×–4.26×</strong>、最高省 <strong>11.0 GiB</strong> 显存、<strong>17/17 GEMM</strong>、<strong>48/48 注意力</strong>），<strong>全程 100% 离线、无需 API Key</strong>；通过 <strong>6 GB+ 低显存流式实测</strong>（<code>2.19–3.61 GiB</code> 覆盖 Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV）；向后兼容 Plugin <code>0.0.08</code>–<code>0.0.12</code> 与 SDK <code>0.0.08</code>。</li>
    <li><strong>Engine 0.0.23 · Plugin 0.0.12：</strong> 内置 <code>QuantFuncH3LatentUpscale</code> 纯潜空间神经超分（<code>LBH 2D v1</code> + <code>two_stage_sharp</code>）、解码后自动清晰度增强与更高精度的时间步条件计算。</li>
    <li><strong>Plugin 0.0.11：</strong> 全部视频工作流接入 <code>QuantFuncVideoResolution</code> 与 <code>QuantFuncH3FlexScheduler</code>。</li>
    <li><strong>Plugin 0.0.10：</strong> 全平台统一 <code>sparse_attn</code> 档位（<code>off</code> / <code>quality</code> / <code>balanced</code> / <code>fast</code>）。</li>
    <li><strong>第三方致谢：</strong> <code>qf_h3_latent_upscaler.py</code> 结构改编自 <a href="https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler">LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler</a>（MIT），权重遵循 Apache-2.0。</li>
  </ul>
</details>

## 第三方模型许可与非关联声明

- **仅提供本地推理与加速代码（完整致谢清单）：** `ComfyUI-QuantFunc` 仅提供本地推理、加载与加速代码，不包含、不托管亦不分发任何受限第三方模型权重。全部集成组件的完整上游署名与许可说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)（涵盖 `PS-SR`、`Open-H3-Regenerate`、`LBH-123-AI Latent Upscaler`、`SeedVR2`、`RelayVSR`、`FlashVSR`、`TCDecoder` 与 `InsightFace`）。
- **严格非商用与既有免费模型之 4-bit 权重免费开放（`$0` 免订阅）：** 凡严格非商用上游协议模型（**Ideogram 4.6 dev**、**Bria FIBO 2.0 / 1.5**、**Qwen-Image-2.1**、**FLUX.2 `[dev]` / `[klein]` 9B** 及早期 **FLUX.1 `[dev]` / `Kontext-dev`**）及既有社区免费权重（**Krea-2**、**LTX-2.5**），其单卡官方权重与对应 4-bit 权重均**100% 免费（`$0`）开放使用、永不收费、无需订阅、纯离线零校验且零主机名采集**（商用用户须遵守各上游模型原许可协议）。付费订阅（**`QuantFunc Pro 4-bit`** 与 **多卡并行推理**）仅适用于商业可授权的 Pro 4-bit 模型（如 **MiniMax-H3** 与 **MOSS-Image**，以及在符合上游营收门槛下可纳入商业授权的 **FLUX.3 Image**）及多卡并行（`world_size > 1`）工作负载。
- **完整第三方模型上游许可分类披露：**
  - **严格非商用上游协议模型（4 大核心系列）** *（QuantFunc INT4 权重永久免费 `$0` 使用，无需订阅，绝不商业付费；任何商业用途须另行直接向各自上游权利人获取商业授权）*：**Ideogram 4.6 dev**（Ideogram 4.6 非商业许可；官方 BYO）、**Bria FIBO 2.0 / 1.5**（Bria FIBO 非商业许可）、**Qwen-Image-2.1**（Qwen Research License 仅限研究非商），以及 **FLUX.2 `[dev]` / FLUX.2 `[klein]` 9B**（含早期 **FLUX.1 `[dev]` / `Kontext-dev`**，遵循 FLUX `[dev]` 非商业许可）。
  - **营收门槛社区许可模型** *（在符合各自上游营收门槛与合规条款下可依法商业授权）*：**FLUX.3 Image**（FLUX Kommunity License，`< $5M` 年营收门槛）、**MiniMax-H3 / MiniMax-H3-Image**（MiniMax-H3 Community License，`< $20M` 门槛及 EU/UK/KR/US 地域与合规条款）、**LTX-2.5**（LTX-2 Community License，`< $10M` 年营收门槛 — 既有 QuantFunc INT4 免费 `$0`），以及 **Krea-2**（`< $1M` 年营收且 `<50` 席位门槛 — 既有 QuantFunc INT4 免费 `$0`）。
  - **宽松 Apache-2.0 许可模型**：**MOSS-Image**、**FLUX.2 [klein] 4B**、**Qwen-Image / Qwen-Image-2512 / Qwen-Image-Edit-2511**、**Wan 2.2**、**Z-Image**、**PS-SR**、**SeedVR2**、**RelayVSR** 与 **FlashVSR**。
  - **InsightFace 预训练权重（`qf_face_detect.py` / `qf_face_id.py` / `qf_region_refine.py`）**：InsightFace 源码采用 **MIT** 协议，但其默认预训练 ONNX 权重（`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G 与 `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`）严格仅限**非商业研究用途（Non-Commercial Research Only）**；商业生产场景请获取上游商业授权、替换为商用授权权重，或切换内置 256 维 OKLab 服饰/顺序匹配模式。
- **非关联声明（Non-Affiliation）：** `ComfyUI-QuantFunc` 及 QuantFunc 与上述所有第三方模型及工具提供方（包括 **Ideogram AI, Inc.**）不存在任何隶属、背书、合作或赞助关系。所有第三方产品名称、模型名称与商标均归各自权利人所有。

## 社区与交流

[Discord](https://discord.gg/jCp9TpFWcn) · [官网](https://www.quantfunc.com/) · [文档](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [评测方法](https://www.quantfunc.com/methodology) · [引擎发布](https://releases.quantfunc.com) · [条款](https://www.quantfunc.com/terms) · [隐私](https://www.quantfunc.com/privacy) · [许可](LICENSE)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="微信群">
</div>
