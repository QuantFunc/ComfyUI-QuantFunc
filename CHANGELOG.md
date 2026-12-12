# Changelog / 更新日志

All notable changes to `ComfyUI-QuantFunc` are documented in this file.
本文件记录 `ComfyUI-QuantFunc` 的主要版本更新内容。

---

## [0.0.21] - 2026-12-12 (Engine 0.0.27)

### English
- **7 New Diffusion Model Families (13 Total):** Added native ComfyUI loaders, safetensors header verification, and presets across SM75/SM86/SM89/SM120 for **FLUX.2** (`QuantFuncFlux2Loader`: Klein 4B/9B & Dev 32B), **FLUX.3 Image** (`QuantFuncFlux3Loader`: 5.6B Base & Distilled), **Qwen-Image / Qwen-Image-Edit 60L** (`QuantFuncQwenImageLoader`: `2512`/`2511`/`2509`/Layered), **Wan 2.2 ONLY** (`QuantFuncWan22Loader`: A14B T2V/I2V dual experts & TI2V-5B 48ch; rejects Wan 2.1/CLIP-I2V/VACE), **Ideogram 4.6 dev** (`QuantFuncIdeogram46Loader` + `QuantFuncIdeogram46Scheduler`: 12-step CFG-free; rejects legacy 4.0), **Z-Image** (`QuantFuncZImageLoader`: Turbo/Base/Omni with `refs_speedup`), and **FIBO 2.0** (`QuantFuncFibo2Loader`: `dev` + 4-step `edit-turbo`).
- **Universal Fast VAE (`QuantFuncFastVAE`):** Added **`QuantFunc Universal Fast VAE`** (`QuantFuncFastVAE`) with a single `vae_name` file selector (matching stock `VAELoader` / `QuantFuncH3VAE` with the built-in default optimal acceleration recipe and zero manual tuning), accelerating 2D & 3D Conv-ResNet VAEs (`flux2-vae`, `ae.safetensors`, `qwen_image_vae`, `wan_2.1_vae`, `wan2.2_vae`, and MiniMax-H3 video/image VAEs) for decode and optional native encode with transparent PyTorch fallback, while preserving legacy **`QuantFunc Fast VAE`** (`QuantFuncH3VAE`) for backward compatibility.
- **Standalone & In-Workflow FaceRefine Post-Processing & Far-to-Close Consistency:** Added decoupled **`QuantFuncFaceDetect`** (`2.5g_bnkps.onnx` SCRFD-2.5G ONNX default, hard-cut `shot_cut_detect` with multi-shot `v2` tracks, 5-point geometry gating, zero automatic downloads) -> **`QuantFuncRegionRefine`** (no redundant `enabled` switch, zero-copy empty-track pass-through, `adaptive_denoise`, same-video & optional `ref_images` `identity_anchor`, model-aligned temporal chunking, lighting lock, and `de_shine`; default `steps = 2`, `denoise = 0.35`, `chunk_frames = 260`), shipped both in 2 standalone workflows (`QuantFunc-FaceRefine-Video.json` with lossless `audio`/`fps`/`bit_depth`/`color_space` pass-through & `QuantFunc-FaceRefine-Image.json` with lossless RGBA alpha) and as an optional default-muted (`mode: 2`) single-chain group inside all 8 MiniMax-H3 video generation workflows (reusing existing loaders, `QuantFuncFastVAE`, conditioning, and audio with zero overhead when muted).
- **4-SM × 13-Model Verified End-to-End Benchmarks:** Published full 4-architecture (**SM120 RTX PRO 6000 / SM89 L40S / SM86 A10G / SM75 T4 16 GB**) warm end-to-end (DiT + `QuantFuncFastVAE`) measurements vs Stock ComfyUI across all 4 published `QuantFunc INT4` families (`1.26×–5.20×` E2E) and newly supported model families (`1.10×–11.30×` E2E; `QuantFunc INT4` coming soon).
- **Zero-Restart H3 Progressive Sampling & FP32 2D/3D Latent Upscaler:** Added **`QuantFuncH3ProgressiveSampler`** for single-stream zero-restart audio double-sampling across all 4 MiniMax-H3 double-sampling workflows (`2+2` 4-step with `curved_4step` and `3+3` Flex 6-step), and upgraded **`QuantFuncH3LatentUpscale`** to FP32 execution with automatic 2D & 3D temporal upscaling checkpoints (`sharpness = 1`).
- **Audio Reference `refs_speedup` & Bidirectional Audio/Video Isolation:** Extended `refs_speedup` and `QuantFuncConditionSelect` (`reference_audio`, dynamic `reference_audio_2..N`, `custom_audio_keep_mask`) to support audio reference compression via `native_audio` (spectral-flux + energy scoring matching SDK `0.1.8`) with strict bidirectional audio/video isolation so audio reference selection never perturbs video reference tokens.
- **16 New Generation + 2 Standalone FaceRefine Workflows (38 Total):** Shipped ready-to-run T2I, Multi-Ref Edit, and Video generation workflows across all 13 model families (36 generation workflows — with an optional default-muted `mode: 2` single-chain FaceRefine group on the 8 MiniMax-H3 video workflows and the other 28 generation workflows untouched — plus 2 standalone FaceRefine post-processing workflows = 38 total), wired with `QuantFuncFastVAE` on all 37 supported workflows, `qf_layout=7` 5-control runtime acceleration across all 13 loaders, and `refs_speedup = True` on all 20 reference-conditioned workflows.
- **Dual-Transformer Zero-Stall Weight Handoff:** Added host-backup warm-cache accounting and automatic `release_on_last_step` handoff for multi-transformer pipelines (such as Wan 2.2 14B High+Low experts), eliminating redundant reloads when switching experts mid-run.
- **Zero Background Auto-Pull & Manual `update.py` CLI:** Removed all startup/background engine auto-download threads (`start_engine_install`); added cross-platform two-phase `update.py` (`--check`, `--dry-run`, `--engine-only`, `--git-only`, `--source`, `--base-url`, `--allow-private-mirror`, `--cuda`, `--sm`, `--force`, `--json`) with HTTPS/SSRF hardening, dual-stack IPv4 fallback, `HTTPS_PROXY` tunnel verification, and atomic file replacement.
- **Converter Expansion:** Extended `scripts/qf_checkpoint_convert.py` to all 13 Transformer families + 4D/5D Conv-ResNet VAE `int8_tensorwise` (`convrot=false`) + `--verify`, and updated `scripts/qf_lora_convert.py` for all new families.

### 简体中文
- **新增 7 大扩散模型系列（全系共 13 大系列）：** 跨 SM75/SM86/SM89/SM120 新增原生 ComfyUI 加载器、safetensors 头部校验与预设：**FLUX.2**（`QuantFuncFlux2Loader`：Klein 4B/9B 与 Dev 32B）、**FLUX.3 Image**（`QuantFuncFlux3Loader`：5.6B Base 与蒸馏版）、**Qwen-Image / Qwen-Image-Edit 60L**（`QuantFuncQwenImageLoader`：`2512`/`2511`/`2509`/Layered）、**Wan 2.2 专用**（`QuantFuncWan22Loader`：A14B 高/低噪双专家 T2V/I2V 与 TI2V-5B 48ch，拒绝 Wan 2.1/CLIP-I2V/VACE）、**Ideogram 4.6 dev**（`QuantFuncIdeogram46Loader` + `QuantFuncIdeogram46Scheduler`：12 步免 CFG，拒绝旧版 4.0）、**Z-Image**（`QuantFuncZImageLoader`：Turbo/Base/Omni 含 `refs_speedup`）与 **FIBO 2.0**（`QuantFuncFibo2Loader`：`dev` 与 4 步 `edit-turbo`）。
- **通用高速 VAE（`QuantFuncFastVAE`）：** 新增 **`QuantFunc Universal Fast VAE`**（`QuantFuncFastVAE`），仅保留单一 `vae_name` 下拉框（与原生 `VAELoader` / `QuantFuncH3VAE` 体验一致，内置默认最优加速配方、无需手动调参），自动检测并加速 2D/3D 通用 Conv-ResNet VAE（`flux2-vae`、`ae.safetensors`、`qwen_image_vae`、`wan_2.1_vae`、`wan2.2_vae` 及 MiniMax-H3 视频/图像 VAE）解码与可选原生编码，遇未支持 VAE 透明回退原生 PyTorch；同时保留 **`QuantFunc Fast VAE`**（`QuantFuncH3VAE`）以兼容历史工作流。
- **独立与工作流内按需人脸精修及远近景一致性：** 新增解耦式 **`QuantFuncFaceDetect`**（默认纯 ONNX `2.5g_bnkps.onnx` SCRFD-2.5G、硬切分镜 `shot_cut_detect` 与多镜 `v2` 轨迹、5 点几何门控，零自动下载）→ **`QuantFuncRegionRefine`**（移除冗余 `enabled` 开关、空轨零拷贝直通、自适应降噪 `adaptive_denoise`、同视频与可选 `ref_images` 身份锚定 `identity_anchor`、按模型时域分块、低频光照锁与 `de_shine`；工作流默认 `steps = 2`、`denoise = 0.35`、`chunk_frames = 260`），既提供 2 份独立后处理工作流（`QuantFunc-FaceRefine-Video.json` 无损保留 `audio`/`fps`/`bit_depth`/`color_space`，`QuantFunc-FaceRefine-Image.json` 无损保留 RGBA 透明通道），又在全部 8 份 MiniMax-H3 视频生成工作流右侧融合默认静音（`mode: 2`）单链路按需修脸分组（100% 复用既有 Loader、`QuantFuncFastVAE`、条件与音轨，日常运行零开销）。
- **全 13 大模型 × 四代 GPU（SM75/SM86/SM89/SM120）真机端到端实测：** 公布 **RTX PRO 6000 (SM120) / L40S (SM89) / A10G (SM86) / T4 16 GB (SM75)** 全四平台端到端（DiT + `QuantFuncFastVAE`）对比 Stock ComfyUI 实测数据，4 款已发布 `QuantFunc INT4` 模型端到端提速 `1.26×–5.20×`，其余新增模型家族端到端提速 `1.10×–11.30×`（对应 `QuantFunc INT4` 敬请期待）。
- **无重启渐进双采与 FP32 2D/3D 潜空间超分：** 新增 **`QuantFuncH3ProgressiveSampler`** 赋能全部 4 份 MiniMax-H3 双采工作流（4 步 `2+2` 配合 `curved_4step` 与 Flex 6 步 `3+3`）单流无重启音频衔接；**`QuantFuncH3LatentUpscale`** 升级为 FP32 执行并自动识别 2D/3D 时域超分权重（默认 `sharpness = 1`）。
- **音频参考 `refs_speedup` 与双向音视频严格隔离：** 扩展 `refs_speedup` 与 `QuantFuncConditionSelect`（新增 `reference_audio`、动态 `reference_audio_2..N`、`custom_audio_keep_mask`），通过与 SDK `0.1.8` 对齐的 `native_audio` 频谱变化 + 能量评分器实现音频参考条件压缩，并保证音视频掩码双向零污染隔离。
- **新增 16 份生成 + 2 份独立人脸精修工作流（全仓共 38 份）：** 完整覆盖全部 13 大模型系列的 36 份生成工作流（其中 8 份 MiniMax-H3 视频内置默认静音 `mode: 2` 按需修脸分组，其余 28 份生成工作流保持未触碰）及 2 份独立人脸精修工作流（共 38 份），37 份支持工作流统一接入 `QuantFuncFastVAE`，全 13 款加载器支持 `qf_layout=7` 五大加速控件，全部 20 份参考条件工作流默认开启 `refs_speedup = True`。
- **双 Transformer 零停顿显存交接：** 为多主干协同场景（如 Wan 2.2 14B 高/低噪双专家）新增暖缓存显存记账与自动末步显存交接，避免单次运行内切换主干时的重复加载。
- **彻底取消后台自动拉取 + 手动 `update.py` 工具：** 移除所有启动期/后台自动下载逻辑（`start_engine_install`），提供跨平台两阶段手动更新脚本 `update.py`（支持 `--check` / `--dry-run` / `--engine-only` / `--git-only` / `--source` / `--base-url` / `--allow-private-mirror` / `--cuda` / `--sm` / `--force` / `--json`），强化 HTTPS/SSRF 校验、双栈 IPv4 回退、`HTTPS_PROXY` 隧道校验与原子落盘。
- **权重与 LoRA 转换工具扩展：** `scripts/qf_checkpoint_convert.py` 扩展支持全部 13 大 Transformer 家族与 4D/5D 通用 VAE `int8_tensorwise`（`convrot=false`）+ `--verify`，`scripts/qf_lora_convert.py` 同步覆盖全部新模型家族。

---

## [0.0.20] - 2026-12-11 (Engine 0.0.26)

### English
- **Engine `0.0.26` Unified Upgrade:** Faster multi-SM kernels, parallel cold loading with ComfyUI progress bar and HDD rotational prefetch guard, universal `>=90%` VRAM utilization across 6–24 GB GPUs with zero OOM, Windows warm-start WDDM margin and `POST /free` orphan VRAM reclaim, and native support for high-rank `>512` LoRAs (such as Pika 4-step fused `rank=768` LoRAs).
- **One-Switch Reference Acceleration (`refs_speedup`) & `QuantFuncConditionSelect`:** Added loader `refs_speedup` across `MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, and `MOSS-Image` (exact wiring-order auto-binding, stage/step-aware adaptive dense tail, GPU-accelerated `native_mb` with bounded LRU cache), plus standalone `QuantFuncConditionSelect` (1–16 dynamic auto-growing reference slots overriding the loader switch when connected).
- **4-Step MiniMax-H3 Workflows (`1+3`) & `qf_layout=6` Migration:** Renamed the 4-step MiniMax-H3 workflows (`QuantFunc-MiniMaxH3-{fl2va,ref2va}-4step{,-double-sampling}.json`) with `1+3` low-res 1-step double sampling and enabled `refs_speedup=True` across all 13 reference-conditioned workflows (`qf_layout=6` seamless migration).
- **Compatibility:** Engine `0.0.26` ships hardened Linux (Ubuntu 22.04+ `cu12`/`cu13`) and Windows (`cu12`/`cu13`) binaries for SM75/SM86/SM89/SM120 (SM120 built with NVCC 13.2.86 for native 4-bit execution on R615+/R620+ drivers); backward compatible with Plugin `0.0.08`–`0.0.20` and SDK `0.0.08`+.

### 简体中文
- **Engine `0.0.26` 全面升级：** 进一步提升全多 SM 核函数速度，新增带 ComfyUI 进度条与机械硬盘（HDD）旋转盘预读保护的并行冷加载，实现 6–24 GB 全系列显卡 `>=90%` 显存利用率与零 OOM，补齐 Windows 热启动 WDDM 安全余量保护与 `POST /free` 孤立显存回收，并原生支持 `>512` 高秩 LoRA（如 Pika 4 步融合 `rank=768` LoRA）。
- **加载器一键参考加速（`refs_speedup`）与 `QuantFuncConditionSelect`：** 为 `MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1` 与 `MOSS-Image` 加载器新增 `refs_speedup` 一键参考条件加速开关（按参考连线顺序精确自动绑定、阶段与步数自适应稠密尾步、带有限容量 LRU 缓存的 GPU 加速 `native_mb`），并提供独立 `QuantFuncConditionSelect` 节点（1–16 动态自增长参考槽位，串联后自动覆盖加载器开关）。
- **4 步 MiniMax-H3 工作流（`1+3`）与 `qf_layout=6` 无缝迁移：** 4 步 MiniMax-H3 示例工作流更名为 `QuantFunc-MiniMaxH3-{fl2va,ref2va}-4step{,-double-sampling}.json`（双采升级为低分 1 步 + 高分 3 步），全部 13 份参考条件工作流默认开启 `refs_speedup=True` 并支持 `qf_layout=6` 无感迁移。
- **兼容性：** Engine `0.0.26` 提供加固版 Linux（Ubuntu 22.04+ `cu12`/`cu13`）与 Windows（`cu12`/`cu13`）双平台二进制，覆盖 SM75/SM86/SM89/SM120（SM120 基于 NVCC 13.2.86 构建，在 R615+/R620+ 驱动上支持原生 4-bit 加速）；持续兼容 Plugin `0.0.08`–`0.0.20` 与 SDK `0.0.08`+。

---

## [0.0.19] - 2026-12-09 (Engine 0.0.25)

### English
- **MiniMax-H3 Official `INT8 ConvRot` Default Across All 8 Video Workflows:** Switched all 8 shipped MiniMax-H3 video example workflows (4 FL2VA + 4 Ref2VA, both single-stage and double-sampling, including Flex 6-step) to official `Comfy-Org/MiniMax-H3` `INT8 ConvRot` checkpoints (`minimax_h3_fl2va_pruned_int8_convrot.safetensors` / `minimax_h3_ref2va_pruned_int8_convrot.safetensors`) for 100% offline, zero-API-key execution while keeping `QuantFunc Fast VAE` (`QuantFuncH3VAE`) and `pinned_memory=False`.
- **LightX2V 4-Step LoRA on All 4 Non-6-Step Workflows:** Wired active `QuantFuncNativeLoRA` (`strength=1.0`) with the latest official LightX2V 4-step 768p ComfyUI BF16 LoRAs (`minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` / `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`, with `Comfy-Org/MiniMax-H3` `v1.0`/`v0.1` 4-step ComfyUI LoRAs also drop-in compatible), unified to 4-step (`BasicScheduler (simple)` + `res_multistep`, `2+2` split on two-stage) and `block_cache=0.0`.
- **Compatibility:** Reuses Engine `0.0.25` (no engine re-download needed if already installed); compatible with Plugin `0.0.08`–`0.0.19` and SDK `0.0.08`+.

### 简体中文
- **全部 8 份 MiniMax-H3 视频示例工作流底模统一切换官方 `INT8 ConvRot`：** 全部 8 份 MiniMax-H3 视频工作流（4 份 FL2VA + 4 份 Ref2VA，涵盖单采、双采及 Flex 6 步）统一默认采用 `Comfy-Org/MiniMax-H3` 官方 `INT8 ConvRot` 权重（`minimax_h3_fl2va_pruned_int8_convrot.safetensors` / `minimax_h3_ref2va_pruned_int8_convrot.safetensors`），100% 离线免 API Key 即开即用，同时保持 `QuantFunc Fast VAE`（`QuantFuncH3VAE`）与 `pinned_memory=False`。
- **全部 4 份非 6 步工作流默认接入 LightX2V 4 步 LoRA：** 通过激活态 `QuantFuncNativeLoRA`（`strength=1.0`）挂载最新官方 LightX2V 4 步 768p ComfyUI BF16 LoRA（`minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors` / `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`，`Comfy-Org/MiniMax-H3` 的 `v1.0`/`v0.1` 同款 4 步 LoRA 亦即插即用），统一为 4 步采样（`BasicScheduler (simple)` + `res_multistep`，双采 `2+2` 步）与 `block_cache=0.0`。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；持续兼容 Plugin `0.0.08`–`0.0.19` 与 SDK `0.0.08`+。

---

## [0.0.18] - 2026-12-09 (Engine 0.0.25)

### English
- **Unified `pinned_memory=False` Default Across All Loaders & Workflows:** Standardized `pinned_memory` to `False` by default across all 6 model loaders (including `QuantFuncLTXLoader`, Python `INPUT_TYPES` / `load()`, and frontend layout migration `web/quantfunc_loader_layout.js`) as well as all 20 shipped example workflows, preventing unnecessary host-memory locking while keeping manual toggle support for low-VRAM streaming.
- **MiniMax-H3 Fast VAE Default & Optional Lightweight Note:** Verified `QuantFunc Fast VAE` (`QuantFuncH3VAE`) stays active across all 10 MiniMax workflows with `minimax_h3_video_vae_int8_convrot.safetensors` preserved as the default video VAE across all 8 video workflows, and documented optional lightweight `minimax-h3-fast-vae-int8.safetensors` (`QuantFunc/Minimax-H3-Quantfunc-4bit`) in all 8 MiniMax-H3 video workflow notes.
- **Offline Startup Control & Documentation Normalization:** Includes `QF_AUTO_UPDATE=0` offline startup opt-out and public documentation updates across the repository.
- **Compatibility:** Reuses Engine `0.0.25` (no engine re-download needed if already installed); compatible with Plugin `0.0.08`–`0.0.18` and SDK `0.0.08`+.

### 简体中文
- **全系加载器与示例工作流统一默认关闭 `pinned_memory`（`False`）：** 将全部 6 个模型加载器（含 `QuantFuncLTXLoader`、Python 端 `INPUT_TYPES` / `load()` 与前端布局迁移 `web/quantfunc_loader_layout.js`）以及全部 20 份示例工作流统一默认设为 `pinned_memory=False`，避免不必要的系统锁页内存占用；低显存流式场景仍可手动开启。
- **MiniMax-H3 Fast VAE 默认配置与可选轻量权重说明：** 保持全部 10 份 MiniMax 工作流启用 `QuantFunc Fast VAE`（`QuantFuncH3VAE`），8 份视频工作流默认权重严格保留官方 `minimax_h3_video_vae_int8_convrot.safetensors`，并在全部 8 份 MiniMax-H3 视频工作流说明中补充标注支持可选轻量加速权重 `minimax-h3-fast-vae-int8.safetensors`（可从 `QuantFunc/Minimax-H3-Quantfunc-4bit` 下载）。
- **离线启动控制与文档规范化：** 包含 `QF_AUTO_UPDATE=0` 离线启动控制与公开仓库文档规范化更新。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；持续兼容 Plugin `0.0.08`–`0.0.18` 与 SDK `0.0.08`+。

---

## [0.0.17] - 2026-12-09 (Engine 0.0.25)

### English
- **Standalone `INT8 ConvRot` Checkpoint Converter & Inspector (`scripts/qf_checkpoint_convert.py`, [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md)):**
  - **Zero-Dependency 1 ms Header Inspection (`--inspect` / `--inspect --json`):** Diagnoses checkpoint family, format, wrapper prefixes, and quantizable slot plan using Python standard library only (zero `torch`, zero writes), failing closed on unsupported formats or bare `INT8` weights missing rotation metadata.
  - **BF16 / FP16 / FP32 & FP8 → Canonical `INT8 ConvRot`:** Converts floating-point and `FP8` checkpoints (all 5 scale layouts, per-layer `.comfy_quant`, raw `FP8`) across all 8 QuantFunc families (`krea2`, `ltx2`, `ltx2-connectors`, `minimax-h3`, `minimax-h3-image`, `qwenimage21`, `moss-image`, `h3-video-vae`) into canonical `INT8 ConvRot` (`groupsize=256`, strictly positive `F32 [N, 1]` scales, canonical 72-byte `.comfy_quant`, zero `FP8` residuals) while preserving must-stay-dense layers.
  - **Automatic Community `INT8` Dialect Normalization:** Performs 100% bit-exact lossless repack for `gs=256` community `INT8 ConvRot` dialects, automatically unrotates/re-rotates unrotated or other power-of-4 `convrot_groupsize` dialects, and supports explicit `--assume-unrotated` / `--assume-rotated-gs256` flags for bare `INT8` checkpoints.
  - **Safe Streaming & Verification:** Row-chunked streaming on CPU or CUDA (`--device auto|cuda|cpu`), built-in header/scale self-checks, optional `--verify` numerical verification before atomic publish, and clean signal cleanup.
- **Compatibility:** Reuses Engine `0.0.25` (no engine re-download needed if already installed); compatible with Plugin `0.0.08`–`0.0.17` and SDK `0.0.08`+.

### 简体中文
- **新增独立 `INT8 ConvRot` 权重诊断与转换工具（`scripts/qf_checkpoint_convert.py`，详见 [`docs/checkpoint-convert.md`](docs/checkpoint-convert.md)）：**
  - **零依赖 1 ms 头部体检（`--inspect` / `--inspect --json`）：** 仅用 Python 标准库（**零 `torch`、零写盘**）快速识别模型家族、输入格式、外层前缀与转换方案，遇不兼容格式或缺失旋转元数据的裸 `INT8` 自动 fail-closed 拒载。
  - **BF16 / FP16 / FP32 浮点与 FP8 → 标准 `INT8 ConvRot`：** 支持全部 8 个 QuantFunc 家族（`krea2`、`ltx2`、`ltx2-connectors`、`minimax-h3`、`minimax-h3-image`、`qwenimage21`、`moss-image`、`h3-video-vae`），将浮点及各类 `FP8` 权重（5 种 scale 布局、逐层 `.comfy_quant`、raw `FP8`）流式转换为统一标准 `INT8 ConvRot`（`groupsize=256`、严格正 `F32 [N, 1]` scale、72 字节标准 `.comfy_quant`、零 `FP8` 残留），自动保护必保稠密层。
  - **社区非标 `INT8` 方言自动规范化：** 已按 `gs=256` 旋转但元数据/scale/前缀非标的方言自动走 **100% 比特无损重打包**；未旋转或其它 4 的幂 `convrot_groupsize` 方言自动反旋转并重定量化至 `gs=256`；裸 `INT8` 支持显式 `--assume-unrotated` / `--assume-rotated-gs256` 声明。
  - **安全流式执行与数值自检：** 支持 CPU / CUDA 流式分块（`--device auto|cuda|cpu`）、内置头结构与正 scale 自检、原子写盘前可选 `--verify` 双路径数值校验及中断清理。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；持续兼容 Plugin `0.0.08`–`0.0.17` 与 SDK `0.0.08`+。

---

## [0.0.16] - 2026-12-08 (Engine 0.0.25)

### English
- **Instant On-Demand VAE Loading (`QuantFunc Fast VAE`):** Loading a MiniMax-H3 video or image VAE node no longer allocates GPU memory up front — `0 B` VRAM used until decoding actually starts, keeping more headroom for text encoding and sampling. Repeated runs reuse the loaded VAE seamlessly (`~11–16 ms` node return on warm hit).
- **Lower CPU Memory & Cleaner VRAM Release:** Reference-image encoding now reads only the needed weights instead of loading the entire checkpoint into CPU RAM; unloading releases VRAM cleanly to `0 B` across repeated runs with identical output upon reload.
- **Safer Default (`pinned_memory` Off):** `pinned_memory` defaults to `False` across VAE loading to avoid unnecessary host-memory pinning.
- **Compatibility:** Reuses Engine `0.0.25` (no engine re-download needed if already installed); keeps the clean single-dropdown `QuantFunc Fast VAE` node (`QuantFuncH3VAE`); compatible with Plugin `0.0.08`–`0.0.16` and SDK `0.0.08`+.

### 简体中文
- **VAE 极速按需加载（`QuantFunc Fast VAE`）：** 加载节点不再提前占用显存（解码前 **`0 B`** 显存占用），为文本编码与采样留出更充裕显存空间；同配置重复运行自动热复用（实测二次过节点仅约 **`11–16 ms`**）。
- **更省内存 & 更干净的显存回收：** 参考图编码按需读取所需权重，不再整包读入 CPU 内存；多轮连续生成卸载后显存彻底归零、重载结果完全一致。
- **更稳妥的默认设置：** VAE 加载默认关闭 `pinned_memory`（`False`），避免不必要的锁页内存占用。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；保持极简单下拉框 `QuantFunc Fast VAE` 节点样式与旧工作流 100% 兼容；持续兼容 Plugin `0.0.08`–`0.0.16` 与 SDK `0.0.08`+。

---

## [0.0.15] - 2026-12-08 (Engine 0.0.25)

### English
- **Cleaner VAE Node Naming (`QuantFunc Fast VAE`):** Renamed the `QuantFuncH3VAE` node display name to **`QuantFunc Fast VAE`** (internal node ID `QuantFuncH3VAE` unchanged — 100% compatible with existing workflows), updated all 8 MiniMax-H3 video workflow titles to `QuantFunc Fast VAE (video)`, and refreshed workflow notes and docs.
- **Upgrade Tip:** Restart ComfyUI after updating the plugin to load newly added nodes. The new `MiniMax-H3-Image` and `MOSS-Image` workflows require a recent ComfyUI release (e.g., `v0.47.0`+) for their built-in conditioning and CLIP options.
- **Compatibility:** Reuses Engine `0.0.25` (no re-download needed if already installed); compatible with Plugin `0.0.08`–`0.0.15` and SDK `0.0.08`+.

### 简体中文
- **VAE 节点命名优化（`QuantFunc Fast VAE`）：** 将 `QuantFuncH3VAE` 节点显示名调整为 **`QuantFunc Fast VAE`**（内部节点 ID `QuantFuncH3VAE` 保持不变，100% 兼容既有工作流）；全部 8 个 MiniMax-H3 视频工作流标题同步更新为 `QuantFunc Fast VAE (video)`，并同步更新说明与文档。
- **升级提示：** 更新插件后请重启 ComfyUI 以加载新节点；`MiniMax-H3-Image` 与 `MOSS-Image` 工作流需配合较新版官方 ComfyUI（如 `v0.47.0`+）以支持对应内置节点。
- **兼容性：** 直接复用 Engine `0.0.25`（已安装无需重复下载）；持续兼容 Plugin `0.0.08`–`0.0.15` 与 SDK `0.0.08`+。

---

## [0.0.14] - 2026-12-08 (Engine 0.0.25)

### English
- **New Models (100% Offline, No API Key):** Added native support across RTX 20 / 30 / 40 / 50 series (`SM75` / `SM86` / `SM89` / `SM120`) for **MOSS-Image** and **MiniMax-H3-Image** (`INT8 ConvRot` / `A8W4`), with ready-to-use `t2i` and `edit` example workflows.
- **Faster MiniMax-H3 Video & Image VAE (`QuantFunc Fast VAE`):** Clean single-dropdown node matching official `VAELoader` style, wired into all 10 MiniMax workflows (audio VAE remains on stock `VAELoader`):
  - Fast MiniMax-H3 video VAE: **`1.31×–6.24×`** faster decode (`52.47–54.83 dB` PSNR vs untiled Python; **`3.18×–7.14×`**, `53.5–56.7 dB` vs tiled PyTorch).
  - Standard MiniMax-H3 video VAE: **`1.07×–1.33×`** faster decode (`52.72–55.75 dB` PSNR) with **`1.95×–2.15×` lower peak VRAM** vs untiled Python (**`3.19×–6.93×`** faster and **`2.7×–3.4×` lower VRAM** vs tiled PyTorch).
  - MiniMax-H3 image VAEs: **`54.77–71.5 dB`** PSNR with **`14.4%–19.0%` lower peak VRAM**, plus full VRAM release on unload and exact reload fidelity.
- **6 GB+ Low-VRAM & Higher Stability:** All `11/11` supported models — including 20 GB MiniMax-H3 + `1.87 GiB` LoRA — run without OOM at **`5.5 GiB`** free VRAM (saving up to **`4,207 MiB`** with zero quality loss). Repeated runs cleanly reclaim VRAM, mid-run cancellation responds in **`~0.27 s`**, and incompatible checkpoints fail cleanly before execution.
- **Faster End-to-End Inference (Lossless):** Verified speedups vs `0.0.24` on Windows RTX 5060 Ti 8 GB: MiniMax-H3 `A8W4` **`1.83×` (`−45.3%`)**, LTX-2.5 `INT8` **`1.21×` (`−17.1%`)**, MiniMax-H3 Flex 6-step 640p 124f **`1.13×` (`−11.7%`)**, and Qwen-Image-2.1 `INT8` **`1.12×` (`−10.9%`)**.
- **Cleaner Audio Quality:** Significantly improved LTX-2.5 and MiniMax-H3 audio fidelity under default `auto` / 4-bit settings — reducing 4-second speech error by **`65.6%`** (RTX 40-class / SM89), **`30.1%`** (RTX 50-class / SM120), and **`28.7%`** (RTX 20-class / SM75) with unchanged step speed.
- **Backward Compatibility:** Compatible with Plugin `0.0.08`–`0.0.14` and SDK `0.0.08`+.

### 简体中文
- **新增两大图像模型（100% 离线、无需 API Key）：** 覆盖 RTX 20 / 30 / 40 / 50 系列（`SM75` / `SM86` / `SM89` / `SM120`），原生支持 **MOSS-Image** 与 **MiniMax-H3-Image**（`INT8 ConvRot` / `A8W4`），配套提供文生图（`t2i`）与图像编辑（`edit`）示例工作流。
- **MiniMax-H3 视频与图像 VAE 全面提速降显存（`QuantFunc Fast VAE`）：** 采用对齐官方 `VAELoader` 的简洁单下拉框样式，已接入全部 10 个 MiniMax 工作流（音频 VAE 保持原生 `VAELoader`）：
  - 轻量视频 VAE：解码提速 **`1.31×–6.24×`**（`52.47–54.83 dB` PSNR，对比未分块 Python；对比分块 PyTorch 提速 **`3.18×–7.14×`**、`53.5–56.7 dB`）。
  - 标准视频 VAE：解码提速 **`1.07×–1.33×`**（`52.72–55.75 dB` PSNR），峰值显存降低 **`1.95×–2.15×`**（对比分块 PyTorch 提速 **`3.19×–6.93×`**、显存降低 **`2.7×–3.4×`**）。
  - 图像 VAE：保持 **`54.77–71.5 dB`** 高保真画质，峰值显存降低 **`14.4%–19.0%`**，卸载后显存彻底释放、重载结果完全一致。
- **6 GB+ 低显存稳跑与稳定性提升：** `11/11` 全系模型（含 20 GB MiniMax-H3 + `1.87 GiB` LoRA）在 **`5.5 GiB`** 可用显存下实测零 OOM（LoRA 场景最高省 **`4,207 MiB`** 显存且画质零损）；连续多次生成完整回收显存，中途取消响应约 **`0.27 s`**，异常权重提前清晰提示。
- **端到端无损提速：** Windows RTX 5060 Ti 8 GB 对比 `0.0.24` 实测：MiniMax-H3 `A8W4` **`1.83×`（耗时 `−45.3%`）**、LTX-2.5 `INT8` **`1.21×`（`−17.1%`）**、MiniMax-H3 Flex 6 步 640p 124 帧 **`1.13×`（`−11.7%`）**、Qwen-Image-2.1 `INT8` **`1.12×`（`−10.9%`）**。
- **音频质量显著提升：** 修复默认 `auto` / 4-bit 模式下的音质损失，LTX-2.5 4 秒人声误差分别降低 **`65.6%`**（SM89）、**`30.1%`**（SM120）、**`28.7%`**（SM75），同时生成速度基本持平。
- **向后兼容：** 持续兼容 Plugin `0.0.08`–`0.0.14` 与 SDK `0.0.08`+。

---

## [0.0.13] - 2026-12-06 (Engine 0.0.24)

### English
- Native support for official ComfyUI `INT8 ConvRot`, `A8W4`, and `NVFP4` checkpoints across **MiniMax-H3**, **LTX-2.5**, **Krea-2**, and **Qwen-Image-2.1** (**`1.09×–4.26×`** faster end-to-end, up to **`−11.0 GiB`** VRAM), 100% offline with zero API key; verified low-VRAM runs (`2.19–3.61 GiB` on Qwen-Image-2.1, Krea-2, and LTX-2.5 22B AV); compatible with Plugin `0.0.08`–`0.0.12` and SDK `0.0.08`+.

### 简体中文
- 四代 GPU 原生支持 ComfyUI 官方 `INT8 ConvRot`、`A8W4` 与 `NVFP4` 权重，覆盖 **MiniMax-H3**、**LTX-2.5**、**Krea-2** 与 **Qwen-Image-2.1**（端到端提速 **`1.09×–4.26×`**、最高省 **`11.0 GiB`** 显存），全程 100% 离线、无需 API Key；支持 6 GB+ 低显存运行（实测 `2.19–3.61 GiB`）；兼容 Plugin `0.0.08`–`0.0.12` 与 SDK `0.0.08`+。

---

## [0.0.12] - 2026-12-05 (Engine 0.0.23)

### English
- Added built-in `QuantFuncH3LatentUpscale` two-stage HD upscaling workflow support and noticeably sharper, cleaner MiniMax-H3 video output.

### 简体中文
- 内置 `QuantFuncH3LatentUpscale` 双阶段高清放大支持，MiniMax-H3 成片清晰度与细节表现显著提升。

---

## [0.0.11] - 2026-12-04

### English
- Added `QuantFuncVideoResolution` & `QuantFuncH3FlexScheduler` across all video workflows.

### 简体中文
- 全部视频工作流接入 `QuantFuncVideoResolution` 与 `QuantFuncH3FlexScheduler`。

---

## [0.0.10] - 2026-12-03

### English
- Unified `sparse_attn` presets (`off` / `quality` / `balanced` / `fast`) across RTX 20 / 30 / 40 / 50 series.

### 简体中文
- 全平台统一 `sparse_attn` 档位（`off` / `quality` / `balanced` / `fast`）。
