# Changelog / 更新日志

All notable changes to `ComfyUI-QuantFunc` are documented in this file.
本文件记录 `ComfyUI-QuantFunc` 的主要版本更新内容。

---

## [0.0.26] - 2026-12-28 (Engine 0.0.31)

### English
- **Cold-Start, Warm Inference & Native Multimodal `QuantFuncFastCLIP` Speedups:** Added native CUDA multimodal vision encoding and asynchronous preloading/warmup in `QuantFuncFastCLIP`, cutting MiniMax-H3 `1344×768` 362-frame audio-video cold start by **`14.0 s`** (`66.9 s → 52.9 s`) with **`38.9 s`** warm end-to-end generation on RTX PRO 6000, repeated-prompt encoding `< 0.2 s` (`0.03 s` on Windows RTX 3080 Ti), and `+3.5%` faster Windows MiniMax-H3 DiT inference over Engine `0.0.30`.
- **Adaptive Multi-Tier VRAM & Host-RAM Residency (`6 GB – 96 GB`, Linux & Windows WDDM):** Unified low-VRAM streaming, WDDM shared-memory spill protection, and host-RAM headroom guards (`96.5%–97.8%` active VRAM utilization on Windows WDDM `6G/8G/12G`, `95.4%–95.9%` on Linux `12G`, `0` OOM, `0.0 MiB` WDDM shared spill, and `0.0 MiB` VRAM drift on multi-model `POST /free` cycles).
- **Kandinsky ImageSR 2.0 (4B / Flash 2B) & Kandinsky 6.0 Video SR 2.0 Support:** Added `QuantFuncKandinskyImageSRLoader`, `QuantFuncKandinskyImageSRUpscale`, `QuantFuncKandinskyVideoSRLoader`, `QuantFuncKandinskyVideoSRUpscale`, shared per-family `NativeUpscalerPool` with auth/epoch isolation, strict wavelet color alignment, rational FPS & sample-exact audio trimming, model manifests, and 3 example workflows (`QuantFunc-Kandinsky-ImageSR-2.0.json`, `QuantFunc-Kandinsky-ImageSR-2.0-Flash.json`, `QuantFunc-Kandinsky-6.0-VSR-2.0.json`) targeting Engine `>= 0.0.31`.
- **SCAIL-2 (14B) Native Support & Workflows:** Added `QuantFuncScail2Loader`, model preset metadata, automatic checkpoint detection, LoRA family recognition, and 2 example workflows (`QuantFunc-SCAIL2-CharacterReplacement.json` and `QuantFunc-SCAIL2-Animation.json`) targeting Engine `>= 0.0.31`.
- **Signed-Manifest-Only Remote Engine Updates:** Retired the legacy unauthenticated remote manifest endpoint in the updater and Windows end-to-end installer helper; remote engine installs and updates strictly require a cryptographically signed manifest (`latest_manifest.json` / `<ver>/signed_manifest.json`), while explicit local or bundled `configs/engine_manifest.json` manifests remain supported for offline/pinned setups.
- **Key-Switch Auth & Session Refresh:** Ensured switching API keys refreshes active sessions and VAE auth state cleanly.
- **Streaming Video Export (`QuantFuncSaveVideo`), `QuantFuncH3LatentUpscale` Auto-Dtype Default & Local Read-Only Telemetry (`GET /quantfunc/telemetry`):** Added `QuantFuncSaveVideo` for bounded-chunk MP4 export (accepting `VIDEO` or direct `IMAGE` + `AUDIO` + `fps`, auto-probing `h264_nvenc` with `libx264` / PyAV fallback); switched `QuantFuncH3LatentUpscale` / `QuantFuncH3ProgressiveSampler` neural latent upscaling to `auto` dtype by default (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`); and added a local-only read-only `GET /quantfunc/telemetry` ComfyUI route (`device_id`, `format=json|summary`, `Cache-Control: no-store`, zero outbound network traffic).
- **Additive Engine `0.0.31` Session Options:** Added validated `ref_mask_flag` and `step_cache_diff_beta` session options with fail-closed version gating on older engines (`< 0.0.31`).
- **Engine Compatibility:** Targets Engine `0.0.31` (ABI v17 across `SM75` / `SM86` / `SM89` / `SM120`, Linux & Windows, CUDA 12/13; `configs/engine_manifest.json` synced with the signed Engine `0.0.31` release).

### 简体中文
- **冷启动、稳态推理与原生多模态 `QuantFuncFastCLIP` 全面提速：** 在 `QuantFuncFastCLIP` 中新增原生 CUDA 多模态视觉编码与异步预加载/预热机制，RTX PRO 6000 上 MiniMax-H3 `1344×768` 362 帧音视频冷启动直降 **`14.0 秒`**（`66.9 s → 52.9 s`）、稳态端到端达 **`38.9 秒`**；同提示词重复编码 `< 0.2 秒`（Windows RTX 3080 Ti `0.03 秒`）；Windows MiniMax-H3 DiT 较 Engine `0.0.30` 提速 **`+3.5%`**。
- **全显存档位（`6 GB – 96 GB`）自适应驻留与零泄漏稳定性（Linux & Windows WDDM）：** 统一低显存流式调度、Windows WDDM 共享内存零溢出保护与主机内存安全护栏（Windows WDDM `6G/8G/12G` 步中活跃显存利用率 `96.5%–97.8%`、Linux `12G` `95.4%–95.9%`、`0` OOM、`0.0 MiB` WDDM 共享溢出、多模型 `POST /free` 卸载漂移 `0.0 MiB`）。
- **新增 Kandinsky ImageSR 2.0（4B / Flash 2B）与 Kandinsky 6.0 Video SR 2.0 原生支持：** 新增 4 个超分加载/执行节点（`QuantFuncKandinskyImageSR*`、`QuantFuncKandinskyVideoSR*`）、共享多家族隔离 `NativeUpscalerPool`、精确小波色彩对齐、有理数帧率降采与样本级音轨同步裁剪、配置清单及 3 份示例工作流（`QuantFunc-Kandinsky-ImageSR-2.0.json`、`QuantFunc-Kandinsky-ImageSR-2.0-Flash.json`、`QuantFunc-Kandinsky-6.0-VSR-2.0.json`），要求 Engine `>= 0.0.31`。
- **新增 SCAIL-2（14B）原生支持与示例工作流：** 新增 `QuantFuncScail2Loader`、模型配置元数据、权重自动识别、LoRA 系列匹配及 2 份示例工作流（`QuantFunc-SCAIL2-CharacterReplacement.json` 与 `QuantFunc-SCAIL2-Animation.json`），要求 Engine `>= 0.0.31`。
- **远端引擎更新仅限签名清单：** 更新器与 Windows 端到端安装脚本下线旧版未签名远端清单端点，远端引擎安装与更新均要求经过加密验签的发布清单（`latest_manifest.json` / `<ver>/signed_manifest.json`），同时保留显式本地清单与随包 `configs/engine_manifest.json` 用于离线/固定清单场景。
- **切换密钥即时刷新：** 切换 API Key 时自动刷新活跃会话与 VAE 鉴权状态。
- **流式视频导出（`QuantFuncSaveVideo`）、`QuantFuncH3LatentUpscale` 默认自动精度与本地只读显存查询（`GET /quantfunc/telemetry`）：** 新增有界分块 MP4 导出节点 `QuantFuncSaveVideo`（兼容 `VIDEO` 或直接 `IMAGE` + `AUDIO` + `fps` 输入，自动探测 `h264_nvenc` 并回退 `libx264` / PyAV）；将 `QuantFuncH3LatentUpscale` / `QuantFuncH3ProgressiveSampler` 神经潜空间超分切换为默认自动精度（RTX 30 系列及以上显卡使用 BF16，较旧显卡与 CPU 使用 FP32，可用 `QF_UPSCALER_DTYPE=fp32` 覆盖）；新增仅在 ComfyUI 本地服务暴露的只读显存诊断端点 `GET /quantfunc/telemetry`（支持 `device_id`、`format=json|summary`，响应头含 `Cache-Control: no-store`，零外发网络请求）。
- **Engine `0.0.31` 增量会话选项：** 新增经校验的 `ref_mask_flag` 与 `step_cache_diff_beta` 会话选项，并在旧版引擎（`< 0.0.31`）上严格拒绝不兼容配置。
- **引擎兼容性：** 对应 Engine `0.0.31`（ABI v17，覆盖 `SM75` / `SM86` / `SM89` / `SM120`，Linux & Windows，CUDA 12/13；`configs/engine_manifest.json` 已随 Engine `0.0.31` 签名发布同步更新）。

---

## [0.0.25] - 2026-12-24 (Engine 0.0.30)

### English
- **MiniMax-H3-Image Native FastVAE (Encode + Decode):** Enabled full native CUDA VAE encoding and decoding for MiniMax-H3-Image checkpoints across `SM75` / `SM86` / `SM89` / `SM120`, with automatic sealed checkpoint detection, progressive low-VRAM OOM tile retry, and full parity against stock ComfyUI VAE.
- **Reference-Input Acceleration (`refs_speedup`) Across All Edit-Capable Models:** Added `refs_speedup` support to `QuantFuncLTXLoader` (with automatic `qf_layout: 10` historical workflow migration and full video + reference-audio provenance tracking across `LTXVImgToVideoInplace` and `LTXVReferenceAudio`) and unified cross-run reference state reset across all edit-capable loaders (`MiniMax-H3`, `MiniMax-H3-Image`, `LTX-2.5`, `Qwen-Image-2.1`, `Qwen-Image`, `MOSS-Image`, `FLUX.2`, `FLUX.3`, `Ideogram 4.6`, `Z-Image`, `FIBO 2.0`).
- **4-SM Performance Upgrades & `QuantFuncFastVAE` Orthogonal Python-API Controls:** Upgraded 4-bit inference speed and fine-detail clarity across `Krea-2-Turbo`, `Qwen-Image-2.1`, `LTX-2.5 22B`, and `MiniMax-H3-Image` (updating `QuantFuncH3Loader` default `refine_steps` from `0` to `2` and adding the `ends` `refine_step_anchor` option, while setting all 44 shipped example workflows uniformly to loader `refine_steps = 0` for maximum out-of-the-box speed, keeping the bare `QuantFuncH3ImageLoader` node default at `0` and `quality_enhance` workflow presets intact); added orthogonal Python-API `attention_mode` (`auto` / `fp16` / `bf16` / `int8` / `i4xi8` / `int4_pv8` / `int4` / `sparse`, default `"auto"`) and `sparse_attention` (`auto` / `on` / `off` / `true` / `false`, default `"auto"`, unsupported on LTX-2.5 VAEs) controls while keeping the ComfyUI `QuantFuncFastVAE` node UI streamlined (`vae_name` + `parallel_config`).
- **Multi-GPU Parallelism, `QuantFuncFastCLIP` 4-SM Acceleration, VRAM Hooks & `LTXVReferenceAudio` Fix:** Completed full Transformer + VAE multi-GPU parallel support, 4-SM `QuantFuncFastCLIP` acceleration, ComfyUI VRAM unload integration (`QuantFuncUnloadVRAM`) with improved T4 / low-VRAM multi-model stability and LoRA conversion diagnostics, and fixed `LTXVReferenceAudio` spoken voice fidelity in LTX-2.5.
- **Engine Compatibility:** Targets Engine `0.0.30` (ABI v17 across `SM75` / `SM86` / `SM89` / `SM120`, Linux & Windows, CUDA 12/13; `configs/engine_manifest.json` synced with the signed Engine `0.0.30` release).

### 简体中文
- **MiniMax-H3-Image 原生 FastVAE 全链路加速（编码 + 解码）：** 在 `SM75` / `SM86` / `SM89` / `SM120` 上打通 MiniMax-H3-Image 原生 CUDA VAE 编解码加速，支持封装权重自动识别、低显存 OOM 渐进分块重试，并与 ComfyUI 原生 VAE 保持画质一致。
- **全量编辑模型统一支持参考输入加速（`refs_speedup`）：** 为 `QuantFuncLTXLoader` 新增 `refs_speedup` 控件（附 `qf_layout: 10` 历史工作流无损迁移，并完整打通 `LTXVImgToVideoInplace` 视频与 `LTXVReferenceAudio` 参考音频溯源），同时统一全量支持编辑的加载器（`MiniMax-H3`、`MiniMax-H3-Image`、`LTX-2.5`、`Qwen-Image-2.1`、`Qwen-Image`、`MOSS-Image`、`FLUX.2`、`FLUX.3`、`Ideogram 4.6`、`Z-Image`、`FIBO 2.0`）跨次运行参考态清理与自动绑定。
- **全 4-SM 性能升级与 `QuantFuncFastVAE` 正交 Python API 选项：** 全面提升 `Krea-2-Turbo`、`Qwen-Image-2.1`、`LTX-2.5 22B` 与 `MiniMax-H3-Image` 在全四代 GPU 上的 4-bit 端到端速度与细节清晰度（`QuantFuncH3Loader` 默认 `refine_steps` 由 `0` 升至 `2`、新增 `ends` 锚点，同时全部 44 份开箱示例工作流统一将加载器 `refine_steps` 设为 `0` 以获得默认最快速度；`QuantFuncH3ImageLoader` 裸节点默认维持 `0`，并保留显式 `quality_enhance` 工作流预置）；在 Python API 侧新增正交的 `attention_mode`（`auto` / `fp16` / `bf16` / `int8` / `i4xi8` / `int4_pv8` / `int4` / `sparse`，默认 `"auto"`）与 `sparse_attention`（`auto` / `on` / `off` / `true` / `false`，默认 `"auto"`，LTX-2.5 VAE 不支持稀疏注意力）选项，同时保持 ComfyUI `QuantFuncFastVAE` 节点 UI 简洁（仅 `vae_name` + `parallel_config`）。
- **多卡并行、`QuantFuncFastCLIP` 全 4-SM 加速、显存卸载集成与 `LTXVReferenceAudio` 修复：** 补齐 Transformer + VAE 全栈多卡并行、全 4-SM `QuantFuncFastCLIP` 加速、ComfyUI 显存卸载节点 `QuantFuncUnloadVRAM` 与低显存多模型切换稳定性改进、LoRA 转换引导提示，以及 LTX-2.5 参考音频人声静音修复。
- **引擎兼容性：** 对应 Engine `0.0.30`（ABI v17，覆盖 `SM75` / `SM86` / `SM89` / `SM120`，Linux & Windows，CUDA 12/13；`configs/engine_manifest.json` 已随 Engine `0.0.30` 终版签名发布同步更新）。

---

## [0.0.24] - 2026-12-18 (Engine 0.0.29)

### English
- **Unified MiniMax-H3 Generation Sampler & Schedule (`lcm` + `standard`, All 8 Workflows):** Standardized all 8 MiniMax-H3 video generation workflows (`fl2va`/`ref2va` × `4step`/`flex-6step` × single/double-sampling) on `KSamplerSelect` = `lcm` and `QuantFuncH3FlexScheduler` `schedule = "standard"` (updating `ref2va-4step` from `res_multistep` + `simple`, `ref2va-4step-double-sampling` from `res_multistep`, and both Flex 6-step double-sampling workflows from `two_stage_sharp`), and updated `QuantFuncH3ProgressiveSampler`'s disconnected-`sigmas` fallback to `"standard"` for both 4-step (`split_step <= 2`) and 6-step (`split_step >= 3`).
- **3D Neural Latent Upscaler & Unified `2.0×` Ratio Across MiniMax-H3 Workflows (`672×384 -> 1344×768`):** Switched all 4 MiniMax-H3 double-sampling workflows to the FP32 3D temporal neural latent upscaler `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (`sharpness = 1`) with `QuantFuncVideoResolution` `upscale_ratio = 2.0` (`672×384 -> 1344×768`, updating cached Stage-1 sizes, `properties.models` download URLs, and bilingual `MarkdownNote` guidance), and aligned all 4 single-sampling MiniMax-H3 workflows' `QuantFuncVideoResolution` `upscale_ratio` to `2.0` (matching `QuantFuncVideoResolution`'s default `2.0`).
- **Engine Compatibility:** Pairs with live Engine `0.0.29` (ABI v17 across `SM75` / `SM86` / `SM89` / `SM120`, Linux & Windows, CUDA 12/13; no engine binary rebuild required).

### 简体中文
- **全 8 份 MiniMax-H3 生成工作流统一 `lcm` + `standard`：** 将全部 8 份 MiniMax-H3 音视频生成工作流（`fl2va`/`ref2va` × `4step`/`flex-6step` × 单采/双采）统一预置为 `KSamplerSelect = lcm` 与 `QuantFuncH3FlexScheduler`（`schedule = "standard"`；同步调整 `ref2va-4step` 由 `res_multistep` + `simple`、 `ref2va-4step-double-sampling` 由 `res_multistep`、以及两份 Flex 6 步双采工作流由 `two_stage_sharp` 统一切换至 `lcm` + `standard`），并将 `QuantFuncH3ProgressiveSampler` 断开 `sigmas` 时的内置回退调度统一改为 `"standard"`（4 步 `split_step <= 2` 与 6 步 `split_step >= 3` 一致）。
- **全 4 份 MiniMax-H3 双采工作流升级 3D 神经潜空间超分与 `2.0×` 倍率（`672×384 -> 1344×768`）：** 全部 4 份 MiniMax-H3 双采工作流统一采用 FP32 3D 时域神经潜空间超分权重 `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`（`sharpness = 1`）与 `QuantFuncVideoResolution` `upscale_ratio = 2.0`（`672×384 -> 1344×768`，同步更新 Stage 1 缓存尺寸、`properties.models` 下载链接及中英文 `MarkdownNote` 说明），并将全部 4 份单采 MiniMax-H3 工作流的 `QuantFuncVideoResolution` `upscale_ratio` 统一对齐为 `2.0`。
- **引擎兼容性：** 配套现网 Engine `0.0.29`（ABI v17，覆盖 `SM75` / `SM86` / `SM89` / `SM120`，Linux & Windows，CUDA 12/13，无需重编引擎）。

---

## [0.0.23] - 2026-12-18 (Engine 0.0.29)

### English
- **MiniMax-H3 FL2VA 4-Step Workflows (44 Total):** Added `QuantFunc-MiniMaxH3-fl2va-4step.json` (single-stage `480p 1:1` = `640×640`) and `QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json` (`2+2` progressive `768p 16:9` = `896×512 -> 1344×768` via `QuantFuncH3ProgressiveSampler` with 2D FP32 neural latent upscaler `1.5×`, `sharpness = 1`, and zero-restart single-stream audio) targeting the newly published `minimax_h3_fl2va_4step_quantfunc_{int4,nvfp4}.safetensors` dual-loader weights + 4-bit Video VAE (`minimax_h3_video_vae_36L_quantfunc_{int4,nvfp4}.safetensors`), `lcm` + `QuantFuncH3FlexScheduler` (`steps = "4"`, `schedule = "standard"`), bypassed `QuantFuncNativeLoRA` demo slot, and default-muted `Optional Face Refine` group (`42 -> 44` workflows).
- **Integer Step-Count Refinement Control (`refine_steps`, `qf_layout: 10`):** Replaced percentage-based `refine_step_pct` with an intuitive integer `refine_steps` (`0–64`, `step = 1`) widget across all 13 DiT loaders (`QuantFuncMOSSImageLoader` defaults to `1` / `first`; all other 12 loaders and all non-MOSS workflows stay at `0` / `auto`), translating exact step counts on session start with zero engine rebuild required (compatible with Engine `0.0.29` and `>= 0.0.28`), preserving Python `refine_step_pct` compatibility, adding automatic Stage 1 / Stage 2 global `refine_steps` splitting in `QuantFuncH3ProgressiveSampler` when users opt in on shared-loader progressive workflows, and adding automatic lossless `qf_layout: 7/8/9 -> 10` frontend migration.
- **Plugin Attribution Code Forwarding (`QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` & `qf_engine.set_plugin_code()` / `get_plugin_code()`):** Appended optional `plugin_promo_code` tail field to `QFAuthConfig` (`40B -> 48B`, keeping `qf_capi.__all__` strictly frozen at 35 symbols) with bidirectional `40B`/`48B` ABI compatibility and automatic fail-safe `40B` downgrade for `< 0.0.29` or version-unknown native `ctypes.CDLL` libraries across both `qf_engine._sync_native_auth_config` and `qf_region_refine._enforce_multigpu_entitlement_direct`. Empty, malformed, or control-character inputs are silently ignored without affecting authentication or inference.
- **Workstation / Pro GPU Seat-Protection Pre-Check (`has_pro_card`):** Paired with Engine `0.0.29` hardware-class pre-check on sealed model envelope requests so Personal subscriptions on workstation/pro GPUs fail fast before consuming a machine seat, with zero OS hostname or GPU model PII transmission.
- **Engine `0.0.29` Stability & Compatibility:** Targets Engine `0.0.29` (ABI v17 across `SM75` / `SM86` / `SM89` / `SM120`, Linux & Windows, CUDA 12/13), incorporating cross-SM inference stability and spatial consistency improvements while remaining backward compatible with `Plugin 0.0.22` and `SDK 0.1.9`.

### 简体中文
- **新增 MiniMax-H3 FL2VA 4 步工作流（全仓共 44 份）：** 新增 `QuantFunc-MiniMaxH3-fl2va-4step.json`（单采 `480p 1:1` = `640×640`）与 `QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json`（`2+2` 渐进双采 `768p 16:9` = `896×512 -> 1344×768`，接入 `QuantFuncH3ProgressiveSampler` 2D FP32 神经超分 `1.5×`、`sharpness = 1` 与单流无重启音频衔接），配套公开发布的 `minimax_h3_fl2va_4step_quantfunc_{int4,nvfp4}.safetensors` 双加载器权重与 4-bit 视频 VAE（`minimax_h3_video_vae_36L_quantfunc_{int4,nvfp4}.safetensors`），默认 `lcm` + `QuantFuncH3FlexScheduler`（`steps = "4"`、`schedule = "standard"`）、Bypass `QuantFuncNativeLoRA` 演示位与默认静音 `Optional Face Refine` 分组（`42 -> 44` 份工作流）。
- **整数步数精修控件（`refine_steps`，`qf_layout: 10`）：** 将全部 13 款 DiT 加载器末尾的百分比精修控件 `refine_step_pct` 替换为更直观的整数步数控件 `refine_steps`（`0–64`，步长 `1`；`QuantFuncMOSSImageLoader` 默认 `1` / `first`，其余 12 款加载器与全部非 MOSS 工作流均保持 `0` / `auto`），会话启动时无损反算精确步数（无需重编引擎，直接兼容 Engine `0.0.29` 与 `>= 0.0.28`），保留 Python `refine_step_pct` 兼容，在 `QuantFuncH3ProgressiveSampler` 中新增单加载器共享双采按需开启精修时的 Stage 1 / Stage 2 全局步数精准切分，并支持前端 `qf_layout: 7/8/9 -> 10` 自动无损迁移。
- **插件归因码透传与双向 ABI 兼容（`QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` 与 `qf_engine.set_plugin_code()` / `get_plugin_code()`）：** 在 `QFAuthConfig` 尾部扩展可选 `plugin_promo_code` 字段（`40B -> 48B`，严格保持 `qf_capi.__all__` 为 35 个导出符号），并在 `qf_engine._sync_native_auth_config` 与 `qf_region_refine._enforce_multigpu_entitlement_direct` 两条路径统一实现 `ctypes._CFuncPtr` 懒绑定防护及面向 `< 0.0.29` 或未知版本实盘 `ctypes.CDLL` 的自动 `40B` 降级；空值、非法字符或控制字符均静默忽略，绝不影响鉴权或推理。
- **工作站 / 专业卡席位保护预检（`has_pro_card`）：** 配套 Engine `0.0.29` 在封装模型信封请求中发送硬件类别预检，防止 Personal 订阅在专业工作站卡上误消耗机器席位，零 OS 主机名或型号隐私上传。
- **Engine `0.0.29` 稳定性与兼容性：** 对应 Engine `0.0.29`（ABI v17，覆盖 `SM75` / `SM86` / `SM89` / `SM120`，Linux & Windows，CUDA 12/13），同步纳入多代 GPU 推理稳定性与画面空间一致性改进，并保持与 `Plugin 0.0.22` 和 `SDK 0.1.9` 的向后兼容。

---

## [0.0.22] - 2026-12-14 (Engine 0.0.28)

### Hotfix (Plugin 0.0.22 / Engine 0.0.28) — English
- **Explicit Step-Level Refinement Controls (`qf_layout: 9`):** Exposed `refine_step_pct` (`0.0–100.0`) and `refine_step_anchor` (`auto` / `first` / `last`) at the tail of all 13 DiT loaders (`QuantFuncMOSSImageLoader` defaults to `5.0` / `first`; all other 12 loaders default to `0.0` / `auto`), with automatic `qf_layout: 7/8 -> 9` frontend migration, `VALIDATE_INPUTS` validation, explicit `0.0` override semantics, and Fail-Closed `< 0.0.28` engine version gating.
- **Sealed & Unsealed 4-bit MiniMax-H3 Video VAE Native Routing:** Added single-source sealed 5D H3 Video VAE header recognition and unsealed 4-bit packed weight/scale validation (including `I8` secondary scale support and shared auth forwarding for unsealed 4-bit VAEs) across `qf_h3_vae.py` and `qf_fast_vae.py` (`vae_arch: "auto"`, omitted `latents_mean`/`latents_std` on sealed checkpoints, SHA-256 redacted auth cache/lock keys, and strict Fail-Closed native-only enforcement across decode/encode with zero Python fallback), plus `*vae*` file-hint exclusion for `minimax-h3-fl2va` and `moss-image`.
- **Dual-Loader Workflows (`INT4` + Muted SM120 `NVFP4`), `QuantFuncFastCLIP` + MiniMax-H3 NVFP4 `CLIPLoader`, 2D Latent Upscaler (`1.5×`) & 4-bit H3 Video VAE (42 Total):** Slimmed `QuantFuncFastCLIP` UI to 5 widgets, migrated 24 non-MOSS/non-MiniMax CLIP workflows from `CLIPLoader` to `QuantFuncFastCLIP` (with `torch.inference_mode()` safety, real host embedding lookup, and `<SM120` NVFP4 ComfyUI fallback), and standardized all 12 MiniMax-H3 / FaceRefine / OpenH3 workflows on stock `CLIPLoader` with `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (keeping the 2 MOSS-Image workflows on `CLIPLoader`); switched all 3 MiniMax-H3 double-sampling workflows to 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` & `1.5×` (`896×512 -> 1344×768`) with wired `KSamplerSelect` (3D `2.0×` remains optionally selectable); configured 4-step MiniMax-H3 workflows to default to `res_multistep` (`simple` on single-stage 4-step, `standard` on 2+2 double-sampling 4-step) and Flex 6-step workflows to default to `lcm`, and added one-time automatic refresh of stale local cached model bundle entries in `qf_engine.py` (preserving offline mode and unrelated/fresh cache files); upgraded all 6 MiniMax-H3 video workflows, `QuantFunc-FaceRefine-Video.json`, and both MOSS-Image workflows (`4 steps`, `CFG 1.0`, `refine_step_pct = 5.0`) to active `INT4` + muted SM120 `NVFP4` dual-loaders (plus 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_{int4,nvfp4}.safetensors` on H3 video/FaceRefine-Video), upgraded all DiT workflows to `qf_layout: 9`, and retired the 2 delisted `fl2va-4step` workflows (`44 -> 42`).

### Hotfix (Plugin 0.0.22 / Engine 0.0.28) — 简体中文
- **全 13 款加载器显式步级精修控件（`qf_layout: 9`）：** 在全部 13 款 DiT 加载器末尾提供 `refine_step_pct`（`0.0–100.0`）与 `refine_step_anchor`（`auto` / `first` / `last`），`QuantFuncMOSSImageLoader` 默认 `5.0` / `first`，其余 12 款默认 `0.0` / `auto`；配套前端 `qf_layout: 7/8 -> 9` 无损迁移、`VALIDATE_INPUTS` 预检、显式 `0.0` 覆盖与 `< 0.0.28` 引擎 Fail-Closed 版本门禁。
- **封装与未封装 4-bit MiniMax-H3 视频 VAE 原生闭环：** 在 `qf_h3_vae.py` 与 `qf_fast_vae.py` 中统一实现封装 5D H3 视频 VAE 头部识别及未封装 4-bit 打包权重/缩放因子校验（支持 `I8` 次级缩放因子与未封装 4-bit VAE 共享鉴权透传、封装模型固定 `vae_arch: "auto"` 并省略 `latents_mean`/`latents_std`、鉴权缓存键 SHA-256 脱敏、全解码/编码链路 Fail-Closed 禁回退），并在 `minimax-h3-fl2va` / `moss-image` 预设中新增 `*vae*` 排他规则。
- **双加载器工作流（激活 `INT4` + 静音 SM120 `NVFP4`）、`QuantFuncFastCLIP` 与 MiniMax-H3 NVFP4 原生 `CLIPLoader`、2D 潜空间超分（`1.5×`）与 4-bit 视频 VAE（全仓共 42 份）：** 精简 `QuantFuncFastCLIP` UI 至 5 个控件并将 24 份非 MOSS/MiniMax 文本编码工作流由 `CLIPLoader` 迁移至 `QuantFuncFastCLIP`（补齐 `torch.inference_mode()` 兼容、多模态真实词表查表及 `<SM120` NVFP4 自动回退），全部 12 份 MiniMax-H3 / 人脸精修 / OpenH3 工作流统一使用原生 `CLIPLoader` 挂载 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（2 份 MOSS-Image 保留 `CLIPLoader`）；3 份 MiniMax-H3 双采工作流统一采用 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` 与 `1.5×`（`896×512 -> 1344×768`）并接入 `KSamplerSelect`（3D `2.0×` 仍可选切换）；4 步 MiniMax-H3 工作流默认采用 `res_multistep`（单采 4 步配合 `simple`，2+2 双采 4 步配合 `standard`），Flex 6 步工作流默认采用 `lcm`，并在 `qf_engine.py` 新增一次性陈旧本地缓存自动同步刷新（保留离线模式及无关/新缓存文件）；将 6 份 MiniMax-H3 视频工作流、`QuantFunc-FaceRefine-Video.json` 与 2 份 MOSS-Image 工作流（4 步、`CFG 1.0`、`refine_step_pct = 5.0`）升级为激活 `INT4` + 静音 SM120 `NVFP4` 双加载器及 4-bit 视频 VAE，全部 DiT 工作流升至 `qf_layout: 9`，并退役 2 份已下架的 `fl2va-4step` 工作流（`44 -> 42`）。

### English
- **Universal High-Speed Text Encoder (`QuantFuncFastCLIP` — 7 Native Accelerated Architectures, 4-SM Verified) & Offline Converter:** Added single-engine native acceleration across 7 major text encoder architectures covering mainstream model families (`Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`, with transparent ComfyUI PyTorch fallback for `Qwen3.5-9B` and unsupported formats), supporting INT8 attention, selectable precision weights (`NVFP4` / `INT8 ConvRot` / `A8W4`), optional sparse attention (`off` / `balanced` / `fast`), 6 GB+ zero-OOM streaming (`1.11–1.39 GiB` 6 GB delta peak), and one-command offline weight conversion (`scripts/qf_clip_convert.py`). Verified across all 4 SM generations (`1.87×–29.41×` speedup vs Stock ComfyUI: `Qwen3-8B` `7.09×–10.58×` INT8 & `8.70×–10.46×` A8W4, `Qwen3-VL-32B` `1.87×–13.02×` INT8 & `14.57×` SM120 NVFP4, `Gemma3-12B` `3.72×–5.09×` with T4 `881.2 ms` 0-OOM vs Stock OOM, `Mistral3-24B` `2.80×–15.92×`, `UMT5-XXL` `13.07×–29.41×`).
- **LTX-2.5 3-VAE Native FastVAE (`13/13` Coverage) & 4-SM Native `LatentResizer3D`:** Added native acceleration inside **`QuantFuncFastVAE`** for LTX-2.5 Video NA, Video Conv, and 48 kHz Audio VAEs (+ HiFi-GAN BWE, tiled decode, and pure-wire `parallel_config`), upgrading `QuantFunc-LTX25-t2v.json` to full `QuantFuncFastVAE` coverage (`1.26×–1.43×` verified on SM86 A10 within `<= 5,632 MiB` VRAM; SM75/SM89/SM120 3-VAE benchmarks pending final run) while unifying 4-SM native 3D latent upscaling (`QuantFuncH3LatentUpscale` / `LatentResizer3D` supports `1.5×` / `2.0×`, defaulting ComfyUI double-sampling workflows to 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` and `1.5×` `896×512 -> 1344×768` with 3D `2.0×` optionally selectable).
- **Modular Multi-GPU (`QuantFuncMultiGPUConfig`):** Added pure-wire multi-GPU execution (`auto`, `ulysses_sp`, `cfg_parallel`, `stage_split`) across MiniMax-H3, LTX-2.5, Wan 2.2, all 5 video super-resolution / 4K upscalers, `QuantFuncFastVAE`, `QuantFuncH3LatentUpscale`, `QuantFuncH3ProgressiveSampler`, `QuantFuncRegionRefine`, and `free_memory` / `unload_all_models` / `soft_empty_cache` hooks, delivering up to `1.6–1.8×` consumer multi-GPU speedup (`1.85×` MiniMax-H3 FL2VA, `1.27×` PS-SR `47.00 dB`, and `1.15×` Face Refine v2 `99.0 dB` verified on `2× L40S`) with symmetric `B=2` CfgParallel (`B=1` automatic asymmetric fallback) and T5 device isolation.
- **5 Native Video Super-Resolution & 4K Upscaling Architectures (6 Workflows, 44 Total):** Shipped **NVIDIA `Open-H3-Regenerate`** (`2K`, `2K-IC`, native spatial-tiled `4K` — verified SM120/SM89/SM86: `1.74×` warm / `1.67×` cold on SM120 [`36.81 s` vs `63.99 s`, `27.97 dB` PSNR / `0.9402` SSIM / `0.0297` LPIPS, 6 GB `5.32–5.43 GiB` PASS], `1.57×` warm / `1.44×` cold on SM89 [`73.93 s` vs `115.97 s`, `25.78 dB` PSNR / `0.8962` SSIM / `0.054` LPIPS, 48 GB 2-tile VAE decode, 6 GB `4.78 GiB` delta / `5.75 GiB` total 0-OOM], `226.39 s` 0-OOM on SM86 [`5.32–5.43 GiB` 6 GB PASS, Stock OOM], SM75 `UNVERIFIED:` [Stock OOM; T4 exceeds 40m test cap]), **`PS-SR`** (`fast` / `quality` — verified `1.90×` SM120 [`6.85 s` vs `13.01 s`, `40.70 dB` PSNR / `0.9840` SSIM], `2.02×` SM89 [`11.73 s` vs `23.67 s`, `39.78 dB`], `30.36 s` SM86 & `73.79 s` SM75 0-OOM [Stock OOM], 4/4 SM 6 GB `3.24–3.95 GiB` PASS, plus `1.27×` / `47.00 dB` PSNR on `2× L40S`), **`SeedVR2`** (`3B` / `7B` / `7B-sharp` — verified `2.63×` SM120 [`4.58 s` vs `12.06 s`, `32.13 dB`], `2.72×` SM89 [`7.09 s` vs `19.29 s`, `32.07 dB`], `1.09×` warm / `1.38×` cold SM86 [`29.93 s` vs `32.71 s`], `96.74 s` SM75 0-OOM [Stock OOM], 4/4 SM 6 GB `4.83–5.55 GiB` PASS [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]), **`RelayVSR`** (`x2` / `x4` — `x4` verified `1.57×` warm / `2.67×` cold SM120 [`0.58 s` vs `0.91 s`, `45.18 dB` PSNR / `0.9911` SSIM], `1.36×` warm / `8.12×` cold SM89 [`0.90 s` vs `1.22 s`], `1.32×` warm / `2.33×` cold SM86 [`2.74 s` vs `3.61 s`], `1.57×` warm / `1.75×` cold SM75 [`7.68 s` vs `12.04 s`, `47.03 dB` PSNR / `0.9928` SSIM], 4/4 SM 6 GB `5.35–5.55 GiB` PASS), and **`FlashVSR` / `FlashVSR+`** (`tiny_long` / `full` + native `TCDecoder` — verified `7.98×` SM120 [`10.03 s` vs `80.06 s`], `4.66×` SM89 [`13.73 s` vs `63.96 s`], `31.60 s` SM86 & `55.17 s` SM75 0-OOM [Stock OOM], 6 GB `4.47–5.08 GiB` PASS on SM86/89/120), plus `2k`/`4k` presets in `QuantFuncVideoResolution` and strict safetensors conversion guardrails.
- **Face Refine v2:** Upgraded `QuantFuncFaceDetect` / `QuantFuncRegionRefine` with multi-person 1:1 reference-image identity locking, far-field small-face adaptive refinement, RePaint stitching, 15-widget `QuantFuncRegionRefine` UI (`refine_mode`, `face_id_model`), and multi-GPU scheduling while keeping single-GPU performance regression-free and default-muted (`mode: 2`) zero overhead.
- **Plan A Licensing (`QuantFunc Pro 4-bit` + Multi-GPU), Cloud Lease, Anonymous Device ID, Cloudflare R2 Signed-Manifest Updater, FLUX.2 Klein 9B (4-SM Verified) & Compliance:** Migrated official engine binary distribution in `update.py` / `qf_engine.py` to **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** (zero `api.github.com` and zero `*.r2.dev` dependency) — **Live now (`v0.0.28`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys, strict anti-downgrade, strong-ETag HTTP Range resume (206 Partial Content), whole-file SHA-256, `--mirror auto|global|cn`, `--source auto|r2|cn`, `--version` verified rollback, and `--print-gpu-id`; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed release manifest — no client update required); updated **`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference** licensing to **Plan A weighted GPU seats** (`1 seat = up to 2 GPUs`; automatic **7-day API-key-free GPU trial**; **Free `$0`** / **Personal `$12/mo` (`$120/yr`) 1 seat `<= 2` consumer GPUs incl. T4** / **Studio `$69/mo` (`$690/yr`) 6 seats `<= 4` GPUs + 4-SM pro cards + 30-day offline slot lock** / **Team `$219/mo` (`$2,190/yr`) 20 seats `<= 8` GPUs** / **Enterprise Custom**), added ephemeral cloud lease support (`QF_LICENSE_MODE=cloud_lease`) and anonymous GPU-hardware-derived `[QuantFunc] Device ID` identification with zero OS hostname collection/transmission for self-service portal unbinding, while single-GPU official weights, community-standard / legacy free 4-bit, and 4 strictly non-commercial upstream families (`Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) remain permanently free and 100% offline with zero API key; extended `qf_modelpatcher.py` & `qf_moss_modelpatcher.py` for step-level refinement; verified **`FLUX.2 Klein 9B`** across all 4 SM generations (`2.04×` T4 / `1.99×` A10G / `3.32×` L40S / `23.46×` SM120) plus 4-bit DiT block speedups (`1.41×–2.12×` vs `INT8 ConvRot`); and published complete third-party non-commercial / community / Apache-2.0 & InsightFace pretrained-weight disclosures in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### 简体中文
- **通用高速文本编码器（`QuantFuncFastCLIP` —— 7 大原生加速架构，全 4 代卡实测）与离线转换工具：** 单引擎原生加速 **7 大文本编码器架构**（覆盖主流模型系列：`Qwen3-4B/8B`、`Qwen3-VL-4B/8B/32B`、`Qwen2.5-VL-7B`、`Mistral-Small-3.1-24B`、`Llama-3-8B`、`Gemma-3-12B`、`Gemma-4-12B/31B`、`UMT5-XXL`；`Qwen3.5-9B` 与未支持格式自动透明回退 ComfyUI 原生 PyTorch），支持 INT8 注意力、可选精度的 `NVFP4` / `INT8 ConvRot` / `A8W4` 权重、可选稀疏注意力（`off` / `balanced` / `fast`）、6 GB 以上低显存零 OOM 流式运行（`1.11–1.39 GiB` 6 GB 增量峰值），并内置非 NVFP4 权重离线一键转换工具 `scripts/qf_clip_convert.py`；全四代消费/工作站 GPU 实测提速 **`1.87×–29.41×`**（`Qwen3-8B` INT8 `7.09×–10.58×` / A8W4 `8.70×–10.46×`、`Qwen3-VL-32B` INT8 `1.87×–13.02×` & SM120 NVFP4 `14.57×`、`Gemma3-12B` `3.72×–5.09×` 且 T4 `881.2 ms` 跑通零 OOM 对原生 OOM、`Mistral3-24B` `2.80×–15.92×`、`UMT5-XXL` `13.07×–29.41×`）。
- **LTX-2.5 全 3 套 VAE 原生加速（`13/13` 全覆盖）与 4-SM 原生 `LatentResizer3D`：** 在 **`QuantFuncFastVAE`** 中原生接入 LTX-2.5 Video NA、Video Conv 与 48 kHz Audio VAE（含 HiFi-GAN BWE、分块解码与纯连线 `parallel_config`），SM86 (A10) 实测提速 **`1.26×–1.43×`** 且峰值显存 **`<= 5,632 MiB`**（SM75/SM89/SM120 合并实测待最终补齐）；`QuantFunc-LTX25-t2v.json` 全面切换至 `QuantFuncFastVAE`，并统一 4-SM 原生 3D 潜空间放大（`QuantFuncH3LatentUpscale` / `LatentResizer3D` 支持 `1.5×` / `2.0×`，ComfyUI 双采工作流统一默认 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` 与 `1.5×` `896×512 -> 1344×768`，亦可选切换 3D `2.0×`）。
- **模块化多显卡并行推理（`QuantFuncMultiGPUConfig`）：** 新增纯连线多卡配置节点（`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`），覆盖 MiniMax-H3、LTX-2.5、Wan 2.2、全部 5 大视频超分与 4K 放大模型、`QuantFuncFastVAE`、`QuantFuncH3LatentUpscale`、`QuantFuncH3ProgressiveSampler`、`QuantFuncRegionRefine` 及显存回收钩子，消费级多卡最高提速 **`1.6–1.8×`**（`2× L40S` 实测 MiniMax-H3 FL2VA **`1.85×`**、PS-SR **`1.27×`** `47.00 dB`、Face Refine v2 **`1.15×`** `99.0 dB`），支持对称 `B=2` CfgParallel（非对称自动回退 `B=1`）与 T5 设备隔离。
- **全 5 大视频超分与 4K 放大模型（新增 6 份工作流，全仓共 44 份）：** 新增 **NVIDIA `Open-H3-Regenerate`**（`2K` / `2K-IC` / 原生空间分块 `4K` — 已验证 SM120/SM89/SM86：SM120 实测 **`1.74×` 热启 / `1.67×` 冷启** [`36.81 s` vs `63.99 s`，`27.97 dB` PSNR / `0.9402` SSIM / `0.0297` LPIPS，6 GB `5.32–5.43 GiB` 通过]、SM89 **`1.57×` 热启 / `1.44×` 冷启** [`73.93 s` vs `115.97 s`，`25.78 dB` PSNR / `0.8962` SSIM / `0.054` LPIPS，48 GB 双分块 VAE 解码，6 GB `4.78 GiB` 增量 / `5.75 GiB` 总峰值 零 OOM]、SM86 `226.39 s` 零 OOM [`5.32–5.43 GiB` 6 GB 通过，原生 OOM]、SM75 `UNVERIFIED:` [原生 OOM；T4 超出 40m 测试限时]）、**`PS-SR`**（`fast` / `quality` — SM120 **`1.90×`** [`6.85 s` vs `13.01 s`，`40.70 dB` PSNR / `0.9840` SSIM]、SM89 **`2.02×`** [`11.73 s` vs `23.67 s`，`39.78 dB`]、SM86 `30.36 s` 与 SM75 `73.79 s` 零 OOM [原生 OOM]，4/4 SM 6 GB `3.24–3.95 GiB` 通过，及 `2× L40S` **`1.27×`** / `47.00 dB`）、**`SeedVR2`**（`3B` / `7B` / `7B-sharp` — SM120 **`2.63×`** [`4.58 s` vs `12.06 s`，`32.13 dB`]、SM89 **`2.72×`** [`7.09 s` vs `19.29 s`，`32.07 dB`]、SM86 **`1.09×` 热启 / `1.38×` 冷启** [`29.93 s` vs `32.71 s`]、SM75 `96.74 s` 零 OOM [原生 OOM]，4/4 SM 6 GB `4.83–5.55 GiB` 通过 [`T4 4.83` / `A10G 4.92` / `L40S 5.33` / `RTX PRO 6000 5.55`]）、**`RelayVSR`**（`x2` / `x4` — `x4` 全 4 代卡热启 `1.32×–1.57×` / 冷启 `1.75×–8.12×`：SM120 `1.57×` 热 / `2.67×` 冷 [`0.58 s` vs `0.91 s`，`45.18 dB` / `0.9911` SSIM]、SM89 `1.36×` 热 / `8.12×` 冷、SM86 `1.32×` 热 / `2.33×` 冷、SM75 `1.57×` 热 / `1.75×` 冷 [`7.68 s` vs `12.04 s`，`47.03 dB` / `0.9928` SSIM]，4/4 SM 6 GB `5.35–5.55 GiB` 通过）与 **`FlashVSR` / `FlashVSR+`**（`tiny_long` / `full` + 原生 `TCDecoder` — SM120 **`7.98×`** [`10.03 s` vs `80.06 s`]、SM89 **`4.66×`** [`13.73 s` vs `63.96 s`]、SM86 `31.60 s` 与 SM75 `55.17 s` 零 OOM [原生 OOM]，SM86/89/120 6 GB `4.47–5.08 GiB` 通过），补齐 `QuantFuncVideoResolution` `2k`/`4k` 预设与安全权重转换桥接。
- **Face Refine v2：** 升级多人物 1:1 参考图锁脸、远景小脸自适应精细修复、RePaint 时域接缝混合、15 控件 `QuantFuncRegionRefine` 面板（`refine_mode`、`face_id_model`）及多卡并行调度，保持单卡性能零退化与默认静音（`mode: 2`）零开销。
- **Plan A 加权席位授权（`QuantFunc Pro 4-bit` + 多卡并行）、云租卡模式、匿名设备 ID、Cloudflare R2 签名更新器、FLUX.2 Klein 9B（全 4 代卡实测）与合规完善：** `update.py` / `qf_engine.py` 全面迁移至 **Cloudflare R2（`https://releases.quantfunc.com/engine`）**（零 `api.github.com`、零 `*.r2.dev` 依赖）—— **现已上线（`v0.0.28`）**：离线固定公钥验签单文件加密签名发布指针 + 严防降级 + 强 `ETag` HTTP 字节区间断点续传（206 Partial Content） + 全文件 SHA-256 + `--mirror auto|global|cn` + `--source auto|r2|cn` + `--version` 验签回退 + `--print-gpu-id`；**Coming soon（下个版本上线）**：由 **Google Cloud 与 SSL.com** 联合签发认证的 Windows Authenticode 代码签名（`MYNDEER LLC` + RFC 3161 时间戳，签名清单开启后客户端自动通过原生 Win32 `WinVerifyTrust` 强制校验，无需升级客户端）；将 **`QuantFunc Pro 4-bit`** 与 **多卡并行推理** 升级为 **Plan A 加权 GPU 席位制**（`1 席 = 最多 2 张 GPU`；新机器自动享 **7 天免 API Key GPU 硬件绑定试用**；**免费 `$0`** / **Personal `$12/月` (`$120/年`) 1 席 `<= 2` 张消费卡含 T4** / **Studio `$69/月` (`$690/年`) 6 席 `<= 4` 卡含全部 4-SM 专业卡与 30 天锁槽离线运行** / **Team `$219/月` (`$2,190/年`) 20 席 `<= 8` 卡** / **Enterprise 企业定制**），支持无状态云容器临时租卡（`QF_LICENSE_MODE=cloud_lease`）与基于 GPU 硬件派生的匿名 `[QuantFunc] Device ID` 标识（零 OS 主机名采集与上传）以便在官网门户精准识别并自助解绑设备；单卡官方权重、社区标准 / 既有免费 4-bit 及 4 大严格非商用上游协议模型（`Ideogram 4.6 dev`、`Bria FIBO 2.0`、`Qwen-Image-2.1`、`FLUX.2 [dev]` & `[klein] 9B`）全程永久免费、纯离线零校验、无需 API Key；补齐步级精修透传与 **`FLUX.2 Klein 9B`** 全四代 GPU 实测（SM75 `2.04×` / SM86 `1.99×` / SM89 `3.32×` / SM120 `23.46×`）与 4-bit DiT 分块实测提速（较 `INT8 ConvRot` 快 **`1.41×–2.12×`**），并在 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 完善全部第三方模型与 InsightFace 预训练权重许可披露。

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
