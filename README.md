<div align="center" style="margin-top: 50px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">Website</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">WeChat (微信)</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

# ComfyUI-QuantFunc

## 1. Introduction

ComfyUI plugin for **QuantFunc** — the fastest diffusion model inference engine. Run quantized text-to-image and image editing models at 2x–11x speed with zero Python model dependencies.

**Key features:**
- Native C++/CUDA acceleration via `libquantfunc.so` / `quantfunc.dll`
- QuantFunc loaders for MiniMax-H3, LTX-2.5, Krea-2 and Qwen-Image-2.1 that work with ComfyUI's own text encoder, VAE and
  sampler nodes
- Unified **QuantFunc Video Resolution** (`QuantFuncVideoResolution`) preset node converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p`), `aspect_ratio`, `upscale_ratio`, and `upscale_method` directly in one node with live Stage 1 / Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`) across LTX-2.5 and MiniMax-H3 workflows
- Changing quality_enhance, attention, caches or LoRAs reuses the loaded model: only a different model file, or the
  pinned_memory switch, loads it again
- Image editing with reference images (Qwen-Image-2.1)
- The engine installs itself on Linux and Windows, checked against the release's published SHA-256 manifest

## Quick Start

1. Clone into your ComfyUI custom nodes folder:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   ```

2. Restart ComfyUI. The plugin installs the compatible engine for your system, CUDA version and GPU architecture.
3. Install the required models and import an [example workflow](example_workflows/). For image-conditioned examples, copy the [included reference images](example_workflows/assets/README.md) into `ComfyUI/input`.

**Requirements:** NVIDIA GPU, Linux or Windows, and a compatible CUDA 12/13 environment. See the [installation and usage guide](docs/USER_GUIDE.md) for supported GPUs, dependencies, manual installation and troubleshooting.

## MiniMax-H3 Workflows

<table>
  <tr>
    <td align="center"><img src="example_workflows/assets/minimax_h3_fl2va_beach_reference.png" width="280" alt="FL2VA beach reference"><br><strong>First / last frame</strong></td>
    <td align="center"><img src="example_workflows/assets/ComfyUI_temp_tupev_00031_.png" width="280" alt="Ref2VA armor reference"><br><strong>Reference image</strong></td>
  </tr>
</table>

Reference images included with the example workflows.

| Workflow | Use |
|---|---|
| [FL2VA](example_workflows/QuantFunc-MiniMaxH3-fl2va.json) | First/last-frame video with audio (8 steps, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-double-sampling.json) | Two-stage 3+5 generation with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768` via pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, `lcm` + `QuantFuncH3FlexScheduler` `8`-step `two_stage_sharp`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA](example_workflows/QuantFunc-MiniMaxH3-ref2va.json) | Reference-image video with audio (8 steps, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-double-sampling.json) | Reference-image two-stage 3+5 generation with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768` via pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |
| [FL2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json) | First/last-frame video with audio (`r64_base` + `flex_bf16` LoRA, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json) | Two-stage 3+3 generation with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 3 steps at 672x384, pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, `r64_base` + `flex_bf16` LoRA, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json) | Reference-image video with audio (`r64_base` + `flex_bf16` LoRA, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json) | Reference-image two-stage 3+3 generation with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 3 steps at 896x512, pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, `r64_base` + `flex_bf16` LoRA, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |

**MiniMax-H3 Double-Sampling Neural Upscaler:**
The four double-sampling workflows use the built-in 2D neural latent upscaler in `QuantFuncH3LatentUpscale` (`sharpness = 3`, pure latent space, zero VAE decode/encode), and MiniMax-H3 video decoding automatically applies transparent post-decode clarity restoration with no extra node required. Download [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) (Apache-2.0 weights) into `ComfyUI/models/latent_upscale_models/`, or switch `upscale_model` to `none` to fall back to classic `nearest-exact` interpolation.

> **MiniMax-H3 Tip / 使用建议:**
> - **English:** All `LTX-2.5` and `MiniMax-H3` video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p`), `aspect_ratio`, `upscale_ratio`, and `upscale_method` directly in one node (no longer collapsed in Advanced) with live Stage 1 and Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). For MiniMax-H3, use **double-sampling** (`QuantFuncH3LatentUpscale` pure-latent neural upscaling with `nearest-exact` fallback, zero VAE decode/encode; `2.0x` for FL2VA and `1.5x` for Ref2VA) for `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All MiniMax-H3 workflows enable `quality_enhance` by default: turning it `OFF` speeds up generation with some fine-detail loss (recommended `OFF` for calm dialogue / low-motion scenes, and `ON` for action / high-motion scenes). For highest quality across all workflows, switch `attention_backend` to `int8` or `fp16`, keep `quality_enhance` ON, set `sparse_attn` to `quality` or `off`, and on video loaders (`LTX-2.5` / `MiniMax-H3`) disable `block_cache` and `step_cache` (`0`). Every shipped workflow embeds a bilingual (EN/中文) usage and best-quality note.
> - **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`），将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个参数全部直接收敛于同一节点（不再折叠于 Advanced），并实时预览、在节点底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height`、`upscale_method`。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 场景下使用纯潜空间**双采**工作流（`QuantFuncH3LatentUpscale` 神经超分 + `nearest-exact` 回退，无解码放大；FL2VA 预置 `2.0x`，Ref2VA 保持 `1.5x`）；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 画面推荐使用**单采**工作流。所有 MiniMax-H3 工作流默认开启 `quality_enhance`：关闭可加速但细节会有损失（**建议文戏关闭、武戏开启**）。各工作流追求最佳画质时，可将 `attention_backend` 手动调整为 `int8` 或 `fp16`，保持 `quality_enhance` 开启，将 `sparse_attn` 调为 `quality` 或 `off`，并在视频加载器（`LTX-2.5` / `MiniMax-H3`）上将 `block_cache` / `step_cache` 设为 `0` 关闭。所有内置工作流均自带中英文用法与最佳画质调优说明。

[All example workflows →](example_workflows/)

## Recent Updates

### Engine 0.0.23 · Plugin 0.0.12

- **Native MiniMax-H3 2D neural latent upscaling (`QuantFuncH3LatentUpscale`):** integrated the `LBH 2D v1` latent upscaler directly inside `QuantFuncH3LatentUpscale` (`models/latent_upscale_models/`, `sharpness = 3` default, pure latent space with zero VAE decode/encode), eliminating double-sampling bubbles, glass-crack arcs, and FL2VA 16px straight-edge ghosting while keeping a backward-compatible `"none"` fallback and fail-fast download guidance.
- **Sharper double-sampling schedules & transparent post-decode clarity restoration:** added the `two_stage_sharp` preset to `QuantFuncH3FlexScheduler` (`6`-step Flex and `8`-step FL2VA `lcm`), tuned Ref2VA double-sampling (`1.5x`, `896x512 -> 1344x768`) and FL2VA double-sampling (`2.0x`, `672x384 -> 1344x768`), and enabled automatic post-decode clarity restoration on MiniMax-H3 video outputs (zero extra workflow nodes required; non-H3 VAEs untouched).
- **Backward compatibility:** ships against Engine `0.0.23` (Linux & Windows) and remains fully compatible with existing Plugin `0.0.08`–`0.0.11` installs and Python SDK `0.0.08`.

### Engine 0.0.23 · Plugin 0.0.11

- **Universal video resolution preset node (`QuantFuncVideoResolution`):** wired into all 9 shipped MiniMax-H3 and LTX-2.5 video workflows, converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p`), 9 symmetric landscape/portrait/square aspect ratios, `upscale_ratio`, and `upscale_method` directly in one visible panel (not collapsed in Advanced) using constant-area rounding (`64 px` output / `32 px` Stage 1), live pixel preview, and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`) placed cleanly below the controls and preview card.
- **MiniMax-H3 multi-ref seam/blur fix & FP32 timestep embedding:** promoted `TimeEmbedder` to an exact-accounted FP32 island in Engine `0.0.23` (`+33,046,528 B` exact VRAM estimate), moved short-schedule (`<= 6`-step) sparse step cadence strictly into Python (`qf_sol.py` / `qf_modelpatcher.py`) with zero new loader inputs, and switched Flex 6-step double-sampling workflows to a sharper, faster `3+3` split (`nearest-exact` latent upscale).
- **Simplified Flex scheduler & workflow guides:** added `QuantFuncH3FlexScheduler` (6/7/8/9/10-step dropdown), enabled `quality_enhance` with `lcm` Flex presets and `int8` + `sparse_attn=fast` defaults across MiniMax-H3 and LTX-2.5 workflows, and embedded bilingual (EN/中文) usage and quality notes.
- **Backward compatibility:** Engine `0.0.23` remains backward-compatible with existing Plugin `0.0.08`, `0.0.09`, and `0.0.10` installs as well as Python SDK `0.0.08`.

### Engine 0.0.22 · Plugin 0.0.10

- **Unified sparse attention (`sparse_attn`):** replaced legacy sparse toggles and manual thresholds with a single `sparse_attn` preset (`off` / `quality` / `balanced` / `fast`) unified across MiniMax-H3, LTX-2.5, Krea-2, and Qwen-Image-2.1 on all supported NVIDIA GPUs (Turing SM75 through Blackwell SM120), with automatic migration for saved workflows.
- **Smarter default attention (`auto` → `i4xi8`):** setting `attention_backend` to `auto` now selects `i4xi8` across ComfyUI and the Python SDK for the best speed-to-quality balance out of the box, alongside lossless 4-SM attention and GEMM optimizations (`+1.1–4.8 pp` Blackwell Tensor Core active utilization, `+31%` Ada heavy-tail INT4 attention speedup, and `3.8×–16.9×` tighter heavy-tail attention accuracy).
- **Audio/video fidelity & reliability:** fixed SVDQ linear outlier handling for cleaner audio/video generation across all 4 GPU architectures, retained zero-heartbeat on-demand offline caching (`0.0.20`), and preserved automatic Linux UPG cache-directory permission tightening (`0.0.21`).
- **Backward compatibility:** Engine `0.0.22` remains backward-compatible with existing Plugin `0.0.08` and `0.0.09` installs as well as Python SDK `0.0.08`.

## Third-Party Attribution

- **MiniMax-H3 2D Neural Latent Upscaler (`qf_h3_latent_upscaler.py`):** architecture adapted from [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (MIT License, Copyright (c) 2026 LBH-123-AI). Model weights (`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`, Apache-2.0) are downloaded separately from [Hugging Face](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler).

## Community

[Discord](https://discord.gg/jCp9TpFWcn) · [Website](https://www.quantfunc.com/) · [License](https://www.modelscope.cn/models/QuantFunc/Plugin)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
