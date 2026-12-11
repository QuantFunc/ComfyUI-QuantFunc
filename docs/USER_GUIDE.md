# Installation and Usage

[Back to the homepage](../README.md)

## 2. Installation

### 2.1 Method A: Clone from Git (Recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
```

On Linux and Windows the plugin **installs its engine by itself** when ComfyUI starts (see
[2.5](#25-engine-install-linux-and-windows)); no manual download is needed.

### 2.2 Method B: Manual Installation

1. Download or clone this repository into `ComfyUI/custom_nodes/`:

```
ComfyUI/
└── custom_nodes/
    └── ComfyUI-QuantFunc/
        ├── __init__.py                the loaders (MiniMax-H3, LTX-2, Krea-2, Qwen-Image-2.1), QuantFunc Native LoRA, QuantFunc MiniMax-H3 Latent Upscale and QuantFunc Video Resolution
        ├── qf_h3_latent_upscaler.py   built-in 2D neural latent upscaler for MiniMax-H3 double-sampling workflows (MIT-attributed architecture; loads safetensors from models/latent_upscale_models/)
        ├── qf_h3_flex_scheduler.py    MiniMax-H3 Flex sigma scheduler (6-10 steps; standard and two_stage_sharp presets)
        ├── qf_video_resolution.py     unified 320p / 480p / 720p / 768p / 1080p video resolution selector + upscale_ratio + upscale_method (MiniMax-H3 and LTX-2.5)
        ├── qf_engine.py               the engine bridge and the engine installer
        ├── qf_*_modelpatcher.py       one per model family
        ├── configs/                   one folder per model preset
        ├── docs/                      user guide, LoRA & checkpoint conversion docs, network policy
        ├── example_workflows/
        ├── scripts/                   standalone conversion tools (qf_lora_convert.py, qf_checkpoint_convert.py)
        ├── web/                       frontend extensions (API key, loader migration, note readability, resolution preview)
        └── bin/
            ├── linux/
            │   ├── version.json       this plugin's version: it picks the compatible engine
            │   └── <version>-<class>-cu<major>/   the installed engine (created by the plugin, see 2.5)
            └── windows/
                └── version.json
```

2. Start ComfyUI. The plugin installs the engine on the first start (see 2.5).

3. To run an engine you built or downloaded yourself (or disable startup update checks):
   - **Linux:** point `QF_NATIVE_SO_PATH` to your `libquantfunc.so` (or set `QF_AUTO_UPDATE=0` to keep an already-installed engine offline; see 2.5).
   - **Windows:** point `QF_NATIVE_SO_PATH` to your `quantfunc.dll` (or set `QF_AUTO_UPDATE=0` to keep an already-installed engine offline; see 2.5).

### 2.3 System Requirements

| Requirement | Minimum |
|-------------|---------|
| **GPU** | NVIDIA, on an x86_64 host. Linux and Windows: consumer compute capability 7.5 / 8.6 / 8.9 / 12.0 (RTX 20/30/40/50, T4, A10/A40, L4/L40, RTX PRO 6000 Blackwell). Not published: server SM 8.0/9.0/10.0/10.3, embedded 8.7/11.0/12.1, and Grace (aarch64) systems |
| **VRAM** | 6 GB+ (low-VRAM GPUs stream blocks automatically; `pinned_memory` ON speeds up streaming when system RAM is plentiful) |
| **Driver** | NVIDIA ≥ 575 (CUDA 12 engine) or ≥ 580 (CUDA 13 engine; SM120 native 4-bit acceleration requires R615+/R620+) |
| **CUDA Runtime** | PyTorch built for CUDA 12.6 or newer (CUDA 12 engine) or CUDA 13.0 or newer (CUDA 13 engine); the engine matches PyTorch's CUDA major |
| **cuDNN** | 9.x |
| **OS** | Linux (glibc 2.31+) or Windows 10/11 |
| **Python** | 3.9+ (ComfyUI's embedded Python) |
| **Engine build** (0.0.26, Linux & Windows) | CUDA 13.0 / 13.2.86 (CUDA 13 engine; SM120 built with NVCC 13.2.86) and CUDA 12.9 (CUDA 12 engine); OpenSSL / curl linked statically |

### 2.4 Runtime Dependencies

#### Linux

```bash
# CUDA 12 runtime libraries
sudo apt install cuda-libraries-12-9

# cuDNN 9
sudo apt install libcudnn9-cuda-12

# --- OR ---

# CUDA 13 runtime libraries
sudo apt install cuda-libraries-13-0

# cuDNN 9
sudo apt install libcudnn9-cuda-13
```

#### Windows

- **NVIDIA Driver** ≥ 575 for a CUDA 12 engine, ≥ 580 for CUDA 13 (provides CUDA runtime DLLs)
- **Visual C++ Redistributable** 2015-2022 ([download](https://aka.ms/vs/17/release/vc_redist.x64.exe))
- **cuDNN 9.x** ([download](https://developer.nvidia.com/cudnn))

### 2.5 Engine Install (Linux and Windows)

No extra Python package is needed: the installer uses Python's standard library. At every ComfyUI start, in the
background, it:

1. reads the release list on [ModelScope `QuantFunc/Plugin`](https://www.modelscope.cn/models/QuantFunc/Plugin) (HTTPS
   only) and picks the newest engine compatible with this plugin;
2. picks the engine for your setup, for torch's CUDA version (12 or 13) and your GPU's architecture (the GPU ComfyUI runs
   on), from the release's `sets.json`. An engine holds exactly one consumer architecture (`sm_75`/`sm_86`/`sm_89`/`sm_120`); an architecture the release does not
   publish is refused with its SM number, never given another's. On both Linux and Windows that is the platform host library (`libquantfunc.so` / `quantfunc.dll`, or `-12` for CUDA 12) plus the matching per-architecture CUDA kernel package (`libquantfunc_kernels.{so,dll}`, or `-12` for CUDA 12);
3. downloads it, checks each file's SHA-256 against the release's `verify.json` (on Linux also that host and kernel come
   from one build), and installs it into `bin/<linux|windows>/<version>-<architecture>-cu<major>/` — all or nothing.
   A new version goes into a new folder. A version republished under the same number is downloaded again into
   the same folder and replaces the files there; on Windows, while a second running ComfyUI still has that DLL
   loaded, the replacement has to wait until that instance exits.

Before every load the plugin hashes the installed files again: a file that changed on disk is not loaded, and it is
downloaded again. Offline, the installed engine stays in use. Several ComfyUI instances with different GPUs can share one
plugin folder; each uses the engine for its own GPU. One ComfyUI serves one GPU architecture: a pipeline on a GPU of
another architecture is refused. To use both, run one ComfyUI per GPU architecture, each started with
`CUDA_VISIBLE_DEVICES` set to its GPU.

`verify.json` proves the files are the ones published in that same ModelScope repository. It is an integrity check, not a
signature: it does not protect against the repository itself being changed.

**Offline mode and local engine builds:** set `QF_AUTO_UPDATE=0` to disable startup update checks completely and keep
using the already-installed local engine offline (zero network requests). To load your own engine build directly, point
`QF_NATIVE_SO_PATH` at the absolute path of `libquantfunc.so` (Windows: `quantfunc.dll`); the installer then skips all
downloads and checks.

### 2.6 Verify Installation

After ComfyUI starts, the console shows one of these lines when the installer installs, cannot install, fails or keeps
out; a start whose engine is already current prints nothing:

```
[qf_native] installed QuantFunc engine <version> for <class> GPUs, CUDA <major>
[qf_native] QuantFunc engine not installed: <why this machine cannot take one>
[qf_native] QuantFunc engine update failed (<reason>); the installed engine <version> stays in use
[qf_native] QuantFunc engine update failed (<reason>); no engine is installed
[qf_native] QuantFunc engine auto-update skipped: QF_AUTO_UPDATE disabled automatic engine updates (using installed engine <version>)
```

A loader run during the first download stops with "still downloading": queue the prompt again after the `installed` line.

### 2.7 Upgrading from 0.0.05 / 0.0.06

- The old node set is retired: `QuantFuncGenerate`, `QuantFuncModelLoader`, `QuantFuncBuildPipeline` and the
  format-adapter nodes. Each model family now has its own loader (**QuantFunc MiniMax-H3**, **LTX-2**, **Krea-2** and
  **Qwen-Image-2.1 Loader**), which feeds ComfyUI's stock **KSampler** and ComfyUI's own text encoder and VAE nodes.
- A workflow saved with the old nodes opens with those nodes missing: replace them with the loader for its model and a
  stock KSampler. The workflows in [`example_workflows/`](../example_workflows/) show the wiring.
- The first ComfyUI start after the automatic update can show no QuantFunc nodes at all. Restart ComfyUI once more.

### 2.8 Network, Offline Mode & User Terms

- **Official / Standard Quantized Models (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`):** Run **100% offline** with **zero network requests** and **no API key required**.
- **QuantFunc INT4 Series Models:** Only perform a **one-time HTTPS metadata download on the first load** of a model and cache it locally; all subsequent loads and inference runs execute **100% offline** with zero background heartbeats and zero telemetry.
- **Engine Auto-Update Opt-Out (Air-Gapped Machines):** Set `QF_AUTO_UPDATE=0` or `QF_NATIVE_SO_PATH` (see [2.5](#25-engine-install-linux-and-windows)) to disable startup update checks completely.
- Full details: [`docs/NETWORK.md`](NETWORK.md) · [`LICENSE`](../LICENSE) · [`SECURITY.md`](../SECURITY.md).

## 3. Usage

### Quick Start

Put a QuantFunc model file in ComfyUI's `models/diffusion_models/`, add the QuantFunc loader for it (**QuantFunc
MiniMax-H3**, **LTX-2**, **Krea-2** or **Qwen-Image-2.1 Loader**) where ComfyUI's diffusion-model loader would go, pick
the file, and keep ComfyUI's own text encoder, VAE and sampler nodes. The Qwen-Image-2.1 workflows in
[`example_workflows/`](../example_workflows/) show the wiring.

### 3.1 QuantFunc Models

QuantFunc's 4-bit models are on [ModelScope](https://www.modelscope.cn/models/QuantFunc) and
[HuggingFace](https://huggingface.co/QuantFunc).

### 3.2 LoRA Format Conversion (Native Loaders)

The native loaders (Krea-2 / Qwen-Image-2.1 / LTX-2 / MiniMax-H3) adapt ONE LoRA format — diffusers/PEFT
canonical. Convert kohya / ai-toolkit LoRAs once with the bundled pure-Python tool (no
torch, no GPU, lossless byte-copy):

```bash
python3 scripts/qf_lora_convert.py --in my_kohya_lora.safetensors --out my_lora-diff.safetensors
```

> **[LoRA Format Converter →](lora-convert.md)**

### 3.3 INT8 ConvRot Checkpoint Conversion

Convert BF16 / FP16 / FP32 floating-point, FP8, or community non-canonical INT8 checkpoints across all 8 QuantFunc families into canonical `INT8 ConvRot` (`groupsize=256`) using the standalone tool (zero repo imports; `--inspect` uses Python stdlib only with zero `torch`, conversion uses `torch` only):

```bash
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --inspect
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --out model_int8_convrot.safetensors --device cuda --verify
```

> **[INT8 ConvRot Checkpoint Converter →](checkpoint-convert.md)**

### 3.4 Example Workflows

Qwen-Image-2.1 native-loader workflows are in [`example_workflows/`](../example_workflows/) — ComfyUI lists them under
**Templates → ComfyUI-QuantFunc**. They use the stock `CLIPLoader` (type `qwen_image`), `TextEncodeQwenImage21`, VAE and
`KSampler`; only the transformer loader is QuantFunc's. The VAE is RGBA, so `VAE Decode` + `Save Image` keep transparency.
The loaders' `quality_enhance` switch (MiniMax-H3, LTX-2, Krea-2 and Qwen-Image-2.1; default OFF): OFF is faster; the
subject and scene stay the same, but details such as poses, faces or small objects can differ. ON gives the highest
quality. Changing it never reloads the model.
The loaders' `pinned_memory` switch (default OFF across all 6 loaders): ON is faster on graphics cards with little VRAM.
When enough RAM is free, the model is kept in locked system memory, which the rest of the PC cannot use while
the model is loaded; on a PC with little RAM this can make the system unstable. Changing it reloads the model. It applies
to the whole ComfyUI session: once any loader turns it on, it stays on for every model until ComfyUI restarts.
The MiniMax-H3 and LTX-2.5 loaders accept two-stage (double-sampling) workflows as they are. The MiniMax-H3
`audio_enhance` switch is deprecated and ignored by the PC Engine (retained only so older saved workflows continue to load cleanly).
Several loaders that name the same transformer file share one copy of the model in memory. `quality_enhance`,
`attention_backend`, `sparse_attn`, `step_cache`, and `block_cache` apply per loader, at each run, so a
two-pass workflow can use a fast loader for the first pass and a quality loader for the second without loading the model
twice. A different transformer file or `pinned_memory` setting loads a second copy.

**Reference conditioning speedup (`refs_speedup`):** On `QuantFuncH3Loader`, `QuantFuncH3ImageLoader`, `QuantFuncQwenImage21Loader`, and `QuantFuncMOSSImageLoader`, `refs_speedup` defaults to `False` (disabled for custom or text-only workflows) and is pre-enabled (`True`) across all 13 shipped reference-conditioned workflows to speed up runs automatically in exact reference wiring order (restoring full references on the final pass for MiniMax-H3 4-step and the final two passes for Flex 6-step). To supply custom masks or manual thresholds, insert an optional standalone `QuantFuncConditionSelect` node downstream (it overrides the loader switch completely).

| File | Use Case |
|------|----------|
| `QuantFunc-QwenImage21-t2i.json` | text-to-image |
| `QuantFunc-QwenImage21-t2i-transparent.json` | text-to-image with a transparent background (RGBA PNG) |
| `QuantFunc-QwenImage21-edit.json` | image edit, one reference (`<image1>`) |
| `QuantFunc-QwenImage21-edit-multi-reference.json` | image edit, two references (the official example) |
| `QuantFunc-QwenImage21-edit-remove-background.json` | remove the background → transparent PNG |
| `QuantFunc-Krea2-t2i.json` | Krea-2 text-to-image |
| `QuantFunc-Krea2-t2i-double-sampling.json` | Krea-2 text-to-image in two passes: a fast loader at 1024x1024, then 1.5x latent upscale and a quality loader at 1536x1536 (one shared model) |
| `QuantFunc-LTX25-t2v.json` | LTX-2.5 text-to-video with audio, the official two-stage pipeline (`QuantFunc Video Resolution` `720p` `16:9` -> `640x352` Stage 1, then 2x latent upsampler and refine at `1280x704`; `attention_backend` int8, `sparse_attn` fast) |
| `QuantFunc-MiniMaxH3-fl2va-4step.json` | MiniMax-H3 first/last frame to video with audio (official `INT8 ConvRot` + LightX2V 4-step LoRA, 4-step single sampling, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json` | video with audio in two stages on one 4-step (`1+3`) schedule (official `INT8 ConvRot` + LightX2V 4-step LoRA, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 1 step at 672x384, then pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` (with `nearest-exact` fallback, no decode / encode), and remaining 3 steps at 1344x768; first/last reference image nodes are bypassed by default |
| `QuantFunc-MiniMaxH3-ref2va-4step.json` | MiniMax-H3 reference images to video with audio (official `INT8 ConvRot` + LightX2V 4-step LoRA, 4-step single sampling, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json` | reference-image video with audio in two stages on one 4-step (`1+3`) schedule (official `INT8 ConvRot` + LightX2V 4-step LoRA, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` default `768p 16:9` = `896x512 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 1 step at 896x512, then pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` (with `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768 |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step.json` | MiniMax-H3 first/last frame to video with audio (official `INT8 ConvRot` + `flex_bf16` LoRA, 6-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json` | MiniMax-H3 official `INT8 ConvRot` + `flex_bf16` LoRA in two stages on one 6-step (`3+3`) schedule (`lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 672x384, then pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` (with `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768; first/last reference image nodes are bypassed by default |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step.json` | MiniMax-H3 reference images to video with audio (official `INT8 ConvRot` + `flex_bf16` LoRA, 6-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json` | MiniMax-H3 reference-image official `INT8 ConvRot` + `flex_bf16` LoRA in two stages on one 6-step (`3+3`) schedule (`lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFunc Video Resolution` default `768p 16:9` = `896x512 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 896x512, then pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` (with `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768 |

**MiniMax-H3 Neural Latent Upscaler:**
Download [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors) (Apache-2.0 weights, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/`. All four MiniMax-H3 double-sampling workflows select this checkpoint in the `QuantFunc MiniMax-H3 Latent Upscale` (`QuantFuncH3LatentUpscale`) node's `upscale_model` dropdown (`sharpness = 3`; set `upscale_model` to `none` for classic `nearest-exact` interpolation), and MiniMax-H3 video decoding automatically applies transparent post-decode clarity restoration with no extra workflow node required.

**MiniMax-H3 single-stage vs. double-sampling & best-quality tips / 使用与最佳画质建议:**
- **English:** All `LTX-2.5` and `MiniMax-H3` video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging all 4 controls directly in one node (`resolution` `320p` / `480p` / `720p` / `768p` / `1080p`, `aspect_ratio`, `upscale_ratio`, and `upscale_method` — no longer collapsed in Advanced) with live Stage 1 / Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). In double-sampling MiniMax-H3 workflows, `QuantFuncH3LatentUpscale` connects `target_width`, `target_height`, and `upscale_method` directly from `QuantFunc Video Resolution` (with fallback `scale_by` tucked in Advanced) for pure-latent neural upscaling with `nearest-exact` fallback (zero VAE decode/encode; `2.0x` for FL2VA and `1.5x` for Ref2VA) and zero rounding drift across every resolution tier and aspect ratio. Recommend pure-latent **double-sampling** at `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All MiniMax-H3 workflows enable `quality_enhance` by default: turning it `OFF` speeds up generation with some fine-detail loss (recommended `OFF` for calm dialogue / low-motion scenes, and `ON` for action / high-motion scenes). Loader default is `attention_backend = auto` (`i4xi8`) (all video workflows — LTX-2.5 and MiniMax-H3 — ship pre-set to `int8` + `sparse_attn = fast`); for maximum quality, switch `attention_backend` to `int8` or `fp16`, enable `quality_enhance`, set `sparse_attn` to `quality` or `off`, and on video loaders (`LTX-2.5` and `MiniMax-H3`) disable `block_cache` / `step_cache` (`0`). Every example workflow embeds a bilingual (English + 中文) `MarkdownNote` with workflow-specific instructions.
- **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`）：将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个控件全部直接收敛在同一个节点中（不再折叠于 Advanced），节点内实时预览并在底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height` 与 `upscale_method`。双采 MiniMax-H3 工作流将 `output_width`、`output_height` 与 `upscale_method` 直接连入 `QuantFuncH3LatentUpscale`（`scale_by` 回退参数收于 Advanced），以纯潜空间神经超分（可回退 `nearest-exact`，无 VAE 解码/重编码；FL2VA 预置 `2.0x`，Ref2VA 保持 `1.5x`）消除任何取整偏差。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 时使用**双采**工作流；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 比例建议使用**单采**工作流。所有 MiniMax-H3 工作流默认开启 `quality_enhance`：关闭可加速但细节会有损失（**建议文戏关闭、武戏开启**）。加载器默认 `attention_backend = auto`（`i4xi8`；所有视频工作流 LTX-2.5 与 MiniMax-H3 均预置 `int8` + `sparse_attn = fast`）；追求最佳画质时可手动改为 `int8` 或 `fp16`，开启 `quality_enhance`，将 `sparse_attn` 设为 `quality` 或 `off`，并在视频加载器（`LTX-2.5`、`MiniMax-H3`）上关闭 `block_cache` / `step_cache`（设为 `0`）。每个示例工作流均内置中英文 `MarkdownNote` 详细说明。

### 3.5 VRAM

A QuantFunc model takes part in ComfyUI's own memory management like any other model: ComfyUI sees its full size and
what it holds on the GPU, frees VRAM for it before it loads, and asks it for VRAM back when another model needs room.
The engine then gives back the memory it is not using and reports what it freed. When ComfyUI itself runs short of VRAM
during a run, the engine gives up its idle memory the same way. When the card cannot hold all of a model's weights,
the engine streams the rest from system memory during the run instead of failing; it runs out of memory only when one
step's working set does not fit on the card.

## 4. Troubleshooting

| Issue | Solution |
|-------|----------|
| "no QuantFunc engine is installed" / "still downloading" | The console's `[qf_native]` line from the start says why (still downloading, not installable here, update failed); see 2.5 and 2.6 |
| Engine library not found | Check the console's `[qf_native]` install line (2.6); the engine installs on the next start |
| Console shows only warnings | That is the default: the engine prints only warnings and errors |
| cuDNN BAD_PARAM | Delete cuDNN algo cache and retry |
| The engine cannot be downloaded (offline) | Pre-install the engine once or point `QF_NATIVE_SO_PATH` at your local engine binary, and set `QF_AUTO_UPDATE=0` (2.5) |
