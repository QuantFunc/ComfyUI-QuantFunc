# Installation and Usage

[Back to the homepage](../README.md)

## 2. Installation

### 2.1 Method A: Clone from Git (Recommended)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
cd ComfyUI-QuantFunc
python3 update.py --engine-only
```

On Windows ComfyUI portable, run `..\..\..\python_embeded\python.exe update.py --engine-only` inside
`ComfyUI\custom_nodes\ComfyUI-QuantFunc`. ComfyUI startup **never** auto-downloads binaries or makes
background network requests (see [2.5](#25-engine-install-linux-and-windows)).

### 2.2 Method B: Manual Installation

1. Download or clone this repository into `ComfyUI/custom_nodes/`:

```
ComfyUI/
└── custom_nodes/
    └── ComfyUI-QuantFunc/
        ├── __init__.py                  all 13 model loaders, QuantFuncFastVAE, QuantFuncH3VAE, QuantFuncIdeogram46Scheduler, QuantFunc Native LoRA, QuantFunc MiniMax-H3 Latent Upscale, QuantFunc MiniMax-H3 Progressive Sampler, QuantFunc Face Detect, QuantFunc Region Refine, and QuantFunc Video Resolution
        ├── update.py                    standalone cross-platform manual updater (git pull --ff-only + SHA-256 engine install)
        ├── qf_fast_vae.py               QuantFunc Universal Fast VAE (2D/3D Conv-ResNet VAEs with automatic fallback)
        ├── qf_face_detect.py            decoupled model-agnostic face detector node with shot-cut detection and 5-point geometry gating (pure ONNX prioritized: 2.5g_bnkps.onnx SCRFD-2.5G, YuNet, YOLO-face; legacy .pt local trusted pickle)
        ├── qf_region_refine.py          cross-model region refinement node consuming QF_REGION_TRACK (zero-copy pass-through on empty tracks, adaptive_denoise, identity_anchor / ref_images, temporal chunking)
        ├── qf_h3_latent_upscaler.py     FP32 2D/3D neural latent upscaler for MiniMax-H3 double-sampling (MIT-attributed architecture; loads safetensors from models/latent_upscale_models/, sharpness=1)
        ├── qf_h3_progressive_sampler.py single-pass progressive Euler sampler for MiniMax-H3 with zero-restart single-stream audio handoff
        ├── qf_h3_flex_scheduler.py      MiniMax-H3 Flex sigma scheduler (4/6/7/8/9/10 steps; standard, two_stage_sharp, and curved_4step presets)
        ├── qf_video_resolution.py       unified 320p / 480p / 720p / 768p / 1080p video resolution selector + upscale_ratio + upscale_method (MiniMax-H3 and LTX-2.5)
        ├── qf_engine.py                 the engine bridge and manual engine installer
        ├── qf_*_modelpatcher.py         one per model family (13 families)
        ├── configs/                     one folder per model preset (13 presets)
        ├── docs/                        user guide, LoRA & checkpoint conversion docs, network policy
        ├── example_workflows/           38 ready-to-run ComfyUI workflows (36 generation across all 13 model families + 2 standalone FaceRefine post-processing)
        ├── scripts/                   standalone conversion tools (qf_lora_convert.py, qf_checkpoint_convert.py)
        ├── web/                       frontend extensions (API key, loader migration, note readability, resolution preview)
        └── bin/
            ├── linux/
            │   ├── version.json       this plugin's version: it picks the compatible engine
            │   └── <version>-<class>-cu<major>/   the installed engine (created by update.py, see 2.5)
            └── windows/
                └── version.json
```

2. Run `python3 update.py --engine-only` (or `..\..\..\python_embeded\python.exe update.py --engine-only` on Windows) to install the verified native engine, then start ComfyUI (see 2.5).

3. To run an engine you built or staged yourself:
   - **Linux:** point `QF_NATIVE_SO_PATH` to your `libquantfunc.so` (see 2.5).
   - **Windows:** point `QF_NATIVE_SO_PATH` to your `quantfunc.dll` (see 2.5).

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
| **Engine build** (0.0.27, Linux & Windows) | CUDA 13.0 / 13.2.86 (CUDA 13 engine; SM120 built with NVCC 13.2.86) and CUDA 12.9 (CUDA 12 engine); OpenSSL / curl linked statically |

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

### 2.5 Engine Install & Manual Update (Linux and Windows)

ComfyUI startup makes **zero network requests** and never auto-downloads binaries in the background. To install or update the plugin and native engine, run the bundled two-phase `update.py` script (uses Python's standard library only):

```bash
# Update plugin (git pull --ff-only) + install/update native engine
python3 update.py

# Install or update only the native engine binary (no git pull)
python3 update.py --engine-only

# Check if a newer engine is available without modifying disk
python3 update.py --check

# Preview actions without downloading or writing
python3 update.py --dry-run

# Windows ComfyUI portable (run inside ComfyUI\custom_nodes\ComfyUI-QuantFunc)
..\..\..\python_embeded\python.exe update.py
```

Key flags: `--check`, `--dry-run`, `--engine-only`, `--git-only`, `--source auto|modelscope|github`, `--base-url <https://...>`, `--allow-private-mirror`, `--cuda 12|13`, `--sm 75|86|89|120`, `--force`, and `--json`.

When invoked, `update.py`:

1. optionally fast-forwards the standalone plugin repository (`git pull --ff-only`, `shell=False`) and re-execs Phase 2 so updated manifests take effect;
2. queries [ModelScope `QuantFunc/Plugin`](https://www.modelscope.cn/models/QuantFunc/Plugin) and/or GitHub Releases (HTTPS-only with SSRF & `HTTPS_PROXY` tunnel verification, plus dual-stack IPv4 fallback) and picks the newest engine compatible with `bin/<os>/version.json`;
3. selects the exact package for your CUDA major (12 or 13) and consumer GPU architecture (`sm_75`/`sm_86`/`sm_89`/`sm_120`) from `sets.json` — unsupported architectures are refused with their SM number, never given another's;
4. downloads and verifies each file's SHA-256 against `verify.json` (and build identity on Linux) before atomically installing into `bin/<linux|windows>/<version>-<architecture>-cu<major>/` (refusing symlinked `bin/` trees).

Before every load the plugin hashes the installed files again: a corrupted or tampered file is refused fail-closed with instructions to re-run `python update.py --engine-only --force`. Several ComfyUI instances with different GPUs can share one plugin folder; each uses the engine for its own GPU. One ComfyUI serves one GPU architecture: to use two GPU architectures on one host, run one ComfyUI per architecture with `CUDA_VISIBLE_DEVICES`.

`verify.json` proves the files are the ones published in that release source. It is an integrity check, not a signature.

**Offline mode and local engine builds:** Zero background network access is already the default (`QF_AUTO_UPDATE=0` is kept only as a deprecated no-op). To load your own engine build directly, point `QF_NATIVE_SO_PATH` at the absolute path of `libquantfunc.so` (Windows: `quantfunc.dll`), or pre-stage `bin/<os>/` using `python3 update.py --engine-only --cuda <12|13> --sm <75|86|89|120>` on a connected host.

### 2.6 Verify Installation

Run `python3 update.py --check` (or `--json` for machine-readable output) to confirm the installed engine version, CUDA major, and GPU architecture match your hardware. If ComfyUI starts without an installed engine, the loader fails cleanly with a message directing you to run `python update.py --engine-only`.

### 2.7 Upgrading from 0.0.05 / 0.0.06

- The old node set is retired: `QuantFuncGenerate`, `QuantFuncModelLoader`, `QuantFuncBuildPipeline` and the format-adapter nodes. Each of the 13 model families now has its own loader (`QuantFunc*Loader`), which feeds ComfyUI's stock samplers, text encoders, and either `QuantFuncFastVAE` (`QuantFunc Universal Fast VAE`), `QuantFuncH3VAE` (`QuantFunc Fast VAE`), or stock `VAELoader`.
- A workflow saved with the old nodes opens with those nodes missing: replace them with the loader for its model and a stock sampler. The 38 workflows in [`example_workflows/`](../example_workflows/) show the exact wiring.

### 2.8 Network, Offline Mode & User Terms

- **ComfyUI Startup:** Makes **zero network requests** (no background engine downloads or update checks; `QF_AUTO_UPDATE=0` is a deprecated no-op).
- **Official / Standard Quantized Models (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`):** Run **100% offline** with **zero network requests** and **no API key required**.
- **QuantFunc INT4 Series Models:** Only perform a **one-time HTTPS metadata download on the first load** of a model and cache it locally; all subsequent loads and inference runs execute **100% offline** with zero background heartbeats and zero telemetry.
- Full details: [`docs/NETWORK.md`](NETWORK.md) · [`LICENSE`](../LICENSE) · [`SECURITY.md`](../SECURITY.md).

## 3. Usage

### Quick Start

Put a QuantFunc or official quantized model file in ComfyUI's `models/diffusion_models/`, add the corresponding QuantFunc loader (**MiniMax-H3**, **MiniMax-H3-Image**, **LTX-2**, **Krea-2**, **Qwen-Image-2.1**, **MOSS-Image**, **FLUX.2**, **FLUX.3**, **Qwen-Image 60L**, **Wan 2.2**, **Ideogram 4.6**, **Z-Image**, or **FIBO 2.0**) where ComfyUI's diffusion-model loader would go, pick the file, and pair with `QuantFuncFastVAE` / `QuantFuncH3VAE` (or stock `VAELoader`) and stock text encoders and samplers. All 38 workflows in [`example_workflows/`](../example_workflows/) show the wiring.

### 3.1 QuantFunc Models

QuantFunc's 4-bit models are on [ModelScope](https://www.modelscope.cn/models/QuantFunc) and
[HuggingFace](https://huggingface.co/QuantFunc).

### 3.2 LoRA Format Conversion (Native Loaders)

The native loaders adapt ONE LoRA format — diffusers/PEFT canonical — across all 13 model families. Convert kohya / ai-toolkit LoRAs once with the bundled pure-Python tool (no torch, no GPU, lossless byte-copy):

```bash
python3 scripts/qf_lora_convert.py --in my_kohya_lora.safetensors --out my_lora-diff.safetensors
```

> **[LoRA Format Converter →](lora-convert.md)**

### 3.3 INT8 ConvRot Checkpoint Conversion

Convert BF16 / FP16 / FP32 floating-point, FP8, or community non-canonical INT8 checkpoints across all 13 Transformer families, LTX connectors, H3 video VAE, and 4D/5D Conv-ResNet VAEs (`flux2-vae`, `flux1-vae`, `wan-vae` → `int8_tensorwise`) using the standalone tool (zero repo imports; `--inspect` uses Python stdlib only with zero `torch`, conversion uses `torch` only):

```bash
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --inspect
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --out model_int8_convrot.safetensors --device cuda --verify
```

> **[INT8 ConvRot Checkpoint Converter →](checkpoint-convert.md)**

### 3.4 Example Workflows

All **38** shipped native-loader workflows live in [`example_workflows/`](../example_workflows/) — ComfyUI lists them under **Templates → ComfyUI-QuantFunc**.
The loaders' `quality_enhance` switch (default OFF on loaders and MiniMax-H3 4-step / 6-step workflows, ON in image workflows): OFF is faster; the subject and scene stay the same, while details such as poses, faces or small objects can differ. ON gives the highest quality. Changing it never reloads the model.
The loaders' `pinned_memory` switch (default OFF across all 13 loaders): ON is faster on graphics cards with little VRAM. When enough RAM is free, the model is kept in locked system memory, which the rest of the PC cannot use while the model is loaded; on a PC with little RAM this can make the system unstable. Changing it reloads the model. It applies to the whole ComfyUI session: once any loader turns it on, it stays on for every model until ComfyUI restarts.
The MiniMax-H3, LTX-2.5, and dual-expert Wan 2.2 14B loaders accept multi-stage workflows seamlessly (with automatic dual-transformer zero-stall weight handoff for Wan 2.2 High+Low 14B experts). The MiniMax-H3 `audio_enhance` switch is deprecated and ignored by the PC Engine (retained only so older saved workflows continue to load cleanly).
Several loaders that name the same transformer file share one copy of the model in memory. All **13** video and image loaders expose the same 5 runtime controls — `attention_backend`, `sparse_attn`, `step_cache` (default `0.0`), `block_cache` (default `0.0`), and `quality_enhance` — which apply per loader, at each run, so a two-pass workflow can use a fast loader for the first pass and a quality loader for the second without loading the model twice. A different transformer file or `pinned_memory` setting loads a second copy.

**Reference conditioning speedup (`refs_speedup`):** On all **10** reference-capable loaders (`QuantFuncH3Loader`, `QuantFuncH3ImageLoader`, `QuantFuncQwenImage21Loader`, `QuantFuncMOSSImageLoader`, `QuantFuncFlux2Loader`, `QuantFuncFlux3Loader`, `QuantFuncQwenImageLoader`, `QuantFuncIdeogram46Loader`, `QuantFuncZImageLoader`, and `QuantFuncFibo2Loader`), `refs_speedup` defaults to `False` (disabled for custom or text-only workflows) and is pre-enabled (`True`) across all **20** shipped reference-conditioned workflows to speed up runs automatically in exact reference wiring order (restoring full references on the final passes for MiniMax-H3 4-step and Flex 6-step). To supply custom masks or manual thresholds, insert an optional standalone `QuantFuncConditionSelect` node downstream (it overrides the loader switch completely).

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
| `QuantFunc-MiniMaxH3-fl2va-4step.json` | MiniMax-H3 first/last frame to video with audio (QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_fl2va_4step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot, 4-step single sampling, `euler` + `QuantFuncH3FlexScheduler` `curved_4step`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` off, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json` | MiniMax-H3 QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_fl2va_4step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot in two progressive stages on one 4-step (`2+2`) schedule (`euler` via `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` `curved_4step`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` off, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 2 steps at 672x384, then pure-latent `2.0x` FP32 neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 2 steps at 1344x768; first/last reference image nodes are bypassed by default |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step.json` | MiniMax-H3 first/last frame to video with audio (QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot, 6-step single sampling, `euler` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` balanced, `quality_enhance` off, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json` | MiniMax-H3 QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot in two progressive stages on one 6-step (`3+3`) schedule (`euler` via `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` balanced, `quality_enhance` off, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 672x384, then pure-latent `2.0x` FP32 neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768; first/last reference image nodes are bypassed by default |
| `QuantFunc-MiniMaxH3-ref2va-4step.json` | MiniMax-H3 reference images to video with audio (QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot, 4-step single sampling, `euler` + `QuantFuncH3FlexScheduler` `curved_4step`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` off, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json` | MiniMax-H3 reference-image QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot in two progressive stages on one 4-step (`2+2`) schedule (`euler` via `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` `curved_4step`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `768p 16:9` = `896x512 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` off, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 2 steps at 896x512, then pure-latent `1.5x` FP32 neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 2 steps at 1344x768 |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step.json` | MiniMax-H3 reference images to video with audio (QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_ref2va_6step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot, 6-step single sampling, `euler` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` balanced, `quality_enhance` off, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json` | MiniMax-H3 reference-image QuantFunc pre-fused `INT8 ConvRot` `minimax_h3_ref2va_6step_quantfunc_int8convRot.safetensors` + bypassed `QuantFuncNativeLoRA` demo slot in two progressive stages on one 6-step (`3+3`) schedule (`euler` via `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFuncFastVAE`, `QuantFunc Video Resolution` default `768p 16:9` = `896x512 -> 1344x768`, `attention_backend` int8, `sparse_attn` balanced, `quality_enhance` off, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 896x512, then pure-latent `1.5x` FP32 neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768 |
| `QuantFunc-MiniMaxH3-Image-t2i.json` | MiniMax-H3-Image text-to-image (`QuantFuncH3ImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-MiniMaxH3-Image-edit.json` | MiniMax-H3-Image reference editing (`QuantFuncH3ImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-MOSS-Image-t2i.json` | MOSS-Image text-to-image (`QuantFuncMOSSImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-MOSS-Image-edit.json` | MOSS-Image reference editing (`QuantFuncMOSSImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-QwenImage-t2i.json` | Qwen-Image 60L (`2512`) text-to-image (`QuantFuncQwenImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-QwenImage-edit.json` | Qwen-Image-Edit 60L (`2511`) multi-reference edit (`QuantFuncQwenImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Wan22-t2v-14B.json` | Wan 2.2 ONLY 14B T2V with dual High+Low noise `QuantFuncWan22Loader` experts + `QuantFuncFastVAE` |
| `QuantFunc-Wan22-i2v-14B.json` | Wan 2.2 ONLY 14B I2V with dual High+Low noise `QuantFuncWan22Loader` experts + `QuantFuncFastVAE` |
| `QuantFunc-Wan22-ti2v-5B.json` | Wan 2.2 ONLY 5B 48ch TI2V (`QuantFuncWan22Loader` + `QuantFuncFastVAE`) |
| `QuantFunc-Flux2-Klein-t2i.json` | FLUX.2 Klein text-to-image (`QuantFuncFlux2Loader` + `QuantFuncFastVAE`) |
| `QuantFunc-Flux2-Klein-edit.json` | FLUX.2 Klein multi-reference edit (`QuantFuncFlux2Loader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Flux3-t2i.json` | FLUX.3 Image text-to-image (`QuantFuncFlux3Loader` + `QuantFuncFastVAE`) |
| `QuantFunc-Flux3-edit.json` | FLUX.3 Image multi-reference edit (`QuantFuncFlux3Loader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Ideogram46-t2i.json` | Ideogram 4.6 dev ONLY 12-step CFG-free T2I (`QuantFuncIdeogram46Loader` + `QuantFuncIdeogram46Scheduler` + `QuantFuncFastVAE`) |
| `QuantFunc-Ideogram46-edit.json` | Ideogram 4.6 dev ONLY 12-step CFG-free multi-reference edit (`QuantFuncIdeogram46Loader` `refs_speedup=True` + `QuantFuncIdeogram46Scheduler` + `QuantFuncFastVAE`) |
| `QuantFunc-ZImage-Turbo-t2i.json` | Z-Image Turbo 8-step T2I (`QuantFuncZImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-ZImage-Omni-edit.json` | Z-Image Omni multi-reference edit (`QuantFuncZImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Fibo2-t2i.json` | FIBO 2.0 Dev 50-step T2I with `text_render` support (`QuantFuncFibo2Loader` + `QuantFuncFastVAE`) |
| `QuantFunc-Fibo2-edit-turbo.json` | FIBO 2.0 Edit-Turbo 4-step image edit (`QuantFuncFibo2Loader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Fibo2-edit-multi-reference.json` | FIBO 2.0 Dev multi-reference edit (`QuantFuncFibo2Loader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-FaceRefine-Video.json` | Standalone video face/region post-processing (`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> SaveVideo`, lossless `audio`/`fps`/`bit_depth`/`color_space`; default `QuantFuncH3Loader` Ref2VA 4-step + `QuantFuncFastVAE`, swappable to 6-step Flex / Wan 2.2 / LTX-2.5) |
| `QuantFunc-FaceRefine-Image.json` | Standalone image face/region post-processing (`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`, lossless RGBA alpha; default `QuantFuncH3ImageLoader` + `QuantFuncFastVAE`, swappable to MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0) |

**MiniMax-H3 FP32 2D/3D Neural Latent Upscaler & Progressive Sampler:**
Download [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors) (Apache-2.0 weights, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/`. All 4 MiniMax-H3 double-sampling workflows (4-step `2+2` and Flex 6-step `3+3`) wire **`QuantFuncH3ProgressiveSampler`** (single-stream zero-restart audio handoff) selecting this checkpoint in `upscale_model` at `sharpness = 1` (also supported by standalone `QuantFunc MiniMax-H3 Latent Upscale` / `QuantFuncH3LatentUpscale`; runs in full FP32, auto-detects both 2D and 3D safetensors checkpoints, and falls back to `nearest-exact` when `upscale_model` is `none`). MiniMax-H3 video decoding automatically applies transparent post-decode clarity restoration with no extra workflow node required.

**In-Workflow Muted & Standalone Face / Region Refinement (`QuantFuncFaceDetect` -> `QuantFuncRegionRefine`):**
All 8 MiniMax-H3 video workflows include a default-muted (`mode: 2`) blue `Optional Face Refine` group reusing the workflow's already-loaded model, `QuantFuncFastVAE`, conditioning, and audio (right-click the group -> **Set Group Nodes to Always** or press `Ctrl+M` to produce a side-by-side `_face_refined` video). All other 28 generation workflows stay cleanly decoupled. For files already on disk, run `QuantFunc-FaceRefine-Video.json` (lossless audio/fps/bit_depth/color_space via `LoadVideo -> GetVideoComponents -> CreateVideo`) or `QuantFunc-FaceRefine-Image.json` (lossless RGBA alpha via `LoadImage -> SaveImage`). Download pure ONNX detector [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx) (~3.3 MB SCRFD-2.5G; fallback `det_2.5g.onnx` in [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip); zero automatic downloads; legacy `.pt` files use local trusted pickle loading) into `ComfyUI/models/facedetection/2.5g_bnkps.onnx`. Supports hard-cut per-shot isolation (`shot_cut_detect`), adaptive sharpness-aware denoise (`adaptive_denoise`), same-video close-up & optional `ref_images` identity anchoring (`identity_anchor`), and temporal chunking (`chunk_frames`/`overlap_frames`).

**MiniMax-H3 single-stage vs. double-sampling & best-quality tips / 使用与最佳画质建议:**
- **English:** All `LTX-2.5` and `MiniMax-H3` video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging all 4 controls directly in one node (`resolution` `320p` / `480p` / `720p` / `768p` / `1080p`, `aspect_ratio`, `upscale_ratio`, and `upscale_method` — no longer collapsed in Advanced) with live Stage 1 / Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). In double-sampling MiniMax-H3 workflows, `QuantFunc Video Resolution` feeds Stage 1 size, Stage 2 `output_width`/`output_height`, and `upscale_method` directly into `QuantFuncH3ProgressiveSampler` (powered by FP32 `QuantFuncH3LatentUpscale` at `sharpness = 1` with `nearest-exact` fallback, zero VAE decode/encode, and zero-restart single-stream audio; `2.0x` for FL2VA and `1.5x` for Ref2VA). Recommend pure-latent **double-sampling** at `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. MiniMax-H3 4-step and 6-step workflows disable `quality_enhance` by default (recommended `OFF` for calm dialogue / low-motion scenes and faster runs, and `ON` for action / high-motion scenes to improve fine detail; image workflows keep `quality_enhance` ON by default). Loader default is `attention_backend = auto` (`i4xi8`; LTX-2.5 and MiniMax-H3 video workflows ship pre-set to `int8`, with `sparse_attn = fast` on LTX-2.5 and MiniMax-H3 4-step workflows, and `sparse_attn = balanced` on MiniMax-H3 6-step workflows); for maximum quality, switch `attention_backend` to `int8` or `fp16`, enable `quality_enhance`, set `sparse_attn` to `quality` or `off`, and across all 13 loaders (including `LTX-2.5` and `MiniMax-H3` video loaders and all image loaders) keep `block_cache` / `step_cache` disabled (`0.0`). All 37 Fast-VAE-capable workflows wire `QuantFuncFastVAE` (single `vae_name` dropdown with the built-in default optimal acceleration recipe matching `QuantFuncH3VAE`, zero manual tuning), and all 8 MiniMax-H3 video workflows standardize `CLIPLoader` to cross-platform `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` with `QuantFuncNativeLoRA` kept in Bypass (`mode: 4`) as a demo slot for the pre-fused QuantFunc checkpoints. Every example workflow embeds a bilingual (English + 中文) `MarkdownNote` with workflow-specific instructions.
- **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`）：将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个控件全部直接收敛在同一个节点中（不再折叠于 Advanced），节点内实时预览并在底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height` 与 `upscale_method`。双采 MiniMax-H3 工作流将 Stage 1 分辨率、Stage 2 `output_width` / `output_height` 与 `upscale_method` 直接接入 `QuantFuncH3ProgressiveSampler`（内置全 FP32 `QuantFuncH3LatentUpscale` 神经超分 `sharpness = 1`，可回退 `nearest-exact`，零 VAE 解码/重编码，音频单流无重启；FL2VA 预置 `2.0x`，Ref2VA 保持 `1.5x`）。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 时使用**双采**工作流；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 比例建议使用**单采**工作流。MiniMax-H3 4 步与 6 步工作流默认关闭 `quality_enhance`（**建议文戏关闭提速、武戏开启保细节**；图像工作流默认开启）。加载器默认 `attention_backend = auto`（`i4xi8`；LTX-2.5 与 MiniMax-H3 视频工作流均预置 `int8`，LTX-2.5 与 MiniMax-H3 4 步预置 `sparse_attn = fast`、MiniMax-H3 6 步预置 `sparse_attn = balanced`）；追求最佳画质时可手动改为 `int8` 或 `fp16`，开启 `quality_enhance`，将 `sparse_attn` 设为 `quality` 或 `off`，并在全部 13 款加载器（含 `LTX-2.5` 与 `MiniMax-H3` 视频加载器及全部图像加载器）上关闭 `block_cache` / `step_cache`（设为 `0.0`）。全部 37 份支持高速 VAE 的工作流均已统一切换 `QuantFuncFastVAE`（与原生 `VAELoader` 同样只需选择 VAE 文件，内置与 `QuantFuncH3VAE` 一致的默认最优加速配方、无需手动调参）；全部 8 份 MiniMax-H3 视频工作流统一加载跨四平台 `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，并默认加载预融合 QuantFunc 模型、保留 `QuantFuncNativeLoRA` 处于 Bypass（`mode: 4`）演示态。每个示例工作流均内置中英文 `MarkdownNote` 详细说明。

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
| "no QuantFunc engine is installed" | Run `python3 update.py --engine-only` (or `..\..\..\python_embeded\python.exe update.py --engine-only` on Windows); ComfyUI startup never downloads binaries automatically (see 2.5) |
| Engine library not found / checksum mismatch | Re-run `python3 update.py --engine-only --force` or set `QF_NATIVE_SO_PATH` to a verified local engine library (2.5) |
| Console shows only warnings | That is the default: the engine prints only warnings and errors |
| cuDNN BAD_PARAM | Delete cuDNN algo cache and retry |
| The engine cannot be downloaded (offline) | Pre-stage `bin/<os>/` from a connected host, point `QF_NATIVE_SO_PATH` at your local engine binary, or use `--base-url ... --allow-private-mirror` (2.5) |
