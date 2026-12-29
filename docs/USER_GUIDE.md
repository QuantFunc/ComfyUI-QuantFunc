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
        ├── __init__.py                  all 14 model loaders, QuantFuncMultiGPUConfig, QuantFuncFastVAE, QuantFuncH3VAE, QuantFuncIdeogram46Scheduler, QuantFunc Native LoRA, QuantFunc MiniMax-H3 Latent Upscale, QuantFunc MiniMax-H3 Progressive Sampler, QuantFunc Face Detect, QuantFunc Region Refine, QuantFunc Video Resolution, PSSR, Open-H3 Regenerate, and SeedVR2/RelayVSR/FlashVSR nodes
        ├── update.py                    standalone cross-platform manual updater (Cloudflare R2 https://releases.quantfunc.com/engine + cryptographically signed release pointer + --mirror cn + --print-gpu-id; Windows Authenticode via Google Cloud & SSL.com coming soon)
        ├── qf_multigpu.py               QuantFuncMultiGPUConfig pure-wire node (auto / ulysses_sp / cfg_parallel / stage_split)
        ├── qf_fast_vae.py               QuantFunc Universal Fast VAE (14/14 families incl. LTX-2.5 Video NA/Conv + Audio VAEs, parallel_rank_pin)
        ├── qf_face_detect.py            decoupled model-agnostic face detector node with shot-cut detection and 5-point geometry gating (pure ONNX prioritized: 2.5g_bnkps.onnx SCRFD-2.5G, YuNet, YOLO-face; legacy .pt local trusted pickle)
        ├── qf_region_refine.py          cross-model FaceRefine v2 node consuming QF_REGION_TRACK (5-layer Identity & Hungarian 1:1 locking, RePaint, refine_mode/face_id_model, multi-GPU dispatch)
        ├── qf_h3_latent_upscaler.py     auto-dtype 2D/3D neural latent upscaler for MiniMax-H3 double-sampling (BF16 on RTX 30-series+, FP32 on older GPUs/CPU; QF_UPSCALER_DTYPE=fp32 optional; MIT-attributed architecture; loads safetensors from models/latent_upscale_models/, sharpness=1)
        ├── qf_h3_progressive_sampler.py single-pass progressive sampler for MiniMax-H3 with optional SAMPLER input (default lcm; optional sigmas defaults to standard) and zero-restart single-stream audio handoff
        ├── qf_h3_flex_scheduler.py      MiniMax-H3 Flex sigma scheduler (4/6/7/8/9/10 steps; standard, two_stage_sharp, curved_4step, and simple presets)
        ├── qf_video_resolution.py       unified 320p / 480p / 720p / 768p / 1080p / 2k / 4k video resolution selector + upscale_ratio + upscale_method (MiniMax-H3, LTX-2.5; optional 2k/4k presets)
        ├── qf_pssr.py                   QuantFuncPSSRLoader & QuantFuncPSSRUpscale (fast / quality Wan-architecture 4K VSR)
        ├── qf_openh3_regenerate.py      QuantFuncOpenH3Regenerate (2K / 2K-IC / spatial-tiled 4K regeneration)
        ├── qf_vsr_*.py                  Top-3 VSR nodes (SeedVR2, RelayVSR x2/x4, FlashVSR / FlashVSR+) with secure artifact conversion
        ├── qf_fast_clip.py              QuantFuncFastCLIP universal accelerated text encoder (7 native architectures: Qwen3/Qwen3-VL, Qwen2.5-VL, Mistral, Llama, Gemma-3 for LTX-2.5, Gemma-4, UMT5-XXL; INT8 attention, NVFP4 / INT8 ConvRot / A8W4, optional sparse attention, transparent ComfyUI fallback)
        ├── qf_unload.py                 QuantFuncUnloadVRAM explicit VRAM offload / release node and untracked-handle reclaim helpers
        ├── qf_engine.py                 the engine bridge and manual engine installer (ABI v17 / Engine 0.0.31)
        ├── qf_*_modelpatcher.py         one per model family (14 families) + step-level refinement & Multi-GPU routing
        ├── configs/                     model presets + engine_manifest.json + VSR/PSSR configs
        ├── docs/                        user guide, runtime deps & update guide (RUNTIME_DEPS_INSTALL.md), LoRA & checkpoint conversion docs, network policy
        ├── skills/                      AI Agent Skills for automated install (quantfunc_install) & safe update (quantfunc_update)
        ├── example_workflows/           49 ready-to-run ComfyUI workflows (40 DiT/FaceRefine across all 14 model families + 9 Image/Video SR & Regeneration)
        ├── scripts/                   standalone conversion, HF model-card sync & verify_integrity tools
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
| **GPU** | NVIDIA, on an x86_64 host. Linux and Windows: consumer & workstation compute capability 7.5 / 8.6 / 8.9 / 12.0 (`SM75` / `SM86` / `SM89` / `SM120` — GeForce RTX 20/30/40/50 incl. 4090D/5090D, Tesla T4, RTX PRO 6000/5000/4500/4000/2000, L40S/L40/L20/L4/L2, RTX Ada, A40/A10/A10G/A16/A2, RTX A / Quadro RTX). Not published in desktop/workstation builds: datacenter GPU architectures (available via Enterprise custom licensing), embedded 8.7/11.0/12.1, and Grace (aarch64) systems |
| **VRAM** | 6 GB+ (low-VRAM GPUs stream blocks automatically; `pinned_memory` ON speeds up streaming when system RAM is plentiful) |
| **Driver** | NVIDIA ≥ 575 (CUDA 12 engine) or ≥ 580 (CUDA 13 engine; SM120 native 4-bit acceleration requires R615+/R620+) |
| **CUDA Runtime** | PyTorch built for CUDA 12.6+ (CUDA 12 engine) or CUDA 13.0+ (CUDA 13 engine); the engine matches PyTorch's CUDA major. **Zero `cuDNN 9.x` or legacy dependency archives required** (see [2.4](#24-runtime-dependencies) & [`RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md)) |
| **OS** | Linux (glibc 2.34+) or Windows 10/11 |
| **Python** | 3.10+ (ComfyUI's embedded Python) |
| **Engine build** (0.0.31, Linux & Windows) | Distributed via **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** — **Live now (`v0.0.31`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys + anti-downgrade + strong-ETag HTTP Range resume (206 Partial Content) + whole-file SHA-256; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once enabled in the signed manifest — no client update required) |

### 2.4 Runtime Dependencies

Engine `0.0.31` has **zero `cuDNN` dependency** and retires all legacy monolithic CUDA math/vision runtime archives. Full authoritative dependency tables (including exact official NVIDIA PyPI wheel names, sizes, SHA-256 digests, and anti-duplicate CUDA runtime rules) live in **[`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md)** and the automated Agent Skills **[`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md)** & **[`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md)**.

#### Standard ComfyUI (PyTorch CUDA 12 or 13 already installed)

- **Zero extra CUDA library downloads required:** Reuse PyTorch's matching CUDA runtime libraries. **Do NOT copy duplicate CUDA runtime shared libraries or DLLs into `bin/<os>/<ver>-<sm>-cu<12|13>/`** — duplicate copies cause library conflicts (see [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md) for the exact filenames and cleanup whitelist).
- **Linux OS packages:** `libcurl4` and `libssl3` (`libcurl4t64 libssl3t64` on Ubuntu 24.04; `libcurl openssl-libs` on RHEL/Fedora).
- **Windows OS prerequisites:**
  - **NVIDIA Driver** ≥ 575 for CUDA 12, ≥ 580 for CUDA 13.
  - **Visual C++ Redistributable** 2015-2022 ([download](https://aka.ms/vs/17/release/vc_redist.x64.exe) — verify the `Microsoft Corporation` Authenticode signature before running).

#### Standalone / No-PyTorch-CUDA Environments

Pass `--cuda <12|13> --sm <75|86|89|120>` to `update.py --engine-only` and extract only the official SHA-256-verified NVIDIA CUDA runtime wheels listed in [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md).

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

# Chinese Mainland mirror preference (uses CN mirror when enabled in signed manifest, otherwise Cloudflare R2) & GPU hardware ID check
python3 update.py --engine-only --mirror cn
python3 update.py --print-gpu-id

# Explicit verified rollback to an earlier signed release (anti-downgrade rejects implicit rollback even with --force)
python3 update.py --engine-only --version 0.0.31

# Windows ComfyUI portable (run inside ComfyUI\custom_nodes\ComfyUI-QuantFunc)
..\..\..\python_embeded\python.exe update.py
```

Key flags: `--check`, `--dry-run`, `--engine-only`, `--git-only`, `--version <X.Y.Z>`, `--mirror auto|global|cn` (also reads `QF_ENGINE_MIRROR`), `--source auto|r2|cn`, `--base-url <https://...>`, `--allow-private-mirror`, `--cuda 12|13`, `--sm 75|86|89|120`, `--force`, `--print-gpu-id`, and `--json`. (Legacy `--source github` and `--source modelscope` were retired in Engine 0.0.28 and fail closed with R2 migration guidance.)

When invoked, `update.py`:

1. optionally fast-forwards the standalone plugin repository (`git pull --ff-only`, `shell=False`) and re-execs Phase 2 so updated manifests take effect;
2. fetches the single-file cryptographically signed release pointer from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** (or an official CN mirror when enabled in the signed manifest, or an explicit HTTPS `--base-url` with Anti-SSRF protection, `HTTPS_PROXY` tunnel verification, and dual-stack IPv4 fallback — zero `api.github.com` and zero `*.r2.dev`), verifies it offline against pinned release public keys, and enforces strict anti-downgrade & `min_comfy_version` compatibility gates;
3. selects the exact package for your CUDA major (12 or 13) and consumer GPU architecture (`sm_75`/`sm_86`/`sm_89`/`sm_120`) — unsupported architectures are refused with their SM number, never given another's;
4. downloads to an exclusive `.part` file (`O_NOFOLLOW` / symlink refusal on `bin/`) with strong-ETag HTTP Range resume (206 Partial Content) and 4-attempt exponential backoff, recomputes whole-file SHA-256 against the signed manifest (and automatically enforces native Windows `WinVerifyTrust` Authenticode for `MYNDEER LLC` + RFC 3161 timestamp once **Google Cloud & SSL.com** code signing flips on in the signed manifest in the next release — no client update required) before atomically installing into `bin/<linux|windows>/<version>-<architecture>-cu<major>/`.

Before every load the plugin hashes the installed files again: a corrupted or tampered file is refused fail-closed with instructions to re-run `python update.py --engine-only --force`. Several ComfyUI instances with different GPUs can share one plugin folder; each uses the engine for its own GPU. One ComfyUI serves one GPU architecture: to use two GPU architectures on one host, run one ComfyUI per architecture with `CUDA_VISIBLE_DEVICES`.

Set `QF_ENGINE_OFFLINE_MANIFEST=1` for strict zero-network air-gapped verification against a finalized local `configs/engine_manifest.json`. For AI-assisted automated install/update, see [`skills/quantfunc_install/SKILL.md`](../skills/quantfunc_install/SKILL.md) and [`skills/quantfunc_update/SKILL.md`](../skills/quantfunc_update/SKILL.md).

**Offline mode and local engine builds:** Zero background network access is already the default (`QF_AUTO_UPDATE=0` is kept only as a deprecated no-op). To load your own engine build directly, point `QF_NATIVE_SO_PATH` at the absolute path of `libquantfunc.so` (Windows: `quantfunc.dll`), or pre-stage `bin/<os>/` using `python3 update.py --engine-only --cuda <12|13> --sm <75|86|89|120>` on a connected host.

### 2.6 Verify Installation

Run `python3 update.py --check` (or `--json` for machine-readable output) to confirm the installed engine version, CUDA major, and GPU architecture match your hardware. If ComfyUI starts without an installed engine, the loader fails cleanly with a message directing you to run `python update.py --engine-only`.

### 2.7 Upgrading from 0.0.05 / 0.0.06

- **The old node set is retired:** `QuantFuncGenerate`, `QuantFuncModelLoader`, `QuantFuncBuildPipeline` and the format-adapter nodes. Each of the 14 model families now has its own loader (`QuantFunc*Loader`), which feeds ComfyUI's stock samplers, text encoders, and either `QuantFuncFastVAE` (`QuantFunc Universal Fast VAE`), `QuantFuncH3VAE` (`QuantFunc Fast VAE`), or stock `VAELoader`.
- **A workflow saved with the old nodes opens with those nodes missing:** replace them with the loader for its model and a stock sampler. All **49** workflows in [`example_workflows/`](../example_workflows/) show the exact wiring (40 DiT/FaceRefine + 9 VSR/SR/Open-H3 regeneration workflows).

### 2.8 Network, Offline Mode & User Terms

- **ComfyUI Startup:** Makes **zero network requests** (no background engine downloads or update checks; `QF_AUTO_UPDATE=0` is a deprecated no-op).
- **Single-GPU Official & Community-Standard / Non-Commercial 4-bit Models (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16/FP16`, legacy free `LTX-2.5` / `Krea-2` 4-bit, and 4 strictly non-commercial upstream families: `Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`):** Run **100% forever free (`$0`) and permanently offline** with **zero network requests, zero license checks, zero hostname collection**, and **no subscription or API key required** (subject to upstream license terms).
- **`QuantFunc Pro 4-bit` & Multi-GPU Parallel Inference (`QuantFuncMultiGPUConfig` / `world_size > 1`, up to `1.6–1.8×` on consumer GPUs) — Plan A Weighted GPU Seats:**
  - **7-Day Automatic Keyless Trial:** Every new CUDA machine includes an automatic **7-day GPU-hardware-bound free trial** (no API key required) covering both `QuantFunc Pro 4-bit` and Multi-GPU parallel inference.
  - **Weighted GPU Seat Rule:** `1 seat` covers up to `2` GPUs (`slots_consumed = max(1, ceil(gpu_count / 2))`; e.g., an 8-GPU node consumes 4 seats):
    - **Personal:** **`$12/mo`** (**`$120/yr`**) · `1 seat` · up to `2` consumer GPUs (`GeForce RTX 20/30/40/50` incl. `4090D/5090D` + entry cloud `Tesla T4`; pro cards excluded).
    - **Studio:** **`$69/mo`** (**`$690/yr`**) · `6 seats` · up to `4` GPUs · supports all 4-SM workstation/pro cards (`RTX PRO 6000/5000/4500/4000/2000`, `L40S/L40/L20/L4/L2`, `RTX Ada Generation`, `A40/A10/A10G/A16/A2`, `RTX A / Quadro RTX`) + 30-day offline slot lock.
    - **Team:** **`$219/mo`** (**`$2,190/yr`**) · `20 seats` · up to `8` GPUs · all Studio pro cards & capabilities.
    - **Enterprise (Custom):** Custom datacenter GPU & large-cluster licensing (`mailto:quantfunc@myndeer.net`).
  - **Ephemeral Cloud Containers (`QF_LICENSE_MODE=cloud_lease`):** On stateless containers (AutoDL / RunPod / Modal), set `QF_LICENSE_MODE=cloud_lease` alongside `QUANTFUNC_API_KEY` to use temporary cloud leases that auto-release seats on expiry without consuming permanent unbind quota.
  - **Anonymous Device ID (Zero OS Hostname) & Zero Telemetry:** QuantFunc never collects or transmits OS hostnames on any path. Single-GPU free inference performs zero network requests. During network-authenticated activation/trial/binding/renewal (`QuantFunc Pro 4-bit` or Multi-GPU), only an anonymous GPU-hardware-derived UUID (printed locally as `[QuantFunc] Device ID: <uuid>`) is used for accurate self-service unbinding in [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account). Zero background inference heartbeats. See [`README.md`](../README.md) & [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
- Full details: [`docs/NETWORK.md`](NETWORK.md) · [`LICENSE`](../LICENSE) · [`SECURITY.md`](../SECURITY.md).

## 3. Usage

### Quick Start

Put a QuantFunc or official quantized model file in ComfyUI's `models/diffusion_models/`, add the corresponding QuantFunc loader (**MiniMax-H3**, **MiniMax-H3-Image**, **LTX-2**, **Krea-2**, **Qwen-Image-2.1**, **MOSS-Image**, **FLUX.2**, **FLUX.3**, **Qwen-Image 60L**, **Wan 2.2**, **SCAIL-2**, **Ideogram 4.6**, **Z-Image**, or **FIBO 2.0**) where ComfyUI's diffusion-model loader would go, pick the file, and pair with `QuantFuncFastVAE` / `QuantFuncH3VAE` (or stock `VAELoader`) and `QuantFuncFastCLIP` (7 native accelerated text-encoder architectures incl. `Gemma-3` / `Gemma-4` for `LTX-2.5`) or stock text encoders and samplers. All **49** workflows (40 DiT/FaceRefine + 9 Image/Video SR & Open-H3 regeneration) in [`example_workflows/`](../example_workflows/) show the wiring.

### 3.1 QuantFunc Models

QuantFunc's 4-bit models are on [ModelScope](https://www.modelscope.cn/models/QuantFunc) and
[HuggingFace](https://huggingface.co/QuantFunc).

### 3.2 LoRA Format Conversion (Native Loaders)

The native loaders adapt ONE LoRA format — diffusers/PEFT canonical — across all 14 model families. Convert kohya / ai-toolkit LoRAs once with the bundled pure-Python tool (no torch, no GPU, lossless byte-copy):

```bash
python3 scripts/qf_lora_convert.py --in my_kohya_lora.safetensors --out my_lora-diff.safetensors
```

> **[LoRA Format Converter →](lora-convert.md)**

### 3.3 INT8 ConvRot Checkpoint Conversion

Convert BF16 / FP16 / FP32 floating-point, FP8, or community non-canonical INT8 checkpoints across all 13 Transformer families, LTX connectors, H3 video VAE, and 4D/5D Conv-ResNet VAEs (`flux2-vae`, `flux1-vae`, `wan-vae` → `int8_tensorwise`; SCAIL-2 official weights load directly via `QuantFuncScail2Loader`) using the standalone tool (zero repo imports; `--inspect` uses Python stdlib only with zero `torch`, conversion uses `torch` only):

```bash
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --inspect
python3 scripts/qf_checkpoint_convert.py --in model.safetensors --out model_int8_convrot.safetensors --device cuda --verify
```

> **[INT8 ConvRot Checkpoint Converter →](checkpoint-convert.md)**

### 3.4 Example Workflows

All **49** shipped workflows (40 DiT/FaceRefine + 9 Image/Video SR & Open-H3 regeneration) live in [`example_workflows/`](../example_workflows/) — ComfyUI lists them under **Templates → ComfyUI-QuantFunc**.
The loaders' `quality_enhance` switch (default OFF on bare loader nodes, enabled ON by default across all shipped video workflows — LTX-2.5, Wan 2.2, SCAIL-2, MiniMax-H3, Open-H3, FaceRefine — and most image workflows, while Krea-2 single-pass and pass 1 of Krea-2 double-sampling start OFF for speed with pass 2 ON): OFF is faster; the subject and scene stay the same, while details such as poses, faces or small objects can differ. ON gives the highest quality. Changing it never reloads the model.
The loaders' `pinned_memory` switch (default OFF across all 14 loaders): ON is faster on graphics cards with little VRAM. When enough RAM is free, the model is kept in locked system memory, which the rest of the PC cannot use while the model is loaded; on a PC with little RAM this can make the system unstable. Changing it reloads the model. It applies to the whole ComfyUI session: once any loader turns it on, it stays on for every model until ComfyUI restarts.
The MiniMax-H3, LTX-2.5, SCAIL-2, and dual-expert Wan 2.2 14B loaders accept multi-stage workflows seamlessly (with automatic dual-transformer zero-stall weight handoff for Wan 2.2 High+Low 14B experts). The MiniMax-H3 `audio_enhance` switch is deprecated and ignored by the PC Engine (retained only so older saved workflows continue to load cleanly).
Several loaders that name the same transformer file share one copy of the model in memory. All **14** video and image loaders expose the same 5 runtime controls — `attention_backend`, `sparse_attn`, `step_cache` (default `0.0`), `block_cache` (default `0.0`), and `quality_enhance` — which apply per loader, at each run, so a two-pass workflow can use a fast loader for the first pass and a quality loader for the second without loading the model twice. A different transformer file or `pinned_memory` setting loads a second copy.

**Step-level refinement controls (`qf_layout: 12`):** All **14** DiT loaders also append two per-run controls after `pinned_memory` (followed by `gpu_devices`, with `refs_speedup` placed between `refine_step_anchor` and `gpu_devices` on `QuantFuncLTXLoader`): integer `refine_steps` (`0–64`, `step = 1`) and `refine_step_anchor` (`auto` / `first` / `last` / `ends`). On bare loader nodes, `QuantFuncMOSSImageLoader` defaults to `1` / `first` (matching the 4-step MOSS recipe), `QuantFuncH3Loader` defaults to `2` / `auto`, and the other **12** loaders (including `QuantFuncH3ImageLoader` and `QuantFuncScail2Loader`) default to `0` / `auto`. Across all **42** DiT/Open-H3 shipped example workflows (all **56** DiT loader nodes; out of **49** total workflows, the 7 VSR/SR/PSSR workflows have no `refine_steps` dial), the **4** MiniMax-H3 double-sampling workflows (8 loader nodes, active `INT4` + muted `NVFP4`) pre-set `refine_steps = 2` (`auto` anchor) for sharp detail, while the other **38** DiT/Open-H3 workflows (48 loader nodes, including the 4 MiniMax-H3 single-stage workflows) pre-set `refine_steps = 0` for maximum out-of-the-box speed. Saved `qf_layout: 7`, `8`, `9`, `10`, and `11` graphs migrate automatically on load; enabling non-zero refinement requires Engine `>= 0.0.28`, and `ends` requires Engine `>= 0.0.30`.

**Reference conditioning speedup (`refs_speedup`):** On all **11** `refs_speedup`-capable loaders (`QuantFuncH3Loader`, `QuantFuncLTXLoader`, `QuantFuncH3ImageLoader`, `QuantFuncQwenImage21Loader`, `QuantFuncMOSSImageLoader`, `QuantFuncFlux2Loader`, `QuantFuncFlux3Loader`, `QuantFuncQwenImageLoader`, `QuantFuncIdeogram46Loader`, `QuantFuncZImageLoader`, and `QuantFuncFibo2Loader`), the bare widget defaults to `False`, while **all 35** shipped workflows containing `refs_speedup` (all **46/46** loader nodes — reference/edit, H3/LTX-2.5 video, FaceRefine, Open-H3 Regenerate, and T2I) pre-enable `refs_speedup = True` by default (no-op on pure text-only runs and active automatically in exact reference wiring order once references are wired, restoring full references on the final passes for MiniMax-H3 4-step and Flex 6-step). To supply custom masks or manual thresholds, insert an optional standalone `QuantFuncConditionSelect` node downstream (it overrides the loader switch completely).

| File | Use Case |
|------|----------|
| `QuantFunc-QwenImage21-t2i.json` | text-to-image |
| `QuantFunc-QwenImage21-t2i-transparent.json` | text-to-image with a transparent background (RGBA PNG) |
| `QuantFunc-QwenImage21-edit.json` | image edit, one reference (`<image1>`) |
| `QuantFunc-QwenImage21-edit-multi-reference.json` | image edit, two references (the official example) |
| `QuantFunc-QwenImage21-edit-remove-background.json` | remove the background → transparent PNG |
| `QuantFunc-Krea2-t2i.json` | Krea-2 text-to-image |
| `QuantFunc-Krea2-t2i-double-sampling.json` | Krea-2 text-to-image in two passes: a fast loader at 1024x1024, then 1.5x latent upscale and a quality loader at 1536x1536 (one shared model) |
| `QuantFunc-LTX25-t2v.json` | LTX-2.5 text-to-video with audio, the official two-stage pipeline (`QuantFunc Video Resolution` `720p` `16:9` -> `640x352` Stage 1, then 2x latent upsampler and refine at `1280x704` with `QuantFuncFastVAE` Video+Audio acceleration; `attention_backend` int8, `sparse_attn` off, `quality_enhance` on; `QuantFuncFastCLIP` accelerates `Gemma-3-12B` / `Gemma-4-12B` text encoding) |
| `QuantFunc-MiniMaxH3-fl2va-4step.json` | MiniMax-H3 first/last frame to video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), 4-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json` | MiniMax-H3 QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused) in two progressive stages on one 4-step (`2+2`) schedule (`lcm` via `KSamplerSelect` -> `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 2 steps at 672x384, then pure-latent `2.0x` auto-dtype 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 2 steps at 1344x768; First frame is enabled by default and Last frame is bypassed (`mode: 4`) |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step.json` | MiniMax-H3 first/last frame to video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, 6-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json` | MiniMax-H3 QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA` in two progressive stages on one 6-step (`3+3`) schedule (`lcm` via `KSamplerSelect` -> `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 672x384, then pure-latent `2.0x` auto-dtype 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768; first/last reference image nodes are bypassed by default |
| `QuantFunc-MiniMaxH3-ref2va-4step.json` | MiniMax-H3 reference images to video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), 4-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json` | MiniMax-H3 reference-image QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused) in two progressive stages on one 4-step (`2+2`) schedule (`lcm` via `KSamplerSelect` -> `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 2 steps at 672x384, then pure-latent `2.0x` auto-dtype 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 2 steps at 1344x768 |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step.json` | MiniMax-H3 reference images to video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, 6-step single sampling, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `480p 1:1` = `640x640`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios) |
| `QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json` | MiniMax-H3 reference-image QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA` in two progressive stages on one 6-step (`3+3`) schedule (`lcm` via `KSamplerSelect` -> `QuantFuncH3ProgressiveSampler` zero-restart single-stream audio + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `QuantFunc Video Resolution` default `768p 16:9` = `672x384 -> 1344x768`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`): 3 steps at 672x384, then pure-latent `2.0x` auto-dtype 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` (`sharpness = 1`, `nearest-exact` fallback, no decode / encode), and 3 steps at 1344x768 |
| `QuantFunc-MiniMaxH3-Image-t2i.json` | MiniMax-H3-Image text-to-image (`QuantFuncH3ImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-MiniMaxH3-Image-edit.json` | MiniMax-H3-Image reference editing (`QuantFuncH3ImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-MOSS-Image-t2i.json` | MOSS-Image 4-step (`CFG 1.0`, `refine_steps = 0`) text-to-image (`QuantFuncMOSSImageLoader` active `INT4` + muted SM120 `NVFP4` dual-loader + `QuantFuncFastVAE`) |
| `QuantFunc-MOSS-Image-edit.json` | MOSS-Image 4-step (`CFG 1.0`, `refine_steps = 0`) reference editing (`QuantFuncMOSSImageLoader` `refs_speedup=True`, active `INT4` + muted SM120 `NVFP4` dual-loader + `QuantFuncFastVAE`) |
| `QuantFunc-QwenImage-t2i.json` | Qwen-Image 60L (`2512`) text-to-image (`QuantFuncQwenImageLoader` + `QuantFuncFastVAE`) |
| `QuantFunc-QwenImage-edit.json` | Qwen-Image-Edit 60L (`2511`) multi-reference edit (`QuantFuncQwenImageLoader` `refs_speedup=True` + `QuantFuncFastVAE`) |
| `QuantFunc-Wan22-t2v-14B.json` | Wan 2.2 ONLY 14B T2V with dual High+Low noise `QuantFuncWan22Loader` experts + `QuantFuncFastVAE` |
| `QuantFunc-Wan22-i2v-14B.json` | Wan 2.2 ONLY 14B I2V with dual High+Low noise `QuantFuncWan22Loader` experts + `QuantFuncFastVAE` |
| `QuantFunc-Wan22-ti2v-5B.json` | Wan 2.2 ONLY 5B 48ch TI2V (`QuantFuncWan22Loader` + `QuantFuncFastVAE`) |
| `QuantFunc-SCAIL2-Animation.json` | SCAIL-2 14B motion-driven animation (`QuantFuncScail2Loader` + `QuantFuncNativeLoRA` + `QuantFuncFastCLIP` + `QuantFuncFastVAE`, `replacement_mode = false`, Engine `>= 0.0.31`) |
| `QuantFunc-SCAIL2-CharacterReplacement.json` | SCAIL-2 14B character replacement (`QuantFuncScail2Loader` + `QuantFuncNativeLoRA` + `QuantFuncFastCLIP` + `QuantFuncFastVAE`, `replacement_mode = true`, Engine `>= 0.0.31`) |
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
| `QuantFunc-FaceRefine-Video.json` | Standalone video face/region post-processing (`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> QuantFuncSaveVideo`, preserving source `fps` and audio in 8-bit BT.709 H.264 + AAC output (mono/stereo preserved when audio is present); default `QuantFuncH3Loader` Ref2VA 4-step active `INT4` + muted SM120 `NVFP4` dual-loader & `QuantFuncFastVAE` 4-bit Video VAE, 15-widget FaceRefine v2 with `refine_mode`/`face_id_model`, swappable to 6-step Flex / Wan 2.2 / LTX-2.5) |
| `QuantFunc-FaceRefine-Image.json` | Standalone image face/region post-processing (`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`, lossless RGBA alpha; default `QuantFuncH3ImageLoader` + `QuantFuncFastVAE`, 15-widget FaceRefine v2, swappable to MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0) |
| `QuantFunc-PSSR-VideoUpscale.json` | PSSR Video & Image Upscaler (`QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale`, `fast` Base-only & `quality` Base+Draft modes, 480p to 2K/4K, lossless audio/RGBA) |
| `QuantFunc-OpenH3-Regenerate-2K-IC.json` | Open-H3 Regenerate 2K-IC (`QuantFuncOpenH3Regenerate` with `QuantFuncH3Loader` + `QuantFuncFastVAE` `minimax_h3_video_vae_36L_quantfunc_int4.safetensors`, Stage 1 `lcm`/`standard` wired directly from `QuantFuncH3Loader`, `up3`/`up4`/`hf8` presets, Sharp 100T/516T routing) |
| `QuantFunc-OpenH3-Regenerate-4K.json` | Open-H3 Regenerate Native 4K (`QuantFuncOpenH3Regenerate` with `QuantFuncFastVAE` `minimax_h3_video_vae_36L_quantfunc_int4.safetensors`, Stage 1 `lcm`/`standard` wired directly from `QuantFuncH3Loader`, `sharp_model = none` / `sharp_strength = 0.0`, `3840x2160` spatial tiled + optional pure-wire `QuantFuncMultiGPUConfig`) |
| `QuantFunc-Upscale-SeedVR2-4K.json` | SeedVR2 3B/7B 4K video & image upscaler (`QuantFuncSeedVR2Loader` + `QuantFuncSeedVR2Upscale`, default `tile_size = 960`, `lab`/`wavelet` color fix, lossless audio/RGBA) |
| `QuantFunc-Upscale-RelayVSR-4K.json` | RelayVSR 5B x2/x4 sparse-keyframe upscaler (`QuantFuncRelayVSRLoader` + `QuantFuncRelayVSRUpscale`, lossless audio/RGBA) |
| `QuantFunc-Upscale-FlashVSR-4K.json` | FlashVSR / FlashVSR+ 1.3B streaming upscaler (`QuantFuncFlashVSRLoader` + `QuantFuncFlashVSRUpscale`, causal/buffer LQ proj & `tiny_long`/`tiny`/`full`) |
| `QuantFunc-Kandinsky-ImageSR-2.0.json` | Kandinsky ImageSR 2.0 Base 4B single-step image upscaler (`QuantFuncKandinskyImageSRLoader` + `QuantFuncKandinskyImageSRUpscale`, `x1`/`x2`/`x4`, creativity `0-8`, lossless RGBA, Engine `>= 0.0.31`) |
| `QuantFunc-Kandinsky-ImageSR-2.0-Flash.json` | Kandinsky ImageSR 2.0 Flash 2B shared-latent image upscaler with 5-level wavelet color alignment (`QuantFuncKandinskyImageSRLoader` + `QuantFuncKandinskyImageSRUpscale`, Engine `>= 0.0.31`) |
| `QuantFunc-Kandinsky-6.0-VSR-2.0.json` | Kandinsky 6.0 Video SR 2.0 (`QuantFuncKandinskyVideoSRLoader` + `QuantFuncKandinskyVideoSRUpscale`, KVAE-3D, optional 3D latent upscaler, `2x`/`2.25x`/`4x`, sliding temporal windows, rational FPS & synchronized audio, Engine `>= 0.0.31`) |

**MiniMax-H3 3D/2D Neural Latent Upscaler & Progressive Sampler:**
Download [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) (Apache-2.0 weights, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/`. All 4 MiniMax-H3 double-sampling workflows (4-step `2+2` and Flex 6-step `3+3`) wire **`QuantFuncH3ProgressiveSampler`** (single-stream zero-restart audio handoff, `2.0x` `672x384 -> 1344x768`) selecting this 3D checkpoint in `upscale_model` at `sharpness = 1` (also supported by standalone `QuantFunc MiniMax-H3 Latent Upscale` / `QuantFuncH3LatentUpscale`; uses `auto` dtype by default — BF16 on RTX 30-series and newer GPUs and FP32 on older GPUs/CPU, with optional `QF_UPSCALER_DTYPE=fp32` override — auto-detects both 3D and 2D safetensors checkpoints so 2D `1.5x` remains optionally selectable, and falls back to `nearest-exact` when `upscale_model` is `none`). MiniMax-H3 video decoding automatically applies transparent post-decode clarity restoration with no extra workflow node required.

**In-Workflow Muted & Standalone Face / Region Refinement (`QuantFuncFaceDetect` -> `QuantFuncRegionRefine`):**
All 8 MiniMax-H3 video workflows include a default-muted (`mode: 2`) blue `Optional Face Refine` group reusing the workflow's already-loaded model, `QuantFuncFastVAE`, conditioning, and audio (right-click the group -> **Set Group Nodes to Always** or press `Ctrl+M` to produce a side-by-side `_face_refined` video). All other 30 generation workflows stay cleanly decoupled. For files already on disk, run `QuantFunc-FaceRefine-Video.json` (8-bit BT.709 H.264 + AAC output preserving source `fps` and mono/stereo audio when present via `LoadVideo -> GetVideoComponents -> CreateVideo -> QuantFuncSaveVideo`) or `QuantFunc-FaceRefine-Image.json` (lossless RGBA alpha via `LoadImage -> SaveImage`). Download pure ONNX detector [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx) (~3.3 MB SCRFD-2.5G; fallback `det_2.5g.onnx` and optional `w600k_mbf.onnx` in [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip); zero automatic downloads; legacy `.pt` files use local trusted pickle loading) into `ComfyUI/models/facedetection/2.5g_bnkps.onnx` (and `w600k_mbf.onnx` into `ComfyUI/models/insightface/` if used). Note: InsightFace code is MIT, whereas default pretrained ONNX weights (`2.5g_bnkps.onnx` / `det_2.5g.onnx` / `w600k_mbf.onnx` / `buffalo_m.zip`) are strictly **Non-Commercial Research Only** (obtain upstream licensing or substitute commercially licensed weights for commercial production, or use the built-in 256-D OKLab Torso / order modes). Supports hard-cut per-shot isolation (`shot_cut_detect`), adaptive sharpness-aware denoise (`adaptive_denoise`), same-video close-up & optional `ref_images` identity anchoring (`identity_anchor`), and temporal chunking (`chunk_frames`/`overlap_frames`).

**MiniMax-H3 single-stage vs. double-sampling & best-quality tips / 使用与最佳画质建议:**
- **English:** All LTX-2.5 and MiniMax-H3 video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging all 4 controls directly in one node (`resolution` `320p` / `480p` / `720p` / `768p` / `1080p` plus `2k` / `4k`, `aspect_ratio`, `upscale_ratio`, and `upscale_method` — no longer collapsed in Advanced) with live Stage 1 / Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). All 8 MiniMax-H3 generation workflows default to `lcm` + `QuantFuncH3FlexScheduler` (`standard`, freely selectable in the dropdowns). In double-sampling MiniMax-H3 workflows, `QuantFunc Video Resolution` feeds Stage 1 size, Stage 2 `output_width`/`output_height`, and `upscale_method` directly into `QuantFuncH3ProgressiveSampler` (with selectable `KSamplerSelect` default `lcm`, optional `sigmas` auto-fallback to `standard`, `auto`-dtype `QuantFuncH3LatentUpscale` (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) at `sharpness = 1` with `nearest-exact` fallback, zero VAE decode/encode, and zero-restart single-stream audio; `QuantFuncH3LatentUpscale` supports `2.0x` / `1.5x`, with all 4 ComfyUI double-sampling workflows defaulting to 3D `2.0x` [`672x384 -> 1344x768`] and 2D `1.5x` optionally selectable). Recommend pure-latent **double-sampling** at `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All shipped video workflows (LTX-2.5, Wan 2.2, SCAIL-2, MiniMax-H3 4-step & 6-step, FaceRefine-Video, and Open-H3) and most image workflows enable `quality_enhance` by default for highest quality and crisp fine detail (Krea-2 single-pass and pass 1 of Krea-2 double-sampling start OFF for speed with pass 2 ON; especially helpful on action / high-motion scenes; toggle `OFF` on calm dialogue / low-motion scenes or when faster runs are preferred without reloading). Bare loader default is `attention_backend = auto` (resolving to `i4xi8` on 4-bit-attention families and `fp16` on Ideogram 4.6), while shipped video and `int8`-capable image workflows (LTX-2.5, MiniMax-H3, Wan 2.2, SCAIL-2, Open-H3, FaceRefine, and `int8`-capable image families) ship pre-set to `int8` (Ideogram 4.6 workflows use `auto` -> `fp16`, as Ideogram 4.6 supports `auto`/`fp16` only; other families remain switchable to `auto` for speed or `fp16` for reference attention), with `sparse_attn = fast` on MiniMax-H3, Wan 2.2, Open-H3, and FaceRefine-Video, `sparse_attn = balanced` on SCAIL-2, and `sparse_attn = off` on LTX-2.5, and `refs_speedup = true` across all 35 shipped workflows containing `refs_speedup` (46/46 loader nodes, covering video, image, edit, T2I, FaceRefine, and Open-H3); for maximum quality, keep `attention_backend` on `int8` or switch to `fp16`, enable `quality_enhance`, set `sparse_attn` to `quality` or `off`, and across all 14 loaders (including `LTX-2.5`, `SCAIL-2`, and `MiniMax-H3` video loaders and all image loaders) keep `block_cache` / `step_cache` disabled (`0.0`). All 40 DiT/FaceRefine workflows across all 14 model families (including LTX-2.5 Video NA/Conv and 48 kHz Audio VAEs) wire `QuantFuncFastVAE` (single `vae_name` dropdown with the built-in default optimal acceleration recipe matching `QuantFuncH3VAE`, zero manual tuning, plus pure-wire `parallel_config`), all **40** CLIP-bearing workflows (including all **14** MiniMax-H3 / H3-Image / FaceRefine / OpenH3 workflows using `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) wire `QuantFuncFastCLIP`, and only the **2** MOSS-Image workflows stay on stock `CLIPLoader` for GPTQ `qwen3.5_9b_w4a8_gptq.safetensors` (the 7 VSR/SR/PSSR workflows have no CLIP loader) while MiniMax-H3 workflows keep `QuantFuncNativeLoRA` in Bypass (`mode: 4`) as a demo slot for the pre-fused QuantFunc checkpoints (plus an active `INT4` + muted SM120 `NVFP4` dual-loader pair for DiT and 4-bit Video VAE). Every example workflow embeds a bilingual (English + 中文) `MarkdownNote` with workflow-specific instructions.
- **中文：** 所有 LTX-2.5 与 MiniMax-H3 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`）：将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p` 及 `2k` / `4k`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个控件全部直接收敛在同一个节点中（不再折叠于 Advanced），节点内实时预览并在底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height` 与 `upscale_method`。全部 8 份 MiniMax-H3 生成工作流统一默认 `lcm` + `QuantFuncH3FlexScheduler`（`standard`，均可按需下拉切换）。双采 MiniMax-H3 工作流将 Stage 1 分辨率、Stage 2 `output_width` / `output_height` 与 `upscale_method` 直接接入 `QuantFuncH3ProgressiveSampler`（接入 `KSamplerSelect` [默认 `lcm`] 且支持断开自动回退 `lcm` + `standard`，内置默认自动精度（RTX 30 系列及以上显卡使用 BF16，较旧显卡与 CPU 使用 FP32，可用 `QF_UPSCALER_DTYPE=fp32` 覆盖）`QuantFuncH3LatentUpscale` 神经超分 `sharpness = 1`，可回退 `nearest-exact`，零 VAE 解码/重编码，音频单流无重启；`QuantFuncH3LatentUpscale` 支持 `2.0x` / `1.5x`，全部 4 份 ComfyUI 双采工作流统一默认 3D `2.0x` [`672x384 -> 1344x768`]，亦可选切换 2D `1.5x`）。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 时使用**双采**工作流；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 比例建议使用**单采**工作流。全部视频工作流（LTX-2.5、Wan 2.2、SCAIL-2、MiniMax-H3 4 步/6 步、人脸精修与 Open-H3）及大多数图像工作流默认开启 `quality_enhance`（Krea-2 单采及双采第一阶段默认关闭以提速、双采第二阶段默认开启）以保障最高细节保真度（尤其适合**武戏**与高动态场景；**文戏**或追求提速时可按需关闭且无需重载模型）。裸加载器默认 `attention_backend = auto`（支持 4-bit 注意力的系列解析为 `i4xi8`，Ideogram 4.6 解析为 `fp16`），内置视频与支持 `int8` 的图像工作流（LTX-2.5、MiniMax-H3、Wan 2.2、SCAIL-2、Open-H3、人脸精修及支持 `int8` 的图像系列）均预置 `int8`（Ideogram 4.6 工作流使用 `auto` → `fp16`，仅支持 `auto`/`fp16`；其余系列可按需切回 `auto` 提速或切 `fp16` 获参考精度），MiniMax-H3、Wan 2.2、Open-H3 与人脸精修视频工作流预置 `sparse_attn = fast`，SCAIL-2 预置 `sparse_attn = balanced`，LTX-2.5 预置 `sparse_attn = off`，全部 35 份含 `refs_speedup` 的工作流（46/46 个加载器节点，覆盖视频、图像、编辑、文生图、人脸精修与 Open-H3）均开启 `refs_speedup = true`；追求最佳画质时可保持 `attention_backend` 为 `int8` 或改为 `fp16`，开启 `quality_enhance`，将 `sparse_attn` 设为 `quality` 或 `off`，并在全部 14 款加载器（含 `LTX-2.5`、`SCAIL-2` 与 `MiniMax-H3` 视频加载器及全部图像加载器）上关闭 `block_cache` / `step_cache`（设为 `0.0`）。全部 14 大模型系列的 40 份 DiT/人脸精修工作流（含 LTX-2.5 视频 NA/Conv 与 48 kHz 音频 VAE）均已全面接入 `QuantFuncFastVAE`（与原生 `VAELoader` 同样只需选择 VAE 文件，内置与 `QuantFuncH3VAE` 一致的默认最优加速配方、无需手动调参，支持纯连线 `parallel_config`），全部 **40 份**含文本编码器的工作流（含全部 **14 份** MiniMax-H3 / H3-Image / 人脸精修 / OpenH3 工作流挂载的 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`）同步接入 `QuantFuncFastCLIP`，仅 **2 份** MOSS-Image 工作流保留原生 `CLIPLoader` 挂载 GPTQ `qwen3.5_9b_w4a8_gptq.safetensors`（其余 7 份 VSR/SR/PSSR 工作流无 CLIP 加载器），MiniMax-H3 工作流默认启用 4-bit `INT4`（右侧附静音 SM120 `NVFP4` 双加载器与 4-bit 视频 VAE）并保留 `QuantFuncNativeLoRA` 处于 Bypass（`mode: 4`）演示态。每个示例工作流均内置中英文 `MarkdownNote` 详细说明。

### 3.5 VRAM, Streaming Video Save & Local Telemetry

A QuantFunc model takes part in ComfyUI's own memory management like any other model: ComfyUI sees its full size and
what it holds on the GPU, frees VRAM for it before it loads, and asks it for VRAM back when another model needs room.
The engine then gives back the memory it is not using and reports what it freed. When ComfyUI itself runs short of VRAM
during a run, the engine gives up its idle memory the same way. When the card cannot hold all of a model's weights,
the engine streams the rest from system memory during the run instead of failing; it runs out of memory only when one
step's working set does not fit on the card.

- **Streaming Video Export (`QuantFuncSaveVideo`):** Drop-in MP4 video saver accepting either a `VIDEO` object or direct `IMAGE` + optional `AUDIO` + `fps` inputs. Encodes in bounded chunks with low host RAM overhead, auto-probing `h264_nvenc` with automatic fallback to multi-threaded `libx264` and PyAV.
- **Local Read-Only VRAM Diagnostics (`GET /quantfunc/telemetry`):** Exposed locally on the ComfyUI server (never sent over the network; returns `Cache-Control: no-store`) to inspect current GPU/host memory snapshots (`?device_id=<int>&format=json|summary`).

## 4. Troubleshooting

| Issue | Solution |
|-------|----------|
| "no QuantFunc engine is installed" | Run `python3 update.py --engine-only` (or `..\..\..\python_embeded\python.exe update.py --engine-only` on Windows); ComfyUI startup never downloads binaries automatically (see 2.5) |
| Engine library not found / checksum mismatch | Re-run `python3 update.py --engine-only --force` or set `QF_NATIVE_SO_PATH` to a verified local engine library (2.5) |
| Console shows only warnings | That is the default: the engine prints only warnings and errors |
| Duplicate or missing CUDA runtime library | Ensure PyTorch CUDA major matches the engine (`12` or `13`), remove any manually copied CUDA runtime files from `bin/<os>/<ver>-<sm>-cu<12\|13>/`, or follow [`docs/RUNTIME_DEPS_INSTALL.md`](RUNTIME_DEPS_INSTALL.md) |
| The engine cannot be downloaded (offline) | Pre-stage `bin/<os>/` from a connected host, point `QF_NATIVE_SO_PATH` at your local engine binary, or use `--base-url ... --allow-private-mirror` (2.5) |
