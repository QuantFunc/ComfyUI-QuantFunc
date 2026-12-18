<div align="center" style="margin-top: 32px;">
  <img src="https://raw.githubusercontent.com/QuantFunc/ComfyUI-QuantFunc/main/assets/logo.webp" width="300" alt="QuantFunc Logo">
</div>

<p align="center">
  <strong>The Fastest Diffusion Model Inference Engine for ComfyUI — Up to 14.5× Faster, Runs on 6 GB+ GPUs, Zero Python Model Dependencies</strong>
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  🌐 <a href="https://www.quantfunc.com/">Website</a> &nbsp;|&nbsp;
  📘 <a href="https://www.quantfunc.com/docs/comfyui">Docs</a> &nbsp;|&nbsp;
  🐍 <a href="https://www.quantfunc.com/docs/python-sdk">Python SDK</a> &nbsp;|&nbsp;
  📊 <a href="https://www.quantfunc.com/methodology">Methodology</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/QuantFunc">Hugging Face</a> &nbsp;|&nbsp;
  🤖 <a href="https://www.modelscope.cn/profile/QuantFunc">ModelScope</a> &nbsp;|&nbsp;
  💬 <a href="#wechat">WeChat (微信)</a> &nbsp;|&nbsp;
  🎮 <a href="https://discord.gg/jCp9TpFWcn">Discord</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#quantfunc-int4-v3">INT4 v3</a> &nbsp;·&nbsp;
  <a href="#install--update">Install &amp; Update</a> &nbsp;·&nbsp;
  <a href="#supported-model-families">Models (40 · 18 Families)</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#visual-quality">Visual Quality</a> &nbsp;·&nbsp;
  <a href="#supported-formats--models">Formats</a> &nbsp;·&nbsp;
  <a href="#minimax-h3-workflows">Workflows</a> &nbsp;·&nbsp;
  <a href="#network-offline-mode--terms">Offline &amp; Terms</a>
</p>

---

# ComfyUI-QuantFunc

## Highlights

Native C++/CUDA diffusion inference engine for ComfyUI — **zero Python model dependencies**, full **SM75 / SM86 / SM89 / SM120** coverage (Linux & Windows, CUDA 12/13), supporting **40 models across 18 families** (**13 diffusion families · 27 models** + **5 native VSR/4K architectures · 13 models**), plus **13/13 native FastVAE**, **12 named FastCLIP text encoders (7 native architectures)**, and **44 ready-to-run workflows**.

| Area | Verified Headline Data | Key Highlights |
|---|---|---|
| **`QuantFunc INT4 v3`** *(New Algorithm & Kernels)* | **`1.41×–2.12×`** DiT blocks vs `INT8` · **`1,007.5 TFLOPS`** GEMM (`36/36`) · **`1,065 TFLOPS`** Attn (`48/48`) | Unified 4-SM checkpoint; matches/beats SM120 `NVFP4`; **legacy `INT4 v2` deprecated** |
| **40 Models · 18 Families (E2E)** *(27 Diffusion + 13 VSR/4K)* | Up to **`14.5×`** (`SM75`) / **`23.46×`** (`Klein 9B`) · **`1.09×–4.26×`** on official `INT8` / `A8W4` / `NVFP4` | 33B MiniMax-H3 in **`13.8–14.6 GiB`**; up to **`−13.5 GiB`** VRAM; **`6 GB+`** zero-OOM |
| **12 FastCLIP & 13/13 FastVAE (`0.0.28`)** | **`1.87×–29.41×`** FastCLIP (`7` native archs, 4-SM) · **`13/13`** FastVAE (`LTX-2.5` 3-VAE `1.26×–1.43×` SM86) | `Gemma3-12B` **`881 ms`** zero-OOM on T4; `6 GB` streaming (`1.11–1.39 GiB`) |
| **5 VSR / 4K (13 Models) & Multi-GPU** | **`1.32×–7.98×`** VSR/4K (`Open-H3 4K` / `PS-SR` / `SeedVR2` / `RelayVSR` / `FlashVSR`) · **`1.85×`** (`2× L40S`) | `6 GB+` streaming zero-OOM + Face Refine v2 + 4-SM `LatentResizer3D` |
| **Offline-First & Signed R2 Delivery** | **`0`** startup calls · **`$0`** forever-free offline single-GPU official formats | Signed `releases.quantfunc.com` manifest + SHA-256 *(Google Cloud & SSL.com Windows Authenticode: Coming soon)*; **7-day keyless trial** for Pro 4-bit & Multi-GPU |

<a id="quantfunc-int4-v3"></a>

### `QuantFunc INT4 v3` — Next-Generation Algorithm & Native Kernel Breakthrough

- **Pure-INT4 Breakthrough (`QuantFunc INT4 v3`):** Unified 4-SM checkpoint (`SM75` / `SM86` / `SM89` / `SM120`) eliminates legacy auxiliary-branch overhead — **`1.41×–2.12×`** 4-bit DiT block speedup vs `INT8 ConvRot`, **`1,007.5 TFLOPS`** GEMM (`36/36`), and **`1,065 TFLOPS`** quantized attention (`48/48`, **`1.75×`** vs ComfyUI `INT8` / **`5.33×`** vs SDPA) at near-lossless `INT8 ConvRot`-level fidelity.
- **Legacy `QuantFunc INT4 v2` Deprecation:** Earlier first-generation **`QuantFunc INT4 v2`** checkpoints are **deprecated and will no longer be supported in upcoming releases** — all new and future 4-bit model weights ship exclusively in **`QuantFunc INT4 v3`**.
- **Instant Model Reuse:** Toggling `quality_enhance`, attention, caches, or LoRAs reuses loaded weights in place (only switching checkpoints or `pinned_memory` reloads).

---

<a id="quick-start"></a>

## Install & Update

> **Zero background auto-pull:** ComfyUI startup never downloads binaries or contacts the network. Engine `0.0.29` is installed or updated explicitly from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** with offline-verified signed manifests and whole-file SHA-256 checks.

### First-Time Install

1. Clone into `ComfyUI/custom_nodes`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   cd ComfyUI-QuantFunc
   ```
2. Install the verified native engine (`0.0.29`, auto-matches your GPU SM & CUDA 12/13):
   ```bash
   # Linux / standard Python
   python3 update.py --engine-only

   # Optional CN mirror preference (uses CN mirror when enabled in signed manifest, otherwise R2)
   python3 update.py --engine-only --mirror cn

   # Windows ComfyUI portable (run inside ComfyUI\custom_nodes\ComfyUI-QuantFunc)
   ..\..\..\python_embeded\python.exe update.py --engine-only
   ```
3. Restart ComfyUI — startup prints your anonymous Device ID (`[QuantFunc] Device ID: <uuid>`, matching [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account); zero OS hostname). Place checkpoints in `ComfyUI/models/diffusion_models/` and drag in any of the **44 [example workflows](example_workflows/)** (copy [reference images](example_workflows/assets/README.md) to `ComfyUI/input` if used).

### One-Command Update & Rollback

```bash
# Linux / standard Python — updates BOTH plugin repo (git pull --ff-only) and native engine
python3 update.py

# Windows ComfyUI portable
..\..\..\python_embeded\python.exe update.py

# Useful flags: check / dry-run / engine-only / CN mirror / signed version rollback
python3 update.py --check
python3 update.py --dry-run
python3 update.py --engine-only --mirror cn
python3 update.py --engine-only --version 0.0.28
```

- **AI Agent Skills (one-prompt install & safe update):** Point Claude Code / Codex / Cursor at [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) (install + official CUDA 12/13 runtime check + isolated startup verification) or [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md) (safe update + rollback).
- **Requirements & Full Guides:** NVIDIA GPU with **6 GB+ VRAM** (SM75 / SM86 / SM89 / SM120), Linux or Windows, CUDA 12/13 (zero `cuDNN 9.x`). See [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) (official CUDA 12/13 deps, custom mirrors, offline deployment) and [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

---

## Supported Model Families

### 1. All 13 Native Diffusion Generation Families

All **13 diffusion families** ship with dedicated native loaders (`QuantFunc*Loader`), automatic safetensors verification, `QuantFuncFastVAE` (`13/13`), `QuantFuncFastCLIP` (covering 7 native accelerated text encoder architectures + automatic fallback), and ready-to-run workflows in [`example_workflows/`](example_workflows/):

| Model Family | Key Variants & Tasks | ComfyUI Loader Node | Fast VAE & Fast CLIP |
|---|---|---|---|
| **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** / **`Dev` (32B)** — T2I + Multi-Ref Edit + `refs_speedup` | `QuantFuncFlux2Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-4B/8B`, `Mistral-Small-3.1-24B`) |
| **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — T2I + Multi-Ref Edit + `refs_speedup` | `QuantFuncFlux3Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |
| **MiniMax-H3** *(33B AV)* | **`Ref2VA`** & **`FL2VA`** (4-step & 6-step Flex, progressive double-sampling, Multi-GPU) | `QuantFuncH3Loader` | `QuantFuncFastVAE` (`minimax_h3_video_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-32B`) |
| **MiniMax-H3-Image** | T2I & Multi-Ref Image Editing (`refs_speedup`) | `QuantFuncH3ImageLoader` | `QuantFuncFastVAE` (`minimax_h3_image_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |
| **MOSS-Image** | **`T2I`** / **`Edit`** (4-step & 20-step, Control adapter, `refs_speedup`) | `QuantFuncMOSSImageLoader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3.5-9B`, Phase 1 automatic ComfyUI fallback) |
| **LTX-2.5** *(22B AV)* | Audio-Video + 96-layer quantized Connectors, Multi-GPU | `QuantFuncLTXLoader` | `QuantFuncFastVAE` (**Full 3-VAE**: Video NA + Video Conv + 48 kHz Audio VAE & HiFi-GAN BWE) · `QuantFuncFastCLIP` (`Gemma-3-12B` / `Gemma-4-12B`) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` T2I, `Edit 2509` / **`2511`**, Layered (`refs_speedup`) | `QuantFuncQwenImageLoader` | `QuantFuncFastVAE` (`qwen_image_vae`) · `QuantFuncFastCLIP` (`Qwen2.5-VL-7B`) |
| **Qwen-Image-2.1** | T2I, RGBA transparent channel, single & multi-ref edit (`refs_speedup`) | `QuantFuncQwenImage21Loader` | `QuantFuncFastVAE` (`qwen_image_2.1_vae` · RGBA) · `QuantFuncFastCLIP` (`Qwen3-VL-8B`) |
| **Krea-2** | **`Turbo`** / **`Base`** T2I (single & two-stage) | `QuantFuncKrea2Loader` | `QuantFuncFastVAE` (`qwen_image_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |
| **Wan 2.2** *(14B Dual-Expert)* | **`A14B` Dual High+Low Experts** (zero-stall handoff, T2V/I2V, Multi-GPU) & **`TI2V-5B`** *(Wan 2.2 only)* | `QuantFuncWan22Loader` | `QuantFuncFastVAE` (`wan_2.1_vae` / `wan2.2_vae`) · `QuantFuncFastCLIP` (`UMT5-XXL`) |
| **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** Multi-Ref Edit (`refs_speedup`) | `QuantFuncZImageLoader` | `QuantFuncFastVAE` (`ae.safetensors`) · `QuantFuncFastCLIP` (`Qwen3-4B`) |
| **Ideogram 4.6 dev** | 12-step CFG-free T2I + Multi-Ref Edit + `QuantFuncIdeogram46Scheduler` (`refs_speedup`) | `QuantFuncIdeogram46Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-8B`) |
| **FIBO 2.0** | **`dev`** (50-step T2I + `text_render`) & **`edit-turbo`** (4-step, `refs_speedup`) | `QuantFuncFibo2Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |

### 2. All 5 Native Video Super-Resolution & 4K Upscaling Architectures (New in Engine 0.0.28)

Native **SM75 / SM86 / SM89 / SM120** execution with **`6 GB+`** zero-OOM streaming, modular Multi-GPU (`QuantFuncMultiGPUConfig`), and lossless RGBA / audio pass-through *(full 4-SM speedups, PSNR/SSIM & 6 GB peaks in [Benchmarks §6](#engine-0028-benchmarks))*:

| Super-Resolution / 4K Model | Supported Modes & Variants | ComfyUI Nodes & Workflows |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **Native `4K`** (`3840×2160`) spatial-tiled regeneration + 4-SM **`LatentResizer3D`** | `QuantFuncOpenH3Regenerate` · [2K-IC](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [Native 4K](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json) |
| **`PS-SR`** | **`fast`** (1-step) / **`quality`** (4-step Base+Draft) dual-mode video super-resolution | `QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale` · [PSSR Video Upscale](example_workflows/QuantFunc-PSSR-VideoUpscale.json) |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** one-step video & image diffusion upscaler | `QuantFuncSeedVR2*` · [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) |
| **`RelayVSR`** | **`x2`** / **`x4`** sparse-keyframe video super-resolution | `QuantFuncRelayVSR*` · [RelayVSR 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + native **`TCDecoder`** | `QuantFuncFlashVSR*` · [FlashVSR 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) |

### 3. Universal Engine Modules (New in Engine 0.0.28)

| Module | Coverage & Key Controls | Verified Highlight *(details in [§6](#engine-0028-benchmarks))* |
|---|---|---|
| **`QuantFuncFastCLIP`** | **7 native architectures** (`Qwen3`/`Qwen3-VL`, `Qwen2.5-VL`, `Mistral`, `Llama`, `Gemma-3/4`, `UMT5-XXL`; auto fallback for others), `INT8` / `A8W4` / `NVFP4`, sparse attn, `scripts/qf_clip_convert.py` | **`1.87×–29.41×`** across 4 SMs; `Gemma3-12B` **`881 ms`** zero-OOM on T4; `1.11–1.39 GiB` 6 GB streaming |
| **`QuantFuncFastVAE`** | Single `vae_name` picker across **13/13** families incl. **LTX-2.5 full 3-VAE** (Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE), tiled decode, `parallel_config` | **`1.26×–1.43×`** LTX-2.5 3-VAE on SM86 (`<= 5,632 MiB`); SM75/89/120 combined 3-VAE pending |
| **Face Refine v2** | `QuantFuncFaceDetect` + `QuantFuncRegionRefine`: multi-person 1:1 reference-image lock, far-field adaptive refine, RePaint stitching, multi-GPU | **`1.15×`** (`99.0 dB`) on `2× L40S`; zero single-GPU regression (`mode: 2` muted default) |
| **Multi-GPU & `LatentResizer3D`** | Pure-wire `QuantFuncMultiGPUConfig` (`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`) + 4-SM native 3D latent upscaler (`1.5×` / `2.0×`) | Up to **`1.6–1.8×`** consumer multi-GPU (**`1.85×`** H3 FL2VA, **`1.27×`** PS-SR on `2× L40S`) |

---

## Benchmarks

### 1. All 13 Model Families × 4-SM End-to-End Speedup vs Stock ComfyUI (Engine 0.0.28 + QuantFuncFastVAE)

> **Version Note:** The 4 currently published 4-bit end-to-end rows below are from the legacy **QuantFunc INT4 v2** series (deprecated going forward) — see the [**QuantFunc INT4 v3 vs v2 / INT8 Comparison**](#quantfunc-int4-v3-comparison) table below for next-gen **v3** performance!

> **Takeaway — 4-Generation GPU Benchmark Matrix Across All 13 Supported Model Families (14 Entries, Engine 0.0.28 + QuantFuncFastVAE):**
> - **4 Published Legacy `QuantFunc INT4 v2` Families (4 Entries)** (**MiniMax-H3 FL2VA**, **LTX-2.5**, **Qwen-Image-2.1**, **Krea-2 Turbo**) paired with **`QuantFuncFastVAE`** beat Stock ComfyUI across all verified platforms: **`1.26×–1.81×`** end-to-end on SM120 / SM89 / SM86 and up to **`5.20×`** on **SM75 T4 (16 GB)** (`55.09 s` vs `286.30 s` on MiniMax-H3) while cutting up to **`6.9 GiB`** E2E VRAM (and up to **`13.5 GiB`** DiT VRAM on LTX-2.5, which preserves verified v0.0.26 4-SM DiT measurements).
> - **Remaining 9 Families / 10 Entries (Newly Added & Non-INT4)** (*`QuantFunc INT4 v3` Coming Soon where eligible; `FLUX.2 Klein 9B`, `FIBO 2.0` & `Ideogram 4.6 dev`: `Free ($0 Non-Commercial)`*): **8 of 9 newly benchmarked entries** (`MOSS-Image`, `FLUX.2 Klein 4B`, **`FLUX.2 Klein 9B` up to `23.46×`**, `FLUX.3`, `Qwen-Image / Qwen-Image-Edit 2511 (60L)`, `Wan 2.2`, `Z-Image`, `FIBO 2.0`) deliver **`1.10×–23.46×`** end-to-end acceleration on SM120 / SM89 / SM86 and **`1.76×–11.30×`** on **SM75 T4 (16 GB)** via native quantized kernels + `QuantFuncFastVAE` + `refs_speedup` — turning Stock ComfyUI's slow CPU-offloaded T4 runs (`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`, `FIBO 2.0` `165.86 s`, `Wan 2.2` `407.30 s`) into smooth GPU execution (`96.78 s`, `14.68 s`, `230.42 s`). **`MiniMax-H3-Image`** delivers **`1.49×`** (SM120) / **`1.36×`** (SM89), **`0.80×`** on SM86 (`4.89 s` vs `3.93 s`), and **`0.99×`** on SM75 (`19.47 s` vs `19.33 s`); **`Ideogram 4.6 dev`** (10th entry) 4-SM timings remain pending final benchmark.

Warm end-to-end latency (**DiT + VAE decode**, QuantFunc vs Stock ComfyUI) & peak VRAM across **SM120 (RTX PRO 6000) / SM89 (L40S) / SM86 (A10G) / SM75 (T4 16 GB)**:

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="165">Model Family</th>
      <th align="center" width="115"><code>QF INT4</code></th>
      <th align="center" width="100">Fast VAE</th>
      <th align="right" width="155">SM120 · RTX PRO 6000</th>
      <th align="right" width="155">SM89 · L40S</th>
      <th align="right" width="155">SM86 · A10G</th>
      <th align="right" width="165">SM75 · T4 (16 GB)³</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73f · 4-step v2)</i></td>
      <td align="center"><b>✅ Published (v3 live; row = v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)¹</b><br><i>(768×512×49f · 4-step)</i></td>
      <td align="center"><b>✅ Published (v2)</b></td>
      <td align="center"><code>FastVAE</code> *(Video+Audio)*</td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(vs 1.18 s · 16.6 G)¹</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.44\textsf{ s} \cdot 1.78\times}}$<br><i>(vs 2.56 s · INT8)¹</i></td>
      <td align="right"><b>4.71 s</b><br><i>(3.5 G stream)¹</i></td>
      <td align="right"><b>13.30 s</b><br><i>(3.6 G stream)¹</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6-step)</i></td>
      <td align="center"><b>✅ Published (v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8-step)</i></td>
      <td align="center"><b>✅ Published (v2)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6-step INT8)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20-step INT8)</i></td>
      <td align="center"><b>✅ Published (v3; row = INT8)</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right"><b>48.89 s · 1.76×</b><br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.49 s · 1.96×</b><br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right"><b>0.76 s · 1.94×</b><br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right"><b>2.43 s · 1.88×</b><br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right"><b>6.58 s · 2.58×</b><br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 9B)</b><br><i>(4-step · <code>refs_on</code> · FastVAE · Non-Commercial)</i></td>
      <td align="center"><i>Free v3 (<code>$0</code>)</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.50\textsf{ s} \cdot 23.46\times}}$<br><i>(vs 11.71 s Stock fallback · 16.51 peak / 10.04 GiB delta vs 10.83 GiB Stock)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.77\textsf{ s} \cdot 3.32\times}}$<br><i>(vs 2.56 s · 16.24 peak / 10.02 GiB delta vs 10.57 GiB Stock)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{2.59\textsf{ s} \cdot 1.99\times}}$<br><i>(vs 5.16 s · 15.92 peak / 10.04 GiB delta vs 10.20 GiB Stock)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{7.00\textsf{ s} \cdot 2.04\times}}$<br><i>(vs 14.28 s · 14.55 peak / 8.79 GiB delta vs 10.59 GiB Stock)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.56 s · 1.51×</b><br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right"><b>0.86 s · 1.54×</b><br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right"><b>2.80 s · 1.55×</b><br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right"><b>7.88 s · 2.27×</b><br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B Dual)</b><br><i>(Dual-Xfm Handoff)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>15.24 s · 1.58×</b><br><i>(vs 24.03 s · 23.0 G)</i></td>
      <td align="right"><b>27.22 s · 1.58×</b><br><i>(vs 43.06 s · 22.8 G)</i></td>
      <td align="right"><b>84.28 s · 1.41×</b><br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right"><b>230.42 s · 1.77×</b><br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>v3 Coming Soon</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.98 s · 1.85×</b><br><i>(vs 1.81 s · 10.1 G)</i></td>
      <td align="right"><b>1.54 s · 1.84×</b><br><i>(vs 2.83 s · 9.9 G)</i></td>
      <td align="right"><b>5.10 s · 1.74×</b><br><i>(vs 8.85 s · 9.7 G)</i></td>
      <td align="right"><b>15.63 s · 2.24×</b><br><i>(vs 34.95 s · 10.3 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (dev/turbo)</b><br><i>(A8W4 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>Free v3 (<code>$0</code> Non-Commercial)</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.99 s · 1.83×</b><br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right"><b>1.66 s · 1.88×</b><br><i>(vs 3.13 s · 10.3 G)</i></td>
      <td align="right"><b>5.23 s · 1.80×</b><br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev²</b><br><i>(12-step CFG-free)</i></td>
      <td align="center"><i>Official BYO (Non-Commercial)</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
      <td align="right"><i>Coming Soon</i></td>
    </tr>
  </tbody>
</table>

- *¹ **LTX-2.5 (22B AV)** now ships with native `QuantFuncFastVAE` across all 3 LTX-2.5 VAEs (Video NA, Video Conv, and 48 kHz Audio VAE + HiFi-GAN BWE with tiled decode) in `QuantFunc-LTX25-t2v.json`; cells retain verified v0.0.26 4-SM DiT measurements (SM120 `QF INT4` `0.83 s` vs Stock `INT8` `1.18 s`, `−13.5 G`; SM89 `QF INT8` `1.44 s` vs `2.56 s`; SM86 A10 & SM75 T4 6 GB+ `pinned_memory` streaming `4.71 s` & `13.30 s` in `3.49–3.61 G`) — combined 3-VAE 4-SM end-to-end timings: Pending final benchmark.*
- *² **Ideogram 4.6 dev** weights are governed by the Ideogram 4.6 Non-Commercial License (**Official BYO only** — this plugin provides local inference/loader code and does not distribute commercialized Ideogram 4.6 weights). Full 4-SM timings will be added in a follow-up update (`QuantFuncIdeogram46Loader`, `QuantFuncIdeogram46Scheduler`, and `QuantFuncFastVAE` are shipped and verified).*
- *³ **SM75 (T4 16 GB), Qwen-Image-Edit 2511 Benchmark & Same-Format INT8 Wins:** The `Qwen-Image / Qwen-Image-Edit 2511 (60L)` row is benchmarked on `qwen_image_edit_2511_int8_convrot.safetensors` with `refs_speedup` and is natively compatible with both Qwen-Image 60L and Qwen-Image-Edit architectures. On 16 GB T4, Stock ComfyUI falls back to CPU offloading / FP32 on large checkpoints (`MiniMax-H3` `286.30 s`, `Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`, `FIBO 2.0` `165.86 s`, `Wan 2.2` `407.30 s`), while QuantFunc executes native SM75 FP16 + INT4/INT8 Tensor Cores directly (`5.20×`, `7.94×`, `11.30×`, `1.77×`). Even on identical official `INT8` checkpoints with `QuantFuncFastVAE`, QuantFunc beats Stock ComfyUI across all 4 GPUs: **MiniMax-H3** `1.41× / 1.48× / 1.32× / 4.34×`, **Qwen-Image-2.1** `1.28× / 1.28× / 1.23× / 2.23×`, and **Krea-2 Turbo** `1.68× / 1.76× / 1.52× / 1.51×` (SM120 / SM89 / SM86 / SM75).*

<a id="quantfunc-int4-v3-comparison"></a>

#### `QuantFunc INT4 v3` vs `INT4 v2` / `INT8 ConvRot` (4-SM Verified)

| GPU Platform | `QuantFunc INT4 v2` *(Legacy · MiniMax-H3 DiT vs `INT8`)* | **`QuantFunc INT4 v3`** *(New · Full DiT Block vs `INT8 ConvRot` · Engine `0.0.28`)* | `v3` Breakthrough & Release Status |
|---|---|---|---|
| **SM75 · Tesla T4 (16 GB)** | `44.0 s` (`1.52×` vs QF `INT8` / `14.5×` vs Stock FP32) | **`1.53×–2.12×`** | Eliminates legacy auxiliary-branch overhead; unified 4-SM checkpoint |
| **SM86 · NVIDIA A10 / A10G** | `15.47 s` (`1.48×` vs QF `INT8` / `1.56×` vs Stock `INT8`) | **`1.41×–1.93×`** | Same single weight runs across SM75 / SM86 / SM89 / SM120 |
| **SM89 · NVIDIA L40S** | `5.38 s` (`1.44×` vs `INT8`) | **`1.47×–1.80×`** | Legacy `v2` deprecated (unsupported going forward) |
| **SM120 · RTX PRO 6000** | `3.13 s` (`1.44×` vs Stock `INT8`; beats Stock `NVFP4` `4.06 s`) | **`1.49×–1.84×`** *(4-bit / `NVFP4` path)* | Per-model E2E `v3` tables updating as `v3` weights ship |

### 2. Four Published `QuantFunc INT4` Models: Multi-Format (`INT4` / `INT8` / `A8W4` / `NVFP4`) on SM120

> **Takeaway — Faster Speed & Massive VRAM Savings on Every Model & Every Format:**
> **QuantFunc INT4** runs **`1.09×–1.74×` faster** than Stock ComfyUI `INT8 ConvRot` while slashing up to **`13.5 GiB` VRAM** (`LTX-2.5` `16.6` vs `30.1 GiB`, `Krea-2` `10.4` vs `19.4 GiB`, `MiniMax-H3` `15.8` vs `23.0 GiB`). Even on the exact same official ComfyUI **`INT8 ConvRot`**, **`A8W4`**, and **`NVFP4`** checkpoints, QuantFunc beats Stock ComfyUI 4/4 (**`1.09×–1.66×`** on `INT8`/`A8W4`, **`1.32×–4.26×`** on `NVFP4`, up to **`−11.0 GiB`** VRAM) — 100% offline with no API key.

4-step warm DiT steady-state latency & `cudaMemGetInfo` peak VRAM on **RTX PRO 6000 Blackwell (SM120)** (identical seed, prompt, latents, and LoRA):

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">Model <i>(Workload)</i></th>
      <th align="right" width="185"><b>QF <code>INT4</code></b><br><i>(vs ComfyUI <code>INT8</code>)</i></th>
      <th align="right" width="210">Official <code>INT8</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="210">Official <code>A8W4</code><br><i>(QF vs ComfyUI)</i></th>
      <th align="right" width="215">Official <code>NVFP4</code> · SM120<br><i>(QF vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>LTX-2.5 22B AV</b><br><i>(768×512, 49f)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(16.6 G · <b>−13.5 G</b>)</i></td>
      <td align="right"><b>0.75 s</b> vs 1.18 s (<b>1.59×</b>)<br><i>(22.2 vs 30.1 G · <b>−7.9 G</b>)</i></td>
      <td align="right"><b>0.79 s</b> vs 1.30 s (<b>1.66×</b>)<br><i>(22.2 vs 33.1 G · 30.8 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.57\textsf{ s} \cdot 4.26\times}}$ <i>(vs 2.44 s)</i><br><i>(13.4 vs 24.4 G · <b>−11.0 G</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024×1024)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.64\textsf{ s} \cdot 1.58\times}}$<br><i>(10.4 G · <b>−9.0 G</b>)</i></td>
      <td align="right"><b>0.72 s</b> vs 1.01 s (<b>1.40×</b>)<br><i>(14.9 vs 19.4 G · <b>−4.5 G</b>)</i></td>
      <td align="right"><b>0.77 s</b> vs 1.06 s (<b>1.38×</b>)<br><i>(14.9 vs 22.7 G · <b>−7.8 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.52\textsf{ s} \cdot 1.63\times}}$ <i>(vs 0.84 s)</i><br><i>(9.7 vs 17.7 G · <b>+1.8 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² + LoRA)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.49\textsf{ s} \cdot 1.09\times}}$<br><i>(6.4 G · <b>−1.7 G</b>)</i></td>
      <td align="right"><b>0.49 s</b> vs 0.53 s (<b>1.09×</b>)<br><i>(8.9 vs 8.1 G)</i></td>
      <td align="right"><b>0.52 s</b> vs 0.59 s (<b>1.12×</b>)<br><i>(8.8 vs 13.3 G · <b>−4.5 G</b>)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.35\textsf{ s} \cdot 1.39\times}}$ <i>(vs 0.48 s)</i><br><i>(6.1 vs 10.4 G · <b>+1.3 dB</b>)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640², 124f)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.21\textsf{ s} \cdot 1.74\times}}$<br><i>(15.8 G · <b>−7.2 G</b>)</i></td>
      <td align="right"><b>7.75 s</b> vs 9.06 s (<b>1.17×</b>)<br><i>(27.8 dB / 0.839 SSIM)</i></td>
      <td align="right"><b>7.78 s</b> vs 9.40 s (<b>1.21×</b>)<br><i>(21.8 vs 21.9 dB)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.34\textsf{ s} \cdot 1.32\times}}$ <i>(vs 8.36 s)</i><br><i>(<b>+1.64 dB</b> · clean audio)</i></td>
    </tr>
  </tbody>
</table>

- **Cross-generation official-format wins (SM89 · L40S, 4/4):** **LTX-2.5 22B AV** `INT8` **1.44 s vs 2.56 s (`1.78×`)** · **Qwen-Image-2.1** `INT8` **0.80 s vs 1.13 s (`1.42×`)**, `A8W4` **0.85 s vs 0.88 s (`1.03×`)** · **Krea-2 Turbo** `INT8` **1.31 s vs 1.75 s (`1.33×`)**.
- **6 GB+ low-VRAM streaming (`pinned_memory`, verified on SM75 T4 & SM86 A10):** **Qwen-Image-2.1 `A8W4`** in **`2.19–2.29 GiB`** (`2.80 s` A10 / `7.40 s` T4) · **Krea-2 `INT8`** in **`2.97–3.03 GiB`** (`4.46 s` A10 / `12.16 s` T4) · **LTX-2.5 22B AV (+ 96 Connectors) `INT8`** in **`3.49–3.61 GiB`** (`4.71 s` A10 / `13.30 s` T4).

### 3. MiniMax-H3 FL2VA 4-Platform End-to-End DiT Latency & Peak VRAM

> **Takeaway — Lowest Latency & VRAM Across All 4 GPU Generations:**
> **QuantFunc INT4** runs **`1.44×–14.5×` faster** than Stock ComfyUI `INT8` while staying **100% GPU-resident in `13.8–14.6 GiB`**; official `INT8`, `A8W4`, and `NVFP4` checkpoints also outperform Stock ComfyUI on every platform.

<p align="center">
  <img src="assets/fig_4sm_h3_vs_comfyui.png" width="100%" alt="MiniMax-H3 4-Platform End-to-End DiT Latency and Peak VRAM vs Stock ComfyUI">
</p>

Same `640×640`, 73-frame, 4-step DiT warm steady-state latency & `cudaMemGetInfo` peak VRAM:

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="175">Platform</th>
      <th align="right" width="125">ComfyUI <code>INT8</code></th>
      <th align="right" width="195"><b>QF <code>INT4</code></b> <i>(Fast / Dense)</i></th>
      <th align="right" width="155">QF <code>INT8</code></th>
      <th align="right" width="185">QF <code>A8W4</code> <i>(vs ComfyUI)</i></th>
      <th align="right" width="165">QF <code>NVFP4</code> <i>(vs ComfyUI)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>SM75 · T4</b> (16 GB)*</td>
      <td align="right">637.6 s<br><i>(14.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{44.0\textsf{ s} \cdot 14.5\times}}$ / 47.9 s<br><i>(13.9 G resident)</i></td>
      <td align="right"><b>67.0 s · 9.52×</b><br><i>(14.6 G stream)</i></td>
      <td align="right"><b>67.0 s · 7.20×</b><br><i>(vs 482.5 s · 14.6 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM86 · A10</b> (24 GB)</td>
      <td align="right">24.13 s<br><i>(21.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{15.47\textsf{ s} \cdot 1.56\times}}$ / 17.55 s<br><i>(13.8 G resident)</i></td>
      <td align="right"><b>22.90 s · 1.05×</b><br><i>(22.1 G)</i></td>
      <td align="right"><b>22.83 s · 1.07×</b><br><i>(vs 24.39 s · 21.9 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM89 · L40S</b> (48 GB)</td>
      <td align="right">7.74 s<br><i>(21.7 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.38\textsf{ s} \cdot 1.44\times}}$ / 6.03 s<br><i>(14.1 G resident)</i></td>
      <td align="right"><b>7.76 s · 1.00×</b><br><i>(cold 1.02× · 26.3 G)</i></td>
      <td align="right"><b>7.80 s · 1.01×</b><br><i>(vs 7.90 s · 21.7 G)</i></td>
      <td align="right">—</td>
    </tr>
    <tr>
      <td align="left"><b>SM120 · RTX PRO 6000</b></td>
      <td align="right">4.50 s<br><i>(21.9 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.13\textsf{ s} \cdot 1.44\times}}$ / 3.32 s<br><i>(14.6 G resident)</i></td>
      <td align="right"><b>4.33 s · 1.04×</b><br><i>(cold 2.82× · 25.2 G)</i></td>
      <td align="right"><b>4.39 s · 1.10×</b><br><i>(vs 4.85 s · 20.8 G)</i></td>
      <td align="right"><b>3.45 s · 1.18×</b><br><i>(vs 4.06 s · 17.1 G)</i></td>
    </tr>
  </tbody>
</table>

*\*On SM75 (T4), Stock ComfyUI excludes FP16 on MiniMax-H3 and falls back to FP32 + 128 CPU-offloaded layers (`637.6 s`); QuantFunc executes native SM75 FP16 + INT4/INT8 Tensor Cores directly (`44.0 s` resident / `67.0 s` streaming).*

### 4. 4-Platform Quantized GEMM (`17 / 17` Wins vs Stock ComfyUI)

> **Takeaway — Native Kernels Win Every GPU & Precision:**
> **QuantFunc INT4** sweeps **36/36 shapes (`1.30×–1.43×`, up to `1,008 TFLOPS`)**; official `INT8`, `A8W4`, and native SM120 `NVFP4` (`1.36×` / **`1,421 TFLOPS`**) also beat `comfy-kitchen 0.2.40` across all 4 GPUs.

<p align="center">
  <img src="assets/fig_4sm_gemm_vs_comfyui.png" width="100%" alt="4-Platform Quantized GEMM Benchmark vs Stock ComfyUI">
</p>

9 production DiT linear shapes, 64 MiB L2 flush, median CUDA-event latency (`QuantFunc INT4` vs ComfyUI `INT8 ConvRot`):

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="185">GPU Platform</th>
      <th align="right" width="185">ComfyUI <code>INT8</code></th>
      <th align="right" width="170"><b>QF <code>INT4</code></b></th>
      <th align="right" width="145">QF <code>INT8</code></th>
      <th align="right" width="170">QF <code>A8W4</code> <i>(Mix / Asym)</i></th>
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

### 5. 4-Platform Quantized Attention (`48 / 48` Wins · Speed & Accuracy)

> **Takeaway — Up to `1.75×` vs ComfyUI `INT8` (`5.33×` vs SDPA) at `0.9999+` Cosine:**
> **QF `i4`** peaks at **`1,065 TFLOPS`** (`1.10%` Rel-L2), **`i4xi8`** delivers **`1.35×–1.55×`** at **`<= 0.98%` Rel-L2** across all 4 GPUs, and **`i8`** beats ComfyUI `INT8` everywhere (`1.05×–1.24×`) at **`0.25%–0.71%` Rel-L2**.

<p align="center">
  <img src="assets/fig_4sm_attn_vs_comfyui.png" width="100%" alt="4-Platform QuantFunc Attention i8, i4xi8, i4 vs ComfyUI INT8 Attention Speed and Accuracy">
</p>

4 DiT sequence lengths (`S = 4K–32K`, `D = 128`, vs `comfy_kitchen.int8_attention`); TFLOPS at `H=42, S=32K`; accuracy vs exact FP32 SDPA on outlier-heavy DiT Q/K/V (`S = 16K`):

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="180">Platform</th>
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

### 6. Engine 0.0.28 Verified Benchmarks (FastCLIP 4-SM, 4-bit DiT Blocks, VSR / 4K, LTX-2.5 3-VAE & Multi-GPU)

Same-weight and matched-schedule measurements across **SM120 (RTX PRO 6000)**, **SM89 (L40S)**, **SM86 (A10G / A10)**, and **SM75 (Tesla T4 16 GB)** *(unmeasured cells remain explicitly marked `Pending` or `UNVERIFIED:` — never extrapolated)*:

#### 6a. Universal `QuantFuncFastCLIP` (7 Native Architectures · 4-SM Warm Encode vs Stock ComfyUI)

| Text Encoder (Format) | Model Families | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · T4 (16 GB) | Min Cosine & 6 GB Delta |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-8B` (`INT8`)** | FLUX.2 Klein / Qwen-Image-2.1 / Z-Image | **`7.09×`** (`24.5` vs `173.8 ms`) | **`8.91×`** (`37.4` vs `333.5 ms`) | **`10.58×`** (`76.1` vs `804.9 ms`) | **`9.11×`** (`207.5` vs `1889.9 ms`) | `0.999992–0.999995` · 0-OOM |
| **`Qwen3-8B` (`A8W4`)** | FLUX.2 Klein / Qwen-Image-2.1 / Z-Image | **`8.88×`** (`27.0` vs `239.9 ms`) | **`10.46×`** (`45.3` vs `473.8 ms`) | **`10.13×`** (`100.3` vs `1016.3 ms`) | **`8.70×`** (`267.0` vs `2321.7 ms`) | `1.23–1.33 GiB` (6 GB 0-OOM) |
| **`Qwen3-VL-32B` (`INT8`)** | MiniMax-H3 / Image | **`9.75×`** (`26.9` vs `262.2 ms`) | **`13.02×`** (`46.6` vs `606.6 ms`) | **`5.82×`** (`200.9` vs `1169.0 ms`) | **`1.87×`** (`1958.8` vs `3657.3 ms`) | `0.999967–0.999972` · `1.21 GiB` |
| **`Qwen3-VL-32B` (`NVFP4`)** | MiniMax-H3 / Image *(SM120)* | **`14.57×`** (`18.2` vs `265.6 ms`) | — | — | — | `0.999932` · `1.23 GiB` |
| **`Gemma3-12B` (`INT8`)** | LTX-2.5 | **`3.76×`** (`150.9` vs `567.2 ms`) | **`3.72×`** (`268.7` vs `1000.3 ms`) | **`5.09×`** (`468.1` vs `2383.6 ms`) | **`881.2 ms` 0-OOM** *(Stock OOM)* | `0.999966` (3 SMs) · `1.11 GiB` |
| **`Mistral3-24B` (`INT8`)** | FLUX.2 Dev | **`9.93×`** (`19.9` vs `198.0 ms`) | **`11.22×`** (`33.4` vs `374.4 ms`) | **`15.92×`** (`48.7` vs `775.5 ms`) | **`2.80×`** (`812.0` vs `2269.6 ms`) | `0.999861–0.999919` · `1.39 GiB` |
| **`UMT5-XXL` (`INT8`)** | Wan 2.2 | **`13.07×`** (`8.8` vs `114.7 ms`) | **`16.78×`** (`12.8` vs `214.6 ms`) | **`29.41×`** (`18.0` vs `528.8 ms`) | **`29.26×`** (`41.9` vs `1226.3 ms`) | `0.998216–0.998217` · `1.15–1.16 GiB` |

#### 6b. 5 VSR / 4K Architectures (4-SM Same-Weight A/B vs Official Plugins)

| VSR / 4K Model (Workload) | SM120 · RTX PRO 6000 | SM89 · L40S | SM86 · A10G | SM75 · T4 (16 GB) | Quality (PSNR / SSIM / LPIPS) | 6 GB Stress Gate |
|---|---:|---:|---:|---:|---|---|
| **`PS-SR`** (`21f × 1440²`) | **`1.90×`** warm / `3.56×` cold (`6.85` vs `13.01 s`) | **`2.02×`** warm / `2.62×` cold (`11.73` vs `23.67 s`) | **`30.36 s` 0-OOM** *(Official OOM)* | **`73.79 s` 0-OOM** *(Official OOM)* | **`40.70 dB`** / `0.9840` / `0.0077` *(SM89 `39.78 dB` / `0.9817`)* | **`3.24–3.95 GiB`** (4/4 SM PASS) |
| **`RelayVSR (x4)`** (`21f × 2048²`) | **`1.57×`** warm / `2.67×` cold (`0.58` vs `0.91 s`) | **`1.36×`** warm / `8.12×` cold (`0.90` vs `1.22 s`) | **`1.32×`** warm / `2.33×` cold (`2.74` vs `3.61 s`) | **`1.57×`** warm / `1.75×` cold (`7.68` vs `12.04 s`) | **`45.18–47.03 dB`** / `0.9911–0.9928` / `0.0053` | **`5.35–5.55 GiB`** (4/4 SM PASS) |
| **`SeedVR2 (3B)`** (`17f × 1088²`) | **`2.63×`** warm / `2.42×` cold (`4.58` vs `12.06 s`) | **`2.72×`** warm / `2.58×` cold (`7.09` vs `19.29 s`) | **`1.09×`** warm / `1.38×` cold (`29.93` vs `32.71 s`) | **`96.74 s` 0-OOM** *(Official OOM)* | **`32.13 dB`** / `0.9247` / `0.0476` *(SM89 `32.07 dB` / `0.9231`)* | **`4.83–5.55 GiB`** (4/4 SM PASS: `T4 4.83` / `A10G 4.92` / `L40S 5.33` / `6000 5.55`) |
| **`FlashVSR`** (`21f × 2048²`) | **`7.98×`** warm / `4.66×` cold (`10.03` vs `80.06 s`) | **`4.66×`** warm / `4.75×` cold (`13.73` vs `63.96 s`) | **`31.60 s` 0-OOM** *(Official OOM)* | **`55.17 s` 0-OOM** *(Official OOM)* | `26.31 dB` / `0.7770–0.7825` / `0.108–0.109` | **`4.47–5.08 GiB`** (SM86/89/120 PASS; T4 `5.77 GiB` 0-OOM) |
| **`Open-H3-Regenerate 4K`** (`56f × 1440×2560`) | **`1.74×`** warm / `1.67×` cold (`36.81` vs `63.99 s`) | **`1.57×`** warm / `1.44×` cold (`73.93` vs `115.97 s`; 48 GB 2-tile VAE) | **`226.39 s` 0-OOM** *(Official OOM)* | `UNVERIFIED:` *(Stock OOM; T4 > 40m cap)* | **`27.97 dB`** / `0.9402` / `0.0297` *(SM89 `25.78 dB` / `0.8962` / `0.054`)* | SM120 **`5.43 GiB`** / SM86 **`5.32 GiB`** PASS; SM89 `4.78` delta / `5.75 GiB` 0-OOM |

#### 6c. 4-bit DiT Blocks, LTX-2.5 3-VAE & `2× L40S` Multi-GPU Summary

| Benchmark | Verified Results & Scope |
|---|---|
| **`QuantFunc INT4 v3` (`Pro 4-bit`) DiT Blocks** *(vs `INT8 ConvRot`)* | SM75 **`1.53×–2.12×`** · SM86 **`1.41×–1.93×`** · SM89 **`1.47×–1.80×`** · SM120 `NVFP4` **`1.49×–1.84×`** *(full E2E 4-bit updates for `MOSS-Image` & `MiniMax-H3`: Pending final benchmark)* |
| **LTX-2.5 Full 3-VAE (`QuantFuncFastVAE`)** | **SM86 (A10 24 GB)** verified **`1.26×–1.43×`** within **`<= 5,632 MiB`** peak VRAM *(SM75 / SM89 / SM120 combined 3-VAE timings: Pending final benchmark)* |
| **Multi-GPU (`QuantFuncMultiGPUConfig`, `2× L40S`, no NVLink)** | Up to **`1.6–1.8×`** on consumer GPUs — verified **`MiniMax-H3 FL2VA`** **`1.85×`** (`4.87` vs `9.01 s`), **`PS-SR`** **`1.27×`** (`4.42` vs `5.62 s`, **`47.00 dB`**, `16.48` vs `19.37 GiB`), and **`Face Refine v2`** **`1.15×`** (`763.4` vs `877.8 ms`, `99.0 dB` PSNR) *(`Open-H3 4K` 2-GPU scaling: Pending final benchmark)* |

---

## Visual Quality

> **Takeaway — Real 124-Frame 360° Dynamic Audio-Video Fidelity:**
> **QuantFunc INT4** runs **`1.74×` faster (`5.21 s` vs `9.06 s`)** in **`15.8 GiB`** with smooth 360° orbit motion, crisp detail, and clean 105 BPM music + surf audio (`20.9 dB`; Dense `21.8 dB`). Official checkpoints achieve **`27.8 dB`** (`INT8`), match `A8W4` (`21.8` vs `21.9 dB`), and beat Stock ComfyUI `NVFP4` by **`+1.64 dB`** with clean audio (`0.26` vs `0.06` RMS hiss).

<p align="center">
  <img src="assets/fig_h3_visual_comparison.png" width="100%" alt="MiniMax-H3 FL2VA Real 360-Degree Orbit Visual Comparison Across Official INT8 ConvRot, QuantFunc INT4, A8W4 ConvRot, and SM120 NVFP4">
</p>

Identical seed, shipped 360°-orbit prompt, keyframes, and VAE decode (`640×640`, 124 frames / 5.2 s, 4 steps on RTX PRO 6000; top = Frame #62 180° back, bottom = Frame #93 270° turn).

---

## Supported Formats & Models

Format detection is **100% automatic** from `.safetensors` metadata — drop any supported checkpoint straight into `QuantFunc*Loader`:

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="260">Checkpoint Format</th>
      <th align="center" width="75">SM75</th>
      <th align="center" width="75">SM86</th>
      <th align="center" width="75">SM89</th>
      <th align="center" width="95">SM120</th>
      <th align="left" width="420">Supported Models</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>QuantFunc INT4 v3</b><br><i>(Legacy <code>INT4 v2</code> deprecated)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left"><b>Published (<code>v3</code> · <code>QuantFunc Pro 4-bit</code>):</b> MiniMax-H3 (4-step &amp; 6-step FL2VA / Ref2VA &amp; 4-bit Video VAE) &amp; MOSS-Image (4-step T2I / Edit) in <code>INT4</code> (SM75–SM89) and <code>NVFP4</code> (SM120).<br><b>Legacy <code>v2</code> (3 remaining · FREE <code>$0</code>):</b> LTX-2.5 &amp; Krea-2 <i>(community-standard / legacy 4-bit FREE <code>$0</code>)</i>; Qwen-Image-2.1 <i>(Free <code>$0</code> Non-Commercial)</i>.<br><b>Free <code>v3</code> (<code>$0</code> Non-Commercial):</b> FIBO 2.0, Ideogram 4.6 dev, FLUX.2 <code>[dev]</code>/<code>[klein] 9B</code> <i>(zero subscription, subject to upstream terms)</i>.<br><b><code>QuantFunc Pro 4-bit</code> (<code>v3</code>) Coming Soon:</b> FLUX.3 &amp; other commercial-eligible families.<br><b>Legacy Notice:</b> Earlier first-generation <code>QuantFunc INT4 v2</code> checkpoints are deprecated and will no longer be supported in upcoming releases; all new and future 4-bit releases ship exclusively in <code>QuantFunc INT4 v3</code>.</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>INT8 ConvRot</code></b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">All 13 families (MiniMax-H3, MiniMax-H3-Image, LTX-2.5 + Connectors, Krea-2, Qwen-Image-2.1, MOSS-Image, FLUX.2, FLUX.3, Qwen-Image / Qwen-Image-Edit 2511 (60L), Wan 2.2, Ideogram 4.6 dev, Z-Image, FIBO 2.0)</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>A8W4 ConvRot</code></b> <i>(Mix & Asym)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">All 13 families (automatic per-layer format detection)</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ Native</td>
      <td align="left">All 13 families (Blackwell SM120 native FP4 execution)</td>
    </tr>
  </tbody>
</table>

> **Need canonical `INT8 ConvRot` (or 4D/5D VAE `int8_tensorwise`) from BF16/FP16/FP32, FP8, or community INT8?** Use the standalone converter [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py) ([Guide →](docs/checkpoint-convert.md)) — supports zero-`torch` `--inspect`, all 13 Transformer families + LTX connectors + Conv-ResNet & H3 VAEs, lossless dialect normalization, and `--verify`.

---

## MiniMax-H3 Workflows

<table width="100%">
  <tr>
    <td align="center" width="500"><img src="example_workflows/assets/minimax_h3_fl2va_beach_reference.png" width="260" alt="FL2VA beach reference"><br><strong>First / last frame</strong></td>
    <td align="center" width="500"><img src="example_workflows/assets/reference_subject.png" width="260" alt="Ref2VA armor reference"><br><strong>Reference image</strong></td>
  </tr>
</table>

| Workflow | Use |
|---|---|
| [FL2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json) | First/last-frame video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, 4 steps, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json) | Two-stage 2+2 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 2 steps at 896x512, pure-latent `1.5x` FP32 2D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `nearest-exact` fallback, and 2 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); First frame is enabled by default and Last frame is bypassed (`mode: 4`) |
| [FL2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json) | First/last-frame video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json) | Two-stage 3+3 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 3 steps at 896x512, pure-latent `1.5x` FP32 2D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `nearest-exact` fallback, and 3 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step.json) | Reference-image video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, 4 steps, `res_multistep` + `QuantFuncH3FlexScheduler` `simple`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json) | Reference-image two-stage 2+2 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `res_multistep` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 2 steps at 896x512, pure-latent `1.5x` FP32 2D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `nearest-exact` fallback, and 2 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, `res_multistep` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |
| [Ref2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json) | Reference-image video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json) | Reference-image two-stage 3+3 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 3 steps at 896x512, pure-latent `1.5x` FP32 2D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `nearest-exact` fallback, and 3 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + bypassed `QuantFuncNativeLoRA` demo slot, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `two_stage_sharp`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |

**Double-Sampling FP32 2D/3D Neural Upscaler:** Download [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors) (Apache-2.0, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/`. Both `QuantFuncH3ProgressiveSampler` (used in all 4 MiniMax-H3 double-sampling workflows — 4-step `2+2` and Flex 6-step `3+3` — for zero-restart single-stream audio) and standalone `QuantFuncH3LatentUpscale` execute in full **FP32**, auto-detect both **2D** and **3D** safetensors checkpoints, support **`1.5×` / `2.0×`** scaling (all 4 double-sampling workflows default to 2D **`1.5×`** `896×512 -> 1344×768`; 3D `2.0×` remains optionally selectable), default to `sharpness = 1` (zero VAE decode/encode; post-decode clarity restoration runs automatically), and fall back to `nearest-exact` when `upscale_model` is `none`. [All example workflows →](example_workflows/)

**In-Workflow Muted & Standalone Face / Region Refinement (`QuantFuncFaceDetect` -> `QuantFuncRegionRefine`):** All **8 MiniMax-H3 video generation workflows** include a blue **`Optional Face Refine`** group muted by default (`mode: 2` — zero extra cost on normal runs) that directly reuses the workflow's already-loaded model, `QuantFuncFastVAE`, conditioning, and audio (zero duplicate loaders); right-click the group -> **Set Group Nodes to Always** (or press `Ctrl+M`) to produce a side-by-side `_face_refined` video (fix the upstream seed to reuse the cached generation without re-running diffusion). All other 28 generation workflows stay untouched, and two standalone post-processing workflows remain available for files already on disk: [`QuantFunc-FaceRefine-Video.json`](example_workflows/QuantFunc-FaceRefine-Video.json) (`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> SaveVideo`, preserving original `audio`/`fps`/`bit_depth`/`color_space` losslessly; default `QuantFuncH3Loader` Ref2VA 4-step INT4 + muted SM120 NVFP4 dual-loader & 4-bit Video VAE, swappable to 6-step Flex / Wan 2.2 / LTX-2.5) and [`QuantFunc-FaceRefine-Image.json`](example_workflows/QuantFunc-FaceRefine-Image.json) (`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`, lossless RGBA alpha; default `QuantFuncH3ImageLoader`, swappable to MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0). Download pure ONNX detector [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx) (~3.3 MB SCRFD-2.5G; fallback `det_2.5g.onnx` and optional ArcFace `w600k_mbf.onnx` in [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip); zero automatic downloads; legacy `.pt` files use local trusted pickle loading) and place it in `ComfyUI/models/facedetection/2.5g_bnkps.onnx` (and `w600k_mbf.onnx` in `ComfyUI/models/insightface/` if used). **InsightFace License Notice:** InsightFace source code is MIT-licensed, whereas its default pretrained ONNX weights (`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only**; commercial production deployments must obtain upstream licensing, substitute commercially licensed weights, or use the built-in 256-D OKLab Torso / order modes. Includes hard-cut per-shot isolation (`shot_cut_detect`), adaptive sharpness-aware denoise (`adaptive_denoise`), same-video close-up & optional `ref_images` identity anchoring (`identity_anchor`), and temporal chunking (`chunk_frames`/`overlap_frames`).

**Universal Fast VAE Across All 38 DiT Workflows (13/13 Model Families), `QuantFuncFastCLIP` + Stock `CLIPLoader` (MiniMax-H3 NVFP4 / MOSS GPTQ) & Dual-Loader INT4 / SM120 NVFP4:** All 10 MiniMax-H3 workflows (8 video + 2 image), LTX-2.5 (Video + 48 kHz Audio VAEs), both standalone FaceRefine workflows, MOSS-Image, Krea-2, Qwen-Image-2.1, and all 16 v0.0.27 workflows wire **QuantFunc Universal Fast VAE** (`QuantFuncFastVAE`) — a single `vae_name` dropdown just like stock `VAELoader` with the built-in default optimal acceleration recipe matching `QuantFuncH3VAE` (zero manual tuning, plus optional pure-wire `parallel_config`); only MiniMax-H3 audio VAE remains on stock `VAELoader`. Non-MOSS/non-MiniMax text-encoder workflows wire **QuantFunc Fast CLIP** (`QuantFuncFastCLIP` — natively accelerating LTX-2.5 `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`, Krea-2, and supported quantized checkpoints while transparently falling back for official BF16/FP8 and `<SM120` NVFP4); MiniMax-H3 / FaceRefine / OpenH3 workflows wire stock ComfyUI `CLIPLoader` with `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (works across RTX 20/30/40/50 via ComfyUI native/emulated NVFP4), and MOSS-Image stays on stock `CLIPLoader` for GPTQ `qwen3.5_9b_w4a8_gptq.safetensors`. All 8 MiniMax-H3 video workflows and `QuantFunc-FaceRefine-Video.json` default to QuantFunc 4-bit **INT4** DiT (`SM75` / `SM86` / `SM89` / `SM120`) and the 4-bit standard Video VAE (`minimax_h3_video_vae_36L_quantfunc_int4.safetensors`, with optional lightweight fast VAE `minimax_h3_fast_vae_24L_quantfunc_int4.safetensors`), plus a default-muted (`mode: 2`) **SM120 NVFP4** sibling group carrying full download metadata (RTX 50 / SM120 users can simply pick the `_nvfp4.safetensors` file directly in the wired left dropdown with zero rewiring), and keep `QuantFuncNativeLoRA` wired in **Bypass (`mode: 4`)** as a ready-to-use demo slot since the default QuantFunc checkpoints pre-fuse the acceleration LoRA. Both MOSS-Image workflows (`QuantFunc-MOSS-Image-t2i.json` and `QuantFunc-MOSS-Image-edit.json`) likewise ship the active `INT4` + muted SM120 `NVFP4` dual-loader (`moss_{t2i,edit}_4steps_quantfunc_{int4,nvfp4}.safetensors`, 4 steps, `CFG 1.0`, `refine_steps = 1`, `refine_step_anchor = first`).

**Explicit Loader Refinement Controls (`qf_layout: 10`):** All **13** DiT loaders expose integer `refine_steps` (`0–64`, `step = 1`) and `refine_step_anchor` (`auto` / `first` / `last`) at the tail of the widget list (MOSS defaults to `1` / `first`; all other 12 loaders and all non-MOSS workflows keep `0` / `auto`, seamlessly migrating saved `qf_layout: 7`, `8`, and `9` graphs). Non-zero refinement requires Engine `>= 0.0.28`.

<details>
<summary><strong>MiniMax-H3 &amp; Video Quality Tips (EN / 中文)</strong></summary>

- **English:** All `LTX-2.5` and `MiniMax-H3` video workflows (as well as 2K/4K video upscalers via preset dropdowns) wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p` / `2k` / `4k`), `aspect_ratio`, `upscale_ratio`, and `upscale_method` directly in one node (no longer collapsed in Advanced) with live Stage 1 and Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). For MiniMax-H3, use **double-sampling** (`QuantFuncH3ProgressiveSampler` with selectable `KSamplerSelect` [FL2VA 4-step defaults to `lcm` + `standard`, Ref2VA 4-step defaults to `res_multistep` (`simple` single-stage, `standard` double-sampling), Flex 6-step defaults to `lcm`], optional `sigmas` auto-fallback, FP32 `QuantFuncH3LatentUpscale` pure-latent neural upscaling supporting `1.5x` / `2.0x` at `sharpness = 1`, zero-restart single-stream audio, and `nearest-exact` fallback, zero VAE decode/encode; FL2VA and Ref2VA double-sampling workflows default to 2D `1.5x` [`896x512 -> 1344x768`]; 3D `2.0x` remains optionally selectable) for `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All shipped video workflows (`LTX-2.5`, `Wan 2.2`, `MiniMax-H3` 4-step & 6-step, `FaceRefine-Video`, and `Open-H3`) ship pre-set to `attention_backend = int8`, `sparse_attn = fast`, enable `quality_enhance` by default (especially action / high-motion scenes; toggle `OFF` on calm dialogue / low-motion scenes or when faster runs are preferred without reloading), and enable `refs_speedup = true` on all reference-capable video loaders; all shipped image workflows likewise pre-set `attention_backend = int8` (bare loader default remains `auto` for speed; switch to `auto` for speed or `fp16` for reference attention). For highest quality across all workflows, keep `attention_backend` on `int8` or switch to `fp16`, enable `quality_enhance`, set `sparse_attn` to `quality` or `off`, and across all 13 loaders (including `LTX-2.5`, `MiniMax-H3`, and all image loaders) keep `block_cache` and `step_cache` disabled (`0.0`). Every shipped workflow embeds a bilingual (EN/中文) usage and best-quality note.
- **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流（以及 2K/4K 视频超分预设）均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`），将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p` / `2k` / `4k`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个参数全部直接收敛于同一节点（不再折叠于 Advanced），并实时预览、在节点底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height`、`upscale_method`。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 场景下使用纯潜空间**双采**工作流（`QuantFuncH3ProgressiveSampler` 接入 `KSamplerSelect` [FL2VA 4 步默认 `lcm` + `standard`，Ref2VA 4 步默认 `res_multistep`（单采 `simple`、双采 `standard`），Flex 6 步默认 `lcm`，均可按需下拉切换] 且支持断开自动回退 + 单流无重启音频衔接 + FP32 `QuantFuncH3LatentUpscale` 神经超分支持 `1.5x` / `2.0x`、`sharpness = 1` 与 `nearest-exact` 回退，无解码放大；FL2VA 与 Ref2VA 双采工作流统一默认 2D `1.5x` [`896x512 -> 1344x768`]，亦可选切换 3D `2.0x`）；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 画面推荐使用**单采**工作流。全部视频工作流（`LTX-2.5`、`Wan 2.2`、`MiniMax-H3` 4 步/6 步、人脸精修与 `Open-H3`）均统一预置 `attention_backend = int8`、`sparse_attn = fast`、默认开启 `quality_enhance`（尤其适合**武戏**与高动态场景；**文戏**或追求提速时可按需关闭且无需重载模型），并在全部支持参考加速的视频加载器上开启 `refs_speedup = true`；全部图像工作流同样预置 `attention_backend = int8`（裸加载器默认保持 `auto`，可按需切回 `auto` 提速或切 `fp16` 获参考精度）。各工作流追求最佳画质时，可保持 `attention_backend` 为 `int8` 或切换 `fp16`，开启 `quality_enhance`，将 `sparse_attn` 调为 `quality` 或 `off`，并在全部 13 款加载器（含 `LTX-2.5`、`MiniMax-H3` 与全部图像加载器）上将 `block_cache` / `step_cache` 设为 `0.0` 关闭。所有内置工作流均自带中英文用法与最佳画质调优说明。

</details>

**Reference Conditioning Speedup (`refs_speedup`):** All **10** reference-capable loaders (`MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`, `FLUX.2`, `FLUX.3`, `Qwen-Image 60L`, `Ideogram 4.6 dev`, `Z-Image`, `FIBO 2.0`) default `refs_speedup = False`, while all **21** shipped reference-conditioned & H3 video workflows enable `refs_speedup = True` to accelerate runs automatically in exact wiring order (restoring full references on the final passes for MiniMax-H3 4-step and Flex 6-step). Connect an optional standalone `QuantFuncConditionSelect` node downstream if you want custom masks or manual threshold tuning (it overrides `refs_speedup` completely).

### Multi-GPU, 4K VSR / Regeneration & Standalone FaceRefine v2 Workflows (44 Total)

Alongside the **38 DiT & FaceRefine workflows** (every one now wired with `QuantFuncFastVAE`), v0.0.22+ ships **6 VSR & 2K/4K Regeneration workflows** plus pure-wire **`QuantFuncMultiGPUConfig`** (`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`) and **FaceRefine v2** (`refine_mode` + `face_id_model`):

| Model Family / Upscaler / Feature | Ready-to-Run Workflows (`example_workflows/`) |
|---|---|
| **PSSR (Fast / Quality 4K VSR)** | [PSSR Video Upscale](example_workflows/QuantFunc-PSSR-VideoUpscale.json) (`QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale`, 480p -> 1080p / 2K / 4K) |
| **Open-H3 Regenerate (2K / Native 4K)** | [Open-H3 Regenerate 2K / IC](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [Open-H3 Regenerate 4K](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json) (`QuantFuncOpenH3Regenerate`) |
| **Top-3 Diffusion VSR Upscalers** | [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) · [RelayVSR x2/x4 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) · [FlashVSR / FlashVSR+ 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) *(lossless RGBA & audio pass-through)* |
| **Standalone FaceRefine v2** | [Video FaceRefine (Lossless Audio)](example_workflows/QuantFunc-FaceRefine-Video.json) · [Image FaceRefine (Lossless RGBA)](example_workflows/QuantFunc-FaceRefine-Image.json) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | [T2I (2512)](example_workflows/QuantFunc-QwenImage-t2i.json) · [Multi-Ref Edit (2511)](example_workflows/QuantFunc-QwenImage-edit.json) |
| **Wan 2.2 ONLY** | [T2V 14B (High+Low Dual Xfm)](example_workflows/QuantFunc-Wan22-t2v-14B.json) · [I2V 14B (High+Low Dual Xfm)](example_workflows/QuantFunc-Wan22-i2v-14B.json) · [TI2V 5B (48ch)](example_workflows/QuantFunc-Wan22-ti2v-5B.json) |
| **FLUX.2 Klein / Dev** | [Klein T2I](example_workflows/QuantFunc-Flux2-Klein-t2i.json) · [Klein Multi-Ref Edit](example_workflows/QuantFunc-Flux2-Klein-edit.json) |
| **FLUX.3 Image** | [FLUX.3 T2I](example_workflows/QuantFunc-Flux3-t2i.json) · [FLUX.3 Multi-Ref Edit](example_workflows/QuantFunc-Flux3-edit.json) |
| **Ideogram 4.6 dev** | [Ideogram 4.6 T2I](example_workflows/QuantFunc-Ideogram46-t2i.json) · [Ideogram 4.6 Multi-Ref Edit](example_workflows/QuantFunc-Ideogram46-edit.json) |
| **Z-Image** | [Z-Image Turbo T2I](example_workflows/QuantFunc-ZImage-Turbo-t2i.json) · [Z-Image Omni Multi-Ref Edit](example_workflows/QuantFunc-ZImage-Omni-edit.json) |
| **FIBO 2.0** | [FIBO 2.0 Dev T2I](example_workflows/QuantFunc-Fibo2-t2i.json) · [FIBO 2.0 Edit-Turbo (4-step)](example_workflows/QuantFunc-Fibo2-edit-turbo.json) · [FIBO 2.0 Multi-Ref Edit](example_workflows/QuantFunc-Fibo2-edit-multi-reference.json) |

> **Face Refine v2 Pretrained Weights Download Notice:** `QuantFuncFaceDetect` / `QuantFuncRegionRefine` never auto-download face models. If you supply InsightFace pretrained ONNX weights (`2.5g_bnkps.onnx` SCRFD-2.5G detector / `w600k_mbf.onnx` ArcFace identity encoder / `buffalo_m.zip`), note that while InsightFace **source code** is **MIT**, those default **pretrained weights** are strictly **Non-Commercial Research Only** — commercial deployments must obtain commercial authorization from the upstream rights holders or substitute commercially licensed weights (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Network, Offline Mode & Terms

> **Takeaway — Zero Background Auto-Pull, Offline-First, Zero Telemetry:**
> ComfyUI startup makes **zero network requests** — binaries are only downloaded when you explicitly run `python update.py`. Single-GPU official weights (`INT8 ConvRot` / `A8W4` / `NVFP4` / dense), community-standard / legacy free 4-bit (`LTX-2.5`, `Krea-2`), and 4-bit builds of the 4 strictly non-commercial upstream families (`Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`, `FLUX.2 [dev]` & `[klein] 9B`) run **permanently free (`$0`) and 100% offline with zero checks, zero hostname collection, and no API key required**. **`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference** (`QuantFuncMultiGPUConfig` / `world_size > 1`, up to **`1.6–1.8×`** on consumer GPUs) include an automatic **7-day API-key-free GPU-hardware-bound trial** and periodic online renewal across **Plan A weighted GPU seats (`1 seat = up to 2 GPUs`)**, with self-service device unbinding at [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account) and temporary cloud leases (`QF_LICENSE_MODE=cloud_lease`).

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">Scenario / Tier</th>
      <th align="left" width="200">Network Access</th>
      <th align="left" width="530">Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>ComfyUI startup / plugin import</b></td>
      <td align="left"><b>Never (0 requests)</b></td>
      <td align="left">Zero background engine downloads, zero startup update checks, zero telemetry. <code>QF_AUTO_UPDATE=0</code> is retained only as a deprecated no-op.</td>
    </tr>
    <tr>
      <td align="left"><b>Manual install / update (<code>python update.py</code>)</b></td>
      <td align="left"><b>Explicit CLI only</b></td>
      <td align="left">Cloudflare R2 signed-manifest updater (<code>https://releases.quantfunc.com/engine</code>, zero <code>api.github.com</code> and zero <code>*.r2.dev</code> dependency) — <b>Live now (<code>v0.0.29</code>):</b> verifies a cryptographically signed single-file release pointer offline against pinned release public keys with strict anti-downgrade protection, strong-ETag HTTP Range resume (206 Partial Content), and whole-file SHA-256; <b>Coming soon (next release):</b> Windows Authenticode code signing co-verified by <b>Google Cloud &amp; SSL.com</b> (<code>MYNDEER LLC</code> + RFC 3161 timestamp, automatically enforced via native Win32 <code>WinVerifyTrust</code> once enabled in the signed release manifest — no client update required). Supports <code>git pull --ff-only</code>, <code>--source auto|r2|cn</code>, <code>--mirror auto|global|cn</code>, custom <code>--base-url</code>, SSRF protection, <code>QF_ENGINE_OFFLINE_MANIFEST=1</code>, and <code>--check</code> / <code>--dry-run</code> / <code>--engine-only</code> / <code>--version</code> / <code>--print-gpu-id</code>.</td>
    </tr>
    <tr>
      <td align="left"><b>Free / Community (<code>$0</code> · Single-GPU Official, Community 4-bit &amp; Non-Commercial)</b></td>
      <td align="left"><b>100% Offline (0 checks)</b></td>
      <td align="left">Permanently free (<code>$0</code>), zero network requests, zero hostname collection, and no API key required across single-GPU official <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> / dense weights, legacy free 4-bit (<code>LTX-2.5</code>, <code>Krea-2</code>), and 4 strictly non-commercial upstream models (<code>Ideogram 4.6 dev</code>, <code>Bria FIBO 2.0</code>, <code>Qwen-Image-2.1</code>, <code>FLUX.2 [dev]</code> &amp; <code>[klein] 9B</code>; subject to upstream terms). New machines automatically include a <b>7-day API-key-free GPU-bound trial</b> for <code>QuantFunc Pro 4-bit</code> and Multi-GPU inference.</td>
    </tr>
    <tr>
      <td align="left"><b><code>QuantFunc Pro 4-bit</code> &amp; Multi-GPU (<code>world_size &gt; 1</code>) · Plan A Weighted GPU Seats</b></td>
      <td align="left"><b>7-day keyless trial + periodic online renewal (offline-capable)</b></td>
      <td align="left">Weighted seats (<code>1 seat = up to 2 GPUs</code>, <code>max(1, ceil(gpu_count / 2))</code>):<br>• <b>Personal:</b> <b>$12/mo</b> ($120/yr) · <b>1 seat</b> · <code>&lt;= 2</code> consumer GPUs (GeForce RTX 20/30/40/50 incl. 4090D/5090D + entry Tesla T4; pro cards excluded).<br>• <b>Studio:</b> <b>$69/mo</b> ($690/yr) · <b>6 seats</b> · <code>&lt;= 4</code> GPUs · supports 4-SM workstation/pro cards (RTX PRO 6000–2000, L40S/L40/L20/L4/L2, RTX Ada, A40/A10/A10G/A16/A2, RTX A / Quadro RTX) + 30-day offline slot lock.<br>• <b>Team:</b> <b>$219/mo</b> ($2,190/yr) · <b>20 seats</b> · <code>&lt;= 8</code> GPUs (8-GPU node = 4 seats) + all Studio pro capabilities.<br>• <b>Enterprise (Custom):</b> Custom datacenter GPU &amp; large-cluster licensing (<code>quantfunc@myndeer.net</code>).</td>
    </tr>
    <tr>
      <td align="left"><b>Ephemeral Cloud Containers &amp; Anonymous Device ID Privacy</b></td>
      <td align="left"><b>Authenticated flows only</b></td>
      <td align="left"><b>Cloud Lease (<code>QF_LICENSE_MODE=cloud_lease</code>):</b> Set alongside <code>QUANTFUNC_API_KEY</code> on stateless containers (AutoDL / RunPod / Modal) so temporary seats auto-release on expiry without consuming permanent unbind quota.<br><b>Anonymous Device ID (Zero OS Hostname):</b> QuantFunc <b>never</b> collects or transmits OS hostnames. During network-authenticated activation/trial/binding/renewal, only an anonymous GPU-hardware-derived UUID (printed locally as <code>[QuantFunc] Device ID: &lt;uuid&gt;</code>) is used so you can identify and unbind machines accurately in <a href="https://www.quantfunc.com/account">Account Portal</a>. Never sent on single-GPU free/community models. Zero inference telemetry.</td>
    </tr>
  </tbody>
</table>

Full policy: [`docs/NETWORK.md`](docs/NETWORK.md) · Changelog: [`CHANGELOG.md`](CHANGELOG.md) · Terms: [`LICENSE`](LICENSE) / [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · Security: [`SECURITY.md`](SECURITY.md)

---

## Recent Updates

### Engine 0.0.29 · Plugin 0.0.23

- **MiniMax-H3 FL2VA 4-Step Workflows (44 Total):** Added [`QuantFunc-MiniMaxH3-fl2va-4step.json`](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json) (single-stage `480p 1:1` = `640×640`) and [`QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json`](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json) (`2+2` progressive `768p 16:9` = `896×512 -> 1344×768` via `QuantFuncH3ProgressiveSampler` with 2D FP32 neural latent upscaling `1.5×`, `sharpness = 1`, zero-restart single-stream audio) targeting the newly published `minimax_h3_fl2va_4step_quantfunc_{int4,nvfp4}.safetensors` dual-loader checkpoints + 4-bit Video VAE (`minimax_h3_video_vae_36L_quantfunc_{int4,nvfp4}.safetensors`), `lcm` + `QuantFuncH3FlexScheduler` (`steps = "4"`, `schedule = "standard"`), bypassed `QuantFuncNativeLoRA` demo slot, and muted `Optional Face Refine` group (`42 -> 44` workflows).
- **Integer Step-Count Refinement Control (`refine_steps`, `qf_layout: 10`):** Replaced percentage-based `refine_step_pct` with intuitive integer `refine_steps` (`0–64`, `step = 1`) across all 13 DiT loaders (MOSS defaults to `1` / `first`, all other 12 loaders and all non-MOSS workflows keep `0` / `auto`), with exact session-start step-count translation (compatible with Engine `0.0.29` / `>= 0.0.28`, zero engine rebuild), legacy Python `refine_step_pct` compatibility, shared-loader Stage 1 / Stage 2 step splitting in `QuantFuncH3ProgressiveSampler` when users opt in, and automatic `qf_layout: 7/8/9 -> 10` frontend migration.
- **Plugin Attribution Code Forwarding (`QUANTFUNC_PLUGIN_CODE` / `QF_PLUGIN_CODE` & `qf_engine.set_plugin_code()` / `get_plugin_code()`):** Added validation-hardened, silent 8-character attribution code forwarding over HTTP header (`X-QF-Plugin-Code`) across authenticated licensing and envelope requests (`Engine 0.0.29` / `Plugin 0.0.23`), with bidirectional `40B`/`48B` `QFAuthConfig` ABI compatibility across `Engine 0.0.28` and `Engine 0.0.29`, and automatic silent ignore for empty or invalid values.
- **Workstation / Pro GPU Seat-Protection Pre-Check (`has_pro_card`):** Added hardware-class pre-check on sealed model envelope requests so Personal subscriptions on workstation/pro GPUs are rejected cleanly before binding a machine seat, with zero OS hostname or GPU model PII transmission.
- **Engine `0.0.29` Runtime Stability & ABI v17 Compatibility:** Targets Engine `0.0.29` across `SM75` / `SM86` / `SM89` / `SM120` (Linux & Windows, CUDA 12/13, frozen ABI v17), incorporating cross-SM inference stability and spatial consistency improvements while remaining backward compatible with `Plugin 0.0.22` and `SDK 0.1.9`.

### Engine 0.0.28 · Plugin 0.0.22

- **Universal High-Speed Text Encoder (`QuantFuncFastCLIP` — 7 Native Architectures, 4-SM Verified `1.87×–29.41×`) & Offline Converter:** Native acceleration across **7 native text-encoder architectures** (`Qwen3-4B/8B`, `Qwen3-VL-4B/8B/32B`, `Qwen2.5-VL-7B`, `Mistral-Small-3.1-24B`, `Llama-3-8B`, `Gemma-3-12B`, `Gemma-4-12B/31B`, `UMT5-XXL`, with transparent ComfyUI fallback for `Qwen3.5-9B` etc.) with INT8 attention, selectable precision (`NVFP4` / `INT8 ConvRot` / `A8W4`), optional sparse attention (`off` / `balanced` / `fast`), 6 GB+ streaming (`1.11–1.39 GiB` 6 GB delta peak, 0-OOM), and offline conversion (`scripts/qf_clip_convert.py`) — verified **`1.87×–29.41×`** across SM75 / SM86 / SM89 / SM120 (`Gemma3-12B` `881.2 ms` on T4 vs Stock OOM).
- **LTX-2.5 Full 3-VAE Native FastVAE (`13/13` Coverage) & 4-SM Native `LatentResizer3D`:** Added full native acceleration inside **`QuantFuncFastVAE`** for LTX-2.5 Video NA, Video Conv, and 48 kHz Audio VAE (+ HiFi-GAN BWE, tiled decode, pure-wire `parallel_config`: **`1.26×–1.43×`** verified on SM86 A10 `<= 5,632 MiB`; SM75/SM89/SM120 3-VAE timings pending final benchmark), plus unified 4-SM native 2D/3D latent upscaling (`QuantFuncH3LatentUpscale` supports `1.5×`/`2.0×`, with all 3 ComfyUI double-sampling workflows defaulting to 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` at `1.5×` [`896×512 -> 1344×768`] and 3D `2.0×` optionally selectable).
- **Modular Multi-GPU (`QuantFuncMultiGPUConfig`):** Pure-wire multi-GPU parallel inference across MiniMax-H3, LTX-2.5, Wan 2.2, all 5 video super-resolution / 4K upscalers, `QuantFuncFastVAE`, `QuantFuncH3LatentUpscale`, and `QuantFuncRegionRefine` (`auto`, `ulysses_sp`, `cfg_parallel`, `stage_split`) with multi-rank VRAM reclaim — delivering up to **`1.6–1.8×`** on consumer GPUs without NVLink (verified **`1.85×`** MiniMax-H3 FL2VA, **`1.27×`** PS-SR `47.00 dB`, and **`1.15×`** Face Refine v2 `99.0 dB` on `2× L40S`).
- **5 Native Video Super-Resolution & 4K Upscalers (6 New Workflows, 42 Total):** Shipped **NVIDIA `Open-H3-Regenerate`** (`2K` / `2K-IC` / native spatial-tiled `4K`, verified SM120/SM89/SM86: **`1.74×`** warm / **`1.67×`** cold SM120 / **`1.57×`** warm [`1.44×` cold, `73.93 s` vs `115.97 s`, `25.78 dB` PSNR / `0.8962` SSIM / `0.054` LPIPS, 48 GB 2-tile VAE decode, 6 GB `4.78 GiB` delta / `5.75 GiB` total 0-OOM] SM89 / `226.39 s` 0-OOM SM86; SM75 `UNVERIFIED:` — Stock OOMs and T4 exceeds 40m cap), **`PS-SR`** (`fast` / `quality`, **`1.90×`** SM120 / **`2.02×`** SM89, **`40.70 dB`** single-GPU / **`47.00 dB`** `2× L40S`, 0-OOM SM86/SM75), **`SeedVR2`** (`3B` / `7B` / `7B-sharp`, **`2.63×`** SM120 / **`2.72×`** SM89 / **`1.09×` warm (`1.38×` cold)** SM86 / `96.74 s` 0-OOM SM75, 4/4 SM 6 GB `4.83–5.55 GiB` PASS), **`RelayVSR`** (`x2` / `x4`, `x4` **`1.32×–1.57×` warm / `1.75×–8.12×` cold** across 4/4 SMs, up to **`47.03 dB`** PSNR), and **`FlashVSR` / `FlashVSR+`** (`tiny_long` / `full` + native `TCDecoder`, **`7.98×`** SM120 / **`4.66×`** SM89, 0-OOM SM86/SM75) with `2k`/`4k` presets and lossless audio/RGBA pass-through.
- **0.0.22 Hotfix — Explicit Refinement Controls (`qf_layout: 9`), `QuantFuncFastCLIP` + Stock `CLIPLoader` (MiniMax-H3 NVFP4 / MOSS GPTQ), 2D Latent Upscaler (`1.5×`), 4-bit H3 Video VAE & Dual-Loader Workflows (42 Total):** Added `refine_step_pct` / `refine_step_anchor` across all 13 DiT loaders (MOSS defaults to `5.0` / `first`, automatic `qf_layout: 7/8 -> 9` migration, `< 0.0.28` version gate); slimmed `QuantFuncFastCLIP` UI to 5 widgets, migrated 24 non-MOSS/non-MiniMax CLIP workflows from `CLIPLoader` to `QuantFuncFastCLIP` (with `torch.inference_mode()` safety, real host embedding lookup, and `<SM120` NVFP4 ComfyUI fallback), and standardized all 12 MiniMax-H3 / FaceRefine / OpenH3 workflows on stock `CLIPLoader` with `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`; configured all 3 MiniMax-H3 double-sampling workflows with 2D `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors` & `1.5×` default (`896×512 -> 1344×768`, with selectable `KSamplerSelect`: `res_multistep` on 4-step [`simple` single-stage / `standard` double-sampling] and `lcm` on Flex 6-step); added native fail-closed routing (plus `I8` secondary scale validation and shared auth forwarding) for sealed & unsealed 4-bit MiniMax-H3 Video VAEs in `QuantFuncFastVAE` / `QuantFuncH3VAE`; upgraded the 6 MiniMax-H3 video workflows, `QuantFunc-FaceRefine-Video.json`, and 2 MOSS-Image workflows (4 steps, `CFG 1.0`) to active `INT4` + muted SM120 `NVFP4` dual-loaders and 4-bit Video VAE; and retired the 2 delisted `fl2va-4step` workflows (`44 -> 42`).
- **Face Refine v2 (`QuantFuncFaceDetect` / `QuantFuncRegionRefine`):** Upgraded with multi-person 1:1 reference-image identity lock, far-field small-face adaptive refinement, RePaint stitching, 15-widget `QuantFuncRegionRefine` UI (`refine_mode`, `face_id_model`), and multi-GPU scheduling (`1.15×` on `2× L40S`) with zero single-GPU regression (`mode: 2` zero overhead when muted).
- **Plan A Licensing, Cloud Lease, Anonymous Device ID, Cloudflare R2 Signed-Manifest Updater, Agent Skills, FLUX.2 Klein 9B (4-SM Verified) & Compliance:** Migrated official engine binary distribution to **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** — **Live now (`v0.0.28`)**: cryptographically signed single-file release pointer verified offline against pinned release public keys, strict anti-downgrade protection, strong-ETag HTTP Range resume (206 Partial Content), whole-file SHA-256, `--mirror auto|global|cn`, `--source auto|r2|cn`, `--version` verified rollback, and `--print-gpu-id`; **Coming soon (next release)**: Windows Authenticode code signing co-verified by **Google Cloud & SSL.com** (`MYNDEER LLC` + RFC 3161 timestamp, automatically enforced via native Win32 `WinVerifyTrust` once flipped on in the signed manifest — no client update required), alongside standalone AI Agent Skills ([`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md), [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md)) and [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md); updated **`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference** to **Plan A weighted GPU seats** (`1 seat = up to 2 GPUs`; automatic **7-day keyless GPU trial**; **Free `$0`** / **Personal `$12/mo` (`$120/yr`) 1 seat `<= 2` consumer GPUs incl. T4** / **Studio `$69/mo` (`$690/yr`) 6 seats `<= 4` GPUs + 4-SM pro cards + 30-day offline slot lock** / **Team `$219/mo` (`$2,190/yr`) 20 seats `<= 8` GPUs** / **Enterprise Custom**), `QF_LICENSE_MODE=cloud_lease`, and anonymous GPU-hardware-derived `[QuantFunc] Device ID` identification with zero OS hostname collection (while single-GPU official weights, legacy free 4-bit, and 4 strictly non-commercial families remain permanently free & 100% offline with zero API key); added runtime step-level refinement, verified **`FLUX.2 Klein 9B`** across all 4 SM generations (**`2.04×`** T4 / **`1.99×`** A10G / **`3.32×`** L40S / **`23.46×`** SM120) and 4-bit DiT block speedups (`1.41×–2.12×` vs `INT8 ConvRot`), and published complete disclosures in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### Engine 0.0.27 · Plugin 0.0.21

- **7 New Diffusion Model Families (13 Total):** Added full native support across SM75/SM86/SM89/SM120 for **FLUX.2** (Klein 4B/9B & Dev 32B), **FLUX.3 Image** (5.6B Base & Distilled), **Qwen-Image / Qwen-Image-Edit 60L** (`2512`/`2511`/`2509`/Layered), **Wan 2.2 ONLY** (A14B T2V/I2V dual experts & TI2V-5B 48ch), **Ideogram 4.6 dev** (12-step CFG-free + `QuantFuncIdeogram46Scheduler`), **Z-Image** (Turbo/Base/Omni with `refs_speedup`), and **FIBO 2.0** (`dev` + `edit-turbo`), shipped with **16 new generation + 2 standalone FaceRefine workflows (38 total)**.
- **Standalone & In-Workflow FaceRefine Post-Processing, Far-to-Close Consistency, FP32 2D/3D Upscaler & Zero-Restart Progressive H3 Sampling:** Added decoupled **`QuantFuncFaceDetect`** (`2.5g_bnkps.onnx` SCRFD-2.5G ONNX recommended, hard-cut `shot_cut_detect`, 5-point geometry gate, zero auto-download) -> **`QuantFuncRegionRefine`** (no redundant `enabled` switch, zero-copy empty-track pass-through, `adaptive_denoise`, same-video & optional `ref_images` `identity_anchor`, temporal chunking) shipped both as two standalone post-processing workflows (`QuantFunc-FaceRefine-Video.json` & `QuantFunc-FaceRefine-Image.json`) and as an optional default-muted (`mode: 2`) single-chain group inside the 8 MiniMax-H3 video workflows (reusing all existing loaders/VAEs/audio, leaving the other 28 generation workflows untouched); upgraded **`QuantFuncH3LatentUpscale`** to full **FP32** with automatic **2D/3D** checkpoint support and `sharpness = 1`; added **`QuantFuncH3ProgressiveSampler`** for single-stream zero-restart audio double-sampling across all 4 MiniMax-H3 double-sampling workflows (`2+2` 4-step and `3+3` Flex 6-step); and upgraded the 4-step workflows to `euler` + `QuantFuncH3FlexScheduler` (`curved_4step`).
- **Unified 5-Control Runtime Acceleration Across All 13 Loaders (`qf_layout=7`):** Every video and image loader now exposes the full set of per-run acceleration controls (`attention_backend`, `sparse_attn`, `step_cache`, `block_cache`, and `quality_enhance`, with `step_cache` and `block_cache` defaulting to `0.0` for lossless fidelity and adjustable on demand without reloading weights), paired with automatic `qf_layout=6 -> 7` migration across all 38 shipped workflows.
- **Universal Fast VAE (`QuantFuncFastVAE`):** Added **`QuantFunc Universal Fast VAE`** (`QuantFuncFastVAE`) with a single `vae_name` picker and built-in default optimal acceleration recipe across 37/38 workflows (accelerating MiniMax-H3 video & image VAEs plus 2D & 3D Conv-ResNet VAEs: `flux2-vae`, `ae.safetensors`, `qwen_image_vae`, `wan_2.1_vae`, `wan2.2_vae` for decode and encode with automatic format detection and transparent fallback), while preserving legacy **`QuantFunc Fast VAE`** (`QuantFuncH3VAE`) for backward compatibility.
- **Dual-Transformer Zero-Stall Weight Handoff:** Automatic warm-cache coordination and last-step VRAM handoff for multi-transformer pipelines (such as Wan 2.2 14B High+Low experts), eliminating redundant disk reloads when switching transformers within one run.
- **Zero Background Auto-Pull & One-Command `update.py`:** Removed all startup/background engine download threads; added standalone cross-platform `update.py` (`--check`, `--dry-run`, `--engine-only`, `--git-only`, `--source`, `--base-url`, `--allow-private-mirror`, `--cuda`, `--sm`, `--force`, `--json`) with strict HTTPS/SSRF hardening, dual-stack IPv4 fallback, and atomic writes.
- **Expanded Checkpoint & LoRA Converters:** Extended `scripts/qf_checkpoint_convert.py` (all 13 Transformer families + 4D/5D Conv-ResNet VAE `int8_tensorwise` + `--verify`) and `scripts/qf_lora_convert.py` across all new model families.

<details><summary>Earlier releases &amp; third-party attribution (see CHANGELOG.md)</summary>
  <ul>
    <li><strong>Engine 0.0.26 · Plugin 0.0.20:</strong> Faster multi-SM kernels, parallel cold loading with ComfyUI progress bar and HDD rotational prefetch guard, universal <code>&gt;=90%</code> VRAM utilization across 6–24 GB cards, Windows warm-start WDDM margin &amp; <code>POST /free</code> reclaim, high-rank <code>&gt;512</code> LoRA support, one-switch <code>refs_speedup</code> &amp; standalone <code>QuantFuncConditionSelect</code>, and 4-step MiniMax-H3 (<code>1+3</code>) workflows with <code>qf_layout=6</code> migration.</li>
    <li><strong>Engine 0.0.25 · Plugin 0.0.14–0.0.19:</strong> Switched all 8 MiniMax-H3 video workflows to official <code>Comfy-Org/MiniMax-H3</code> <code>INT8 ConvRot</code> + LightX2V 4-step LoRAs (<code>0.0.19</code>); unified <code>pinned_memory=False</code> default across all 6 loaders &amp; 20 workflows plus <code>QF_AUTO_UPDATE=0</code> offline control (<code>0.0.18</code>); added standalone <code>scripts/qf_checkpoint_convert.py</code> (<code>0.0.17</code>); instant on-demand <code>QuantFunc Fast VAE</code> (<code>QuantFuncH3VAE</code>, <code>0.0.15</code>–<code>0.0.16</code>); added <strong>MOSS-Image</strong> &amp; <strong>MiniMax-H3-Image</strong>, <code>11/11</code> zero-OOM <code>5.5 GiB</code> runs, Windows RTX 5060 Ti speedups (up to <strong>1.83×</strong>), and cleaner LTX-2.5 audio (<code>0.0.14</code>).</li>
    <li><strong>Engine 0.0.24 · Plugin 0.0.13:</strong> Native 4-SM support for official ComfyUI <code>INT8 ConvRot</code>, <code>A8W4</code> (Mixed &amp; Asymmetric), and SM120 <code>NVFP4</code> across 4 model families (<strong>1.09×–4.26×</strong> E2E, up to <strong>−11.0 GiB</strong> VRAM, <strong>17/17 GEMM</strong>, <strong>48/48 attention</strong>), <strong>100% offline with zero API key</strong>; verified <strong>6 GB+ low-VRAM streaming</strong> (<code>2.19–3.61 GiB</code> across Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV); backward compatible with Plugin <code>0.0.08</code>–<code>0.0.12</code> &amp; SDK <code>0.0.08</code>.</li>
    <li><strong>Engine 0.0.23 · Plugin 0.0.12:</strong> Integrated native <code>QuantFuncH3LatentUpscale</code> (<code>LBH 2D v1</code> pure-latent upscaler + <code>two_stage_sharp</code>), transparent post-decode clarity restoration, and improved timestep conditioning precision.</li>
    <li><strong>Plugin 0.0.11:</strong> Added <code>QuantFuncVideoResolution</code> &amp; <code>QuantFuncH3FlexScheduler</code> across all video workflows.</li>
    <li><strong>Plugin 0.0.10:</strong> Unified <code>sparse_attn</code> presets (<code>off</code> / <code>quality</code> / <code>balanced</code> / <code>fast</code>) across SM75–SM120.</li>
    <li><strong>Third-Party Attribution:</strong> <code>qf_h3_latent_upscaler.py</code> adapted from <a href="https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler">LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler</a> (MIT License, Copyright (c) 2026 LBH-123-AI); weights Apache-2.0.</li>
  </ul>
</details>

## Third-Party Model Licenses & Non-Affiliation Notice

- **Code Only — No Bundled Restricted Weights & Full Notices:** `ComfyUI-QuantFunc` provides local inference, loader, and acceleration code only; it does not bundle or redistribute restricted third-party model weights. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full upstream attributions (`PS-SR`, `Open-H3-Regenerate`, `LBH-123-AI Latent Upscaler`, `SeedVR2`, `RelayVSR`, `FlashVSR`, `TCDecoder`, and `InsightFace`).
- **Free Access to Strict Non-Commercial & Legacy 4-bit Weights (`$0`, Zero Subscription):** Single-GPU official weights, community-standard / legacy free 4-bit checkpoints (**Krea-2** & **LTX-2.5**), and 4-bit builds of the 4 strictly non-commercial upstream model families (**Ideogram 4.6 dev**, **Bria FIBO 2.0 / 1.5**, **Qwen-Image-2.1**, **FLUX.2 `[dev]` / `[klein] 9B`**, plus **FLUX.1 `[dev]` / `Kontext-dev`**) are **100% FREE (`$0`), offline, with zero subscription, zero hostname collection, and zero API key required**, subject to each upstream model's license terms (commercial users must comply with each upstream license). Paid subscriptions (**`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference**) apply only to commercially eligible Pro 4-bit models (such as **MiniMax-H3** and **MOSS-Image**, plus upcoming Pro 4-bit builds for revenue-threshold **FLUX.3 Image**) and multi-GPU (`world_size > 1`) workloads.
- **Complete Upstream Model License Matrix:**
  - **Strict Non-Commercial Upstream Models (4 Core Families)** *(QuantFunc INT4 FREE `$0`, no subscription, never paywalled; subject to upstream non-commercial terms — commercial use requires separate authorization directly from the upstream rightsholder)*: **Ideogram 4.6 dev** (Ideogram 4.6 Non-Commercial License; Official BYO), **Bria FIBO 2.0 / 1.5** (Bria FIBO Non-Commercial License), **Qwen-Image-2.1** (Qwen Research License), and **FLUX.2 `[dev]` / FLUX.2 `[klein]` 9B** (along with legacy **FLUX.1 `[dev]` / `Kontext-dev`**, FLUX `[dev]` Non-Commercial License).
  - **Revenue-Threshold Community-Licensed Models** *(commercial-eligible under each upstream threshold and compliance clause)*: **FLUX.3 Image** (FLUX Kommunity License, `<$5M` revenue threshold), **MiniMax-H3 / MiniMax-H3-Image** (MiniMax-H3 Community License `<$20M` threshold plus EU/UK/KR/US geographic & compliance terms), **LTX-2.5** (LTX-2 Community License, `<$10M`/yr threshold — legacy QuantFunc INT4 FREE `$0`), and **Krea-2** (`<$1M`/yr revenue and `<50` seats threshold — legacy QuantFunc INT4 FREE `$0`).
  - **Permissive Apache-2.0 Models**: **MOSS-Image**, **FLUX.2 [klein] 4B**, **Qwen-Image / Qwen-Image-2512 / Qwen-Image-Edit-2511**, **Wan 2.2**, **Z-Image**, **PS-SR**, **SeedVR2**, **RelayVSR**, and **FlashVSR**.
  - **InsightFace Pretrained Weights (`qf_face_detect.py` / `qf_face_id.py` / `qf_region_refine.py`)**: InsightFace source code is **MIT**, whereas default pretrained ONNX weights (`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only**; commercial production deployments must obtain upstream licensing, substitute commercially licensed weights, or use the built-in 256-D OKLab Torso / order modes.
- **Non-Affiliation:** `ComfyUI-QuantFunc` and QuantFunc are not affiliated with, endorsed by, or sponsored by any of the above third-party model or tool providers (including **Ideogram AI, Inc.**). All third-party product names, model names, and trademarks belong to their respective owners.

## Community

[Discord](https://discord.gg/jCp9TpFWcn) · [Website](https://www.quantfunc.com/) · [Docs](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [Methodology](https://www.quantfunc.com/methodology) · [Engine Releases](https://releases.quantfunc.com) · [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [License](LICENSE)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
