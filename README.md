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
  <a href="#supported-model-families">Models (45 · 21 Families)</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#visual-quality">Visual Quality</a> &nbsp;·&nbsp;
  <a href="#supported-formats--models">Formats</a> &nbsp;·&nbsp;
  <a href="#minimax-h3-workflows">Workflows</a> &nbsp;·&nbsp;
  <a href="#network-offline-mode--terms">Offline &amp; Terms</a>
</p>

---

# ComfyUI-QuantFunc

## Highlights

Native C++/CUDA diffusion inference engine for ComfyUI — **zero Python model dependencies**, full **SM75 / SM86 / SM89 / SM120** coverage (Linux & Windows, CUDA 12/13), supporting **45 models across 21 families** (**14 diffusion families · 28 models** + **7 native SR/VSR/4K architectures · 17 models**), plus **14/14 native FastVAE**, **12 named FastCLIP text encoders (7 native architectures)**, and **49 ready-to-run workflows**.

| Area | Verified Headline Data | Key Highlights |
|---|---|---|
| **`QuantFunc INT4 v3`** *(New Algorithm & Kernels)* | **`1.41×–2.12×`** DiT blocks vs `INT8` · **`1,007.5 TFLOPS`** GEMM (`36/36`) · **`1,065 TFLOPS`** Attn (`48/48`) | Unified 4-SM checkpoint; matches/beats SM120 `NVFP4`; **legacy `INT4 v2` deprecated** |
| **45 Models · 21 Families (E2E)** *(28 Diffusion + 17 SR/VSR/4K)* | Up to **`14.5×`** (`SM75`) / **`23.46×`** (`Klein 9B`) · **`1.09×–4.26×`** on official `INT8` / `A8W4` / `NVFP4` | 33B MiniMax-H3 in **`13.8–14.6 GiB`**; up to **`−13.5 GiB`** VRAM; **`6 GB+`** zero-OOM |
| **12 FastCLIP & 14/14 FastVAE** | **`1.87×–29.41×`** FastCLIP (`7` native archs, 4-SM) · **`14/14`** FastVAE (`LTX-2.5` 3-VAE `1.26×–1.43×` SM86) | `Gemma3-12B` **`881 ms`** zero-OOM on T4; `6 GB` streaming (`1.11–1.39 GiB`) |
| **7 SR / VSR / 4K (17 Models) & Multi-GPU** | **`1.32×–7.98×`** VSR/4K (`Open-H3 4K` / `PS-SR` / `SeedVR2` / `RelayVSR` / `FlashVSR` / `Kandinsky ImageSR 2.0` / `Kandinsky 6.0 VSR 2.0`) · **`1.85×`** (`2× L40S`) | `6 GB+` streaming zero-OOM + Face Refine v2 + 4-SM `LatentResizer3D` |
| **Offline-First & Signed R2 Delivery** | **`0`** startup calls · **`$0`** forever-free offline single-GPU official formats | Signed `releases.quantfunc.com` manifest + SHA-256 *(Google Cloud & SSL.com Windows Authenticode: Coming soon)*; **7-day keyless trial** for Pro 4-bit & Multi-GPU |

<a id="quantfunc-int4-v3"></a>

### `QuantFunc INT4 v3` — Next-Generation Algorithm & Native Kernel Breakthrough

- **Pure-INT4 Breakthrough (`QuantFunc INT4 v3`):** Unified 4-SM checkpoint (`SM75` / `SM86` / `SM89` / `SM120`) eliminates legacy auxiliary-branch overhead — **`1.41×–2.12×`** 4-bit DiT block speedup vs `INT8 ConvRot`, **`1,007.5 TFLOPS`** GEMM (`36/36`), and **`1,065 TFLOPS`** quantized attention (`48/48`, **`1.75×`** vs ComfyUI `INT8` / **`5.33×`** vs SDPA) at near-lossless `INT8 ConvRot`-level fidelity.
- **Legacy `QuantFunc INT4 v2` Deprecation:** Earlier first-generation **`QuantFunc INT4 v2`** checkpoints are **deprecated and will no longer be supported in upcoming releases** — all new and future 4-bit model weights ship exclusively in **`QuantFunc INT4 v3`**.
- **Instant Model Reuse:** Toggling `quality_enhance`, attention, caches, or LoRAs reuses loaded weights in place (only switching checkpoints or `pinned_memory` reloads).

---

<a id="quick-start"></a>

## Install & Update

> **Zero background auto-pull:** ComfyUI startup never downloads binaries or contacts the network. Engine `0.0.31` is installed or updated explicitly from **Cloudflare R2 (`https://releases.quantfunc.com/engine`)** with offline-verified signed manifests and whole-file SHA-256 checks.

### First-Time Install

1. Clone into `ComfyUI/custom_nodes`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   cd ComfyUI-QuantFunc
   ```
2. Install the verified native engine (`0.0.31`, auto-matches your GPU SM & CUDA 12/13):
   ```bash
   # Linux / standard Python
   python3 update.py --engine-only

   # Optional CN mirror preference (uses CN mirror when enabled in signed manifest, otherwise R2)
   python3 update.py --engine-only --mirror cn

   # Windows ComfyUI portable (run inside ComfyUI\custom_nodes\ComfyUI-QuantFunc)
   ..\..\..\python_embeded\python.exe update.py --engine-only
   ```
3. Restart ComfyUI — startup prints your anonymous Device ID (`[QuantFunc] Device ID: <uuid>`, matching [`https://www.quantfunc.com/account`](https://www.quantfunc.com/account); zero OS hostname). Place checkpoints in `ComfyUI/models/diffusion_models/` and drag in any of the **49 [example workflows](example_workflows/)** (copy [reference images](example_workflows/assets/README.md) to `ComfyUI/input` if used).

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
python3 update.py --engine-only --version 0.0.31
```

- **AI Agent Skills (one-prompt install & safe update):** Point Claude Code / Codex / Cursor at [`skills/quantfunc_install/SKILL.md`](skills/quantfunc_install/SKILL.md) (install + official CUDA 12/13 runtime check + isolated startup verification) or [`skills/quantfunc_update/SKILL.md`](skills/quantfunc_update/SKILL.md) (safe update + rollback).
- **Requirements & Full Guides:** NVIDIA GPU with **6 GB+ VRAM** (SM75 / SM86 / SM89 / SM120), Linux or Windows, CUDA 12/13 (zero `cuDNN 9.x`). See [`docs/RUNTIME_DEPS_INSTALL.md`](docs/RUNTIME_DEPS_INSTALL.md) (official CUDA 12/13 deps, custom mirrors, offline deployment) and [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

---

## Supported Model Families

### 1. All 14 Native Diffusion Generation Families

All **14 diffusion families** ship with dedicated native loaders (`QuantFunc*Loader`), automatic safetensors verification, `QuantFuncFastVAE` (`14/14`), `QuantFuncFastCLIP` (covering 7 native accelerated text encoder architectures + automatic fallback), and ready-to-run workflows in [`example_workflows/`](example_workflows/):

| Model Family | Key Variants & Tasks | ComfyUI Loader Node | Fast VAE & Fast CLIP |
|---|---|---|---|
| **FLUX.2** | **`Klein 4B`** / **`Klein 9B`** / **`Dev` (32B)** — T2I + Multi-Ref Edit + `refs_speedup` | `QuantFuncFlux2Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-4B/8B`, `Mistral-Small-3.1-24B`) |
| **FLUX.3 Image** | **`5.6B Base`** / **`Distilled`** — T2I + Multi-Ref Edit + `refs_speedup` | `QuantFuncFlux3Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |
| **MiniMax-H3** *(33B AV)* | **`Ref2VA`** & **`FL2VA`** (4-step & 6-step Flex, progressive double-sampling, Multi-GPU) | `QuantFuncH3Loader` | `QuantFuncFastVAE` (`minimax_h3_video_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-32B`) |
| **MiniMax-H3-Image** | T2I & Multi-Ref Image Editing (`refs_speedup`) | `QuantFuncH3ImageLoader` | `QuantFuncFastVAE` (`minimax_h3_image_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-32B`) |
| **MOSS-Image** | **`T2I`** / **`Edit`** (4-step & 20-step, Control adapter, `refs_speedup`) | `QuantFuncMOSSImageLoader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3.5-9B`, Phase 1 automatic ComfyUI fallback) |
| **LTX-2.5** *(22B AV)* | Audio-Video + 96-layer quantized Connectors, Multi-GPU | `QuantFuncLTXLoader` | `QuantFuncFastVAE` (**Full 3-VAE**: Video NA + Video Conv + 48 kHz Audio VAE & HiFi-GAN BWE) · `QuantFuncFastCLIP` (`Gemma-3-12B` / `Gemma-4-12B`) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | `2512` T2I, `Edit 2509` / **`2511`**, Layered (`refs_speedup`) | `QuantFuncQwenImageLoader` | `QuantFuncFastVAE` (`qwen_image_vae`) · `QuantFuncFastCLIP` (`Qwen2.5-VL-7B`) |
| **Qwen-Image-2.1** | T2I, RGBA transparent channel, single & multi-ref edit (`refs_speedup`) | `QuantFuncQwenImage21Loader` | `QuantFuncFastVAE` (`qwen_image_2.1_vae` · RGBA) · `QuantFuncFastCLIP` (`Qwen3-VL-8B`) |
| **Krea-2** | **`Turbo`** / **`Base`** T2I (single & two-stage) | `QuantFuncKrea2Loader` | `QuantFuncFastVAE` (`qwen_image_vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |
| **Wan 2.2** *(14B Dual-Expert)* | **`A14B` Dual High+Low Experts** (zero-stall handoff, T2V/I2V, Multi-GPU) & **`TI2V-5B`** *(Wan 2.2 only)* | `QuantFuncWan22Loader` | `QuantFuncFastVAE` (`wan_2.1_vae` / `wan2.2_vae`) · `QuantFuncFastCLIP` (`UMT5-XXL`) |
| **SCAIL-2** *(14B Animation & Replacement)* | **14B Video Animation** & **Character Replacement** (multi-ref, pose guide, binary identity masks, Multi-GPU; Engine `>= 0.0.31`) | `QuantFuncScail2Loader` | `QuantFuncFastVAE` (`wan_2.1_vae`) · `QuantFuncFastCLIP` (`UMT5-XXL`) |
| **Z-Image** | **`Turbo`** / **`Base`** / **`Omni`** Multi-Ref Edit (`refs_speedup`) | `QuantFuncZImageLoader` | `QuantFuncFastVAE` (`ae.safetensors`) · `QuantFuncFastCLIP` (`Qwen3-4B`) |
| **Ideogram 4.6 dev** | 12-step CFG-free T2I + Multi-Ref Edit + `QuantFuncIdeogram46Scheduler` (`refs_speedup`) | `QuantFuncIdeogram46Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-8B`) |
| **FIBO 2.0** | **`dev`** (50-step T2I + `text_render`) & **`edit-turbo`** (4-step, `refs_speedup`) | `QuantFuncFibo2Loader` | `QuantFuncFastVAE` (`flux2-vae`) · `QuantFuncFastCLIP` (`Qwen3-VL-4B`) |

### 2. All 7 Native Image & Video Super-Resolution & 4K Upscaling Architectures

Native **SM75 / SM86 / SM89 / SM120** execution with **`6 GB+`** zero-OOM streaming, modular Multi-GPU (`QuantFuncMultiGPUConfig`), and lossless RGBA / audio pass-through *(full 4-SM speedups, PSNR/SSIM & 6 GB peaks in [Benchmarks §6](#engine-0028-benchmarks))*:

| Super-Resolution / 4K Model | Supported Modes & Variants | ComfyUI Nodes & Workflows |
|---|---|---|
| **NVIDIA `Open-H3-Regenerate`** | **`2K`** / **`2K-IC`** / **Native `4K`** (`3840×2160`) spatial-tiled regeneration + 4-SM **`LatentResizer3D`** | `QuantFuncOpenH3Regenerate` · [2K-IC](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [Native 4K](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json) |
| **`PS-SR`** | **`fast`** (1-step) / **`quality`** (4-step Base+Draft) dual-mode video super-resolution | `QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale` · [PSSR Video Upscale](example_workflows/QuantFunc-PSSR-VideoUpscale.json) |
| **`SeedVR2`** | **`3B`** / **`7B`** / **`7B-sharp`** one-step video & image diffusion upscaler | `QuantFuncSeedVR2*` · [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) |
| **`RelayVSR`** | **`x2`** / **`x4`** sparse-keyframe video super-resolution | `QuantFuncRelayVSR*` · [RelayVSR 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) |
| **`FlashVSR` / `FlashVSR+`** | **`tiny_long`** / **`full`** + native **`TCDecoder`** | `QuantFuncFlashVSR*` · [FlashVSR 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) |
| **`Kandinsky ImageSR 2.0`** *(Engine `>= 0.0.31`)* | **`Base 4B`** & **`Flash 2B`** single-step (`x1` / `x2` / `x4`, creativity `0–8`, lossless RGBA) | `QuantFuncKandinskyImageSR*` · [ImageSR 2.0](example_workflows/QuantFunc-Kandinsky-ImageSR-2.0.json) · [ImageSR Flash](example_workflows/QuantFunc-Kandinsky-ImageSR-2.0-Flash.json) |
| **`Kandinsky 6.0 Video SR 2.0`** *(Engine `>= 0.0.31`)* | **2-step Distilled** & **Teacher** + **`KVAE-3D`** + optional **3D Latent Upscaler** (`2x` / `2.25x` / `4x`, rational FPS & audio sync) | `QuantFuncKandinskyVideoSR*` · [Kandinsky 6.0 VSR 2.0](example_workflows/QuantFunc-Kandinsky-6.0-VSR-2.0.json) |

### 3. Universal Engine Modules (New in Engine 0.0.28)

| Module | Coverage & Key Controls | Verified Highlight *(details in [§6](#engine-0028-benchmarks))* |
|---|---|---|
| **`QuantFuncFastCLIP`** | **7 native architectures** (`Qwen3`/`Qwen3-VL`, `Qwen2.5-VL`, `Mistral`, `Llama`, `Gemma-3/4`, `UMT5-XXL`; auto fallback for others), `INT8` / `A8W4` / `NVFP4`, sparse attn, `scripts/qf_clip_convert.py` | **`1.87×–29.41×`** across 4 SMs; `Gemma3-12B` **`881 ms`** zero-OOM on T4; `1.11–1.39 GiB` 6 GB streaming |
| **`QuantFuncFastVAE`** | Single `vae_name` picker across **14/14** families incl. **LTX-2.5 full 3-VAE** (Video NA/Conv + 48 kHz Audio & HiFi-GAN BWE), tiled decode, `parallel_config` | **`1.26×–1.43×`** LTX-2.5 3-VAE on SM86 (`<= 5,632 MiB`); SM75/89/120 combined 3-VAE pending |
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
      <td align="left">All 14 families (MiniMax-H3, MiniMax-H3-Image, LTX-2.5 + Connectors, Krea-2, Qwen-Image-2.1, MOSS-Image, FLUX.2, FLUX.3, Qwen-Image / Qwen-Image-Edit 2511 (60L), Wan 2.2, SCAIL-2, Ideogram 4.6 dev, Z-Image, FIBO 2.0)</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>A8W4 ConvRot</code></b> <i>(Mix & Asym)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">All 14 families (automatic per-layer format detection)</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ Native</td>
      <td align="left">All 14 families (Blackwell SM120 native FP4 execution)</td>
    </tr>
  </tbody>
</table>

> **Need canonical `INT8 ConvRot` (or 4D/5D VAE `int8_tensorwise`) from BF16/FP16/FP32, FP8, or community INT8?** Use the standalone converter [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py) ([Guide →](docs/checkpoint-convert.md)) — supports zero-`torch` `--inspect`, all 13 Transformer families + LTX connectors + Conv-ResNet & H3 VAEs (SCAIL-2 official weights load directly via `QuantFuncScail2Loader`), lossless dialect normalization, and `--verify`.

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
| [FL2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json) | First/last-frame video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), 4 steps, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json) | Two-stage 2+2 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 2 steps at 672x384, pure-latent `2.0x` 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `auto` dtype (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) and `nearest-exact` fallback, and 2 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_fl2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); First frame is enabled by default and Last frame is bypassed (`mode: 4`) |
| [FL2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json) | First/last-frame video with audio (QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json) | Two-stage 3+3 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 3 steps at 672x384, pure-latent `2.0x` 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `auto` dtype (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) and `nearest-exact` fallback, and 3 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_fl2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step.json) | Reference-image video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), 4 steps, `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json) | Reference-image two-stage 2+2 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 2 steps at 672x384, pure-latent `2.0x` 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `auto` dtype (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) and `nearest-exact` fallback, and 2 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_ref2va_4step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` (pre-fused), `lcm` + `QuantFuncH3FlexScheduler` `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |
| [Ref2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json) | Reference-image video with audio (QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE `minimax_h3_video_vae_36L_quantfunc_int4.safetensors` + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json) | Reference-image two-stage 3+3 progressive generation via `QuantFuncH3ProgressiveSampler` (zero-restart single-stream audio, selectable `KSamplerSelect` default `lcm` + optional `sigmas` auto-fallback) with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 3 steps at 672x384, pure-latent `2.0x` 3D neural upscaling via `QuantFuncH3ProgressiveSampler` / `QuantFuncH3LatentUpscale` at `sharpness = 1` with `auto` dtype (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) and `nearest-exact` fallback, and 3 steps at 1344x768, QuantFunc 4-bit `INT4` `minimax_h3_ref2va_6step_quantfunc_int4.safetensors` + muted SM120 `NVFP4` dual-loader + direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`, `lcm` + `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown + `standard`, `QuantFuncFastVAE` 4-bit Video VAE + muted SM120 `NVFP4` option, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on, `refs_speedup` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |

**Double-Sampling 3D/2D Neural Upscaler:** Download [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) (Apache-2.0, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/`. Both `QuantFuncH3ProgressiveSampler` (used in all 4 MiniMax-H3 double-sampling workflows — 4-step `2+2` and Flex 6-step `3+3` — for zero-restart single-stream audio) and standalone `QuantFuncH3LatentUpscale` use **`auto`** dtype by default (**BF16** on RTX 30-series and newer GPUs, **FP32** on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`), auto-detect both **3D** and **2D** safetensors checkpoints, support **`2.0×` / `1.5×`** scaling (all 4 double-sampling workflows default to 3D **`2.0×`** `672×384 -> 1344×768`; 2D `1.5×` remains optionally selectable), default to `sharpness = 1` (zero VAE decode/encode; post-decode clarity restoration runs automatically), and fall back to `nearest-exact` when `upscale_model` is `none`. [All example workflows →](example_workflows/)

**In-Workflow Muted & Standalone Face / Region Refinement (`QuantFuncFaceDetect` -> `QuantFuncRegionRefine`):** All **8 MiniMax-H3 video generation workflows** include a blue **`Optional Face Refine`** group muted by default (`mode: 2` — zero extra cost on normal runs) that directly reuses the workflow's already-loaded model, `QuantFuncFastVAE`, conditioning, and audio (zero duplicate loaders); right-click the group -> **Set Group Nodes to Always** (or press `Ctrl+M`) to produce a side-by-side `_face_refined` video (fix the upstream seed to reuse the cached generation without re-running diffusion). All other 30 generation workflows stay untouched, and two standalone post-processing workflows remain available for files already on disk: [`QuantFunc-FaceRefine-Video.json`](example_workflows/QuantFunc-FaceRefine-Video.json) (`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> QuantFuncSaveVideo`, preserving source `fps` and audio track in 8-bit BT.709 H.264 + AAC output (mono/stereo preserved when audio is present); default `QuantFuncH3Loader` Ref2VA 4-step INT4 + muted SM120 NVFP4 dual-loader & 4-bit Video VAE, swappable to 6-step Flex / Wan 2.2 / LTX-2.5) and [`QuantFunc-FaceRefine-Image.json`](example_workflows/QuantFunc-FaceRefine-Image.json) (`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`, lossless RGBA alpha; default `QuantFuncH3ImageLoader`, swappable to MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0). Download pure ONNX detector [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx) (~3.3 MB SCRFD-2.5G; fallback `det_2.5g.onnx` and optional ArcFace `w600k_mbf.onnx` in [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip); zero automatic downloads; legacy `.pt` files use local trusted pickle loading) and place it in `ComfyUI/models/facedetection/2.5g_bnkps.onnx` (and `w600k_mbf.onnx` in `ComfyUI/models/insightface/` if used). **InsightFace License Notice:** InsightFace source code is MIT-licensed, whereas its default pretrained ONNX weights (`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only**; commercial production deployments must obtain upstream licensing, substitute commercially licensed weights, or use the built-in 256-D OKLab Torso / order modes. Includes hard-cut per-shot isolation (`shot_cut_detect`), adaptive sharpness-aware denoise (`adaptive_denoise`), same-video close-up & optional `ref_images` identity anchoring (`identity_anchor`), and temporal chunking (`chunk_frames`/`overlap_frames`).

**Universal Fast VAE Across All 42 FastVAE Workflows (14/14 Model Families + 2 Open-H3 Regenerate), `QuantFuncFastCLIP` (40 Workflows) + Stock `CLIPLoader` (MOSS GPTQ) & Dual-Loader INT4 / SM120 NVFP4:** All 10 MiniMax-H3 workflows (8 video + 2 image), both Open-H3 Regenerate workflows (2K-IC + Native 4K), LTX-2.5 (Video + 48 kHz Audio VAEs), SCAIL-2 (2 video workflows), both standalone FaceRefine workflows, MOSS-Image, Krea-2, Qwen-Image-2.1, and all 16 v0.0.27 workflows wire **QuantFunc Universal Fast VAE** (`QuantFuncFastVAE`) — a single `vae_name` dropdown just like stock `VAELoader` with the built-in default optimal acceleration recipe matching `QuantFuncH3VAE` (zero manual tuning, plus optional pure-wire `parallel_config`); only MiniMax-H3 audio VAE remains on stock `VAELoader`. All **40** CLIP-bearing workflows (including LTX-2.5 `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`, SCAIL-2, Krea-2, and all **14** MiniMax-H3 / H3-Image / FaceRefine / OpenH3 workflows using `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) wire **QuantFunc Fast CLIP** (`QuantFuncFastCLIP` — natively accelerating supported quantized checkpoints while transparently falling back for official BF16/FP8); only the **2** MOSS-Image workflows stay on stock `CLIPLoader` for GPTQ `qwen3.5_9b_w4a8_gptq.safetensors` (the 7 VSR/SR/PSSR workflows have no CLIP loader). All 8 MiniMax-H3 video workflows and `QuantFunc-FaceRefine-Video.json` default to QuantFunc 4-bit **INT4** DiT (`SM75` / `SM86` / `SM89` / `SM120`) and the 4-bit standard Video VAE (`minimax_h3_video_vae_36L_quantfunc_int4.safetensors`, with optional lightweight fast VAE `minimax_h3_fast_vae_24L_quantfunc_int4.safetensors`), plus a default-muted (`mode: 2`) **SM120 NVFP4** sibling group carrying full download metadata (RTX 50 / SM120 users can simply pick the `_nvfp4.safetensors` file directly in the wired left dropdown with zero rewiring), and keep `QuantFuncNativeLoRA` wired in **Bypass (`mode: 4`)** as a ready-to-use demo slot since the default QuantFunc checkpoints pre-fuse the acceleration LoRA. Both MOSS-Image workflows (`QuantFunc-MOSS-Image-t2i.json` and `QuantFunc-MOSS-Image-edit.json`) likewise ship the active `INT4` + muted SM120 `NVFP4` dual-loader (`moss_{t2i,edit}_4steps_quantfunc_{int4,nvfp4}.safetensors`, 4 steps, `CFG 1.0`, `refine_steps = 0`, `refine_step_anchor = first`).

**Explicit Loader Refinement Controls (`qf_layout: 12`):** All **14** DiT loaders expose integer `refine_steps` (`0–64`, `step = 1`) and `refine_step_anchor` (`auto` / `first` / `last` / `ends`) at the tail of the widget list (followed by `gpu_devices`, with `refs_speedup` placed between `refine_step_anchor` and `gpu_devices` on `QuantFuncLTXLoader`; `QuantFuncMOSSImageLoader` defaults to `1` / `first`; `QuantFuncH3Loader` defaults to `2` / `auto`; the other **12** loaders, including `QuantFuncH3ImageLoader` and `QuantFuncScail2Loader`, default to `0` / `auto`; seamlessly migrating saved `qf_layout: 7`, `8`, `9`, `10`, and `11` graphs). In the shipped workflows (49 total), out of **42** DiT/Open-H3 workflows (all **56** DiT loaders; the 7 VSR/SR/PSSR workflows have no `refine_steps` dial), the **4** MiniMax-H3 double-sampling workflows (8 loader nodes, active `INT4` + muted `NVFP4`) pre-set `refine_steps = 2` (`auto` anchor), while the other **38** DiT/Open-H3 workflows (48 loader nodes) set loader `refine_steps = 0` (`first` anchor on MOSS-Image, `auto` on all other loaders) for out-of-the-box peak speed, and users can dial `refine_steps` up to `1+` anytime for extra detail. Non-zero refinement requires Engine `>= 0.0.28`; `ends` requires Engine `>= 0.0.30`.

<details>
<summary><strong>MiniMax-H3 &amp; Video Quality Tips (EN / 中文)</strong></summary>

- **English:** All `LTX-2.5` and `MiniMax-H3` video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p` / `2k` / `4k`), `aspect_ratio`, `upscale_ratio`, and `upscale_method` directly in one node (no longer collapsed in Advanced) with live Stage 1 and Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). For MiniMax-H3, all 8 generation workflows default to `lcm` + `QuantFuncH3FlexScheduler` (`standard`, selectable in the dropdowns); use **double-sampling** (`QuantFuncH3ProgressiveSampler` with selectable `KSamplerSelect` default `lcm`, optional `sigmas` auto-fallback to `standard`, `auto`-dtype `QuantFuncH3LatentUpscale` (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`) pure-latent neural upscaling supporting `2.0x` / `1.5x` at `sharpness = 1`, zero-restart single-stream audio, and `nearest-exact` fallback, zero VAE decode/encode; all 4 FL2VA and Ref2VA double-sampling workflows default to 3D `2.0x` [`672x384 -> 1344x768`]; 2D `1.5x` remains optionally selectable) for `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All shipped video workflows (`LTX-2.5`, `Wan 2.2`, `SCAIL-2`, `MiniMax-H3` 4-step & 6-step, `FaceRefine-Video`, and `Open-H3`) ship pre-set to `attention_backend = int8`, `sparse_attn = fast` (`balanced` on `SCAIL-2`, `off` on `LTX-2.5`), enable `quality_enhance` by default (especially action / high-motion scenes; toggle `OFF` on calm dialogue / low-motion scenes or when faster runs are preferred without reloading), and enable `refs_speedup = true` across all 35 shipped workflows containing `refs_speedup` (46/46 loader nodes, covering video, image, edit, T2I, FaceRefine, and Open-H3); shipped `int8`-capable image workflows likewise pre-set `attention_backend = int8` (Ideogram 4.6 workflows use `auto` -> `fp16`, as Ideogram 4.6 supports `auto`/`fp16` only; bare loader default remains `auto` for speed; switch other families to `auto` for speed or `fp16` for reference attention). For highest quality across all workflows, keep `attention_backend` on `int8` or switch to `fp16`, enable `quality_enhance`, set `sparse_attn` to `quality` or `off`, and across all 14 loaders (including `LTX-2.5`, `SCAIL-2`, `MiniMax-H3`, and all image loaders) keep `block_cache` and `step_cache` disabled (`0.0`). Every shipped workflow embeds a bilingual (EN/中文) usage and best-quality note.
- **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`），将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p` / `2k` / `4k`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个参数全部直接收敛于同一节点（不再折叠于 Advanced），并实时预览、在节点底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height`、`upscale_method`。MiniMax-H3 全部 8 份生成工作流统一默认 `lcm` + `QuantFuncH3FlexScheduler`（`standard`，均可按需下拉切换）；推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 场景下使用纯潜空间**双采**工作流（`QuantFuncH3ProgressiveSampler` 接入 `KSamplerSelect` [默认 `lcm`] 且支持断开自动回退 `lcm` + `standard` + 单流无重启音频衔接 + 默认自动精度（RTX 30 系列及以上显卡使用 BF16，较旧显卡与 CPU 使用 FP32，可用 `QF_UPSCALER_DTYPE=fp32` 覆盖）`QuantFuncH3LatentUpscale` 神经超分支持 `2.0x` / `1.5x`、`sharpness = 1` 与 `nearest-exact` 回退，无解码放大；全部 4 份 FL2VA 与 Ref2VA 双采工作流统一默认 3D `2.0x` [`672x384 -> 1344x768`]，亦可选切换 2D `1.5x`）；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 画面推荐使用**单采**工作流。全部视频工作流（`LTX-2.5`、`Wan 2.2`、`SCAIL-2`、`MiniMax-H3` 4 步/6 步、人脸精修与 `Open-H3`）均统一预置 `attention_backend = int8`、`sparse_attn = fast`（`SCAIL-2` 预置 `balanced`，`LTX-2.5` 预置 `off`）、默认开启 `quality_enhance`（尤其适合**武戏**与高动态场景；**文戏**或追求提速时可按需关闭且无需重载模型），并在全部 35 份含 `refs_speedup` 的工作流（46/46 个加载器节点，覆盖视频、图像、编辑、文生图、人脸精修与 Open-H3）上开启 `refs_speedup = true`；支持 `int8` 的图像工作流同样预置 `attention_backend = int8`（Ideogram 4.6 工作流使用 `auto` → `fp16`，仅支持 `auto`/`fp16`；裸加载器默认保持 `auto`，其余系列可按需切回 `auto` 提速或切 `fp16` 获参考精度）。各工作流追求最佳画质时，可保持 `attention_backend` 为 `int8` 或切换 `fp16`，开启 `quality_enhance`，将 `sparse_attn` 调为 `quality` 或 `off`，并在全部 14 款加载器（含 `LTX-2.5`、`SCAIL-2`、`MiniMax-H3` 与全部图像加载器）上将 `block_cache` / `step_cache` 设为 `0.0` 关闭。所有内置工作流均自带中英文用法与最佳画质调优说明。

</details>

**Reference Conditioning Speedup (`refs_speedup`):** Bare loaders for all **11** `refs_speedup`-capable models (`MiniMax-H3`, `LTX-2.5`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`, `FLUX.2`, `FLUX.3`, `Qwen-Image 60L`, `Ideogram 4.6 dev`, `Z-Image`, `FIBO 2.0`) keep the Python widget default `refs_speedup = False`, while **all 35** shipped workflows containing `refs_speedup` (all **46/46** loader nodes — reference/edit, H3/LTX-2.5 video, FaceRefine, Open-H3 Regenerate, and T2I) pre-enable `refs_speedup = True` by default (no-op on pure text-only runs and active automatically in exact wiring order once references are connected, restoring full references on the final passes for MiniMax-H3 4-step and Flex 6-step). Connect an optional standalone `QuantFuncConditionSelect` node downstream if you want custom masks or manual threshold tuning (it overrides `refs_speedup` completely).

### Multi-GPU, 4K VSR / Regeneration & Standalone FaceRefine v2 Workflows (49 Total)

Alongside the **40 DiT & FaceRefine workflows** (every one now wired with `QuantFuncFastVAE`), v0.0.22+ ships **9 Image/Video SR & 2K/4K Regeneration workflows** plus pure-wire **`QuantFuncMultiGPUConfig`** (`auto` / `ulysses_sp` / `cfg_parallel` / `stage_split`) and **FaceRefine v2** (`refine_mode` + `face_id_model`):

| Model Family / Upscaler / Feature | Ready-to-Run Workflows (`example_workflows/`) |
|---|---|
| **Kandinsky ImageSR 2.0 & 6.0 Video SR 2.0** *(Engine `>= 0.0.31`)* | [Kandinsky ImageSR 2.0 (4B)](example_workflows/QuantFunc-Kandinsky-ImageSR-2.0.json) · [Kandinsky ImageSR 2.0 Flash (2B)](example_workflows/QuantFunc-Kandinsky-ImageSR-2.0-Flash.json) · [Kandinsky 6.0 Video SR 2.0](example_workflows/QuantFunc-Kandinsky-6.0-VSR-2.0.json) |
| **PSSR (Fast / Quality 4K VSR)** | [PSSR Video Upscale](example_workflows/QuantFunc-PSSR-VideoUpscale.json) (`QuantFuncPSSRLoader` + `QuantFuncPSSRUpscale`, 480p -> 1080p / 2K / 4K) |
| **Open-H3 Regenerate (2K / Native 4K)** | [Open-H3 Regenerate 2K / IC](example_workflows/QuantFunc-OpenH3-Regenerate-2K-IC.json) · [Open-H3 Regenerate 4K](example_workflows/QuantFunc-OpenH3-Regenerate-4K.json) (`QuantFuncOpenH3Regenerate`, `minimax_h3_video_vae_36L_quantfunc_int4.safetensors`, `lcm`/`standard` Stage 1, 4K `sharp_model = none` default) |
| **Top-3 Diffusion VSR Upscalers** | [SeedVR2 4K](example_workflows/QuantFunc-Upscale-SeedVR2-4K.json) *(default `tile_size = 960`)* · [RelayVSR x2/x4 4K](example_workflows/QuantFunc-Upscale-RelayVSR-4K.json) · [FlashVSR / FlashVSR+ 4K](example_workflows/QuantFunc-Upscale-FlashVSR-4K.json) *(lossless RGBA & audio pass-through)* |
| **Standalone FaceRefine v2** | [Video FaceRefine (8-bit BT.709 H.264 + AAC)](example_workflows/QuantFunc-FaceRefine-Video.json) · [Image FaceRefine (Lossless RGBA)](example_workflows/QuantFunc-FaceRefine-Image.json) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | [T2I (2512)](example_workflows/QuantFunc-QwenImage-t2i.json) · [Multi-Ref Edit (2511)](example_workflows/QuantFunc-QwenImage-edit.json) |
| **Wan 2.2 ONLY** | [T2V 14B (High+Low Dual Xfm)](example_workflows/QuantFunc-Wan22-t2v-14B.json) · [I2V 14B (High+Low Dual Xfm)](example_workflows/QuantFunc-Wan22-i2v-14B.json) · [TI2V 5B (48ch)](example_workflows/QuantFunc-Wan22-ti2v-5B.json) |
| **SCAIL-2 (14B)** | [SCAIL-2 Animation](example_workflows/QuantFunc-SCAIL2-Animation.json) · [SCAIL-2 Character Replacement](example_workflows/QuantFunc-SCAIL2-CharacterReplacement.json) *(Engine `>= 0.0.31`)* |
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
      <td align="left">Cloudflare R2 signed-manifest updater (<code>https://releases.quantfunc.com/engine</code>, zero <code>api.github.com</code> and zero <code>*.r2.dev</code> dependency) — <b>Live now (<code>v0.0.31</code>):</b> verifies a cryptographically signed single-file release pointer offline against pinned release public keys with strict anti-downgrade protection, strong-ETag HTTP Range resume (206 Partial Content), and whole-file SHA-256; <b>Coming soon (next release):</b> Windows Authenticode code signing co-verified by <b>Google Cloud &amp; SSL.com</b> (<code>MYNDEER LLC</code> + RFC 3161 timestamp, automatically enforced via native Win32 <code>WinVerifyTrust</code> once enabled in the signed release manifest — no client update required). Supports <code>git pull --ff-only</code>, <code>--source auto|r2|cn</code>, <code>--mirror auto|global|cn</code>, custom <code>--base-url</code>, SSRF protection, <code>QF_ENGINE_OFFLINE_MANIFEST=1</code>, and <code>--check</code> / <code>--dry-run</code> / <code>--engine-only</code> / <code>--version</code> / <code>--print-gpu-id</code>.</td>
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

### Network Endpoints & Regional Fallback

- **Primary endpoint (`server_url`):** `https://service.quantfunc.com` (routed through Cloudflare global edge).
- **Optional regional relay (`fallback_endpoints`):** Declared transparently in the shipped plaintext `bin/<os>/config.default.json` (`https://service.quantfunc.cn`). It routes to the exact same **AWS US server** with identical TLS certificate pinning and cryptographic signature verification, and is used **only** when Cloudflare is unreachable (e.g., Mainland China / restricted networks).
- **How to disable completely:** Set `"fallback_endpoints": []` in your `bin/<os>/config.json` (or remove the entry from `config.default.json`), or set the environment variable `QF_FALLBACK_ENDPOINTS=""` (also accepts `"[]"` or `"none"`). When empty, the engine never queries or connects to any fallback endpoint. Saving or clearing your API key in the ComfyUI UI preserves `"fallback_endpoints"` and `"_comment"`.
- **网络端点与区域中继说明（中文）：** 主节点 `server_url`（`https://service.quantfunc.com`）走 Cloudflare 全球边缘；随包明文 `bin/<os>/config.default.json` 中的 `fallback_endpoints`（`https://service.quantfunc.cn`）仅为 Cloudflare 不可达地区（如中国大陆）准备的区域中继，回源至同一 **AWS 美国服务器** 并执行同等 TLS 证书钉扎与加密签名校验。如需彻底关闭，可在 `bin/<os>/config.json` 中设置 `"fallback_endpoints": []`（或删除该项），或设置环境变量 `QF_FALLBACK_ENDPOINTS=""` / `"[]"` / `"none"`；在界面保存或清除 API Key 时会完整保留该配置。

---

## Recent Updates

### Engine 0.0.31 · Plugin 0.0.26

- **Cold-Start, Warm Inference & Native Multimodal `QuantFuncFastCLIP` Speedups:** Added native CUDA multimodal vision encoding and asynchronous preloading/warmup in `QuantFuncFastCLIP`, cutting MiniMax-H3 `1344×768` 362-frame audio-video cold start by **`14.0 s`** (`66.9 s → 52.9 s`) and achieving **`38.9 s`** warm end-to-end generation on RTX PRO 6000, while accelerating repeated-prompt encoding to **`< 0.2 s`** (`0.03 s` on Windows RTX 3080 Ti) and improving Windows MiniMax-H3 DiT throughput by **`+3.5%`** over Engine `0.0.30`.
- **Adaptive Multi-Tier VRAM & Host-RAM Residency (`6 GB – 96 GB`, Linux & Windows WDDM):** Unified low-VRAM streaming, WDDM shared-memory spill protection, and host-RAM headroom guards across consumer and workstation GPUs — verified **`96.5%–97.8%`** active VRAM utilization on Windows WDDM (`6G / 8G / 12G`), **`95.4%–95.9%`** on Linux `12G`, **`0` OOM**, **`0.0 MiB`** WDDM shared-memory spill, and **`0.0 MiB`** VRAM drift across multi-model `POST /free` unload cycles.
- **Kandinsky ImageSR 2.0 (Base 4B / Flash 2B) & Kandinsky 6.0 Video SR 2.0:** Added `QuantFuncKandinskyImageSRLoader`, `QuantFuncKandinskyImageSRUpscale`, `QuantFuncKandinskyVideoSRLoader`, `QuantFuncKandinskyVideoSRUpscale`, KVAE-3D 2.0 & optional 3D latent upscaler support, and 3 example workflows (`QuantFunc-Kandinsky-ImageSR-2.0.json`, `QuantFunc-Kandinsky-ImageSR-2.0-Flash.json`, and `QuantFunc-Kandinsky-6.0-VSR-2.0.json`, bringing total shipped workflows to 49) targeting Engine `>= 0.0.31`.
- **SCAIL-2 (14B) Native Support & Workflows:** Added `QuantFuncScail2Loader`, automatic checkpoint detection, LoRA family recognition, and 2 example workflows (`QuantFunc-SCAIL2-CharacterReplacement.json` and `QuantFunc-SCAIL2-Animation.json`) targeting Engine `>= 0.0.31`.
- **Signed-Manifest-Only Remote Updates & Key-Switch Refresh:** Retired the legacy unauthenticated remote manifest endpoint so remote installs and updates strictly require cryptographically signed manifests (`latest_manifest.json` / `<ver>/signed_manifest.json`), while keeping explicit local and bundled `configs/engine_manifest.json` support for offline/pinned setups; refreshed active session and VAE auth state when switching API keys.
- **Streaming Video Export (`QuantFuncSaveVideo`), `QuantFuncH3LatentUpscale` Auto-Dtype Default & Local Read-Only Telemetry (`GET /quantfunc/telemetry`):** Added `QuantFuncSaveVideo` for bounded-chunk MP4 export (accepting `VIDEO` or direct `IMAGE` + `AUDIO` + `fps`, auto-probing hardware `h264_nvenc` with `libx264` / PyAV fallback and preserving original mono/stereo audio); switched `QuantFuncH3LatentUpscale` / `QuantFuncH3ProgressiveSampler` neural latent upscaling to `auto` dtype by default (BF16 on RTX 30-series and newer GPUs, FP32 on older GPUs/CPU; override via `QF_UPSCALER_DTYPE=fp32`); and added a local-only read-only `GET /quantfunc/telemetry` ComfyUI route (`device_id`, `format=json|summary`, `Cache-Control: no-store`, zero outbound network traffic).
- **Additive Engine `0.0.31` Session Options:** Added validated `ref_mask_flag` and `step_cache_diff_beta` session options with fail-closed `< 0.0.31` engine version gating (bundled `configs/engine_manifest.json` synced with the signed Engine `0.0.31` release).

### Engine 0.0.30 · Plugin 0.0.25

- **Full 13-Family Unequal-Length Multi-GPU `CfgParallel` (`cfg_context_pairs`):** Enabled zero-padding unequal-length `B=2` CFG batching across all 13 video and image DiT families (including `auto` strategy on eligible even multi-GPU counts, `CFGGuider` payload merging, independent per-branch attention masks/biases, `step_refs` `B=2`, and pre-begin session registration).
- **Multi-GPU VAE, Progressive Sampler & Latent Upscaler Reliability:** Routed `QuantFuncH3VAE` through zero-copy native `BTHWC` decode with `process_output` fidelity, guarded multi-GPU FaceRefine (`_RankLocalVAEProxy`) against mismatched VAE world sizes, added `keep_patchers` Stage 1→2 DiT residency protection in `QuantFuncH3ProgressiveSampler`, added thread-safe exclusive-borrow LRU caching for `_NATIVE_UPSCALER_CACHE`, stabilized `QuantFuncOpenH3Regenerate` context keys, and aligned VSR/PSSR nodes on `auto` multi-GPU execution.
- **Explicit VRAM Unload Node (`QuantFuncUnloadVRAM`), MiniMax-H3-Image Native FastVAE & Default `refs_speedup`:** Added `QuantFuncUnloadVRAM` (`offload_to_ram` / `release_all`, `all` / `connected_only`) with untracked-handle reclaim and low-VRAM multi-model stability improvements; enabled full native encode + decode in `QuantFuncFastVAE` for MiniMax-H3-Image across `SM75` / `SM86` / `SM89` / `SM120` (with progressive OOM tile retry and orthogonal Python-API `attention_mode` / `sparse_attention` controls); enabled `refs_speedup` across all edit-capable models (adding `refs_speedup` and video/reference-audio provenance tracking to `QuantFuncLTXLoader`, cross-run reference state reset, and fixing `LTXVReferenceAudio` spoken voice fidelity); updated `QuantFuncH3Loader` default `refine_steps` from `0` to `2` with the new `ends` anchor while keeping all 44 shipped example workflows uniformly at loader `refine_steps = 0` for maximum out-of-the-box speed (`QuantFuncH3ImageLoader` bare default remains `0`).
- **4-SM `QuantFuncFastCLIP` Acceleration & Universal Cold-Load Speedups:** Completed full 4-SM `QuantFuncFastCLIP` acceleration (retiring the legacy `<SM120` NVFP4 fallback while retaining transparent fallback for official BF16/FP8) and added universal cold-load acceleration via stat-keyed file digest/config/bundle caching, lazy safetensors header reads, single-pass prefix scanning, non-blocking startup device-ID announcement, and ample-VRAM cache-clear skipping.

### Engine 0.0.29 · Plugin 0.0.24

- **Unified MiniMax-H3 Generation Sampler & Schedule (`lcm` + `standard`, All 8 Workflows):** Standardized all 8 MiniMax-H3 video generation workflows (`fl2va`/`ref2va` × `4step`/`flex-6step` × single/double-sampling) on `KSamplerSelect = lcm` and `QuantFuncH3FlexScheduler` `schedule = "standard"` (updating `ref2va-4step`, `ref2va-4step-double-sampling`, and both Flex 6-step double-sampling workflows), and aligned `QuantFuncH3ProgressiveSampler`'s disconnected-`sigmas` fallback to `"standard"` for both 4-step (`split_step <= 2`) and 6-step (`split_step >= 3`).
- **3D Neural Latent Upscaler & Unified `2.0×` Scaling Across MiniMax-H3 Workflows (`672×384 -> 1344×768`):** Switched all 4 MiniMax-H3 double-sampling workflows to FP32 3D temporal neural latent upscaler `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (`sharpness = 1`) and `QuantFuncVideoResolution` `upscale_ratio = 2.0` (`672×384 -> 1344×768`), and aligned all 4 single-sampling MiniMax-H3 workflows' `QuantFuncVideoResolution` `upscale_ratio` to `2.0` (pairing with live Engine `0.0.29`, no engine binary rebuild required).

<details><summary>Earlier releases &amp; third-party attribution (see CHANGELOG.md)</summary>
  <ul>
    <li><strong>Engine 0.0.29 · Plugin 0.0.23:</strong> Added 2 MiniMax-H3 FL2VA 4-step workflows (44 total), integer <code>refine_steps</code> (<code>qf_layout: 10</code>), validated 8-char plugin attribution code forwarding, <code>has_pro_card</code> seat-protection pre-check, and ABI v17 stability updates.
    <li><strong>Engine 0.0.28 · Plugin 0.0.22:</strong> Shipped universal 7-architecture <code>QuantFuncFastCLIP</code>, LTX-2.5 3-VAE native <code>QuantFuncFastVAE</code> + <code>QuantFuncH3LatentUpscale</code> 3D, modular <code>QuantFuncMultiGPUConfig</code>, 5 native VSR &amp; 4K regenerator pipelines (<code>Open-H3-Regenerate</code>, <code>PS-SR</code>, <code>SeedVR2</code>, <code>RelayVSR</code>, <code>FlashVSR</code>), Face Refine v2, Cloudflare R2 signed-manifest engine delivery, and Plan A licensing.</li>
    <li><strong>Engine 0.0.27 · Plugin 0.0.21:</strong> Added 7 new diffusion model families (13 total: FLUX.2, FLUX.3, Qwen-Image 60L, Wan 2.2 ONLY, Ideogram 4.6 dev, Z-Image, FIBO 2.0), Universal Fast VAE (<code>QuantFuncFastVAE</code>), FaceRefine (<code>QuantFuncFaceDetect</code> / <code>QuantFuncRegionRefine</code>) standalone &amp; in-workflow muted groups, FP32 2D/3D <code>QuantFuncH3LatentUpscale</code> &amp; zero-restart <code>QuantFuncH3ProgressiveSampler</code>, <code>qf_layout=7</code> 5-control runtime acceleration, dual-transformer zero-stall handoff, manual <code>update.py</code> CLI, and expanded checkpoint/LoRA converters.</li>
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

- **Code Only — No Bundled Restricted Weights & Full Notices:** `ComfyUI-QuantFunc` provides local inference, loader, and acceleration code only; it does not bundle or redistribute restricted third-party model weights. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full upstream attributions (`PS-SR`, `Open-H3-Regenerate`, `LBH-123-AI Latent Upscaler`, `SeedVR2`, `RelayVSR`, `FlashVSR`, `TCDecoder`, `Kandinsky ImageSR 2.0 / 6.0 Video SR 2.0`, and `InsightFace`).
- **Free Access to Strict Non-Commercial & Legacy 4-bit Weights (`$0`, Zero Subscription):** Single-GPU official weights, community-standard / legacy free 4-bit checkpoints (**Krea-2** & **LTX-2.5**), and 4-bit builds of the 4 strictly non-commercial upstream model families (**Ideogram 4.6 dev**, **Bria FIBO 2.0 / 1.5**, **Qwen-Image-2.1**, **FLUX.2 `[dev]` / `[klein] 9B`**, plus **FLUX.1 `[dev]` / `Kontext-dev`**) are **100% FREE (`$0`), offline, with zero subscription, zero hostname collection, and zero API key required**, subject to each upstream model's license terms (commercial users must comply with each upstream license). Paid subscriptions (**`QuantFunc Pro 4-bit`** and **Multi-GPU parallel inference**) apply only to commercially eligible Pro 4-bit models (such as **MiniMax-H3** and **MOSS-Image**, plus upcoming Pro 4-bit builds for revenue-threshold **FLUX.3 Image**) and multi-GPU (`world_size > 1`) workloads.
- **Complete Upstream Model License Matrix:**
  - **Strict Non-Commercial Upstream Models (4 Core Families)** *(QuantFunc INT4 FREE `$0`, no subscription, never paywalled; subject to upstream non-commercial terms — commercial use requires separate authorization directly from the upstream rightsholder)*: **Ideogram 4.6 dev** (Ideogram 4.6 Non-Commercial License; Official BYO), **Bria FIBO 2.0 / 1.5** (Bria FIBO Non-Commercial License), **Qwen-Image-2.1** (Qwen Research License), and **FLUX.2 `[dev]` / FLUX.2 `[klein]` 9B** (along with legacy **FLUX.1 `[dev]` / `Kontext-dev`**, FLUX `[dev]` Non-Commercial License).
  - **Revenue-Threshold Community-Licensed Models** *(commercial-eligible under each upstream threshold and compliance clause)*: **FLUX.3 Image** (FLUX Kommunity License, `<$5M` revenue threshold), **MiniMax-H3 / MiniMax-H3-Image** (MiniMax-H3 Community License `<$20M` threshold plus EU/UK/KR/US geographic & compliance terms), **LTX-2.5** (LTX-2 Community License, `<$10M`/yr threshold — legacy QuantFunc INT4 FREE `$0`), and **Krea-2** (`<$1M`/yr revenue and `<50` seats threshold — legacy QuantFunc INT4 FREE `$0`).
  - **Permissive Apache-2.0 / MIT Models**: **MOSS-Image**, **FLUX.2 [klein] 4B**, **Qwen-Image / Qwen-Image-2512 / Qwen-Image-Edit-2511**, **Wan 2.2**, **SCAIL-2** (model weights **MIT**; upstream code **Apache-2.0**), **Z-Image**, **PS-SR**, **SeedVR2**, **RelayVSR**, **FlashVSR**, and **Kandinsky ImageSR 2.0 / 6.0 Video SR 2.0** (MIT / Apache-2.0).
  - **InsightFace Pretrained Weights (`qf_face_detect.py` / `qf_face_id.py` / `qf_region_refine.py`)**: InsightFace source code is **MIT**, whereas default pretrained ONNX weights (`2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`) are strictly **Non-Commercial Research Only**; commercial production deployments must obtain upstream licensing, substitute commercially licensed weights, or use the built-in 256-D OKLab Torso / order modes.
- **Non-Affiliation:** `ComfyUI-QuantFunc` and QuantFunc are not affiliated with, endorsed by, or sponsored by any of the above third-party model or tool providers (including **Ideogram AI, Inc.**). All third-party product names, model names, and trademarks belong to their respective owners.

## Community

[Discord](https://discord.gg/jCp9TpFWcn) · [Website](https://www.quantfunc.com/) · [Docs](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [Methodology](https://www.quantfunc.com/methodology) · [Engine Releases](https://releases.quantfunc.com) · [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [License](LICENSE)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
