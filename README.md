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
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#visual-quality">Visual Quality</a> &nbsp;·&nbsp;
  <a href="#supported-formats--models">Formats</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#minimax-h3-workflows">Workflows</a> &nbsp;·&nbsp;
  <a href="#network-offline-mode--terms">Offline &amp; Terms</a>
</p>

---

# ComfyUI-QuantFunc

## Highlights

Native C++/CUDA ComfyUI plugin for **QuantFunc** — **the fastest diffusion model inference engine** for **MiniMax-H3**, **LTX-2.5**, **Krea-2**, **Qwen-Image-2.1**, **MOSS-Image**, and **MiniMax-H3-Image** across **Turing (SM75), Ampere (SM86), Ada (SM89), and Blackwell (SM120)** with **zero Python model dependencies**.

- **Flagship `QuantFunc INT4` + 6 GB+ VRAM support:** Runs smoothly on **6 GB+ GPUs** (`11/11` full models including 20 GB H3 INT8 + `1.87 GiB` LoRA verified zero-OOM at `5.5 GiB` free VRAM), fits 33B MiniMax-H3 **100% GPU-resident in `13.8–14.6 GiB`**, runs **`1.44×–14.5×` faster** than Stock ComfyUI, and **matches native `NVFP4` performance on RTX 50-series / Blackwell** (`1,008` vs `1,003 TFLOPS` Stock `NVFP4` GEMM; faster E2E on MiniMax-H3 `3.13 s` vs `4.06 s`), sweeping **36/36 GEMM** & **48/48 attention** wins (`i8`/`i4xi8`/`i4` up to **`1.75×`** vs ComfyUI `INT8`, **`1,065 TFLOPS`**).
- **Faster end-to-end even on official ComfyUI checkpoints (`INT8 ConvRot` / `A8W4` / `NVFP4`):** Drop in official quantized weights with **zero conversion** — QuantFunc covers **all 6 model families** (including 100% offline **MOSS-Image** and **MiniMax-H3-Image** `INT8 ConvRot` / `A8W4`), beating Stock ComfyUI (**`1.09×–1.78×`** on `INT8 ConvRot` & `A8W4`, **`1.32×–4.26×`** on SM120 `NVFP4`) while saving up to **`11.0 GiB`** peak VRAM.
- **Drop-in ComfyUI nodes:** Native loaders for all 6 families (incl. LTX-2.5 quantized connectors, `QuantFuncVideoResolution`, and clean official-style **QuantFunc Fast VAE** / `QuantFuncH3VAE` for MiniMax-H3 video & image VAEs) plug directly into ComfyUI's own text encoders and samplers.
- **Offline-first & zero telemetry:** Official `INT8 ConvRot`, `A8W4 ConvRot`, and `SM120 NVFP4` checkpoints run **100% offline with no API key**; `QuantFunc INT4` downloads and caches model metadata once on first load and runs offline thereafter (zero heartbeats).

**Instant model reuse:** Changing `quality_enhance`, attention, caches, or LoRAs reuses loaded weights in place — only switching the model file or toggling `pinned_memory` reloads.

---

## Benchmarks

### 1. All 4 Models End-to-End: `QuantFunc INT4` & Official Checkpoints (`INT8 ConvRot` / `A8W4` / `NVFP4`) vs Stock ComfyUI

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

### 2. MiniMax-H3 FL2VA 4-Platform End-to-End DiT Latency & Peak VRAM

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

### 3. 4-Platform Quantized GEMM (`17 / 17` Wins vs Stock ComfyUI)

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

### 4. 4-Platform Quantized Attention (`48 / 48` Wins · Speed & Accuracy)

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
      <td align="left"><b>QuantFunc INT4</b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3, LTX-2.5, Krea-2, Qwen-Image-2.1</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>INT8 ConvRot</code></b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3, LTX-2.5 (+ Connectors), Krea-2, Qwen-Image-2.1, MOSS-Image, MiniMax-H3-Image</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>A8W4 ConvRot</code></b> <i>(Mix & Asym)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3, LTX-2.5, Krea-2, Qwen-Image-2.1, MOSS-Image, MiniMax-H3-Image</td>
    </tr>
    <tr>
      <td align="left"><b>Official <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ Native</td>
      <td align="left">MiniMax-H3, LTX-2.5, Krea-2, Qwen-Image-2.1</td>
    </tr>
  </tbody>
</table>

> **Need canonical `INT8 ConvRot` from BF16/FP16/FP32, FP8, or community INT8?** Use the standalone converter [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py) ([Guide →](docs/checkpoint-convert.md)) — supports zero-`torch` `--inspect`, all 8 QuantFunc families, lossless dialect normalization, and `--verify`.

---

## Quick Start

1. Clone into `ComfyUI/custom_nodes`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   ```
2. Restart ComfyUI — the plugin auto-installs the SHA-256-verified native engine for your OS, CUDA version, and GPU.
3. Place checkpoints in `ComfyUI/models/diffusion_models/` and import an [example workflow](example_workflows/) (copy [reference images](example_workflows/assets/README.md) to `ComfyUI/input` if used).

**Requirements:** NVIDIA GPU with **6 GB+ VRAM** (SM75 / SM86 / SM89 / SM120), Linux or Windows, CUDA 12/13. See [User Guide](docs/USER_GUIDE.md) for manual install & troubleshooting.

---

## MiniMax-H3 Workflows

<table width="100%">
  <tr>
    <td align="center" width="500"><img src="example_workflows/assets/minimax_h3_fl2va_beach_reference.png" width="260" alt="FL2VA beach reference"><br><strong>First / last frame</strong></td>
    <td align="center" width="500"><img src="example_workflows/assets/ComfyUI_temp_tupev_00031_.png" width="260" alt="Ref2VA armor reference"><br><strong>Reference image</strong></td>
  </tr>
</table>

| Workflow | Use |
|---|---|
| [FL2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json) | First/last-frame video with audio (official `INT8 ConvRot` + LightX2V 4-step LoRA, 4 steps, `res_multistep` + `BasicScheduler`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json) | Two-stage 1+3 generation (`4` steps, official `INT8 ConvRot` + LightX2V 4-step LoRA, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` `768p 16:9` = `672x384 -> 1344x768`: 1 step at 672x384, pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA · 4-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step.json) | Reference-image video with audio (official `INT8 ConvRot` + LightX2V 4-step LoRA, 4 steps, `res_multistep` + `BasicScheduler`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · 4-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json) | Reference-image two-stage 1+3 generation (`4` steps, official `INT8 ConvRot` + LightX2V 4-step LoRA, `res_multistep` + `BasicScheduler`, `QuantFunc Video Resolution` `768p 16:9` = `896x512 -> 1344x768`: 1 step at 896x512, pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |
| [FL2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json) | First/last-frame video with audio (official `INT8 ConvRot` + `flex_bf16` LoRA, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [FL2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json) | Two-stage 3+3 generation with `QuantFunc Video Resolution` (`768p 16:9` = `672x384 -> 1344x768`: 3 steps at 672x384, pure-latent `2.0x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, official `INT8 ConvRot` + `flex_bf16` LoRA, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`); image inputs are bypassed by default |
| [Ref2VA · Flex 6-step](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json) | Reference-image video with audio (official `INT8 ConvRot` + `flex_bf16` LoRA, 6 steps default, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `<= 480p` or smaller square / `4:3` / `3:2` ratios; `QuantFunc Video Resolution` default `480p 1:1` = `640x640`) |
| [Ref2VA · Flex 6-step · double sampling](example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json) | Reference-image two-stage 3+3 generation with `QuantFunc Video Resolution` (`768p 16:9` = `896x512 -> 1344x768`: 3 steps at 896x512, pure-latent `1.5x` neural `QuantFuncH3LatentUpscale` with `nearest-exact` fallback, and 3 steps at 1344x768, official `INT8 ConvRot` + `flex_bf16` LoRA, `lcm` + `QuantFuncH3FlexScheduler` 6/7/8/9/10 dropdown + `two_stage_sharp`, `attention_backend` int8, `sparse_attn` fast, `quality_enhance` on; recommended for `768p`/`1080p` widescreen or `1080p 1:1`) |

**Double-Sampling Neural Upscaler:** Download [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors) (Apache-2.0, [repo](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) into `ComfyUI/models/latent_upscale_models/` (`sharpness = 3`, pure latent space, zero VAE decode/encode; post-decode clarity restoration runs automatically), or set `upscale_model` to `none` for `nearest-exact`. [All example workflows →](example_workflows/)

**Fast MiniMax-H3 Video & Image VAE:** All 10 MiniMax workflows wire **QuantFunc Fast VAE** (`QuantFuncH3VAE`, clean single-dropdown node aligned with official `VAELoader`, with automatic acceleration across MiniMax-H3 video and image VAEs); the audio VAE remains on stock `VAELoader`.

<details>
<summary><strong>MiniMax-H3 &amp; Video Quality Tips (EN / 中文)</strong></summary>

- **English:** All `LTX-2.5` and `MiniMax-H3` video workflows wire **QuantFunc Video Resolution** (`QuantFuncVideoResolution`), converging `resolution` (`320p` / `480p` / `720p` / `768p` / `1080p`), `aspect_ratio`, `upscale_ratio`, and `upscale_method` directly in one node (no longer collapsed in Advanced) with live Stage 1 and Output preview and bottom outputs (`stage1_width`, `stage1_height`, `output_width`, `output_height`, `upscale_method`). For MiniMax-H3, use **double-sampling** (`QuantFuncH3LatentUpscale` pure-latent neural upscaling with `nearest-exact` fallback, zero VAE decode/encode; `2.0x` for FL2VA and `1.5x` for Ref2VA) for `768p`/`1080p` widescreen (`16:9` / `9:16`) or `1080p 1:1`, and **single-stage** workflows for `<= 480p` (`320p` / `480p`) or smaller square/`4:3`/`3:2` ratios. All MiniMax-H3 workflows enable `quality_enhance` by default: turning it `OFF` speeds up generation with some fine-detail loss (recommended `OFF` for calm dialogue / low-motion scenes, and `ON` for action / high-motion scenes). For highest quality across all workflows, switch `attention_backend` to `int8` or `fp16`, keep `quality_enhance` ON, set `sparse_attn` to `quality` or `off`, and on video loaders (`LTX-2.5` / `MiniMax-H3`) disable `block_cache` and `step_cache` (`0`). Every shipped workflow embeds a bilingual (EN/中文) usage and best-quality note.
- **中文：** 所有 `LTX-2.5` 与 `MiniMax-H3` 视频工作流均已接入 **QuantFunc Video Resolution**（`QuantFuncVideoResolution`），将 `resolution`（`320p` / `480p` / `720p` / `768p` / `1080p`）、`aspect_ratio`、`upscale_ratio` 与 `upscale_method` 四个参数全部直接收敛于同一节点（不再折叠于 Advanced），并实时预览、在节点底部输出 `stage1_width`、`stage1_height`、`output_width`、`output_height`、`upscale_method`。MiniMax-H3 推荐在 `768p`/`1080p` 宽屏（`16:9` / `9:16`）或 `1080p 1:1` 场景下使用纯潜空间**双采**工作流（`QuantFuncH3LatentUpscale` 神经超分 + `nearest-exact` 回退，无解码放大；FL2VA 预置 `2.0x`，Ref2VA 保持 `1.5x`）；`<= 480p`（`320p` / `480p`）及较小的方形/`4:3`/`3:2` 画面推荐使用**单采**工作流。所有 MiniMax-H3 工作流默认开启 `quality_enhance`：关闭可加速但细节会有损失（**建议文戏关闭、武戏开启**）。各工作流追求最佳画质时，可将 `attention_backend` 手动调整为 `int8` 或 `fp16`，保持 `quality_enhance` 开启，将 `sparse_attn` 调为 `quality` 或 `off`，并在视频加载器（`LTX-2.5` / `MiniMax-H3`）上将 `block_cache` / `step_cache` 设为 `0` 关闭。所有内置工作流均自带中英文用法与最佳画质调优说明。

</details>

**Reference Conditioning Speedup (`refs_speedup`):** Supported loaders (`MiniMax-H3`, `MiniMax-H3-Image`, `Qwen-Image-2.1`, `MOSS-Image`) default `refs_speedup = False`, while all 13 shipped reference-conditioned workflows enable `refs_speedup = True` to accelerate runs automatically in exact wiring order (restoring full references on the final pass for MiniMax-H3 4-step and the final two passes for Flex 6-step). Connect an optional standalone `QuantFuncConditionSelect` node downstream if you want custom masks or manual threshold tuning (it overrides `refs_speedup` completely).

---

## Network, Offline Mode & Terms

> **Takeaway — Offline-First, Zero Telemetry, Zero Heartbeats:**
> QuantFunc never uploads prompts, media, or workflows. Official formats run **100% offline with no API key**; `QuantFunc INT4` caches metadata once on first load and runs offline thereafter.

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">Scenario</th>
      <th align="left" width="200">Network Access</th>
      <th align="left" width="530">Details</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>Official <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> models</b></td>
      <td align="left"><b>100% Offline</b></td>
      <td align="left">Zero runtime requests, no API key, no metadata download.</td>
    </tr>
    <tr>
      <td align="left"><b>QuantFunc <code>INT4</code> models</b></td>
      <td align="left"><b>First load only</b></td>
      <td align="left">One-time HTTPS metadata cache on first load; 100% offline thereafter, zero heartbeats.</td>
    </tr>
    <tr>
      <td align="left"><b>Engine auto-install / startup check</b></td>
      <td align="left">Background check <i>(falls back offline)</i></td>
      <td align="left">Auditable Python check against static <code>version.json</code> (no API key/telemetry). Silently uses installed local engine when offline; disable via <code>QF_AUTO_UPDATE=0</code> or <code>QF_NATIVE_SO_PATH</code>.</td>
    </tr>
  </tbody>
</table>

Full policy: [`docs/NETWORK.md`](docs/NETWORK.md) · Changelog: [`CHANGELOG.md`](CHANGELOG.md) · Terms: [`LICENSE`](LICENSE) / [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · Security: [`SECURITY.md`](SECURITY.md)

---

## Recent Updates

### Engine 0.0.25 · Plugin 0.0.19

- **MiniMax-H3 Official `INT8 ConvRot` + LightX2V 4-Step Workflows (`0.0.19`):** Updated all 8 shipped MiniMax-H3 video example workflows to official `Comfy-Org/MiniMax-H3` `INT8 ConvRot` transformers (`minimax_h3_fl2va_pruned_int8_convrot.safetensors` / `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, 100% offline, no API key), and wired all 4 non-6-step workflows with active LightX2V 4-step ComfyUI LoRAs (`QuantFuncNativeLoRA`, 4 steps / `2+2` two-stage, `res_multistep`, `block_cache=0.0`) — reusing Engine `0.0.25` with zero re-download.

- **Unified `pinned_memory=False` Default & Workflow Docs (`0.0.18`):** Standardized `pinned_memory` to `False` across all 6 model loaders (including `QuantFuncLTXLoader`) and all 20 shipped example workflows, kept `QuantFunc Fast VAE` (`QuantFuncH3VAE`) active across all 10 MiniMax workflows with `minimax_h3_video_vae_int8_convrot.safetensors` as the default video VAE and a note for optional lightweight `minimax-h3-fast-vae-int8.safetensors`, plus `QF_AUTO_UPDATE=0` offline startup control and public documentation updates — reusing Engine `0.0.25` with zero re-download.
- **Standalone `INT8 ConvRot` Checkpoint Converter (`0.0.17`):** Added [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py) ([guide](docs/checkpoint-convert.md)) with zero-`torch` 1 ms `--inspect`, streaming conversion from BF16/FP16/FP32/FP8 across all 8 QuantFunc families, bit-exact normalization for community `INT8 ConvRot` dialects, `--verify` numerical checks, and atomic publish — reusing Engine `0.0.25` with zero re-download.
- **Instant On-Demand VAE Loading (`0.0.16`):** `QuantFunc Fast VAE` now loads on demand (`0 B` VRAM before decoding starts, `~11–16 ms` warm node reuse), reads only required weights during reference-image encoding, releases VRAM cleanly across repeated runs (`0 B` on unload, identical reload output), and defaults `pinned_memory` to `False` — reusing Engine `0.0.25` with zero re-download.

- **Cleaner VAE Node Naming (`0.0.15`):** Renamed `QuantFuncH3VAE` display name to **`QuantFunc Fast VAE`** (internal node ID unchanged for 100% workflow compatibility) and updated the 8 MiniMax-H3 video workflow titles to `QuantFunc Fast VAE (video)`. Restart ComfyUI after updating; `MiniMax-H3-Image` / `MOSS-Image` workflows also require a recent ComfyUI release (e.g., `v0.47.0`+).
- **New models (`100% offline, no API key`):** Native support for **MOSS-Image** and **MiniMax-H3-Image** (`INT8 ConvRot` / `A8W4`) with bundled `t2i` & `edit` example workflows.
- **Faster MiniMax-H3 Video & Image VAE (`QuantFunc Fast VAE`):** Clean single-dropdown node wired into all 10 MiniMax workflows (audio VAE stays on stock `VAELoader`): up to **`6.24×`** faster decode (`3.18×–7.14×` vs tiled PyTorch) on the lightweight video VAE (`52.47–54.83 dB` PSNR), **`1.07×–1.33×`** faster & **`1.95×–2.15×` lower peak VRAM** (`3.19×–6.93×` faster & `2.7×–3.4×` lower VRAM vs tiled PyTorch) on the standard video VAE (`52.72–55.75 dB` PSNR), and **`14.4%–19.0%` lower peak VRAM** (`54.77–71.5 dB` PSNR) on image VAEs, with full VRAM release on unload.
- **6 GB+ Low-VRAM & Stability:** `11/11` full models (including 20 GB MiniMax-H3 + `1.87 GiB` LoRA) run zero-OOM at **`5.5 GiB`** free VRAM (saving up to **`4,207 MiB`** with zero quality loss), clean VRAM reclaim across repeated runs, and **`~0.27 s`** mid-run cancellation.
- **Lossless End-to-End Speedups:** Windows RTX 5060 Ti 8 GB vs `0.0.24`: MiniMax-H3 `A8W4` **`1.83×` (`−45.3%`)**, LTX-2.5 `INT8` **`1.21×` (`−17.1%`)**, MiniMax-H3 Flex 6-step 640p 124f **`1.13×` (`−11.7%`)**, Qwen-Image-2.1 `INT8` **`1.12×` (`−10.9%`)**.
- **Cleaner Audio Quality:** Reduced LTX-2.5 4-second speech error under default `auto` / 4-bit mode by **`65.6%`** (SM89), **`30.1%`** (SM120), and **`28.7%`** (SM75) with unchanged step speed.
- **Backward compatibility:** Compatible with Plugin `0.0.08`–`0.0.19` & SDK `0.0.08`+.

<details><summary>Earlier releases &amp; third-party attribution (see CHANGELOG.md)</summary>
  <ul>
    <li><strong>Engine 0.0.24 · Plugin 0.0.13:</strong> Native 4-SM support for official ComfyUI <code>INT8 ConvRot</code>, <code>A8W4</code> (Mixed &amp; Asymmetric), and SM120 <code>NVFP4</code> across 4 model families (<strong>1.09×–4.26×</strong> E2E, up to <strong>−11.0 GiB</strong> VRAM, <strong>17/17 GEMM</strong>, <strong>48/48 attention</strong>), <strong>100% offline with zero API key</strong>; verified <strong>6 GB+ low-VRAM streaming</strong> (<code>2.19–3.61 GiB</code> across Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV); backward compatible with Plugin <code>0.0.08</code>–<code>0.0.12</code> &amp; SDK <code>0.0.08</code>.</li>
    <li><strong>Engine 0.0.23 · Plugin 0.0.12:</strong> Integrated native <code>QuantFuncH3LatentUpscale</code> (<code>LBH 2D v1</code> pure-latent upscaler + <code>two_stage_sharp</code>), transparent post-decode clarity restoration, and improved timestep conditioning precision.</li>
    <li><strong>Plugin 0.0.11:</strong> Added <code>QuantFuncVideoResolution</code> &amp; <code>QuantFuncH3FlexScheduler</code> across all video workflows.</li>
    <li><strong>Plugin 0.0.10:</strong> Unified <code>sparse_attn</code> presets (<code>off</code> / <code>quality</code> / <code>balanced</code> / <code>fast</code>) across SM75–SM120.</li>
    <li><strong>Third-Party Attribution:</strong> <code>qf_h3_latent_upscaler.py</code> adapted from <a href="https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler">LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler</a> (MIT License, Copyright (c) 2026 LBH-123-AI); weights Apache-2.0.</li>
  </ul>
</details>

## Community

[Discord](https://discord.gg/jCp9TpFWcn) · [Website](https://www.quantfunc.com/) · [Docs](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [Methodology](https://www.quantfunc.com/methodology) · [Terms](https://www.quantfunc.com/terms) · [Privacy](https://www.quantfunc.com/privacy) · [License](https://www.modelscope.cn/models/QuantFunc/Plugin)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="WeChat Group">
</div>
