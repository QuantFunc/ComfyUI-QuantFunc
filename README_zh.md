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
  <a href="#性能基准测试">性能基准</a> &nbsp;·&nbsp;
  <a href="#画质与音视频实测">画质实测</a> &nbsp;·&nbsp;
  <a href="#支持的格式与模型">支持格式</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#minimax-h3-工作流">工作流</a> &nbsp;·&nbsp;
  <a href="#网络离线模式与用户条款">离线与条款</a>
</p>

---

# ComfyUI-QuantFunc

## 核心亮点

**QuantFunc** 原生 C++/CUDA ComfyUI 加速插件 —— **最快的扩散模型推理引擎**。零 Python 模型依赖，全面覆盖 **Turing (SM75)、Ampere (SM86)、Ada (SM89) 与 Blackwell (SM120)**，支持 **MiniMax-H3**、**LTX-2.5**、**Krea-2**、**Qwen-Image-2.1**、**MOSS-Image** 与 **MiniMax-H3-Image**。

- **旗舰 `QuantFunc INT4` + 最低 6 GB 显存可跑：** 支持低显存稳跑（`11/11` 全模型含 20 GB H3 INT8 + `1.87 GiB` LoRA 在 `5.5 GiB` 可用显存下实测零 OOM），**6 GB 以上显存即可运行**；33B MiniMax-H3 仅占 **`13.8–14.6 GiB`** 全量驻留、端到端快 **`1.44×–14.5×`**；**在 RTX 50 系（Blackwell / SM120）显卡上 `INT4` 性能与原生 `NVFP4` 持平甚至更快**（GEMM `1,008` vs ComfyUI `NVFP4` `1,003 TFLOPS`，MiniMax-H3 端到端 `3.13 s` vs `4.06 s`），横扫 **36/36 GEMM** 与 **48/48 注意力**（`i8`/`i4xi8`/`i4` 较 ComfyUI `INT8` 快至 **`1.75×`**、Blackwell 达 **`1,065 TFLOPS`**）。
- **直接跑官方量化权重（`INT8 ConvRot` / `A8W4` / `NVFP4`）同样端到端更快：** 无需转换权重，覆盖全部 **6 大模型系列**（含 100% 离线 **MOSS-Image** 与 **MiniMax-H3-Image** `INT8 ConvRot` / `A8W4`），直接拖入 ComfyUI 官方量化权重即可获得全模型加速 —— `INT8 ConvRot` 与 `A8W4` 端到端快 **`1.09×–1.78×`**，SM120 `NVFP4` 快 **`1.32×–4.26×`**，同时最高节省 **`11.0 GiB`** 峰值显存。
- **零侵入接入与即时免重载：** 6 大系列原生加载器（含 LTX-2.5 96 层量化 Connectors、`QuantFuncVideoResolution` 以及对齐官方 `VAELoader` 简洁样式的 **QuantFunc Fast VAE** / `QuantFuncH3VAE` 视频/图像 VAE）直接对接原生文本编码器与采样器；切换 `quality_enhance`、注意力、缓存或 LoRA 均原地复用模型不重载。
- **离线优先与零遥测：** 官方 `INT8 ConvRot` / `A8W4` / `SM120 NVFP4` **全程 100% 离线、无需 API Key**；`QuantFunc INT4` 仅首次加载缓存一次 metadata，后续全程离线、零后台心跳。

---

## 性能基准测试

### 1. 四大模型全格式端到端实测（`QuantFunc INT4` & 官方 `INT8 ConvRot` / `A8W4` / `NVFP4` 对比 Stock ComfyUI）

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

### 2. MiniMax-H3 FL2VA 四平台端到端 DiT 延迟与峰值显存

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

### 3. 四平台量化 GEMM（`17 / 17` 胜出 Stock ComfyUI）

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

### 4. 四平台量化注意力（`48 / 48` 全胜 · 性能与精度）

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
      <td align="left"><b>QuantFunc INT4</b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3、LTX-2.5、Krea-2、Qwen-Image-2.1</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code></b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3、LTX-2.5（含 Connectors）、Krea-2、Qwen-Image-2.1、MOSS-Image、MiniMax-H3-Image</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>A8W4 ConvRot</code></b> <i>(混合与非对称)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">MiniMax-H3、LTX-2.5、Krea-2、Qwen-Image-2.1、MOSS-Image、MiniMax-H3-Image</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ 原生</td>
      <td align="left">MiniMax-H3、LTX-2.5、Krea-2、Qwen-Image-2.1</td>
    </tr>
  </tbody>
</table>

> **需要将 BF16/FP16/FP32 浮点、FP8 或社区非标 INT8 转为标准 `INT8 ConvRot`？** 使用内置独立工具 [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py)（[使用指南 →](docs/checkpoint-convert.md)）—— 支持零 `torch` 1 ms `--inspect` 诊断、全部 8 大 QuantFunc 家族、无损方言规范化与 `--verify` 数值校验。

---

## 快速开始

1. 克隆到 `ComfyUI/custom_nodes`：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   ```
2. 重启 ComfyUI —— 插件自动下载并校验 SHA-256 安装匹配当前系统、CUDA 与 GPU 架构的原生引擎。
3. 将模型放入 `ComfyUI/models/diffusion_models/` 并导入 [示例工作流](example_workflows/)（带参考图工作流请先将 [内置参考图](example_workflows/assets/README.md) 放入 `ComfyUI/input`）。

**环境要求：** **6 GB 以上显存** NVIDIA GPU（SM75 / SM86 / SM89 / SM120）、Linux 或 Windows、CUDA 12/13。手动安装与排障见 [安装与使用指南](docs/USER_GUIDE.md)。

---

## MiniMax-H3 工作流

<table width="100%">
  <tr>
    <td align="center" width="500"><img src="example_workflows/assets/minimax_h3_fl2va_beach_reference.png" width="260" alt="FL2VA beach reference"><br><strong>首尾帧参考图</strong></td>
    <td align="center" width="500"><img src="example_workflows/assets/ComfyUI_temp_tupev_00031_.png" width="260" alt="Ref2VA armor reference"><br><strong>参考图</strong></td>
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
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-4step.json">FL2VA · 4 步</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-4step.json">Ref2VA · 4 步</a></td>
      <td align="left">4 步单采（官方 <code>INT8 ConvRot</code> + LightX2V 4 步 LoRA，<code>res_multistep</code> + <code>BasicScheduler</code>，推荐 <code><= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code>，默认 <code>640×640</code>）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json">FL2VA · 4 步双采</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json">Ref2VA · 4 步双采</a></td>
      <td align="left">1+3 两阶段纯潜空间双采（官方 <code>INT8 ConvRot</code> + LightX2V 4 步 LoRA，<code>res_multistep</code> + <code>BasicScheduler</code>，<code>768p 16:9</code>：低分 Stage 1 跑 1 步、<code>QuantFuncH3LatentUpscale</code> <code>2.0x</code>/<code>1.5x</code> 神经超分、高分 Stage 2 跑 3 步）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json">FL2VA · Flex 6 步</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json">Ref2VA · Flex 6 步</a></td>
      <td align="left">官方 <code>INT8 ConvRot</code> + <code>flex_bf16</code> LoRA 单采（<code>QuantFuncH3FlexScheduler</code> 6–10 步下拉）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json">FL2VA · Flex 双采</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json">Ref2VA · Flex 双采</a></td>
      <td align="left">3+3 两阶段 Flex 纯潜空间双采（官方 <code>INT8 ConvRot</code> + <code>flex_bf16</code> LoRA，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>）</td>
    </tr>
  </tbody>
</table>

**双采神经超分模型：** 下载 [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors)（Apache-2.0，[模型仓库](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)）至 `ComfyUI/models/latent_upscale_models/`（`sharpness = 3`，零 VAE 解码/重编码，解码后自动清晰度增强），或将 `upscale_model` 设为 `none` 回退 `nearest-exact`。[查看全部示例工作流 →](example_workflows/)

**高速 MiniMax-H3 视频与图像 VAE：** 全部 10 个 MiniMax 工作流均已接入 **QuantFunc Fast VAE**（`QuantFuncH3VAE`，对齐官方 `VAELoader` 简洁单下拉框样式，自动加速 MiniMax-H3 视频与图像 VAE）；音频 VAE 保持原生 `VAELoader`。

> **调优提示：** `quality_enhance` 默认开启（**建议文戏关闭提速、武戏开启保细节**）；追求极限画质可将 `attention_backend` 调为 `int8`/`fp16`、`sparse_attn` 调为 `quality`/`off`，并关闭 `block_cache`/`step_cache`（`0`）。

**参考条件加速（`refs_speedup`）：** 4 款支持参考条件加速的加载器（`MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1`、`MOSS-Image`）默认 `refs_speedup = False`，而仓库内置全部 13 份参考/编辑/视频示例工作流默认开启 `refs_speedup = True`，按参考连线顺序自动提速（MiniMax-H3 4 步尾步恢复全量参考，Flex 6 步最后 2 步恢复全量参考）；需要自定义蒙版或手动调参时，可串联可选的独立 `QuantFuncConditionSelect` 节点完全接管。

---

## 网络、离线模式与用户条款

> **核心结论 —— 离线优先、零遥测、零后台心跳：**
> 绝不上传任何提示词、媒体或工作流。官方量化格式**全程 100% 离线、无需 API Key**；`QuantFunc INT4` 仅首次加载缓存一次 metadata，后续全程离线。

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="270">使用场景</th>
      <th align="left" width="200">网络行为</th>
      <th align="left" width="530">详细说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code> / <code>A8W4</code> / <code>NVFP4</code> 模型</b></td>
      <td align="left"><b>100% 全离线</b></td>
      <td align="left">运行期零网络请求、无需 API Key、无需下载 metadata。</td>
    </tr>
    <tr>
      <td align="left"><b>QuantFunc <code>INT4</code> 系列模型</b></td>
      <td align="left"><b>仅首次加载联网一次</b></td>
      <td align="left">首次加载一次性 HTTPS 下载并缓存 metadata；后续全程 100% 离线、零心跳。</td>
    </tr>
    <tr>
      <td align="left"><b>引擎自动安装 / 启动更新检查</b></td>
      <td align="left">启动后台检查 <i>(断网自动回退)</i></td>
      <td align="left">开源 Python 仅拉取静态 <code>version.json</code>（无密钥/无遥测）；断网时自动使用本地已装引擎；设置 <code>QF_AUTO_UPDATE=0</code> 或 <code>QF_NATIVE_SO_PATH</code> 可彻底关闭。</td>
    </tr>
  </tbody>
</table>

完整网络规范：[`docs/NETWORK.md`](docs/NETWORK.md) · 更新日志：[`CHANGELOG.md`](CHANGELOG.md) · 使用条款：[`LICENSE`](LICENSE) / [官网条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · 安全说明：[`SECURITY.md`](SECURITY.md)

---

## 近期更新与致谢

### Engine 0.0.25 · Plugin 0.0.19

- **MiniMax-H3 示例工作流全量切官方 `INT8 ConvRot` + 非 6 步接入 LightX2V 4 步 LoRA（`0.0.19`）：** 全部 8 份 MiniMax-H3 视频示例工作流底模统一切换为 `Comfy-Org/MiniMax-H3` 官方 `INT8 ConvRot`（100% 离线免 API Key），4 份非 6 步工作流默认通过 `QuantFuncNativeLoRA` 挂载 LightX2V 4 步 768p ComfyUI LoRA 并统一为 4 步（双采 `2+2` 步、`res_multistep`、`block_cache=0.0`），持续启用 `QuantFunc Fast VAE` 与 `pinned_memory=False`；直接复用 Engine `0.0.25` 无需重下。

- **全系默认关闭 `pinned_memory` 与工作流文档更新（`0.0.18`）：** 全部 6 个模型加载器（含 `QuantFuncLTXLoader`）及全部 20 份示例工作流统一默认关闭 `pinned_memory`（`False`）；全部 10 份 MiniMax 工作流持续启用 `QuantFunc Fast VAE`（`QuantFuncH3VAE`），视频默认权重保留 `minimax_h3_video_vae_int8_convrot.safetensors` 并补注可选轻量 `minimax-h3-fast-vae-int8.safetensors`，同时包含 `QF_AUTO_UPDATE=0` 离线控制与文档规范化；直接复用 Engine `0.0.25` 无需重下。
- **独立 `INT8 ConvRot` 权重诊断与转换工具（`0.0.17`）：** 新增 [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py)（[使用指南](docs/checkpoint-convert.md)），支持零 `torch` 1 ms `--inspect` 头部诊断、全部 8 大模型家族 BF16/FP16/FP32/FP8 浮点及量化权重转换、社区非标 `INT8` 方言无损重打包或补旋转规范化、`--verify` 双路径校验与原子写盘；直接复用 Engine `0.0.25` 无需重下。
- **VAE 极速按需加载（`0.0.16`）：** `QuantFunc Fast VAE` 支持按需加载（解码前 **`0 B`** 显存、二次热复用约 **`11–16 ms`**），参考图编码按需读权重更省 CPU 内存，多轮生成卸载后显存完整归零且重载完全一致，并默认关闭 `pinned_memory`（`False`）；直接复用 Engine `0.0.25` 无需重下。

- **VAE 节点命名优化（`0.0.15`）：** 将 `QuantFuncH3VAE` 显示名调整为 **`QuantFunc Fast VAE`**（内部节点 ID 不变，100% 兼容既有工作流），8 个 MiniMax-H3 视频工作流标题同步为 `QuantFunc Fast VAE (video)`。更新插件后请重启 ComfyUI；`MiniMax-H3-Image` / `MOSS-Image` 工作流需配合较新版官方 ComfyUI（如 `v0.47.0`+）。
- **新增两大图像模型（`100% 离线、无需 API Key`）：** 原生支持 **MOSS-Image** 与 **MiniMax-H3-Image**（`INT8 ConvRot` / `A8W4`），配套提供 `t2i` 与 `edit` 示例工作流。
- **MiniMax-H3 视频与图像 VAE 全面提速降显存（`QuantFunc Fast VAE`）：** 简洁单下拉框样式并接入全部 10 个 MiniMax 工作流（音频 VAE 保持原生 `VAELoader`）：轻量视频 VAE 解码提速最高 **`6.24×`**（对比分块 PyTorch **`3.18×–7.14×`**，`52.47–54.83 dB` PSNR）；标准视频 VAE 提速 **`1.07×–1.33×`** 且峰值显存降低 **`1.95×–2.15×`**（对比分块 PyTorch 提速 **`3.19×–6.93×`**、显存降低 **`2.7×–3.4×`**，`52.72–55.75 dB` PSNR）；图像 VAE 保持 **`54.77–71.5 dB`** 高保真画质且峰值显存降低 **`14.4%–19.0%`**，卸载后显存彻底释放。
- **6 GB+ 低显存稳跑与稳定性提升：** `11/11` 全系模型（含 20 GB MiniMax-H3 + `1.87 GiB` LoRA）在 **`5.5 GiB`** 可用显存下实测零 OOM（LoRA 场景最高省 **`4,207 MiB`** 且画质零损）；连续多次生成完整回收显存，中途取消响应约 **`0.27 s`**。
- **端到端无损提速：** Windows RTX 5060 Ti 8 GB 对比 `0.0.24` 实测：MiniMax-H3 `A8W4` **`1.83×`（耗时 `−45.3%`）**、LTX-2.5 `INT8` **`1.21×`（`−17.1%`）**、MiniMax-H3 Flex 6 步 640p 124 帧 **`1.13×`（`−11.7%`）**、Qwen-Image-2.1 `INT8` **`1.12×`（`−10.9%`）**。
- **音频质量显著提升：** 默认 `auto` / 4-bit 模式下 LTX-2.5 4 秒人声误差分别降低 **`65.6%`**（SM89）、**`30.1%`**（SM120）、**`28.7%`**（SM75），生成速度基本持平。
- **向后兼容：** 持续兼容 Plugin `0.0.08`–`0.0.19` 与 SDK `0.0.08`+。

<details><summary>历史版本与第三方致谢（详见 CHANGELOG.md）</summary>
  <ul>
    <li><strong>Engine 0.0.24 · Plugin 0.0.13：</strong> 四代 GPU 原生支持 ComfyUI 官方 <code>INT8 ConvRot</code>、<code>A8W4</code>（混合与非对称）与 SM120 <code>NVFP4</code>，覆盖全部 4 大模型系列（端到端 <strong>1.09×–4.26×</strong>、最高省 <strong>11.0 GiB</strong> 显存、<strong>17/17 GEMM</strong>、<strong>48/48 注意力</strong>），<strong>全程 100% 离线、无需 API Key</strong>；通过 <strong>6 GB+ 低显存流式实测</strong>（<code>2.19–3.61 GiB</code> 覆盖 Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV）；向后兼容 Plugin <code>0.0.08</code>–<code>0.0.12</code> 与 SDK <code>0.0.08</code>。</li>
    <li><strong>Engine 0.0.23 · Plugin 0.0.12：</strong> 内置 <code>QuantFuncH3LatentUpscale</code> 纯潜空间神经超分（<code>LBH 2D v1</code> + <code>two_stage_sharp</code>）、解码后自动清晰度增强与更高精度的时间步条件计算。</li>
    <li><strong>Plugin 0.0.11：</strong> 全部视频工作流接入 <code>QuantFuncVideoResolution</code> 与 <code>QuantFuncH3FlexScheduler</code>。</li>
    <li><strong>Plugin 0.0.10：</strong> 全平台统一 <code>sparse_attn</code> 档位（<code>off</code> / <code>quality</code> / <code>balanced</code> / <code>fast</code>）。</li>
    <li><strong>第三方致谢：</strong> <code>qf_h3_latent_upscaler.py</code> 结构改编自 <a href="https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler">LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler</a>（MIT），权重遵循 Apache-2.0。</li>
  </ul>
</details>

## 社区与交流

[Discord](https://discord.gg/jCp9TpFWcn) · [官网](https://www.quantfunc.com/) · [文档](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [评测方法](https://www.quantfunc.com/methodology) · [条款](https://www.quantfunc.com/terms) · [隐私](https://www.quantfunc.com/privacy) · [许可与发布](https://www.modelscope.cn/models/QuantFunc/Plugin)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="微信群">
</div>
