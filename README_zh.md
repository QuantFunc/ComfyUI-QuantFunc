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
  <a href="#支持的模型系列13-大系列">支持模型 (13)</a> &nbsp;·&nbsp;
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

**QuantFunc** 原生 C++/CUDA 扩散模型推理引擎 —— 零 Python 模型依赖，覆盖 **SM75 / SM86 / SM89 / SM120**（Linux & Windows，CUDA 12/13），**仅替换 1 个加载器即可接入 13 大模型系列与 38 份即拖即跑工作流**。

- **全格式极速制霸：** 最高 **`14.5×`** 端到端提速（13 系列 × 4 代卡实测 **`1.10×–11.30×`**）；旗舰 `QuantFunc INT4` 在 RTX 50 系（SM120）上持平甚至反超原生 `NVFP4`（GEMM `1,008` vs `1,003 TFLOPS`，MiniMax-H3 `3.13 s` vs `4.06 s`），横扫 **36/36 GEMM** 与 **48/48 注意力**（至 **`1.75×`**，Blackwell 达 **`1,065 TFLOPS`**）；直接拖入官方 `INT8 ConvRot` / `A8W4` / `NVFP4` 权重零转换亦享 **`1.09×–4.26×`** 提速。
- **低显存稳跑零 OOM：** 最低 **`6 GB`** 显卡即可运行（`11/11` 全模型 **`5.5 GiB`** 可用显存实测零 OOM），峰值显存最高直降 **`13.5 GiB`**，33B MiniMax-H3 仅占 **`13.8–14.6 GiB`** 全量驻留。
- **一步替换 + 通用高速 VAE：** 覆盖全部 13 大原生系列模型与加载器，直连 ComfyUI 原生文本编码器、LoRA 与采样器；单选框 **`QuantFuncFastVAE`** 内置默认最优加速配方（零调参），原生覆盖 12/13 系列 2D/3D VAE，未支持模型自动透明回退（保留旧版 `QuantFuncH3VAE` 向后兼容）。
- **开箱即用工作流：** 随仓提供 **38 份工作流**（36 份生成工作流，其中 8 份 MiniMax-H3 视频内置默认静音按需人脸精修分组、其余 28 份保持纯净 + 2 份独立人脸精修后处理）。
- **零静默拉取与离线优先：** ComfyUI 启动 **0 后台联网、0 遥测**；随时手动执行 `python update.py` 一键更新插件与引擎；官方格式全程 **100% 离线免 API Key**。

**参数切换零重载：** 切换 `quality_enhance`、注意力模式、缓存或 LoRA 均原地复用已加载模型，仅更换底模文件或切换 `pinned_memory` 时重新加载。

---

## 支持的模型系列（13 大系列）

全部 **13 大模型系列** 均配备专属原生加载器（`QuantFunc*Loader`）、自动 safetensors 头部核验与即拖即跑工作流（[`example_workflows/`](example_workflows/)）：

| 模型系列 | ComfyUI 加载器节点 | 支持范围与说明 | 推荐高速 VAE 节点 |
|---|---|---|---|
| **MiniMax-H3** *(音视频)* | `QuantFuncH3Loader` | FL2VA & Ref2VA（4 步与 6 步 Flex，单采 / 渐进无重启双采） | `QuantFuncFastVAE` *(minimax_h3_video_vae)* |
| **MiniMax-H3-Image** | `QuantFuncH3ImageLoader` | 文生图与图像编辑 | `QuantFuncFastVAE` *(minimax_h3_image_vae)* |
| **LTX-2.5** *(22B AV)* | `QuantFuncLTXLoader` | 音视频双阶段 + 96 层量化 Connectors | 原生 `VAELoader` |
| **Krea-2** | `QuantFuncKrea2Loader` | Turbo 文生图（单采/双采） | `QuantFuncFastVAE` *(qwen_image_vae)* |
| **Qwen-Image-2.1** | `QuantFuncQwenImage21Loader` | 文生图、透明通道 RGBA、单图与多图编辑 | `QuantFuncFastVAE` *(qwen_image_2.1_vae · RGBA)* |
| **MOSS-Image** | `QuantFuncMOSSImageLoader` | 文生图、图像编辑与 Control 适配器 | `QuantFuncFastVAE` *(flux2-vae)* |
| **FLUX.2** *(v0.0.27 新增)* | `QuantFuncFlux2Loader` | Klein 4B / 9B（Base & Distilled）与 Dev 32B（文生图 + 多图编辑） | `QuantFuncFastVAE` *(flux2-vae)* |
| **FLUX.3 Image** *(v0.0.27 新增)* | `QuantFuncFlux3Loader` | 5.6B Base 与蒸馏版（文生图 + 多图编辑） | `QuantFuncFastVAE` *(flux2-vae)* |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** *(v0.0.27 新增)* | `QuantFuncQwenImageLoader` | 2512 文生图、Edit 2509 / 2511、Layered *（与 Qwen-Image-2.1 区分；基准采用 `Qwen-Image-Edit 2511` 权重，原生兼容 Qwen-Image 60L 与 Edit 架构）* | `QuantFuncFastVAE` *(qwen_image_vae)* |
| **Wan 2.2 专用** *(v0.0.27 新增)* | `QuantFuncWan22Loader` | **仅支持 Wan 2.2**：A14B 高/低噪双专家自动无缝切换与 TI2V-5B 48ch *（拒绝 Wan 2.1 / CLIP-I2V / VACE）* | `QuantFuncFastVAE` *(wan_2.1_vae / wan2.2_vae)* |
| **Ideogram 4.6 dev** *(v0.0.27 新增)* | `QuantFuncIdeogram46Loader` | **仅支持 4.6 dev**：12 步免 CFG 文生图 + 多图编辑 + `QuantFuncIdeogram46Scheduler` *（拒绝旧版 4.0）* | `QuantFuncFastVAE` *(flux2-vae)* |
| **Z-Image** *(v0.0.27 新增)* | `QuantFuncZImageLoader` | Turbo、Base 与 Omni 多图编辑 *（拒绝 Lumina-2.0 / PixelSpace）* | `QuantFuncFastVAE` *(ae.safetensors)* |
| **FIBO 2.0** *(v0.0.27 新增)* | `QuantFuncFibo2Loader` | `dev`（50 步文生图 + `text_render` + 多图编辑）与 `edit-turbo`（4 步编辑） | `QuantFuncFastVAE` *(flux2-vae)* |

> **高速 VAE 与基准范围：** **`QuantFuncFastVAE`** 与原生 `VAELoader` 同样仅需选择 `vae_name`，自动按内置最优配方加速上表 12 大系列 VAE 并对未支持 VAE 透明回退（LTX-2.5 高速 VAE 将在后续版本支持）；所有 10 款参考条件系列均内置 `refs_speedup` 一键提速。下方已收录 **13 大系列 × 四代 GPU** 真机端到端总表（`LTX-2.5` 保留既有四平台 DiT 实测，`Ideogram 4.6 dev` 四平台实测数据将在后续补充）。

---

## 性能基准测试

### 1. 全 13 大模型系列 × 四代 GPU（SM75/SM86/SM89/SM120）端到端实测对比 Stock ComfyUI（DiT + Fast VAE）

> **核心结论 —— 全 13 大模型系列 × 四代 GPU 实测总览：**
> - **4 款已发布 `QuantFunc INT4` 模型**（**MiniMax-H3 FL2VA**、**LTX-2.5**、**Qwen-Image-2.1**、**Krea-2 Turbo**）结合 **`QuantFuncFastVAE`** 在已实测平台上全线胜出 Stock ComfyUI：SM120 / SM89 / SM86 端到端提速 **`1.26×–1.81×`**，**SM75 T4 (16 GB)** 提速高达 **`5.20×`**（MiniMax-H3 `55.09 s` vs `286.30 s`），端到端显存最高直降 **`6.9 GiB`**（LTX-2.5 沿用已验证 v0.0.26 四平台 DiT 实测，峰值显存直降 **`13.5 GiB`**）。
> - **7 款 v0.0.27 新增系列与 2 款既有非-INT4 系列**（*适用模型 `QuantFunc INT4`：敬请期待；`Ideogram 4.6 dev` 仅支持自备官方权重（非商协议）*）：**8 款已实测系列中有 7 款**（`MOSS-Image`、`FLUX.2`、`FLUX.3`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)`、`Wan 2.2`、`Z-Image`、`FIBO 2.0`）基于原生量化核函数 + `QuantFuncFastVAE` + `refs_speedup` 在四代显卡全线提速 —— SM120 / SM89 / SM86 提速 **`1.10×–2.34×`**，**SM75 T4 (16 GB)** 提速高达 **`1.76×–11.30×`**，将原生 ComfyUI 在 T4 上因 CPU 卸载导致的极慢耗时（`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`、`Wan 2.2` `407.30 s`）变为流畅 GPU 执行（`96.78 s`、`14.68 s`、`230.42 s`）；**`MiniMax-H3-Image`** 实测为 **`1.49×`**（SM120）/ **`1.36×`**（SM89）/ **`0.80×`**（SM86，`4.89 s` vs `3.93 s`）/ **`0.99×`**（SM75，`19.47 s` vs `19.33 s`）；**`Ideogram 4.6 dev`** 四平台实测数据将在后续补充。

同口径暖启动端到端耗时（**DiT + VAE 解码**，QuantFunc 对比 Stock ComfyUI）与峰值显存（**SM120 RTX PRO 6000 / SM89 L40S / SM86 A10G / SM75 T4 16 GB**）：

<table width="100%">
  <thead>
    <tr>
      <th align="left" width="165">模型系列</th>
      <th align="center" width="105"><code>QF INT4</code></th>
      <th align="center" width="100">高速 VAE</th>
      <th align="right" width="155">SM120 · RTX PRO 6000</th>
      <th align="right" width="155">SM89 · L40S</th>
      <th align="right" width="155">SM86 · A10G</th>
      <th align="right" width="165">SM75 · T4 (16 GB)³</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><b>MiniMax-H3 FL2VA</b><br><i>(640²×73 帧 · 4 步)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.32\textsf{ s} \cdot 1.48\times}}$<br><i>(vs 4.92 s · 21.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{5.75\textsf{ s} \cdot 1.56\times}}$<br><i>(vs 8.97 s · 21.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{16.52\textsf{ s} \cdot 1.81\times}}$<br><i>(vs 29.91 s · 14.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{55.09\textsf{ s} \cdot 5.20\times}}$<br><i>(vs 286.30 s · 14.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>LTX-2.5 (22B AV)¹</b><br><i>(768×512×49 帧 · 4 步)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="center">原生 VAE</td>
      <td align="right">$\color{#D92D20}{\mathbf{0.83\textsf{ s} \cdot 1.43\times}}$<br><i>(vs 1.18 s · 16.6 G)¹</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.44\textsf{ s} \cdot 1.78\times}}$<br><i>(vs 2.56 s · INT8)¹</i></td>
      <td align="right"><b>4.71 s</b><br><i>(3.5 G 流式)¹</i></td>
      <td align="right"><b>13.30 s</b><br><i>(3.6 G 流式)¹</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image-2.1</b><br><i>(1024² · 6 步)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{0.69\textsf{ s} \cdot 1.26\times}}$<br><i>(vs 0.88 s · 10.0 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.10\textsf{ s} \cdot 1.29\times}}$<br><i>(vs 1.42 s · 9.6 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{3.37\textsf{ s} \cdot 1.32\times}}$<br><i>(vs 4.44 s · 9.2 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{13.11\textsf{ s} \cdot 2.50\times}}$<br><i>(vs 32.74 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Krea-2 Turbo</b><br><i>(1024² · 8 步)</i></td>
      <td align="center"><b>✅ 已发布</b></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.19\textsf{ s} \cdot 1.75\times}}$<br><i>(vs 2.07 s · 12.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{1.97\textsf{ s} \cdot 1.80\times}}$<br><i>(vs 3.54 s · 11.8 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.22\textsf{ s} \cdot 1.62\times}}$<br><i>(vs 10.10 s · 11.4 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{20.68\textsf{ s} \cdot 1.79\times}}$<br><i>(vs 36.95 s · 11.4 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MiniMax-H3-Image</b><br><i>(1024² · 6 步 INT8)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.48 s · 1.49×</b><br><i>(vs 0.71 s · 22.6 G)</i></td>
      <td align="right"><b>0.72 s · 1.36×</b><br><i>(vs 0.98 s · 22.4 G)</i></td>
      <td align="right">4.89 s · 0.80×<br><i>(vs 3.93 s · 20.7 G)</i></td>
      <td align="right">19.47 s · 0.99×<br><i>(vs 19.33 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>MOSS-Image</b><br><i>(1024² · 20 步 INT8)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>3.40 s · 1.10×</b><br><i>(vs 3.75 s · 8.5 G)</i></td>
      <td align="right"><b>4.97 s · 1.18×</b><br><i>(vs 5.86 s · 8.3 G)</i></td>
      <td align="right"><b>16.94 s · 1.19×</b><br><i>(vs 20.11 s · 7.9 G)</i></td>
      <td align="right"><b>48.89 s · 1.76×</b><br><i>(vs 86.17 s · 8.8 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.2 (Klein 4B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.49 s · 1.96×</b><br><i>(vs 0.96 s · 9.8 G)</i></td>
      <td align="right"><b>0.76 s · 1.94×</b><br><i>(vs 1.47 s · 9.6 G)</i></td>
      <td align="right"><b>2.43 s · 1.88×</b><br><i>(vs 4.56 s · 9.3 G)</i></td>
      <td align="right"><b>6.58 s · 2.58×</b><br><i>(vs 16.97 s · 9.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FLUX.3 (Image 5.6B)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.56 s · 1.51×</b><br><i>(vs 0.85 s · 10.4 G)</i></td>
      <td align="right"><b>0.86 s · 1.54×</b><br><i>(vs 1.32 s · 10.1 G)</i></td>
      <td align="right"><b>2.80 s · 1.55×</b><br><i>(vs 4.33 s · 9.9 G)</i></td>
      <td align="right"><b>7.88 s · 2.27×</b><br><i>(vs 17.86 s · 10.6 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Qwen-Image / Qwen-Image-Edit 2511 (60L)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right">$\color{#D92D20}{\mathbf{6.78\textsf{ s} \cdot 2.33\times}}$<br><i>(vs 15.76 s · 22.5 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{11.37\textsf{ s} \cdot 2.34\times}}$<br><i>(vs 26.64 s · 22.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{34.65\textsf{ s} \cdot 2.27\times}}$<br><i>(vs 78.67 s · 21.3 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{96.78\textsf{ s} \cdot 7.94\times}}$<br><i>(vs 768.59 s · 15.0 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Wan 2.2 (A14B 双专家)</b><br><i>(双主干零停顿切换)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>15.24 s · 1.58×</b><br><i>(vs 24.03 s · 23.0 G)</i></td>
      <td align="right"><b>27.22 s · 1.58×</b><br><i>(vs 43.06 s · 22.8 G)</i></td>
      <td align="right"><b>84.28 s · 1.41×</b><br><i>(vs 118.91 s · 21.2 G)</i></td>
      <td align="right"><b>230.42 s · 1.77×</b><br><i>(vs 407.30 s · 14.5 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Z-Image (Turbo/Omni)</b><br><i>(INT8 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.98 s · 1.85×</b><br><i>(vs 1.81 s · 10.1 G)</i></td>
      <td align="right"><b>1.54 s · 1.84×</b><br><i>(vs 2.83 s · 9.9 G)</i></td>
      <td align="right"><b>5.10 s · 1.74×</b><br><i>(vs 8.85 s · 9.7 G)</i></td>
      <td align="right"><b>15.63 s · 2.24×</b><br><i>(vs 34.95 s · 10.3 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>FIBO 2.0 (dev/turbo)</b><br><i>(A8W4 + <code>refs_speedup</code>)</i></td>
      <td align="center"><i>敬请期待</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><b>0.99 s · 1.83×</b><br><i>(vs 1.81 s · 10.5 G)</i></td>
      <td align="right"><b>1.66 s · 1.88×</b><br><i>(vs 3.13 s · 10.3 G)</i></td>
      <td align="right"><b>5.23 s · 1.80×</b><br><i>(vs 9.44 s · 10.1 G)</i></td>
      <td align="right">$\color{#D92D20}{\mathbf{14.68\textsf{ s} \cdot 11.30\times}}$<br><i>(vs 165.86 s · 10.1 G)</i></td>
    </tr>
    <tr>
      <td align="left"><b>Ideogram 4.6 dev²</b><br><i>(12 步免 CFG)</i></td>
      <td align="center"><i>仅支持自备官方权重（非商协议）</i></td>
      <td align="center"><code>FastVAE</code></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
      <td align="right"><i>后续补充</i></td>
    </tr>
  </tbody>
</table>

- *¹ **LTX-2.5 (22B AV)** 当前使用 ComfyUI 原生 `VAELoader`（LTX-2.5 高速 VAE 将在后续版本支持）；上表保留经核验的 v0.0.26 四平台真机 DiT 实测数据（SM120 `QF INT4` `0.83 s` vs Stock `INT8` `1.18 s`、省 `13.5 G`；SM89 `QF INT8` `1.44 s` vs `2.56 s`；SM86 A10 与 SM75 T4 6 GB+ `pinned_memory` 流式 `4.71 s` 与 `13.30 s`，峰值仅 `3.49–3.61 G`），后续将同步补齐更新。*
- *² **Ideogram 4.6 dev** 官方权重受 Ideogram 4.6 非商业许可协议（`Ideogram 4.6 Non-Commercial License`）约束（**仅支持自备官方权重** —— 本插件仅提供本地加载与加速代码，不分发商业化 Ideogram 4.6 衍生权重）；四平台端到端实测数据将在后续补充（`QuantFuncIdeogram46Loader`、`QuantFuncIdeogram46Scheduler` 与 `QuantFuncFastVAE` 已随包出货并通过单测）。*
- *³ **SM75 (T4 16 GB)、Qwen-Image-Edit 2511 实测口径与同格式 `INT8` 全面领先：** `Qwen-Image / Qwen-Image-Edit 2511 (60L)` 行基准测试采用 `qwen_image_edit_2511_int8_convrot.safetensors` 配合 `refs_speedup` 实测，原生兼容 Qwen-Image 60L 与 Qwen-Image-Edit 架构。在 16 GB T4 上，原生 ComfyUI 对大模型回退重度 CPU 卸载 / FP32（`MiniMax-H3` `286.30 s`、`Qwen-Image / Qwen-Image-Edit 2511 (60L)` `768.59 s`、`FIBO 2.0` `165.86 s`、`Wan 2.2` `407.30 s`），而 QuantFunc 原生运行 SM75 FP16 + INT4/INT8 Tensor Core（`5.20×`、`7.94×`、`11.30×`、`1.77×`）。即使使用同一份官方 `INT8` 权重配合 `QuantFuncFastVAE`，QuantFunc 在四代 GPU 上同样全面胜出 Stock ComfyUI：**MiniMax-H3** `1.41× / 1.48× / 1.32× / 4.34×`、**Qwen-Image-2.1** `1.28× / 1.28× / 1.23× / 2.23×`、**Krea-2 Turbo** `1.68× / 1.76× / 1.52× / 1.51×`（SM120 / SM89 / SM86 / SM75）。*

### 2. 四款已发布 `QuantFunc INT4` 模型全格式对比（`INT4` / `INT8` / `A8W4` / `NVFP4`，SM120）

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

### 3. MiniMax-H3 FL2VA 四平台端到端 DiT 延迟与峰值显存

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

### 4. 四平台量化 GEMM（`17 / 17` 胜出 Stock ComfyUI）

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

### 5. 四平台量化注意力（`48 / 48` 全胜 · 性能与精度）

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
      <td align="left">MiniMax-H3、LTX-2.5、Krea-2、Qwen-Image-2.1<i>（其余 8 大系列：敬请期待；Ideogram 4.6 dev：仅支持自备官方权重（非商协议））</i></td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>INT8 ConvRot</code></b></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">全部 13 大系列（MiniMax-H3、MiniMax-H3-Image、LTX-2.5 含 Connectors、Krea-2、Qwen-Image-2.1、MOSS-Image、FLUX.2、FLUX.3、Qwen-Image / Qwen-Image-Edit 2511 (60L)、Wan 2.2、Ideogram 4.6 dev、Z-Image、FIBO 2.0）</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>A8W4 ConvRot</code></b> <i>(混合与非对称)</i></td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="center">✅</td>
      <td align="left">全部 13 大系列（自动逐层识别格式）</td>
    </tr>
    <tr>
      <td align="left"><b>官方 <code>NVFP4</code></b></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">✅ 原生</td>
      <td align="left">全部 13 大系列（Blackwell SM120 原生 FP4 加速）</td>
    </tr>
  </tbody>
</table>

> **需要将 BF16/FP16/FP32 浮点、FP8 或社区非标 INT8 转为标准 `INT8 ConvRot`（或 4D/5D VAE `int8_tensorwise`）？** 使用内置独立工具 [`scripts/qf_checkpoint_convert.py`](scripts/qf_checkpoint_convert.py)（[使用指南 →](docs/checkpoint-convert.md)）—— 支持零 `torch` 1 ms `--inspect` 诊断、全部 13 大 Transformer 家族 + LTX Connectors + 通用/H3 VAE、无损方言规范化与 `--verify` 数值校验。

---

## 快速开始

1. 克隆到 `ComfyUI/custom_nodes`：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/QuantFunc/ComfyUI-QuantFunc.git
   cd ComfyUI-QuantFunc
   ```
2. 执行一键命令安装或更新 SHA-256 校验的原生引擎（**ComfyUI 启动绝不自动联网或后台下载**）：
   ```bash
   # Linux / 标准 Python 环境
   python3 update.py --engine-only

   # Windows ComfyUI 整合包（在 ComfyUI\custom_nodes\ComfyUI-QuantFunc 目录内运行）
   ..\..\..\python_embeded\python.exe update.py --engine-only
   ```
   后续如需同时更新插件代码（`git pull --ff-only`）与原生引擎，直接运行 `python3 update.py`（Windows 运行 `..\..\..\python_embeded\python.exe update.py`）；可加 `--check` 或 `--dry-run` 仅检查不改盘。
3. 重启 ComfyUI，将模型放入 `ComfyUI/models/diffusion_models/` 并导入仓库内 **38 份 [示例工作流](example_workflows/)** 之一（带参考图工作流请先将 [内置参考图](example_workflows/assets/README.md) 放入 `ComfyUI/input`）。

**环境要求：** **6 GB 以上显存** NVIDIA GPU（SM75 / SM86 / SM89 / SM120）、Linux 或 Windows、CUDA 12/13。自定义镜像源、离线部署与排障见 [安装与使用指南](docs/USER_GUIDE.md)。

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
      <td align="left">QuantFunc 预融合 <code>INT8 ConvRot</code>（<code>minimax_h3_{fl2va,ref2va}_4step_quantfunc_int8convRot.safetensors</code>）+ 默认 Bypass（<code>mode: 4</code>）的 <code>QuantFuncNativeLoRA</code> 演示位 + <code>QuantFuncFastVAE</code>，<code>euler</code> + <code>QuantFuncH3FlexScheduler</code> <code>curved_4step</code>，预置 <code>sparse_attn = fast</code>、<code>quality_enhance = false</code>、<code>refs_speedup = true</code>，推荐 <code>&lt;= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code></td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json">FL2VA · 4 步双采</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json">Ref2VA · 4 步双采</a></td>
      <td align="left">2+2 渐进纯潜空间双采（<code>QuantFuncH3ProgressiveSampler</code> 单流无重启音频衔接 + FP32 神经超分 <code>sharpness = 1</code>，QuantFunc 预融合 <code>INT8 ConvRot</code> + Bypass LoRA 演示位 + <code>QuantFuncFastVAE</code>，<code>euler</code> + <code>curved_4step</code>，预置 <code>sparse_attn = fast</code>、<code>quality_enhance = false</code>、<code>refs_speedup = true</code>，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>）</td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step.json">FL2VA · Flex 6 步</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step.json">Ref2VA · Flex 6 步</a></td>
      <td align="left">QuantFunc 预融合 <code>INT8 ConvRot</code>（<code>minimax_h3_{fl2va,ref2va}_6step_quantfunc_int8convRot.safetensors</code>）+ 默认 Bypass（<code>mode: 4</code>）的 <code>QuantFuncNativeLoRA</code> 演示位 + <code>QuantFuncFastVAE</code>，<code>euler</code> + <code>QuantFuncH3FlexScheduler</code> 4/6/7/8/9/10 步下拉，预置 <code>sparse_attn = balanced</code>、<code>quality_enhance = false</code>、<code>refs_speedup = true</code>，推荐 <code>&lt;= 480p</code> 或方形/<code>4:3</code>/<code>3:2</code></td>
    </tr>
    <tr>
      <td align="left"><a href="example_workflows/QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json">FL2VA · Flex 6 步双采</a> / <a href="example_workflows/QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json">Ref2VA · Flex 6 步双采</a></td>
      <td align="left">3+3 渐进纯潜空间双采（<code>QuantFuncH3ProgressiveSampler</code> 单流无重启音频衔接 + FP32 神经超分 <code>sharpness = 1</code>，QuantFunc 预融合 <code>INT8 ConvRot</code> + Bypass LoRA 演示位 + <code>QuantFuncFastVAE</code>，预置 <code>sparse_attn = balanced</code>、<code>quality_enhance = false</code>、<code>refs_speedup = true</code>，推荐 <code>768p</code>/<code>1080p</code> 宽屏或 <code>1080p 1:1</code>）</td>
    </tr>
  </tbody>
</table>

**双采 FP32 2D/3D 神经超分模型：** 下载 [`minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors)（Apache-2.0，[模型仓库](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)）至 `ComfyUI/models/latent_upscale_models/`。`QuantFuncH3ProgressiveSampler`（用于全部 4 份双采工作流 — 4 步 `2+2` 与 Flex 6 步 `3+3` — 确保音画单流无重启）与独立 `QuantFuncH3LatentUpscale` 均全 **FP32** 执行、自动识别 **2D / 3D** 权重、默认 `sharpness = 1`（零 VAE 解码/重编码，解码后自动清晰度增强），设为 `none` 可回退 `nearest-exact`。[查看全部示例工作流 →](example_workflows/)

**工作流内按需静音 + 独立人脸 / 区域精修（`QuantFuncFaceDetect` → `QuantFuncRegionRefine`）：** 全部 **8 份 MiniMax-H3 视频生成工作流**右侧内置蓝色 **`Optional Face Refine`** 分组，默认静音屏蔽（`mode: 2`，日常出片零额外开销），100% 复用当前工作流已加载的模型、`QuantFuncFastVAE`、条件与音轨（零重复加载器）；如需继续修脸，右键分组选择 **Set Group Nodes to Always**（或按 `Ctrl+M` 取消静音）即可并排输出 `_face_refined` 视频（将上游种子设为 `fixed` 可复用 ComfyUI 缓存直接精修而无需重新扩散）。其余 28 份生成工作流保持纯净，同时保留 2 份独立后处理工作流处理磁盘已有素材：[`QuantFunc-FaceRefine-Video.json`](example_workflows/QuantFunc-FaceRefine-Video.json)（`LoadVideo -> GetVideoComponents -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> CreateVideo -> SaveVideo`，完整无损保留原片 `audio`/`fps`/`bit_depth`/`color_space`，默认 `QuantFuncH3Loader` Ref2VA 4 步，可自由换 6 步 Flex / Wan 2.2 / LTX-2.5）与 [`QuantFunc-FaceRefine-Image.json`](example_workflows/QuantFunc-FaceRefine-Image.json)（`LoadImage -> QuantFuncFaceDetect -> QuantFuncRegionRefine -> SaveImage`，RGBA 透明通道无损保留，默认 `QuantFuncH3ImageLoader`，可自由换 MOSS / FLUX / Qwen-Image / Z-Image / FIBO 2.0）。请下载纯 ONNX 检测权重 [`2.5g_bnkps.onnx`](https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx)（~3.3 MB 推荐 SCRFD-2.5G；备用官方包 [`buffalo_m.zip`](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) 内 `det_2.5g.onnx`；零自动下载；兼容 `.pt` 仅限本地可信权重）并放入 `ComfyUI/models/facedetection/2.5g_bnkps.onnx`；内置硬切分镜（`shot_cut_detect`）、自适应清晰度降噪（`adaptive_denoise`）、同视频近景自锚定及可选 `ref_images` 身份锚定（`identity_anchor`）与时域分块（`chunk_frames`/`overlap_frames`）。

**全系通用高速 VAE（37/38 工作流全面切换 `QuantFuncFastVAE`）：** 全部 10 份 MiniMax-H3 工作流（8 份视频 + 2 份图像）、2 份独立人脸精修工作流、MOSS-Image、Krea-2、Qwen-Image-2.1 及全部 16 份 v0.0.27 工作流均统一接入 **QuantFunc Universal Fast VAE**（`QuantFuncFastVAE`）——与原生 `VAELoader` 同样只需选择 VAE 文件，内置与 `QuantFuncH3VAE` 一致的默认最优加速配方、无需手动调参；仅 MiniMax-H3 音频 VAE 与 LTX-2.5 保留原生 `VAELoader`。全部 8 份 MiniMax-H3 视频工作流同步将文本编码器统一为跨全四平台（SM75/86/89/120）的 `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`，并保留 `QuantFuncNativeLoRA` 默认 **Bypass（`mode: 4`，紫色跳过）** 作为接入演示，如需挂载额外风格 LoRA 右键取消 Bypass 即可。

> **调优提示：** MiniMax-H3 4 步与 6 步工作流默认关闭 `quality_enhance`（**建议文戏关闭提速、武戏开启保细节**；图像工作流默认开启）；追求极限画质可将 `attention_backend` 调为 `int8`/`fp16`、`sparse_attn` 调为 `quality`/`off`，并在全部 13 款加载器上关闭 `block_cache`/`step_cache`（`0.0`）。

**参考条件加速（`refs_speedup`）：** 全部 **10** 款支持参考条件加速的加载器（`MiniMax-H3`、`MiniMax-H3-Image`、`Qwen-Image-2.1`、`MOSS-Image`、`FLUX.2`、`FLUX.3`、`Qwen-Image 60L`、`Ideogram 4.6 dev`、`Z-Image`、`FIBO 2.0`）默认 `refs_speedup = False`，而仓库内置全部 **20** 份参考/编辑/视频示例工作流默认开启 `refs_speedup = True`，按参考连线顺序自动提速（MiniMax-H3 4 步与 Flex 6 步尾步恢复全量参考）；需要自定义蒙版或手动调参时，可串联可选的独立 `QuantFuncConditionSelect` 节点完全接管。

### v0.0.27 新增 7 大模型与独立人脸精修工作流（全仓共 38 份）

全部 16 份新版生成工作流与 2 份独立人脸精修工作流均默认接入 **`QuantFunc Universal Fast VAE`**（`QuantFuncFastVAE`，单下拉框选文件、内置默认最优配方），多图参考编辑工作流均默认开启 `refs_speedup = True`：

| 模型系列 / 后处理 | 官方开箱工作流（`example_workflows/`） |
|---|---|
| **独立人脸精修** | [视频人脸精修（无损音轨）](example_workflows/QuantFunc-FaceRefine-Video.json) · [图像人脸精修（无损 RGBA）](example_workflows/QuantFunc-FaceRefine-Image.json) |
| **Qwen-Image / Qwen-Image-Edit 2511 (60L)** | [文生图 (2512)](example_workflows/QuantFunc-QwenImage-t2i.json) · [多图参考编辑 (2511)](example_workflows/QuantFunc-QwenImage-edit.json) |
| **Wan 2.2 专用** | [T2V 14B（高+低噪双模型）](example_workflows/QuantFunc-Wan22-t2v-14B.json) · [I2V 14B（高+低噪双模型）](example_workflows/QuantFunc-Wan22-i2v-14B.json) · [TI2V 5B（48ch）](example_workflows/QuantFunc-Wan22-ti2v-5B.json) |
| **FLUX.2 Klein / Dev** | [Klein 文生图](example_workflows/QuantFunc-Flux2-Klein-t2i.json) · [Klein 多图参考编辑](example_workflows/QuantFunc-Flux2-Klein-edit.json) |
| **FLUX.3 Image** | [FLUX.3 文生图](example_workflows/QuantFunc-Flux3-t2i.json) · [FLUX.3 多图参考编辑](example_workflows/QuantFunc-Flux3-edit.json) |
| **Ideogram 4.6 dev** | [Ideogram 4.6 文生图](example_workflows/QuantFunc-Ideogram46-t2i.json) · [Ideogram 4.6 多图参考编辑](example_workflows/QuantFunc-Ideogram46-edit.json) |
| **Z-Image** | [Z-Image Turbo 文生图](example_workflows/QuantFunc-ZImage-Turbo-t2i.json) · [Z-Image Omni 多图编辑](example_workflows/QuantFunc-ZImage-Omni-edit.json) |
| **FIBO 2.0** | [FIBO 2.0 Dev 文生图](example_workflows/QuantFunc-Fibo2-t2i.json) · [FIBO 2.0 Edit-Turbo（4 步）](example_workflows/QuantFunc-Fibo2-edit-turbo.json) · [FIBO 2.0 多图参考编辑](example_workflows/QuantFunc-Fibo2-edit-multi-reference.json) |

---

## 网络、离线模式与用户条款

> **核心结论 —— 启动零后台拉取、离线优先、零遥测：**
> ComfyUI 启动导入插件**零网络请求**，仅在用户主动运行 `python update.py` 时才执行更新下载。官方量化格式**全程 100% 离线、无需 API Key**；`QuantFunc INT4` 仅首次加载缓存一次 metadata，后续全程离线。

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
      <td align="left"><b>ComfyUI 启动 / 插件加载</b></td>
      <td align="left"><b>绝不联网（0 请求）</b></td>
      <td align="left">彻底移除后台自动下载线程与启动 <code>version.json</code> 检查，零心跳；<code>QF_AUTO_UPDATE=0</code> 保留为兼容弃用项（已默认恒为关闭）。</td>
    </tr>
    <tr>
      <td align="left"><b>手动一键安装 / 更新（<code>python update.py</code>）</b></td>
      <td align="left"><b>仅命令行显式触发</b></td>
      <td align="left">两阶段可审计 Python 更新器：<code>git pull --ff-only</code> + ModelScope/GitHub（或自定义 <code>--base-url</code>）SHA-256 校验 HTTPS 下载，内置 SSRF 防护与 <code>--check</code> / <code>--dry-run</code> / <code>--engine-only</code>。</td>
    </tr>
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
  </tbody>
</table>

完整网络规范：[`docs/NETWORK.md`](docs/NETWORK.md) · 更新日志：[`CHANGELOG.md`](CHANGELOG.md) · 使用条款：[`LICENSE`](LICENSE) / [官网条款](https://www.quantfunc.com/terms) · [隐私政策](https://www.quantfunc.com/privacy) · 安全说明：[`SECURITY.md`](SECURITY.md)

---

## 近期更新与致谢

### Engine 0.0.27 · Plugin 0.0.21

- **新增 7 大扩散模型系列（共 13 大系列）：** 跨 SM75/SM86/SM89/SM120 原生支持 **FLUX.2**（Klein 4B/9B 与 Dev 32B）、**FLUX.3 Image**（5.6B Base 与蒸馏版）、**Qwen-Image / Qwen-Image-Edit 60L**（`2512`/`2511`/`2509`/Layered）、**Wan 2.2 专用**（A14B 高/低噪双专家 T2V/I2V 与 TI2V-5B 48ch）、**Ideogram 4.6 dev**（12 步免 CFG + `QuantFuncIdeogram46Scheduler`）、**Z-Image**（Turbo/Base/Omni 含 `refs_speedup`）与 **FIBO 2.0**（`dev` 与 `edit-turbo`），同步交付 **16 份生成 + 2 份独立人脸精修工作流（全仓共 38 份）**。
- **独立与工作流内按需人脸精修、远近景一致性、FP32 2D/3D 超分与音画无重启渐进双采：** 新增 **`QuantFuncFaceDetect`**（推荐纯 ONNX `2.5g_bnkps.onnx` SCRFD-2.5G，硬切分镜 `shot_cut_detect` + 5 点几何门控，零自动下载）→ **`QuantFuncRegionRefine`**（移除冗余开关、空轨零拷贝直通、自适应清晰度降噪 `adaptive_denoise`、同视频自锚定与可选 `ref_images` 身份锚定 `identity_anchor` 及按模型时域分块），既提供独立后处理工作流（`QuantFunc-FaceRefine-Video.json` 与 `QuantFunc-FaceRefine-Image.json`），又在全部 8 份 MiniMax-H3 视频生成工作流右侧融合默认静音（`mode: 2`）单链路按需修脸分组（100% 复用已有 Loader/VAE/条件/音轨，其余 28 份生成工作流保持未触碰）；**`QuantFuncH3LatentUpscale`** 升级全 **FP32** + 2D/3D 权重自动识别与默认 `sharpness = 1`；新增 **`QuantFuncH3ProgressiveSampler`** 赋能全部 4 份 MiniMax-H3 双采工作流（4 步 `2+2` 与 Flex 6 步 `3+3`）单流无重启音频衔接，并将 4 步工作流升级至 `euler` + `QuantFuncH3FlexScheduler`（`curved_4step`）。
- **全 13 款加载器统一 5 大通用加速控件（`qf_layout=7`）：** 全部视频与图像加载器现已完整暴露 5 项运行期加速参数（`attention_backend`、`sparse_attn`、`step_cache`、`block_cache` 与 `quality_enhance`，其中 `step_cache` / `block_cache` 默认均为 `0.0` 保证完整画质，可按需开启且原地复用权重不重载），并同步支持全部 38 份工作流的 `qf_layout=6 -> 7` 无损迁移。
- **通用高速 VAE（`QuantFuncFastVAE`）：** 新增 **`QuantFunc Universal Fast VAE`**（`QuantFuncFastVAE`），仅需选择 `vae_name`、内置默认最优加速配方并覆盖全部 37/38 份支持工作流（同时原生加速 MiniMax-H3 视频/图像 VAE 及 2D/3D 通用 Conv-ResNet VAE：`flux2-vae`、`ae.safetensors`、`qwen_image_vae`、`wan_2.1_vae`、`wan2.2_vae` 的解码与编码，对未支持 VAE 透明回退）；旧版 **`QuantFunc Fast VAE`**（`QuantFuncH3VAE`）保留注册以兼容历史工作流。
- **双 Transformer 零停顿显存切换：** 面向多模型串联场景（如 Wan 2.2 14B 高+低噪双专家）新增暖缓存协同与末步显存交接，避免单次运行内切换主干时的重复磁盘重载。
- **彻底取消后台自动拉取 + 一键 `update.py`：** 移除所有启动期/后台引擎下载逻辑，提供跨平台两阶段手动更新脚本 `update.py`（支持 `--check` / `--dry-run` / `--engine-only` / `--git-only` / `--source` / `--base-url` / `--allow-private-mirror` / `--cuda` / `--sm` / `--force` / `--json`），强化 HTTPS/SSRF 校验、双栈 IPv4 回退与原子落盘。
- **权重与 LoRA 转换工具同步扩展：** `scripts/qf_checkpoint_convert.py` 扩展支持全部 13 大 Transformer 家族与 4D/5D 通用 VAE `int8_tensorwise` + `--verify`，`scripts/qf_lora_convert.py` 同步覆盖全部新模型家族。

<details><summary>历史版本与第三方致谢（详见 CHANGELOG.md）</summary>
  <ul>
    <li><strong>Engine 0.0.26 · Plugin 0.0.20：</strong> 多 SM 核函数加速、带 ComfyUI 进度条与机械硬盘预读保护的并行冷加载、6–24 GB 显卡 <code>&gt;=90%</code> 显存利用与零 OOM、Windows 热启动 WDDM 余量与 <code>POST /free</code> 孤立显存回收、<code>&gt;512</code> 高秩 LoRA 原生支持、一键 <code>refs_speedup</code> 与独立 <code>QuantFuncConditionSelect</code>，以及 4 步 MiniMax-H3（<code>1+3</code>）工作流与 <code>qf_layout=6</code> 无感迁移。</li>
    <li><strong>Engine 0.0.25 · Plugin 0.0.14–0.0.19：</strong> 全部 8 份 MiniMax-H3 视频示例工作流切换官方 <code>INT8 ConvRot</code> 并为 4 份非 6 步工作流接入 LightX2V 4 步 LoRA（<code>0.0.19</code>）；全系默认关闭 <code>pinned_memory</code> 与 <code>QF_AUTO_UPDATE=0</code> 离线控制（<code>0.0.18</code>）；新增独立转换工具 <code>scripts/qf_checkpoint_convert.py</code>（<code>0.0.17</code>）；极速按需加载 <code>QuantFunc Fast VAE</code>（<code>QuantFuncH3VAE</code>，<code>0.0.15</code>–<code>0.0.16</code>）；新增 <strong>MOSS-Image</strong> 与 <strong>MiniMax-H3-Image</strong>、<code>11/11</code> 全模型 <code>5.5 GiB</code> 零 OOM、Windows RTX 5060 Ti 提速最高 <strong>1.83×</strong> 及 LTX-2.5 音频优化（<code>0.0.14</code>）。</li>
    <li><strong>Engine 0.0.24 · Plugin 0.0.13：</strong> 四代 GPU 原生支持 ComfyUI 官方 <code>INT8 ConvRot</code>、<code>A8W4</code>（混合与非对称）与 SM120 <code>NVFP4</code>，覆盖全部 4 大模型系列（端到端 <strong>1.09×–4.26×</strong>、最高省 <strong>11.0 GiB</strong> 显存、<strong>17/17 GEMM</strong>、<strong>48/48 注意力</strong>），<strong>全程 100% 离线、无需 API Key</strong>；通过 <strong>6 GB+ 低显存流式实测</strong>（<code>2.19–3.61 GiB</code> 覆盖 Qwen-Image-2.1 / Krea-2 / LTX-2.5 22B AV）；向后兼容 Plugin <code>0.0.08</code>–<code>0.0.12</code> 与 SDK <code>0.0.08</code>。</li>
    <li><strong>Engine 0.0.23 · Plugin 0.0.12：</strong> 内置 <code>QuantFuncH3LatentUpscale</code> 纯潜空间神经超分（<code>LBH 2D v1</code> + <code>two_stage_sharp</code>）、解码后自动清晰度增强与更高精度的时间步条件计算。</li>
    <li><strong>Plugin 0.0.11：</strong> 全部视频工作流接入 <code>QuantFuncVideoResolution</code> 与 <code>QuantFuncH3FlexScheduler</code>。</li>
    <li><strong>Plugin 0.0.10：</strong> 全平台统一 <code>sparse_attn</code> 档位（<code>off</code> / <code>quality</code> / <code>balanced</code> / <code>fast</code>）。</li>
    <li><strong>第三方致谢：</strong> <code>qf_h3_latent_upscaler.py</code> 结构改编自 <a href="https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler">LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler</a>（MIT），权重遵循 Apache-2.0。</li>
  </ul>
</details>

## 第三方模型许可与非关联声明

- **仅提供本地推理与加速代码：** `ComfyUI-QuantFunc` 仅提供本地推理、加载与加速代码，不包含、不托管亦不分发任何受限第三方模型权重。
- **上游模型许可义务（含 Ideogram 4.6 非商业许可）：** 所有第三方模型权重（包括但不限于 **Ideogram 4.6 dev**、**FLUX.2**、**FLUX.3**、**Qwen-Image / Qwen-Image-Edit**、**Wan 2.2**、**MiniMax-H3**、**FIBO 2.0**、**Z-Image** 与 **LTX-2.5** 等）均需由用户依据各自上游官方许可协议自行获取并遵守。特别提示：**Ideogram 4.6 dev** 权重受 **Ideogram 4.6 非商业许可协议（`Ideogram 4.6 Non-Commercial License`）** 约束，任何商业用途均需另行向 **Ideogram AI, Inc.** 获取正式授权。
- **非关联声明（Non-Affiliation）：** `ComfyUI-QuantFunc` 及 QuantFunc 与上述所有第三方模型提供方（包括 **Ideogram AI, Inc.**）不存在任何隶属、背书、合作或赞助关系。所有第三方产品名称、模型名称与商标均归各自权利人所有。

## 社区与交流

[Discord](https://discord.gg/jCp9TpFWcn) · [官网](https://www.quantfunc.com/) · [文档](https://www.quantfunc.com/docs/comfyui) · [Python SDK](https://www.quantfunc.com/docs/python-sdk) · [评测方法](https://www.quantfunc.com/methodology) · [条款](https://www.quantfunc.com/terms) · [隐私](https://www.quantfunc.com/privacy) · [许可与发布](https://www.modelscope.cn/models/QuantFunc/Plugin)

<div align="center" id="wechat">
  <img src="assets/WeChat.jpg" width="220" alt="微信群">
</div>
