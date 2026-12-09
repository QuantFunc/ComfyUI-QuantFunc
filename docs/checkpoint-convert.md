# INT8 ConvRot 权重诊断与转换工具 `qf_checkpoint_convert.py` / INT8 ConvRot Checkpoint Converter & Inspector

面向 QuantFunc 全部 8 个模型家族的单文件权重诊断与流式转换工具，将 BF16 / FP16 / FP32 浮点、FP8 以及社区非标 INT8 权重一次性规范化为 QuantFunc 单一标准 **`INT8 ConvRot`**（`groupsize=256`）checkpoint。

A standalone single-file diagnostic and streaming converter for all 8 QuantFunc model families. Normalizes BF16 / FP16 / FP32 floating-point, FP8, and community non-canonical INT8 checkpoints into QuantFunc's canonical **`INT8 ConvRot`** (`groupsize=256`) format.

## 依赖与输出规范 / Dependencies & Output Contract

- **零依赖诊断（`--inspect`）**：仅需 Python 3.10+ 标准库（**零 `torch`、零第三方依赖、不写磁盘**，1 ms 级头部体检）。
- **流式转换与校验（`--out` / `--verify`）**：仅需 **`torch`**（无需 `safetensors`、`numpy`、`diffusers` 或 QuantFunc 仓库代码）。
- **标准输出契约**：正交旋转变换（ConvRot basis，`groupsize=256`），每个量化槽位严格输出 `I8` `.weight` + 严格正 `F32 [N, 1]` `.weight_scale` + 72 字节标准 UTF-8 `.comfy_quant`；零 FP8 残留、移除 `_quantization_metadata` / `quantization_config`、完整保留必保稠密层（如 `txtfusion.*`、`adaln_*`、`final_layer.*`、`to_gate_logits`、`token_refiner.*` 等）；流式按行分块处理、原子写盘发布。
- **Inspect (`--inspect`)**: Python 3.10+ stdlib only (zero `torch`, zero third-party packages, read-only).
- **Convert & `--verify`**: `torch` only (no `safetensors`, `numpy`, `diffusers`, or repo imports).
- **Canonical Output**: Orthogonal ConvRot basis (`groupsize=256`); each quantized slot emits `I8` `.weight`, strictly positive `F32 [N, 1]` `.weight_scale`, and 72-byte UTF-8 `.comfy_quant` with zero FP8 residuals, stripped `_quantization_metadata` / `quantization_config`, preserved must-stay-dense layers, row-chunked streaming, and atomic publish.

---

## 支持的 8 个 QuantFunc 模型家族 / Supported Model Families

`--family auto`（默认 / default）依据 `.safetensors` 头部自动识别以下 8 个家族并精确应用量化白名单 / 稠密保护名单：

| `--family` | 模型家族 / Model Family | 处理要点 / Notes |
|---|---|---|
| `krea2` | Krea-2 DiT（BFL/Comfy & Diffusers） | 仅量化 `blocks.*.attn.{wq,wk,wv,gate,wo}` & `mlp.{gate,up,down}`（或 Diffusers 对等槽位）；反量化并保留 `txtfusion.*`、`mlp.*_proj` 等稠密层 / Quantizes attention & MLP slots only; keeps `txtfusion.*` and `mlp.*_proj` dense |
| `ltx2` | LTX-2.5 DiT（含内嵌 Connectors / w/ embedded Connectors） | 仅量化 `transformer_blocks.*` 与原生路径连接器；自动保持非原生 `*_embeddings_connector.transformer_blocks.*` 为稠密 / Quantizes `transformer_blocks.*` and native connector paths; skips non-native connector blocks |
| `ltx2-connectors` | LTX-2.5 独立 Connectors / Standalone Connectors | 支持短别名 `video_connector.*` / `audio_connector.*`（自动剥离外层前缀）与完整 `*_embeddings_connector.transformer_1d_blocks.*` |
| `minimax-h3` | MiniMax-H3 音视频 DiT / Audio-Video DiT | 自动将旧 `transformer_blocks.*` 规范为 `blocks.*`；默认保留 `token_refiner.*` 为稠密（可用 `--quantize-refiner` 开启） |
| `minimax-h3-image` | MiniMax-H3-Image DiT | 同 `minimax-h3`，默认保留 `token_refiner.*` 为稠密 / Same rules as `minimax-h3`; keeps `token_refiner.*` dense by default |
| `qwenimage21` | Qwen-Image-2.1 DiT | 量化 `transformer_blocks.*.{attn.{to_q,to_k,to_v,to_out.0},img_mlp.{gate_up,out}}` |
| `moss-image` | MOSS-Image DiT | 兼容融合（`qkv`）与非融合（`q,k,v`）投影 / Supports fused (`qkv`) and unfused (`q,k,v`) projections |
| `h3-video-vae` | MiniMax-H3 Video VAE（轻量 / 标准 / Refiner 前缀） | 轻量/标准自动剥离外层包装；Refiner 前缀保留合法前缀（`""` / `model.diffusion_model.` / `diffusion_model.`） |

> **自动拒载（退出码 `3`，绝不产出半成品）/ Fail-Closed Rejections (exit `3`, zero output):**
> 加密或混合 `INT4` / `A8W4`、`NVFP4`、`GPTQ` / `AWQ`、`bitsandbytes`、`GGUF`、PyTorch `.pt`/`.pth` pickle/ZIP、分片 `.index.json`、LoRA / LyCORIS、Audio VAE、传统卷积 VAE 以及非 QuantFunc 架构（Flux / SDXL / Wan / SD3）。

---

## 用法与典型场景 / Usage & Scenarios

### 0. 1 ms 头部诊断（无需 `torch`，不写文件）/ Inspect Header First (Zero `torch`, Read-Only)

```bash
cd ComfyUI/custom_nodes/ComfyUI-QuantFunc

# 人类可读诊断报告 / Human-readable inspection report
python3 scripts/qf_checkpoint_convert.py --in /path/to/model.safetensors --inspect

# 机器可读 JSON 报告 / Machine-readable JSON report
python3 scripts/qf_checkpoint_convert.py --in /path/to/model.safetensors --inspect --json
```

关注输出中的 `Status` 与 `Mode`（`status` / `mode`）：
- `already_canonical` / `canonical_noop`：已是 QuantFunc 标准 `INT8 ConvRot`，无需转换 / Already canonical `INT8 ConvRot`.
- `ready` + `mode_a_quantize`：BF16 / FP16 / FP32 浮点权重或 FP8（含 5 种 scale 布局、逐层 `.comfy_quant` FP8、raw FP8），可直接转换 / Ready to quantize from float or FP8.
- `ready` + `mode_b_lossless`：社区非标 `INT8 ConvRot(gs=256)` 方言（如仅含 `_quantization_metadata`、`.scale_weight`、`[N]`/`BF16` scale、非标前缀等）→ **零重定量化比特无损重打包** / Bit-exact lossless repack with zero requantization.
- `ready` + `mode_b_requantize`：未旋转 `int8_tensorwise (convrot=false)` 或其他 4 的幂 `convrot_groupsize`（`4`/`16`/`64`/`1024`/`4096`）→ 自动反旋转并旋转重定量化至 `gs=256` / Automatic unrotate + re-rotation to `gs=256`.
- `ready` + `mixed`：混合格式权重按槽位自动分派对应路径 / Per-slot mixed dispatch.
- `blocked`（退出码 `3`）：不兼容格式或缺失旋转元数据的裸 INT8（见场景 C）/ Unsupported format or bare INT8 missing rotation metadata (see Scenario C).

---

### 场景 A：BF16 / FP16 / FP32 浮点或 FP8 → QuantFunc 标准 INT8 ConvRot / Scenario A: Float or FP8 → Canonical INT8 ConvRot

```bash
# 推荐：GPU 加速 + 抽样数值自检（--verify）
python3 scripts/qf_checkpoint_convert.py \
    --in  qwen_image_2.1_bf16.safetensors \
    --out qwen_image_2.1_int8_convrot.safetensors \
    --device cuda \
    --verify

# FP8-scaled 模型转换（自动反量化 FP8 槽位并旋转量化，同时将 txtfusion 等必保稠密层反量化为 BF16）
python3 scripts/qf_checkpoint_convert.py \
    --in  krea2_turbo_fp8_scaled.safetensors \
    --out krea2_turbo_int8_convrot.safetensors \
    --device cuda \
    --verify

# 低显存或无 GPU 环境使用纯 CPU 流式分块（默认 --chunk-rows 4096）
python3 scripts/qf_checkpoint_convert.py \
    --in  minimax_h3_video_vae_fp16.safetensors \
    --out minimax_h3_video_vae_int8_convrot.safetensors \
    --device cpu \
    --chunk-rows 2048 \
    --verify
```

---

### 场景 B：社区非标 INT8 方言 → QuantFunc 标准 INT8 ConvRot / Scenario B: Community Non-Canonical INT8 Dialects

无需任何额外参数，脚本自动识别方言类型 / No extra flags required; dialect handling is automatic:
1. 社区已按 `gs=256` ConvRot 旋转但元信息、scale 命名/形状或外层前缀非标 → 自动走 **100% 比特无损重打包（`mode_b_lossless`）**。
2. 社区未旋转 INT8（`convrot=false`）或其他 `convrot_groupsize`（`4`/`16`/`64`/`1024`/`4096`）→ 自动反旋转并旋转重定量化至 `gs=256`（`mode_b_requantize`）。

```bash
python3 scripts/qf_checkpoint_convert.py \
    --in  community_int8_model.safetensors \
    --out canonical_int8_convrot.safetensors \
    --device cuda \
    --verify
```

---

### 场景 C：缺失旋转元数据的“裸 INT8”权重 / Scenario C: Bare INT8 Lacking Rotation Metadata

当 INT8 权重既无 `.comfy_quant` 又无 `_quantization_metadata` 时，为防止把未旋转权重误标为已旋转（或对已旋转权重二次旋转导致图像崩溃），脚本默认 **fail-closed 拒载（退出码 `3`）**。确认来源后二选一显式声明（两者互斥）：

When an INT8 checkpoint has neither `.comfy_quant` nor `_quantization_metadata`, conversion **fails closed (exit `3`)** by default. Specify exactly one explicit assumption (mutually exclusive):

```bash
# 确认是未旋转的普通 per-channel INT8 -> 执行 ConvRot 正交旋转并重定量化
# Confirmed unrotated per-channel INT8 -> apply ConvRot orthogonal rotation and requantize
python3 scripts/qf_checkpoint_convert.py \
    --in  bare_int8.safetensors \
    --out canonical_int8_convrot.safetensors \
    --assume-unrotated \
    --device cuda \
    --verify

# 确认本身已经按 ConvRot groupsize=256 正交旋转、仅丢失元数据 -> 零重定量化无损补全头信息
# Confirmed already rotated with ConvRot gs=256, only missing metadata -> lossless header repack
python3 scripts/qf_checkpoint_convert.py \
    --in  bare_already_convrot256.safetensors \
    --out canonical_int8_convrot.safetensors \
    --assume-rotated-gs256 \
    --verify
```

---

## 常用参数 / CLI Options

| 参数 / Flag | 默认值 / Default | 说明 / Description |
|---|---|---|
| `--in PATH` | 必填 / required | 输入 `.safetensors` 路径 / Input `.safetensors` path |
| `--out PATH` | 非 `--inspect` 必填 | 输出 `.safetensors` 路径（原子发布；默认不覆盖已存在文件）/ Output path (atomic publish; refuses overwrite by default) |
| `--overwrite` | 关闭 / off | 允许覆盖已存在的目标文件 / Allow replacing an existing target file |
| `--inspect` | 关闭 / off | 仅做头部体检（零 `torch`、零写入）/ Header-only inspection (no `torch`, no writes) |
| `--json` | 关闭 / off | 输出结构化 JSON 报告 / Emit structured JSON report |
| `--family` | `auto` | 显式指定模型家族（`auto` 或上表 8 个值之一）/ Explicit model family (`auto` or one of the 8 families) |
| `--wrapper` | `auto` | 外层键前缀控制：`auto` / `strip` / `keep` / `model.diffusion_model.` / `transformer.` |
| `--device` | `auto` | 计算设备：`auto`（CUDA 可用时选 CUDA，否则 CPU）/ `cuda` / `cpu` |
| `--dense-dtype` | `bf16` | 从 FP8 / 非标 INT8 反量化回稠密层时的目标精度：`bf16` / `fp16` / `fp32` |
| `--scale-semantics` | `auto` | scale 语义：`auto`（标准乘法反量化，`weight_scale_inv`/`.scale_inv` 中位数 `>10` 时告警）/ `mul` / `inv`（强制 `1/scale`） |
| `--assume-unrotated` | 关闭 / off | 声明裸 INT8 为未旋转（与 `--assume-rotated-gs256` 互斥） |
| `--assume-rotated-gs256` | 关闭 / off | 声明裸 INT8 已做 `ConvRot gs=256` 旋转，仅无损补全元数据 |
| `--quantize-refiner` | 关闭 / off | 仅对 `minimax-h3` / `minimax-h3-image` 生效：额外量化 `token_refiner.blocks.*` |
| `--strict-slots` | 关闭 / off | 白名单槽位若因 `K % 256 != 0` 无法量化则直接报错，而非保持稠密 |
| `--verify` | 关闭 / off | 写盘完成、原子发布前，对抽样量化层校验 FP32 激活与 W8A8 动态量化输出精度（`cos_sim` / `rel_l2` / `max_abs`） |
| `--verify-samples N` | `8` | `--verify` 抽样层数 / Number of slots sampled by `--verify` |
| `--verify-seed S` | `0` | `--verify` 随机种子（确定性可复现）/ Deterministic seed for `--verify` |
| `--chunk-rows R` | `4096` | 流式分块行数；显存/内存紧张时可调小（如 `1024`/`2048`），结果逐比特不变 |

---

## 退出码约定 / Exit Codes

| 退出码 / Code | 含义 / Meaning |
|---|---|
| `0` | 成功（`--inspect` 可转换，或已完成转换并通过头自检 / `--verify`）/ Success |
| `2` | CLI 参数错误（缺少 `--out`、互斥参数冲突、不合法 `--wrapper` 等）/ CLI usage error |
| `3` | 不支持的格式 / 架构 / 容器，或裸 INT8 未指定 `--assume-*`（fail-closed，零输出）/ Unsupported format or bare INT8 without `--assume-*` |
| `4` | 数据完整性 / 安全校验失败（损坏 header、非法 dtype / shape / scale、NaN / Inf、NUL 注入、自检或 `--verify` 未通过）/ Data integrity or verification error |
| `5` | IO / 运行环境错误（目标已存在且未加 `--overwrite`、磁盘空间不足、缺少 `torch`、CUDA 不可用）/ I/O or environment error |
| `130` | 收到 `SIGINT` / `SIGTERM` 中断（临时文件自动清理，不留半成品）/ Interrupted (temporary file cleaned up) |
