# Third-Party Notices & Model License Disclosures

This repository (`ComfyUI-QuantFunc`) distributes local inference, loader, adapter, and
CUDA acceleration interface code **only**. It does **not** include, host, or redistribute
third-party generative model weights, super-resolution weights, or face-analysis `.onnx`
weights. Users must obtain weights directly from upstream sources and remain solely
responsible for complying with each upstream license, revenue threshold, and geographic clause.

---

## 1. Upstream Generative & Text-Encoder Model Licenses

> **Free Access to Official Formats, Community-Standard / Legacy Free 4-bit & Strict Non-Commercial 4-bit (`$0`):**
> Single-GPU official formats (`INT8 ConvRot`, `A8W4 ConvRot`, `SM120 NVFP4`, dense `BF16`/`FP16`),
> legacy free community 4-bit releases (`LTX-2.5`, `Krea-2`), and 4-bit builds of the 4 strictly
> non-commercial upstream model families (`Ideogram 4.6 dev`, `Bria FIBO 2.0`, `Qwen-Image-2.1`,
> `FLUX.2 [dev]` & `[klein] 9B`) are **100% permanently free (`$0`), offline, with zero subscription,
> zero hostname collection, and zero API key required** (subject strictly to each upstream model's
> license terms). **`QuantFunc Pro 4-bit`** subscriptions and Multi-GPU parallel inference (`world_size > 1`,
> after the 7-day automatic keyless GPU trial) apply only to commercially eligible models and multi-GPU workloads.

| Category | Model Family / Architecture | Upstream License & Key Terms | 4-bit / Engine Policy |
|---|---|---|---|
| **Strict Non-Commercial Upstream** | **Ideogram 4.6 dev** | `Ideogram 4.6 Non-Commercial License` (non-commercial use only; commercial use requires separate authorization from Ideogram AI, Inc.) | Official non-commercial weights `$0` / 100% offline; permanently excluded from paid commercial tiers |
| **Strict Non-Commercial Upstream** | **Bria FIBO 2.0 / 1.5** (`briaai/Fibo-2.0-dev`, `edit-turbo`) | Bria Non-Commercial / CC BY-NC 4.0 (commercial use requires Bria AI license) | **Free (`$0` Non-Commercial)**, zero subscription, 100% offline — subject to upstream non-commercial terms |
| **Strict Non-Commercial Upstream** | **Qwen-Image-2.1** | `Qwen Research License` (research / non-commercial unless separately licensed) | **FREE (`$0`)**, zero subscription, 100% offline — subject to Qwen Research License |
| **Strict Non-Commercial Upstream** | **FLUX.2 `[dev]`** & **FLUX.2 `[klein] 9B`** *(plus legacy `FLUX.1 [dev]` / `Kontext-dev`)* | Black Forest Labs FLUX Non-Commercial License | **FREE (`$0`)**, zero subscription, 100% offline — subject to upstream non-commercial terms |
| **Revenue-Threshold Community** | **FLUX.3 Image** (`5.6B Base` / `Distilled`) | `FLUX Kommunity License` (`< $5M` annual revenue threshold / upstream terms) | Commercial-eligible under upstream `< $5M` threshold terms; official non-INT4 formats `$0` / offline |
| **Revenue-Threshold Community** | **MiniMax-H3** & **MiniMax-H3-Image** | `MiniMax-H3 Community License` (`< $20M` threshold + applicable geographic & compliance terms) | `QuantFunc Pro 4-bit` subscription (subject to user's upstream compliance); single-GPU official formats `$0` / offline |
| **Revenue-Threshold Community** | **LTX-2.5** (`22B AV` + Connectors) | Lightricks LTX Community License (`< $10M`/yr revenue threshold) | Community-standard / legacy free 4-bit **FREE (`$0`)**, 100% offline; subject to upstream `< $10M` terms |
| **Revenue-Threshold Community** | **Krea-2** (`Turbo` / `Base`) | Krea Community / Commercial Threshold (`< $1M`/yr revenue and `< 50` seats) | Community-standard / legacy free 4-bit **FREE (`$0`)**, 100% offline; subject to upstream `< $1M` / `< 50`-seat terms |
| **Permissive Apache-2.0** | **MOSS-Image** | `Apache License 2.0` | `QuantFunc Pro 4-bit` subscription (`4-bit` Published); single-GPU official formats `$0` / offline |
| **Permissive Apache-2.0** | **FLUX.2 `[klein] 4B`**, **Qwen-Image / Qwen-Image-Edit 2511 (60L)**, **Wan 2.2** (A14B & TI2V-5B), **Z-Image** (Turbo / Base / Omni) | `Apache License 2.0` | Official formats `$0` / 100% offline |
| **Permissive MIT / Apache-2.0** | **SCAIL-2** (`14B Animation & Character Replacement`, `zai-org/SCAIL` / `SCAIL-2`, `qf_scail2_modelpatcher.py`) | Model weights `MIT License`; upstream reference code `Apache License 2.0` | Single-GPU official formats `$0` / 100% offline; user complies with upstream terms |
| **Text Encoders (`QuantFuncFastCLIP` · 7 Native Architectures)** | `Qwen3`, `Qwen3-VL`, `Qwen2.5-VL`, `Mistral-Small-3.1`, `Llama-3`, `Gemma-3` (`LTX-2.5`), `Gemma-4`, `UMT5-XXL` | Respective upstream model licenses (Apache-2.0 / Llama Community / Gemma Terms, etc.) | Local acceleration & offline conversion only (`$0` / 100% offline); user complies with upstream terms |

---

## 2. Super-Resolution, 4K Regeneration, Latent Upscaling & Face-Analysis Attributions

### 1. PS-SR (Perceptual Super-Resolution)
- **Upstream Project**: `HiDream-ai/PS-SR` (`qf_pssr.py`, `configs/pssr/`, `QuantFunc-PSSR-VideoUpscale.json`)
- **License**: Apache License, Version 2.0 (`Apache-2.0`)
- **Copyright**: Copyright (c) HiDream-ai / PS-SR contributors

### 2. NVIDIA Open-H3-Regenerate (2K / 2K-IC / Native 4K)
- **Upstream Project**: NVIDIA NVlabs / `Efficient-Large-Model/Open-H3-Regenerate-2K` & `Open-H3-Regenerate-2K-IC` (`qf_openh3_regenerate.py`, `QuantFunc-OpenH3-Regenerate-2K-IC.json`, `QuantFunc-OpenH3-Regenerate-4K.json`)
- **License**: Upstream Open-H3-Regenerate & MiniMax-H3 Community License terms (together with applicable upstream licenses for integrated components)
- **Copyright**: Copyright (c) NVIDIA / Efficient-Large-Model / MiniMax-H3 & respective component contributors

### 3. SeedVR2
- **Upstream Project**: ByteDance Seed / SeedVR2 (`numz/SeedVR2_comfyUI` & `Comfy-Org/SeedVR2` compatible weight schema)
- **License**: Apache License, Version 2.0 (`Apache-2.0`)
- **Copyright**: Copyright (c) ByteDance Seed / respective SeedVR2 contributors

### 4. RelayVSR
- **Upstream Project**: RelayVSR (`Comfy-Org/RelayVSR` compatible weight schema)
- **License**: Apache License, Version 2.0 (`Apache-2.0`)
- **Copyright**: Copyright (c) RelayVSR / respective contributors

### 5. FlashVSR / FlashVSR+ & TCDecoder
- **Upstream Project**: `OpenImagingLab/FlashVSR` (`JunhaoZhuang/FlashVSR` / `OpenImagingLab/FlashVSR_Plus` compatible weight schema) and `TCDecoder` (TAEHV-based conditional video decoder)
- **License**: Apache License, Version 2.0 (`Apache-2.0`) for FlashVSR; MIT License (`MIT`) for `TCDecoder`
- **Copyright**: Copyright (c) OpenImagingLab / FlashVSR / TAEHV contributors

### 6. LatentResizer3D / MiniMax-H3 Latent Upscaler (`LBH-123-AI`)
- **Upstream Project**: `LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler` (plugin integration code) & `LBH-123-AI/Minimax_h3_latent_Upscaler` (model checkpoints) (`qf_h3_latent_upscaler.py` & `qf_h3_progressive_sampler.py`)
- **License**: MIT License (`MIT`, integration code) / Apache License, Version 2.0 (`Apache-2.0`, model weights)
- **Copyright**: Copyright (c) 2026 LBH-123-AI

### 7. Kandinsky ImageSR 2.0 & Kandinsky 6.0 Video SR 2.0
- **Upstream Projects**: `kandinskylab/kandinsky-image-sr` (ImageSR 2.0 Base 4B & Flash 2B), `kandinskylab/kandinsky-video-sr` (Kandinsky 6.0 Video SR 2.0 Distilled / Teacher & 3D Latent Upscaler), `black-forest-labs/FLUX.1-schnell` 2D VAE, and `KVAE-3D-2.0-t4s16` (`qf_internal/vsr/kandinsky_sr.py`, `configs/kandinsky_imagesr/`, `configs/kandinsky_vsr/`, `QuantFunc-Kandinsky-ImageSR-2.0.json`, `QuantFunc-Kandinsky-ImageSR-2.0-Flash.json`, `QuantFunc-Kandinsky-6.0-VSR-2.0.json`)
- **License**: MIT License (`MIT`) for `kandinsky-image-sr`; MIT License (`MIT`) / Apache License, Version 2.0 (`Apache-2.0`) for `kandinsky-video-sr`; Apache License, Version 2.0 (`Apache-2.0`) for `FLUX.1-schnell` VAE and `KVAE-3D-2.0-t4s16`
- **Copyright**: Copyright (c) Kandinsky Lab / Black Forest Labs / respective contributors

### 8. InsightFace (SCRFD-2.5G Face Detector & ArcFace / `buffalo_m` Identity Embedding)
- **Upstream Project**: `deepinsight/insightface` (`qf_face_detect.py`, `qf_face_id.py`, `qf_region_refine.py`)
- **License**: MIT License (`MIT`, **source code**); **Non-Commercial Research Only** (**default pretrained ONNX weights**: `2.5g_bnkps.onnx` / `det_2.5g.onnx` SCRFD-2.5G and `w600k_mbf.onnx` ArcFace / `buffalo_m.zip`)
- **Important Commercial Notice**: QuantFunc does not bundle, host, or automatically download InsightFace `.onnx` weights. Commercial production deployments using InsightFace pretrained weights must obtain appropriate upstream commercial licensing from the rights holders, substitute commercially licensed ONNX weights, or use the built-in 256-D OKLab Torso / order modes in `qf_face_id.py`, which do not rely on InsightFace weights.

---

## 3. Non-Affiliation

`ComfyUI-QuantFunc` and QuantFunc (MYNDEER LLC) are independent projects and are **not**
affiliated with, endorsed by, or sponsored by NVIDIA, Ideogram AI, Inc., Black Forest Labs,
Alibaba Qwen, MiniMax, Lightricks, Krea, Bria AI, Zhipu AI / SCAIL-2 contributors, HiDream-ai,
OpenImagingLab, ByteDance Seed, Kandinsky Lab, DeepInsight / InsightFace, LBH-123-AI, or any other upstream
provider. All trademarks, product names, and model names belong to their respective owners.
