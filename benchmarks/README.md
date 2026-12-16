# QuantFunc Open Benchmark Suite (MIT)

Standalone, MIT-licensed benchmarking and output-sanitization suite for reproducible latency, VRAM, and numerical/image fidelity verification across consumer GPU generations (**SM75 / SM86 / SM89 / SM120**).

## Methodology

- **Cold L2 & Warm Steady-State:** Each measured iteration optionally flushes the GPU L2 cache before timing (`--cold-l2`) using explicit synchronization (`torch.cuda.synchronize()`), paired with warm steady-state reporting after configurable warmup passes.
- **Peak & Delta VRAM:** Captures free/total memory via `torch.cuda.mem_get_info` (`cudaMemGetInfo`) and `torch.cuda.max_memory_allocated` under matched seeds and resolutions.
- **Same-Seed Quality Parity:** Computes deterministic PSNR (dB) and SSIM against a fixed-seed reference tensor without modifying prompts or sampling schedules.
- **OpSec Report Sanitization:** All serialized reports pass through [`opsec_sanitize.py`](opsec_sanitize.py) to strip local filesystem paths, private IPv4/IPv6 addresses, hostnames, usernames, and credentials before publication.

## Verified & Unverified 4-SM Target Status

- **`flux2-klein-9b` (VERIFIED 4/4 SM, Non-Commercial, independent from `flux2-klein-4b`):** Registered in `run_bench.py` as an independent target (Klein 4B metrics are never reused for Klein 9B) with direct real-silicon measurements across all 4 SM generations (4-step · `refs_on` · `FastVAE`):
  - **SM120 (`RTX PRO 6000`):** Stock `11.71 s` (`10.83 GiB` peak) -> QuantFunc warm `0.50 s` (`23.46x`, Stock fallback path; `16.51 GiB` peak / `10.04 GiB` delta)
  - **SM89 (`L40S`):** Stock `2.56 s` (`10.57 GiB` peak) -> QuantFunc warm `0.77 s` (`3.32x`; `16.24 GiB` peak / `10.02 GiB` delta)
  - **SM86 (`A10G`):** Stock `5.16 s` (`10.20 GiB` peak) -> QuantFunc warm `2.59 s` (`1.99x`; `15.92 GiB` peak / `10.04 GiB` delta)
  - **SM75 (`Tesla T4`):** Stock `14.28 s` (`10.59 GiB` peak) -> QuantFunc warm `7.00 s` (`2.04x`; `14.55 GiB` peak / `8.79 GiB` delta)
- **`open-h3-regenerate-4k` (`Open-H3-Regenerate Native 4K`, `56f × 1440×2560`, `VERIFIED SM120/SM89/SM86`):**
  - **SM120:** `63.99 s -> 36.81 s` (**`1.74x`** warm / **`1.67x`** cold, `5.32–5.43 GiB` 6 GB PASS, `PSNR 27.97 dB / SSIM 0.9402 / LPIPS 0.0297`)
  - **SM89:** `115.97 s -> 73.93 s` (**`1.57x`** warm / **`1.44x`** cold, `PSNR 25.78 dB / SSIM 0.8962 / LPIPS 0.054`, 48 GB 2-tile VAE decode, 6 GB `4.78 GiB` delta / `5.75 GiB` total 0-OOM)
  - **SM86:** Stock OOM -> QuantFunc `226.39 s` (`5.32–5.43 GiB` 6 GB PASS)
  - **SM75:** `UNVERIFIED:` (Stock OOM; T4 exceeds 40m test cap)
- **Other Genuinely Unverified Targets (`UNVERIFIED:`):** `moss-image-4step` and `minimax-h3-fl2va-6step` remain marked `UNVERIFIED:` in `run_bench.py` until their standalone remote 4-SM E2E runs complete.

## Usage

```bash
# Pure-CPU dry-run & OpSec sanitizer self-check
python3 benchmarks/run_bench.py --dry-run --sanitize-check --json

# Cold-L2 GPU benchmark run (on CUDA host)
python3 benchmarks/run_bench.py --model flux2-klein-9b --cold-l2 --warmup 2 --iters 5 --output bench_report.json
```

See [QuantFunc Documentation](https://www.quantfunc.com/docs/comfyui) and [Methodology](https://www.quantfunc.com/methodology).
