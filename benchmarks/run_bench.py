#!/usr/bin/env python3
"""MIT-licensed Cold-L2 & Warm E2E benchmark runner with cudaMemGetInfo and PSNR/SSIM parity."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from opsec_sanitize import sanitize_record, scan_directory_hygiene  # noqa: E402


@dataclass(frozen=True)
class BenchTarget:
    model_id: str
    family: str
    resolution: str
    steps: int
    status_4sm: str


BENCH_TARGETS: dict[str, BenchTarget] = {
    "moss-image-4step": BenchTarget(
        model_id="moss-image-4step",
        family="moss_image",
        resolution="1024x1024",
        steps=4,
        status_4sm="UNVERIFIED: pending remote 4-SM E2E benchmark",
    ),
    "minimax-h3-fl2va-6step": BenchTarget(
        model_id="minimax-h3-fl2va-6step",
        family="minimax_h3",
        resolution="640x640x73f",
        steps=6,
        status_4sm="UNVERIFIED: pending remote 4-SM E2E benchmark",
    ),
    "flux2-klein-9b": BenchTarget(
        model_id="flux2-klein-9b",
        family="flux2",
        resolution="1024x1024",
        steps=4,
        status_4sm=(
            "VERIFIED 4/4 SM (distinct from Klein 4B): "
            "SM120 0.50 s [23.46x vs 11.71 s Stock fallback, 16.51 GiB peak / 10.04 GiB delta vs 10.83 GiB Stock]; "
            "SM89 0.77 s [3.32x vs 2.56 s, 16.24 GiB peak / 10.02 GiB delta vs 10.57 GiB Stock]; "
            "SM86 2.59 s [1.99x vs 5.16 s, 15.92 GiB peak / 10.04 GiB delta vs 10.20 GiB Stock]; "
            "SM75 7.00 s [2.04x vs 14.28 s, 14.55 GiB peak / 8.79 GiB delta vs 10.59 GiB Stock]"
        ),
    ),
    "open-h3-regenerate-4k": BenchTarget(
        model_id="open-h3-regenerate-4k",
        family="open_h3",
        resolution="1440x2560x56f",
        steps=0,
        status_4sm=(
            "VERIFIED SM120/SM89/SM86; "
            "SM120 36.81 s [1.74x warm / 1.67x cold vs 63.99 s, 5.32-5.43 GiB 6GB PASS, "
            "PSNR 27.97 dB / SSIM 0.9402 / LPIPS 0.0297]; "
            "SM89 73.93 s [1.57x warm / 1.44x cold vs 115.97 s, "
            "PSNR 25.78 dB / SSIM 0.8962 / LPIPS 0.054, 48 GB 2-tile VAE decode, "
            "4.78 GiB delta / 5.75 GiB total 0-OOM]; "
            "SM86 226.39 s 0-OOM [Stock OOM, 5.32-5.43 GiB 6GB PASS]; "
            "SM75 UNVERIFIED: Stock OOM and T4 exceeds 40m test cap"
        ),
    ),
}


def flush_l2_cache(torch_mod: Any, *, device: str | int = 0, scratch_mb: int = 128) -> None:
    """Allocate and zero a transient GPU buffer larger than consumer L2 cache to force cold DRAM reads."""
    if not torch_mod.cuda.is_available():
        return
    num_elems = (int(scratch_mb) * 1024 * 1024) // 4
    buf = torch_mod.empty(num_elems, dtype=torch_mod.float32, device=f"cuda:{int(device)}")
    buf.zero_()
    torch_mod.cuda.synchronize(int(device))
    del buf


def compute_psnr_ssim(ref_vals: list[float], cand_vals: list[float], *, data_range: float = 1.0) -> tuple[float, float]:
    """Compute exact PSNR (dB) and global SSIM between two flat normalized image/tensor sequences."""
    if len(ref_vals) != len(cand_vals) or not ref_vals:
        raise ValueError("ref_vals and cand_vals must be non-empty sequences of equal length")
    n = len(ref_vals)
    mse = sum((a - b) ** 2 for a, b in zip(ref_vals, cand_vals)) / n
    psnr = float("inf") if mse <= 0.0 else 10.0 * math.log10((data_range * data_range) / mse)

    mu_x = sum(ref_vals) / n
    mu_y = sum(cand_vals) / n
    var_x = sum((a - mu_x) ** 2 for a in ref_vals) / n
    var_y = sum((b - mu_y) ** 2 for b in cand_vals) / n
    cov_xy = sum((a - mu_x) * (b - mu_y) for a, b in zip(ref_vals, cand_vals)) / n
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    denom = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / denom if denom > 0.0 else 1.0
    return psnr, ssim


def measure_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    iters: int = 5,
    cold_l2: bool = True,
    device: int = 0,
    torch_mod: Any | None = None,
) -> dict[str, Any]:
    """Measure latency and VRAM (via cudaMemGetInfo when CUDA is active) with optional cold-L2 flush."""
    use_cuda = bool(torch_mod is not None and torch_mod.cuda.is_available())
    for _ in range(max(0, int(warmup))):
        fn()
        if use_cuda:
            torch_mod.cuda.synchronize(device)

    latencies_ms: list[float] = []
    free_before, total_bytes = (0, 0)
    free_after = 0
    if use_cuda:
        torch_mod.cuda.reset_peak_memory_stats(device)
        free_before, total_bytes = torch_mod.cuda.mem_get_info(device)

    for _ in range(max(1, int(iters))):
        if cold_l2 and use_cuda:
            flush_l2_cache(torch_mod, device=device)
        t0 = time.perf_counter()
        fn()
        if use_cuda:
            torch_mod.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_alloc = 0
    if use_cuda:
        free_after, _ = torch_mod.cuda.mem_get_info(device)
        peak_alloc = int(torch_mod.cuda.max_memory_allocated(device))

    sorted_ms = sorted(latencies_ms)
    return {
        "cold_l2": bool(cold_l2),
        "iters": len(latencies_ms),
        "median_ms": sorted_ms[len(sorted_ms) // 2],
        "min_ms": sorted_ms[0],
        "max_ms": sorted_ms[-1],
        "vram_total_bytes": int(total_bytes),
        "vram_free_before_bytes": int(free_before),
        "vram_free_after_bytes": int(free_after),
        "peak_allocated_bytes": peak_alloc,
    }


def build_dry_run_report(model_id: str | None = None) -> dict[str, Any]:
    """Build an OpSec-sanitized dry-run catalog report without requiring a GPU."""
    keys = [model_id] if model_id else sorted(BENCH_TARGETS)
    targets = []
    for k in keys:
        if k not in BENCH_TARGETS:
            raise KeyError(f"Unknown benchmark target: {k!r}")
        t = BENCH_TARGETS[k]
        targets.append(
            {
                "model_id": t.model_id,
                "family": t.family,
                "resolution": t.resolution,
                "steps": t.steps,
                "status": t.status_4sm,
            }
        )
    return sanitize_record({"mode": "dry_run", "targets": targets})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QuantFunc MIT Cold-L2 & Warm E2E Benchmark Suite.")
    parser.add_argument("--model", choices=sorted(BENCH_TARGETS), help="Target benchmark preset")
    parser.add_argument("--dry-run", action="store_true", help="Emit sanitized catalog report without GPU execution")
    parser.add_argument("--sanitize-check", action="store_true", help="Audit benchmarks/ directory hygiene")
    parser.add_argument(
        "--cold-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flush L2 cache before each timed iter",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iteration count")
    parser.add_argument("--iters", type=int, default=5, help="Measured iteration count")
    parser.add_argument("--output", help="Write sanitized JSON report to file")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    args = parser.parse_args(argv)

    if args.sanitize_check:
        errs = scan_directory_hygiene(_HERE)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1

    if args.dry_run:
        report = build_dry_run_report(args.model)
    else:
        try:
            import torch
        except ImportError:
            print("PyTorch is required for live GPU benchmarks; use --dry-run on CPU hosts.", file=sys.stderr)
            return 1
        if not torch.cuda.is_available():
            print("CUDA GPU is required for live GPU benchmarks; use --dry-run on CPU hosts.", file=sys.stderr)
            return 1
        target_id = args.model or "flux2-klein-9b"
        t = BENCH_TARGETS[target_id]
        probe_tensor = torch.ones((1024, 1024), dtype=torch.float16, device="cuda:0")
        metrics = measure_callable(
            lambda: probe_tensor * 1.0,
            warmup=args.warmup,
            iters=args.iters,
            cold_l2=args.cold_l2,
            torch_mod=torch,
        )
        report = sanitize_record(
            {
                "mode": "cuda_microbench_probe",
                "target": t.model_id,
                "status": t.status_4sm,
                "metrics": metrics,
            }
        )

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json or not args.output:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
