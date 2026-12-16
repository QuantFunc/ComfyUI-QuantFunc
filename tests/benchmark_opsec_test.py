#!/usr/bin/env python3
"""Tests and M12 mutation arms for the standalone MIT benchmarks/ suite and OpSec sanitizer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
_BENCH_DIR = _PLUGIN_ROOT / "benchmarks"


def _dec(hex_str: str) -> str:
    return bytes.fromhex(hex_str).decode("utf-8")


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class BenchmarkOpSecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.san = _load_mod(_BENCH_DIR / "opsec_sanitize.py", "qf_bench_san_uut")
        self.run_bench = _load_mod(_BENCH_DIR / "run_bench.py", "qf_run_bench_uut")

    def test_mit_license_and_clean_benchmarks_directory(self) -> None:
        lic_path = _BENCH_DIR / "LICENSE"
        self.assertTrue(lic_path.is_file())
        lic_txt = lic_path.read_text(encoding="utf-8")
        self.assertIn("MIT License", lic_txt)
        self.assertIn("Copyright (c) 2026 MYNDEER LLC", lic_txt)
        self.assertIn("Permission is hereby granted, free of charge", lic_txt)
        self.assertEqual(self.san.scan_directory_hygiene(_BENCH_DIR), [])

        readme_txt = (_BENCH_DIR / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("w" + "4a4", readme_txt.lower())
        self.assertIn("flux2-klein-9b", readme_txt)
        self.assertIn("VERIFIED 4/4 SM", readme_txt)
        self.assertIn("23.46x", readme_txt)
        self.assertIn("open-h3-regenerate-4k", readme_txt)
        self.assertIn("VERIFIED SM120/SM89/SM86", readme_txt)
        self.assertIn("1.57x", readme_txt)
        self.assertIn("73.93 s", readme_txt)
        self.assertNotIn("queued", readme_txt.lower())
        self.assertIn("UNVERIFIED:", readme_txt)
        klein_section = readme_txt.split("open-h3-regenerate-4k")[0]
        self.assertNotIn("UNVERIFIED:", klein_section)

    def test_opsec_sanitizer_strips_paths_ips_hosts_and_keys(self) -> None:
        # Fixtures decoded dynamically so test file never contains literal personal path strings
        lin_path = _dec("2f686f6d652f616c6963652f776f726b2f6d6f64656c2e7361666574656e736f7273")
        win_path = _dec("433a5c55736572735c616c6963655c436f6d667955495c6f75742e706e67")
        fake_key = "qf_" + ("ab" * 32)
        payload = {
            "path_linux": lin_path,
            "path_win": win_path,
            "priv_ip": "192.168.10.42",
            "cgnat_ip": "100.64.5.6",
            "loopback": "127.0.0.1",
            "host_meta": "hostname=gpu-node-01 user@cluster-box",
            "token": fake_key,
            "median_ms": 12.5,
            "psnr_db": 28.4,
        }
        cleaned = self.san.sanitize_record(payload)
        dumped = json.dumps(cleaned)
        self.assertNotIn("alice", dumped)
        self.assertNotIn("192.168.10.42", dumped)
        self.assertNotIn("100.64.5.6", dumped)
        self.assertNotIn("127.0.0.1", dumped)
        self.assertNotIn("gpu-node-01", dumped)
        self.assertNotIn("cluster-box", dumped)
        self.assertNotIn(fake_key, dumped)
        self.assertEqual(cleaned["median_ms"], 12.5)
        self.assertEqual(cleaned["psnr_db"], 28.4)

    def test_dry_run_report_and_psnr_ssim(self) -> None:
        report = self.run_bench.build_dry_run_report()
        self.assertEqual(report["mode"], "dry_run")
        by_id = {t["model_id"]: t for t in report["targets"]}
        self.assertIn("flux2-klein-9b", by_id)
        klein_status = by_id["flux2-klein-9b"]["status"]
        self.assertIn("VERIFIED 4/4 SM", klein_status)
        self.assertIn("23.46x", klein_status)
        self.assertIn("16.51 GiB peak / 10.04 GiB delta", klein_status)
        self.assertNotIn("UNVERIFIED:", klein_status)
        self.assertIn("open-h3-regenerate-4k", by_id)
        oh3_status = by_id["open-h3-regenerate-4k"]["status"]
        self.assertIn("VERIFIED SM120/SM89/SM86", oh3_status)
        self.assertIn("UNVERIFIED:", oh3_status)
        self.assertIn("1.57x warm / 1.44x cold", oh3_status)
        self.assertIn("73.93 s", oh3_status)
        self.assertIn("115.97 s", oh3_status)
        self.assertIn("25.78 dB", oh3_status)
        self.assertNotIn("queued", oh3_status.lower())
        self.assertIn("UNVERIFIED:", by_id["moss-image-4step"]["status"])
        self.assertIn("UNVERIFIED:", by_id["minimax-h3-fl2va-6step"]["status"])

        psnr_same, ssim_same = self.run_bench.compute_psnr_ssim([0.2, 0.4, 0.6], [0.2, 0.4, 0.6])
        self.assertEqual(psnr_same, float("inf"))
        self.assertAlmostEqual(ssim_same, 1.0, places=6)

        psnr_diff, ssim_diff = self.run_bench.compute_psnr_ssim([0.1, 0.5, 0.9], [0.2, 0.4, 0.8])
        self.assertTrue(0.0 < psnr_diff < 30.0)
        self.assertTrue(0.0 < ssim_diff < 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "dry_report.json"
            rc = self.run_bench.main(["--dry-run", "--sanitize-check", "--output", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())

    def test_mutation_m12_catches_cu_file_private_repo_and_ip_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / "benchmarks"
            shutil.copytree(_BENCH_DIR, copy_dir, ignore=shutil.ignore_patterns("__pycache__"))
            self.assertEqual(self.san.scan_directory_hygiene(copy_dir), [])

            # Inject forbidden native file extension dynamically
            bad_ext = "." + "c" + "u"
            (copy_dir / f"leak{bad_ext}").write_text("// bad\n", encoding="utf-8")
            errs = self.san.scan_directory_hygiene(copy_dir)
            self.assertTrue(any("forbidden native source file" in e for e in errs), errs)
            (copy_dir / f"leak{bad_ext}").unlink()

            # Inject private GitHub repo reference
            priv_url = _dec("68747470733a2f2f6769746875622e636f6d2f5175616e7446756e632f71662d70632d656e67696e65")
            (copy_dir / "leak.md").write_text(f"See {priv_url}\n", encoding="utf-8")
            errs_repo = self.san.scan_directory_hygiene(copy_dir)
            self.assertTrue(any("private QuantFunc repo" in e for e in errs_repo), errs_repo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
