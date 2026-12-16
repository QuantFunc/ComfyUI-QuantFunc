#!/usr/bin/env python3
"""Tests for FLUX.2 Klein 4B/9B licenses & 4-SM isolation, Ideogram 4.6 dev commercial block, and BYO protection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
_SYNC_PATH = _PLUGIN_ROOT / "scripts" / "sync_hf_model_cards.py"


def _load_sync():
    spec = importlib.util.spec_from_file_location("qf_sync_hf_cards_uut", str(_SYNC_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Flux2Klein9BAndComplianceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_sync()

    def test_klein9b_verified_and_license_compliance_distinct_from_4b(self) -> None:
        cards = self.mod.sync_model_cards(dry_run=True)
        self.assertIn("flux2-klein-9b", cards)
        self.assertIn("flux2-klein-4b", cards)
        self.assertIn("moss-image-int4", cards)
        self.assertIn("minimax-h3-int4-v2", cards)

        k9_spec = self.mod.MODEL_CARD_CATALOG["flux2-klein-9b"]
        k9_card = cards["flux2-klein-9b"]
        self.assertIn("FLUX.2 Klein 9B", k9_card)
        self.assertEqual(k9_spec.tier, "official_free")
        self.assertIn("Community Standard 4-bit", k9_card)
        self.assertIn("FLUX Non-Commercial License", k9_card)
        self.assertNotIn("UNVERIFIED:", k9_card)
        self.assertNotIn("commercial_eligible", k9_card.lower())
        self.assertNotIn("quantfunc eula", k9_card.lower())
        self.assertNotIn("eula", k9_card.lower())
        self.assertNotIn("quantfunc int4 (4-bit)", k9_card.lower())
        for expected_metric in (
            "0.50 s", "11.71 s", "23.46x", "16.51 GiB", "10.04 GiB", "10.83 GiB",
            "0.77 s", "2.56 s", "3.32x", "16.24 GiB", "10.02 GiB", "10.57 GiB",
            "2.59 s", "5.16 s", "1.99x", "15.92 GiB", "10.20 GiB",
            "7.00 s", "14.28 s", "2.04x", "14.55 GiB", "8.79 GiB", "10.59 GiB",
        ):
            self.assertIn(expected_metric, k9_card)
        for sm, vals in self.mod.KLEIN_4B_BENCHMARKS.items():
            for val in vals.values():
                self.assertNotIn(val, k9_card, f"Klein 9B card contaminated with Klein 4B {sm} value {val!r}")

        k4_spec = self.mod.MODEL_CARD_CATALOG["flux2-klein-4b"]
        k4_card = cards["flux2-klein-4b"]
        self.assertEqual(k4_spec.license_name, "Apache License 2.0")
        self.assertIn("Apache License 2.0", k4_card)
        self.assertNotIn("non-commercial", k4_spec.license_name.lower())

        for comm_id in ("moss-image-int4", "minimax-h3-int4-v2"):
            self.assertIn("QuantFunc Pro 4-bit", cards[comm_id])
            self.assertNotIn("QuantFunc INT4 (4-bit)", cards[comm_id])
            self.assertIn("UNVERIFIED:", cards[comm_id])

        forbidden_acronym = "w" + "4a4"
        for mid, text in cards.items():
            self.assertNotIn(forbidden_acronym, text.lower(), f"banned acronym leaked in {mid}")
            self.assertNotIn("/pricing", text.lower())
            self.assertNotIn("/playground", text.lower())
            self.assertIn("MYNDEER LLC", text)

    def test_ideogram46_commercial_hard_block_and_official_byo_intact(self) -> None:
        for bad_id in ("ideogram46", "ideogram-4.6-dev", "Ideogram 4.6 dev"):
            with self.assertRaises(ValueError):
                self.mod.validate_model_allowed(bad_id)
            with self.assertRaises(ValueError):
                self.mod.sync_model_cards([bad_id], dry_run=True)

        # Official non-commercial BYO preset must remain untouched
        byo_cfg = _PLUGIN_ROOT / "configs" / "ideogram-4.6-dev" / "qf_native.json"
        self.assertTrue(byo_cfg.is_file())
        doc = json.loads(byo_cfg.read_text(encoding="utf-8"))
        self.assertEqual(doc.get("family"), "ideogram46")

    def test_mutation_m18_catches_4b_reuse_license_inversion_and_acronym_leak(self) -> None:
        spec = self.mod.MODEL_CARD_CATALOG["flux2-klein-9b"]
        valid = self.mod.render_model_card(spec)
        self.assertEqual(self.mod.validate_rendered_card(valid, spec), [])

        bad_4b_copy = valid.replace("0.50 s", "0.49 s")
        self.assertTrue(self.mod.validate_rendered_card(bad_4b_copy, spec))

        bad_stale_unv = valid + "\nUNVERIFIED: stale placeholder\n"
        self.assertTrue(self.mod.validate_rendered_card(bad_stale_unv, spec))

        bad_commercial = valid.replace("official_free", "commercial_eligible")
        self.assertTrue(self.mod.validate_rendered_card(bad_commercial, spec))

        bad_eula = valid.replace("Black Forest Labs FLUX Non-Commercial License", "QuantFunc EULA")
        self.assertTrue(self.mod.validate_rendered_card(bad_eula, spec))

        bad_spec = self.mod.ModelCardSpec(
            model_id=spec.model_id,
            family=spec.family,
            display_name=spec.display_name,
            tier="commercial_eligible",
            quant_format=spec.quant_format,
            license_name=spec.license_name,
            summary=spec.summary,
            benchmarks=spec.benchmarks,
            notes=spec.notes,
        )
        self.assertTrue(self.mod.validate_rendered_card(valid, bad_spec))

        spec_4b = self.mod.MODEL_CARD_CATALOG["flux2-klein-4b"]
        valid_4b = self.mod.render_model_card(spec_4b)
        self.assertEqual(self.mod.validate_rendered_card(valid_4b, spec_4b), [])
        bad_4b_lic = valid_4b.replace("Apache License 2.0", "Non-Commercial License")
        self.assertTrue(self.mod.validate_rendered_card(bad_4b_lic, spec_4b))

        bad_acronym = valid + f"\nLegacy token: {'W' + '4A4'}\n"
        self.assertTrue(self.mod.validate_rendered_card(bad_acronym, spec))

    def test_cli_dry_run_writes_no_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cards"
            rc = self.mod.main(["--dry-run", "--output-dir", str(out_dir), "--json"])
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
