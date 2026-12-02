"""CPU-only Sol/sparse option and migration checks; no Comfy, Torch or engine import."""
import ast
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qf_sol  # noqa: E402


def mixin():
    tree = ast.parse((ROOT / "qf_modelpatcher.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
    cls.decorator_list = []
    wanted = {"set_sol_tau", "set_sol_options", "residency_opts", "dial_opts",
              "adopt_session_dials_from", "_effective_cat_ratio"}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted or
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_SESSION_DIALS" for t in n.targets)]
    ns = {"qf_sol": qf_sol, "_CAT_KEEP_DEFAULT": 0.80}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "mixin", "exec"), ns)
    model = ns["QFSessionModelMixin"]()
    model._video_enhance = False
    return model


class SolOptionsTest(unittest.TestCase):
    def test_unified_profile_payload_and_hidden_overrides(self):
        self.assertFalse(hasattr(qf_sol, "legacy_tau"))
        self.assertFalse(hasattr(qf_sol, "f32"))

        class Sampling:
            def __init__(self):
                self.calls = []

            def percent_to_sigma(self, p):
                self.calls.append(p)
                return 2 / (1 + 3 * p)

        self.assertIsNone(qf_sol.from_loader(sparse_attn="off").native())
        self.assertIsNone(qf_sol.from_loader(sparse_attn="  OFF ").native())

        for profile in ("balanced", "quality", "fast"):
            sampling = Sampling()
            payload = qf_sol.from_loader(
                sparse_attn=f"  {profile.upper()} ",
                sol_start_percent=0.0,
                sol_end_percent=0.9,
            ).native(sampling)
            self.assertEqual(sampling.calls, [0.0, 0.9])
            self.assertEqual(payload, {
                "enabled": True,
                "profile": profile,
                "window": {"sigma_start": 2.0, "sigma_end": 2 / 3.7},
                "min_tokens": 0,
            })
            self.assertNotIn("tau", payload)
            self.assertNotIn("selector", payload)
            self.assertNotIn("sink_conditioning", payload)

        # start=0.0, end=1.0 -> window=None (even without sampling or with sampling)
        sampling_full = Sampling()
        full_payload = qf_sol.from_loader(
            sparse_attn="balanced",
            sol_start_percent=0.0,
            sol_end_percent=1.0,
        ).native(sampling_full)
        self.assertEqual(sampling_full.calls, [])
        self.assertEqual(full_payload, {
            "enabled": True,
            "profile": "balanced",
            "window": None,
            "min_tokens": 0,
        })

        # Explicit hidden overrides pass through verbatim
        ov_payload = qf_sol.from_loader(
            sparse_attn="quality",
            sol_start_percent=0.0,
            sol_end_percent=1.0,
            sol_min_tokens=4096,
            sol_sink_conditioning="exact_kv",
        ).native()
        self.assertEqual(ov_payload, {
            "enabled": True,
            "profile": "quality",
            "window": None,
            "min_tokens": 4096,
            "sink_conditioning": "exact_kv",
        })

        # New + legacy passed simultaneously: sparse_attn wins deterministically
        sampling_mix = Sampling()
        mix_payload = qf_sol.from_loader(
            sparse_attn="fast",
            sol_version=2,
            sol_enabled=False,
            sol_window_enabled=False,
            sol_tau=1.3,
            sol_start_percent=0.1,
            sol_end_percent=0.8,
            sol_min_tokens=2048,
            sol_sink_conditioning="off",
        ).native(sampling_mix)
        self.assertEqual(sampling_mix.calls, [0.1, 0.8])
        self.assertEqual(mix_payload, {
            "enabled": True,
            "profile": "fast",
            "window": {"sigma_start": 2 / (1 + 3 * 0.1), "sigma_end": 2 / (1 + 3 * 0.8)},
            "min_tokens": 2048,
            "sink_conditioning": "off",
        })
        self.assertIsNone(qf_sol.from_loader(
            sparse_attn="off",
            sol_version=2,
            sol_enabled=True,
            sol_tau=0.25,
        ).native())

    def test_existing_legacy_setter_migrates_to_canonical_sparse_object(self):
        model = mixin()
        model.set_sol_tau(0.25)
        for opts in (model.dial_opts(), model.residency_opts()):
            self.assertIn("sparse", opts)
            self.assertNotIn("sol", opts)
            self.assertNotIn("sparse_cdf", opts)
            self.assertNotIn("sol_tau", opts)
            self.assertEqual(opts["sparse"], {
                "enabled": True,
                "profile": "balanced",
                "window": None,
                "min_tokens": 0,
                "sink_conditioning": "off",
            })
            self.assertNotIn("selector", opts["sparse"])
            self.assertNotIn("tau", opts["sparse"])
        model.set_sol_tau("quality")
        with self.assertRaises(ValueError):
            model.dial_opts()
        class Sampling:
            def percent_to_sigma(self, p):
                return 2 / (1 + 3 * p)
        model.model_sampling = Sampling()
        self.assertEqual(model.dial_opts()["sparse"], {
            "enabled": True,
            "profile": "quality",
            "window": {"sigma_start": 1.25, "sigma_end": 2 / 3.7},
            "min_tokens": 0,
        })
        model.set_sol_tau("off")
        self.assertNotIn("sparse", model.dial_opts())
        model.set_sol_tau("0.25")
        self.assertEqual(model.dial_opts()["sparse"], {
            "enabled": True,
            "profile": "balanced",
            "window": None,
            "min_tokens": 0,
            "sink_conditioning": "off",
        })
        model.set_sol_tau("bogus")
        self.assertNotIn("sparse", model.dial_opts())
        model.set_sol_tau("turbo")
        self.assertNotIn("sparse", model.dial_opts())
        model.set_sol_tau(None)
        self.assertNotIn("sparse", model.dial_opts())

    def test_marker_defaults_zero_and_legacy_v1_v2_migration(self):
        self.assertFalse(qf_sol.from_loader().enabled)
        self.assertIsNone(qf_sol.from_loader().native())
        self.assertFalse(qf_sol.from_loader(sol_tau=0).enabled)
        self.assertFalse(qf_sol.from_loader(sol_tau=1).enabled)
        self.assertFalse(qf_sol.from_loader(sol_tau=1 - 0.5e-6).enabled)
        self.assertEqual(qf_sol.from_loader(sol_tau=0.75).native(), {
            "enabled": True,
            "profile": "balanced",
            "window": None,
            "min_tokens": 0,
            "sink_conditioning": "off",
        })
        self.assertEqual(qf_sol.from_loader(sol_tau=0.99999).profile, "balanced")
        new = qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_tau=0)
        self.assertTrue(new.enabled)
        self.assertEqual(new.profile, "balanced")
        self.assertEqual(new.min_tokens, 12288)
        self.assertFalse(qf_sol.from_loader(sol_version=2).enabled)
        self.assertFalse(qf_sol.from_loader(sol_version=2, sol_enabled=False).enabled)
        self.assertIsNone(qf_sol.from_loader(sol_version=2, sol_enabled=False).native())
        self.assertEqual(qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_min_tokens=0).min_tokens, 0)
        self.assertIsNone(qf_sol.from_loader(sol_version=3).native())

    def test_actual_sigma_mapping_unbounded_and_reset(self):
        calls = []

        class Sampling:
            def percent_to_sigma(self, p):
                calls.append(p)
                return 2 / (1 + 3 * p)

        model = mixin()
        model.model_sampling = Sampling()
        model.set_sol_options(qf_sol.from_loader(sol_version=2, sol_enabled=True))
        opts = model.dial_opts()["sparse"]
        self.assertEqual(calls, [0.2, 0.9])
        self.assertEqual(opts["profile"], "balanced")
        self.assertNotIn("selector", opts)
        self.assertNotIn("tau", opts)
        self.assertEqual(opts["window"], {"sigma_start": 1.25, "sigma_end": 2 / 3.7})
        self.assertEqual(opts["min_tokens"], 12288)
        self.assertEqual(opts["sink_conditioning"], "exact_kv_and_rows")
        model.set_sol_options(qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_window_enabled=False))
        self.assertIsNone(model.dial_opts()["sparse"]["window"])
        model.set_sol_options(qf_sol.from_loader(sol_version=2, sol_enabled=False))
        self.assertNotIn("sparse", model.dial_opts())
        self.assertNotIn("sol", model.dial_opts())
        model.set_sol_tau(0.25)
        self.assertIn("sparse", model.dial_opts())
        model.set_sol_tau(1)
        self.assertNotIn("sparse", model.dial_opts())
        for bad_fn in (lambda p: float("inf"), lambda p: float("nan"), lambda p: p):
            class BadSampling:
                percent_to_sigma = staticmethod(bad_fn)
            with self.subTest(bad_fn=bad_fn), self.assertRaises(ValueError):
                qf_sol.from_loader(sparse_attn="balanced", sol_start_percent=0.2, sol_end_percent=0.9).native(BadSampling())

    def test_invalid_or_ambiguous_input_is_rejected(self):
        for kwargs in (
            {"sol_enabled": True},
            {"sol_version": 4},
            {"sol_version": 0},
            {"sol_version": True},
            {"sol_version": 3, "sol_enabled": True},
            {"sol_version": 3, "sol_tau": 0.5},
            {"sol_tau": math.nan},
            {"sol_tau": 1.5},
            {"sol_tau": -0.1},
            {"sol_version": 2, "sol_enabled": 1},
            {"sol_version": 2, "sol_window_enabled": "yes"},
            {"sol_version": 2, "sol_tau": math.inf},
            {"sol_version": 2, "sol_tau": 5.0},
            {"sol_version": 2, "sol_start_percent": 0.8, "sol_end_percent": 0.2},
            {"sol_version": 2, "sol_min_tokens": 1.5},
            {"sparse_attn": "turbo"},
            {"sparse_attn": ""},
            {"sparse_attn": True},
            {"sparse_attn": 123},
            {"sparse_attn": "balanced", "sol_tau": math.nan},
            {"sparse_attn": "balanced", "sol_start_percent": 0.8, "sol_end_percent": 0.2},
            {"sparse_attn": "balanced", "sol_start_percent": -0.1},
            {"sparse_attn": "balanced", "sol_end_percent": 1.1},
            {"sparse_attn": "balanced", "sol_min_tokens": -1},
            {"sparse_attn": "balanced", "sol_min_tokens": 1.5},
            {"sparse_attn": "balanced", "sol_sink_conditioning": "bogus"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                qf_sol.from_loader(**kwargs)

    def test_lora_clone_keeps_options_and_independent_return_dicts(self):
        original, clone = mixin(), mixin()
        original.set_sol_options(qf_sol.from_loader(sparse_attn="quality", sol_start_percent=0.0, sol_end_percent=1.0))
        clone.adopt_session_dials_from(original)
        first = clone.dial_opts()
        self.assertEqual(first, original.dial_opts())
        first["sparse"]["profile"] = "fast"
        self.assertEqual(clone.dial_opts()["sparse"]["profile"], "quality")
        clone.set_sol_options(qf_sol.from_loader(sparse_attn="off"))
        self.assertNotIn("sparse", clone.dial_opts())
        self.assertIn("sparse", original.dial_opts())

    def test_legacy_payload_matches_canonical_pc_engine_sparse_schema(self):
        self.assertEqual(qf_sol.from_loader(sol_tau=0.25).native(), {
            "enabled": True, "profile": "balanced", "window": None,
            "min_tokens": 0, "sink_conditioning": "off"})
        self.assertEqual(qf_sol.from_loader(sol_version=2, sol_enabled=True).sink_conditioning,
                         "exact_kv_and_rows")


if __name__ == "__main__":
    unittest.main()
