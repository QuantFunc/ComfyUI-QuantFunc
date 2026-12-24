"""CPU-only Sol/sparse option and migration checks; no Comfy, Torch or engine import."""
import ast
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _source_map import read_logical_source  # noqa: E402
import qf_sol  # noqa: E402


def mixin():
    tree = ast.parse(read_logical_source(ROOT, "qf_modelpatcher.py"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin")
    cls.decorator_list = []
    wanted = {"set_sol_tau", "set_sol_options", "residency_opts", "dial_opts",
              "adopt_session_dials_from", "_effective_cat_ratio"}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted or
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_SESSION_DIALS" for t in n.targets)]
    import types as _types
    from qf_internal.runtime_policy import sampler_policy as _qf_sampler_policy
    ns = {
        "qf_sol": qf_sol,
        "_CAT_KEEP_DEFAULT": 0.80,
        "_qf_sampler_policy": _qf_sampler_policy,
        "_cp": _types.SimpleNamespace(_CAT_KEEP_DEFAULT=0.80, qf_sol=qf_sol),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "mixin", "exec"), ns)
    model = ns["QFSessionModelMixin"]()
    model._video_enhance = False
    model._has_ref_only_lora = lambda: False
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
            opt = qf_sol.from_loader(sparse_attn=f"  {profile.upper()} ")
            expected = {
                "enabled": True,
                "profile": profile,
                "first_steps_dense": 1,
                "last_steps_dense": 0 if profile == "fast" else 1,
                "window": None,
                "min_tokens": 0,
            }
            self.assertEqual(opt.native(), expected)
            self.assertEqual(opt.native(sampling), expected)
            self.assertEqual(sampling.calls, [])
            self.assertNotIn("tau", expected)
            self.assertNotIn("selector", expected)
            self.assertNotIn("sink_conditioning", expected)

        # Legacy sol_start_percent / sol_end_percent are ignored for window (first_steps_dense=1; fast last=0, balanced/quality last=1)
        sampling_full = Sampling()
        full_payload = qf_sol.from_loader(
            sparse_attn="balanced",
            sol_start_percent=0.2,
            sol_end_percent=0.9,
        ).native(sampling_full)
        self.assertEqual(sampling_full.calls, [])
        self.assertEqual(full_payload, {
            "enabled": True,
            "profile": "balanced",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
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
            "first_steps_dense": 1,
            "last_steps_dense": 1,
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
        self.assertEqual(sampling_mix.calls, [])
        self.assertEqual(mix_payload, {
            "enabled": True,
            "profile": "fast",
            "first_steps_dense": 1,
            "last_steps_dense": 0,
            "window": None,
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
                "first_steps_dense": 1,
                "last_steps_dense": 1,
                "window": None,
                "min_tokens": 0,
                "sink_conditioning": "off",
            })
            self.assertNotIn("selector", opts["sparse"])
            self.assertNotIn("tau", opts["sparse"])
        # Active profile never requires model_sampling
        model.set_sol_tau("quality")
        self.assertEqual(model.dial_opts()["sparse"], {
            "enabled": True,
            "profile": "quality",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 0,
        })
        model.set_sol_tau("off")
        self.assertNotIn("sparse", model.dial_opts())
        model.set_sol_tau("0.25")
        self.assertEqual(model.dial_opts()["sparse"], {
            "enabled": True,
            "profile": "balanced",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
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
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 0,
            "sink_conditioning": "off",
        })
        self.assertEqual(qf_sol.from_loader(sol_tau=0.99999).profile, "balanced")
        new = qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_tau=0)
        self.assertTrue(new.enabled)
        self.assertEqual(new.profile, "balanced")
        self.assertEqual(new.min_tokens, 12288)
        self.assertEqual(new.native(), {
            "enabled": True,
            "profile": "balanced",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 12288,
            "sink_conditioning": "exact_kv_and_rows",
        })
        self.assertFalse(qf_sol.from_loader(sol_version=2).enabled)
        self.assertFalse(qf_sol.from_loader(sol_version=2, sol_enabled=False).enabled)
        self.assertIsNone(qf_sol.from_loader(sol_version=2, sol_enabled=False).native())
        self.assertEqual(qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_min_tokens=0).min_tokens, 0)
        self.assertIsNone(qf_sol.from_loader(sol_version=3).native())

    def test_window_always_null_never_requires_sampling_and_reset(self):
        calls = []

        class Sampling:
            def percent_to_sigma(self, p):
                calls.append(p)
                return 2 / (1 + 3 * p)

        model = mixin()
        model.model_sampling = Sampling()
        model.set_sol_options(qf_sol.from_loader(sol_version=2, sol_enabled=True))
        opts = model.dial_opts()["sparse"]
        self.assertEqual(calls, [])
        self.assertEqual(opts, {
            "enabled": True,
            "profile": "balanced",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 12288,
            "sink_conditioning": "exact_kv_and_rows",
        })
        self.assertNotIn("selector", opts)
        self.assertNotIn("tau", opts)
        model.set_sol_options(qf_sol.from_loader(sol_version=2, sol_enabled=True, sol_window_enabled=False))
        self.assertIsNone(model.dial_opts()["sparse"]["window"])
        self.assertEqual(model.dial_opts()["sparse"]["first_steps_dense"], 1)
        self.assertEqual(model.dial_opts()["sparse"]["last_steps_dense"], 1)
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
            # native() must never call percent_to_sigma since window is always None
            self.assertEqual(
                qf_sol.from_loader(sparse_attn="balanced", sol_start_percent=0.2, sol_end_percent=0.9).native(BadSampling()),
                {
                    "enabled": True,
                    "profile": "balanced",
                    "first_steps_dense": 1,
                    "last_steps_dense": 1,
                    "window": None,
                    "min_tokens": 0,
                },
            )

    def test_invalid_or_ambiguous_input_is_rejected(self):
        for kwargs in (
            {"sol_enabled": True},
            {"sol_version": 4},
            {"sol_version": 0},
            {"sol_version": True},
            {"sol_version": 3, "sol_enabled": True},
            {"sol_version": 3, "sol_tau": 0.5},
            {"sol_version": 3, "sol_start_percent": -0.1},
            {"sol_tau": math.nan},
            {"sol_tau": 1.5},
            {"sol_tau": -0.1},
            {"sol_start_percent": 0.2},
            {"sol_version": 2, "sol_enabled": 1},
            {"sol_version": 2, "sol_window_enabled": "yes"},
            {"sol_version": 2, "sol_tau": math.inf},
            {"sol_version": 2, "sol_tau": 5.0},
            {"sol_version": 2, "sol_start_percent": 0.8, "sol_end_percent": 0.2},
            {"sol_version": 2, "sol_min_tokens": 1.5},
            {"sol_version": 2, "sol_sink_conditioning": "bogus"},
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
        self.assertEqual(first["sparse"], {
            "enabled": True,
            "profile": "quality",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 0,
        })
        first["sparse"]["profile"] = "fast"
        self.assertEqual(clone.dial_opts()["sparse"]["profile"], "quality")
        clone.set_sol_options(qf_sol.from_loader(sparse_attn="off"))
        self.assertNotIn("sparse", clone.dial_opts())
        self.assertIn("sparse", original.dial_opts())

    def test_legacy_payload_matches_canonical_pc_engine_sparse_schema(self):
        self.assertEqual(qf_sol.from_loader(sol_tau=0.25).native(), {
            "enabled": True,
            "profile": "balanced",
            "first_steps_dense": 1,
            "last_steps_dense": 1,
            "window": None,
            "min_tokens": 0,
            "sink_conditioning": "off",
        })
        self.assertEqual(qf_sol.from_loader(sol_version=2, sol_enabled=True).sink_conditioning,
                         "exact_kv_and_rows")

    def test_total_steps_short_schedule_matrix_and_tail_cropping(self):
        steps_cases = (None, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 10**18)
        for steps in steps_cases:
            self.assertIsNone(qf_sol.from_loader(sparse_attn="off").native(total_steps=steps))
            expect_short = steps is not None and 0 < steps <= 6
            variants = [
                ("fast", qf_sol.from_loader(sparse_attn="fast"), 0, None),
                ("balanced", qf_sol.from_loader(sparse_attn="balanced"), 0, None),
                ("quality", qf_sol.from_loader(sparse_attn="quality"), 0, None),
                ("balanced", qf_sol.from_loader(sol_tau=0.25), 0, "off"),
                ("balanced", qf_sol.from_loader(sol_version=2, sol_enabled=True), 12288, "exact_kv_and_rows"),
            ]
            for prof, opt, min_tokens, sink in variants:
                payload = opt.native(total_steps=steps)
                is_short_cropped = steps is not None and 0 < steps <= 2
                expected_last = 0 if (prof == "fast" or is_short_cropped) else 1
                expected = {
                    "enabled": True,
                    "profile": prof,
                    "first_steps_dense": 1,
                    "last_steps_dense": expected_last,
                    "window": None,
                    "min_tokens": min_tokens,
                }
                if expect_short:
                    expected["plan_interval"] = 1
                    expected["budget_edge_steps"] = 0
                if sink is not None:
                    expected["sink_conditioning"] = sink
                self.assertEqual(payload, expected, f"profile={prof} steps={steps} sink={sink}")

        # Explicit short-schedule checks (total <= 6): all three profiles emit budget_edge_steps=0;
        # balanced/quality keep last_steps_dense=1 for 3..6 while the high-speed profile keeps 0; >= 7 omits budget_edge_steps.
        for s in (3, 4, 5, 6):
            bal_short = qf_sol.from_loader(sparse_attn="balanced").native(total_steps=s)
            self.assertEqual(bal_short["last_steps_dense"], 1)
            self.assertEqual(bal_short["plan_interval"], 1)
            self.assertEqual(bal_short["budget_edge_steps"], 0)
            qual_short = qf_sol.from_loader(sparse_attn="quality").native(total_steps=s)
            self.assertEqual(qual_short["last_steps_dense"], 1)
            self.assertEqual(qual_short["plan_interval"], 1)
            self.assertEqual(qual_short["budget_edge_steps"], 0)
            fast_short = qf_sol.from_loader(sparse_attn="fast").native(total_steps=s)
            self.assertEqual(fast_short["last_steps_dense"], 0)
            self.assertEqual(fast_short["plan_interval"], 1)
            self.assertEqual(fast_short["budget_edge_steps"], 0)
        for s in (None, 0, -1, 7, 8, 20):
            for prof in ("fast", "balanced", "quality"):
                self.assertNotIn("budget_edge_steps", qf_sol.from_loader(sparse_attn=prof).native(total_steps=s))
        for s in (1, 2):
            for prof in ("fast", "balanced", "quality"):
                tiny = qf_sol.from_loader(sparse_attn=prof).native(total_steps=s)
                self.assertEqual(tiny["last_steps_dense"], 0)
                self.assertEqual(tiny["budget_edge_steps"], 0)

    def test_mutation_m18_short_schedule_budget_edge_steps_caught(self):
        """M18: restricting budget_edge_steps=0 back to fast-only must fail short-schedule balanced/quality assertions."""
        import types
        from unittest import mock

        src = (ROOT / "qf_sol.py").read_text(encoding="utf-8")
        target = (
            '        if steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS:\n'
            '            out["plan_interval"] = 1\n'
            '            out["budget_edge_steps"] = 0'
        )
        self.assertIn(target, src)
        mut_src = src.replace(
            target,
            '        if steps is not None and steps <= _SHORT_SCHEDULE_MAX_STEPS:\n'
            '            out["plan_interval"] = 1\n'
            '            if self.profile == "fast":\n'
            '                out["budget_edge_steps"] = 0',
            1,
        )
        mut_mod = types.ModuleType("qf_sol_mut_m18")
        exec(compile(mut_src, str(ROOT / "qf_sol.py"), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "qf_sol", mut_mod):
            with self.assertRaises(AssertionError):
                SolOptionsTest("test_total_steps_short_schedule_matrix_and_tail_cropping").debug()

    def test_mutation_m13_short_schedule_tail_cropping_caught(self):
        """M13: reverting steps in (3, 4, 5) back to subtracting _MIN_SPARSE_STEPS_BEFORE_TAIL=4 must go RED."""
        import types
        from unittest import mock

        src = (ROOT / "qf_sol.py").read_text(encoding="utf-8")
        target = (
            "            if steps in (3, 4, 5):\n"
            "                avail = max(0, steps - first_steps_dense - 1)\n"
            "            else:\n"
            "                avail = max(0, steps - first_steps_dense - _MIN_SPARSE_STEPS_BEFORE_TAIL)"
        )
        self.assertIn(target, src)
        mut_src = src.replace(
            target,
            "            avail = max(0, steps - first_steps_dense - _MIN_SPARSE_STEPS_BEFORE_TAIL)",
            1,
        )
        mut_mod = types.ModuleType("qf_sol_mut_m13")
        exec(compile(mut_src, str(ROOT / "qf_sol.py"), "exec"), mut_mod.__dict__)
        with mock.patch.object(sys.modules[__name__], "qf_sol", mut_mod):
            with self.assertRaises(AssertionError):
                SolOptionsTest("test_total_steps_short_schedule_matrix_and_tail_cropping").debug()

    def test_total_steps_validation_runs_before_enabled_check(self):
        bad_values = (True, False, 3.0, 6.5, "6", [], object())
        for prof in ("off", "fast", "balanced", "quality"):
            opt = qf_sol.from_loader(sparse_attn=prof)
            for bad in bad_values:
                with self.assertRaisesRegex(ValueError, "Sol total_steps must be an integer"):
                    opt.native(total_steps=bad)

    def test_dial_opts_and_residency_opts_forward_valid_num_steps(self):
        m = mixin()
        m.set_sol_options(qf_sol.from_loader(sparse_attn="balanced"))
        baseline = m.dial_opts()["sparse"]
        self.assertEqual(baseline["last_steps_dense"], 1)
        self.assertNotIn("plan_interval", baseline)

        for ns in (None, -1, 0, True, False, 3.5, "6", 1, 3, 5, 6, 7, 8, 20):
            m._num_steps = ns
            expected_steps = ns if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0 else None
            expected = qf_sol.from_loader(sparse_attn="balanced").native(total_steps=expected_steps)
            self.assertEqual(m.dial_opts()["sparse"], expected, f"_num_steps={ns!r}")
            self.assertEqual(m.residency_opts()["sparse"], expected, f"residency _num_steps={ns!r}")

        src = mixin()
        src.set_sol_options(qf_sol.from_loader(sparse_attn="balanced"))
        src._num_steps = 3
        dst = mixin()
        dst.set_sol_options(qf_sol.from_loader(sparse_attn="fast"))
        dst._num_steps = 8
        dst.adopt_session_dials_from(src)
        adopted = dst.dial_opts()["sparse"]
        self.assertEqual(adopted["profile"], "balanced")
        self.assertEqual(adopted["last_steps_dense"], 1)
        self.assertNotIn("plan_interval", adopted)


if __name__ == "__main__":
    unittest.main()
