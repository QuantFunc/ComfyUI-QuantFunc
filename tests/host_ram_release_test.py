#!/usr/bin/env python3
"""#738: a dropped model's pipeline hands its host copy back before holding it puts ComfyUI under its RAM headroom.

A 32 GB PC froze while ComfyUI staged QI-2.1's 16.7 GB TE on top of the idle Krea-2 pipeline's 8.85 GB host backup,
which the plugin swept only at its next cold create. plugin._install_host_ram_release runs that same sweep from
ComfyUI's own RAM-pressure hook (comfy.memory_management.extra_ram_release, called before every staging pin), after
ComfyUI's own release, once the available RAM is less than ComfyUI's headroom plus what the dead pipelines hold (their
capacity_bytes), and only for handles whose every consumer is gone. Run with COMFY_ROOT and its Python environment (CPU
mode).
"""
import gc
import inspect
import logging
import os
import re
import sys
import textwrap
import threading
import types
import unittest
import weakref
from unittest import mock

import torch
from host_loader_contract_test import plugin

import comfy.memory_management as cmm
import comfy.model_management as cmodel

GiB = 1 << 30


class Handle:
    """A cached engine handle: only what _retire_handle and the release read."""

    def __init__(self, events, capacity):
        self.lib, self.xfm, self.events = object(), object(), events
        self.capacity_bytes = capacity

    def destroy(self):
        self.events.append("destroy")


class Consumer:
    pass


class HostRamRelease(unittest.TestCase):
    """ComfyUI's headroom 3 GiB; a dropped model's pipeline holding 10 GiB is released once available < 3 + 10 GiB."""

    def setUp(self):
        self.saved = (dict(plugin._PIPELINE_CACHE), {k: list(v) for k, v in plugin._PIPELINE_MODELS.items()},
                      {k: set(v) for k, v in plugin._PIPELINE_SIGS.items()})
        plugin._PIPELINE_CACHE.clear()
        plugin._PIPELINE_MODELS.clear()
        plugin._PIPELINE_SIGS.clear()
        vae_mod = plugin._h3_vae_mod()
        vae_cache_mod = getattr(vae_mod, "_h3a", vae_mod) if vae_mod is not None else None
        if vae_cache_mod is not None:
            self.saved_vae = (dict(vae_cache_mod._VAE_CACHE), {k: list(v) for k, v in vae_cache_mod._VAE_CONSUMERS.items()})
            vae_cache_mod._VAE_CACHE.clear()
            vae_cache_mod._VAE_CONSUMERS.clear()
        else:
            self.saved_vae = None
        self.events = []
        cmm.set_ram_cache_release_state(lambda target, free_active=False: self.events.append(("comfy", target)) or 0,
                                        3 * GiB)

    def tearDown(self):
        cmm.set_ram_cache_release_state(None, 0)
        for live, saved in zip((plugin._PIPELINE_CACHE, plugin._PIPELINE_MODELS, plugin._PIPELINE_SIGS), self.saved):
            live.clear()
            live.update(saved)
        vae_mod = plugin._h3_vae_mod()
        vae_cache_mod = getattr(vae_mod, "_h3a", vae_mod) if vae_mod is not None else None
        if vae_cache_mod is not None and self.saved_vae is not None:
            vae_cache_mod._VAE_CACHE.clear()
            vae_cache_mod._VAE_CACHE.update(self.saved_vae[0])
            vae_cache_mod._VAE_CONSUMERS.clear()
            vae_cache_mod._VAE_CONSUMERS.update(self.saved_vae[1])

    def cached(self, key, alive, capacity=10 * GiB):
        consumer, handle = Consumer(), Handle(self.events, capacity)
        plugin._PIPELINE_CACHE[key] = handle
        plugin._PIPELINE_MODELS[key] = [weakref.ref(consumer)]
        if not alive:   # ComfyUI dropped the model: its consumer is gone
            del consumer
            gc.collect()
            consumer = None
        return handle, consumer

    def stage(self, available):
        """One staging pin: ComfyUI asks its RAM cache for its headroom first."""
        with mock.patch.object(cmodel, "get_free_memory", return_value=available) as avail:
            cmm.extra_ram_release(cmm.RAM_CACHE_HEADROOM)
        return avail

    def test_installed_at_plugin_import(self):
        self.assertTrue(getattr(cmm.extra_ram_release, "_qf_host_ram_release", False))

    def test_fires_when_the_dead_holding_exceeds_the_room_above_the_headroom(self):
        self.cached("dead", alive=False)
        self.stage(12 * GiB)   # above ComfyUI's 3 GiB headroom: must NOT double-count held dead bytes
        self.assertIn("dead", plugin._PIPELINE_CACHE)
        self.stage(2 * GiB)    # strictly below ComfyUI's 3 GiB headroom -> MUST reclaim
        self.assertNotIn("dead", plugin._PIPELINE_CACHE)
        self.assertEqual(self.events, [("comfy", 3 * GiB), ("comfy", 3 * GiB), "destroy"])

    def test_fires_under_deep_pressure(self):
        self.cached("dead", alive=False)
        self.stage(1 * GiB)
        self.assertNotIn("dead", plugin._PIPELINE_CACHE)

    def test_keeps_it_while_ram_is_ample(self):
        self.cached("dead", alive=False)
        self.stage(13 * GiB)   # exactly the headroom plus the holding: keeping it leaves ComfyUI its headroom
        self.assertIn("dead", plugin._PIPELINE_CACHE)
        self.assertEqual(self.events, [("comfy", 3 * GiB)])

    def test_no_dead_pipeline_no_read(self):
        _, keep = self.cached("live", alive=True)
        avail = self.stage(1 * GiB)
        self.assertIn("live", plugin._PIPELINE_CACHE)
        self.assertNotIn("destroy", self.events)
        self.assertFalse(avail.called)   # nothing dead: not even an availability read on this per-pin path
        del keep

    def test_one_live_consumer_keeps_the_handle(self):
        _, keep = self.cached("shared", alive=True)   # two loaders on one package: one dropped, one still live
        gone = Consumer()
        plugin._PIPELINE_MODELS["shared"].append(weakref.ref(gone))
        del gone
        gc.collect()
        avail = self.stage(1 * GiB)
        self.assertIn("shared", plugin._PIPELINE_CACHE)
        self.assertFalse(avail.called)   # not dead while any consumer lives
        del keep

    def test_unknown_capacity_falls_back_to_the_headroom(self):
        self.cached("dead", alive=False, capacity=0)   # no capacity figure: ComfyUI's headroom alone decides
        self.stage(4 * GiB)
        self.assertIn("dead", plugin._PIPELINE_CACHE)
        self.stage(2 * GiB)
        self.assertNotIn("dead", plugin._PIPELINE_CACHE)

    def test_passes_every_argument_through_and_contains_its_own_failure(self):
        """A ComfyUI that forwards more arguments (its cache's ram_release already takes min_entry_size) must reach its
        own function unchanged, get its own answer back, and never see our failure."""
        seen, installed = [], cmm.extra_ram_release

        def comfy_release(target, *args, **kwargs):
            seen.append((target, args, kwargs))
            return 7
        cmm.extra_ram_release = comfy_release
        try:
            plugin._install_host_ram_release()   # wraps this ComfyUI function
            self.cached("dead", alive=False)
            with mock.patch.object(plugin, "_sweep_dead_pipelines", side_effect=RuntimeError("native refused")), \
                    mock.patch.object(cmodel, "get_free_memory", return_value=0):
                got = cmm.extra_ram_release(3 * GiB, True, min_entry_size=5)
        finally:
            cmm.extra_ram_release = installed
        self.assertEqual((got, seen), (7, [(3 * GiB, (True,), {"min_entry_size": 5})]))

    def test_comfyui_reaches_the_hook_through_the_module_attribute(self):
        """The hook works only while ComfyUI looks it up on comfy.memory_management at call time: a `from ... import`
        would bind the original and bypass it silently. Derived from the installed ComfyUI core source."""
        root = os.environ["COMFY_ROOT"]
        files = [os.path.join(root, f) for f in ("execution.py", "main.py", "nodes.py", "server.py")]
        for sub in ("comfy", "comfy_execution", "comfy_extras"):
            for dirpath, _, names in os.walk(os.path.join(root, sub)):
                files += [os.path.join(dirpath, n) for n in names if n.endswith(".py")]
        calls, bad = 0, []
        for path in files:
            if not os.path.isfile(path):
                continue
            src = open(path, encoding="utf-8", errors="replace").read()
            for line in src.splitlines():
                if "extra_ram_release" not in line or line.lstrip().startswith(("def extra_ram_release", "#")):
                    continue
                if re.search(r"\bimport\b.*\bextra_ram_release\b", line) or re.search(r"(?<!memory_management\.)\bextra_ram_release\(", line):
                    bad.append(f"{os.path.relpath(path, root)}: {line.strip()}")
                elif "memory_management.extra_ram_release(" in line:
                    calls += 1
        self.assertEqual(bad, [])
        self.assertGreater(calls, 0)   # ComfyUI still calls it (else the hook never runs)

    # ── #748: a settings-only change. ComfyUI drops the old patcher at the prompt's first model load; the new loader may
    # run only after another node staged its model. The pipeline that loader makes again is kept while that prompt runs.
    LTX_SIG = ("ltx2", "ltx.safetensors", None, False)   # an API prompt that omits model_config and pinned_memory (default OFF)

    @staticmethod
    def prompt(loader_inputs, *, connected=True):
        """An LTX-2.5 prompt in ComfyUI's API format: loader 1 -> sampler 8 -> output 9, the TE branch 3 -> 2 -> 8, and
        (connected=False) the loader left out of what the output needs."""
        return {"1": {"class_type": "QuantFuncLTXLoader",
                      "inputs": {"transformer": "ltx.safetensors", "quality_enhance": True, **loader_inputs}},
                "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "te.safetensors", "type": "ltxv"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "rain", "clip": ["3", 0]}},
                "7": {"class_type": "UNETLoader", "inputs": {"unet_name": "other.safetensors"}},
                "8": {"class_type": "KSampler", "inputs": {"model": ["1" if connected else "7", 0], "positive": ["2", 0]}},
                "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}}}

    def running(self, prompt, outputs=("9",)):
        """ComfyUI's queue while that prompt runs (PromptQueue.currently_running: (number, id, prompt, extra, outputs))."""
        queue = types.SimpleNamespace(mutex=threading.RLock(), currently_running={0: (0, "p", prompt, {}, list(outputs))})
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=queue)))
        patch = mock.patch.dict(sys.modules, {"server": server})
        patch.start()
        self.addCleanup(patch.stop)
        return queue

    def dead_ltx(self):
        self.cached("ltx", alive=False)
        plugin._PIPELINE_SIGS["ltx"] = {self.LTX_SIG}

    def test_the_running_prompts_loader_keeps_the_pipeline_it_makes_again(self):
        self.dead_ltx()
        self.running(self.prompt({}))   # the omitted inputs take load()'s defaults: the same create inputs
        avail = self.stage(1 * GiB)   # deep pressure: without the loader it is released (test_fires_under_deep_pressure)
        plugin._sweep_dead_pipelines("another")   # the create path's sweep keeps it too
        self.assertIn("ltx", plugin._PIPELINE_CACHE)
        self.assertNotIn("destroy", self.events)
        self.assertFalse(avail.called)   # nothing releasable: no availability read, no release line

    def test_other_create_inputs_release_it(self):
        for inputs in ({"pinned_memory": True}, {"transformer": "ltx-r32.safetensors"},
                       {"pinned_memory": ["5", 0]}):   # another pipeline, or an input known only once its node runs
            with self.subTest(inputs=inputs):
                self.dead_ltx()
                self.running(self.prompt(inputs))
                self.stage(1 * GiB)
                self.assertNotIn("ltx", plugin._PIPELINE_CACHE)

    def test_a_queue_of_another_layout_releases_it_and_never_fails_the_create(self):
        # ComfyUI's queue item is not an API: a changed shape reads as no pending loader (the dead-only sweep)
        for item in ((0, "p"), (0, "p", "not a prompt", {}, ["9"]), (0, "p", self.prompt({}), {}, None)):
            with self.subTest(item=item):
                self.dead_ltx()
                queue = self.running(self.prompt({}))
                queue.currently_running[0] = item
                self.assertEqual(plugin._pending_loader_sigs(), set())
                plugin._sweep_dead_pipelines("another")   # the cold-create path's sweep does not raise
                self.assertNotIn("ltx", plugin._PIPELINE_CACHE)

    def test_a_loader_the_prompt_does_not_run_releases_it(self):
        self.dead_ltx()
        self.running(self.prompt({}, connected=False))   # in the prompt, but nothing it executes needs it
        self.stage(1 * GiB)
        self.assertNotIn("ltx", plugin._PIPELINE_CACHE)

    def test_it_is_released_once_the_prompt_ends_or_with_no_prompt_queue(self):
        self.dead_ltx()
        queue = self.running(self.prompt({}))
        self.stage(1 * GiB)
        self.assertIn("ltx", plugin._PIPELINE_CACHE)
        queue.currently_running.clear()   # the prompt ended without its loader taking it back
        self.stage(1 * GiB)
        self.assertNotIn("ltx", plugin._PIPELINE_CACHE)
        self.dead_ltx()
        with mock.patch.dict(sys.modules, {"server": None}):   # no serving ComfyUI: no prompt, the #738 rule
            self.stage(1 * GiB)
        self.assertNotIn("ltx", plugin._PIPELINE_CACHE)

    def test_the_binding_records_the_loaders_create_inputs_for_as_long_as_the_binding_lives(self):
        model, bare = Consumer(), Consumer()
        model._qf_loader_sig = self.LTX_SIG
        plugin._bind_pipeline_model("b", bare)   # a model no loader stamped adds nothing
        self.assertNotIn("b", plugin._PIPELINE_SIGS)
        plugin._bind_pipeline_model("k", model)
        self.assertEqual(plugin._PIPELINE_SIGS["k"], {self.LTX_SIG})
        handle = Handle(self.events, GiB)
        plugin._PIPELINE_CACHE["k"] = handle
        self.assertTrue(plugin._retire_handle("k", handle, model, keep_binding=True))   # its own release(): binding stays
        self.assertEqual(plugin._PIPELINE_SIGS["k"], {self.LTX_SIG})
        plugin._PIPELINE_CACHE["k"] = handle
        self.assertTrue(plugin._retire_handle("k", handle, model))   # its own retire, binding dropped: so are they
        self.assertNotIn("k", plugin._PIPELINE_SIGS)
        plugin._bind_pipeline_model("k", model)
        plugin._PIPELINE_CACHE["k"] = handle
        del model, bare
        gc.collect()
        self.assertTrue(plugin._retire_handle("k", handle, None))   # the sweep's retire: gone with the binding list
        self.assertNotIn("k", plugin._PIPELINE_SIGS)

    def test_the_loader_core_hands_its_raw_create_inputs_to_every_model_its_build_makes(self):
        """_run_family_load publishes its arguments (model_config before it resolves) while the family builder runs;
        family_build stamps them on its model and on every model the same build makes later (a LoRA rebuild)."""
        import comfy.supported_models as supported
        qfmp = plugin.qfmp
        krea2 = sys.modules[plugin.__name__ + ".qf_krea2_modelpatcher"]
        deps = {"get_engine": lambda *a, **k: None, "bind_pipeline_model": lambda *a: None, "read_auth": None}
        built = []

        def builder(transformer1_path, bundle_dir, pinned_memory):
            patcher = qfmp.family_build(deps, transformer1_path, {"model_arch": "krea2", "config_path": "/c"},
                                        supported.Krea2, {"image_model": "krea2", "disable_unet_model_creation": True},
                                        krea2.QFKrea2Model, "[test] krea2", pinned_memory)([])
            built.append(patcher)
            return patcher
        with mock.patch.dict(plugin._FAMILY_BUILDERS, {"krea2": builder}), \
                mock.patch.object(plugin, "_family_preset", return_value="krea2-preset"), \
                mock.patch.object(plugin, "_load_model_config", return_value=("/bundle", {"family": "krea2"})), \
                mock.patch.object(plugin, "_resolve_transformer", side_effect=lambda name: "/models/" + name):
            patcher = plugin._run_family_load("krea2", "k2.safetensors", None, True)
        self.assertIsNone(qfmp.LOADER_SIG.get())   # published only while the builder runs
        rebuilt = qfmp.rebuild_of(patcher)([{"path": "a.safetensors", "scale": 1.0}])   # the LoRA node's rebuild
        want = ("krea2", "k2.safetensors", None, True)
        self.assertEqual([p.model._qf_loader_sig for p in (patcher, rebuilt)], [want, want])

    def test_t10_get_engine_decouples_capacity_and_dead_pipelines_uses_host_weight_bytes(self):
        dead_h, _ = self.cached("dead_decoupled", alive=False, capacity=3 * GiB)
        dead_h.host_weight_bytes = 23 * GiB
        # 10 GiB free RAM >= 3 GiB headroom -> keep warm (no target + held double-counting)
        self.stage(10 * GiB)
        self.assertIn("dead_decoupled", plugin._PIPELINE_CACHE)
        # 2 GiB free RAM < 3 GiB headroom -> MUST reclaim
        self.stage(2 * GiB)
        self.assertNotIn("dead_decoupled", plugin._PIPELINE_CACHE)
        self.assertIn("destroy", self.events)

        saved_cache = dict(plugin._PIPELINE_CACHE)
        plugin._PIPELINE_CACHE.clear()
        try:
            for res_val, raise_res, want_cap in (
                (5 * GiB, False, 5 * GiB),
                (0, False, 3 * GiB),
                (0, True, 3 * GiB),
            ):
                with self.subTest(res_val=res_val, raise_res=raise_res):
                    plugin._PIPELINE_CACHE.clear()
                    fake_lib = object()

                    class _Eng:
                        def __init__(self):
                            self.xfm = object()
                            self.lib = fake_lib
                            self.capacity_bytes = 23 * GiB
                            self.host_weight_bytes = 23 * GiB

                        def resident_vram_bytes(self):
                            if raise_res:
                                raise RuntimeError("busy")
                            return res_val

                    with mock.patch.object(plugin.qfe, "_LIB", fake_lib), \
                         mock.patch.object(plugin.qfe, "library_identity", return_value=("id", 1)), \
                         mock.patch.object(plugin, "_prepare_params", return_value=object()), \
                         mock.patch.object(plugin.qfe, "estimate_vram",
                                           return_value=plugin.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 1)), \
                         mock.patch.object(plugin.qfe.QFEngineHandle, "create", return_value=_Eng()):
                        eng, _ = plugin._get_engine("/m.safetensors", {"model_arch": "minimax_h3"}, device_id=0)
                    self.assertEqual(eng.capacity_bytes, want_cap)
                    self.assertEqual(eng.host_weight_bytes, 23 * GiB)
        finally:
            plugin._PIPELINE_CACHE.clear()
            plugin._PIPELINE_CACHE.update(saved_cache)

    def test_t17_pending_loader_sigs_coerces_dirty_and_none_pinned_memory_silently(self):
        class _Cap(logging.Handler):
            def __init__(self):
                super().__init__(logging.WARNING)
                self.msgs = []

            def emit(self, record):
                self.msgs.append(record.getMessage())

        for cls_name, family, default_pm in (
            ("QuantFuncLTXLoader", "ltx2", False),
            ("QuantFuncH3Loader", "minimax-h3", False),
        ):
            for dirty in ("exact_kv_and_rows", 2, None):
                with self.subTest(cls=cls_name, dirty=dirty):
                    prompt = {
                        "1": {"class_type": cls_name,
                              "inputs": {"transformer": "m.safetensors", "pinned_memory": dirty}},
                        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
                        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}},
                    }
                    self.running(prompt)
                    cap = _Cap()
                    plugin._log.addHandler(cap)
                    try:
                        sigs = plugin._pending_loader_sigs()
                    finally:
                        plugin._log.removeHandler(cap)
                    self.assertEqual(sigs, {(family, "m.safetensors", None, default_pm)})
                    self.assertEqual(cap.msgs, [])

    def test_w1_get_engine_preserves_capacity_for_rec_mode_0(self):
        """P01+P02: rec_mode==0 never narrows capacity_bytes on partial load; rec_mode==1 stays narrowed; mutation kills."""
        cold_12p9 = int(12.9 * GiB)
        res_9p8 = int(9.8 * GiB)

        def _run_get_engine(get_engine_fn, cold_need, res_val):
            saved_cache = dict(plugin._PIPELINE_CACHE)
            plugin._PIPELINE_CACHE.clear()
            try:
                fake_lib = object()

                class _Eng:
                    def __init__(self):
                        self.xfm = object()
                        self.lib = fake_lib
                        self.capacity_bytes = int(cold_need.bytes or 0)
                        self.host_weight_bytes = int(cold_need.bytes or 0)

                    def resident_vram_bytes(self):
                        return res_val

                with mock.patch.object(plugin.qfe, "_LIB", fake_lib), \
                     mock.patch.object(plugin.qfe, "library_identity", return_value=("id", 1)), \
                     mock.patch.object(plugin, "_prepare_params", return_value=object()), \
                     mock.patch.object(plugin.qfe, "estimate_vram", return_value=cold_need), \
                     mock.patch.object(plugin.qfe.QFEngineHandle, "create", return_value=_Eng()):
                    eng, _ = get_engine_fn("/m_w1.safetensors", {"model_arch": "minimax_h3"}, device_id=0)
                return eng
            finally:
                plugin._PIPELINE_CACHE.clear()
                plugin._PIPELINE_CACHE.update(saved_cache)

        # P01a: rec_mode == 0 + actual_res < cold_bytes -> preserves full cold_bytes (12.9 GiB)
        eng0 = _run_get_engine(
            plugin._get_engine,
            plugin.qfe.ColdNeed(cold_12p9, None, 3 * GiB, 1 * GiB, 0),
            res_9p8,
        )
        self.assertEqual(eng0.capacity_bytes, cold_12p9)
        self.assertEqual(eng0.host_weight_bytes, cold_12p9)

        # P01b: rec_mode == 0 + actual_res > cold_bytes -> max(actual_res, cold_bytes)
        eng_hi = _run_get_engine(
            plugin._get_engine,
            plugin.qfe.ColdNeed(cold_12p9, None, 3 * GiB, 1 * GiB, 0),
            14 * GiB,
        )
        self.assertEqual(eng_hi.capacity_bytes, 14 * GiB)

        # P01c: rec_mode == None (legacy ColdNeed) + partial actual_res -> preserves cold_bytes
        eng_none = _run_get_engine(
            plugin._get_engine,
            plugin.qfe.ColdNeed(cold_12p9, None),
            res_9p8,
        )
        self.assertEqual(eng_none.capacity_bytes, cold_12p9)

        # P01d: rec_mode == 1 regression (matches test_t10 narrowing)
        eng1 = _run_get_engine(
            plugin._get_engine,
            plugin.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 1),
            5 * GiB,
        )
        self.assertEqual(eng1.capacity_bytes, 5 * GiB)

        # P02 mutation: restoring (0 < actual_res < cold_bytes) narrowing MUST fail the rec_mode==0 oracle
        src = textwrap.dedent(inspect.getsource(plugin._get_engine))
        old_block = (
            "        if cold_bytes > 0:\n"
            "            if rec_mode == 1 and (actual_res > 0 or min_off > 0):\n"
            "                eng.capacity_bytes = min(cold_bytes, max(actual_res, min_off))\n"
            "            else:\n"
            "                eng.capacity_bytes = max(actual_res, cold_bytes)"
        )
        self.assertIn(old_block, src)
        mut_src = src.replace(
            old_block,
            "        if cold_bytes > 0 and ((0 < actual_res < cold_bytes) or (rec_mode == 1 and (actual_res > 0 or min_off > 0))):\n"
            "            eng.capacity_bytes = min(cold_bytes, max(actual_res, min_off))",
            1,
        )
        ns = {}
        exec(compile(mut_src, "<mut_p02_get_engine>", "exec"), plugin.__dict__, ns)
        mut_eng = _run_get_engine(
            ns["_get_engine"],
            plugin.qfe.ColdNeed(cold_12p9, None, 3 * GiB, 1 * GiB, 0),
            res_9p8,
        )
        with self.assertRaises(AssertionError):
            self.assertEqual(mut_eng.capacity_bytes, cold_12p9)

    def _cached_vae(self, key, alive, capacity=10 * GiB, tag="destroy_vae"):
        vae_mod = plugin._h3_vae_mod()
        self.assertIsNotNone(vae_mod)
        events = self.events

        class _VaeHandle:
            def __init__(self):
                self.vae = object()
                self.lib = object()
                self.capacity_bytes = capacity
                self.cold_estimate = None

            def destroy(self):
                self.vae = None
                events.append(tag)

        consumer, handle = Consumer(), _VaeHandle()
        vae_cache = getattr(vae_mod, "_h3a", vae_mod)
        vae_cache._VAE_CACHE[key] = handle
        vae_cache._VAE_CONSUMERS[key] = [weakref.ref(consumer)]
        if not alive:
            del consumer
            gc.collect()
            consumer = None
        return handle, consumer

    def test_w4_free_memory_sweeps_orphan_dit_and_vae_respects_pending(self):
        """P07+P08: free_memory sweeps orphan DiT+VAE before orig_free_memory under CUDA pressure; respects ample/#748; mutations kill."""
        vae_mod = plugin._h3_vae_mod()
        self.assertIsNotNone(vae_mod)
        vae_cache = getattr(vae_mod, "_h3a", vae_mod)
        self.assertTrue(getattr(cmodel.free_memory, "_qf_vram_lifecycle_hook", False))
        self.assertTrue(getattr(cmodel.unload_all_models, "_qf_vram_lifecycle_hook", False))
        self.assertTrue(getattr(cmodel.soft_empty_cache, "_qf_vram_lifecycle_hook", False))
        # Idempotency check
        before_fn = cmodel.free_memory
        plugin._install_vram_lifecycle_hooks()
        self.assertIs(cmodel.free_memory, before_fn)

        saved_free = cmodel.free_memory
        cuda0 = torch.device("cuda", 0)
        cpu = torch.device("cpu")

        def _fake_orig_free(mem_req, dev, *a, **kw):
            self.events.append("orig_free")
            return ["orig_ok"]

        try:
            cmodel.free_memory = _fake_orig_free
            plugin._install_vram_lifecycle_hooks()

            # (1) Under CUDA VRAM pressure: destroys dead DiT then dead VAE strictly BEFORE orig_free_memory
            self.events.clear()
            dit_h = Handle(self.events, 6 * GiB)
            dit_h.destroy = lambda: self.events.append("destroy_dit")
            c_dit = Consumer()
            plugin._PIPELINE_CACHE["orphan_dit"] = dit_h
            plugin._PIPELINE_MODELS["orphan_dit"] = [weakref.ref(c_dit)]
            del c_dit
            gc.collect()
            self._cached_vae("orphan_vae", alive=False, capacity=2 * GiB)

            with mock.patch.object(cmodel, "get_free_memory", return_value=2 * GiB):
                res = cmodel.free_memory(10 * GiB, cuda0)
            self.assertEqual(res, ["orig_ok"])
            self.assertEqual(self.events, ["destroy_dit", "destroy_vae", "orig_free"])
            self.assertEqual(plugin._PIPELINE_CACHE, {})
            self.assertEqual(vae_cache._VAE_CACHE, {})

            # (2) Negative: ample VRAM -> 0 destroys, both handles retained
            self.events.clear()
            self.cached("ample_dit", alive=False, capacity=6 * GiB)
            self._cached_vae("ample_vae", alive=False, capacity=2 * GiB)
            with mock.patch.object(cmodel, "get_free_memory", return_value=12 * GiB):
                cmodel.free_memory(10 * GiB, cuda0)
            self.assertEqual(self.events, ["orig_free"])
            self.assertIn("ample_dit", plugin._PIPELINE_CACHE)
            self.assertIn("ample_vae", vae_cache._VAE_CACHE)

            # (3) Negative: CPU device -> 0 destroys
            self.events.clear()
            with mock.patch.object(cmodel, "get_free_memory", return_value=0):
                cmodel.free_memory(10 * GiB, cpu)
            self.assertEqual(self.events, ["orig_free"])
            self.assertIn("ample_dit", plugin._PIPELINE_CACHE)
            self.assertIn("ample_vae", vae_cache._VAE_CACHE)

            # (4) Negative: #748 pending loader sig -> DiT protected, unprotected VAE still swept
            plugin._PIPELINE_CACHE.clear()
            plugin._PIPELINE_MODELS.clear()
            plugin._PIPELINE_SIGS.clear()
            vae_cache._VAE_CACHE.clear()
            vae_cache._VAE_CONSUMERS.clear()
            self.events.clear()
            self.dead_ltx()
            self._cached_vae("orphan_vae_2", alive=False, capacity=2 * GiB)
            self.running(self.prompt({}))
            with mock.patch.object(cmodel, "get_free_memory", return_value=1 * GiB):
                cmodel.free_memory(10 * GiB, cuda0)
            self.assertIn("ltx", plugin._PIPELINE_CACHE)
            self.assertNotIn("orphan_vae_2", vae_cache._VAE_CACHE)
            self.assertEqual(self.events, ["destroy_vae", "orig_free"])

            # (5) Fault isolation: pipeline sweep failure does not skip VAE sweep or break orig_free_memory
            self.events.clear()
            self._cached_vae("orphan_vae_fault", alive=False, capacity=2 * GiB)
            with mock.patch.object(plugin, "_sweep_dead_pipelines", side_effect=RuntimeError("boom")), \
                 mock.patch.object(cmodel, "get_free_memory", return_value=1 * GiB):
                res_f = cmodel.free_memory(10 * GiB, cuda0)
            self.assertEqual(res_f, ["orig_ok"])
            self.assertEqual(self.events, ["destroy_vae", "orig_free"])

            # (6) P08 mutations: (a) sweeping AFTER orig_free_memory; (b) omitting VAE sweep
            inst_src = textwrap.dedent(inspect.getsource(plugin._install_vram_lifecycle_hooks))

            def _run_pressure_oracle():
                plugin._PIPELINE_CACHE.clear()
                plugin._PIPELINE_MODELS.clear()
                plugin._PIPELINE_SIGS.clear()
                vae_cache._VAE_CACHE.clear()
                vae_cache._VAE_CONSUMERS.clear()
                self.events.clear()
                dh = Handle(self.events, 6 * GiB)
                dh.destroy = lambda: self.events.append("destroy_dit")
                cd = Consumer()
                plugin._PIPELINE_CACHE["m_dit"] = dh
                plugin._PIPELINE_MODELS["m_dit"] = [weakref.ref(cd)]
                del cd
                gc.collect()
                self._cached_vae("m_vae", alive=False, capacity=2 * GiB)
                with mock.patch.object(cmodel, "get_free_memory", return_value=1 * GiB):
                    cmodel.free_memory(10 * GiB, cuda0)
                self.assertEqual(self.events, ["destroy_dit", "destroy_vae", "orig_free"])
                self.assertEqual(vae_cache._VAE_CACHE, {})

            # Mutation P08a: move orig_free_memory BEFORE sweep
            mut_a = inst_src.replace(
                "        def free_memory(memory_required, device, *args, **kwargs):\n",
                "        def free_memory(memory_required, device, *args, **kwargs):\n"
                "            _early_res = orig_free_memory(memory_required, device, *args, **kwargs)\n",
                1,
            ).replace(
                "            return orig_free_memory(memory_required, device, *args, **kwargs)",
                "            return _early_res",
                1,
            )
            self.assertNotEqual(mut_a, inst_src)
            ns_a = {}
            exec(compile(mut_a, "<mut_p08a>", "exec"), plugin.__dict__, ns_a)
            cmodel.free_memory = _fake_orig_free
            ns_a["_install_vram_lifecycle_hooks"]()
            with self.assertRaises(AssertionError):
                _run_pressure_oracle()

            # Mutation P08b: drop _sweep_dead_vae_safe in Hook A
            target_vae_call = "_sweep_dead_vae_safe(None)"
            self.assertIn(target_vae_call, inst_src)
            mut_b = inst_src.replace(target_vae_call, "pass", 1)
            ns_b = {}
            exec(compile(mut_b, "<mut_p08b>", "exec"), plugin.__dict__, ns_b)
            cmodel.free_memory = _fake_orig_free
            ns_b["_install_vram_lifecycle_hooks"]()
            with self.assertRaises(AssertionError):
                _run_pressure_oracle()
        finally:
            cmodel.free_memory = saved_free

    def test_w4_extra_ram_release_sweeps_dead_vae(self):
        """P11: extra_ram_release counts & sweeps dead _VAE_CACHE under RAM pressure, keeps when ample; mutation kills."""
        vae_mod = plugin._h3_vae_mod()
        self.assertIsNotNone(vae_mod)
        vae_cache = getattr(vae_mod, "_h3a", vae_mod)

        # (1) Positive: only _VAE_CACHE holds dead handle (10 GiB); 12 GiB >= 3 keeps warm, 2 GiB < 3 sweeps
        self._cached_vae("dead_vae", alive=False, capacity=10 * GiB)
        self.assertEqual(vae_mod._dead_vae_handles_bytes(), (1, 10 * GiB))
        self.stage(12 * GiB)
        self.assertIn("dead_vae", vae_cache._VAE_CACHE)
        self.stage(2 * GiB)
        self.assertNotIn("dead_vae", vae_cache._VAE_CACHE)
        self.assertEqual(self.events, [("comfy", 3 * GiB), ("comfy", 3 * GiB), "destroy_vae"])

        # (2) Negative: ample RAM (13 GiB >= 3 + 10 GiB) -> _VAE_CACHE preserved for warm reuse
        self.events.clear()
        self._cached_vae("ample_vae", alive=False, capacity=10 * GiB)
        self.stage(13 * GiB)
        self.assertIn("ample_vae", vae_cache._VAE_CACHE)
        self.assertEqual(self.events, [("comfy", 3 * GiB)])

        # (3) Negative: live VAE consumer under deep pressure -> untouched, no availability query
        vae_cache._VAE_CACHE.clear()
        vae_cache._VAE_CONSUMERS.clear()
        self.events.clear()
        _, keep_vae = self._cached_vae("live_vae", alive=True, capacity=10 * GiB)
        avail = self.stage(1 * GiB)
        self.assertIn("live_vae", vae_cache._VAE_CACHE)
        self.assertFalse(avail.called)
        del keep_vae

        # (4) Mutation: removing VAE stats/sweep from _install_host_ram_release MUST fail positive oracle
        hr_src = textwrap.dedent(inspect.getsource(plugin._install_host_ram_release))
        self.assertIn("_dead_vae_stats_safe()", hr_src)
        mut_hr = hr_src.replace("_dead_vae_stats_safe()", "(0, 0)", 1)
        ns_hr = {}
        exec(compile(mut_hr, "<mut_p11_hr>", "exec"), plugin.__dict__, ns_hr)
        saved_hr = cmm.extra_ram_release
        try:
            cmm.extra_ram_release = getattr(saved_hr, "_qf_orig", saved_hr)
            ns_hr["_install_host_ram_release"]()
            vae_cache._VAE_CACHE.clear()
            vae_cache._VAE_CONSUMERS.clear()
            self.events.clear()
            self._cached_vae("mut_dead_vae", alive=False, capacity=10 * GiB)
            self.stage(2 * GiB)
            with self.assertRaises(AssertionError):
                self.assertNotIn("mut_dead_vae", vae_cache._VAE_CACHE)
        finally:
            cmm.extra_ram_release = saved_hr

    def test_w5_unload_all_models_pre_cleanup_and_bounded_indexerror_retry(self):
        """Pre-unload cleanup_models() and bounded IndexError retry (max 2 retries) without infinite loop."""
        saved_unload = cmodel.unload_all_models
        saved_cleanup = getattr(cmodel, "cleanup_models", None)
        had_cleanup = hasattr(cmodel, "cleanup_models")
        saved_loaded = list(getattr(cmodel, "current_loaded_models", []))
        try:
            # (1) Positive: cleanup_models runs before orig_unload_all_models; transient weakref pop IndexError retries and succeeds
            events = []
            calls = [0]

            def _cleanup():
                events.append("cleanup")

            def _transient_index_err(*a, **kw):
                calls[0] += 1
                events.append(("orig", calls[0]))
                if calls[0] == 1:
                    raise IndexError("list index out of range")
                return "ok_retried"

            cmodel.cleanup_models = _cleanup
            cmodel.current_loaded_models = [object()]
            cmodel.unload_all_models = _transient_index_err
            plugin._install_vram_lifecycle_hooks()
            self.assertEqual(cmodel.unload_all_models(), "ok_retried")
            self.assertEqual(events, ["cleanup", ("orig", 1), "cleanup", ("orig", 2)])

            # (2) Positive: pre-unload cleanup_models exception is swallowed; succeeds on 3rd call (2nd retry)
            events.clear()
            calls[0] = 0

            def _flaky_cleanup():
                events.append("cleanup_err")
                raise RuntimeError("cleanup boom")

            def _succeed_on_third(*a, **kw):
                calls[0] += 1
                events.append(("orig", calls[0]))
                if calls[0] < 3:
                    raise IndexError("list index out of range")
                return "ok_third"

            cmodel.cleanup_models = _flaky_cleanup
            cmodel.current_loaded_models = [object()]
            cmodel.unload_all_models = _succeed_on_third
            plugin._install_vram_lifecycle_hooks()
            self.assertEqual(cmodel.unload_all_models(), "ok_third")
            self.assertEqual(calls[0], 3)

            # (3) Negative: persistent IndexError fails closed after exactly 3 calls (1 + 2 retries)
            calls[0] = 0
            events.clear()

            def _always_index_err(*a, **kw):
                calls[0] += 1
                raise IndexError("persistent pop race")

            cmodel.cleanup_models = _cleanup
            cmodel.current_loaded_models = [object()]
            cmodel.unload_all_models = _always_index_err
            plugin._install_vram_lifecycle_hooks()
            with self.assertRaisesRegex(IndexError, "persistent pop race"):
                cmodel.unload_all_models()
            self.assertEqual(calls[0], 3)
            self.assertEqual(events, ["cleanup", "cleanup", "cleanup"])

            # (4) Negative: empty current_loaded_models does NOT retry IndexError
            calls[0] = 0
            cmodel.current_loaded_models = []
            cmodel.unload_all_models = _always_index_err
            plugin._install_vram_lifecycle_hooks()
            with self.assertRaises(IndexError):
                cmodel.unload_all_models()
            self.assertEqual(calls[0], 1)

            # (5) Negative: non-IndexError propagates immediately with 0 retries
            calls[0] = 0

            def _boom(*a, **kw):
                calls[0] += 1
                raise RuntimeError("non-index failure")

            cmodel.current_loaded_models = [object()]
            cmodel.unload_all_models = _boom
            plugin._install_vram_lifecycle_hooks()
            with self.assertRaisesRegex(RuntimeError, "non-index failure"):
                cmodel.unload_all_models()
            self.assertEqual(calls[0], 1)

            # (6) Positive: missing cleanup_models attribute still retries transient IndexError safely
            calls[0] = 0
            if hasattr(cmodel, "cleanup_models"):
                delattr(cmodel, "cleanup_models")
            cmodel.current_loaded_models = [object()]
            cmodel.unload_all_models = _transient_index_err
            plugin._install_vram_lifecycle_hooks()
            self.assertEqual(cmodel.unload_all_models(), "ok_retried")
            self.assertEqual(calls[0], 2)
        finally:
            cmodel.unload_all_models = saved_unload
            if had_cleanup:
                cmodel.cleanup_models = saved_cleanup
            elif hasattr(cmodel, "cleanup_models"):
                delattr(cmodel, "cleanup_models")
            cmodel.current_loaded_models = saved_loaded

    def test_w6_drop_stale_loaded_models_and_unload_full_safety(self):
        """Drop non-callable real_model zombies across cleanup/free_memory/load_models_gpu and _unload_loaded_model_full."""
        saved_unload = cmodel.unload_all_models
        saved_free = cmodel.free_memory
        saved_load_gpu = cmodel.load_models_gpu
        saved_cleanup = getattr(cmodel, "cleanup_models", None)
        had_cleanup = hasattr(cmodel, "cleanup_models")
        saved_cleanup_gc = getattr(cmodel, "cleanup_models_gc", None)
        had_cleanup_gc = hasattr(cmodel, "cleanup_models_gc")
        saved_loaded = list(getattr(cmodel, "current_loaded_models", []))
        cuda0 = torch.device("cuda", 0)
        handle_mod = sys.modules[f"{plugin.__name__}.qf_internal.runtime_policy.handle"]

        class _FakeLoadedModel:
            def __init__(self, target, model_obj=None, unload_behavior=None, loaded_sz=None):
                self.real_model = weakref.ref(target) if target is not None else None
                self.model = model_obj if model_obj is not None else types.SimpleNamespace(
                    loaded_size=(lambda: loaded_sz) if loaded_sz is not None else (lambda: 1),
                )
                self._unload_behavior = unload_behavior

            def is_dead(self):
                return self.real_model() is not None and self.model is None

            def model_unload(self):
                if self._unload_behavior is not None:
                    return self._unload_behavior(self)
                self.real_model = None
                return True

        def _real_cleanup_models():
            to_delete = []
            for i, cur in enumerate(cmodel.current_loaded_models):
                if hasattr(cur, "real_model") and cur.real_model() is None:
                    to_delete.insert(0, i)
            for i in to_delete:
                cmodel.current_loaded_models.pop(i)

        def _real_cleanup_models_gc():
            for cur in cmodel.current_loaded_models:
                if hasattr(cur, "is_dead") and cur.is_dead():
                    pass

        try:
            cmodel.cleanup_models = _real_cleanup_models
            cmodel.cleanup_models_gc = _real_cleanup_models_gc

            # (1a) Positive: exact real-silicon crash replay (IndexError after real_model=None -> retry drops zombie)
            target_z = Consumer()
            target_l = Consumer()
            zombie_lm = _FakeLoadedModel(target_z)
            live_lm = _FakeLoadedModel(target_l)
            minimal_obj = object()
            unloaded_live = []
            calls = [0]

            def _sim_unload_crash_then_ok(*a, **kw):
                calls[0] += 1
                if calls[0] == 1:
                    zombie_lm.real_model = None
                    raise IndexError("list index out of range")
                cmodel.cleanup_models_gc()
                if live_lm in cmodel.current_loaded_models:
                    live_lm.model_unload()
                    cmodel.current_loaded_models.remove(live_lm)
                    unloaded_live.append(live_lm)
                return "ok_after_drop"

            cmodel.current_loaded_models = [zombie_lm, live_lm, minimal_obj]
            cmodel.unload_all_models = _sim_unload_crash_then_ok
            cmodel.free_memory = saved_free
            cmodel.load_models_gpu = saved_load_gpu
            plugin._install_vram_lifecycle_hooks()
            with self.assertLogs(plugin._log.name, level="WARNING") as cm_1a:
                self.assertEqual(cmodel.unload_all_models(), "ok_after_drop")
            self.assertEqual(calls[0], 2)
            self.assertEqual(unloaded_live, [live_lm])
            self.assertEqual(cmodel.current_loaded_models, [minimal_obj])
            self.assertTrue(any("dropped 1 zombie" in msg for msg in cm_1a.output), cm_1a.output)

            # (1b) Positive: single-zombie list becomes empty after retry drop and succeeds
            target_only = Consumer()
            zombie_only = _FakeLoadedModel(target_only)
            calls[0] = 0

            def _sim_single_zombie(*a, **kw):
                calls[0] += 1
                if calls[0] == 1:
                    zombie_only.real_model = None
                    raise IndexError("pop race")
                cmodel.cleanup_models_gc()
                return "ok_empty"

            cmodel.current_loaded_models = [zombie_only]
            cmodel.unload_all_models = _sim_single_zombie
            plugin._install_vram_lifecycle_hooks()
            self.assertEqual(cmodel.unload_all_models(), "ok_empty")
            self.assertEqual(cmodel.current_loaded_models, [])
            self.assertEqual(calls[0], 2)

            # (2a) Positive: pre-existing zombies dropped before free_memory() (normal route); live, minimal, dead weakref preserved
            target_a, target_b, target_dead = Consumer(), Consumer(), Consumer()
            live_a = _FakeLoadedModel(target_a)
            live_b = _FakeLoadedModel(target_b)
            dead_wr_lm = _FakeLoadedModel(target_dead)
            del target_dead
            gc.collect()
            self.assertIsNone(dead_wr_lm.real_model())
            zombie_none = _FakeLoadedModel(None)
            zombie_bad = _FakeLoadedModel(None)
            zombie_bad.real_model = 123
            minimal_2 = object()
            seen_at_orig_free = []

            def _sim_orig_free(mem_req, dev, *a, **kw):
                seen_at_orig_free.extend(cmodel.current_loaded_models)
                cmodel.cleanup_models_gc()
                cmodel.cleanup_models()
                return ["freed"]

            cmodel.current_loaded_models = [live_a, zombie_none, minimal_2, zombie_bad, dead_wr_lm, live_b]
            cmodel.free_memory = _sim_orig_free
            plugin._install_vram_lifecycle_hooks()
            with mock.patch.object(cmodel, "get_free_memory", return_value=24 * GiB), \
                 self.assertLogs(plugin._log.name, level="WARNING") as cm_2a:
                self.assertEqual(cmodel.free_memory(1 * GiB, cuda0), ["freed"])
            self.assertEqual(seen_at_orig_free, [live_a, minimal_2, dead_wr_lm, live_b])
            self.assertEqual(cmodel.current_loaded_models, [live_a, minimal_2, live_b])
            self.assertTrue(any("dropped 2 zombie" in msg for msg in cm_2a.output), cm_2a.output)

            # (2b) Positive: pre-existing zombie dropped on free_memory() in_unload_all_models() direct check
            seen_direct = []

            def _sim_orig_free_direct(mem_req, dev, *a, **kw):
                seen_direct.extend(cmodel.current_loaded_models)
                cmodel.cleanup_models_gc()
                return ["freed_direct"]

            cmodel.current_loaded_models = [live_a, _FakeLoadedModel(None), minimal_2]
            cmodel.free_memory = _sim_orig_free_direct
            plugin._install_vram_lifecycle_hooks()
            tok = plugin.qfe._enter_unload_all_models()
            try:
                self.assertEqual(cmodel.free_memory(1e30, cuda0), ["freed_direct"])
            finally:
                plugin.qfe._exit_unload_all_models(tok)
            self.assertEqual(seen_direct, [live_a, minimal_2])
            self.assertEqual(cmodel.current_loaded_models, [live_a, minimal_2])

            # (2c) Positive: pre-existing zombie dropped before load_models_gpu()
            seen_load = []

            def _sim_orig_load_gpu(models, *a, **kw):
                seen_load.extend(cmodel.current_loaded_models)
                cmodel.cleanup_models_gc()
                return "loaded_ok"

            cmodel.current_loaded_models = [_FakeLoadedModel(None), live_a, minimal_2]
            cmodel.load_models_gpu = _sim_orig_load_gpu
            plugin._install_vram_lifecycle_hooks()
            self.assertEqual(cmodel.load_models_gpu([]), "loaded_ok")
            self.assertEqual(seen_load, [live_a, minimal_2])

            # (2d) Edge: non-list current_loaded_models is safely ignored
            fake_mm_none = types.SimpleNamespace(current_loaded_models=None)
            fake_mm_tuple = types.SimpleNamespace(current_loaded_models=(_FakeLoadedModel(None),))
            self.assertEqual(plugin._drop_stale_loaded_models(fake_mm_none, "edge"), 0)
            self.assertEqual(plugin._drop_stale_loaded_models(fake_mm_tuple, "edge"), 0)

            # (3) Negative: unrelated TypeError propagates without being swallowed or retried
            calls[0] = 0

            def _caller_type_error(*a, **kw):
                calls[0] += 1
                raise TypeError("caller bug")

            cmodel.current_loaded_models = [live_a]
            cmodel.unload_all_models = _caller_type_error
            cmodel.free_memory = _caller_type_error
            plugin._install_vram_lifecycle_hooks()
            with self.assertRaisesRegex(TypeError, "caller bug"):
                cmodel.unload_all_models()
            self.assertEqual(calls[0], 1)
            calls[0] = 0
            with mock.patch.object(cmodel, "get_free_memory", return_value=24 * GiB), \
                 self.assertRaisesRegex(TypeError, "caller bug"):
                cmodel.free_memory(1 * GiB, cuda0)
            self.assertEqual(calls[0], 1)

            # (4) _unload_loaded_model_full cases
            def _raise_after_clear(lm):
                lm.real_model = None
                raise RuntimeError("mid-unload boom")

            def _false_after_clear(lm):
                lm.real_model = None
                return False

            def _raise_while_live(lm):
                raise RuntimeError("early boom")

            lm_3a = _FakeLoadedModel(target_a, unload_behavior=_raise_after_clear)
            list_3a = [lm_3a, live_b]
            self.assertFalse(handle_mod._unload_loaded_model_full(lm_3a, list_3a))
            self.assertEqual(list_3a, [live_b])

            lm_3b = _FakeLoadedModel(target_a, unload_behavior=_false_after_clear, loaded_sz=100)
            list_3b = [lm_3b, live_b]
            self.assertFalse(handle_mod._unload_loaded_model_full(lm_3b, list_3b))
            self.assertEqual(list_3b, [live_b])

            lm_3c = _FakeLoadedModel(target_a, unload_behavior=_raise_while_live)
            list_3c = [lm_3c, live_b]
            self.assertFalse(handle_mod._unload_loaded_model_full(lm_3c, list_3c))
            self.assertEqual(list_3c, [lm_3c, live_b])

            lm_3d = types.SimpleNamespace(model_unload=lambda: (_ for _ in ()).throw(RuntimeError("no real_model")))
            list_3d = [lm_3d]
            self.assertFalse(handle_mod._unload_loaded_model_full(lm_3d, list_3d))
            self.assertEqual(list_3d, [lm_3d])

            lm_3e = _FakeLoadedModel(target_a)
            list_3e = [lm_3e]
            self.assertTrue(handle_mod._unload_loaded_model_full(lm_3e, list_3e))
            self.assertEqual(list_3e, [])

            lm_3f = _FakeLoadedModel(target_a, unload_behavior=_false_after_clear, loaded_sz=0)
            list_3f = [lm_3f]
            self.assertTrue(handle_mod._unload_loaded_model_full(lm_3f, list_3f))
            self.assertEqual(list_3f, [])

            # (5) Live mutation arms: each missing stale-entry drop guard MUST fail RED
            hooks_src = textwrap.dedent(inspect.getsource(plugin._install_vram_lifecycle_hooks))
            hooks_globals = plugin._install_vram_lifecycle_hooks.__globals__

            # M1: drop stale-entry guard in _cleanup_models_safe -> unload_all_models retry crashes with TypeError
            t_m1 = "                def _cleanup_models_safe(label):\n                    _drop_stale_loaded_models(mm, label)"
            self.assertIn(t_m1, hooks_src)
            mut_m1 = hooks_src.replace(t_m1, "                def _cleanup_models_safe(label):", 1)
            ns_m1 = {}
            exec(compile(mut_m1, "<mut_w6_m1>", "exec"), hooks_globals, ns_m1)
            calls[0] = 0
            z_m1 = _FakeLoadedModel(target_a)
            cmodel.current_loaded_models = [z_m1]
            cmodel.unload_all_models = lambda *a, **kw: _sim_m1()

            def _sim_m1():
                calls[0] += 1
                if calls[0] == 1:
                    z_m1.real_model = None
                    raise IndexError("race")
                cmodel.cleanup_models_gc()
                return "ok"

            ns_m1["_install_vram_lifecycle_hooks"]()
            with self.assertRaises(TypeError):
                cmodel.unload_all_models()

            # M2: remove stale-entry guard on free_memory direct check -> crashes with TypeError
            t_m2 = '            if qfe.in_unload_all_models():\n                _drop_stale_loaded_models(mm, "free_memory")'
            self.assertIn(t_m2, hooks_src)
            mut_m2 = hooks_src.replace(t_m2, "            if qfe.in_unload_all_models():", 1)
            ns_m2 = {}
            exec(compile(mut_m2, "<mut_w6_m2>", "exec"), hooks_globals, ns_m2)
            cmodel.current_loaded_models = [_FakeLoadedModel(None)]
            cmodel.free_memory = _sim_orig_free_direct
            ns_m2["_install_vram_lifecycle_hooks"]()
            tok2 = plugin.qfe._enter_unload_all_models()
            try:
                with self.assertRaises(TypeError):
                    cmodel.free_memory(1e30, cuda0)
            finally:
                plugin.qfe._exit_unload_all_models(tok2)

            # M3: remove stale-entry guard on normal free_memory branch -> crashes with TypeError
            t_m3 = '            try:\n                _drop_stale_loaded_models(mm, "free_memory")'
            self.assertIn(t_m3, hooks_src)
            mut_m3 = hooks_src.replace(t_m3, "            try:", 1)
            ns_m3 = {}
            exec(compile(mut_m3, "<mut_w6_m3>", "exec"), hooks_globals, ns_m3)
            cmodel.current_loaded_models = [_FakeLoadedModel(None)]
            cmodel.free_memory = _sim_orig_free
            ns_m3["_install_vram_lifecycle_hooks"]()
            with mock.patch.object(cmodel, "get_free_memory", return_value=24 * GiB), \
                 self.assertRaises(TypeError):
                cmodel.free_memory(1 * GiB, cuda0)

            # M4: remove stale-entry guard in load_models_gpu -> crashes with TypeError
            t_m4 = '                    _drop_stale_loaded_models(mm, "load_models_gpu")'
            self.assertIn(t_m4, hooks_src)
            mut_m4 = hooks_src.replace(t_m4, "                    pass", 1)
            ns_m4 = {}
            exec(compile(mut_m4, "<mut_w6_m4>", "exec"), hooks_globals, ns_m4)
            cmodel.current_loaded_models = [_FakeLoadedModel(None)]
            cmodel.load_models_gpu = _sim_orig_load_gpu
            ns_m4["_install_vram_lifecycle_hooks"]()
            with self.assertRaises(TypeError):
                cmodel.load_models_gpu([])

            # M5: drop _pop_if_zombie() in except branch of _unload_loaded_model_full -> zombie leaks
            uf_src = textwrap.dedent(inspect.getsource(handle_mod._unload_loaded_model_full))
            t_m5 = "    except Exception:  # noqa: BLE001\n        _pop_if_zombie()\n        return False"
            self.assertIn(t_m5, uf_src)
            mut_m5 = uf_src.replace(t_m5, "    except Exception:  # noqa: BLE001\n        return False", 1)
            ns_m5 = {}
            exec(compile(mut_m5, "<mut_w6_m5>", "exec"), handle_mod.__dict__, ns_m5)
            lm_m5 = _FakeLoadedModel(target_a, unload_behavior=_raise_after_clear)
            list_m5 = [lm_m5]
            self.assertFalse(ns_m5["_unload_loaded_model_full"](lm_m5, list_m5))
            with self.assertRaises(AssertionError):
                self.assertEqual(list_m5, [])
        finally:
            cmodel.unload_all_models = saved_unload
            cmodel.free_memory = saved_free
            cmodel.load_models_gpu = saved_load_gpu
            if had_cleanup:
                cmodel.cleanup_models = saved_cleanup
            elif hasattr(cmodel, "cleanup_models"):
                delattr(cmodel, "cleanup_models")
            if had_cleanup_gc:
                cmodel.cleanup_models_gc = saved_cleanup_gc
            elif hasattr(cmodel, "cleanup_models_gc"):
                delattr(cmodel, "cleanup_models_gc")
            cmodel.current_loaded_models = saved_loaded


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result   # sys.argv carries comfy's --cpu
    print(f"HOST_RAM_RELEASE: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
