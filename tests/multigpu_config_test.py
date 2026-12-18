#!/usr/bin/env python3
"""Unit, contract, hygiene, and mutation tests for QuantFuncMultiGPUConfig (qf_multigpu.py).

Pure CPU, zero ComfyUI/Torch runtime dependency required.
Runnable both directly (`python3 tests/multigpu_config_test.py`) and via pytest
(`pytest tests/multigpu_config_test.py`).
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
import traceback

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
MODULE_PATH = PLUGIN_ROOT / "qf_multigpu.py"

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _banned_terms as bt  # noqa: E402
import qf_multigpu as qmg  # noqa: E402


def _assert_raises(exc_type, fn, *args, match=None, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        if match is not None and match not in str(exc):
            raise AssertionError(
                f"Expected {exc_type.__name__} matching {match!r}, got {str(exc)!r}"
            ) from exc
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} to be raised by {fn}")


def test_node_surface_and_metadata():
    cls = qmg.QuantFuncMultiGPUConfig
    assert cls.RETURN_TYPES == ("QF_PARALLEL_CONFIG",)
    assert cls.RETURN_NAMES == ("parallel_config",)
    assert cls.FUNCTION == "build_config"
    assert cls.CATEGORY == "QuantFunc/Acceleration"
    assert isinstance(cls.DESCRIPTION, str) and len(cls.DESCRIPTION) > 0
    assert isinstance(cls.OUTPUT_TOOLTIPS, tuple) and len(cls.OUTPUT_TOOLTIPS) == 1

    spec = cls.INPUT_TYPES()
    req = spec["required"]
    opt = spec["optional"]

    assert list(req.keys()) == ["devices", "strategy", "vae_strategy"]
    assert req["devices"][0] == "STRING"
    assert req["devices"][1]["default"] == "auto"
    assert req["strategy"][0] == ["auto", "ulysses_sp", "stage_split", "cfg_parallel", "hybrid_cfg_sp"]
    assert req["strategy"][1]["default"] == "auto"
    assert req["vae_strategy"][0] == ["auto", "vae_spatial_tile", "vae_temporal", "vae_batch", "single"]
    assert req["vae_strategy"][1]["default"] == "auto"

    assert list(opt.keys()) == [
        "transport",
        "wire_dtype",
        "balance_mode",
        "timeout_ms",
        "vram_weights",
        "prefix_guard",
    ]
    assert opt["transport"][0] == ["auto", "p2p", "host_staging", "nccl"]
    assert opt["wire_dtype"][0] == ["auto", "native", "int8_g64"]
    assert opt["balance_mode"][0] == ["auto", "static", "dynamic_ema"]
    assert opt["timeout_ms"][0] == "INT"
    assert opt["timeout_ms"][1]["default"] == 120000
    assert opt["timeout_ms"][1]["min"] == 1000
    assert opt["timeout_ms"][1]["max"] == 86400000
    assert opt["vram_weights"][0] == "STRING"
    assert opt["vram_weights"][1]["default"] == ""
    assert opt["prefix_guard"][0] == "BOOLEAN"
    assert opt["prefix_guard"][1]["default"] is True

    # Boolean switch sits last in optional inputs (value inputs first, switches last).
    opt_types = [v[0] for v in opt.values()]
    assert opt_types[-1] == "BOOLEAN"
    assert all(t != "BOOLEAN" for t in opt_types[:-1])


@contextmanager
def _stub_gpu_probe(*, count: int | None, sm=89):
    orig_count = qmg._default_device_count
    orig_sm = qmg._default_device_sm
    try:
        qmg._default_device_count = lambda: count
        if callable(sm):
            qmg._default_device_sm = sm
        else:
            qmg._default_device_sm = lambda _d: sm
        yield
    finally:
        qmg._default_device_count = orig_count
        qmg._default_device_sm = orig_sm


def test_single_gpu_passthrough_normalization():
    node = qmg.QuantFuncMultiGPUConfig()

    with _stub_gpu_probe(count=1, sm=89):
        for raw_dev in ("", "0", "[0]", "auto"):
            (cfg,) = node.build_config(devices=raw_dev)
            payload = qmg.build_engine_parallel_payload(cfg, role="transformer")
            assert payload is None, f"single-GPU {raw_dev!r} must omit engine parallel payload"

            base = {"model_arch": "auto", "attention_backend": "auto"}
            base_snapshot = dict(base)
            prim, merged = qmg.inject_parallel_into_create_config(
                base,
                cfg,
                role="transformer",
                engine_version=(0, 0, 27),
            )
            assert prim == 0
            assert "parallel" not in merged
            assert base == base_snapshot

    # Empty string still yields single-GPU passthrough even on a multi-GPU host
    with _stub_gpu_probe(count=2, sm=lambda d: {0: 89, 1: 86}[int(d)]):
        (cfg_empty,) = node.build_config(devices="")
        assert cfg_empty["devices"] == []
        assert qmg.build_engine_parallel_payload(cfg_empty) is None

    # Non-zero single GPU keeps primary_device=1 without injecting "parallel"
    with _stub_gpu_probe(count=0, sm=None):
        (cfg_gpu1,) = node.build_config(devices="1")
        assert cfg_gpu1["devices"] == [1]
        assert cfg_gpu1["primary_device"] == 1
        assert qmg.build_engine_parallel_payload(cfg_gpu1) is None
        prim1, merged1 = qmg.inject_parallel_into_create_config(
            {"model_arch": "auto"},
            cfg_gpu1,
            engine_version=(0, 0, 27),
        )
        assert prim1 == 1
        assert "parallel" not in merged1


def test_parse_devices_valid_and_auto_bounds():
    assert qmg.parse_devices("", device_count_probe=lambda: 2) == ([], False)
    assert qmg.parse_devices("0,1", device_count_probe=lambda: 0) == ([0, 1], False)
    assert qmg.parse_devices(" 1 , 2 ", device_count_probe=lambda: 4) == ([1, 2], False)
    assert qmg.parse_devices("[0, 1, 2, 3]", device_count_probe=lambda: 4) == ([0, 1, 2, 3], False)
    assert qmg.parse_devices("0,1,2,3,4,5,6,7", device_count_probe=lambda: 0) == (
        [0, 1, 2, 3, 4, 5, 6, 7],
        False,
    )

    # Auto probing: 0 or 1 GPU -> empty passthrough; >=2 GPUs -> range capped at 8
    assert qmg.parse_devices("auto", device_count_probe=lambda: 0) == ([], True)
    assert qmg.parse_devices("AUTO", device_count_probe=lambda: 1) == ([], True)
    assert qmg.parse_devices(None, device_count_probe=lambda: None) == ([], True)
    assert qmg.parse_devices("auto", device_count_probe=lambda: 2) == ([0, 1], True)
    assert qmg.parse_devices("auto", device_count_probe=lambda: 4) == ([0, 1, 2, 3], True)
    assert qmg.parse_devices("auto", device_count_probe=lambda: 10) == (
        [0, 1, 2, 3, 4, 5, 6, 7],
        True,
    )

    # Explicit devices allowed on GPU-less CI (probe returns 0 or None), refused when count>0 and OOB
    assert qmg.parse_devices([0, 7], device_count_probe=lambda: 0) == ([0, 7], False)
    _assert_raises(
        ValueError,
        qmg.parse_devices,
        "0,2",
        device_count_probe=lambda: 2,
        match="out of range",
    )


def test_parse_devices_rejects_invalid():
    invalid_cases = [
        "0,0",
        "-1,0",
        "0,-1",
        "true,false",
        "[true, false]",
        "0.5, 1",
        "0,",
        ",1",
        "0,,1",
        "abc",
        '{"devices": [0, 1]}',
        "0,1,2,3,4,5,6,7,8",
        [True, False],
        [0, 1.5],
        [0, 1 << 31],
        123,
        True,
    ]
    for bad in invalid_cases:
        _assert_raises(ValueError, qmg.parse_devices, bad, device_count_probe=lambda: 0)


def test_strategy_and_vae_strategy_validation_and_aliases():
    assert qmg.normalize_dit_strategy("auto") == "auto"
    assert qmg.normalize_dit_strategy("  ULYSSES_SP ") == "ulysses_sp"
    assert qmg.normalize_dit_strategy("stage_split") == "stage_split"
    assert qmg.normalize_dit_strategy("pipeline_split") == "stage_split"
    assert qmg.normalize_dit_strategy("PIPELINE_SPLIT") == "stage_split"
    assert qmg.normalize_dit_strategy("cfg_parallel", world_size=2) == "cfg_parallel"
    assert qmg.normalize_dit_strategy("hybrid_cfg_sp", world_size=4) == "hybrid_cfg_sp"
    assert qmg.normalize_dit_strategy("hybrid_cfg_sp", world_size=6) == "hybrid_cfg_sp"

    # Cross-slot and world-size errors
    for bad_dit in ("vae_spatial_tile", "vae_temporal", "vae_batch", "single", "", "unknown"):
        _assert_raises(ValueError, qmg.normalize_dit_strategy, bad_dit)
    _assert_raises(ValueError, qmg.normalize_dit_strategy, "cfg_parallel", world_size=3)
    _assert_raises(ValueError, qmg.normalize_dit_strategy, "cfg_parallel", world_size=4)
    _assert_raises(ValueError, qmg.normalize_dit_strategy, "hybrid_cfg_sp", world_size=2)
    _assert_raises(ValueError, qmg.normalize_dit_strategy, "hybrid_cfg_sp", world_size=5)
    _assert_raises(ValueError, qmg.normalize_dit_strategy, 123)

    for ok_vae in ("auto", "vae_spatial_tile", "VAE_TEMPORAL", "vae_batch", "single"):
        assert qmg.normalize_vae_strategy(ok_vae) == ok_vae.strip().lower()
    for bad_vae in ("ulysses_sp", "stage_split", "pipeline_split", "cfg_parallel", "hybrid_cfg_sp", "", "bogus"):
        _assert_raises(ValueError, qmg.normalize_vae_strategy, bad_vae)


def test_transport_wire_dtype_balance_timeout_prefix_guard():
    for val in ("auto", "p2p", "host_staging", "nccl"):
        assert qmg.normalize_transport(f" {val.upper()} ") == val
    _assert_raises(ValueError, qmg.normalize_transport, "rdma")
    _assert_raises(ValueError, qmg.normalize_transport, None)

    for val in ("auto", "native", "int8_g64"):
        assert qmg.normalize_wire_dtype(f" {val.upper()} ") == val
    _assert_raises(ValueError, qmg.normalize_wire_dtype, "fp8")

    for val in ("auto", "static", "dynamic_ema"):
        assert qmg.normalize_balance_mode(f" {val.upper()} ") == val
    _assert_raises(ValueError, qmg.normalize_balance_mode, "dynamic")

    assert qmg.validate_timeout_ms(1000) == 1000
    assert qmg.validate_timeout_ms(120000) == 120000
    assert qmg.validate_timeout_ms(86400000) == 86400000
    for bad_tmo in (999, 0, -1, 86400001, True, False, 1200.5, "120000", None):
        _assert_raises(ValueError, qmg.validate_timeout_ms, bad_tmo)

    assert qmg.validate_prefix_guard(True) is True
    assert qmg.validate_prefix_guard(False) is False
    for bad_guard in (1, 0, "true", None):
        _assert_raises(ValueError, qmg.validate_prefix_guard, bad_guard)


def test_vram_weights_validation_and_double_precision():
    assert qmg.parse_vram_weights("") == []
    assert qmg.parse_vram_weights("auto") == []
    assert qmg.parse_vram_weights(None) == []
    assert qmg.parse_vram_weights([]) == []
    assert qmg.parse_vram_weights("1.0, 2.0", num_devices=2) == [1.0, 2.0]
    assert qmg.parse_vram_weights("[0.5, 1.5]", num_devices=2) == [0.5, 1.5]

    # Float32 would overflow [3e38, 3e38], IEEE-754 double summation keeps it finite.
    assert qmg.parse_vram_weights([3e38, 3e38], num_devices=2) == [3e38, 3e38]
    # Double overflow [1e308, 1e308] must be rejected cleanly with ValueError.
    _assert_raises(ValueError, qmg.parse_vram_weights, [1e308, 1e308], num_devices=2)
    _assert_raises(ValueError, qmg.parse_vram_weights, "1e308, 1e308", num_devices=2)

    bad_weights = [
        ("0.0, 1.0", 2),
        ("-1.0, 2.0", 2),
        ("nan, 1.0", 2),
        ("inf, 1.0", 2),
        ("true, 1.0", 2),
        ([True, 1.0], 2),
        ("1.0,", 2),
        ("1.0, 2.0, 3.0", 2),
        ("1.0, 2.0", 1),
        ('{"w": 1.0}', 1),
        (1.0, 1),
    ]
    for raw, ndev in bad_weights:
        _assert_raises(ValueError, qmg.parse_vram_weights, raw, num_devices=ndev)


def test_validate_inputs_positive_and_negative():
    cls = qmg.QuantFuncMultiGPUConfig
    with _stub_gpu_probe(count=4, sm=89):
        assert cls.VALIDATE_INPUTS() is True
        assert (
            cls.VALIDATE_INPUTS(
                devices="0,1",
                strategy="pipeline_split",
                vae_strategy="single",
                transport="host_staging",
                wire_dtype="int8_g64",
                balance_mode="static",
                timeout_ms=60000,
                vram_weights="1.0, 2.0",
                prefix_guard=False,
            )
            is True
        )

        err_dev = cls.VALIDATE_INPUTS(devices="0,0")
        assert isinstance(err_dev, str) and "duplicate" in err_dev
        err_strat = cls.VALIDATE_INPUTS(devices="0,1", strategy="hybrid_cfg_sp")
        assert isinstance(err_strat, str) and "hybrid_cfg_sp" in err_strat
        err_tmo = cls.VALIDATE_INPUTS(timeout_ms=500)
        assert isinstance(err_tmo, str) and "timeout_ms" in err_tmo
        err_wgt = cls.VALIDATE_INPUTS(devices="0,1", vram_weights="1.0, 2.0, 3.0")
        assert isinstance(err_wgt, str) and "match device count" in err_wgt

    with _stub_gpu_probe(count=1, sm=89):
        err_oob = cls.VALIDATE_INPUTS(devices="0,1")
        assert isinstance(err_oob, str) and "out of range" in err_oob


def test_refuse_heterogeneous_sm():
    # Positive: homogeneous SM (including heterogeneous VRAM on same SM and non-zero primary [1, 2])
    qmg.refuse_heterogeneous_devices([0, 1], sm_probe=lambda d: {0: 89, 1: 89}[d])
    qmg.refuse_heterogeneous_devices([0, 1], sm_probe=lambda d: {0: 86, 1: 86}[d])
    qmg.refuse_heterogeneous_devices([1, 2], sm_probe=lambda d: {1: 120, 2: 120}[d])
    qmg.refuse_heterogeneous_devices([0], sm_probe=lambda d: 89)
    qmg.refuse_heterogeneous_devices([0, 1], sm_probe=lambda _d: None)

    # Negative: distinct SM architectures fail closed with RuntimeError
    _assert_raises(
        RuntimeError,
        qmg.refuse_heterogeneous_devices,
        [0, 1],
        sm_probe=lambda d: {0: 89, 1: 86}[d],
        match="heterogeneous",
    )
    _assert_raises(
        RuntimeError,
        qmg.build_engine_parallel_payload,
        {"devices": "1,2", "strategy": "ulysses_sp"},
        sm_probe=lambda d: {1: 120, 2: 89}[d],
        device_count_probe=lambda: 0,
    )

    # QuantFuncMultiGPUConfig.build_config invokes refuse_heterogeneous_devices directly
    orig_probe = qmg._default_device_sm
    orig_count = qmg._default_device_count
    try:
        qmg._default_device_count = lambda: 2
        qmg._default_device_sm = lambda d: {0: 89, 1: 86}[int(d)]
        _assert_raises(
            RuntimeError,
            qmg.QuantFuncMultiGPUConfig().build_config,
            devices="0,1",
            match="heterogeneous",
        )
    finally:
        qmg._default_device_sm = orig_probe
        qmg._default_device_count = orig_count

    # M10 mutation arm: stripping the SM uniqueness guard allows heterogeneous SM through -> fails control
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "refuse_heterogeneous_devices"
    )
    mut_fn = ast.FunctionDef(
        name="_mut_refuse_heterogeneous_devices",
        args=fn_node.args,
        body=[
            stmt
            for stmt in fn_node.body
            if not (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Compare)
                and "probed_sms" in ast.dump(stmt.test)
            )
        ],
        decorator_list=[],
        returns=None,
    )
    assert len(mut_fn.body) < len(fn_node.body), "M10 AST mutation failed to remove SM uniqueness guard"
    ns = {"_default_device_sm": lambda d: {0: 89, 1: 86}[d], "Sequence": qmg.Sequence}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[mut_fn], type_ignores=[])), "m10", "exec"), ns)
    # Mutated function wrongly allows heterogeneous SM89 + SM86
    ns["_mut_refuse_heterogeneous_devices"]([0, 1], sm_probe=lambda d: {0: 89, 1: 86}[d])


def test_engine_version_gate_and_nonzero_primary_device():
    qmg.assert_multigpu_engine_version((0, 0, 28))
    qmg.assert_multigpu_engine_version((0, 0, 29))
    for old_ver in ((0, 0, 27), (0, 0, 26), None, (True, 0, 28), "0.0.28"):
        _assert_raises(RuntimeError, qmg.assert_multigpu_engine_version, old_ver, match="0.0.28")

    node = qmg.QuantFuncMultiGPUConfig()
    with _stub_gpu_probe(count=4, sm=89):
        (cfg_12,) = node.build_config(devices="1,2", strategy="ulysses_sp")

        # Old engine 0.0.27 must fail closed (never silently fall back to single-GPU)
        _assert_raises(
            RuntimeError,
            qmg.inject_parallel_into_create_config,
            {"model_arch": "auto"},
            cfg_12,
            engine_version=(0, 0, 27),
            match="0.0.28",
        )

        prim, merged = qmg.inject_parallel_into_create_config(
            {"model_arch": "auto"},
            cfg_12,
            role="transformer",
            engine_version=(0, 0, 28),
        )
        assert prim == 1
        assert merged["parallel"]["devices"] == [1, 2]
        assert merged["parallel"]["strategy"] == "ulysses_sp"


def test_single_config_node_dual_wire_loader_and_vae():
    """U55: Single QuantFuncMultiGPUConfig shared across Loader + VAE without PAR_CFG_STRAT collision."""
    node = qmg.QuantFuncMultiGPUConfig()

    with _stub_gpu_probe(count=2, sm=89):
        # Case A: strategy="ulysses_sp", vae_strategy="auto"
        (cfg_auto,) = node.build_config(
            devices="0,1",
            strategy="ulysses_sp",
            vae_strategy="auto",
            transport="p2p",
            wire_dtype="int8_g64",
            balance_mode="dynamic_ema",
            timeout_ms=60000,
            vram_weights="1.0, 1.0",
            prefix_guard=False,
        )
        assert cfg_auto["strategy"] == "ulysses_sp"
        assert cfg_auto["vae_strategy"] == "auto"

        xfm_prim, xfm_create = qmg.inject_parallel_into_create_config(
            {"model_arch": "auto"},
            cfg_auto,
            role="transformer",
            engine_version=(0, 0, 28),
        )
        vae_prim, vae_create = qmg.inject_parallel_into_create_config(
            {"attention_backend": "auto"},
            cfg_auto,
            role="vae",
            engine_version=(0, 0, 28),
        )
        assert xfm_prim == 0 and vae_prim == 0
        assert xfm_create["parallel"] == {
            "devices": [0, 1],
            "strategy": "ulysses_sp",
            "transport": "p2p",
            "wire_dtype": "int8_g64",
            "balance_mode": "dynamic_ema",
            "timeout_ms": 60000,
            "prefix_guard": False,
            "vram_weights": [1.0, 1.0],
        }
        assert vae_create["parallel"] == {
            "devices": [0, 1],
            "strategy": "auto",
            "transport": "p2p",
            "wire_dtype": "int8_g64",
            "balance_mode": "dynamic_ema",
            "timeout_ms": 60000,
            "prefix_guard": False,
            "vram_weights": [1.0, 1.0],
        }
        assert "vae_strategy" not in xfm_create["parallel"]
        assert "vae_strategy" not in vae_create["parallel"]

        # Case B: strategy="ulysses_sp", vae_strategy="single" -> transformer multi-GPU, VAE omits "parallel"
        (cfg_single_vae,) = node.build_config(
            devices="0,1",
            strategy="ulysses_sp",
            vae_strategy="single",
        )
        _, xfm_create_b = qmg.inject_parallel_into_create_config(
            {},
            cfg_single_vae,
            role="transformer",
            engine_version=(0, 0, 28),
        )
        _, vae_create_b = qmg.inject_parallel_into_create_config(
            {},
            cfg_single_vae,
            role="vae",
            engine_version=(0, 0, 28),
        )
        assert xfm_create_b["parallel"]["strategy"] == "ulysses_sp"
        assert "parallel" not in vae_create_b

        # Cache keys differentiate single vs multi-GPU and strategy choices
        k_none = qmg.parallel_cache_key_fragment(None)
        k_xfm = qmg.parallel_cache_key_fragment(cfg_auto, role="transformer")
        k_vae_auto = qmg.parallel_cache_key_fragment(cfg_auto, role="vae")
        k_vae_single = qmg.parallel_cache_key_fragment(cfg_single_vae, role="vae")
        assert k_none is None
        assert k_vae_single is None
        assert k_xfm is not None and k_vae_auto is not None and k_xfm != k_vae_auto


def test_hygiene_and_static_gates():
    cls = qmg.QuantFuncMultiGPUConfig
    ui_texts = [cls.DESCRIPTION, *cls.OUTPUT_TOOLTIPS]
    spec = cls.INPUT_TYPES()
    for section in ("required", "optional"):
        for _name, (_kind, opts) in spec[section].items():
            if isinstance(opts, dict) and "tooltip" in opts:
                ui_texts.append(opts["tooltip"])

    for txt in ui_texts:
        assert bt.term_hits(txt) == [], f"banned term in UI text: {txt!r}"
        assert bt.desc_hits(txt) == [], f"inner vocabulary term in UI text: {txt!r}"

    src = MODULE_PATH.read_text(encoding="utf-8")
    assert bt.term_hits(src) == [], f"banned term in qf_multigpu.py: {bt.term_hits(src)}"

    # Verify compatibility with tests/no_hardcoded_values_test.py R1 (zero module/class numeric constants)
    nhv_spec = importlib.util.spec_from_file_location("_nhv_check", TESTS_DIR / "no_hardcoded_values_test.py")
    nhv_mod = importlib.util.module_from_spec(nhv_spec)
    nhv_spec.loader.exec_module(nhv_mod)
    unlisted = [
        (rel, name, line)
        for rel, name, line in nhv_mod.named_constants()
        if rel == "qf_multigpu.py" and (rel, name) not in nhv_mod.ALLOWED
    ]
    assert unlisted == [], f"Unlisted module/class numeric constants in qf_multigpu.py: {unlisted}"

    # Zero model-family names leaked into model-agnostic qf_multigpu.py
    low = src.lower()
    for model_tok in ("minimax", "ltx", "wan", "krea", "flux", "moss", "qwen", "ideogram", "zimage", "fibo"):
        assert model_tok not in low, f"Model token {model_tok!r} leaked into qf_multigpu.py"


def test_phase2_cfg_parallel_session_dials_and_refine_opts():
    """U45-U47: QFSessionModelMixin parallel_config, B=2 symmetry gate, refine opts dict fix & dial adoption."""
    import os
    import types

    mp_src = (PLUGIN_ROOT / "qf_modelpatcher.py").read_text(encoding="utf-8")
    mp_tree = ast.parse(mp_src)
    qfe_spec = importlib.util.spec_from_file_location("qfe_mp_probe", str(PLUGIN_ROOT / "qf_engine.py"))
    qfe_mod = importlib.util.module_from_spec(qfe_spec)
    sys.modules["qfe_mp_probe"] = qfe_mod
    try:
        qfe_spec.loader.exec_module(qfe_mod)
    finally:
        sys.modules.pop("qfe_mp_probe", None)

    cls_ast = next(
        n for n in mp_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin"
    )
    want_methods = {
        "set_parallel_config", "_parallel_devices", "_parallel_strategy", "_can_cfg_parallel_b2",
        "set_refine_options", "_effective_refine_opts", "residency_opts", "adopt_session_dials_from",
    }
    session_dials = ast.literal_eval(
        next(
            n.value for n in cls_ast.body
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_SESSION_DIALS" for t in n.targets)
        )
    )
    ns = {
        "os": os,
        "qfe": qfe_mod,
        "qf_sol": types.SimpleNamespace(Options=object),
        "_CAT_KEEP_DEFAULT": 0.80,
    }
    methods = {}
    for item in cls_ast.body:
        if isinstance(item, ast.FunctionDef) and item.name in want_methods:
            local_ns = dict(ns)
            exec(compile(ast.Module(body=[item], type_ignores=[]), "qf_modelpatcher.py", "exec"), local_ns)
            methods[item.name] = local_ns[item.name]

    class _Harness:
        _SESSION_DIALS = session_dials
        set_parallel_config = methods["set_parallel_config"]
        _parallel_devices = methods["_parallel_devices"]
        _parallel_strategy = methods["_parallel_strategy"]
        _can_cfg_parallel_b2 = methods["_can_cfg_parallel_b2"]
        set_refine_options = methods["set_refine_options"]
        _effective_refine_opts = methods["_effective_refine_opts"]
        residency_opts = methods["residency_opts"]
        adopt_session_dials_from = methods["adopt_session_dials_from"]

        def dial_opts(self):
            return {"attention_backend": "i4xi8"}

    h = _Harness()
    _assert_raises(TypeError, h.set_parallel_config, "not-a-dict")
    h.set_parallel_config({"strategy": "Cfg_Parallel", "devices": [0, True, 1]})
    assert h._parallel_devices() == [0, 1]
    assert h._parallel_strategy() == "cfg_parallel"
    assert h._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is True
    assert h._can_cfg_parallel_b2(2, [1.0, 0.9], symmetric=True) is False
    assert h._can_cfg_parallel_b2(1, [1.0], symmetric=True) is False
    assert h._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=False) is False
    h.set_parallel_config({"strategy": "hybrid_cfg_sp", "devices": [0, 1]})
    assert h._can_cfg_parallel_b2(2, [0.5, 0.5], symmetric=True) is True
    h.set_parallel_config({"strategy": "ulysses_sp", "devices": [0, 1]})
    assert h._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is False
    h.set_parallel_config({"strategy": "cfg_parallel", "devices": [0]})
    assert h._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is False
    h.set_parallel_config(None)
    assert h._qf_parallel_cfg is None

    # Regression proof: set_refine_options + _effective_refine_opts pass dict to normalize_refine_options and hardcode int8convrot
    h.set_parallel_config({"strategy": "cfg_parallel", "devices": [1, 2]})
    h.set_refine_options(refine_steps=2, refine_step_anchor="first")
    h._qf_rank_pin = 2
    clone = _Harness()
    clone.adopt_session_dials_from(h)
    clone._qf_rank_pin = 2
    clone._num_steps = 8
    assert clone._qf_parallel_cfg == {"strategy": "cfg_parallel", "devices": [1, 2]}
    ro = clone.residency_opts()
    assert ro["refine_step_pct"] == 18.75
    assert "refine_steps" not in ro
    assert ro["refine_algo"] == "int8convrot"
    assert ro["refine_step_anchor"] == "first"
    assert ro["parallel_rank_pin"] == 2
    assert ro["attention_backend"] == "i4xi8"
    # Legacy refine_step_pct direct API stays compatible without _num_steps
    h.set_refine_options(refine_step_pct=25.0, refine_step_anchor="last")
    clone2 = _Harness()
    clone2.adopt_session_dials_from(h)
    ro2 = clone2.residency_opts()
    assert ro2["refine_step_pct"] == 25.0
    assert ro2["refine_algo"] == "int8convrot"
    assert ro2["refine_step_anchor"] == "last"


def test_phase2_loader_and_patcher_wiring_contracts():
    """U48-U49: All 3 multi-batch video patchers guard _can_cfg_parallel_b2 and loaders expose QF_PARALLEL_CONFIG."""
    for mod_name in ("qf_h3_modelpatcher.py", "qf_ltx_modelpatcher.py", "qf_wan_modelpatcher.py"):
        txt = (PLUGIN_ROOT / mod_name).read_text(encoding="utf-8")
        assert "_can_cfg_parallel_b2" in txt, f"{mod_name} missing _can_cfg_parallel_b2"
    init_src = (PLUGIN_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert init_src.count("_PARALLEL_CONFIG_INPUT") >= 15
    assert "def _resolve_parallel_for_build(" in (PLUGIN_ROOT / "qf_modelpatcher.py").read_text(encoding="utf-8")


def main() -> int:
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    fails = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
        except Exception:  # noqa: BLE001
            fails += 1
            print(f"  FAIL {name}")
            traceback.print_exc()
    print(f"MULTIGPU_CONFIG: {'PASS' if fails == 0 else 'FAIL'} ({len(tests) - fails}/{len(tests)} passed)")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
