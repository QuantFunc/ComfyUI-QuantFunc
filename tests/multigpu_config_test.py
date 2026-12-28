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
import types

TESTS_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TESTS_DIR.parent
MODULE_PATH = PLUGIN_ROOT / "qf_multigpu.py"

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _banned_terms as bt  # noqa: E402
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402
import qf_multigpu as qmg  # noqa: E402


def _assert_raises(exc_type, fn, *args, match=None, **kwargs):
    label = (
        "(" + ", ".join(e.__name__ for e in exc_type) + ")"
        if isinstance(exc_type, tuple)
        else exc_type.__name__
    )
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        if match is not None and match not in str(exc):
            raise AssertionError(
                f"Expected {label} matching {match!r}, got {str(exc)!r}"
            ) from exc
        return exc
    raise AssertionError(f"Expected {label} to be raised by {fn}")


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
    ui_texts = [
        cls.DESCRIPTION,
        *cls.OUTPUT_TOOLTIPS,
        qmg.GPU_DEVICES_DIT_TOOLTIP,
        qmg.GPU_DEVICES_VSR_TOOLTIP,
    ]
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

    mp_src = read_logical_source(PLUGIN_ROOT, "qf_modelpatcher.py")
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
    from qf_internal.runtime_policy import refine_wire as _qf_refine_wire  # noqa: PLC0415
    from qf_internal.runtime_policy import sampler_policy as _qf_sampler_policy  # noqa: PLC0415

    ns = {
        "os": os,
        "qfe": qfe_mod,
        "qf_sol": types.SimpleNamespace(Options=object),
        "_CAT_KEEP_DEFAULT": 0.80,
        "_qf_refine_wire": _qf_refine_wire,
        "_qf_sampler_policy": _qf_sampler_policy,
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

        def _has_engine_default_refine(self):
            return False

        def _has_ref_only_lora(self):
            return False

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

    # Regression proof: set_refine_options + _effective_refine_opts normalize options without injecting refine_algo
    h.set_parallel_config({"strategy": "cfg_parallel", "devices": [1, 2]})
    h.set_refine_options(refine_steps=2, refine_step_anchor="first")
    h._qf_rank_pin = 2
    clone = _Harness()
    clone.adopt_session_dials_from(h)
    clone._qf_rank_pin = 2
    clone._num_steps = 8
    assert clone._qf_parallel_cfg == {"strategy": "cfg_parallel", "devices": [1, 2]}
    ro = clone.residency_opts()
    assert ro["refine_steps"] == 2
    assert "refine_step_pct" not in ro
    assert "refine_algo" not in ro
    assert ro["refine_step_anchor"] == "first"
    assert ro["parallel_rank_pin"] == 2
    assert ro["attention_backend"] == "i4xi8"
    # Legacy refine_step_pct direct API stays compatible without _num_steps
    h.set_refine_options(refine_step_pct=25.0, refine_step_anchor="last")
    clone2 = _Harness()
    clone2.adopt_session_dials_from(h)
    ro2 = clone2.residency_opts()
    assert ro2["refine_step_pct"] == 25.0
    assert "refine_algo" not in ro2
    assert ro2["refine_step_anchor"] == "last"


def test_phase2_loader_and_patcher_wiring_contracts():
    """U48-U49: All 3 multi-batch video patchers guard _can_cfg_parallel_b2 and loaders expose QF_PARALLEL_CONFIG."""
    mp_txt = read_logical_source(PLUGIN_ROOT, "qf_modelpatcher.py")
    assert "def _dispatch_cfg_parallel_b2(" in mp_txt
    disp_body = mp_txt.split("def _dispatch_cfg_parallel_b2(", 1)[1].split("\n    def ", 1)[0]
    assert "self._can_cfg_parallel_b2(" in disp_body
    for mod_name in ("qf_h3_modelpatcher.py", "qf_ltx_modelpatcher.py", "qf_wan_modelpatcher.py"):
        txt = read_logical_source(PLUGIN_ROOT, mod_name)
        has_direct = "_can_cfg_parallel_b2" in txt
        has_mixin_dispatch = mod_name == "qf_wan_modelpatcher.py" and "_dispatch_cfg_parallel_b2" in txt
        assert has_direct or has_mixin_dispatch, f"{mod_name} missing _can_cfg_parallel_b2"
    init_src = read_logical_source(PLUGIN_ROOT, "__init__.py")
    assert init_src.count("_PARALLEL_CONFIG_INPUT") >= 15
    assert "def _resolve_parallel_for_build(" in mp_txt


def _mutate_source(mod_name, replacements):
    """Apply exact single-match replacements to the owning submodule of `mod_name` and verify AST parses."""
    cands = LEGACY_TO_SUBMODULES.get(f"{mod_name}.py", (f"{mod_name}.py",))
    chosen_rel = None
    for rel in cands:
        src = (PLUGIN_ROOT / rel).read_text(encoding="utf-8")
        if all(src.count(old) == 1 for old, _ in replacements):
            chosen_rel = rel
            break
    assert chosen_rel is not None, f"{mod_name}.py mutation anchor not uniquely found in {cands!r}: {[o for o, _ in replacements]!r}"
    path = PLUGIN_ROOT / chosen_rel
    src = path.read_text(encoding="utf-8")
    mut = src
    for old, new in replacements:
        mut = mut.replace(old, new, 1)
    assert mut != src, f"{mod_name}.py mutation produced no change"
    ast.parse(mut, filename=str(path))
    return (chosen_rel, mut)


@contextmanager
def _modelpatcher_test_env(src_overrides=None):
    """Load real qf_*_modelpatcher modules under minimal pure-CPU ComfyUI stubs with a mock session engine."""
    import ctypes  # noqa: PLC0415
    import json  # noqa: PLC0415
    import threading  # noqa: PLC0415
    import types  # noqa: PLC0415
    import torch  # noqa: PLC0415

    pkg_name = "qf_mp_testpkg"
    mod_names = (
        "comfy",
        "comfy.conds",
        "comfy.latent_formats",
        "comfy.model_base",
        "comfy.model_management",
        "comfy.model_patcher",
        "comfy.model_sampling",
        "comfy.nested_tensor",
        "comfy.patcher_extension",
        "comfy.supported_models",
        "comfy.supported_models_base",
        "comfy.utils",
        "comfy.ldm",
        "comfy.ldm.minimax",
        "comfy.ldm.minimax.model",
        "comfy.ldm.minimax.sampling",
        "comfy_extras",
        "comfy_extras.nodes_minimax_h3",
    )
    saved_mods = {name: sys.modules.get(name) for name in mod_names}
    saved_pkg = {k: v for k, v in sys.modules.items() if k == pkg_name or k.startswith(f"{pkg_name}.")}

    class _StubLatentFormat:
        spacial_downscale_ratio = 8
        temporal_downscale_ratio = 4
        latent_channels = 16

        def process_in(self, x):
            return x

        def process_out(self, x):
            return x

    class _AttrMod(types.ModuleType):
        def __init__(self, name, factory):
            super().__init__(name)
            self._factory = factory

        def __getattr__(self, item):
            if item.startswith("__"):
                raise AttributeError(item)
            val = self._factory(item)
            setattr(self, item, val)
            return val

    class _CONDRegular:
        def __init__(self, cond):
            self.cond = cond

        def _copy_with(self, cond):
            return self.__class__(cond)

        def process_cond(self, batch_size, device=None, **kwargs):
            return self._copy_with(self.cond)

        def can_concat(self, other):
            return isinstance(other, _CONDRegular)

        def concat(self, others):
            return torch.cat([self.cond] + [o.cond for o in others], dim=0)

    class _CONDConstant(_CONDRegular):
        def size(self):
            return [1]

        def can_concat(self, other):
            return False

        def concat(self, others):
            return [self.cond] + [o.cond for o in others]

    class _BaseModel:
        def __init__(self, *_a, **_kw):
            pass

        def process_latent_in(self, x):
            return x

        def process_latent_out(self, x):
            return x

        def extra_conds(self, **kwargs):
            out = {}
            if "cross_attn" in kwargs and kwargs["cross_attn"] is not None:
                out["c_crossattn"] = _CONDRegular(kwargs["cross_attn"])
            if "concat_cond" in kwargs and kwargs["concat_cond"] is not None:
                out["c_concat"] = _CONDRegular(kwargs["concat_cond"])
            return out

    class _LTXVBase(_BaseModel):
        def extra_conds(self, **kwargs):
            out = super().extra_conds(**kwargs)
            if "frame_rate" in kwargs:
                out["frame_rate"] = float(kwargs["frame_rate"])
            return out

    class _BASE:
        latent_format = _StubLatentFormat()
        memory_usage_factor = 1.0

    class _ModelSamplingDF:
        def set_parameters(self, *_a, **_kw):
            pass

        def set_noise_scale(self, *_a, **_kw):
            pass

        def calculate_denoised(self, _s, model_out, _x):
            return model_out

    class _NestedTensor:
        def __init__(self, tensors):
            self.tensors = list(tensors)
            self.is_nested = True

        def unbind(self):
            return self.tensors

    def _patchify_video(x, patch_size=(1, 2, 2)):
        pt, ph, pw = patch_size
        b, c, t, h, w = (int(d) for d in x.shape)
        nt = (t // pt) * (h // ph) * (w // pw)
        return x[:, :, : (t // pt) * pt, : (h // ph) * ph, : (w // pw) * pw].reshape(
            b, nt, c * pt * ph * pw
        )[0]

    def _unpatchify_video(tok, tt, th, tw, c, patch_size=(1, 2, 2)):
        pt, ph, pw = patch_size
        return tok.reshape(1, c, tt * pt, th * ph, tw * pw)

    def _pack_audio(a):
        b, ca, ka, ta = (int(d) for d in a.shape)
        return a.permute(0, 2, 3, 1).reshape(b * ka * ta, ca).contiguous()

    def _unpack_audio(t, ch=2):
        ta = int(t.shape[0]) // max(1, int(ch))
        ca = int(t.shape[1])
        return t.reshape(1, int(ch), ta, ca).permute(0, 3, 1, 2).contiguous()

    comfy_mod = types.ModuleType("comfy")
    conds_mod = types.ModuleType("comfy.conds")
    conds_mod.CONDRegular = _CONDRegular
    conds_mod.CONDConstant = _CONDConstant
    lat_fmt_mod = _AttrMod("comfy.latent_formats", lambda _n: _StubLatentFormat)
    mb_mod = _AttrMod("comfy.model_base", lambda name: _LTXVBase if name in ("LTXV", "LTXAV") else _BaseModel)
    mb_mod.BaseModel = _BaseModel
    mb_mod.LTXV = _LTXVBase
    mb_mod.LTXAV = _LTXVBase
    mb_mod.ModelType = types.SimpleNamespace(FLOW=0, EPS=1, V_PREDICTION=2, FLUX=3)
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.get_torch_device = lambda: torch.device("cpu")
    mm_mod.soft_empty_cache = lambda: None
    mm_mod.intermediate_device = lambda: torch.device("cpu")
    mm_mod.InterruptProcessingException = type("InterruptProcessingException", (RuntimeError,), {})
    mm_mod.throw_exception_if_processing_interrupted = lambda: None
    mp_mod = types.ModuleType("comfy.model_patcher")
    mp_mod.ModelPatcher = object
    ms_mod = types.ModuleType("comfy.model_sampling")
    ms_mod.ModelSamplingDiscreteFlow = _ModelSamplingDF
    ms_mod.CONST = object
    nt_mod = types.ModuleType("comfy.nested_tensor")
    nt_mod.NestedTensor = _NestedTensor
    pe_mod = types.ModuleType("comfy.patcher_extension")
    smb_mod = types.ModuleType("comfy.supported_models_base")
    smb_mod.BASE = _BASE
    sm_mod = _AttrMod("comfy.supported_models", lambda _n: type("Supported", (_BASE,), {}))
    utils_mod = types.ModuleType("comfy.utils")
    utils_mod.common_upscale = lambda x, *_a, **_kw: x
    ldm_mod = types.ModuleType("comfy.ldm")
    mmx_mod = types.ModuleType("comfy.ldm.minimax")
    mmx_model_mod = types.ModuleType("comfy.ldm.minimax.model")
    mmx_model_mod.patchify_video = _patchify_video
    mmx_model_mod.unpatchify_video = _unpatchify_video
    mmx_model_mod.pack_audio = _pack_audio
    mmx_model_mod.unpack_audio = _unpack_audio
    mmx_samp_mod = types.ModuleType("comfy.ldm.minimax.sampling")
    mmx_samp_mod.MiniMaxH3ImageModelSampling = _ModelSamplingDF
    ce_mod = types.ModuleType("comfy_extras")
    ce_h3_mod = types.ModuleType("comfy_extras.nodes_minimax_h3")
    ce_h3_mod.align_frame_count = lambda n: max(1, int(n))
    ce_h3_mod.video_latent_t = lambda fc: int(fc)

    stubs = {
        "comfy": comfy_mod,
        "comfy.conds": conds_mod,
        "comfy.latent_formats": lat_fmt_mod,
        "comfy.model_base": mb_mod,
        "comfy.model_management": mm_mod,
        "comfy.model_patcher": mp_mod,
        "comfy.model_sampling": ms_mod,
        "comfy.nested_tensor": nt_mod,
        "comfy.patcher_extension": pe_mod,
        "comfy.supported_models": sm_mod,
        "comfy.supported_models_base": smb_mod,
        "comfy.utils": utils_mod,
        "comfy.ldm": ldm_mod,
        "comfy.ldm.minimax": mmx_mod,
        "comfy.ldm.minimax.model": mmx_model_mod,
        "comfy.ldm.minimax.sampling": mmx_samp_mod,
        "comfy_extras": ce_mod,
        "comfy_extras.nodes_minimax_h3": ce_h3_mod,
    }
    for k, v in stubs.items():
        sys.modules[k] = v
    for k, v in stubs.items():
        if "." in k:
            parent_name, attr_name = k.rsplit(".", 1)
            parent_mod = stubs.get(parent_name)
            if parent_mod is not None:
                setattr(parent_mod, attr_name, v)

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PLUGIN_ROOT)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg

    def _load_sub(sub_name):
        fq = f"{pkg_name}.{sub_name}"
        path = PLUGIN_ROOT / f"{sub_name}.py"
        spec = importlib.util.spec_from_file_location(fq, path)
        m = importlib.util.module_from_spec(spec)
        m.__package__ = pkg_name
        m.__file__ = str(path)
        sys.modules[fq] = m
        setattr(pkg, sub_name, m)
        if src_overrides and sub_name in src_overrides:
            spec.loader.exec_module(m)
            ov = src_overrides[sub_name]
            if isinstance(ov, tuple) and len(ov) == 2:
                rel, mut_src = ov
                owner_fq = f"{pkg_name}." + rel[:-3].replace("/", ".")
                owner_mod = sys.modules.get(owner_fq)
                if owner_mod is not None:
                    exec(compile(mut_src, str(PLUGIN_ROOT / rel), "exec"), owner_mod.__dict__)  # noqa: S102
                else:
                    exec(compile(mut_src, str(path), "exec"), m.__dict__)  # noqa: S102
            else:
                exec(compile(ov, str(path), "exec"), m.__dict__)  # noqa: S102
        else:
            spec.loader.exec_module(m)
        return m

    try:
        sub_list = (
            "qf_capi",
            "qf_engine",
            "qf_cond_select",
            "qf_file_hints",
            "qf_sol",
            "qf_multigpu",
            "qf_modelpatcher",
            "qf_h3_modelpatcher",
            "qf_ltx_modelpatcher",
            "qf_wan_modelpatcher",
            "qf_h3_image_modelpatcher",
            "qf_fibo2_modelpatcher",
            "qf_ideogram46_modelpatcher",
            "qf_moss_modelpatcher",
            "qf_qwen_image_modelpatcher",
            "qf_krea2_modelpatcher",
            "qf_flux2_modelpatcher",
            "qf_flux3_modelpatcher",
            "qf_qwenimage21_modelpatcher",
            "qf_zimage_modelpatcher",
        )
        mods = {name: _load_sub(name) for name in sub_list}
        qfe = mods["qf_engine"]

        class _FakeSessionLib:
            def __init__(self, *, version_bytes=b"0.0.30", supports_track6=True):
                self.version_bytes = version_bytes
                self.next_sess = 0x1000
                self.session_begins = []
                self.session_ends = 0
                self.step_calls = []
                self.step_av_calls = []
                self.step_refs_calls = []
                self.current_model = None
                if supports_track6:
                    self.qf_set_host_oom_reclaim_cb = lambda *_a: 0

            def qf_version(self):
                return self.version_bytes

            def qf_last_error(self):
                return b"mock engine error"

            def qf_xfm_session_begin(self, _xfm, bp_arg, out_s_arg):
                bp = bp_arg._obj if hasattr(bp_arg, "_obj") else bp_arg.contents
                opts = json.loads(bp.options_json.decode("utf-8"))
                kf_ptrs = []
                if self.current_model is not None:
                    kf_ptrs = [int(t.data_ptr()) for t in getattr(self.current_model, "_kf_keep", ())]
                self.session_begins.append(
                    {
                        "max_context_dims": tuple(int(bp.max_context_dims[i]) for i in range(3)),
                        "opts": opts,
                        "kf_ptrs": kf_ptrs,
                    }
                )
                self.next_sess += 1
                out_s = out_s_arg._obj if hasattr(out_s_arg, "_obj") else out_s_arg.contents
                out_s.value = self.next_sess
                return qfe.QF_OK

            def qf_xfm_session_end(self, _s):
                self.session_ends += 1
                return qfe.QF_OK

            def qf_xfm_step(self, _s, sp_arg):
                sp = sp_arg._obj if hasattr(sp_arg, "_obj") else sp_arg.contents
                self.step_calls.append(
                    {
                        "dims": tuple(int(sp.dims[i]) for i in range(4)),
                        "context_dims": tuple(int(sp.context_dims[i]) for i in range(3)),
                        "cfg_context_key": int(sp.cfg_context_key),
                        "step_index": int(sp.step_index),
                        "sigma": float(sp.sigma),
                    }
                )
                return qfe.QF_OK

            def qf_xfm_step_av(self, _s, mp_arg):
                mp = mp_arg._obj if hasattr(mp_arg, "_obj") else mp_arg.contents
                self.step_av_calls.append(
                    {
                        "vid_dims": tuple(int(mp.base.dims[i]) for i in range(3)),
                        "aud_dims": tuple(int(mp.audio_dims[i]) for i in range(3)),
                        "cfg_context_key": int(mp.base.cfg_context_key),
                        "step_index": int(mp.base.step_index),
                    }
                )
                return qfe.QF_OK

            def qf_xfm_step_refs(self, _s, rp_arg):
                rp = rp_arg._obj if hasattr(rp_arg, "_obj") else rp_arg.contents
                slots = [int(rp.image_slots[i]) for i in range(int(rp.num_refs))] if rp.image_slots else []
                self.step_refs_calls.append(
                    {
                        "dims": tuple(int(rp.base.dims[i]) for i in range(4)),
                        "context_dims": tuple(int(rp.base.context_dims[i]) for i in range(3)),
                        "cfg_context_key": int(rp.base.cfg_context_key),
                        "num_refs": int(rp.num_refs),
                        "image_slots": slots,
                    }
                )
                return qfe.QF_OK

        class _FakeQFHandle:
            def __init__(self, lib):
                self.lib = lib
                self.xfm = ctypes.c_void_p(0x9001)
                self.current_session = None
                self.step_count = 0
                self.sampler_step_count = 0
                self.device_id = 0
                self._ref_pending = False

            def end_session_if_open(self):
                if self.current_session is not None:
                    self.lib.qf_xfm_session_end(self.current_session)
                    self.current_session = None
                    return True, True
                return False, True

            def retain_reference_audio(self, _data):
                return None

            def reference_audio_pending(self):
                return self._ref_pending

            def reference_audio_copy_completed(self):
                self._ref_pending = False

        def _init_model(cls, lib, *, parallel_cfg=None, extra_attrs=None):
            m = object.__new__(cls)
            eng_handle = _FakeQFHandle(lib)
            lib.current_model = m
            if hasattr(m, "_init_session_state"):
                m._init_session_state(eng_handle)
            else:
                m._qf = eng_handle
            m._reset_run_cond_state()
            m._qf_needs_begin = True
            m._step_i = 0
            m._sess_denoise = 0
            m._num_steps = 4
            m._qf_conds_done = False
            m._step_cache = 0.0
            m._block_cache = 0.0
            m._qf_rank_pin = None
            m._cond_select_options = None
            m._cond_select_session_opts = lambda: {}
            m.dial_opts = lambda: {}
            m.latent_format = _StubLatentFormat()
            m.model_sampling = types.SimpleNamespace(
                shift=12.0,
                audio_shift=3.0,
                audio_scale=4.0,
                noise_scale=1.0,
                calculate_denoised=lambda _s, out, _x: out,
            )
            m._latent_channels = 16
            if parallel_cfg is None:
                parallel_cfg = {"devices": [0, 1], "strategy": "auto"}
            m.set_parallel_config(parallel_cfg)
            if extra_attrs:
                for k, v in extra_attrs.items():
                    setattr(m, k, v)
            return m

        orig_load_lib = qfe.load_lib
        orig_reclaim = getattr(qfe, "reclaim_comfy_vram_for_stage", None)
        orig_has_dual = getattr(qfe, "engine_supports_dual_xfm", None)
        orig_has_cs = getattr(qfe, "engine_supports_cond_select", None)
        orig_has_acs = getattr(qfe, "engine_supports_audio_cond_select", None)
        active_lib_box = [None]
        qfe.load_lib = lambda **_kw: active_lib_box[0]
        qfe.reclaim_comfy_vram_for_stage = lambda *_a, **_kw: None
        qfe.engine_supports_dual_xfm = lambda _lib=None: False
        qfe.engine_supports_cond_select = lambda _lib=None: True
        qfe.engine_supports_audio_cond_select = lambda _lib=None: True
        orig_dev_count = torch.cuda.device_count
        orig_dev_cap = torch.cuda.get_device_capability
        orig_is_avail = torch.cuda.is_available
        env_qmg = mods["qf_multigpu"]
        orig_probe_inv = env_qmg.probe_gpu_inventory
        synth_inv = tuple(
            env_qmg.GpuInfo(index=i, name="RTX 4090", sm=89, total_vram_bytes=24 << 30)
            for i in range(4)
        )
        torch.cuda.device_count = lambda: 4
        torch.cuda.get_device_capability = lambda _i=0: (8, 9)
        torch.cuda.is_available = lambda: False
        env_qmg.probe_gpu_inventory = lambda **_kw: synth_inv

        try:
            yield types.SimpleNamespace(
                torch=torch,
                mods=mods,
                qfe=qfe,
                FakeSessionLib=_FakeSessionLib,
                init_model=_init_model,
                set_active_lib=lambda lib: active_lib_box.__setitem__(0, lib),
                CONDRegular=_CONDRegular,
                CONDConstant=_CONDConstant,
                NestedTensor=_NestedTensor,
            )
        finally:
            env_qmg.probe_gpu_inventory = orig_probe_inv
            torch.cuda.device_count = orig_dev_count
            torch.cuda.get_device_capability = orig_dev_cap
            torch.cuda.is_available = orig_is_avail
            qfe.load_lib = orig_load_lib
            if orig_reclaim is not None:
                qfe.reclaim_comfy_vram_for_stage = orig_reclaim
            if orig_has_dual is not None:
                qfe.engine_supports_dual_xfm = orig_has_dual
            if orig_has_cs is not None:
                qfe.engine_supports_cond_select = orig_has_cs
            if orig_has_acs is not None:
                qfe.engine_supports_audio_cond_select = orig_has_acs
            threading.get_ident()
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                sys.modules.pop(k, None)
        for k, orig in saved_pkg.items():
            sys.modules[k] = orig
        for name, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_h3_payload_cond_can_concat_and_concat():
    """C01-P/N/M: _H3PayloadCond compares vision ranges and rejects heterogeneous av_conds & vision ranges."""
    def _run_checks(env):
        t = env.torch
        h3 = env.mods["qf_h3_modelpatcher"]
        kf0 = t.full((1, 24, 1, 4, 4), 0.5)
        ref0 = t.full((1, 24, 1, 4, 4), 0.25)
        aud0 = t.full((1, 32, 2, 4), 0.125)
        tags0 = t.tensor([1, 0, 1])
        p0 = {
            "keyframes": [{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf0.clone()}],
            "refs": [{"kind": "video_audio", "latent": ref0.clone(), "audio_latent": aud0.clone()}],
            "audio_cond_noise_aug": 0.2,
            "text_token_tags": tags0.clone(),
        }
        p1 = {
            "keyframes": [{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf0.clone()}],
            "refs": [{"kind": "video_audio", "latent": ref0.clone(), "audio_latent": aud0.clone()}],
            "audio_cond_noise_aug": 0.2,
            "text_token_tags": tags0.clone(),
        }
        c0 = h3._make_h3_payload_cond(p0)
        c1 = h3._make_h3_payload_cond(p1)
        assert c0._cached_vision_ranges is None
        orig_vr = h3.qf_cond_select.token_tags_to_vision_ranges
        vr_calls = [0]

        def _count_vr(tags):
            vr_calls[0] += 1
            return orig_vr(tags)

        h3.qf_cond_select.token_tags_to_vision_ranges = _count_vr
        try:
            assert c0.can_concat(c1) is True
            assert c0._cached_vision_ranges == ((1, 1),)
            assert vr_calls[0] == 2
            assert c0.can_concat(c1) is True
            assert vr_calls[0] == 2
            c0_copy = c0.process_cond(2)
            assert c0_copy._cached_vision_ranges == ((1, 1),)
            assert c0_copy.can_concat(c1) is True
            assert vr_calls[0] == 2
            c0_new = c0._copy_with(dict(p0, text_token_tags=t.tensor([1, 0, 0])))
            assert c0_new._cached_vision_ranges is None
            assert c0_new.can_concat(c1) is False
        finally:
            h3.qf_cond_select.token_tags_to_vision_ranges = orig_vr
        merged = c0.concat([c1])
        assert isinstance(merged, dict) and t.equal(merged["keyframes"][0]["latent"], kf0)
        nc_tags = t.tensor([[1, 0], [0, 1], [1, 1]]).transpose(0, 1)
        assert not nc_tags.is_contiguous()
        c_nc0 = h3._make_h3_payload_cond(dict(p0, text_token_tags=nc_tags))
        c_nc1 = h3._make_h3_payload_cond(dict(p1, text_token_tags=nc_tags.clone().contiguous()))
        assert c_nc0.can_concat(c_nc1) is True

        p_uneven_same_ranges = dict(p1, text_token_tags=t.tensor([1, 0, 1, 1, 1]))
        p_list_tags = dict(p1, text_token_tags=[1, 0, 1])
        assert c0.can_concat(h3._make_h3_payload_cond(p_uneven_same_ranges)) is True
        assert c0.can_concat(h3._make_h3_payload_cond(p_list_tags)) is True

        p_none_tags = {k: v for k, v in p1.items() if k != "text_token_tags"}
        p_all_text = dict(p1, text_token_tags=t.tensor([1, 1, 1, 1]))
        assert h3._make_h3_payload_cond(p_none_tags).can_concat(h3._make_h3_payload_cond(p_all_text)) is True

        p_diff_aud = {
            "keyframes": [{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf0.clone()}],
            "refs": [{"kind": "video_audio", "latent": ref0.clone(), "audio_latent": aud0 + 1.0}],
            "audio_cond_noise_aug": 0.2,
            "text_token_tags": tags0.clone(),
        }
        p_diff_aug = dict(p1, audio_cond_noise_aug=0.5)
        p_diff_tags = dict(p1, text_token_tags=t.tensor([1, 1, 0]))
        p_diff_span_len = dict(p1, text_token_tags=t.tensor([1, 0, 0, 1]))
        assert c0.can_concat(h3._make_h3_payload_cond(p_diff_aud)) is False
        assert c0.can_concat(h3._make_h3_payload_cond(p_diff_aug)) is False
        assert c0.can_concat(h3._make_h3_payload_cond(p_diff_tags)) is False
        assert c0.can_concat(h3._make_h3_payload_cond(p_diff_span_len)) is False
        assert c0.can_concat(h3._make_h3_payload_cond(p_none_tags)) is False

    with _modelpatcher_test_env() as env:
        _run_checks(env)

    # C01-M: real compiled mutations on _H3PayloadCond (drop vision-range check, drop concat dict return)
    mut_tags = _mutate_source(
        "qf_h3_modelpatcher",
        [("if self._vision_ranges() != other._vision_ranges():", "if False:")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_tags}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_concat = _mutate_source(
        "qf_h3_modelpatcher",
        [("def concat(self, others):\n                    return self.cond",
          "def concat(self, others):\n                    return [self.cond] + [o.cond for o in others]")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_concat}) as env:
        _assert_raises(AssertionError, _run_checks, env)


def test_h3_payload_sigs_and_audio_refs_non_dict():
    """R5: _payload_has_audio_refs guards non-dict refs and _payload_sigs distinguishes distinct non-dict entries."""
    def _run_checks(env):
        h3 = env.mods["qf_h3_modelpatcher"]
        t = env.torch
        # _payload_has_audio_refs: non-dict payload / non-dict refs never throw AttributeError
        assert h3._payload_has_audio_refs(None) is False
        assert h3._payload_has_audio_refs("bad") is False
        assert h3._payload_has_audio_refs({"refs": ["bad", 123, None]}) is False
        assert h3._payload_has_audio_refs({"refs": ["bad", {"kind": "image"}]}) is False
        assert h3._payload_has_audio_refs({"refs": ["bad", {"kind": "audio"}]}) is True
        assert h3._payload_has_audio_refs({"refs": [None, {"kind": "video_audio"}]}) is True

        # _payload_sigs: distinct non-dict objects of the same type do not collide
        ref_a, ref_b = "a", "b"
        kf_a, kf_b = "ka", "kb"
        assert ref_a is not ref_b and kf_a is not kf_b
        vis_ra, full_ra = h3._payload_sigs({"refs": [ref_a]})
        vis_rb, full_rb = h3._payload_sigs({"refs": [ref_b]})
        assert vis_ra != vis_rb
        assert full_ra != full_rb
        assert h3._payload_sigs({"refs": [ref_a]}) == (vis_ra, full_ra)

        vis_ka, full_ka = h3._payload_sigs({"keyframes": [kf_a]})
        vis_kb, full_kb = h3._payload_sigs({"keyframes": [kf_b]})
        assert vis_ka != vis_kb
        assert full_ka != full_kb
        assert h3._payload_sigs({"keyframes": [kf_a]}) == (vis_ka, full_ka)

        # Positive sanity: valid dict ref/keyframe produces expected visual vs full signatures
        lat = t.full((1, 24, 1, 4, 4), 0.5)
        aud = t.full((1, 32, 2, 4), 0.25)
        vis_ok, full_ok = h3._payload_sigs({
            "keyframes": [{"resolved_frame_index": 0, "latent": lat}],
            "refs": [{"kind": "video_audio", "latent": lat, "audio_latent": aud}],
        })
        assert vis_ok != full_ok
        assert vis_ok[0] == ((0, (1, 24, 1, 4, 4), lat.dtype),)
        assert vis_ok[1] == (("video", ((1, 24, 1, 4, 4), lat.dtype)),)
        assert full_ok[1] == (("video_audio", ((1, 24, 1, 4, 4), lat.dtype), ((1, 32, 2, 4), aud.dtype)),)

    with _modelpatcher_test_env() as env:
        _run_checks(env)

    # Mutations: dropping isinstance(r, dict) guard or id(...) disambiguation must turn checks red
    mut_no_dict_guard = _mutate_source(
        "qf_h3_modelpatcher",
        [('isinstance(r, dict) and r.get("kind") in ("audio", "video_audio")',
          'r.get("kind") in ("audio", "video_audio")')],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_no_dict_guard}) as env:
        _assert_raises((AttributeError, AssertionError), _run_checks, env)

    mut_kf_no_id = _mutate_source(
        "qf_h3_modelpatcher",
        [('kf_sig.append(("__non_dict__", type(e).__name__, id(e)))',
          'kf_sig.append(("__non_dict__", type(e).__name__))')],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_kf_no_id}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_ref_no_id = _mutate_source(
        "qf_h3_modelpatcher",
        [('marker = ("__non_dict__", type(r).__name__, id(r))',
          'marker = ("__non_dict__", type(r).__name__)')],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_ref_no_id}) as env:
        _assert_raises(AssertionError, _run_checks, env)


def test_ltx_ref_audio_cond_can_concat_and_concat():
    """C02-P/N/M: _LtxRefAudioCond accepts identical tokens, returns single dict, rejects mismatch."""
    def _run_checks(env):
        t = env.torch
        ltx = env.mods["qf_ltx_modelpatcher"]
        lib = env.FakeSessionLib()
        env.set_active_lib(lib)
        m = env.init_model(ltx.QFLTXAVModel, lib)
        tok = t.full((1, 4, 128), 0.25, dtype=t.float32)
        c0 = m._reference_audio_cond({"tokens": tok})
        c1 = m._reference_audio_cond({"tokens": tok.clone()})
        assert c0.can_concat(c1) is True
        res = c0.concat([c1])
        assert isinstance(res, dict) and t.equal(m._reference_audio_tokens(res), tok)

        c_diff_val = m._reference_audio_cond({"tokens": tok + 0.5})
        c_diff_dt = m._reference_audio_cond({"tokens": tok.to(dtype=t.float16)})
        assert c0.can_concat(c_diff_val) is False
        assert c0.can_concat(c_diff_dt) is False

    with _modelpatcher_test_env() as env:
        _run_checks(env)

    # C02-M: real compiled mutation on _LtxRefAudioCond.concat
    mut_concat = _mutate_source(
        "qf_ltx_modelpatcher",
        [("def concat(self, others):\n                    return self.cond",
          "def concat(self, others):\n                    return [self.cond] + [o.cond for o in others]")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_ltx_modelpatcher": mut_concat}) as env:
        _assert_raises(AssertionError, _run_checks, env)


def test_h3_image_payload_can_concat_and_concat():
    """C03-P/N/M: _H3ImagePayload respects cfg_parallel_enabled and refs/vision-range equality."""
    def _run_checks(env):
        t = env.torch
        h3i = env.mods["qf_h3_image_modelpatcher"]
        lib = env.FakeSessionLib()
        env.set_active_lib(lib)
        ref = t.full((1, 24, 1, 4, 4), 0.5)
        tags = t.tensor([1, 0, 1])

        m_2g = env.init_model(h3i.QFH3ImageModel, lib, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        out0 = m_2g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref}], minimax_token_tags=tags)
        out1 = m_2g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref.clone()}], minimax_token_tags=tags.clone())
        c0 = out0["minimax_payload"]
        c1 = out1["minimax_payload"]
        assert c0._qf_cfg_parallel_enabled is True
        assert c0._cached_vision_ranges is None
        assert getattr(c0.__init__, "__qf_console_safe__", False) is True
        assert getattr(c0.can_concat, "__qf_console_safe__", False) is True
        assert getattr(c0.concat, "__qf_console_safe__", False) is True
        assert getattr(c0._copy_with, "__qf_console_safe__", False) is True
        assert getattr(h3i._H3ImagePayload._tensors_equal, "__qf_console_safe__", False) is True
        orig_vr = h3i.qf_cond_select.token_tags_to_vision_ranges
        vr_calls = [0]

        def _count_vr(tags):
            vr_calls[0] += 1
            return orig_vr(tags)

        h3i.qf_cond_select.token_tags_to_vision_ranges = _count_vr
        try:
            assert c0.can_concat(c1) is True
            assert c0._cached_vision_ranges == ((1, 1),)
            assert vr_calls[0] == 2
            assert c0.can_concat(c1) is True
            assert vr_calls[0] == 2
            c0_proc = c0.process_cond(2)
            assert c0_proc._qf_cfg_parallel_enabled is True
            assert c0_proc._cached_vision_ranges == ((1, 1),)
            assert c0_proc.can_concat(c1) is True
            assert vr_calls[0] == 2
            c0_new = c0._copy_with(dict(c0.cond, text_token_tags=t.tensor([1, 1, 0])))
            assert c0_new._qf_cfg_parallel_enabled is True
            assert c0_new._cached_vision_ranges is None
            assert c0_new.can_concat(c1) is False
        finally:
            h3i.qf_cond_select.token_tags_to_vision_ranges = orig_vr
        assert isinstance(c0.concat([c1]), dict)

        out_uneven_same_vr = m_2g.extra_conds(
            cross_attn=t.ones((1, 6, 64)),
            minimax_refs=[{"kind": "image", "latent": ref.clone()}],
            minimax_token_tags=t.tensor([1, 0, 1, 1, 1]),
        )
        assert c0.can_concat(out_uneven_same_vr["minimax_payload"]) is True

        out_no_tags = m_2g.extra_conds(
            cross_attn=t.ones((1, 10, 64)),
            minimax_refs=[{"kind": "image", "latent": ref.clone()}],
        )
        out_all_text = m_2g.extra_conds(
            cross_attn=t.ones((1, 10, 64)),
            minimax_refs=[{"kind": "image", "latent": ref.clone()}],
            minimax_token_tags=t.tensor([1, 2, 3]),
        )
        assert out_no_tags["minimax_payload"].can_concat(out_all_text["minimax_payload"]) is True
        assert c0.can_concat(out_no_tags["minimax_payload"]) is False

        out_diff = m_2g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref + 0.5}], minimax_token_tags=tags)
        out_diff_tags = m_2g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref.clone()}], minimax_token_tags=t.tensor([1, 1, 0]))
        assert c0.can_concat(out_diff["minimax_payload"]) is False
        assert c0.can_concat(out_diff_tags["minimax_payload"]) is False

        m_1g = env.init_model(h3i.QFH3ImageModel, lib, parallel_cfg={"devices": [0], "strategy": "auto"})
        out_1g_a = m_1g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref}])
        out_1g_b = m_1g.extra_conds(cross_attn=t.ones((1, 10, 64)), minimax_refs=[{"kind": "image", "latent": ref.clone()}])
        assert out_1g_a["minimax_payload"]._qf_cfg_parallel_enabled is False
        assert out_1g_a["minimax_payload"].can_concat(out_1g_b["minimax_payload"]) is False

        # _tensors_equal tensor-vs-None & 1-elem-tensor-vs-int guards (never crash or equate)
        assert h3i._H3ImagePayload._tensors_equal(t.tensor([1.0, 2.0]), None) is False
        assert h3i._H3ImagePayload._tensors_equal(None, t.tensor([1.0, 2.0])) is False
        assert h3i._H3ImagePayload._tensors_equal(t.tensor([1.0]), 1) is False
        assert h3i._H3ImagePayload._tensors_equal(1, t.tensor([1.0])) is False
        assert h3i._H3ImagePayload._tensors_equal(None, None) is True

        # Dynamic CONDConstant base resolution
        orig_cc = h3i.comfy.conds.CONDConstant
        class _LateH3ICondConst(orig_cc):
            pass
        try:
            h3i.comfy.conds.CONDConstant = _LateH3ICondConst
            late_cls = h3i._get_h3_image_payload_cls()
            assert issubclass(late_cls, _LateH3ICondConst)
            assert isinstance(late_cls({}, cfg_parallel_enabled=True), _LateH3ICondConst)
            assert c0.can_concat(late_cls(c1.cond, cfg_parallel_enabled=True)) is True
            out_late = m_2g.extra_conds(
                cross_attn=t.ones((1, 10, 64)),
                minimax_refs=[{"kind": "image", "latent": ref.clone()}],
                minimax_token_tags=tags.clone(),
            )
            assert type(out_late["minimax_payload"]) is late_cls
            assert isinstance(out_late["minimax_payload"], _LateH3ICondConst)
            assert c0.can_concat(out_late["minimax_payload"]) is True
        finally:
            h3i.comfy.conds.CONDConstant = orig_cc

    with _modelpatcher_test_env() as env:
        _run_checks(env)

    # C03-M: real compiled mutations on _H3ImagePayload (drop vision-range check, drop concat dict return, drop _copy_with)
    mut_tags = _mutate_source(
        "qf_h3_image_modelpatcher",
        [("if self._vision_ranges() != other._vision_ranges():", "if False:")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_tags}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_copy_with = _mutate_source(
        "qf_h3_image_modelpatcher",
        [("copied = self.__class__(cond, cfg_parallel_enabled=self._qf_cfg_parallel_enabled)",
          "copied = self.__class__(cond)")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_copy_with}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_reshape = _mutate_source(
        "qf_cond_select",
        [('tl = tags.reshape(-1).tolist() if hasattr(tags, "reshape") else list(tags)',
          'tl = tags.view(-1).tolist() if hasattr(tags, "view") else list(tags)')],
    )
    with _modelpatcher_test_env(src_overrides={"qf_cond_select": mut_reshape}) as env:
        t_nc = env.torch
        nc = t_nc.tensor([[1, 0], [0, 1], [1, 1]]).transpose(0, 1)
        _assert_raises(RuntimeError, env.mods["qf_cond_select"].token_tags_to_vision_ranges, nc)

    mut_concat = _mutate_source(
        "qf_h3_image_modelpatcher",
        [("def concat(self, others):\n        return self.cond",
          "def concat(self, others):\n        return [self.cond] + [o.cond for o in others]")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_concat}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_teq = _mutate_source(
        "qf_h3_image_modelpatcher",
        [("if is_ten0 != is_ten1:\n            return False",
          "if False:\n            return False")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_teq}) as env:
        _assert_raises((RuntimeError, AssertionError, AttributeError), _run_checks, env)

    mut_csm = _mutate_source(
        "qf_h3_image_modelpatcher",
        [
            ("@qfe.console_safe_methods\nclass _H3ImagePayloadMixin:", "class _H3ImagePayloadMixin:"),
            ("        class _H3ImagePayload(_H3ImagePayloadMixin, base):",
             "        @qfe.console_safe_methods\n        class _H3ImagePayload(_H3ImagePayloadMixin, base):"),
        ],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_csm}) as env:
        _assert_raises(AssertionError, _run_checks, env)

    mut_dyn_payload = _mutate_source(
        "qf_h3_image_modelpatcher",
        [('out["minimax_payload"] = _get_h3_image_payload_cls()(',
          'out["minimax_payload"] = _H3ImagePayload(')],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_dyn_payload}) as env:
        _assert_raises(AssertionError, _run_checks, env)


def test_cfg_context_pairs_allowlist_and_auto_b2():
    """C04-P/N/M (TB-2 + R3-03): 44 allowlist, 0.0.30 gate, Step-0 pre-begin 1 begin (live _kf_keep), Step-3 reopen preserves _step_i & keys."""
    with _modelpatcher_test_env() as env:
        t = env.torch
        qfe = env.qfe
        qfmp = env.mods["qf_modelpatcher"]
        assert "cfg_context_pairs" in qfe.SESSION_OPTIONS_ALLOWLIST
        assert "ref_mask_flag" in qfe.SESSION_OPTIONS_ALLOWLIST
        assert "step_cache_diff_beta" in qfe.SESSION_OPTIONS_ALLOWLIST
        assert len(qfe.SESSION_OPTIONS_ALLOWLIST) == 50

        lib30 = env.FakeSessionLib(version_bytes=b"0.0.30")
        lib29 = env.FakeSessionLib(version_bytes=b"0.0.29")
        assert qfe.engine_supports_cfg_context_pairs(lib30) is True
        assert qfe.engine_supports_cfg_context_pairs(lib29) is False

        class _ConcreteImgWithAv(qfmp.QFImageSessionModel):
            _TAG = "TB2_AV"
            _SUPPORTS_COND_SELECT = False

            def _begin(self, x_group, ctx_group):
                self._kf_keep = [t.full((1, 16, 4, 4), 0.75)]
                av = [{"kind": "image", "latent_ptr": hex(self._kf_keep[0].data_ptr()), "latent_dims": [1, 16, 4, 4]}]
                opts = {**self.residency_opts(), "av_conds": av}
                self._open_native_session(self._TAG, (int(ctx_group.shape[0]), int(ctx_group.shape[1]), int(ctx_group.shape[2])), 0, 64, 64, opts)
                self._kf_keep = []

        env.set_active_lib(lib30)
        m = env.init_model(_ConcreteImgWithAv, lib30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        assert m._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is True
        assert m._can_cfg_parallel_b2(2, [1.0, 0.9], symmetric=True) is False
        m.set_parallel_config({"devices": [0, 1, 2], "strategy": "auto"})
        assert m._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is False
        m.set_parallel_config({"devices": [0, 1], "strategy": "auto"})

        x = t.full((2, 16, 8, 8), 0.25)
        ctx0 = t.randn((2, 77, 64), dtype=t.bfloat16)
        mask0 = t.zeros((2, 77), dtype=t.float32)
        mask0[0, :] = 1.0
        mask0[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.8, 0.5, 0.2, 0.0]), "uuids": ["uuid-pos", "uuid-neg"]}

        # Step 0: single session_begin with live _kf_keep & cfg_context_pairs
        m._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx0, transformer_options=topts, attention_mask=mask0)
        assert len(lib30.session_begins) == 1
        b0 = lib30.session_begins[0]
        assert b0["max_context_dims"][0] == 1 and b0["max_context_dims"][1] >= 89
        assert "cfg_context_pairs" in b0["opts"]
        assert int(b0["opts"]["av_conds"][0]["latent_ptr"], 16) in b0["kf_ptrs"]
        step0_kf_ptr = int(b0["opts"]["av_conds"][0]["latent_ptr"], 16)
        assert len(lib30.step_calls) == 1 and lib30.step_calls[0]["dims"][0] == 2
        key_pos_step0 = m._ctx_key_assigner.key("uuid-pos")

        # Advance step state to step 3 and trigger new unseen pair (S0'=60, S1'=20) -> fresh _kf_keep & preserve_step_state
        m._step_i = 3
        m._sess_denoise = 3
        ctx3 = t.randn((2, 60, 64), dtype=t.bfloat16)
        mask3 = t.zeros((2, 60), dtype=t.float32)
        mask3[0, :] = 1.0
        mask3[1, :20] = 1.0
        m._apply_model(x, t.tensor([0.2, 0.2]), c_crossattn=ctx3, transformer_options=topts, attention_mask=mask3)
        assert len(lib30.session_begins) == 2
        b3 = lib30.session_begins[1]
        step3_kf_ptr = int(b3["opts"]["av_conds"][0]["latent_ptr"], 16)
        assert step3_kf_ptr in b3["kf_ptrs"] and step3_kf_ptr != step0_kf_ptr
        assert m._step_i == 4 and m._sess_denoise == 4
        assert m._ctx_key_assigner.key("uuid-pos") == key_pos_step0

        # C04-N: old 0.0.29 engine serializes B=1x2 and never emits cfg_context_pairs; preserve_step_state=False resets _step_i
        env.set_active_lib(lib29)
        m29 = env.init_model(_ConcreteImgWithAv, lib29, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        resolve_calls_29 = [0]
        orig_res_29 = m29._resolve_b2_cfg_pair_inputs

        def _spy_res_29(*a, **kw):
            resolve_calls_29[0] += 1
            return orig_res_29(*a, **kw)

        m29._resolve_b2_cfg_pair_inputs = _spy_res_29
        m29._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx0, transformer_options=topts, attention_mask=mask0)
        assert len(lib29.step_calls) == 2
        assert resolve_calls_29[0] == 0
        assert "cfg_context_pairs" not in lib29.session_begins[0]["opts"]
        m._open_native_session("TB2_AV", (1, 89, 64), 0, 64, 64, {}, preserve_step_state=False)
        assert m._step_i == 0 and m._sess_denoise == 0

        # C04-N: _normalize_cfg_context_pairs strict extra-key & uint64/int32 upper-bound validation
        int32_max = (1 << 31) - 1
        ok_entry = {"pair_key": qfe.QF_UINT64_MAX, "seq0": int32_max, "seq1": 1, "key_b0": 0, "key_b1": qfe.QF_UINT64_MAX}
        norm_ok = qfe.validate_session_options({"cfg_context_pairs": [ok_entry]})
        assert norm_ok["cfg_context_pairs"] == [ok_entry]
        for bad_entry in (
            dict(ok_entry, extra=1),
            dict(ok_entry, pair_key=qfe.QF_UINT64_MAX + 1),
            dict(ok_entry, key_b0=qfe.QF_UINT64_MAX + 1),
            dict(ok_entry, key_b1=qfe.QF_UINT64_MAX + 1),
            dict(ok_entry, seq0=int32_max + 1),
            dict(ok_entry, seq1=int32_max + 1),
        ):
            _assert_raises(ValueError, qfe.validate_session_options, {"cfg_context_pairs": [bad_entry]})

        # C04-P: _trim_cfg_ctx_and_bias_row keeps full S for all-zero additive float mask, trims binary 0/1 mask containing 1.0
        row = t.randn((1, 77, 64), dtype=t.bfloat16)
        c_zero, b_zero = qfmp.QFSessionModelMixin._trim_cfg_ctx_and_bias_row(row, t.zeros(77, dtype=t.float32))
        assert tuple(c_zero.shape) == (1, 77, 64) and b_zero is None
        bin_am = t.zeros(77, dtype=t.float32)
        bin_am[:12] = 1.0
        c_bin, b_bin = qfmp.QFSessionModelMixin._trim_cfg_ctx_and_bias_row(row, bin_am)
        assert tuple(c_bin.shape) == (1, 12, 64) and b_bin is None

        # C04-P: Step-0 happy path calls _resolve_b2_cfg_pair_inputs exactly once
        lib30_once = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib30_once)
        m_once = env.init_model(_ConcreteImgWithAv, lib30_once, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        resolve_calls_30 = [0]
        orig_res_30 = m_once._resolve_b2_cfg_pair_inputs

        def _spy_res_30(*a, **kw):
            resolve_calls_30[0] += 1
            return orig_res_30(*a, **kw)

        m_once._resolve_b2_cfg_pair_inputs = _spy_res_30
        m_once._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx0, transformer_options=topts, attention_mask=mask0)
        assert resolve_calls_30[0] == 1

        # C04-N: Step-0 fallback atomically clears ALL _pending_cfg_* / _sess_cfg_* / _max_ctx_seq (incl. biases)
        lib_fb = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_fb)
        m_fb = env.init_model(
            env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model,
            lib_fb,
            extra_attrs={"_current_patcher": None, "_run_cond_groups": None},
        )
        m_fb._pending_cfg_begin_biases = [{"cfg_context_key": 1, "bias": [-0.5] * 10}]
        m_fb._pending_cfg_begin_bias_digests = {1: b"stale"}
        m_fb._pending_cfg_keep_keys = True
        m_fb._sess_cfg_pairs = {(10, 5, 1, 2): 1048577}
        m_fb._sess_cfg_biases = {1: [-0.5] * 10}
        m_fb._sess_cfg_bias_digests = {1: b"stale"}
        resolve_calls_fb = [0]
        orig_res_fb = m_fb._resolve_b2_cfg_pair_inputs

        def _spy_res_fb(*a, **kw):
            resolve_calls_fb[0] += 1
            return orig_res_fb(*a, **kw)

        m_fb._resolve_b2_cfg_pair_inputs = _spy_res_fb
        m_fb._apply_model(
            x, t.tensor([1.0, 1.0]), c_crossattn=ctx0, transformer_options=topts, attention_mask=mask0,
            ref_latents=[t.full((2, 16, 4, 4), 0.5)], image_slots=[[2], [4]],
        )
        assert resolve_calls_fb[0] == 1
        assert m_fb._pending_cfg_begin_biases is None
        assert m_fb._pending_cfg_begin_bias_digests is None
        assert m_fb._pending_cfg_keep_keys is False
        assert m_fb._sess_cfg_pairs == {} and m_fb._sess_cfg_biases == {}
        assert m_fb._max_ctx_seq <= 77
        assert "context_attention_biases" not in lib_fb.session_begins[0]["opts"]
        assert "cfg_context_pairs" not in lib_fb.session_begins[0]["opts"]
        assert all(c["dims"][0] == 1 for c in lib_fb.step_refs_calls)

        # C04-N: _open_native_session never injects pending biases on 0.0.29
        env.set_active_lib(lib29)
        m29_b = env.init_model(_ConcreteImgWithAv, lib29, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        m29_b._pending_cfg_begin_biases = [{"cfg_context_key": 1, "bias": [-1.0] * 4}]
        m29_b._open_native_session("TB2_AV", (1, 77, 64), 0, 64, 64, {})
        assert "context_attention_biases" not in lib29.session_begins[-1]["opts"]

        # C04-N: 64-pair cap causes _dispatch_cfg_parallel_b2 to return False without reopen
        m._sess_cfg_pairs = {(i + 1, 1, 1, 2): qfe._CFG_PAIR_KEY_BASE + i + 1 for i in range(qfe._MAX_CFG_CONTEXT_PAIRS)}
        m._bound_cfg_pairs = dict(m._sess_cfg_pairs)
        reopen_calls = [0]
        assert m._dispatch_cfg_parallel_b2(
            x, t.empty_like(x), ctx3, 0.2, 4, x.device,
            transformer_options=topts, kwargs={"attention_mask": mask3},
            sig_vals=[0.2, 0.2], trim_by_mask=True,
            reopen_begin_fn=lambda: reopen_calls.__setitem__(0, reopen_calls[0] + 1),
        ) is False
        assert reopen_calls[0] == 0

    # C04-M: real compiled mutations for extra-key check, all-zero float mask, bias gating, and supports_pairs gate
    mut_extra = _mutate_source(
        "qf_engine",
        [("extra = sorted(repr(k) for k in entry if k not in req_keys_set)", "extra = []")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_engine": mut_extra}) as env:
        _assert_raises(
            AssertionError,
            lambda: _assert_raises(
                ValueError, env.qfe.validate_session_options,
                {"cfg_context_pairs": [{"pair_key": 1048577, "seq0": 4, "seq1": 2, "key_b0": 1, "key_b1": 2, "extra": 1}]},
            ),
        )

    mut_zero_mask = _mutate_source(
        "qf_modelpatcher",
        [("if bool((am_cpu == 0.0).all().item()):\n                return ctx_row.contiguous(), None",
          "if bool((am_cpu == 0.0).all().item()):\n                active = am_cpu != 0.0")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_zero_mask}) as env:
        c_bad, _b_bad = env.mods["qf_modelpatcher"].QFSessionModelMixin._trim_cfg_ctx_and_bias_row(
            env.torch.randn((1, 77, 64), dtype=env.torch.bfloat16),
            env.torch.zeros(77, dtype=env.torch.float32),
        )
        assert tuple(c_bad.shape) != (1, 77, 64)

    mut_bias_gate = _mutate_source(
        "qf_modelpatcher",
        [("if pending_biases and supports_pairs:", "if pending_biases:")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_bias_gate}) as env:
        lib29m = env.FakeSessionLib(version_bytes=b"0.0.29")
        env.set_active_lib(lib29m)
        mm = env.init_model(env.mods["qf_modelpatcher"].QFImageSessionModel, lib29m, extra_attrs={"_TAG": "MUT"})
        mm._pending_cfg_begin_biases = [{"cfg_context_key": 1, "bias": [-1.0] * 4}]
        mm._open_native_session("MUT", (1, 77, 64), 0, 64, 64, {})
        assert "context_attention_biases" in lib29m.session_begins[-1]["opts"]

    mut_pairs_gate = _mutate_source(
        "qf_modelpatcher",
        [("if not self._engine_supports_cfg_context_pairs():\n            return False\n\n        parsed = pre_parsed",
          "if False:\n            return False\n\n        parsed = pre_parsed")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_pairs_gate}) as env:
        lib29g = env.FakeSessionLib(version_bytes=b"0.0.29")
        env.set_active_lib(lib29g)
        mg = env.init_model(env.mods["qf_modelpatcher"].QFImageSessionModel, lib29g, extra_attrs={"_TAG": "MUTG"})
        calls_g = [0]
        orig_g = mg._resolve_b2_cfg_pair_inputs
        mg._resolve_b2_cfg_pair_inputs = lambda *a, **kw: (calls_g.__setitem__(0, calls_g[0] + 1) or orig_g(*a, **kw))
        mg._dispatch_cfg_parallel_b2(
            env.torch.full((2, 16, 8, 8), 0.25), env.torch.empty((2, 16, 8, 8)),
            env.torch.randn((2, 77, 64), dtype=env.torch.bfloat16), 1.0, 0, env.torch.device("cpu"),
            transformer_options={"sample_sigmas": env.torch.tensor([1.0, 0.0]), "uuids": ["a", "b"]},
            kwargs={"attention_mask": env.torch.zeros((2, 77), dtype=env.torch.float32)},
            sig_vals=[1.0, 1.0], trim_by_mask=True,
        )
        assert calls_g[0] > 0


def test_video_families_unequal_len_cfg_parallel_b2():
    """C05-P/N/M: QFH3Model, QFLTXAVModel, and QFWan22A14BModel run unequal-len B=2, mid-run reopen, 64-cap fallback, and real mutations."""
    def _run_h3_video(env):
        t = env.torch
        qfe = env.qfe
        h3 = env.mods["qf_h3_modelpatcher"]
        ctx = t.randn((2, 77, 64), dtype=t.float32)
        mask = t.zeros((2, 77), dtype=t.float32)
        mask[0, :] = 1.0
        mask[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["v-pos", "v-neg"], "cond_or_uncond": [0, 1]}
        lib_h3 = env.FakeSessionLib(version_bytes=b"0.0.30", supports_track6=True)
        env.set_active_lib(lib_h3)
        m_h3 = env.init_model(h3.QFH3Model, lib_h3, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_audio_enhance": False})
        x_h3_v = t.full((2, 24, 2, 4, 4), 0.25)
        x_h3_a = t.full((2, 32, 2, 4), 0.25)
        kf_h3 = t.full((1, 24, 1, 4, 4), 0.5)
        payload = {"keyframes": [{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf_h3}]}
        m_h3._apply_model(env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, minimax_payload=payload)
        assert len(lib_h3.session_begins) == 1
        assert lib_h3.session_begins[0]["max_context_dims"][0] == 1 and lib_h3.session_begins[0]["max_context_dims"][1] >= 89
        assert "cfg_context_pairs" in lib_h3.session_begins[0]["opts"]
        assert int(lib_h3.session_begins[0]["opts"]["av_conds"][0]["latent_ptr"], 16) in lib_h3.session_begins[0]["kf_ptrs"]
        assert len(lib_h3.step_av_calls) == 1 and lib_h3.step_av_calls[0]["vid_dims"][0] == 2
        key_pos = m_h3._ctx_key_assigner.key("v-pos")

        # Mid-run reopen on unseen unequal-len pair preserves _step_i & keys
        ctx2 = t.randn((2, 60, 64), dtype=t.float32)
        mask2 = t.zeros((2, 60), dtype=t.float32)
        mask2[0, :] = 1.0
        mask2[1, :20] = 1.0
        m_h3._apply_model(env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([0.5, 0.5]), c_crossattn=ctx2, transformer_options=topts, attention_mask=mask2, minimax_payload=payload)
        assert len(lib_h3.session_begins) == 2 and m_h3._step_i == 2 and m_h3._sess_denoise == 2
        assert m_h3._ctx_key_assigner.key("v-pos") == key_pos
        assert lib_h3.step_av_calls[-1]["vid_dims"][0] == 2

        # 64-pair cap: reg_fn returns None -> MUST fall back to serial B=1x2 without reopening
        m_h3._sess_cfg_pairs = {(i + 1, 1, 1, 2): qfe._CFG_PAIR_KEY_BASE + i + 1 for i in range(qfe._MAX_CFG_CONTEXT_PAIRS)}
        m_h3._bound_cfg_pairs = dict(m_h3._sess_cfg_pairs)
        mask_cap = t.zeros((2, 77), dtype=t.float32)
        mask_cap[0, :] = 1.0
        mask_cap[1, :30] = 1.0
        begins_pre = len(lib_h3.session_begins)
        steps_pre = len(lib_h3.step_av_calls)
        m_h3._apply_model(env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([0.2, 0.2]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask_cap, minimax_payload=payload)
        assert len(lib_h3.session_begins) == begins_pre
        assert len(lib_h3.step_av_calls) == steps_pre + 2
        assert all(c["vid_dims"][0] == 1 for c in lib_h3.step_av_calls[steps_pre:])

    def _run_ltx_video(env):
        t = env.torch
        qfe = env.qfe
        ltx = env.mods["qf_ltx_modelpatcher"]
        ctx = t.randn((2, 77, 64), dtype=t.float32)
        mask = t.zeros((2, 77), dtype=t.float32)
        mask[0, :] = 1.0
        mask[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["v-pos", "v-neg"], "cond_or_uncond": [0, 1]}
        lib_ltx = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_ltx)
        m_ltx = env.init_model(ltx.QFLTXAVModel, lib_ltx, extra_attrs={"_TAG": "LTX", "_fps": 24.0, "_num_frames": 9, "_ctx_unprocessed": True, "_audio_reference": None, "_audio_reference_bound": False, "_audio_reference_begin_failed": False})
        ref_aud = {"tokens": t.full((1, 4, 128), 0.5)}
        x_ltx = env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25)))
        m_ltx._apply_model(x_ltx, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, frame_rate=24.0, ref_audio=ref_aud)
        assert len(lib_ltx.session_begins) == 1
        assert lib_ltx.session_begins[0]["max_context_dims"][0] == 1 and lib_ltx.session_begins[0]["max_context_dims"][1] >= 89
        assert "cfg_context_pairs" in lib_ltx.session_begins[0]["opts"]
        assert len(lib_ltx.step_av_calls) == 1
        key_pos = m_ltx._ctx_key_assigner.key("v-pos")

        # Mid-run reopen on unseen unequal-len pair preserves _step_i & keys
        ctx2 = t.randn((2, 60, 64), dtype=t.float32)
        mask2 = t.zeros((2, 60), dtype=t.float32)
        mask2[0, :] = 1.0
        mask2[1, :20] = 1.0
        m_ltx._apply_model(x_ltx, t.tensor([0.5, 0.5]), c_crossattn=ctx2, transformer_options=topts, attention_mask=mask2, frame_rate=24.0, ref_audio=ref_aud)
        assert len(lib_ltx.session_begins) == 2 and m_ltx._step_i == 2 and m_ltx._sess_denoise == 2
        assert m_ltx._ctx_key_assigner.key("v-pos") == key_pos
        assert lib_ltx.step_av_calls[-1]["vid_dims"][0] == 2

        # 64-pair cap: reg_fn returns None -> MUST fall back to serial B=1x2 without reopening
        m_ltx._sess_cfg_pairs = {(i + 1, 1, 1, 2): qfe._CFG_PAIR_KEY_BASE + i + 1 for i in range(qfe._MAX_CFG_CONTEXT_PAIRS)}
        m_ltx._bound_cfg_pairs = dict(m_ltx._sess_cfg_pairs)
        mask_cap = t.zeros((2, 77), dtype=t.float32)
        mask_cap[0, :] = 1.0
        mask_cap[1, :30] = 1.0
        begins_pre = len(lib_ltx.session_begins)
        steps_pre = len(lib_ltx.step_av_calls)
        m_ltx._apply_model(x_ltx, t.tensor([0.2, 0.2]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask_cap, frame_rate=24.0, ref_audio=ref_aud)
        assert len(lib_ltx.session_begins) == begins_pre
        assert len(lib_ltx.step_av_calls) == steps_pre + 2
        assert all(c["vid_dims"][0] == 1 for c in lib_ltx.step_av_calls[steps_pre:])

    with _modelpatcher_test_env() as env:
        t = env.torch
        h3 = env.mods["qf_h3_modelpatcher"]
        wan = env.mods["qf_wan_modelpatcher"]

        ctx = t.randn((2, 77, 64), dtype=t.float32)
        mask = t.zeros((2, 77), dtype=t.float32)
        mask[0, :] = 1.0
        mask[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["v-pos", "v-neg"], "cond_or_uncond": [0, 1]}
        x_h3_v = t.full((2, 24, 2, 4, 4), 0.25)
        x_h3_a = t.full((2, 32, 2, 4), 0.25)

        # 1) QFH3Model with av_conds/_kf_keep + mid-run reopen + 64-cap fallback
        _run_h3_video(env)

        # C05-N: _run_seen_audio_split=True or 0.0.29 forces 2 serial calls
        lib_h3_split = env.FakeSessionLib(version_bytes=b"0.0.30", supports_track6=True)
        env.set_active_lib(lib_h3_split)
        m_h3_split = env.init_model(h3.QFH3Model, lib_h3_split, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_run_seen_audio_split": True})
        m_h3_split._apply_model(env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask)
        assert len(lib_h3_split.step_av_calls) == 2

        lib_h3_29 = env.FakeSessionLib(version_bytes=b"0.0.29", supports_track6=True)
        env.set_active_lib(lib_h3_29)
        m_h3_29 = env.init_model(h3.QFH3Model, lib_h3_29, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5})
        m_h3_29._apply_model(env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask)
        assert len(lib_h3_29.step_av_calls) == 2
        assert "cfg_context_pairs" not in lib_h3_29.session_begins[0]["opts"]

        # 2) QFLTXAVModel with ref_audio + mid-run reopen + 64-cap fallback
        _run_ltx_video(env)

        # 3) QFWan22A14BModel
        lib_wan = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_wan)
        m_wan = env.init_model(wan.QFWan22A14BModel, lib_wan, extra_attrs={"_TAG": "WAN22_A14B", "_wan_variant": "t2v", "_manifest": {}, "_in_channels": 16, "_latent_channels": 16, "_out_channels": 16, "_concat_mask_channels": 0, "_run_rope_options": None, "_pending_frame_t_scale": None})
        m_wan._apply_model(t.full((2, 16, 2, 4, 4), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask)
        assert len(lib_wan.session_begins) == 1
        assert lib_wan.session_begins[0]["max_context_dims"][0] == 1 and lib_wan.session_begins[0]["max_context_dims"][1] >= 89
        assert "cfg_context_pairs" in lib_wan.session_begins[0]["opts"]
        assert len(lib_wan.step_calls) == 1 and lib_wan.step_calls[0]["dims"][0] == 2

    # C05-M: real compiled mutations (drop supports_pairs override; drop reg is None guard in shared AV helper)
    mut_h3_sym = _mutate_source(
        "qf_h3_modelpatcher",
        [("(supports_pairs or (ctx_len_sym and am_sym))", "(ctx_len_sym and am_sym)")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_h3_sym}) as env:
        _assert_raises(AssertionError, _run_h3_video, env)

    mut_reg_guard = _mutate_source(
        "qf_modelpatcher",
        [("if reg is None:\n                return None", "if False:\n                return None")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_reg_guard}) as env:
        _assert_raises(AssertionError, _run_h3_video, env)
        _assert_raises(AssertionError, _run_ltx_video, env)


def test_base_image_models_5_cfg_parallel_b2():
    """C06-P/N/M: All 5 QFImageSessionModel subclasses run unequal-len B=2 in 1 step; QwenImage21 validates B=2 image_slots."""
    with _modelpatcher_test_env() as env:
        t = env.torch
        specs = (
            ("qf_krea2_modelpatcher", "QFKrea2Model", {}),
            ("qf_flux2_modelpatcher", "QFFlux2Model", {"_guidance_embed": False, "_default_guidance": 1.0, "_target_text_len": 512, "_rope_scale_min": 0.25, "_rope_scale_max": 4.0, "_run_guidance": None, "_run_rope_options": None, "_run_ref_latents_method": None}),
            ("qf_flux3_modelpatcher", "QFFlux3Model", {"_flow_map": {}, "_min_sigmas_len": 2, "_max_sigmas_len": 256, "_sample_sigmas": None}),
            ("qf_qwenimage21_modelpatcher", "QFQwenImage21Model", {"_current_patcher": None, "_run_cond_groups": None}),
            ("qf_zimage_modelpatcher", "QFZImageModel", {"_ref_patch_size": 2}),
        )
        x = t.full((2, 16, 8, 8), 0.25)
        ctx = t.randn((2, 77, 64), dtype=t.bfloat16)
        mask = t.zeros((2, 77), dtype=t.float32)
        mask[0, :] = 1.0
        mask[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["i-pos", "i-neg"]}

        for mod_key, cls_name, extras in specs:
            lib = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib)
            cls = getattr(env.mods[mod_key], cls_name)
            m = env.init_model(cls, lib, extra_attrs=extras)
            m._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask)
            assert len(lib.session_begins) == 1, cls_name
            assert "cfg_context_pairs" in lib.session_begins[0]["opts"], cls_name
            assert len(lib.step_calls) == 1 and lib.step_calls[0]["dims"][0] == 2, cls_name

        # QwenImage21 B=2 step_refs + image_slots <= min(S0=77, S1=12)
        lib_q21 = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_q21)
        m_q21 = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_q21, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
        ref_b2 = [t.full((2, 16, 4, 4), 0.5)]
        m_q21._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, ref_latents=ref_b2, image_slots=[4, 8])
        assert len(lib_q21.step_refs_calls) == 1 and lib_q21.step_refs_calls[0]["dims"][0] == 2

        # C06-N: inconsistent or out-of-bounds image_slots fall back safely to serial B=1x2 without B=2 request
        for bad_slots in ([[2], [4]], [20]):
            lib_bad = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_bad)
            m_bad = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_bad, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
            m_bad._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, ref_latents=ref_b2, image_slots=bad_slots)
            assert all(c["dims"][0] == 1 for c in lib_bad.step_refs_calls)

        # CI-CR #1: unified group_b == 1 image_slots normalization across flat, nested, tuple, tensor, 0D-tensor list, and len-1 broadcast
        ref_2x = [t.full((2, 16, 4, 4), 0.5), t.full((2, 16, 4, 4), 0.25)]
        for slots_in, expected_g0, expected_g1 in (
            ([3, 7], [3, 7], [3, 7]),
            ((3, 7), [3, 7], [3, 7]),
            ([[2, 5], [4, 9]], [2, 5], [4, 9]),
            ([[5, 6]], [5, 6], [5, 6]),
            ([t.tensor(5), t.tensor(6)], [5, 6], [5, 6]),
            (t.tensor([3, 7]), [3, 7], [3, 7]),
            (t.tensor([[2, 5], [4, 9]]), [2, 5], [4, 9]),
            (t.tensor([[5, 6]]), [5, 6], [5, 6]),
        ):
            lib_g1 = env.FakeSessionLib(version_bytes=b"0.0.29")
            env.set_active_lib(lib_g1)
            m_g1 = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_g1, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
            m_g1._apply_model(x, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, ref_latents=ref_2x, image_slots=slots_in)
            assert len(lib_g1.step_refs_calls) == 2, slots_in
            assert lib_g1.step_refs_calls[0]["image_slots"] == expected_g0, (slots_in, lib_g1.step_refs_calls[0]["image_slots"])
            assert lib_g1.step_refs_calls[1]["image_slots"] == expected_g1, (slots_in, lib_g1.step_refs_calls[1]["image_slots"])
        # Out-of-range 2D tensor row count (2 rows for batch=3) and 3D tensor fail closed in group_b == 1
        lib_3d = env.FakeSessionLib(version_bytes=b"0.0.29")
        env.set_active_lib(lib_3d)
        m_3d = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_3d, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
        _assert_raises(
            RuntimeError,
            m_3d._apply_model,
            x, t.tensor([1.0, 1.0]),
            c_crossattn=ctx, transformer_options=topts, attention_mask=mask,
            ref_latents=ref_2x, image_slots=t.zeros((2, 2, 2), dtype=t.int64),
            match="invalid image_slots",
        )
        lib_oor = env.FakeSessionLib(version_bytes=b"0.0.29")
        env.set_active_lib(lib_oor)
        m_oor = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_oor, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
        _assert_raises(
            RuntimeError,
            m_oor._apply_model,
            t.full((3, 16, 8, 8), 0.25), t.tensor([1.0, 1.0, 1.0]),
            c_crossattn=t.randn((3, 77, 64), dtype=t.bfloat16),
            transformer_options={"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["a", "b", "c"]},
            ref_latents=[t.full((3, 16, 4, 4), 0.5)],
            image_slots=t.tensor([[2], [4]]),
            match="does not cover batch group",
        )
        # B=2 compat also handles [torch.tensor(5), torch.tensor(6)] and len-1 nested [[5, 6]] cleanly
        assert m_q21._validate_b2_image_slots_compat({"image_slots": [t.tensor(5), t.tensor(6)]}, 77, 12) == (True, [5, 6])
        assert m_q21._validate_b2_image_slots_compat({"image_slots": [[5, 6]]}, 77, 12) == (True, [5, 6])

    # C06-M: real compiled mutation disabling _validate_b2_image_slots_compat equality/bounds checks
    mut_slots = _mutate_source(
        "qf_modelpatcher",
        [
            ("if r0 != r1:\n                return False, None", "if False:\n                return False, None"),
            ("if val < 0 or val > min_seq:\n                return False, None", "if False:\n                return False, None"),
        ],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_slots}) as env:
        lib_m = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_m)
        m_m = env.init_model(env.mods["qf_qwenimage21_modelpatcher"].QFQwenImage21Model, lib_m, extra_attrs={"_current_patcher": None, "_run_cond_groups": None})
        assert m_m._validate_b2_image_slots_compat({"image_slots": [[2], [4]]}, 77, 12)[0] is True
        assert m_m._validate_b2_image_slots_compat({"image_slots": [20]}, 77, 12)[0] is True


def test_overriding_image_models_5_cfg_parallel_b2():
    """C07-P/N/M: All 5 overriding image models run cold Step-0 B=2 via 1 engine call + negative guards."""
    with _modelpatcher_test_env() as env:
        t = env.torch
        ctx = t.randn((2, 77, 64), dtype=t.bfloat16)
        mask = t.zeros((2, 77), dtype=t.float32)
        mask[0, :] = 1.0
        mask[1, :12] = 1.0
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["o-pos", "o-neg"]}

        # 1) QFH3ImageModel cold 5D [2,24,1,7,7] with av_conds/_kf_keep
        lib_h3i = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_h3i)
        m_h3i = env.init_model(env.mods["qf_h3_image_modelpatcher"].QFH3ImageModel, lib_h3i, extra_attrs={"_latent_channels": 24, "_TAG": "MINIMAX_H3_IMAGE"})
        ref5d = t.full((1, 24, 1, 4, 4), 0.5)
        out_h3i = m_h3i._apply_model(
            t.full((2, 24, 1, 7, 7), 0.25),
            t.tensor([1.0, 1.0]),
            c_crossattn=ctx,
            transformer_options=topts,
            attention_mask=mask,
            minimax_payload={"refs": [{"kind": "image", "latent": ref5d}]},
        )
        assert tuple(out_h3i.shape) == (2, 24, 1, 7, 7)
        assert len(lib_h3i.session_begins) == 1
        assert int(lib_h3i.session_begins[0]["opts"]["av_conds"][0]["latent_ptr"], 16) in lib_h3i.session_begins[0]["kf_ptrs"]
        assert len(lib_h3i.step_calls) == 1 and lib_h3i.step_calls[0]["dims"][0] == 2

        # C07-N: 1-GPU B=2 and B=3 refused on QFH3ImageModel
        m_h3i_1g = env.init_model(env.mods["qf_h3_image_modelpatcher"].QFH3ImageModel, lib_h3i, parallel_cfg={"devices": [0], "strategy": "auto"}, extra_attrs={"_latent_channels": 24, "_TAG": "MINIMAX_H3_IMAGE"})
        _assert_raises(RuntimeError, m_h3i_1g._apply_model, t.full((2, 24, 1, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts)
        _assert_raises(RuntimeError, m_h3i._apply_model, t.full((3, 24, 1, 8, 8), 0.25), t.tensor([1.0, 1.0, 1.0]), c_crossattn=t.randn((3, 77, 64), dtype=t.bfloat16), transformer_options=topts)

        # 2) QFFibo2Model with step_refs B=2
        lib_fb = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_fb)
        m_fb = env.init_model(env.mods["qf_fibo2_modelpatcher"].QFFibo2Model, lib_fb, extra_attrs={"_expected_context_dim": 64, "_min_engine_version": "0.0.24", "_manifest": {}, "_rope_scale_min": 0.25, "_rope_scale_max": 4.0, "_sess_max_ctx_seq": 0, "_run_rope_options": None})
        m_fb._apply_model(t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask, ref_latents=[t.full((2, 16, 4, 4), 0.5)])
        assert len(lib_fb.session_begins) == 1 and len(lib_fb.step_refs_calls) == 1 and lib_fb.step_refs_calls[0]["dims"][0] == 2

        # 3) QFIdeogram46Model positive + mixed [Tensor, None] negative fallback
        lib_id = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_id)
        m_id = env.init_model(env.mods["qf_ideogram46_modelpatcher"].QFIdeogram46Model, lib_id, extra_attrs={"_ref_patch_size": 2, "_assistant_prompt_tokens": 0, "_attn_backend": "auto"})
        m_id._apply_model(t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mask)
        assert len(lib_id.session_begins) == 1 and len(lib_id.step_calls) == 1 and lib_id.step_calls[0]["dims"][0] == 2

        lib_id_mix = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_id_mix)
        m_id_mix = env.init_model(env.mods["qf_ideogram46_modelpatcher"].QFIdeogram46Model, lib_id_mix, extra_attrs={"_ref_patch_size": 2, "_assistant_prompt_tokens": 0, "_attn_backend": "auto"})
        mix_mask = t.zeros((2, 77), dtype=t.float32)
        mix_mask[0, :20] = 1.0
        m_id_mix._apply_model(t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, attention_mask=mix_mask)
        assert len(lib_id_mix.step_calls) == 2

        # 4) QFMossImageModel & 5) QFQwenImageModel with independent dual float biases -> registered to key_b0 / key_b1
        float_bias = t.zeros((2, 77), dtype=t.float32)
        float_bias[0, :40] = -0.25
        float_bias[1, :15] = -1.5
        for mod_key, cls_name, x_in, extras in (
            ("qf_moss_modelpatcher", "QFMossImageModel", t.full((2, 16, 8, 8), 0.25), {"_in_channels": 16, "_run_ref_latents_method": None, "_run_rope_options": None}),
            ("qf_qwen_image_modelpatcher", "QFQwenImageModel", t.full((2, 16, 1, 8, 8), 0.25), {"_ref_patch_size": 2, "_manifest": {}, "_max_ctx_biases": 64, "_max_ctx_bias_len": 4096, "_default_ref_method": "index", "_use_additional_t_cond": False, "_zero_cond_t": False, "_run_additional_t_cond": None, "_bound_additional_t_cond": None, "_run_ref_latents_method": None}),
        ):
            lib_b = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_b)
            m_b = env.init_model(getattr(env.mods[mod_key], cls_name), lib_b, extra_attrs=extras)
            kw_b = {"context_attention_bias": float_bias} if cls_name == "QFMossImageModel" else {"attention_mask": float_bias}
            m_b._apply_model(x_in, t.tensor([1.0, 1.0]), c_crossattn=ctx, transformer_options=topts, **kw_b)
            assert len(lib_b.session_begins) == 1, cls_name
            assert len(lib_b.step_calls) == 1 and lib_b.step_calls[0]["dims"][0] == 2, cls_name
            biases = lib_b.session_begins[0]["opts"].get("context_attention_biases") or []
            assert len(biases) == 2 and biases[0]["bias"] != biases[1]["bias"], cls_name

        # C07-M: real compiled mutations on QFH3ImageModel allow_b2 & QFIdeogram46Model symmetric_ctx
        mut_h3i = _mutate_source(
            "qf_h3_image_modelpatcher",
            [("or not (batch_x == 1 or (batch_x == 2 and allow_b2))", "or batch_x != 1")],
        )
        with _modelpatcher_test_env(src_overrides={"qf_h3_image_modelpatcher": mut_h3i}) as env_m:
            t_m = env_m.torch
            lib_m = env_m.FakeSessionLib(version_bytes=b"0.0.30")
            env_m.set_active_lib(lib_m)
            m_m = env_m.init_model(env_m.mods["qf_h3_image_modelpatcher"].QFH3ImageModel, lib_m, extra_attrs={"_latent_channels": 24, "_TAG": "MINIMAX_H3_IMAGE"})
            _assert_raises(
                RuntimeError, m_m._apply_model,
                t_m.full((2, 24, 1, 7, 7), 0.25), t_m.tensor([1.0, 1.0]),
                c_crossattn=t_m.randn((2, 77, 64), dtype=t_m.bfloat16),
                transformer_options={"sample_sigmas": t_m.tensor([1.0, 0.5, 0.0]), "uuids": ["o-pos", "o-neg"]},
                attention_mask=mask,
                minimax_payload={"refs": [{"kind": "image", "latent": t_m.full((1, 24, 1, 4, 4), 0.5)}]},
            )

        mut_id = _mutate_source(
            "qf_ideogram46_modelpatcher",
            [("symmetric_ctx = both_tensor or both_none", "symmetric_ctx = batch == 2")],
        )
        mut_mp_mix = _mutate_source(
            "qf_modelpatcher",
            [("elif c0 is None or c1 is None:\n                return None", "elif False:\n                return None")],
        )
        with _modelpatcher_test_env(
            src_overrides={"qf_ideogram46_modelpatcher": mut_id, "qf_modelpatcher": mut_mp_mix}
        ) as env_id:
            t_id = env_id.torch
            lib_idm = env_id.FakeSessionLib(version_bytes=b"0.0.30")
            env_id.set_active_lib(lib_idm)
            m_idm = env_id.init_model(env_id.mods["qf_ideogram46_modelpatcher"].QFIdeogram46Model, lib_idm, extra_attrs={"_ref_patch_size": 2, "_assistant_prompt_tokens": 0, "_attn_backend": "auto"})
            mix_m = t_id.zeros((2, 77), dtype=t_id.float32)
            mix_m[0, :20] = 1.0

            def _check_mix():
                m_idm._apply_model(
                    t_id.full((2, 16, 8, 8), 0.25), t_id.tensor([1.0, 1.0]),
                    c_crossattn=t_id.randn((2, 77, 64), dtype=t_id.bfloat16),
                    transformer_options={"sample_sigmas": t_id.tensor([1.0, 0.5, 0.0]), "uuids": ["o-pos", "o-neg"]},
                    attention_mask=mix_m,
                )
                assert len(lib_idm.step_calls) == 2

            _assert_raises(AttributeError, _check_mix, match="contiguous")


def test_uneven_cfg_crossattn_cond_and_serial_slicing():
    """Uneven-length cfg_parallel B=2 wrappers across all 13 families, lazy zero-side-effect gate, warnings, recovery, and compiled mutations."""
    import logging

    class _CapHandler(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.WARNING)
            self.msgs = []

        def emit(self, record):
            self.msgs.append(record.getMessage())

    def _run_core(env):
        t = env.torch
        qfe = env.qfe
        qfmp = env.mods["qf_modelpatcher"]
        h3 = env.mods["qf_h3_modelpatcher"]
        h3i = env.mods["qf_h3_image_modelpatcher"]
        wan = env.mods["qf_wan_modelpatcher"]
        fb2 = env.mods["qf_fibo2_modelpatcher"]
        flx2 = env.mods["qf_flux2_modelpatcher"]
        flx3 = env.mods["qf_flux3_modelpatcher"]
        zimg = env.mods["qf_zimage_modelpatcher"]
        id46 = env.mods["qf_ideogram46_modelpatcher"]
        moss = env.mods["qf_moss_modelpatcher"]
        qwen = env.mods["qf_qwen_image_modelpatcher"]
        ltx = env.mods["qf_ltx_modelpatcher"]

        # 1) _QFCfgCrossAttnCond + _QFCfgCtxLensCond direct unit checks (pos/neg/reverse/equal/exact-type/B>=2)
        pos = t.ones((1, 482, 64), dtype=t.bfloat16)
        pos[0, 481, :] = 0.0  # legitimate trailing zero token
        neg = t.full((1, 284, 64), 2.0, dtype=t.bfloat16)
        neg[0, 283, :] = 0.0
        cw_pos = qfmp._QFCfgCrossAttnCond(pos)
        cw_neg = qfmp._QFCfgCrossAttnCond(neg)
        assert isinstance(cw_pos, env.CONDRegular)
        assert cw_pos.can_concat(cw_neg) is True
        assert cw_pos.can_concat(env.CONDRegular(neg)) is True
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((1, 482, 64), dtype=t.bfloat16))) is True

        # Exact CONDRegular check: CONDConstant (subclass of CONDRegular!) and CONDCrossAttn MUST be rejected
        class _CONDCrossAttn(env.CONDRegular):
            pass

        assert issubclass(env.CONDConstant, env.CONDRegular)
        assert cw_pos.can_concat(env.CONDConstant(neg)) is False
        assert cw_pos.can_concat(_CONDCrossAttn(neg)) is False
        # Negatives: mismatched D, dtype, ndim, B!=1, seq==0, non-tensor
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((1, 284, 32), dtype=t.bfloat16))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((1, 284, 64), dtype=t.float32))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((284, 64), dtype=t.bfloat16))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((2, 284, 64), dtype=t.bfloat16))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((0, 284, 64), dtype=t.bfloat16))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((1, 0, 64), dtype=t.bfloat16))) is False
        assert cw_pos.can_concat(qfmp._QFCfgCrossAttnCond("not-a-tensor")) is False

        # batch_size >= 2 equal-length and unequal-length (v0.0.30 O4 B_lat>1 CFG>1) compatibility
        b2_a = t.ones((2, 16, 64), dtype=t.bfloat16)
        b2_b = t.full((2, 16, 64), 3.0, dtype=t.bfloat16)
        cw_b2 = qfmp._QFCfgCrossAttnCond(b2_a)
        assert cw_b2.can_concat(qfmp._QFCfgCrossAttnCond(b2_b)) is True
        assert cw_b2.can_concat(env.CONDRegular(b2_b)) is True
        assert cw_b2.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((2, 12, 64), dtype=t.bfloat16))) is True
        assert cw_b2.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((1, 16, 64), dtype=t.bfloat16))) is False
        assert cw_b2.can_concat(qfmp._QFCfgCrossAttnCond(t.ones((2, 16, 64), dtype=t.float32))) is False
        cat_b2 = cw_b2.concat([env.CONDRegular(b2_b)])
        assert tuple(cat_b2.shape) == (4, 16, 64)
        cat_b2_uneven = cw_b2.concat([qfmp._QFCfgCrossAttnCond(t.ones((2, 12, 64), dtype=t.bfloat16))])
        assert tuple(cat_b2_uneven.shape) == (4, 16, 64)

        # Dynamic base class resolution when comfy.conds is absent then loaded later
        orig_conds = getattr(qfmp.comfy, "conds", None)
        try:
            qfmp.comfy.conds = None
            stub_base = qfmp._get_cond_regular_base()
            assert stub_base is qfmp._StubCondBase
            stub_ca = qfmp._get_cfg_crossattn_cond_cls()(pos)
            assert stub_ca.size() == [1, 482, 64]
            assert stub_ca.process_cond(2).cond is pos
            assert stub_ca.can_concat(stub_ca._copy_with(neg)) is True

            class _LateCONDRegular:
                def __init__(self, cond):
                    self.cond = cond

                def can_concat(self, _other):
                    return True

            qfmp.comfy.conds = type("_LateConds", (), {"CONDRegular": _LateCONDRegular, "CONDConstant": _LateCONDRegular})()
            late_ca = qfmp._get_cfg_crossattn_cond_cls()(pos)
            assert isinstance(late_ca, _LateCONDRegular)
            assert late_ca.can_concat(_LateCONDRegular(neg)) is True
        finally:
            qfmp.comfy.conds = orig_conds

        cat_pn = cw_pos.concat([cw_neg])
        assert isinstance(cat_pn, t.Tensor) and tuple(cat_pn.shape) == (2, 482, 64)
        assert t.equal(cat_pn[0:1], pos)
        assert t.equal(cat_pn[1:2, :284, :], neg)
        assert bool((cat_pn[1:2, 284:, :] == 0).all().item()) is True

        cat_np = cw_neg.concat([cw_pos])
        assert tuple(cat_np.shape) == (2, 482, 64)
        assert t.equal(cat_np[0:1, :284, :], neg)
        assert bool((cat_np[0:1, 284:, :] == 0).all().item()) is True
        assert t.equal(cat_np[1:2], pos)

        eq_b = qfmp._QFCfgCrossAttnCond(t.full((1, 284, 64), 3.0, dtype=t.bfloat16))
        cat_eq = cw_neg.concat([eq_b])
        assert tuple(cat_eq.shape) == (2, 284, 64)
        assert t.equal(cat_eq[0:1], neg) and t.equal(cat_eq[1:2], eq_b.cond)

        ln_pos = qfmp._QFCfgCtxLensCond(482)
        ln_neg = qfmp._QFCfgCtxLensCond(284)
        assert isinstance(ln_pos, env.CONDConstant)
        assert ln_pos.can_concat(ln_neg) is True
        assert ln_pos.can_concat(env.CONDConstant(284)) is False
        assert ln_pos.concat([ln_neg]) == (482, 284)
        assert ln_neg.concat([ln_pos]) == (284, 482)
        assert qfmp._QFCfgCtxLensCond((10, 20)).concat([qfmp._QFCfgCtxLensCond(30)]) == (10, 20, 30)
        for bad_type in (True, False, "482", 1.5, None, (482, False), (482, "284")):
            _assert_raises(TypeError, qfmp._QFCfgCtxLensCond, bad_type)
        for bad_val in (0, -1, (), [], (482, 0), (482, -5)):
            _assert_raises(ValueError, qfmp._QFCfgCtxLensCond, bad_val)

        # 2) _make_cfg_crossattn_cond gating + ZERO side-effect QFLazyEngine (never calls load_lib!)
        lib_30 = env.FakeSessionLib(version_bytes=b"0.0.30", supports_track6=True)
        lib_29 = env.FakeSessionLib(version_bytes=b"0.0.29", supports_track6=True)
        env.set_active_lib(lib_30)
        for strat in ("auto", "cfg_parallel", "hybrid_cfg_sp"):
            m_ok = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": strat})
            wrapped = m_ok._make_cfg_crossattn_cond(pos)
            assert set(wrapped.keys()) == {"c_crossattn", "_qf_cfg_ctx_lens"}
            assert isinstance(wrapped["c_crossattn"], qfmp._QFCfgCrossAttnCond)
            assert isinstance(wrapped["_qf_cfg_ctx_lens"], qfmp._QFCfgCtxLensCond)
            assert wrapped["_qf_cfg_ctx_lens"].cond == 482
        for bad_cfg, bad_lib, bad_ctx in (
            ({"devices": [0], "strategy": "auto"}, lib_30, pos),
            ({"devices": [0, 1, 2], "strategy": "auto"}, lib_30, pos),
            ({"devices": [0, 1], "strategy": "ulysses_sp"}, lib_30, pos),
            ({"devices": [0, 1], "strategy": "auto"}, lib_29, pos),
            ({"devices": [0, 1], "strategy": "auto"}, lib_30, t.ones((2, 482, 64), dtype=t.bfloat16)),
        ):
            m_bad = env.init_model(qfmp.QFImageSessionModel, bad_lib, parallel_cfg=bad_cfg)
            plain = m_bad._make_cfg_crossattn_cond(bad_ctx)
            assert set(plain.keys()) == {"c_crossattn"}
            assert type(plain["c_crossattn"]) is env.CONDRegular

        orig_global_lib = getattr(qfe, "_LIB", None)
        orig_load_lib = qfe.load_lib
        load_calls = [0]

        def _forbid_load_lib(**_kw):
            load_calls[0] += 1
            raise AssertionError("extra_conds must NOT call qfe.load_lib")

        qfe.load_lib = _forbid_load_lib
        try:
            qfe._LIB = None
            lazy_eng = qfmp.QFLazyEngine(lambda: (_ for _ in ()).throw(AssertionError("must not materialize")))
            for strat in ("auto", "cfg_parallel", "hybrid_cfg_sp"):
                m_lazy = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": strat})
                m_lazy._qf = lazy_eng
                w_lazy = m_lazy._make_cfg_crossattn_cond(pos)
                assert set(w_lazy.keys()) == {"c_crossattn", "_qf_cfg_ctx_lens"}
                assert lazy_eng._real is None
            for bad_cfg in (
                {"devices": [0], "strategy": "auto"},
                {"devices": [0, 1, 2], "strategy": "auto"},
                {"devices": [0, 1], "strategy": "ulysses_sp"},
            ):
                m_lazy_bad = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg=bad_cfg)
                m_lazy_bad._qf = lazy_eng
                plain_lazy = m_lazy_bad._make_cfg_crossattn_cond(pos)
                assert set(plain_lazy.keys()) == {"c_crossattn"}
                assert type(plain_lazy["c_crossattn"]) is env.CONDRegular
            qfe._LIB = lib_30
            m_lazy_30 = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
            m_lazy_30._qf = lazy_eng
            assert set(m_lazy_30._make_cfg_crossattn_cond(pos).keys()) == {"c_crossattn", "_qf_cfg_ctx_lens"}
            qfe._LIB = lib_29
            m_lazy_29 = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
            m_lazy_29._qf = lazy_eng
            assert set(m_lazy_29._make_cfg_crossattn_cond(pos).keys()) == {"c_crossattn"}
            # Dead QFLazyEngine (_real is not None and _real.xfm is None) MUST NOT materialize
            dead_eng = qfmp.QFLazyEngine(lambda: (_ for _ in ()).throw(AssertionError("dead lazy must not materialize")))
            dead_eng._real = types.SimpleNamespace(xfm=None)
            qfe._LIB = lib_30
            m_dead_30 = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
            m_dead_30._qf = dead_eng
            assert set(m_dead_30._make_cfg_crossattn_cond(pos).keys()) == {"c_crossattn", "_qf_cfg_ctx_lens"}
            qfe._LIB = lib_29
            m_dead_29 = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
            m_dead_29._qf = dead_eng
            assert set(m_dead_29._make_cfg_crossattn_cond(pos).keys()) == {"c_crossattn"}
            qfe._LIB = None
            assert set(m_dead_30._make_cfg_crossattn_cond(pos).keys()) == {"c_crossattn", "_qf_cfg_ctx_lens"}
            assert dead_eng._real.xfm is None
            assert load_calls[0] == 0
        finally:
            qfe._LIB = orig_global_lib
            qfe.load_lib = orig_load_lib

        # 3) _slice_ctx_row + _resolve_b2_cfg_pair_inputs validation, warnings, short am, 1D/(1,S), nan/posinf
        cap = _CapHandler()
        qfmp._log.addHandler(cap)
        try:
            for bad_l in (482, (482, 284, 100), (True, 284), (0, 284), (-1, 284), (999, 284), "bad"):
                cap.msgs.clear()
                sl = qfmp.QFSessionModelMixin._slice_ctx_row(cat_pn, 0, {"_qf_cfg_ctx_lens": bad_l})
                assert tuple(sl.shape) == (1, 482, 64)
                assert any("ignoring malformed _qf_cfg_ctx_lens" in msg for msg in cap.msgs), (bad_l, cap.msgs)
            assert tuple(qfmp.QFSessionModelMixin._slice_ctx_row(pos, 0, {"_qf_cfg_ctx_lens": 284}).shape) == (1, 284, 64)
            assert tuple(qfmp.QFSessionModelMixin._slice_ctx_row(cat_pn, 1, {"_qf_cfg_ctx_lens": (284,)}).shape) == (1, 284, 64)

            m_res = env.init_model(qfmp.QFImageSessionModel, lib_30, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
            p_ok = m_res._resolve_b2_cfg_pair_inputs(cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284)}, trim_by_mask=True)
            assert p_ok is not None and p_ok[-2:] == (482, 284)
            assert t.equal(p_ok[0], pos) and t.equal(p_ok[1], neg)
            am_pad = t.ones((2, 482), dtype=t.float32)
            am_pad[1, 200:] = 0.0
            p_am = m_res._resolve_b2_cfg_pair_inputs(
                cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": am_pad}, trim_by_mask=True
            )
            assert p_am is not None and p_am[-2:] == (482, 200) and p_am[4] is None and p_am[5] is None
            am_1d = t.ones((482,), dtype=t.float32)
            am_1d[250:] = 0.0
            p_1d = m_res._resolve_b2_cfg_pair_inputs(
                cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": am_1d}, trim_by_mask=True
            )
            assert p_1d is not None and p_1d[-2:] == (250, 250)
            am_b1 = t.ones((1, 482), dtype=t.float32)
            am_b1[0, 260:] = 0.0
            p_b1 = m_res._resolve_b2_cfg_pair_inputs(
                cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": am_b1}, trim_by_mask=True
            )
            assert p_b1 is not None and p_b1[-2:] == (260, 260)
            # Asymmetric short attention_mask MUST refuse B=2 symmetrically with warning
            for short_am in (
                t.ones((2, 300), dtype=t.float32),
                t.ones((2, 200), dtype=t.float32),
                t.ones((300,), dtype=t.float32),
                t.ones((1, 300), dtype=t.float32),
            ):
                cap.msgs.clear()
                assert m_res._resolve_b2_cfg_pair_inputs(
                    cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": short_am}, trim_by_mask=True
                ) is None
                assert any("refusing B=2 CFG-parallel pair" in msg for msg in cap.msgs), cap.msgs
            # nan / posinf masks MUST refuse B=2
            for bad_val in (float("nan"), float("inf")):
                am_nf = t.ones((2, 482), dtype=t.float32)
                am_nf[1, 10] = bad_val
                assert m_res._resolve_b2_cfg_pair_inputs(
                    cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": am_nf}, trim_by_mask=True
                ) is None
            am_hole = t.ones((2, 482), dtype=t.float32)
            am_hole[1, 50] = 0.0
            am_hole[1, 200:] = 0.0
            p_hole = m_res._resolve_b2_cfg_pair_inputs(
                cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284), "attention_mask": am_hole}, trim_by_mask=True
            )
            assert p_hole is not None and p_hole[-2:] == (482, 200) and p_hole[5] is not None and len(p_hole[5]) == 200 and p_hole[5][50] < 0.0
            for bad_lens in ((0, 284), (True, 284), (999, 284), (482,)):
                cap.msgs.clear()
                p_fb = m_res._resolve_b2_cfg_pair_inputs(cat_pn, {}, {"_qf_cfg_ctx_lens": bad_lens}, trim_by_mask=False)
                assert p_fb is not None and p_fb[-2:] == (482, 482)
                assert any("ignoring malformed _qf_cfg_ctx_lens" in msg for msg in cap.msgs), (bad_lens, cap.msgs)
            # ctx.shape[0] == 1 with 2-element _qf_cfg_ctx_lens MUST warn & ignore
            cap.msgs.clear()
            p_b1_lens = m_res._resolve_b2_cfg_pair_inputs(pos, {}, {"_qf_cfg_ctx_lens": (482, 284)}, trim_by_mask=False)
            assert p_b1_lens is not None and p_b1_lens[-2:] == (482, 482)
            assert any("ignoring malformed _qf_cfg_ctx_lens" in msg for msg in cap.msgs), cap.msgs
            # Matching bias_pair with used_ctx_lens succeeds; length mismatch MUST refuse & warn symmetrically
            p_bias_ok = m_res._resolve_b2_cfg_pair_inputs(
                cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284)},
                bias_pair=([0.0] * 482, [0.0] * 284), trim_by_mask=False,
            )
            assert p_bias_ok is not None and p_bias_ok[-2:] == (482, 284)
            assert len(p_bias_ok[4]) == 482 and len(p_bias_ok[5]) == 284
            for bad_bp in (([0.0] * 482, [0.0] * 482), ([0.0] * 10, [0.0] * 284)):
                cap.msgs.clear()
                assert m_res._resolve_b2_cfg_pair_inputs(
                    cat_pn, {}, {"_qf_cfg_ctx_lens": (482, 284)}, bias_pair=bad_bp, trim_by_mask=False,
                ) is None
                assert any("bias lengths" in msg for msg in cap.msgs), (bad_bp, cap.msgs)
        finally:
            qfmp._log.removeHandler(cap)

        # 4) End-to-end QFH3Model uneven-length I2VA B=2 (482 vs 284) & reversed (284 vs 482) + asym Step-0 sig_vals
        x_h3_v = t.full((2, 24, 2, 4, 4), 0.25)
        x_h3_a = t.full((2, 32, 2, 4), 0.25)
        kf_h3 = t.full((1, 24, 1, 4, 4), 0.5)
        tags_pos = t.cat([t.zeros(16, dtype=t.long), t.ones(466, dtype=t.long)])
        tags_neg = t.cat([t.zeros(16, dtype=t.long), t.ones(268, dtype=t.long)])
        topts = {"sample_sigmas": t.tensor([1.0, 0.5, 0.0]), "uuids": ["h3-pos", "h3-neg"], "cond_or_uncond": [0, 1]}
        for label, c_a, tg_a, c_b, tg_b, exp_pair in (
            ("fwd", pos, tags_pos, neg, tags_neg, (482, 284)),
            ("rev", neg, tags_neg, pos, tags_pos, (284, 482)),
        ):
            lib_h3 = env.FakeSessionLib(version_bytes=b"0.0.30", supports_track6=True)
            env.set_active_lib(lib_h3)
            m_h3 = env.init_model(h3.QFH3Model, lib_h3, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_audio_enhance": False})
            shared_noise = t.full((1, 24, 2, 4, 4), 0.25)
            out_a = m_h3.extra_conds(noise=shared_noise, cross_attn=c_a, minimax_keyframes=[{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf_h3}], minimax_token_tags=tg_a)
            out_b = m_h3.extra_conds(noise=shared_noise, cross_attn=c_b, minimax_keyframes=[{"frame_idx": 0, "resolved_frame_index": 0, "latent": kf_h3.clone()}], minimax_token_tags=tg_b)
            assert out_a["c_crossattn"].can_concat(out_b["c_crossattn"]) is True
            assert out_a["_qf_cfg_ctx_lens"].can_concat(out_b["_qf_cfg_ctx_lens"]) is True
            assert out_a["minimax_payload"].can_concat(out_b["minimax_payload"]) is True
            ctx_b2 = out_a["c_crossattn"].concat([out_b["c_crossattn"]])
            lens_b2 = out_a["_qf_cfg_ctx_lens"].concat([out_b["_qf_cfg_ctx_lens"]])
            pl_b2 = out_a["minimax_payload"].concat([out_b["minimax_payload"]])
            assert lens_b2 == exp_pair
            begins = []
            vis = []
            orig_begin = m_h3._begin
            orig_exec = m_h3._execute_av_group_step
            m_h3._begin = lambda xv, xa, v, av_payload=None: (begins.append(v.clone()), orig_begin(xv, xa, v, av_payload=av_payload))[1]
            m_h3._execute_av_group_step = lambda **kw: (vis.append(kw["vi"].clone()), orig_exec(**kw))[1]
            m_h3._apply_model(
                env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]),
                c_crossattn=ctx_b2, transformer_options=topts, _qf_cfg_ctx_lens=lens_b2, minimax_payload=pl_b2,
            )
            assert len(begins) == 1 and tuple(begins[0].shape) == (1, exp_pair[0], 64), label
            assert t.equal(begins[0], c_a), label
            pair_opt = lib_h3.session_begins[0]["opts"]["cfg_context_pairs"][0]
            assert (pair_opt["seq0"], pair_opt["seq1"]) == exp_pair, label
            assert len(lib_h3.step_av_calls) == 1 and lib_h3.step_av_calls[0]["vid_dims"][0] == 2, label
            assert tuple(vis[0].shape) == (1, 766, 64), label
            assert t.equal(vis[0][:, :exp_pair[0], :], c_a) and t.equal(vis[0][:, exp_pair[0]:, :], c_b), label

        lib_h3_asym = env.FakeSessionLib(version_bytes=b"0.0.30", supports_track6=True)
        env.set_active_lib(lib_h3_asym)
        m_h3_asym = env.init_model(h3.QFH3Model, lib_h3_asym, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_audio_enhance": False})
        m_h3_asym._apply_model(
            env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 0.5]),
            c_crossattn=cat_pn, transformer_options=topts, _qf_cfg_ctx_lens=(482, 284),
        )
        assert "cfg_context_pairs" not in lib_h3_asym.session_begins[0]["opts"]
        assert lib_h3_asym.session_begins[0]["max_context_dims"][1] == 482
        assert len(lib_h3_asym.step_av_calls) == 2

        # 5) Serial B=1 fallback slicing (including lazy qfe._LIB=None -> lib_29 materialization!)
        lib_ser = env.FakeSessionLib(version_bytes=b"0.0.29", supports_track6=True)
        env.set_active_lib(lib_ser)
        m_h3s = env.init_model(h3.QFH3Model, lib_ser, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_audio_enhance": False})
        ser_b, ser_v = [], []
        orig_sb, orig_se = m_h3s._begin, m_h3s._execute_av_group_step
        m_h3s._begin = lambda xv, xa, v, av_payload=None: (ser_b.append(v.clone()), orig_sb(xv, xa, v, av_payload=av_payload))[1]
        m_h3s._execute_av_group_step = lambda **kw: (ser_v.append(kw["vi"].clone()), orig_se(**kw))[1]
        m_h3s._apply_model(
            env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]),
            c_crossattn=cat_pn, transformer_options=topts, _qf_cfg_ctx_lens=(482, 284),
        )
        assert len(ser_b) == 1 and t.equal(ser_b[0], pos)
        assert len(ser_v) == 2 and t.equal(ser_v[0], pos) and t.equal(ser_v[1], neg)

        m_ltx_29 = env.init_model(ltx.QFLTXAVModel, lib_ser, extra_attrs={"_TAG": "LTX", "_fps": 24.0, "_num_frames": 9, "_ctx_unprocessed": True, "_audio_reference": None, "_audio_reference_bound": False, "_audio_reference_begin_failed": False})
        lx_b, lx_v = [], []
        orig_lb, orig_le = m_ltx_29._begin, m_ltx_29._execute_av_group_step
        m_ltx_29._begin = lambda x0, v0: (lx_b.append(v0.clone()), orig_lb(x0, v0))[1]
        m_ltx_29._execute_av_group_step = lambda **kw: (lx_v.append(kw["vi"].clone()), orig_le(**kw))[1]
        m_ltx_29._apply_model(
            env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25))),
            t.tensor([1.0, 1.0]), c_crossattn=cat_pn, transformer_options=topts,
            _qf_cfg_ctx_lens=(482, 284), frame_rate=24.0,
        )
        assert len(lx_b) == 1 and t.equal(lx_b[0], pos)
        assert len(lx_v) == 2 and t.equal(lx_v[0], pos) and t.equal(lx_v[1], neg)

        m_imgs = env.init_model(qfmp.QFImageSessionModel, lib_ser, parallel_cfg={"devices": [0], "strategy": "auto"})
        img_b, img_c = [], []
        orig_ib, orig_id = m_imgs._begin, m_imgs._denoise_group
        m_imgs._begin = lambda xg, cg: (img_b.append(cg.clone()), orig_ib(xg, cg))[1]
        m_imgs._denoise_group = lambda p, i, xi, ci, kw, si, ck: (img_c.append(ci.clone()), orig_id(p, i, xi, ci, kw, si, ck))[1]
        m_imgs._apply_model(
            t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]),
            c_crossattn=cat_pn, transformer_options=topts, _qf_cfg_ctx_lens=(482, 284),
        )
        assert len(img_b) == 1 and t.equal(img_b[0], pos)
        assert len(img_c) == 2 and t.equal(img_c[0], pos) and t.equal(img_c[1], neg)

        m_h3is = env.init_model(h3i.QFH3ImageModel, lib_ser, parallel_cfg={"devices": [0, 1], "strategy": "auto"})
        hi_b, hi_c = [], []
        orig_hb, orig_hd = m_h3is._begin, m_h3is._denoise_group
        m_h3is._begin = lambda xg, cg: (hi_b.append(cg.clone()), orig_hb(xg, cg))[1]
        m_h3is._denoise_group = lambda p, i, xi, ci, kw, si, ck: (hi_c.append(ci.clone()), orig_hd(p, i, xi, ci, kw, si, ck))[1]
        m_h3is._apply_model(
            t.full((2, 24, 1, 8, 8), 0.25), t.tensor([1.0, 0.5]),
            c_crossattn=cat_pn, transformer_options=topts, _qf_cfg_ctx_lens=(482, 284),
        )
        assert len(hi_b) == 1 and t.equal(hi_b[0], pos)
        assert len(hi_c) == 2 and t.equal(hi_c[0], pos) and t.equal(hi_c[1], neg)

        # 6) All remaining families: extra_conds -> process_cond -> concat -> _apply_model (uneven B=2)
        def _concat_pair(m, kw0, kw1):
            o0 = m.extra_conds(**kw0)
            o1 = m.extra_conds(**kw1)
            assert o0["c_crossattn"].can_concat(o1["c_crossattn"]) is True
            assert o0["_qf_cfg_ctx_lens"].can_concat(o1["_qf_cfg_ctx_lens"]) is True
            ca = o0["c_crossattn"].concat([o1["c_crossattn"]])
            ln = o0["_qf_cfg_ctx_lens"].concat([o1["_qf_cfg_ctx_lens"]])
            extra = {"_qf_cfg_ctx_lens": ln}
            if "minimax_payload" in o0:
                p0 = o0["minimax_payload"].process_cond(2)
                p1 = o1["minimax_payload"].process_cond(2)
                assert p0.can_concat(p1) is True
                extra["minimax_payload"] = p0.concat([p1])
            return ca, extra

        # QFH3ImageModel (verifies _copy_with preserves _qf_cfg_parallel_enabled across process_cond!)
        lib_h3i = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_h3i)
        m_h3i = env.init_model(h3i.QFH3ImageModel, lib_h3i, extra_attrs={"_latent_channels": 24, "_TAG": "MINIMAX_H3_IMAGE"})
        ref5d = t.full((1, 24, 1, 4, 4), 0.5)
        ca_h3i, ex_h3i = _concat_pair(
            m_h3i,
            {"noise": t.full((1, 24, 1, 8, 8), 0.25), "cross_attn": pos, "minimax_refs": [{"kind": "image", "latent": ref5d}], "minimax_token_tags": tags_pos},
            {"noise": t.full((1, 24, 1, 8, 8), 0.25), "cross_attn": neg, "minimax_refs": [{"kind": "image", "latent": ref5d.clone()}], "minimax_token_tags": tags_neg},
        )
        m_h3i._apply_model(t.full((2, 24, 1, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ca_h3i, transformer_options=topts, **ex_h3i)
        assert len(lib_h3i.step_calls) == 1 and lib_h3i.step_calls[0]["dims"][0] == 2
        assert (lib_h3i.session_begins[0]["opts"]["cfg_context_pairs"][0]["seq0"], lib_h3i.session_begins[0]["opts"]["cfg_context_pairs"][0]["seq1"]) == (482, 284)

        # QFWan22A14BModel & QFWan22TI2VModel
        for cls_w, extras_w in (
            (wan.QFWan22A14BModel, {"_TAG": "WAN22_A14B", "_wan_variant": "t2v", "_manifest": {}, "_in_channels": 16, "_latent_channels": 16, "_out_channels": 16, "_concat_mask_channels": 0, "_run_rope_options": None, "_pending_frame_t_scale": None}),
            (wan.QFWan22TI2VModel, {"_TAG": "WAN22_TI2V", "_wan_variant": "ti2v", "_manifest": {}, "_in_channels": 48, "_latent_channels": 48, "_out_channels": 48, "_concat_mask_channels": 0, "_run_rope_options": None, "_pending_frame_t_scale": None}),
        ):
            lib_w = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_w)
            m_w = env.init_model(cls_w, lib_w, extra_attrs=extras_w)
            ca_w, ex_w = _concat_pair(m_w, {"cross_attn": pos}, {"cross_attn": neg})
            m_w._apply_model(t.full((2, extras_w["_in_channels"], 2, 4, 4), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ca_w, transformer_options=topts, **ex_w)
            assert len(lib_w.step_calls) == 1 and lib_w.step_calls[0]["dims"][0] == 2
            pair_w = lib_w.session_begins[0]["opts"]["cfg_context_pairs"][0]
            assert (pair_w["seq0"], pair_w["seq1"]) == (482, 284), cls_w.__name__

        # QFFibo2Model: eff_max covers s0+s1 AND invalid step_refs pre-check skips cfg_context_pairs
        lib_fb = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_fb)
        fb_extras = {"_expected_context_dim": 64, "_min_engine_version": "0.0.24", "_manifest": {}, "_rope_scale_min": 0.25, "_rope_scale_max": 4.0, "_sess_max_ctx_seq": 0, "_run_rope_options": None}
        m_fb = env.init_model(fb2.QFFibo2Model, lib_fb, extra_attrs=fb_extras)
        ca_fb, ex_fb = _concat_pair(m_fb, {"cross_attn": pos}, {"cross_attn": neg})
        m_fb._apply_model(t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]), c_crossattn=ca_fb, transformer_options=topts, **ex_fb)
        assert len(lib_fb.step_calls) == 1 and lib_fb.step_calls[0]["dims"][0] == 2
        assert m_fb._sess_max_ctx_seq == 766 and m_fb._max_ctx_seq == 766

        lib_fb_badref = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_fb_badref)
        m_fb_badref = env.init_model(fb2.QFFibo2Model, lib_fb_badref, extra_attrs=dict(fb_extras))
        m_fb_badref._apply_model(
            t.full((2, 16, 8, 8), 0.25), t.tensor([1.0, 1.0]),
            c_crossattn=ca_fb, transformer_options=topts,
            ref_latents=[t.full((3, 16, 4, 4), 0.5)], **ex_fb,
        )
        assert "cfg_context_pairs" not in lib_fb_badref.session_begins[0]["opts"]
        assert lib_fb_badref.session_begins[0]["max_context_dims"][1] == 482
        assert len(lib_fb_badref.step_refs_calls) == 2

        # QFFlux2Model, QFFlux3Model, QFZImageModel, QFIdeogram46Model, QFMossImageModel, QFQwenImageModel
        for mod_cls, x_shape, extras_m, guard_kw in (
            (flx2.QFFlux2Model, (2, 16, 8, 8), {"_guidance_embed": False, "_default_guidance": 1.0, "_target_text_len": 128, "_rope_scale_min": 0.25, "_rope_scale_max": 4.0, "_run_guidance": None, "_run_rope_options": None, "_run_ref_latents_method": None}, None),
            (flx3.QFFlux3Model, (2, 16, 8, 8), {"_flow_map": {}, "_min_sigmas_len": 2, "_max_sigmas_len": 256, "_sample_sigmas": None}, None),
            (zimg.QFZImageModel, (2, 16, 8, 8), {"_ref_patch_size": 2}, None),
            (id46.QFIdeogram46Model, (2, 16, 8, 8), {"_ref_patch_size": 2, "_assistant_prompt_tokens": 0, "_attn_backend": "auto"}, {"attention_mask": t.tensor([[1.0] * 400 + [0.0] * 82])}),
            (moss.QFMossImageModel, (2, 16, 8, 8), {"_in_channels": 16, "_run_ref_latents_method": None, "_run_rope_options": None}, {"context_attention_bias": t.full((1, 482), -0.5)}),
            (qwen.QFQwenImageModel, (2, 16, 1, 8, 8), {"_ref_patch_size": 2, "_manifest": {}, "_max_ctx_biases": 64, "_max_ctx_bias_len": 4096, "_default_ref_method": "index", "_use_additional_t_cond": False, "_zero_cond_t": False, "_run_additional_t_cond": None, "_bound_additional_t_cond": None, "_run_ref_latents_method": None}, {"context_attention_bias": t.full((1, 482), -0.5)}),
        ):
            lib_f = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_f)
            m_f = env.init_model(mod_cls, lib_f, extra_attrs=extras_m)
            ca_f, ex_f = _concat_pair(m_f, {"cross_attn": pos}, {"cross_attn": neg})
            m_f._apply_model(t.full(x_shape, 0.25), t.tensor([1.0, 1.0]), c_crossattn=ca_f, transformer_options=topts, **ex_f)
            assert len(lib_f.step_calls) == 1 and lib_f.step_calls[0]["dims"][0] == 2, mod_cls.__name__
            pair_f = lib_f.session_begins[0]["opts"]["cfg_context_pairs"][0]
            assert (pair_f["seq0"], pair_f["seq1"]) == (482, 284), mod_cls.__name__
            if guard_kw is not None:
                guarded = m_f.extra_conds(cross_attn=pos, **guard_kw)
                assert "_qf_cfg_ctx_lens" not in guarded, mod_cls.__name__
                assert type(guarded["c_crossattn"]) is env.CONDRegular, mod_cls.__name__

        # QFLTXAVModel: no mask -> wrapped & uneven B=2; with mask -> CONDRegular; asym Step-0 sig_vals
        lib_lx = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_lx)
        lx_extras = {"_TAG": "LTX", "_fps": 24.0, "_num_frames": 9, "_ctx_unprocessed": True, "_audio_reference": None, "_audio_reference_bound": False, "_audio_reference_begin_failed": False}
        m_lx = env.init_model(ltx.QFLTXAVModel, lib_lx, extra_attrs=lx_extras)
        ca_lx, ex_lx = _concat_pair(
            m_lx,
            {"cross_attn": pos, "frame_rate": 24.0, "unprocessed_ltxav_embeds": True},
            {"cross_attn": neg, "frame_rate": 24.0, "unprocessed_ltxav_embeds": True},
        )
        m_lx._apply_model(
            env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25))),
            t.tensor([1.0, 1.0]), c_crossattn=ca_lx, transformer_options=topts, frame_rate=24.0, **ex_lx,
        )
        assert len(lib_lx.step_av_calls) == 1 and lib_lx.step_av_calls[0]["vid_dims"][0] == 2
        pair_lx = lib_lx.session_begins[0]["opts"]["cfg_context_pairs"][0]
        assert (pair_lx["seq0"], pair_lx["seq1"]) == (482, 284)
        lx_guarded = m_lx.extra_conds(cross_attn=pos, frame_rate=24.0, attention_mask=t.ones((1, 482)))
        assert "_qf_cfg_ctx_lens" not in lx_guarded and type(lx_guarded["c_crossattn"]) is env.CONDRegular

        lib_lx_asym = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_lx_asym)
        m_lx_asym = env.init_model(ltx.QFLTXAVModel, lib_lx_asym, extra_attrs=dict(lx_extras))
        m_lx_asym._apply_model(
            env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25))),
            t.tensor([1.0, 0.5]), c_crossattn=cat_pn, transformer_options=topts,
            _qf_cfg_ctx_lens=(482, 284), frame_rate=24.0,
        )
        assert "cfg_context_pairs" not in lib_lx_asym.session_begins[0]["opts"]
        assert lib_lx_asym.session_begins[0]["max_context_dims"][1] == 482
        assert len(lib_lx_asym.step_av_calls) == 2

        # Non-CFG batch=2, cond_or_uncond=[0] (targets_per_group=2) must NOT inflate max_context_dims to s0+s1
        lib_lx_tpg = env.FakeSessionLib(version_bytes=b"0.0.30")
        env.set_active_lib(lib_lx_tpg)
        m_lx_tpg = env.init_model(ltx.QFLTXAVModel, lib_lx_tpg, extra_attrs=dict(lx_extras))
        m_lx_tpg._apply_model(
            env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25))),
            t.tensor([1.0, 1.0]), c_crossattn=cat_pn,
            transformer_options={**topts, "cond_or_uncond": [0], "uuids": ["p"]},
            _qf_cfg_ctx_lens=(482, 284), frame_rate=24.0,
        )
        assert "cfg_context_pairs" not in lib_lx_tpg.session_begins[0]["opts"]
        assert lib_lx_tpg.session_begins[0]["max_context_dims"][1] == 482
        assert len(lib_lx_tpg.step_av_calls) == 2

        # 7) Error recovery parity across Wan22, Fibo2, Moss, Qwen, Ideogram46 clears pending + session CFG state
        for rec_cls, rec_x, rec_extras in (
            (wan.QFWan22A14BModel, t.full((2, 16, 2, 4, 4), 0.25), {"_TAG": "WAN22_A14B", "_wan_variant": "t2v", "_manifest": {}, "_in_channels": 16, "_latent_channels": 16, "_out_channels": 16, "_concat_mask_channels": 0, "_run_rope_options": None, "_pending_frame_t_scale": None}),
            (fb2.QFFibo2Model, t.full((2, 16, 8, 8), 0.25), dict(fb_extras)),
            (moss.QFMossImageModel, t.full((2, 16, 8, 8), 0.25), {"_in_channels": 16, "_run_ref_latents_method": None, "_run_rope_options": None}),
            (qwen.QFQwenImageModel, t.full((2, 16, 1, 8, 8), 0.25), {"_ref_patch_size": 2, "_manifest": {}, "_max_ctx_biases": 64, "_max_ctx_bias_len": 4096, "_default_ref_method": "index", "_use_additional_t_cond": False, "_zero_cond_t": False, "_run_additional_t_cond": None, "_bound_additional_t_cond": None, "_run_ref_latents_method": None}),
            (id46.QFIdeogram46Model, t.full((2, 16, 8, 8), 0.25), {"_ref_patch_size": 2, "_assistant_prompt_tokens": 0, "_attn_backend": "auto"}),
        ):
            lib_rec = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_rec)
            m_rec = env.init_model(rec_cls, lib_rec, extra_attrs=rec_extras)
            m_rec._bound_cfg_pairs = {(1, 1, 1, 2): 1001}
            m_rec._bound_cfg_bias_digests = {1: "stale-digest"}
            m_rec._sess_max_context_seq = 123
            m_rec._begin = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-before-session"))
            _assert_raises(
                RuntimeError, m_rec._apply_model,
                rec_x, t.tensor([1.0, 1.0]), c_crossattn=cat_pn,
                transformer_options=topts, _qf_cfg_ctx_lens=(482, 284),
                match="boom-before-session",
            )
            assert m_rec._pending_cfg_begin_pairs is None, rec_cls.__name__
            assert m_rec._pending_cfg_keep_keys is False, rec_cls.__name__
            assert m_rec._sess_cfg_pairs == {}, rec_cls.__name__
            assert m_rec._sess_cfg_biases == {}, rec_cls.__name__
            assert m_rec._sess_cfg_bias_digests == {}, rec_cls.__name__
            assert m_rec._bound_cfg_pairs == {}, rec_cls.__name__
            assert m_rec._bound_cfg_bias_digests == {}, rec_cls.__name__
            assert m_rec._sess_max_context_seq == 0, rec_cls.__name__

        # 7a) When eng is None (_recover_after_error returns early), cfg_clr_fn(clear_session_cfg=True)
        #     must still clear session CFG state (prevents stale bindings when handle was already dropped).
        m_no_eng = env.init_model(wan.QFWan22A14BModel, env.FakeSessionLib(version_bytes=b"0.0.30"), extra_attrs={
            "_TAG": "WAN22_A14B", "_wan_variant": "t2v", "_manifest": {},
            "_in_channels": 16, "_latent_channels": 16, "_out_channels": 16,
            "_concat_mask_channels": 0, "_run_rope_options": None, "_pending_frame_t_scale": None,
        })
        m_no_eng._qf = None
        m_no_eng._bound_cfg_pairs = {(1, 1, 1, 2): 1001}
        m_no_eng._bound_cfg_bias_digests = {1: "stale-digest"}
        m_no_eng._sess_max_context_seq = 123
        m_no_eng._recover_after_error(RuntimeError("eng-gone"))
        assert m_no_eng._bound_cfg_pairs == {}
        assert m_no_eng._bound_cfg_bias_digests == {}
        assert m_no_eng._sess_max_context_seq == 0

        # 7b) _prepare_step0_b2_cfg_pair clears pending CFG state (and session CFG state iff reset_existing) when pre_parsed is None
        for rst, exp_sess_cleared in ((True, True), (False, False)):
            lib_pp = env.FakeSessionLib(version_bytes=b"0.0.30")
            env.set_active_lib(lib_pp)
            m_pp = env.init_model(qfmp.QFImageSessionModel, lib_pp)
            m_pp._max_ctx_seq = 50
            m_pp._pending_cfg_begin_pairs = [{"pair_key": 999}]
            m_pp._pending_cfg_begin_pairs_map = {(1, 1, 1, 2): 999}
            m_pp._pending_cfg_begin_biases = [{"cfg_context_key": 1, "bias": [0.0]}]
            m_pp._pending_cfg_begin_bias_digests = {1: "stale"}
            m_pp._pending_cfg_max_ctx_seq = 777
            m_pp._pending_cfg_keep_keys = True
            m_pp._pending_cfg_preserve_step_state = True
            m_pp._sess_cfg_pairs = {(1, 1, 1, 2): 1001}
            m_pp._sess_cfg_biases = {1: [0.0]}
            m_pp._sess_cfg_bias_digests = {1: "stale"}
            m_pp._bound_cfg_pairs = {(1, 1, 1, 2): 1001}
            m_pp._bound_cfg_bias_digests = {1: "stale"}
            m_pp._sess_max_context_seq = 321
            pp_res, pp_ref = m_pp._prepare_step0_b2_cfg_pair(
                2, None, topts, {}, sig_vals=(1.0, 1.0),
                allow_none_ctx=False, reset_existing=rst,
            )
            assert pp_res is None and pp_ref is True
            assert m_pp._pending_cfg_begin_pairs is None
            assert m_pp._pending_cfg_begin_pairs_map is None
            assert m_pp._pending_cfg_begin_biases is None
            assert m_pp._pending_cfg_begin_bias_digests is None
            assert m_pp._pending_cfg_max_ctx_seq == 0
            assert m_pp._pending_cfg_keep_keys is False
            assert m_pp._pending_cfg_preserve_step_state is False
            assert m_pp._max_ctx_seq == 50
            if exp_sess_cleared:
                assert m_pp._sess_cfg_pairs == {}
                assert m_pp._sess_cfg_biases == {}
                assert m_pp._sess_cfg_bias_digests == {}
                assert m_pp._bound_cfg_pairs == {}
                assert m_pp._bound_cfg_bias_digests == {}
                assert m_pp._sess_max_context_seq == 0
            else:
                assert m_pp._sess_cfg_pairs == {(1, 1, 1, 2): 1001}
                assert m_pp._bound_cfg_pairs == {(1, 1, 1, 2): 1001}
                assert m_pp._sess_max_context_seq == 321

        # 8) _H3PayloadCond non-dict entry guard
        pl_bad = h3._make_h3_payload_cond({"refs": ["not-a-dict"]})
        pl_ok = h3._make_h3_payload_cond({"refs": [{"kind": "image", "latent": kf_h3}]})
        assert pl_bad.can_concat(pl_ok) is False
        assert pl_ok.can_concat(pl_bad) is False
        assert pl_bad.can_concat(h3._make_h3_payload_cond({"refs": ["not-a-dict"]})) is False

        # 9) lens_sym rejects bool/non-positive entries on 0.0.29 H3 & LTXAV
        eq_1 = t.full((2, 1, 64), 0.5)
        for bad_lens_sym in ((1, True), (True, 1), (True, True), (0, 0)):
            lib_h3_29 = env.FakeSessionLib(version_bytes=b"0.0.29", supports_track6=True)
            env.set_active_lib(lib_h3_29)
            m_h3_29 = env.init_model(h3.QFH3Model, lib_h3_29, extra_attrs={"_TAG": "H3", "_fps": 24.0, "_num_frames": 5, "_audio_enhance": False, "_min_ctx_seq": 1})
            m_h3_29._apply_model(
                env.NestedTensor((x_h3_v, x_h3_a)), t.tensor([1.0, 1.0]),
                c_crossattn=eq_1, transformer_options=topts, _qf_cfg_ctx_lens=bad_lens_sym,
            )
            assert len(lib_h3_29.step_av_calls) == 2, bad_lens_sym

            lib_lx_29 = env.FakeSessionLib(version_bytes=b"0.0.29")
            env.set_active_lib(lib_lx_29)
            m_lx_29 = env.init_model(ltx.QFLTXAVModel, lib_lx_29, extra_attrs=dict(lx_extras))
            m_lx_29._apply_model(
                env.NestedTensor((t.full((2, 16, 2, 4, 4), 0.25), t.full((2, 8, 4, 16), 0.25))),
                t.tensor([1.0, 1.0]), c_crossattn=eq_1, transformer_options=topts,
                _qf_cfg_ctx_lens=bad_lens_sym, frame_rate=24.0,
            )
            assert len(lib_lx_29.step_av_calls) == 2, bad_lens_sym

    with _modelpatcher_test_env() as env:
        _run_core(env)

    # Real compiled mutations
    mut_dim_check = _mutate_source(
        "qf_modelpatcher",
        [("if int(t0.shape[2]) != int(t1.shape[2]):\n            return False", "if False:\n            return False")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_dim_check}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_exact_reg = _mutate_source(
        "qf_modelpatcher",
        [("or (reg_base is not _StubCondBase and type(other) is reg_base)",
          "or (reg_base is not _StubCondBase and isinstance(other, reg_base))")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_exact_reg}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_no_slice_lens = _mutate_source(
        "qf_modelpatcher",
        [("if used_ctx_lens:\n                    s0_lim, s1_lim = int(ctx_lens[0]), int(ctx_lens[1])",
          "if False:\n                    s0_lim, s1_lim = int(ctx_lens[0]), int(ctx_lens[1])")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_no_slice_lens}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_short_am = _mutate_source(
        "qf_modelpatcher",
        [("or int(am0.shape[0]) < s0_lim\n                                or int(am1.shape[0]) < s1_lim",
          "or False\n                                or False")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_short_am}) as env:
        _assert_raises((AssertionError, RuntimeError), _run_core, env)

    mut_h3_serial_no_slice = _mutate_source(
        "qf_h3_modelpatcher",
        [("vi = self._slice_ctx_row(vemb, i, kwargs)", "vi = vemb[i:i + 1].contiguous()")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_h3_serial_no_slice}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_h3_no_sigvals = _mutate_source(
        "qf_h3_modelpatcher",
        [("sig_vals=sig_vals,\n                    symmetric=(", "sig_vals=None,\n                    symmetric=(")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_h3_no_sigvals}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_wan_recover = _mutate_source(
        "qf_wan_modelpatcher",
        [("except BaseException as exc:\n            self._recover_after_error(exc)\n            raise",
          "except BaseException:\n            self._qf.end_session_if_open()\n            raise")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_wan_modelpatcher": mut_wan_recover}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_fb_recover = _mutate_source(
        "qf_fibo2_modelpatcher",
        [("except BaseException as exc:\n            self._recover_after_error(exc)\n            raise",
          "except BaseException:\n            self._qf.end_session_if_open()\n            raise")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_fibo2_modelpatcher": mut_fb_recover}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_fb_refs = _mutate_source(
        "qf_modelpatcher",
        [("self._can_b2_dispatch_step_refs(\n            eff_step_kwargs, pre_parsed[-2], pre_parsed[-1], fill_slots=fill_slots\n        )",
          "True")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_fb_refs}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_dead_lazy = _mutate_source(
        "qf_modelpatcher",
        [("if qf is not None and isinstance(qf, _le.QFLazyEngine) and not qf.materialized:",
          "if qf is not None and isinstance(qf, _le.QFLazyEngine) and getattr(qf, \"_real\", None) is None:")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_dead_lazy}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_b1_lens = _mutate_source(
        "qf_modelpatcher",
        [("int(ctx.shape[0]) == 2\n                    and isinstance(ctx_lens, (tuple, list))",
          "isinstance(ctx_lens, (tuple, list))")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_b1_lens}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_bias_len = _mutate_source(
        "qf_modelpatcher",
        [("if used_ctx_lens and (", "if False and (")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_bias_len}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_rec_clear = _mutate_source(
        "qf_modelpatcher",
        [("cfg_clr_fn(clear_session_cfg=True)", "cfg_clr_fn()")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_rec_clear}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_h3_dict = _mutate_source(
        "qf_h3_modelpatcher",
        [("if not (isinstance(e0, dict) and isinstance(e1, dict)):\n                                return False",
          "if False:\n                                return False")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_h3_dict}) as env:
        _assert_raises((AttributeError, AssertionError), _run_core, env)

    mut_h3_lens_sym = _mutate_source(
        "qf_h3_modelpatcher",
        [("lens_sym = raw_lens is None or (\n            isinstance(raw_lens, (tuple, list))\n            and len(raw_lens) == 2\n            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in raw_lens)\n            and raw_lens[0] == raw_lens[1]\n        )",
          "lens_sym = not (isinstance(raw_lens, (tuple, list)) and len(raw_lens) == 2 and raw_lens[0] != raw_lens[1])")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_h3_modelpatcher": mut_h3_lens_sym}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_ltx_lens_sym = _mutate_source(
        "qf_ltx_modelpatcher",
        [("lens_sym = raw_lens is None or (\n            isinstance(raw_lens, (tuple, list))\n            and len(raw_lens) == 2\n            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in raw_lens)\n            and raw_lens[0] == raw_lens[1]\n        )",
          "lens_sym = not (isinstance(raw_lens, (tuple, list)) and len(raw_lens) == 2 and raw_lens[0] != raw_lens[1])")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_ltx_modelpatcher": mut_ltx_lens_sym}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_clear_bound = _mutate_source(
        "qf_modelpatcher",
        [("            self._bound_cfg_pairs = {}\n            self._bound_cfg_bias_digests = {}\n            self._sess_max_context_seq = 0\n",
          "")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_clear_bound}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_clear_pre_parsed = _mutate_source(
        "qf_modelpatcher",
        [("if pre_parsed is None:\n            self._clear_pending_cfg_state(\n                clear_session_cfg=reset_existing,\n                restore_max_ctx_seq=step_max_ctx_before_reg,\n            )\n            return None, True",
          "if pre_parsed is None:\n            return None, True")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_modelpatcher": mut_clear_pre_parsed}) as env:
        _assert_raises(AssertionError, _run_core, env)

    mut_ltx_tpg = _mutate_source(
        "qf_ltx_modelpatcher",
        [("symmetric=(targets_per_group == 1 and int(vemb.shape[0]) == batch),",
          "symmetric=(int(vemb.shape[0]) == batch),")],
    )
    mut_no_b2_cfg_gate = _mutate_source(
        "qf_modelpatcher",
        [("if not is_true_b2_cfg:\n                return False",
          "if False:\n                return False")],
    )
    with _modelpatcher_test_env(src_overrides={"qf_ltx_modelpatcher": mut_ltx_tpg, "qf_modelpatcher": mut_no_b2_cfg_gate}) as env:
        _assert_raises(AssertionError, _run_core, env)


def _load_qmg_mutant(replacements: list[tuple[str, str]]):
    _rel, src = _mutate_source("qf_multigpu", replacements)
    mod = types.ModuleType("_qmg_mut")
    exec(compile(src, str(MODULE_PATH), "exec"), mod.__dict__)  # noqa: S102
    return mod


def _is_comfy_importable() -> bool:
    """Return True iff COMFY_ROOT points to an existing dir or `comfy` is discoverable on sys.path."""
    import importlib.util
    import os

    comfy_root = os.environ.get("COMFY_ROOT")
    if comfy_root and os.path.isdir(comfy_root):
        return True
    try:
        return importlib.util.find_spec("comfy") is not None
    except (ImportError, ValueError):
        return False


def _load_comfy_nodes_module():
    """Import repo root package with real COMFY_ROOT in CPU mode (zero CUDA required)."""
    import importlib
    import os
    comfy_root = os.environ.get("COMFY_ROOT")
    if comfy_root and os.path.isdir(comfy_root) and comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
    orig_argv = list(sys.argv)
    if "comfy.model_management" not in sys.modules:
        try:
            sys.argv = [sys.argv[0], "--cpu"]
            import comfy.options
            comfy.options.enable_args_parsing()
        except Exception:  # noqa: BLE001
            pass
    try:
        pkg_name = "_qf_gpu_combo_live_pkg"
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                del sys.modules[k]
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(PLUGIN_ROOT / "__init__.py"),
            submodule_search_locations=[str(PLUGIN_ROOT)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
        return pkg_name, mod
    finally:
        sys.argv = orig_argv


def test_gpu_combo_empty_and_single_host():
    """U01/U02: 0-GPU / CPU-only and single-GPU host choices and passthrough."""
    assert qmg.probe_gpu_inventory(gpu_probe=lambda: ()) == ()
    assert qmg.gpu_devices_choices(gpu_probe=lambda: ()) == ["auto"]
    assert qmg.resolve_loader_parallel_config(None, "auto", gpu_probe=lambda: ()) is None

    single_inv = (qmg.GpuInfo(0, "NVIDIA GeForce RTX 5060 Ti", 120, 16 << 30),)
    assert qmg.gpu_devices_choices(gpu_probe=lambda: single_inv) == [
        "auto",
        "1x RTX 5060 Ti (0)",
    ]
    cfg = qmg.resolve_loader_parallel_config(
        None,
        "1x RTX 5060 Ti (0)",
        gpu_probe=lambda: single_inv,
    )
    assert cfg is not None
    assert cfg["devices"] == [0]
    assert cfg["primary_device"] == 0
    assert qmg.build_engine_parallel_payload(cfg, role="transformer") is None


def test_gpu_combo_homogeneous_and_max_world_cap():
    """U03: 4x RTX 5090 enumeration and 10x H100 world-size cap at 8."""
    inv_4 = tuple(qmg.GpuInfo(i, "NVIDIA GeForce RTX 5090", 120, 32 << 30) for i in range(4))
    assert qmg.gpu_devices_choices(gpu_probe=lambda: inv_4) == [
        "auto",
        "4x RTX 5090 (0,1,2,3)",
        "3x RTX 5090 (0,1,2)",
        "2x RTX 5090 (0,1)",
        "1x RTX 5090 (0)",
        "1x RTX 5090 (1)",
        "1x RTX 5090 (2)",
        "1x RTX 5090 (3)",
    ]
    inv_10 = tuple(qmg.GpuInfo(i, "NVIDIA H100 80GB HBM3", 90, 80 << 30) for i in range(10))
    ch_10 = qmg.gpu_devices_choices(gpu_probe=lambda: inv_10)
    assert ch_10[1] == "8x H100 80GB HBM3 (0,1,2,3,4,5,6,7)"
    assert not any(c.startswith(("9x ", "10x ")) for c in ch_10)
    assert len([c for c in ch_10 if c.startswith("1x ")]) == 10


def test_gpu_combo_mixed_host_3x5090_2x3060(mod=qmg):
    """U04: user's exact mixed host (3x RTX 5090 + 2x RTX 3060) produces zero cross-group combos."""
    inv = (
        mod.GpuInfo(0, "NVIDIA GeForce RTX 5090", 120, 32 << 30),
        mod.GpuInfo(1, "NVIDIA RTX 5090", 120, 32 << 30),
        mod.GpuInfo(2, "GeForce RTX 5090", 120, 32 << 30),
        mod.GpuInfo(3, "NVIDIA GeForce RTX 3060", 86, 12 << 30),
        mod.GpuInfo(4, "RTX 3060", 86, 12 << 30),
    )
    want = [
        "auto",
        "3x RTX 5090 (0,1,2)",
        "2x RTX 5090 (0,1)",
        "2x RTX 3060 (3,4)",
        "1x RTX 5090 (0)",
        "1x RTX 5090 (1)",
        "1x RTX 5090 (2)",
        "1x RTX 3060 (3)",
        "1x RTX 3060 (4)",
    ]
    assert mod.gpu_devices_choices(gpu_probe=lambda: inv) == want


def test_gpu_combo_heterogeneous_and_same_sm_diff_model():
    """U05: distinct SM and same-SM distinct-model pairs never emit 2x combos."""
    inv_het = (
        qmg.GpuInfo(0, "NVIDIA GeForce RTX 4090", 89, 24 << 30),
        qmg.GpuInfo(1, "NVIDIA GeForce RTX 3060", 86, 12 << 30),
    )
    assert qmg.gpu_devices_choices(gpu_probe=lambda: inv_het) == [
        "auto",
        "1x RTX 4090 (0)",
        "1x RTX 3060 (1)",
    ]
    inv_same_sm = (
        qmg.GpuInfo(0, "NVIDIA GeForce RTX 4090", 89, 24 << 30),
        qmg.GpuInfo(1, "NVIDIA GeForce RTX 4060 Ti", 89, 16 << 30),
    )
    assert qmg.gpu_devices_choices(gpu_probe=lambda: inv_same_sm) == [
        "auto",
        "1x RTX 4090 (0)",
        "1x RTX 4060 Ti (1)",
    ]


def test_gpu_combo_vram_clustering_and_collision_free_disambiguation(mod=qmg):
    """U06: VRAM SKU split, 10% tolerance merge, VRAM=0 non-wildcard, <5 GiB decimal, SM & #dev0 disambiguation."""
    # 12GB vs 8GB RTX 3060 split and disambiguated
    inv_3060 = (
        mod.GpuInfo(0, "NVIDIA GeForce RTX 3060", 86, 12 << 30),
        mod.GpuInfo(1, "NVIDIA GeForce RTX 3060", 86, 8 << 30),
    )
    assert mod.gpu_devices_choices(gpu_probe=lambda: inv_3060) == [
        "auto",
        "1x RTX 3060 12GB (0)",
        "1x RTX 3060 8GB (1)",
    ]

    # WDDM 23.52 GiB vs 24.00 GiB (2% <= 10%) merges cleanly
    inv_wddm = (
        mod.GpuInfo(0, "RTX 4090", 89, int(23.52 * (1 << 30))),
        mod.GpuInfo(1, "RTX 4090", 89, 24 << 30),
    )
    assert mod.gpu_devices_choices(gpu_probe=lambda: inv_wddm) == [
        "auto",
        "2x RTX 4090 (0,1)",
        "1x RTX 4090 (0)",
        "1x RTX 4090 (1)",
    ]

    # VRAM=0 is NEVER a wildcard merging 12GB and 8GB!
    inv_zero_vram = (
        mod.GpuInfo(0, "RTX 3060", 86, 12 << 30),
        mod.GpuInfo(1, "RTX 3060", 86, 0),
        mod.GpuInfo(2, "RTX 3060", 86, 8 << 30),
    )
    ch_zero = mod.gpu_devices_choices(gpu_probe=lambda: inv_zero_vram)
    assert len(ch_zero) == 4  # auto + 3 distinct single-GPU entries
    assert not any(c.startswith(("2x ", "3x ")) for c in ch_zero)
    assert len({c.casefold() for c in ch_zero}) == len(ch_zero)

    # < 5 GiB fine difference (4.0 vs 4.49 GiB > 10%) uses 1-decimal GB disambiguation
    inv_low = (
        mod.GpuInfo(0, "OEM GPU", 86, 4 << 30),
        mod.GpuInfo(1, "OEM GPU", 86, int(4.49 * (1 << 30))),
    )
    ch_low = mod.gpu_devices_choices(gpu_probe=lambda: inv_low)
    assert ch_low == ["auto", "1x OEM GPU 4.5GB (1)", "1x OEM GPU 4.0GB (0)"]

    # Same name, distinct SM -> SM8.9 / SM8.6
    inv_sm = (
        mod.GpuInfo(0, "OEM GPU", 89, 12 << 30),
        mod.GpuInfo(1, "OEM GPU", 86, 12 << 30),
    )
    assert mod.gpu_devices_choices(gpu_probe=lambda: inv_sm) == [
        "auto",
        "1x OEM GPU SM8.9 (0)",
        "1x OEM GPU SM8.6 (1)",
    ]

    # Pass 3b: MiB suffix when 1-decimal GB still collides (distinct non-merging SM/name-free test via direct _build_gpu_combinations?
    # Note: two groups with same SM/name differing by 10 MiB at 1 GiB (<10%) merge; differing by 40 MiB at 300 MiB (>10%) round to 0.3GB vs 0.3GB -> MiB!)
    inv_mib = (
        mod.GpuInfo(0, "Tiny GPU", 86, 300 << 20),
        mod.GpuInfo(1, "Tiny GPU", 86, 340 << 20),
    )
    ch_mib = mod.gpu_devices_choices(gpu_probe=lambda: inv_mib)
    assert ch_mib == ["auto", "1x Tiny GPU 340MiB (1)", "1x Tiny GPU 300MiB (0)"], ch_mib

    # Selective Pass 2->3 refinement: [4.0GB, 4.49GB, 8.0GB] keeps '8GB' and refines only colliding 4GB pair
    inv_sel = (
        mod.GpuInfo(0, "OEM GPU", 86, 4 << 30),
        mod.GpuInfo(1, "OEM GPU", 86, int(4.49 * (1 << 30))),
        mod.GpuInfo(2, "OEM GPU", 86, 8 << 30),
    )
    ch_sel = mod.gpu_devices_choices(gpu_probe=lambda: inv_sel)
    assert ch_sel == [
        "auto",
        "1x OEM GPU 8GB (2)",
        "1x OEM GPU 4.5GB (1)",
        "1x OEM GPU 4.0GB (0)",
    ], ch_sel

    # Pass 4 fallback: identical truncated 126-char prefixes split into 2 distinct groups (different SM)
    # whose suffix gets truncated back identically — WAIT: distinct VRAM with long base that collapses to same truncated prefix!
    long_a = "X" * 126 + "A"
    long_b = "X" * 126 + "B"
    inv_long = (
        mod.GpuInfo(0, long_a, 89, 24 << 30),
        mod.GpuInfo(1, long_b, 86, 24 << 30),
    )
    ch_long = mod.gpu_devices_choices(gpu_probe=lambda: inv_long)
    assert len(ch_long) == 3 and len({c.casefold() for c in ch_long}) == 3, ch_long
    assert "SM8.9" in ch_long[1] and "SM8.6" in ch_long[2], ch_long
    # Force genuine Pass 4 (#dev0): two groups with same SM/VRAM whose 126-char names collide after truncation
    # We test the Pass 4 path explicitly by patching _label_with_suffix to collapse Pass 1-3 suffixes on distinct-SM groups:
    orig_lws = mod._label_with_suffix
    try:
        def _collapse_until_p4(base, suffix, max_len):
            if suffix.startswith(" #"):
                return orig_lws(base, suffix, max_len)
            return base
        mod._label_with_suffix = _collapse_until_p4
        inv_p4 = (
            mod.GpuInfo(0, "SameName", 89, 24 << 30),
            mod.GpuInfo(1, "SameName", 86, 24 << 30),
        )
        ch_p4 = mod.gpu_devices_choices(gpu_probe=lambda: inv_p4)
        assert ch_p4 == ["auto", "1x SameName #0 (0)", "1x SameName #1 (1)"], ch_p4
    finally:
        mod._label_with_suffix = orig_lws
    for item in mod.list_gpu_combinations(gpu_probe=lambda: inv_long):
        assert mod.parse_gpu_combo_syntax(item.label) == item.devices


def test_gpu_display_name_normalization_edge_cases():
    """U07: vendor prefix parity with Engine, ANSI/control/parens stripping, length cap, empty fallback."""
    assert qmg.normalize_gpu_display_name("NVIDIA GeForce RTX 5090", sm=120) == "RTX 5090"
    assert qmg.normalize_gpu_display_name("NVIDIA RTX 5090", sm=120) == "RTX 5090"
    assert qmg.normalize_gpu_display_name("GeForce RTX 5090", sm=120) == "RTX 5090"
    assert qmg.normalize_gpu_display_name("\x1b[31mNVIDIA\tGeForce\nRTX (5090)\x1b[0m", sm=120) == "RTX 5090"
    assert qmg.normalize_gpu_display_name("", sm=89) == "GPU SM8.9"
    assert qmg.normalize_gpu_display_name("NVIDIA", sm=0) == "GPU"
    assert qmg.normalize_gpu_display_name(b"NVIDIA GeForce RTX 3060", sm=86) == "RTX 3060"
    long_name = "A" * 125 + " B" * 20
    norm_long = qmg.normalize_gpu_display_name(long_name, sm=120)
    assert len(norm_long) <= 126
    assert norm_long == norm_long.rstrip()
    assert qmg.parse_gpu_combo_syntax(f"1x {norm_long} (0)") == (0,)


def test_probe_gpu_inventory_four_tiers_zero_ctx_and_winmode(mod=qmg):
    """U08: 4-tier zero-context probing, Windows winmode=0x00000800, 7 driver symbols, _v2 fallback, subprocess check."""
    import ctypes
    import os
    import subprocess

    # Subprocess check: real probe leaves torch.cuda.is_initialized() == False
    sub_code = (
        "import sys; sys.path.insert(0, %r); "
        "import qf_multigpu as qmg; "
        "ch = qmg.gpu_devices_choices(); "
        "_c = qmg._default_device_count(); "
        "_s = qmg._default_device_sm(0); "
        "t = sys.modules.get('torch'); "
        "inited = bool(t.cuda.is_initialized()) if (t is not None and hasattr(t, 'cuda')) else False; "
        "assert not inited, 'CUDA context initialized!'; "
        "assert isinstance(ch, list) and ch[0] == 'auto'; "
        "print('OK', len(ch), _c, _s)"
    ) % (str(PLUGIN_ROOT),)
    env_empty = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", sub_code], env=env_empty, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert proc.returncode == 0, f"subprocess zero-ctx probe failed: {proc.stderr}"
    assert "OK 1 0 None" in proc.stdout

    # Also test CUDA_VISIBLE_DEVICES unset/inherited with torch imported first (still uninitialized)
    sub_code_t = (
        "import sys; sys.path.insert(0, %r); "
        "import qf_multigpu as qmg; "
        "import types; "
        "fake_cuda = types.SimpleNamespace("
        "is_initialized=lambda: True, "
        "device_count=lambda: 1, "
        "get_device_properties=lambda _i: types.SimpleNamespace(name='RTX 4090', major=8, minor=9, total_memory=24<<30)); "
        "sys.modules['torch'] = types.SimpleNamespace(cuda=fake_cuda); "
        "inv = qmg.probe_gpu_inventory(); "
        "assert len(inv) == 1 and inv[0].sm == 89 and inv[0].name == 'RTX 4090'; "
        "print('TIER2_OK')"
    ) % (str(PLUGIN_ROOT),)
    env_unset_cvd = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    proc2 = subprocess.run([sys.executable, "-c", sub_code_t], env=env_unset_cvd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert proc2.returncode == 0 and "TIER2_OK" in proc2.stdout, proc2.stderr

    # Tier 3 Windows WinDLL + winmode=0x00000800 + all 7 symbols argtypes/restype + cuDeviceTotalMem fallback
    win_calls = []
    bound_syms = {}

    def _make_fake_driver(*, has_v2=True, init_rc=0, dev_count=1, device_name=b"NVIDIA\tGeForce  RTX 5090\x01"):
        class _Fn:
            def __init__(self, name, impl):
                self._name = name
                self._impl = impl
                self.argtypes = None
                self.restype = None
                bound_syms[name] = self

            def __call__(self, *args):
                return self._impl(*args)

        class _FakeLib:
            def __init__(self):
                self.cuInit = _Fn("cuInit", lambda _flags: init_rc)
                self.cuDeviceGetCount = _Fn("cuDeviceGetCount", lambda p: (setattr(p._obj, "value", dev_count) or 0))
                self.cuDeviceGet = _Fn("cuDeviceGet", lambda p, i: (setattr(p._obj, "value", i) or 0))
                self.cuDeviceGetName = _Fn(
                    "cuDeviceGetName",
                    lambda buf, _sz, _d: (setattr(buf, "value", device_name) or 0),
                )
                self.cuDeviceGetAttribute = _Fn(
                    "cuDeviceGetAttribute",
                    lambda p, attr, _d: (setattr(p._obj, "value", 12 if attr == 75 else 0) or 0),
                )
                if has_v2:
                    self.cuDeviceTotalMem_v2 = _Fn(
                        "cuDeviceTotalMem_v2",
                        lambda p, _d: (setattr(p._obj, "value", 32 << 30) or 0),
                    )
                else:
                    self.cuDeviceTotalMem = _Fn(
                        "cuDeviceTotalMem",
                        lambda p, _d: (setattr(p._obj, "value", 24 << 30) or 0),
                    )

        return _FakeLib()

    orig_os_name = os.name
    orig_windll = getattr(ctypes, "WinDLL", None)
    orig_cdll = ctypes.CDLL
    try:
        os.name = "nt"
        def _fake_windll(name, **kw):
            win_calls.append((name, kw))
            return _make_fake_driver(has_v2=True)
        ctypes.WinDLL = _fake_windll
        inv_win = mod._probe_via_cuda_driver()
        assert win_calls == [("nvcuda.dll", {"winmode": 0x00000800})], f"bad WinDLL call: {win_calls}"
        assert inv_win is not None and len(inv_win) == 1
        assert inv_win[0].sm == 120 and inv_win[0].name == "NVIDIA\tGeForce  RTX 5090\x01"
        assert mod.normalize_gpu_display_name(inv_win[0].name, sm=inv_win[0].sm) == "RTX 5090"
        assert inv_win[0].total_vram_bytes == 32 << 30
        for sym in ("cuInit", "cuDeviceGetCount", "cuDeviceGet", "cuDeviceGetName", "cuDeviceGetAttribute", "cuDeviceTotalMem_v2"):
            assert bound_syms[sym].argtypes is not None and bound_syms[sym].restype is not None, sym

        # ANSI escape bytes returned verbatim by driver MUST strip cleanly to "RTX 5090" (no "[31m" residue)
        os.name = "posix"
        ctypes.CDLL = lambda _so: _make_fake_driver(
            has_v2=True,
            device_name=b"\x1b[31mNVIDIA GeForce RTX 5090\x1b[0m",
        )
        inv_ansi = mod._probe_via_cuda_driver()
        assert inv_ansi is not None and inv_ansi[0].name == "\x1b[31mNVIDIA GeForce RTX 5090\x1b[0m"
        assert mod.gpu_devices_choices(gpu_probe=lambda: inv_ansi) == ["auto", "1x RTX 5090 (0)"]

        # POSIX fallback to cuDeviceTotalMem (no _v2)
        os.name = "posix"
        bound_syms.clear()
        ctypes.CDLL = lambda _so: _make_fake_driver(has_v2=False)
        inv_v1 = mod._probe_via_cuda_driver()
        assert inv_v1 is not None and inv_v1[0].total_vram_bytes == 24 << 30
        assert bound_syms["cuDeviceTotalMem"].argtypes is not None and bound_syms["cuDeviceTotalMem"].restype is not None

        # CUDA_ERROR_NO_DEVICE (100) returns empty tuple ()
        ctypes.CDLL = lambda _so: _make_fake_driver(has_v2=True, init_rc=100)
        assert mod._probe_via_cuda_driver() == ()

        # Explicit whitespace-only CUDA_VISIBLE_DEVICES="   " returns () immediately without touching driver
        orig_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "   "
            ctypes.CDLL = lambda _so: (_ for _ in ()).throw(AssertionError("driver must not be called"))
            assert mod.probe_gpu_inventory() == ()
        finally:
            if orig_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = orig_cvd
    finally:
        os.name = orig_os_name
        ctypes.CDLL = orig_cdll
        if orig_windll is not None:
            ctypes.WinDLL = orig_windll
        elif hasattr(ctypes, "WinDLL"):
            delattr(ctypes, "WinDLL")

    # CUDA_VISIBLE_DEVICES="1,0" ordering check: separate subprocesses because cuInit(0) latches env per process
    sub_code_probe = (
        "import json, sys\n"
        "sys.path.insert(0, %r)\n"
        "import qf_multigpu as qmg\n"
        "print(json.dumps([(g.index, g.name, g.sm, g.total_vram_bytes) for g in qmg.probe_gpu_inventory()]))\n"
    ) % (str(PLUGIN_ROOT),)
    import json as _json
    proc_base = subprocess.run(
        [sys.executable, "-c", sub_code_probe],
        env=env_unset_cvd,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert proc_base.returncode == 0, proc_base.stderr + proc_base.stdout
    base_inv = _json.loads(proc_base.stdout.strip().splitlines()[-1])
    if len(base_inv) >= 2:
        proc_ord = subprocess.run(
            [sys.executable, "-c", sub_code_probe],
            env={**env_unset_cvd, "CUDA_VISIBLE_DEVICES": "1,0"},
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert proc_ord.returncode == 0, proc_ord.stderr + proc_ord.stdout
        rev_inv = _json.loads(proc_ord.stdout.strip().splitlines()[-1])
        assert len(rev_inv) == 2 and rev_inv[0][1:] == base_inv[1][1:] and rev_inv[1][1:] == base_inv[0][1:], (base_inv, rev_inv)

    # Tier 4 fallback: driver unavailable + torch.cuda.is_available() == True
    sub_code_t4 = (
        "import ctypes, sys, types; sys.path.insert(0, %r); "
        "import qf_multigpu as qmg; "
        "ctypes.CDLL = lambda _s: (_ for _ in ()).throw(OSError('no driver')); "
        "fake_cuda = types.SimpleNamespace("
        "is_initialized=lambda: False, "
        "is_available=lambda: True, "
        "device_count=lambda: 2, "
        "get_device_capability=lambda _i: (8, 6)); "
        "sys.modules['torch'] = types.SimpleNamespace(cuda=fake_cuda); "
        "inv = qmg.probe_gpu_inventory(); "
        "assert len(inv) == 2 and inv[0].sm == 86 and inv[1].sm == 86; "
        "print('TIER4_OK')"
    ) % (str(PLUGIN_ROOT),)
    proc4 = subprocess.run([sys.executable, "-c", sub_code_t4], env=env_unset_cvd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert proc4.returncode == 0 and "TIER4_OK" in proc4.stdout, proc4.stderr


def test_gpu_combo_adversarial_syntax_redos_and_empty_fail_closed(mod=qmg):
    """U09: strict ASCII .fullmatch(), empty rejection, ReDoS linear-time guard, and ascii() log sanitization."""
    import time

    assert mod.validate_gpu_devices_input("auto") == "auto"
    assert mod.validate_gpu_devices_input("3x RTX 5090 (0,1,2)") == "3x RTX 5090 (0,1,2)"

    bad_inputs = [
        "",
        "   ",
        None,
        123,
        True,
        b"1x RTX 5090 (0)",
        "bogus",
        "0,1",
        "A" * 257,
        "1x RTX 5090 (" + "1" * 5001 + ")",
        "\n",
        "2x RTX 5090 (0,1)\n",
        "2x RTX 5090\n(0,1)",
        "2x RTX 5090\t(0,1)",
        "\x1b[31m1x RTX 5090 (0)\x1b[0m",
        "\uff12x RTX 5090 (\uff10,\uff11)",
        "2x RTX 5090 (00,1)",
        "2x RTX 5090 (0,01)",
        "2x RTX (5090) (0,1)",
        "2x RTX 5090 (0,0)",
        "2x RTX 5090 (0,1,2)",
        "9x RTX 5090 (0,1,2,3,4,5,6,7,8)",
        "1x RTX 5090 (-1)",
        "1x RTX 5090 (2147483648)",
    ]
    for bad in bad_inputs:
        _assert_raises(ValueError, mod.validate_gpu_devices_input, bad)
        if bad is not None:
            _assert_raises(ValueError, mod.resolve_gpu_combo, bad, allow_foreign_fallback=True)
            _assert_raises(ValueError, mod.parse_gpu_combo_syntax, bad)

    # Error message sanitization (no raw ESC or newline bytes)
    try:
        mod.validate_gpu_devices_input("bad\x1b[31m\nvalue")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        msg = str(exc)
        assert "\x1b" not in msg and "\n" not in msg

    # Linear-time ReDoS check (< 50 ms on 10k adversarial strings)
    for adv in (" " * 10000, "1x " * 3333, "0," * 5000):
        t0 = time.perf_counter()
        _assert_raises(ValueError, mod.parse_gpu_combo_syntax, adv)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"ReDoS suspected: {elapsed_ms:.2f} ms"


def test_gpu_combo_cross_machine_portability_and_single_probe(mod=qmg):
    """U10: foreign combo fallback warning, strict error mode, and single gpu_probe call."""
    logs = []
    assert mod.validate_gpu_devices_input("3x RTX 5090 (0,1,2)") == "3x RTX 5090 (0,1,2)"
    # 0-GPU host fallback
    assert mod.resolve_gpu_combo("3x RTX 5090 (0,1,2)", gpu_probe=lambda: (), allow_foreign_fallback=True, log_fn=logs.append) is None
    assert len(logs) == 1 and "falling back to auto (single GPU)" in logs[0]
    # 4090+3060 host fallback
    het = (mod.GpuInfo(0, "RTX 4090", 89, 24 << 30), mod.GpuInfo(1, "RTX 3060", 86, 12 << 30))
    logs.clear()
    assert mod.resolve_gpu_combo("3x RTX 5090 (0,1,2)", gpu_probe=lambda: het, allow_foreign_fallback=True, log_fn=logs.append) is None
    assert len(logs) == 1 and "available: 1x RTX 4090 (0), 1x RTX 3060 (1)" in logs[0]
    # Strict mode raises
    _assert_raises(ValueError, mod.resolve_gpu_combo, "3x RTX 5090 (0,1,2)", gpu_probe=lambda: het, allow_foreign_fallback=False)

    # Single-probe invariant (assert BOTH gpu_probe count == 1 AND sm_probe/count_probe stay scoped to that probe)
    probe_calls = []
    inv = (mod.GpuInfo(0, "RTX 5090", 120, 32 << 30), mod.GpuInfo(1, "RTX 5090", 120, 32 << 30))
    def _counting_probe():
        probe_calls.append(1)
        return inv
    orig_def_sm = mod._default_device_sm
    orig_def_cnt = mod._default_device_count
    mod._default_device_sm = lambda _d: (_ for _ in ()).throw(AssertionError("unexpected _default_device_sm call"))
    mod._default_device_count = lambda: (_ for _ in ()).throw(AssertionError("unexpected _default_device_count call"))
    try:
        cfg = mod.resolve_loader_parallel_config(None, "2x RTX 5090 (0,1)", gpu_probe=_counting_probe)
        assert cfg is not None and cfg["devices"] == [0, 1]
        assert len(probe_calls) == 1, f"expected 1 gpu_probe call, got {len(probe_calls)}"
    finally:
        mod._default_device_sm = orig_def_sm
        mod._default_device_count = orig_def_cnt


def test_gpu_devices_vs_parallel_config_precedence_and_edge_types(mod=qmg):
    """U11: explicit parallel_config overrides gpu_devices, non-Mapping rejected, 2x injects parallel while 1x does not."""
    inv = (mod.GpuInfo(0, "RTX 5090", 120, 32 << 30), mod.GpuInfo(1, "RTX 5090", 120, 32 << 30))
    logs = []
    cfg = mod.resolve_loader_parallel_config(
        {"devices": "0,1", "strategy": "ulysses_sp"},
        "1x RTX 5090 (0)",
        gpu_probe=lambda: inv,
        sm_probe=lambda _d: 120,
        device_count_probe=lambda: 2,
        log_fn=logs.append,
    )
    assert cfg["devices"] == [0, 1] and cfg["strategy"] == "ulysses_sp"
    assert len(logs) == 1 and "using explicit parallel_config" in logs[0]

    _assert_raises(ValueError, mod.resolve_loader_parallel_config, ["not", "mapping"], "auto")
    cfg_empty = mod.resolve_loader_parallel_config({}, "auto", device_count_probe=lambda: 2, sm_probe=lambda _d: 120)
    assert cfg_empty["devices"] == [0, 1]

    cfg_2x = mod.resolve_loader_parallel_config(None, "2x RTX 5090 (0,1)", gpu_probe=lambda: inv)
    p2, merged_2x = mod.inject_parallel_into_create_config({"a": 1}, cfg_2x, engine_version=(0, 0, 28), sm_probe=lambda _d: 120, device_count_probe=lambda: 2)
    assert p2 == 0 and merged_2x["parallel"]["devices"] == [0, 1]
    _assert_raises(RuntimeError, mod.inject_parallel_into_create_config, {"a": 1}, cfg_2x, engine_version=(0, 0, 27), sm_probe=lambda _d: 120, device_count_probe=lambda: 2)

    cfg_1x = mod.resolve_loader_parallel_config(None, "1x RTX 5090 (1)", gpu_probe=lambda: inv)
    p1, merged_1x = mod.inject_parallel_into_create_config({"a": 1}, cfg_1x, engine_version=(0, 0, 27), sm_probe=lambda _d: 120, device_count_probe=lambda: 2)
    assert p1 == 1 and "parallel" not in merged_1x


def test_all_17_loaders_expose_gpu_devices_and_pos_validate_inputs():
    """U12: 13 DiT + 4 VSR loaders append gpu_devices and declare positional-or-keyword VALIDATE_INPUTS."""
    import inspect

    pkg_name, mod = _load_comfy_nodes_module()
    try:
        mappings = mod.NODE_CLASS_MAPPINGS
        if not mappings:
            if _is_comfy_importable():
                raise AssertionError("NODE_CLASS_MAPPINGS is empty even though ComfyUI is importable")
            print("[SKIP] test_all_17_loaders_expose_gpu_devices_and_pos_validate_inputs: comfy not importable here (set COMFY_ROOT)")
            return
        dit_loaders = (
            "QuantFuncLTXLoader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader",
            "QuantFuncH3Loader", "QuantFuncH3ImageLoader", "QuantFuncMOSSImageLoader",
            "QuantFuncFlux2Loader", "QuantFuncFlux3Loader", "QuantFuncQwenImageLoader",
            "QuantFuncWan22Loader", "QuantFuncScail2Loader", "QuantFuncIdeogram46Loader",
            "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
        )
        vsr_loaders = (
            "QuantFuncPSSRLoader", "QuantFuncSeedVR2Loader",
            "QuantFuncRelayVSRLoader", "QuantFuncFlashVSRLoader",
            "QuantFuncKandinskyImageSRLoader", "QuantFuncKandinskyVideoSRLoader",
        )
        for name in dit_loaders + vsr_loaders:
            cls = mappings[name]
            opt = cls.INPUT_TYPES()["optional"]
            assert list(opt.keys())[-1] == "gpu_devices", f"{name} optional tail != gpu_devices: {list(opt.keys())}"
            spec = opt["gpu_devices"]
            assert isinstance(spec[0], list) and spec[0][0] == "auto" and spec[1]["default"] == "auto"
            argspec = inspect.getfullargspec(cls.VALIDATE_INPUTS)
            assert "gpu_devices" in argspec.args, f"{name}.VALIDATE_INPUTS gpu_devices not in positional args: {argspec}"
            assert "gpu_devices" not in argspec.kwonlyargs, f"{name}.VALIDATE_INPUTS gpu_devices must not be kwonly"
            # Foreign combo must pass VALIDATE_INPUTS (ComfyUI execution.py skips static value_not_in_list)
            assert cls.VALIDATE_INPUTS(gpu_devices="3x RTX 5090 (0,1,2)") is True, name
            assert isinstance(cls.VALIDATE_INPUTS(gpu_devices=""), str), name
            assert isinstance(cls.VALIDATE_INPUTS(gpu_devices="2x RTX 5090 (0,1)\n"), str), name

        for excluded in ("QuantFuncFastVAE", "QuantFuncH3VAE", "QuantFuncFastCLIP"):
            it = mappings[excluded].INPUT_TYPES()
            assert "gpu_devices" not in it.get("required", {}) and "gpu_devices" not in it.get("optional", {}), excluded
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                del sys.modules[k]


def _make_stub_vsr_dir(root, name="model.safetensors", header=None):
    import json
    import struct
    p = root / name
    hdr_bytes = json.dumps(header or {"vid_in.proj.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]},
                                      "txt_in.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]}}).encode("utf-8")
    p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
    return p


def test_odd_world_strategy_matrix_h3_dit_vsr_and_corrupt_cfg():
    """U13: H3 2..8 world strategy matrix, missing/corrupt config.json, non-H3 3x warning, and all 4 VSR loaders."""
    import importlib
    import json
    import tempfile

    pkg_name, mod = _load_comfy_nodes_module()
    try:
        if not mod.NODE_CLASS_MAPPINGS:
            if _is_comfy_importable():
                raise AssertionError("NODE_CLASS_MAPPINGS is empty even though ComfyUI is importable")
            print("[SKIP] test_odd_world_strategy_matrix_h3_dit_vsr_and_corrupt_cfg: comfy not importable here (set COMFY_ROOT)")
            return
        loaders_mod = importlib.import_module(f"{pkg_name}.qf_internal.nodes.loaders")
        pssr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.pssr")
        seedvr2_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.seedvr2")
        relayvsr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.relayvsr")
        flashvsr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.flashvsr")
        qmg_live = importlib.import_module(f"{pkg_name}.qf_multigpu")

        # 1) _read_bundle_num_heads edge cases
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tdir = tdp / "transformer"
            tdir.mkdir()
            for key in ("num_attention_heads", "num_heads", "n_heads"):
                (tdir / "config.json").write_text(json.dumps({key: 56}), encoding="utf-8")
                assert loaders_mod._read_bundle_num_heads(td) == 56
            (tdir / "config.json").write_text("{corrupt", encoding="utf-8")
            assert loaders_mod._read_bundle_num_heads(td) is None
            (tdir / "config.json").write_text(json.dumps({"num_attention_heads": True}), encoding="utf-8")
            assert loaders_mod._read_bundle_num_heads(td) is None
            assert loaders_mod._read_bundle_num_heads(str(tdp / "missing")) is None

        # 2) H3/H3-Image world=2..8 with real 56-head config AND with missing config.json
        inv_8 = tuple(qmg_live.GpuInfo(i, "RTX 5090", 120, 32 << 30) for i in range(8))
        orig_probe = qmg_live.probe_gpu_inventory
        orig_load_cfg = loaders_mod._util._load_model_config
        orig_resolve_xfm = loaders_mod._util._resolve_transformer
        orig_shipped = loaders_mod._util._shipped_presets
        orig_builder = loaders_mod._FAMILY_BUILDERS.copy()
        orig_warn = loaders_mod._util._log.warning
        captured = []
        warns = []

        def _cap_builder(fam):
            def _b(**_kw):
                captured.append((fam, loaders_mod._util.qfmp.LOADER_PARALLEL_CONFIG.get()))
                return object()
            return _b

        try:
            qmg_live.probe_gpu_inventory = lambda **_kw: inv_8
            loaders_mod._util._resolve_transformer = lambda name: f"/fake/{name}"
            loaders_mod._util._shipped_presets = lambda _fam: ["stub"]
            loaders_mod._util._log.warning = lambda msg, *args: warns.append(msg % args if args else msg)
            for fam in ("minimax-h3", "minimax-h3-image", "flux2", "ltx2"):
                loaders_mod._FAMILY_BUILDERS[fam] = _cap_builder(fam)

            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                cfg_56 = tdp / "h3_56"
                (cfg_56 / "transformer").mkdir(parents=True)
                (cfg_56 / "transformer" / "config.json").write_text(json.dumps({"num_attention_heads": 56}), encoding="utf-8")
                cfg_missing = tdp / "h3_missing"
                cfg_missing.mkdir()
                cfg_corrupt = tdp / "h3_corrupt"
                (cfg_corrupt / "transformer").mkdir(parents=True)
                (cfg_corrupt / "transformer" / "config.json").write_text("{bad", encoding="utf-8")

                # Real 56-head config: 3,5,6 -> stage_split; 2,4,7,8 -> auto
                for fam in ("minimax-h3", "minimax-h3-image"):
                    loaders_mod._util._load_model_config = lambda _mc, f=fam, d=str(cfg_56): (d, {"family": f, "file_hints": {}})
                    for world in (2, 3, 4, 5, 6, 7, 8):
                        captured.clear()
                        warns.clear()
                        combo = f"{world}x RTX 5090 ({','.join(str(i) for i in range(world))})"
                        loaders_mod._run_family_load(fam, "m.safetensors", "stub", False, gpu_devices=combo, supports_stage_split_odd_world=True)
                        got_par = captured[-1][1]
                        exp_strat = "stage_split" if world in (3, 5, 6) else "auto"
                        assert got_par["strategy"] == exp_strat, (fam, world, got_par)
                        if exp_strat == "stage_split":
                            assert any("auto-selecting stage_split" in w for w in warns), (fam, world, warns)

                # Missing & corrupt config: full world=2..8 -> non-power-of-two (3,5,6,7) -> stage_split; (2,4,8) -> auto
                for bad_dir in (str(cfg_missing), str(cfg_corrupt)):
                    loaders_mod._util._load_model_config = lambda _mc, d=bad_dir: (d, {"family": "minimax-h3", "file_hints": {}})
                    for world in (2, 3, 4, 5, 6, 7, 8):
                        captured.clear()
                        warns.clear()
                        combo = f"{world}x RTX 5090 ({','.join(str(i) for i in range(world))})"
                        loaders_mod._run_family_load("minimax-h3", "m.safetensors", "stub", False, gpu_devices=combo, supports_stage_split_odd_world=True)
                        got_par = captured[-1][1]
                        exp_strat = "stage_split" if world in (3, 5, 6, 7) else "auto"
                        assert got_par["strategy"] == exp_strat, (bad_dir, world, got_par)
                        if exp_strat == "stage_split":
                            assert any("config head count unavailable" in w for w in warns), (bad_dir, world, warns)

                # Non-H3 DiT (flux2, ltx2) at world=3 -> stays auto + warns
                for fam in ("flux2", "ltx2"):
                    loaders_mod._util._load_model_config = lambda _mc, f=fam, d=str(cfg_missing): (d, {"family": f, "file_hints": {}})
                    captured.clear()
                    warns.clear()
                    loaders_mod._run_family_load(fam, "m.safetensors", "stub", False, gpu_devices="3x RTX 5090 (0,1,2)", supports_stage_split_odd_world=False)
                    assert captured[-1][1]["strategy"] == "auto"
                    assert any("accelerates up to 2 GPUs in parallel" in w for w in warns), warns

                # All 4 VSR loaders at world=3 (single probe! restore live probe so _gpu_probe=_p3 is actually called)
                qmg_live.probe_gpu_inventory = orig_probe
                inv_3 = inv_8[:3]
                probe_count = []
                def _p3():
                    probe_count.append(1)
                    return inv_3
                pssr_dir = tdp / "vsr"
                pssr_dir.mkdir()
                _make_stub_vsr_dir(pssr_dir, "pssr_base_30l.safetensors", {"patch_embedding.weight": {"dtype": "BF16", "shape": [1536, 32, 1, 2, 2], "data_offsets": [0, 0]}})
                _make_stub_vsr_dir(pssr_dir, "wan_vae.safetensors", {"encoder.conv_in.weight": {"dtype": "BF16", "shape": [16, 3, 3, 3, 3], "data_offsets": [0, 0]}})
                _make_stub_vsr_dir(pssr_dir, "seedvr2_ema_3b.safetensors")
                _make_stub_vsr_dir(pssr_dir, "relayvsr_x4.safetensors", {"lq_proj_in.conv1.weight": {"dtype": "BF16", "shape": [16, 768, 3, 3], "data_offsets": [0, 0]}})
                _make_stub_vsr_dir(pssr_dir, "flashvsr_1_3b.safetensors", {"patch_embedding.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]}, "blocks.0.self_attn.q.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]}, "positive_conditioning": {"dtype": "F16", "shape": [1, 4, 32], "data_offsets": [0, 0]}})
                fp_stub = types.SimpleNamespace(
                    get_full_path=lambda _cat, fn: str(pssr_dir / fn) if (pssr_dir / fn).is_file() else None,
                    get_folder_paths=lambda _cat: [str(pssr_dir)],
                    get_filename_list=lambda _cat: [],
                )
                probe_count.clear()
                (pssr_b,) = pssr_mod.QuantFuncPSSRLoader().load(
                    "pssr_base_30l.safetensors", "none", "wan_vae.safetensors", "auto",
                    gpu_devices="3x RTX 5090 (0,1,2)", _folder_paths=fp_stub, _runner=lambda **_kw: None, _gpu_probe=_p3,
                )
                assert pssr_b["parallel"]["devices"] == [0, 1, 2] and pssr_b["primary_device"] == 0
                assert len(probe_count) == 1

                for cls_v, args_v in (
                    (seedvr2_mod.QuantFuncSeedVR2Loader, ("seedvr2_ema_3b.safetensors", "wan_vae.safetensors")),
                    (relayvsr_mod.QuantFuncRelayVSRLoader, ("relayvsr_x4.safetensors", "wan_vae.safetensors")),
                    (flashvsr_mod.QuantFuncFlashVSRLoader, ("flashvsr_1_3b.safetensors", "embedded", "wan_vae.safetensors", "embedded")),
                ):
                    probe_count.clear()
                    (vb,) = cls_v().load(*args_v, gpu_devices="3x RTX 5090 (0,1,2)", _folder_paths=fp_stub, _runner=lambda **_kw: None, _gpu_probe=_p3)
                    assert vb["parallel_config"]["devices"] == [0, 1, 2]
                    assert vb["parallel_payload"]["devices"] == [0, 1, 2]
                    assert vb["primary_device_id"] == 0
                    assert len(probe_count) == 1
        finally:
            qmg_live.probe_gpu_inventory = orig_probe
            loaders_mod._util._load_model_config = orig_load_cfg
            loaders_mod._util._resolve_transformer = orig_resolve_xfm
            loaders_mod._util._shipped_presets = orig_shipped
            loaders_mod._util._log.warning = orig_warn
            loaders_mod._FAMILY_BUILDERS.clear()
            loaders_mod._FAMILY_BUILDERS.update(orig_builder)
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                del sys.modules[k]


def test_single_nonzero_gpu_dropdown_dit_and_all_4_vsr_loaders():
    """U14: single non-zero GPU selection routes cleanly on DiT and all 4 VSR loaders without parallel payload."""
    import importlib
    import tempfile

    inv_mix = (
        qmg.GpuInfo(0, "RTX 4090", 89, 24 << 30),
        qmg.GpuInfo(1, "RTX 3060", 86, 12 << 30),
    )
    cfg_1 = qmg.resolve_loader_parallel_config(None, "1x RTX 3060 (1)", gpu_probe=lambda: inv_mix)
    prim, create_cfg = qmg.inject_parallel_into_create_config({"k": "v"}, cfg_1, sm_probe=lambda d: {0: 89, 1: 86}[d], device_count_probe=lambda: 2)
    assert prim == 1 and "parallel" not in create_cfg
    assert qmg.parallel_cache_key_fragment(cfg_1, role="transformer", sm_probe=lambda d: {0: 89, 1: 86}[d], device_count_probe=lambda: 2) == ("single", 1)

    # DiT single non-zero GPU through loaders._run_family_load -> lazy_engine.family_build
    pkg_name, mod = _load_comfy_nodes_module()
    try:
        if not mod.NODE_CLASS_MAPPINGS:
            if _is_comfy_importable():
                raise AssertionError("NODE_CLASS_MAPPINGS is empty even though ComfyUI is importable")
            print("[SKIP] test_single_nonzero_gpu_dropdown_dit_and_all_4_vsr_loaders: comfy not importable here (set COMFY_ROOT)")
            return
        import torch as _torch
        loaders_mod = importlib.import_module(f"{pkg_name}.qf_internal.nodes.loaders")
        le_mod = importlib.import_module(f"{pkg_name}.qf_internal.model_patchers.lazy_engine")
        cp_mod = importlib.import_module(f"{pkg_name}.qf_internal.model_patchers.cfg_parallel")
        qmg_live = importlib.import_module(f"{pkg_name}.qf_multigpu")
        inv_l = tuple(qmg_live.GpuInfo(g.index, g.name, g.sm, g.total_vram_bytes) for g in inv_mix)

        seen_dev_ids = []
        seen_cfgs = []
        class _StubModel(_torch.nn.Module):
            def __init__(self, mc, eng, dev):
                super().__init__()
                self.model_config = mc
                self._qf = eng
                self.device = dev
                self.latent_format = types.SimpleNamespace(latent_channels=16)
                self.model_sampling = types.SimpleNamespace(shift=1.0)
                self.current_weight_patches_uuid = None
                self.load_device = dev
            def set_parallel_config(self, cfg):
                self._par = cfg

        orig_probe = qmg_live.probe_gpu_inventory
        orig_load_cfg = loaders_mod._util._load_model_config
        orig_resolve_xfm = loaders_mod._util._resolve_transformer
        orig_shipped = loaders_mod._util._shipped_presets
        orig_builders = loaders_mod._FAMILY_BUILDERS.copy()
        orig_is_avail = _torch.cuda.is_available
        orig_le_torch = le_mod.__dict__.get("torch")
        orig_cp_cur = cp_mod.current_torch_device
        try:
            qmg_live.probe_gpu_inventory = lambda **_kw: inv_l
            loaders_mod._util._load_model_config = lambda _mc: ("/fake", {"family": "flux2", "file_hints": {}})
            loaders_mod._util._resolve_transformer = lambda name: f"/fake/{name}"
            loaders_mod._util._shipped_presets = lambda _fam: ["stub"]
            _torch.cuda.is_available = lambda: True
            le_mod.torch = _torch
            cp_mod.current_torch_device = lambda: (_torch.device("cuda", 0), 0)

            def _builder(transformer1_path, bundle_dir, pinned_memory=False, weight_bit_mode="auto"):
                deps = {
                    "get_engine": lambda _wp, create_cfg=None, device_id=0, api_key=None: (
                        seen_dev_ids.append(device_id),
                        seen_cfgs.append(create_cfg),
                        (object(), "ckey"),
                    )[2],
                    "bind_pipeline_model": lambda _m, _e: None,
                    "read_auth": lambda: None,
                }
                build_fn = le_mod.family_build(
                    deps,
                    transformer1_path,
                    {"model_arch": "flux2"},
                    lambda d: types.SimpleNamespace(unet_config=d, latent_format=None),
                    {"in_channels": 16},
                    _StubModel,
                    "flux2-stub",
                    pinned_memory=pinned_memory,
                    weight_bit_mode=weight_bit_mode,
                )
                return build_fn(())

            loaders_mod._FAMILY_BUILDERS["flux2"] = _builder
            patcher = loaders_mod._run_family_load("flux2", "m.safetensors", "stub", False, gpu_devices="1x RTX 3060 (1)")
            assert patcher.load_device == _torch.device("cuda", 1), patcher.load_device
            assert patcher.model._qf._recipe_key[1] == 1, patcher.model._qf._recipe_key
            # Trigger lazy build factory check directly on create_cfg and device_id
            patcher.model._qf._factory()
            assert seen_dev_ids == [1], seen_dev_ids
            assert seen_cfgs and "parallel" not in (seen_cfgs[0] or {}), seen_cfgs
        finally:
            qmg_live.probe_gpu_inventory = orig_probe
            loaders_mod._util._load_model_config = orig_load_cfg
            loaders_mod._util._resolve_transformer = orig_resolve_xfm
            loaders_mod._util._shipped_presets = orig_shipped
            loaders_mod._FAMILY_BUILDERS.clear()
            loaders_mod._FAMILY_BUILDERS.update(orig_builders)
            _torch.cuda.is_available = orig_is_avail
            if orig_le_torch is None:
                le_mod.__dict__.pop("torch", None)
            else:
                le_mod.torch = orig_le_torch
            cp_mod.current_torch_device = orig_cp_cur

        pssr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.pssr")
        seedvr2_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.seedvr2")
        relayvsr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.relayvsr")
        flashvsr_mod = importlib.import_module(f"{pkg_name}.qf_internal.vsr.flashvsr")

        with tempfile.TemporaryDirectory() as td:
            vsr_dir = Path(td)
            _make_stub_vsr_dir(vsr_dir, "pssr_base_30l.safetensors", {"patch_embedding.weight": {"dtype": "BF16", "shape": [1536, 32, 1, 2, 2], "data_offsets": [0, 0]}})
            _make_stub_vsr_dir(vsr_dir, "wan_vae.safetensors", {"encoder.conv_in.weight": {"dtype": "BF16", "shape": [16, 3, 3, 3, 3], "data_offsets": [0, 0]}})
            _make_stub_vsr_dir(vsr_dir, "seedvr2_ema_3b.safetensors")
            _make_stub_vsr_dir(vsr_dir, "relayvsr_x4.safetensors", {"lq_proj_in.conv1.weight": {"dtype": "BF16", "shape": [16, 768, 3, 3], "data_offsets": [0, 0]}})
            _make_stub_vsr_dir(vsr_dir, "flashvsr_1_3b.safetensors", {"patch_embedding.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]}, "blocks.0.self_attn.q.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 0]}, "positive_conditioning": {"dtype": "F16", "shape": [1, 4, 32], "data_offsets": [0, 0]}})
            fp_stub = types.SimpleNamespace(
                get_full_path=lambda _cat, fn: str(vsr_dir / fn) if (vsr_dir / fn).is_file() else None,
                get_folder_paths=lambda _cat: [str(vsr_dir)],
                get_filename_list=lambda _cat: [],
            )
            (pssr_b,) = pssr_mod.QuantFuncPSSRLoader().load(
                "pssr_base_30l.safetensors", "none", "wan_vae.safetensors", "auto",
                gpu_devices="1x RTX 3060 (1)", _folder_paths=fp_stub, _runner=lambda **_kw: None, _gpu_probe=lambda: inv_l,
            )
            assert pssr_b["primary_device"] == 1 and pssr_b["parallel"] is None

            for cls_v, args_v in (
                (seedvr2_mod.QuantFuncSeedVR2Loader, ("seedvr2_ema_3b.safetensors", "wan_vae.safetensors")),
                (relayvsr_mod.QuantFuncRelayVSRLoader, ("relayvsr_x4.safetensors", "wan_vae.safetensors")),
                (flashvsr_mod.QuantFuncFlashVSRLoader, ("flashvsr_1_3b.safetensors", "embedded", "wan_vae.safetensors", "embedded")),
            ):
                (vb,) = cls_v().load(*args_v, gpu_devices="1x RTX 3060 (1)", _folder_paths=fp_stub, _runner=lambda **_kw: None, _gpu_probe=lambda: inv_l)
                assert vb["primary_device_id"] == 1 and vb["parallel_payload"] is None
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                del sys.modules[k]


def test_gpu_combo_cross_repo_golden_vectors():
    """U17/M13: cross-repo golden vectors aligned with SDK quantfunc/core/_gpu_combos.py."""
    vectors = [
        ((), ["auto"]),
        (((0, "NVIDIA GeForce RTX 5060 Ti", 120, 16 << 30),), ["auto", "1x RTX 5060 Ti (0)"]),
        (
            (
                (0, "NVIDIA GeForce RTX 5090", 120, 32 << 30),
                (1, "NVIDIA RTX 5090", 120, 32 << 30),
                (2, "GeForce RTX 5090", 120, 32 << 30),
                (3, "NVIDIA GeForce RTX 3060", 86, 12 << 30),
                (4, "RTX 3060", 86, 12 << 30),
            ),
            [
                "auto",
                "3x RTX 5090 (0,1,2)",
                "2x RTX 5090 (0,1)",
                "2x RTX 3060 (3,4)",
                "1x RTX 5090 (0)",
                "1x RTX 5090 (1)",
                "1x RTX 5090 (2)",
                "1x RTX 3060 (3)",
                "1x RTX 3060 (4)",
            ],
        ),
        (
            (
                (0, "RTX 4090", 89, int(23.52 * (1 << 30))),
                (1, "RTX 4090", 89, 24 << 30),
            ),
            ["auto", "2x RTX 4090 (0,1)", "1x RTX 4090 (0)", "1x RTX 4090 (1)"],
        ),
        (
            (
                (0, "OEM GPU", 86, 4 << 30),
                (1, "OEM GPU", 86, int(4.49 * (1 << 30))),
            ),
            ["auto", "1x OEM GPU 4.5GB (1)", "1x OEM GPU 4.0GB (0)"],
        ),
        (
            (
                (0, "OEM GPU", 89, 12 << 30),
                (1, "OEM GPU", 86, 12 << 30),
            ),
            ["auto", "1x OEM GPU SM8.9 (0)", "1x OEM GPU SM8.6 (1)"],
        ),
        # Permutation-invariant spread [2000, 2150, 1850]: 2150-2000=150<=215 merge; 2150-1850=300>215 split
        (
            (
                (0, "RTX 5090", 120, 2000 << 20),
                (1, "RTX 5090", 120, 2150 << 20),
                (2, "RTX 5090", 120, 1850 << 20),
            ),
            ["auto", "2x RTX 5090 2.1GB (0,1)", "1x RTX 5090 2.1GB (0)", "1x RTX 5090 2.1GB (1)", "1x RTX 5090 1.8GB (2)"],
        ),
        # Chained drift [82G, 91G, 100G] is 100% permutation-invariant
        (
            (
                (0, "H100", 90, 82 << 30),
                (1, "H100", 90, 91 << 30),
                (2, "H100", 90, 100 << 30),
            ),
            ["auto", "2x H100 100GB (1,2)", "1x H100 100GB (1)", "1x H100 100GB (2)", "1x H100 82GB (0)"],
        ),
        (
            (
                (0, "H100", 90, 100 << 30),
                (1, "H100", 90, 82 << 30),
                (2, "H100", 90, 91 << 30),
            ),
            ["auto", "2x H100 100GB (0,2)", "1x H100 100GB (0)", "1x H100 100GB (2)", "1x H100 82GB (1)"],
        ),
        # Selective Pass 2->3 refinement: [4.0GB, 4.49GB, 8.0GB] keeps 8GB and refines colliding 4GB pair
        (
            (
                (0, "OEM GPU", 86, 4 << 30),
                (1, "OEM GPU", 86, int(4.49 * (1 << 30))),
                (2, "OEM GPU", 86, 8 << 30),
            ),
            ["auto", "1x OEM GPU 8GB (2)", "1x OEM GPU 4.5GB (1)", "1x OEM GPU 4.0GB (0)"],
        ),
        # sm=0 uses SM0.0 (aligned 1:1 with SDK)
        (
            (
                (0, "Unknown GPU", 89, 12 << 30),
                (1, "Unknown GPU", 0, 12 << 30),
            ),
            ["auto", "1x Unknown GPU SM8.9 (0)", "1x Unknown GPU SM0.0 (1)"],
        ),
        # ANSI escape bytes strip cleanly to RTX 5090
        (
            ((0, "\x1b[31mNVIDIA GeForce RTX 5090\x1b[0m", 120, 32 << 30),),
            ["auto", "1x RTX 5090 (0)"],
        ),
    ]
    for raw_inv, expected in vectors:
        inv = tuple(qmg.GpuInfo(*row) for row in raw_inv)
        assert qmg.gpu_devices_choices(gpu_probe=lambda i=inv: i) == expected, (raw_inv, expected)

    # Duplicate GPU index in inventory MUST fail closed
    dup_inv = (qmg.GpuInfo(0, "RTX 5090", 120, 32 << 30), qmg.GpuInfo(0, "RTX 5090", 120, 32 << 30))
    _assert_raises(ValueError, qmg.probe_gpu_inventory, gpu_probe=lambda: dup_inv)
    _assert_raises(ValueError, qmg.list_gpu_combinations, gpu_probe=lambda: dup_inv)

    # Sparse GPU indices (0, 2) advertise and round-trip cleanly without out-of-range error
    sparse_inv = (qmg.GpuInfo(0, "RTX 5090", 120, 32 << 30), qmg.GpuInfo(2, "RTX 5090", 120, 32 << 30))
    assert qmg.gpu_devices_choices(gpu_probe=lambda: sparse_inv) == [
        "auto",
        "2x RTX 5090 (0,2)",
        "1x RTX 5090 (0)",
        "1x RTX 5090 (2)",
    ]
    cfg_sparse = qmg.resolve_loader_parallel_config(None, "2x RTX 5090 (0,2)", gpu_probe=lambda: sparse_inv)
    assert cfg_sparse is not None and cfg_sparse["devices"] == [0, 2] and cfg_sparse["primary_device"] == 0
    vsr_par, _vsr_sm, vsr_cnt = qmg.resolve_vsr_loader_parallel_config(None, "2x RTX 5090 (0,2)", gpu_probe=lambda: sparse_inv)
    assert vsr_par is not None and vsr_par["devices"] == [0, 2] and vsr_cnt() == 3


def test_mutation_gpu_combo_guards():
    """M01-M04, M07-M11: prove each guard flips its corresponding test RED when mutated."""
    import inspect
    import tempfile

    # M01: removing SM equality allows distinct-SM same-name same-VRAM GPUs to merge
    mut_sm = _load_qmg_mutant([("gpu.sm == grp[\"sm\"]\n                and ", "")])
    _assert_raises(AssertionError, test_gpu_combo_vram_clustering_and_collision_free_disambiguation, mut_sm)

    # M02: reversing parallel_config precedence
    mut_prec = _load_qmg_mutant([("if parallel_config is not None:", "if False and parallel_config is not None:")])
    _assert_raises(AssertionError, test_gpu_devices_vs_parallel_config_precedence_and_edge_types, mut_prec)

    # M03: real source mutation on qf_internal/nodes/loaders.py moving gpu_devices to kwonlyargs
    loaders_path = PLUGIN_ROOT / "qf_internal" / "nodes" / "loaders.py"
    loaders_src = loaders_path.read_text(encoding="utf-8")
    m03_anchor = "refine_steps=None, refine_step_pct=None, refine_step_anchor=None,\n                            gpu_devices=\"auto\"):"
    assert m03_anchor in loaders_src, "M03 anchor missing in loaders.py"
    m03_mut = loaders_src.replace(
        m03_anchor,
        "refine_steps=None, refine_step_pct=None, refine_step_anchor=None, *,\n                            gpu_devices=\"auto\"):",
        1,
    )
    m03_tree = ast.parse(m03_mut, filename=str(loaders_path))
    m03_cls = next(n for n in ast.walk(m03_tree) if isinstance(n, ast.ClassDef) and n.name == "_QuantFuncLoaderBase")
    m03_fn = next(n for n in m03_cls.body if isinstance(n, ast.FunctionDef) and n.name == "VALIDATE_INPUTS")
    assert "gpu_devices" not in [a.arg for a in m03_fn.args.args], "M03 mutant still had positional gpu_devices"
    assert "gpu_devices" in [a.arg for a in m03_fn.args.kwonlyargs]

    # M04: real source mutation on qf_internal/nodes/loaders.py changing (world & (world - 1)) != 0 -> world % 2 == 1
    m04_anchor = "elif world >= 3 and (world & (world - 1)) != 0:"
    assert m04_anchor in loaders_src, "M04 anchor missing in loaders.py"
    m04_mut = loaders_src.replace(m04_anchor, "elif world >= 3 and (world % 2) == 1:", 1)
    pkg_name, _mod = _load_comfy_nodes_module()
    try:
        if not _mod.NODE_CLASS_MAPPINGS:
            if _is_comfy_importable():
                raise AssertionError("NODE_CLASS_MAPPINGS is empty even though ComfyUI is importable")
            print("[SKIP] test_mutation_gpu_combo_guards (M04 live loaders): comfy not importable here (set COMFY_ROOT)")
        else:
            import importlib
            loaders_mod = importlib.import_module(f"{pkg_name}.qf_internal.nodes.loaders")
            qmg_live = importlib.import_module(f"{pkg_name}.qf_multigpu")
            mut_ns = dict(loaders_mod.__dict__)
            exec(compile(m04_mut, str(loaders_path), "exec"), mut_ns)  # noqa: S102
            # Execute mutant _run_family_load on missing config.json with world=6: MUST fail stage_split assertion!
            inv_6 = tuple(qmg_live.GpuInfo(i, "RTX 5090", 120, 32 << 30) for i in range(6))
            captured_m04 = []
            orig_probe = qmg_live.probe_gpu_inventory
            orig_load_cfg = loaders_mod._util._load_model_config
            orig_resolve_xfm = loaders_mod._util._resolve_transformer
            orig_shipped = loaders_mod._util._shipped_presets
            orig_builder = loaders_mod._FAMILY_BUILDERS.copy()
            try:
                qmg_live.probe_gpu_inventory = lambda **_kw: inv_6
                loaders_mod._util._resolve_transformer = lambda name: f"/fake/{name}"
                loaders_mod._util._shipped_presets = lambda _fam: ["stub"]
                with tempfile.TemporaryDirectory() as td:
                    loaders_mod._util._load_model_config = lambda _mc, d=td: (d, {"family": "minimax-h3", "file_hints": {}})
                    mut_ns["_FAMILY_BUILDERS"]["minimax-h3"] = lambda **_kw: (
                        captured_m04.append(loaders_mod._util.qfmp.LOADER_PARALLEL_CONFIG.get()) or object()
                    )
                    mut_ns["_run_family_load"](
                        "minimax-h3", "m.safetensors", "stub", False,
                        gpu_devices="6x RTX 5090 (0,1,2,3,4,5)", supports_stage_split_odd_world=True,
                    )
                assert captured_m04[-1]["strategy"] == "auto", f"M04 mutant unexpectedly chose stage_split: {captured_m04}"
            finally:
                qmg_live.probe_gpu_inventory = orig_probe
                loaders_mod._util._load_model_config = orig_load_cfg
                loaders_mod._util._resolve_transformer = orig_resolve_xfm
                loaders_mod._util._shipped_presets = orig_shipped
                loaders_mod._FAMILY_BUILDERS.clear()
                loaders_mod._FAMILY_BUILDERS.update(orig_builder)
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                del sys.modules[k]
    _ = inspect

    # M07: .match() instead of .fullmatch() allows trailing newline
    mut_match = _load_qmg_mutant([("_GPU_COMBO_RE.fullmatch(raw)", "_GPU_COMBO_RE.match(raw)")])
    _assert_raises(AssertionError, test_gpu_combo_adversarial_syntax_redos_and_empty_fail_closed, mut_match)

    # M08: VRAM=0 wildcard merges 12GB and 8GB
    mut_vram0 = _load_qmg_mutant([("if cand_vram == 0 or min_vram == 0 or max_vram == 0:\n        return cand_vram == 0 and min_vram == 0 and max_vram == 0", "if cand_vram == 0 or min_vram == 0 or max_vram == 0:\n        return True")])
    _assert_raises(AssertionError, test_gpu_combo_vram_clustering_and_collision_free_disambiguation, mut_vram0)

    # M09: omitting winmode=0x00000800 on Windows WinDLL
    mut_win = _load_qmg_mutant([('ctypes.WinDLL("nvcuda.dll", winmode=limits.win_load_system32)', 'ctypes.WinDLL("nvcuda.dll")')])
    _assert_raises(AssertionError, test_probe_gpu_inventory_four_tiers_zero_ctx_and_winmode, mut_win)

    # M10: bypassing live by_label lookup accepts foreign combo
    mut_foreign = _load_qmg_mutant([("if raw in by_label:\n        return by_label[raw]", "if True:\n        return GpuCombo(raw, parse_gpu_combo_syntax(raw), 0, raw, 0)")])
    _assert_raises(AssertionError, test_gpu_combo_cross_machine_portability_and_single_probe, mut_foreign)

    # M11a: dropping eff_count_probe hits _default_device_count poison guard
    mut_probe_cnt = _load_qmg_mutant([
        ("else (lambda: (max(g.index for g in inventory) + 1) if inventory else 0)", "else None"),
    ])
    _assert_raises(AssertionError, test_gpu_combo_cross_machine_portability_and_single_probe, mut_probe_cnt)

    # M11b: dropping eff_sm_probe causes unexpected _default_device_sm call
    mut_probe_sm = _load_qmg_mutant([
        ("else (lambda d: inv_sm_map.get(int(d)) if (inv_sm_map.get(int(d)) or 0) > 0 else None)", "else None"),
    ])
    _assert_raises(AssertionError, test_gpu_combo_cross_machine_portability_and_single_probe, mut_probe_sm)


def test_comfy_present_empty_mappings_fails_closed():
    """Verify Comfy-present import failures raise AssertionError instead of silently skipping."""
    orig_loader = globals()["_load_comfy_nodes_module"]
    orig_avail = globals()["_is_comfy_importable"]
    try:
        globals()["_is_comfy_importable"] = lambda: True
        globals()["_load_comfy_nodes_module"] = lambda: (
            "_qf_broken_pkg",
            types.SimpleNamespace(NODE_CLASS_MAPPINGS={}),
        )
        _assert_raises(AssertionError, test_all_17_loaders_expose_gpu_devices_and_pos_validate_inputs)
        _assert_raises(AssertionError, test_odd_world_strategy_matrix_h3_dit_vsr_and_corrupt_cfg)
        _assert_raises(AssertionError, test_single_nonzero_gpu_dropdown_dit_and_all_4_vsr_loaders)
        _assert_raises(AssertionError, test_mutation_gpu_combo_guards)
    finally:
        globals()["_load_comfy_nodes_module"] = orig_loader
        globals()["_is_comfy_importable"] = orig_avail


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
