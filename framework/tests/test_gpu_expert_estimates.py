# SPDX-License-Identifier: Apache-2.0
"""GPU estimates follow the native CUDA/ROCm expert executor's per-layer formats."""

import copy
import re
from dataclasses import replace
from pathlib import Path

import pytest
from test_decode_profiling import setup, synthetic_row
from test_strategy_inputs import ENGINE_FIXTURE, Q4_K, Q8_0, TYPES, engine_facts, moe

from chelaserver.app import catalog
from chelaserver.machine.store import load
from chelaserver.strategy.estimate import decode_estimate, dense_decode_estimate
from chelaserver.strategy.inputs import (
    GPUState,
    RuntimeFacts,
    facts_from_engine,
    model_facts_from,
    model_facts_json,
)
from chelaserver.strategy.kernels import GPU_EXPERT_TYPES

Q2_K, IQ2_XXS, TQ2_0 = 10, 16, 35


def model(monkeypatch, up, gate, down):
    for kind, fmt in (
        (Q2_K, ("q2_K", 256, 84)),
        (IQ2_XXS, ("iq2_xxs", 256, 66)),
        (TQ2_0, ("tq2_0", 256, 66)),
    ):
        monkeypatch.setitem(TYPES, kind, fmt)
    tensors, kv = moe(
        "qwen35moe",
        layers=2,
        experts=8,
        used=4,
        latent=512,
        hidden=256,
        up=up,
        gate=gate,
        down=down,
    )
    return facts_from_engine(engine_facts(tensors, kv))


def estimate(c, rt, facts):
    return decode_estimate(c, facts, facts.dense_bytes, rt, "linux", c["storage"][0]["drive_key"])


@pytest.mark.parametrize(
    ("up", "gate", "down", "reason"),
    [
        (TQ2_0, TQ2_0, TQ2_0, "no CUDA matrix-vector kernel"),
        ([Q4_K, IQ2_XXS], [Q4_K, IQ2_XXS], [Q4_K, Q2_K], "IQ2_XXS/Q2_K expert format is retired"),
        ([Q4_K, IQ2_XXS], [Q4_K, IQ2_XXS], [Q2_K, Q4_K], None),
        (Q4_K, IQ2_XXS, Q2_K, None),  # The retired pairing concerns up, not gate.
        (Q8_0, Q8_0, Q8_0, None),
    ],
)
def test_the_gpu_launch_checks_actual_formats_before_pricing(monkeypatch, up, gate, down, reason):
    c, rt = setup()
    facts = model(monkeypatch, up, gate, down)
    actual = estimate(c, rt, facts)
    assert estimate(c, rt, model_facts_from(model_facts_json(facts))) == actual
    if reason:
        assert actual.tokens_per_second is None and reason in actual.detail and not actual.scenarios
    else:
        assert actual.tokens_per_second > 0 and actual.components["gpu_experts_ms"] > 0
    cpu = estimate(c, replace(rt, gpu_backends=()), facts)
    assert cpu.tokens_per_second > 0 and cpu.components["gpu_experts_ms"] == 0


@pytest.mark.parametrize("device", ["untimed", "unified", "rocm"])
def test_an_active_gpu_tier_checks_formats_even_without_a_single_measured_device(
    monkeypatch, device
):
    c, rt = setup()
    if device == "untimed":
        c["gpus"][0].pop("decode_compute")
    if device == "unified":
        c["memory"]["unified"] = True
    if device == "rocm":
        rt = replace(rt, gpu_backends=("ROCm",), gpus=(replace(rt.gpus[0], backend="ROCm"),))
    result = estimate(c, rt, model(monkeypatch, TQ2_0, TQ2_0, TQ2_0))
    assert result.tokens_per_second is None and "no CUDA matrix-vector kernel" in result.detail


@pytest.mark.parametrize("unified", [True, False], ids=["unified", "discrete"])
def test_gpu_work_and_the_busy_reserve_take_host_memory_on_a_unified_machine(monkeypatch, unified):
    c, rt = setup()
    c["memory"]["unified"] = unified
    facts = model(monkeypatch, Q8_0, Q8_0, Q8_0)

    def capacity(runtime, gpu_work_bytes=0):
        result = decode_estimate(
            c,
            facts,
            facts.dense_bytes,
            runtime,
            "linux",
            c["storage"][0]["drive_key"],
            gpu_work_bytes=gpu_work_bytes,
        )
        return result.components["host_cache_capacity_bytes"]

    idle = capacity(rt)
    busy = replace(rt, gpus=(replace(rt.gpus[0], processes=1),))
    work = 16 << 30
    assert capacity(rt, work) == (idle - work if unified else idle)
    assert capacity(busy) == (idle - (1 << 30) if unified else idle)


def test_gpu_expert_types_match_the_native_mmvq_switch():
    source = (ENGINE_FIXTURE.parents[4] / "engine/ggml/src/ggml-cuda/mmvq.cu").read_text()
    function = source.split('extern "C" bool ggml_cuda_moe_stream_mmvq_supports(', 1)[1]
    cases = function.split("return true;", 1)[0]
    assert GPU_EXPERT_TYPES == set(re.findall(r"case GGML_TYPE_(\w+):", cases))


def test_old_mixed_receipts_distinguish_missing_pairing_from_a_known_refusal(monkeypatch):
    c, rt = setup()
    for down, detail in (([Q2_K, Q4_K], "recorded role counts"), (Q2_K, "format is retired")):
        facts = model(monkeypatch, [IQ2_XXS, Q4_K], [IQ2_XXS, Q4_K], down)
        recorded = model_facts_json(facts)
        assert ("layer_formats" in recorded["experts"]) == isinstance(down, list)
        recorded["experts"].pop("layer_formats", None)
        legacy = model_facts_from(recorded)
        gpu = estimate(c, rt, legacy)
        assert gpu.tokens_per_second is None and detail in gpu.detail
        assert estimate(c, replace(rt, gpus=()), legacy).tokens_per_second > 0


def test_recorded_expert_types_accept_ggml_spelling(monkeypatch):
    c, rt = setup()
    recorded = model_facts_json(model(monkeypatch, [IQ2_XXS, Q4_K], [IQ2_XXS, Q4_K], [Q2_K, Q4_K]))
    for fmt in recorded["experts"]["layer_formats"]:
        fmt.update({role: weight.lower() for role, weight in fmt.items()})
    assert "format is retired" in estimate(c, rt, model_facts_from(recorded)).detail


def test_ordinary_records_keep_their_previous_fields(monkeypatch):
    for facts in (
        model(monkeypatch, Q8_0, Q8_0, Q8_0),
        model(monkeypatch, [Q4_K, Q8_0], [Q4_K, Q8_0], Q4_K),
    ):
        recorded = model_facts_json(facts)
        assert "layer_formats" not in recorded["experts"]
        assert model_facts_from(recorded) == facts


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        (
            (Q8_0,) * 3,
            (TQ2_0,) * 3,
            "GPU expert layer: no CUDA matrix-vector kernel for tq2_0/tq2_0/tq2_0 experts",
        ),
        (
            (TQ2_0,) * 3,
            (IQ2_XXS, IQ2_XXS, Q2_K),
            "GPU expert layer: no CUDA matrix-vector kernel for tq2_0/tq2_0/tq2_0 experts",
        ),
        ((IQ2_XXS, IQ2_XXS, Q2_K), (TQ2_0,) * 3, "IQ2_XXS/Q2_K expert format is retired"),
    ],
)
def test_report_the_first_native_failure_for_real_layer_combinations(
    monkeypatch, first, second, reason
):
    c, rt = setup()
    facts = model(monkeypatch, *([a, b] for a, b in zip(first, second)))
    assert estimate(c, rt, facts).detail == reason
    recorded = model_facts_json(facts)
    assert estimate(c, rt, model_facts_from(recorded)).detail == reason
    del recorded["experts"]["layer_formats"]
    legacy = estimate(c, rt, model_facts_from(recorded))
    assert legacy.tokens_per_second is None and "first failing" in legacy.detail
    assert "q8_0/q8_0/tq2_0" not in legacy.detail


def test_one_possible_missing_kernel_signature_needs_no_additional_record_field(monkeypatch):
    c, rt = setup()
    facts = model(monkeypatch, Q8_0, Q8_0, [Q4_K, TQ2_0])
    recorded = model_facts_json(facts)
    assert "layer_formats" not in recorded["experts"]
    assert estimate(c, rt, model_facts_from(recorded)).detail == (
        "GPU expert layer: no CUDA matrix-vector kernel for q8_0/q8_0/tq2_0 experts"
    )


def test_unified_gpu_elastic_homing_prices_full_fit_on_gpu_and_spilled_on_host():
    gib = 1 << 30
    gb10 = load(Path(__file__).parent / "fixtures/machine/linux-arm-gb10.json")
    gb10["gpus"][0]["decode_compute"] = [
        synthetic_row("Q8_0", rate=240e9),
        synthetic_row("Q4_K", rate=240e9),
        synthetic_row("MXFP4", rate=240e9),
    ]
    qwen4 = next(m for m in catalog.MODELS if "Qwen4-35B-A3B" in m.repo)
    drive = gb10["storage"][0]["drive_key"]
    cpus = tuple(row["id"] for row in gb10["cpu"]["logical"])
    uuid = gb10["gpus"][0]["uuid"]

    # Full-fit on unified GPU (110 GiB available > ~21.2 GiB dense_read + routed):
    # elastic GPU homing prices both dense and all routed experts natively on GPU.
    full_rt = RuntimeFacts(cpus, (GPUState(uuid, 110 * gib, 0),), 110 * gib)
    homed = decode_estimate(gb10, qwen4.facts, qwen4.dense_read_bytes, full_rt, "linux", drive)
    assert homed.tokens_per_second is not None and homed.tokens_per_second > 50
    assert homed.components["gpu_hit_fraction"] == 1.0
    assert homed.components["gpu_execution_fraction"] == 1.0
    assert homed.components["cpu_experts_ms"] == 0.0
    assert homed.components["h2d_ms"] == 0.0
    assert homed.components["storage_ms"] == 0.0
    assert homed.components["gpu_experts_ms"] > 0.0
    assert homed.components["gpu_cache_capacity_bytes"] == 0.0
    assert homed.components["dense_ms"] == pytest.approx(1e3 * qwen4.dense_read_bytes / 240e9)
    assert any("elastic GPU homing" in note for note in homed.assumptions)

    # Full-fit unified homing needs neither CPU compute nor drive measurements.
    gpu_only = copy.deepcopy(gb10)
    gpu_only["compute"]["cpu"] = []
    gpu_only["memory"]["dram_read_Bps"] = []
    gpu_only["storage"] = []
    assert (
        decode_estimate(
            gpu_only, qwen4.facts, qwen4.dense_read_bytes, full_rt, "linux", None
        ).tokens_per_second
        == homed.tokens_per_second
    )

    # Spilled unified budget (20 GiB available < ~21.2 GiB + 4 GiB headroom):
    # 0 layers homed on SSD-spilled UMA, falling back to host/SSD streaming.
    spilled_rt = RuntimeFacts(cpus, (GPUState(uuid, 20 * gib, 0),), 20 * gib)
    spilled = decode_estimate(gb10, qwen4.facts, qwen4.dense_read_bytes, spilled_rt, "linux", drive)
    assert spilled.tokens_per_second is not None
    assert spilled.tokens_per_second < homed.tokens_per_second
    assert spilled.components["gpu_hit_fraction"] == 0.0
    assert spilled.components["gpu_experts_ms"] == 0.0
    assert spilled.components["cpu_experts_ms"] > 0.0
    assert spilled.components["storage_ms"] > 0.0
    assert spilled.components["gpu_cache_capacity_bytes"] == 0.0

    # Dense models that fit in unified GPU memory also use measured unified GPU matvec rates.
    gemma = next(m for m in catalog.MODELS if m.facts.experts is None)
    dense_gpu = dense_decode_estimate(gb10, gemma.dense_read_bytes, full_rt, model=gemma.facts)
    assert dense_gpu.reference_scenario == "dense_pipeline"
    assert dense_gpu.components["h2d_ms"] == 0.0
    assert dense_gpu.components["dense_drive_bytes"] == 0.0
    assert dense_gpu.tokens_per_second == pytest.approx(240e9 / gemma.dense_read_bytes)
