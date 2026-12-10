# SPDX-License-Identifier: Apache-2.0
"""Paired parallel drafting (DSpark / DFlash2 / DFlash) on Qwen4: discovery, engine facts,
cost model, unified launch planning, CLI flags, and HF-to-GGUF conversion."""

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_draft_head import FLASH_SHAPE, NEVER, PAYS, Files, linux_launch, probe, touch
from test_launch_strategy import native, resolved, strategic
from test_strategy_inputs import EngineHost, recorded_facts
from test_strategy_inputs import moe as moe_facts

from chelaserver.app import command as app_command
from chelaserver.launch import typed_command
from chelaserver.launch.live import LiveArtifacts
from chelaserver.launch.typed import (
    PAIRED_DRAFT_ARCHITECTURES,
    paired_draft_kind,
    paired_draft_model,
    paired_drafts,
)
from chelaserver.launch.types import Fact, LaunchInput
from chelaserver.strategy.drafting import drafting
from chelaserver.strategy.inputs import (
    combine_paired_facts,
    facts_from_engine,
    model_facts_from,
    model_facts_json,
)
from chelaserver.strategy.weights import dense_weights

QWEN4 = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
REPO_ROOT = Path(__file__).resolve().parents[2]


def companion_engine_raw(
    path: str,
    *,
    kind: str = "draft-dflash2",
    block_size: int = 8,
    dense_bytes: int = 4096,
    lookup_bytes: int = 8192,
) -> dict[str, object]:
    """Synthetic --ssd-model-facts JSON for a standalone DFlash / DFlash2 / DSpark companion."""
    tensors: list[dict[str, object]] = [
        {
            "name": "blk.0.attn_q.weight",
            "type": "Q8_0",
            "shape": [64, 64],
            "file": 0,
            "offset": 0,
            "bytes": dense_bytes,
        },
        {
            "name": "output_norm.weight",
            "type": "F32",
            "shape": [64],
            "file": 0,
            "offset": dense_bytes,
            "bytes": 256,
        },
    ]
    metadata: dict[str, object] = {
        "general.architecture": "dflash",
        "dflash.block_size": block_size,
    }
    if kind == "draft-dspark":
        metadata["dflash.sample_from_anchor"] = True
        tensors.append(
            {
                "name": "markov_w1.weight",
                "type": "F16",
                "shape": [32, 128],
                "file": 0,
                "offset": dense_bytes + 256,
                "bytes": lookup_bytes,
            }
        )
        tensors.append(
            {
                "name": "mask_embd.weight",
                "type": "F32",
                "shape": [64, max(1, block_size - 1)],
                "file": 0,
                "offset": dense_bytes + 256 + lookup_bytes,
                "bytes": 512,
            }
        )
    elif kind == "draft-dflash2":
        metadata["dflash.selector_top_k"] = 8
        tensors.append(
            {
                "name": "selector_hidden.weight",
                "type": "Q8_0",
                "shape": [64, 16],
                "file": 0,
                "offset": dense_bytes + 256,
                "bytes": 1024,
            }
        )
        tensors.append(
            {
                "name": "selector_predecessor.weight",
                "type": "F16",
                "shape": [16, 128],
                "file": 0,
                "offset": dense_bytes + 1280,
                "bytes": lookup_bytes // 2,
            }
        )
        tensors.append(
            {
                "name": "selector_successor.weight",
                "type": "F16",
                "shape": [16, 128],
                "file": 0,
                "offset": dense_bytes + 1280 + lookup_bytes // 2,
                "bytes": lookup_bytes // 2,
            }
        )
    return {
        "version": 1,
        "architecture": "dflash",
        "layers": 1,
        "draft_layers": 0,
        "files": [path],
        "metadata": metadata,
        "tensors": tensors,
        "experts": None,
    }


def companion_recorded(path: str, **kwargs: object) -> dict[str, object]:
    raw = companion_engine_raw(path, **kwargs)  # type: ignore[arg-type]
    facts = facts_from_engine(raw)
    read = dense_weights(raw).active_bytes
    return model_facts_json(replace(facts, dense_read_bytes=read))


def test_paired_draft_names_and_kinds():
    assert PAIRED_DRAFT_ARCHITECTURES == frozenset({"qwen4exp"})
    assert paired_draft_kind("dspark-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dspark"
    assert paired_draft_kind("Qwen4-35B-A3B-DSpark-Q8_0.gguf") == "draft-dspark"
    assert paired_draft_kind("dflash2-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dflash2"
    assert paired_draft_kind("dflash-Qwen4-35B-A3B-Q8_0.gguf") == "draft-dflash"
    assert paired_draft_kind("mtp-Qwen4-35B-A3B-Q8_0.gguf") is None

    assert paired_draft_model("dspark-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert paired_draft_model("Qwen4-35B-A3B-DSpark-Q8_0.gguf") == "qwen4-35b-a3b"
    assert paired_draft_model("dflash2-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert paired_draft_model("dflash-Qwen4-35B-A3B-F16.gguf") == "qwen4-35b-a3b"


def test_paired_draft_discovery_returns_all_matching_candidates(tmp_path):
    model = touch(tmp_path / "qwen4" / "UD-Q4_K_M" / QWEN4)
    dflash2 = touch(tmp_path / "qwen4" / "UD-Q4_K_M" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf", 12)
    dflash = touch(tmp_path / "qwen4" / "dflash-Qwen4-35B-A3B-Q4_0.gguf", 4)
    dspark = touch(tmp_path / "qwen4" / "DSpark" / "dspark-Qwen4-35B-A3B-Q8_0.gguf", 10)
    assert paired_drafts(Files(), model, os.path) == sorted([dflash2, dflash, dspark])

    # Drafters belonging to another model are ignored.
    other = touch(tmp_path / "other" / QWEN4)
    touch(tmp_path / "other" / "dspark-Qwen3.6-35B-A3B-Q8_0.gguf", 8)
    assert paired_drafts(Files(), other, os.path) == []


def test_companion_facts_exclude_lookup_tables_and_count_borrowed_weights_once(tmp_path):
    companion = str(tmp_path / "dspark-Qwen4-35B-A3B-Q8_0.gguf")
    raw_dspark = companion_engine_raw(
        companion, kind="draft-dspark", block_size=8, dense_bytes=4096, lookup_bytes=8192
    )
    host = EngineHost(raw_dspark)
    adapter = LiveArtifacts(LaunchInput("", ()), host=host)
    queried = adapter(Fact("draft_model_facts", ("/bin/server", companion))).value
    assert host.asked == [["/bin/server", "--ssd-model-facts", companion]]

    comp_facts = model_facts_from(queried)
    assert comp_facts.architecture == "dflash"
    assert comp_facts.draft_spec_type == "draft-dspark"
    assert comp_facts.draft_max_tokens == 8
    # Resident counts all companion tensors (4096 + 256 + 8192 + 512), while active excludes
    # GET_ROWS lookup tables (markov_w1.weight and mask_embd.weight).
    assert comp_facts.dense_bytes == 4096 + 256 + 8192 + 512
    assert comp_facts.dense_read_bytes == 4096 + 256

    # DFlash2 excludes selector_predecessor.weight and selector_successor.weight from active reads.
    raw_dflash2 = companion_engine_raw(
        str(tmp_path / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"),
        kind="draft-dflash2",
        block_size=16,
        dense_bytes=4096,
        lookup_bytes=12000,
    )
    df2_facts = facts_from_engine(raw_dflash2)
    assert df2_facts.draft_spec_type == "draft-dflash2"
    assert df2_facts.draft_max_tokens == 15
    assert dense_weights(raw_dflash2).active_bytes == 4096 + 256 + 1024

    # Combining with target adds only companion tensors; borrowed target weights stay counted once.
    target = model_facts_from(
        recorded_facts(*moe_facts("qwen4exp", layers=2, **FLASH_SHAPE), path=str(tmp_path / QWEN4))
    )
    target_read = target.dense_bytes if target.dense_read_bytes is None else target.dense_read_bytes
    combined = combine_paired_facts(target, comp_facts)
    assert combined.dense_bytes == target.dense_bytes + comp_facts.dense_bytes
    assert combined.dense_read_bytes == target_read + (4096 + 256)
    assert combined.draft_layers == 0
    assert combined.draft_max_tokens == 8
    assert combined.draft_spec_type == "draft-dspark"


def test_parallel_drafting_cost_model_charges_one_draft_pass_per_block():
    # 8 rows (n=0..7) with sublinear target dense cost and a 10 ms draft pass.
    rows = (10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0)
    seq = drafting(rows, 10.0, 0.0, 0.0, 2, 0, parallel=False)
    par = drafting(rows, 10.0, 0.0, 0.0, 2, 0, parallel=True)
    # Sequential pays n * 10 ms -> cannot beat 10 ms/tok at any length > 0.
    assert seq.length is None
    # Parallel pays a single 10 ms draft pass once for the whole block -> pays at length 7:
    # (17 + 10) / 8 = 3.375 ms/tok < 10 ms/tok!
    assert par.length == 7
    assert par.costs_ms[par.length - 1] == pytest.approx((17.0 + 10.0) / 8.0)


def qwen4_paired_launch(
    tmp_path,
    companions=(),
    *,
    measured=None,
    also_mtp=False,
    companion_facts=None,
):
    inputs, spec, host, adapter, out = strategic(tmp_path)
    directory = tmp_path / "models" / "Qwen4-35B-A3B-UD-Q4_K_M"
    model = touch(directory / QWEN4)
    host["model_facts"] = recorded_facts(
        *moe_facts("qwen4exp", layers=2, **FLASH_SHAPE), path=model
    )
    facts_by_head: dict[str, object] = {}
    drafters: dict[str, str] = {}
    for item in companions:
        if isinstance(item, tuple):
            name, kind, block_size = item
        else:
            name = item
            kind = paired_draft_kind(name) or "draft-dflash"
            block_size = 8
        path = touch(directory / name, 16)
        drafters[name] = path
        facts_by_head[path] = (
            companion_facts[name]
            if companion_facts and name in companion_facts
            else companion_recorded(path, kind=kind, block_size=block_size)
        )
    mtp_path = None
    if also_mtp:
        mtp_path = touch(tmp_path / "models" / "mtp-Qwen4-35B-A3B-Q4_0.gguf", 8)
        loaded = recorded_facts(*moe_facts("qwen4exp", layers=3, **FLASH_SHAPE), path=model)
        facts_by_head[mtp_path] = dict(loaded, draft_layers=1)
    if facts_by_head:
        host["draft_model_facts"] = facts_by_head
    if measured is not None:
        host["decode_probe"] = measured
    template = tmp_path / "repo" / "engine/models/templates/muse-spark.jinja"
    spec = replace(spec, model=model, template=str(template), settings_file=None)
    return inputs, spec, adapter, out, drafters, mtp_path


@linux_launch
def test_launch_strategy_compares_paired_and_mtp_and_passes_block_bound(tmp_path):
    # DSpark beats MTP on cost -> DSpark wins and launches with its supported block bound (8),
    # even when the all-accepted optimum is shorter (e.g. 5), leaving runtime length to spec_adapt.
    dspark_probe = probe([10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 20.0, 30.0, 40.0], draft=1.5)
    mtp_probe = probe([10.0, 10.6, 11.2, 11.8], draft=2.0)
    inputs, spec, adapter, out, drafters, mtp_path = qwen4_paired_launch(
        tmp_path / "dspark-wins",
        [("dspark-Qwen4-35B-A3B-Q8_0.gguf", "draft-dspark", 8)],
        also_mtp=True,
    )
    dspark = drafters["dspark-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {dspark: dspark_probe, mtp_path: mtp_probe}
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dspark",
        "--spec-draft-model",
        dspark,
        "--spec-draft-n-max",
        "8",
    ]
    assert native(out, spec).at("expert.source").value == (spec.model,)
    assert any("draft head: loaded;" in note for note in line["strategy"]["notes"])

    # When the paired drafter's probe fails, strategy falls back to evaluating MTP.
    inputs, spec, adapter, out, drafters, mtp_path = qwen4_paired_launch(
        tmp_path / "fallback-mtp",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        also_mtp=True,
    )
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {dflash2: "probe failed", mtp_path: PAYS}
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-mtp",
        "--spec-draft-model",
        mtp_path,
        "--spec-draft-n-max",
        "3",
    ]
    assert native(out, spec).at("expert.source").value == (spec.model, mtp_path)
    assert any("probe failed" in note for note in line["strategy"]["notes"])

    # When both DSpark and DFlash2 exist, strategy chooses by measured cost, not filename order.
    inputs, spec, adapter, out, drafters, _ = qwen4_paired_launch(
        tmp_path / "cost-wins",
        [
            ("dspark-Qwen4-35B-A3B-Q8_0.gguf", "draft-dspark", 8),
            ("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 16),
        ],
    )
    dspark = drafters["dspark-Qwen4-35B-A3B-Q8_0.gguf"]
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    adapter.host["decode_probe"] = {
        dspark: probe([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0], draft=8.0),
        dflash2: probe([10.0] + [10.2 + 0.2 * i for i in range(15)], draft=1.5),
    }
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-dflash2",
        "--spec-draft-model",
        dflash2,
        "--spec-draft-n-max",
        "15",
    ]


@linux_launch
def test_unified_gpu_homing_rejects_spilling_companion_drafter(tmp_path):
    # On a unified GPU (GB10-like) where the plain model fits natively in unified memory
    # (elastic GPU homing), a heavy companion drafter that overflows the unified budget and
    # pushes routed experts onto CPU/SSD must be priced against GPU-homed plain experts and
    # rejected.
    from functools import partial

    from test_decode_profiling import synthetic_row

    from chelaserver.launch.prepare import prepare
    from chelaserver.launch.typed import resolve_typed
    from chelaserver.machine.characteristics import dumps as dump_characteristics
    from chelaserver.machine.store import load as load_characteristics

    gib = 1 << 30
    gb10 = load_characteristics(Path(__file__).parent / "fixtures/machine/linux-arm-gb10.json")
    gb10["gpus"][0]["decode_compute"] = [
        synthetic_row("Q8_0", rate=240e9),
        synthetic_row("Q4_K", rate=240e9),
        synthetic_row("MXFP4", rate=240e9),
    ]
    gb10["memory"]["total_bytes"] = 24 * gib
    gb10["gpus"][0]["vram_total_bytes"] = 24 * gib

    inputs, spec, adapter, out, drafters, _ = qwen4_paired_launch(
        tmp_path / "uma-spill",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
    )
    dflash2 = drafters["dflash2-Qwen4-35B-A3B-Q8_0.gguf"]
    # Build a target model whose routed experts (~13.4 GiB) + dense (1 GiB) fit inside
    # the 24 GiB - 4 GiB unified headroom = 20 GiB room (unified GPU homing), while a heavy
    # 10 GiB companion overflows unified memory and spills routed experts onto CPU/SSD.
    big_shape = dict(experts=128, used=8, latent=2048, hidden=1024, gate=8, up=8, down=8)
    target_facts = recorded_facts(*moe_facts("qwen4exp", layers=16, **big_shape), path=spec.model)
    target_facts["dense_bytes"] = 1 * gib
    target_facts["dense_read_bytes"] = 1 * gib
    adapter.host["model_facts"] = target_facts
    adapter.host["draft_model_facts"] = {
        dflash2: companion_recorded(
            dflash2, kind="draft-dflash2", block_size=8, dense_bytes=10 * gib, lookup_bytes=0
        )
    }
    adapter.host["machine_characteristics"] = dump_characteristics(gb10)
    adapter.host["model_drive_key"] = gb10["storage"][0]["drive_key"]
    adapter.host["runtime_facts"] = {
        "cpus": [row["id"] for row in gb10["cpu"]["logical"]],
        "gpus": [{"uuid": gb10["gpus"][0]["uuid"], "free_bytes": 24 * gib, "processes": 0}],
        "available_bytes": 24 * gib,
    }
    # Probe for the spilled companion has sink_ms > 0; dense alone looks favorable (4.0 -> 6.8 ms
    # over 8 rows), but losing unified GPU homing pushes routed experts far above plain_ms.
    adapter.host["decode_probe"] = {
        dflash2: probe([4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8, 7.2], draft=1.5)
    }
    outputs = []
    result = prepare(
        inputs,
        resolver=partial(
            resolve_typed, spec=spec, platform="linux", directory=str(out), memory=24 * gib
        ),
        observe=adapter,
        emit=outputs.append,
    )
    line = [json.loads(o.text) for o in outputs if o.channel == "stdout"][-1]
    assert result.code == 0 and "--spec-type" not in result.argv and dflash2 not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(f"draft head: {dflash2} left out; ")


@linux_launch
def test_draft_model_flag_normalizes_into_user_override_handling(tmp_path):
    measured = probe([10.0, 10.4, 10.8, 11.2, 11.6, 12.0, 12.4, 12.8], draft=2.5)
    # --draft-model off normalizes into --spec-type none via user_speculates().
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(
        tmp_path / "off",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        measured=measured,
        also_mtp=True,
    )
    result, line, _ = resolved(inputs, replace(spec, draft_model="off"), adapter, out)
    assert result.code == 0
    assert list(result.argv[-2:]) == ["--spec-type", "none"]
    assert "--spec-draft-model" not in result.argv
    assert line["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"

    # Explicit --draft-model PATH normalizes into --spec-draft-model PATH via user_speculates().
    custom = touch(tmp_path / "custom-dspark.gguf", 16)
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(
        tmp_path / "explicit",
        [("dflash2-Qwen4-35B-A3B-Q8_0.gguf", "draft-dflash2", 8)],
        measured=NEVER,
        also_mtp=True,
    )
    result, line, _ = resolved(inputs, replace(spec, draft_model=custom), adapter, out)
    assert result.code == 0
    assert "--spec-type" not in result.argv
    assert list(result.argv[-2:]) == ["--spec-draft-model", custom]
    assert line["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"

    # Missing explicit --draft-model fails clearly.
    inputs, spec, adapter, out, _, _ = qwen4_paired_launch(tmp_path / "missing", (), measured=PAYS)
    with pytest.raises(ValueError, match="missing draft GGUF file"):
        resolved(inputs, replace(spec, draft_model=str(tmp_path / "nope.gguf")), adapter, out)


def test_cli_parsers_expose_draft_model():
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command")
    typed_command.add_command(sub)
    app_command.add_commands(sub)

    launch_args = root.parse_args(
        [
            "launch",
            "--dry-run",
            "--model",
            "m.gguf",
            "--runtime-policy",
            "p.json",
            "--draft-model",
            "d.gguf",
        ]
    )
    assert launch_args.draft_model == "d.gguf"

    serve_args = root.parse_args(["serve", "--model", "m.gguf", "--draft-model", "off"])
    assert serve_args.draft_model == "off"

    cli_args = root.parse_args(["cli", "--model", "m.gguf", "--draft-model", "dspark.gguf"])
    assert cli_args.draft_model == "dspark.gguf"


def _write_synthetic_qwen4_target_hf(target_dir: Path, vocab_size: int = 64) -> None:
    """Create a minimal HF Qwen4 target directory using tokenizer-compat/ + ignore_merges."""
    compat = target_dir / "tokenizer-compat"
    compat.mkdir(parents=True, exist_ok=True)
    target_cfg = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4exp",
        "vocab_size": vocab_size,
        "hidden_size": 64,
        "num_hidden_layers": 40,
        "rope_parameters": {
            "rope_theta": 10000000,
            "mrope_section": [11, 11, 10],
        },
    }
    (target_dir / "config.json").write_text(json.dumps(target_cfg), encoding="utf-8")

    vocab = {f"tok{i}": i for i in range(vocab_size - 2)}
    vocab["<|im_end|>"] = vocab_size - 2
    vocab["<|MASK|>"] = vocab_size - 1
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": vocab_size - 2,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": vocab_size - 1,
                "content": "<|MASK|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [],
        },
    }
    (compat / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    (compat / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "<|im_end|>",
                "pad_token": "<|im_end|>",
            }
        ),
        encoding="utf-8",
    )


def _load_converter_module():
    gguf_py = str(REPO_ROOT / "engine" / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    spec = importlib.util.spec_from_file_location(
        "convert_hf_to_gguf_under_test", REPO_ROOT / "engine" / "convert_hf_to_gguf.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_converter(
    converter,
    draft_dir: Path,
    target_dir: Path,
    out_path: Path,
    ftype,
) -> None:
    hparams = converter.ModelBase.load_hparams(draft_dir, False)
    arch = converter.get_model_architecture(hparams, converter.ModelType.TEXT)
    model_cls = converter.ModelBase.from_model_architecture(
        arch, model_type=converter.ModelType.TEXT
    )
    instance = model_cls(
        dir_model=draft_dir,
        ftype=ftype,
        fname_out=out_path,
        target_model_dir=target_dir,
        is_big_endian=False,
        use_temp_file=False,
        eager=True,
        metadata_override=None,
        model_name=None,
        split_max_tensors=0,
        split_max_size=0,
        dry_run=False,
        small_first_shard=False,
    )
    instance.write()


def test_converter_qwen4_dflash2_and_dspark_variants(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    pytest.importorskip("transformers")

    converter = _load_converter_module()
    import gguf  # type: ignore[import-not-found]

    # Simulate Qwen3.5/Qwen4 tokenizer hash so DFlashModel.get_vocab_base_pre's
    # ignore_merges -> "qwen4" promotion is exercised on a tiny 64-token synthetic vocab.
    monkeypatch.setattr(converter.TextModel, "get_vocab_base_pre", lambda self, tokenizer: "qwen35")

    vocab_size = 64
    hidden = 64
    head_dim = 32
    n_head = 2
    n_kv = 2
    n_ff = 128
    target_dir = tmp_path / "qwen4-target"
    _write_synthetic_qwen4_target_hf(target_dir, vocab_size=vocab_size)

    def base_layer_tensors(prefix: str, n_layers: int) -> dict[str, object]:
        t: dict[str, object] = {}
        for i in range(n_layers):
            p = f"{prefix}layers.{i}."
            t[p + "input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
            t[p + "post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
            t[p + "self_attn.q_proj.weight"] = torch.zeros(
                n_head * head_dim, hidden, dtype=torch.bfloat16
            )
            t[p + "self_attn.k_proj.weight"] = torch.zeros(
                n_kv * head_dim, hidden, dtype=torch.bfloat16
            )
            t[p + "self_attn.v_proj.weight"] = torch.zeros(
                n_kv * head_dim, hidden, dtype=torch.bfloat16
            )
            t[p + "self_attn.o_proj.weight"] = torch.zeros(
                hidden, n_head * head_dim, dtype=torch.bfloat16
            )
            t[p + "self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            t[p + "self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            t[p + "mlp.gate_proj.weight"] = torch.zeros(n_ff, hidden, dtype=torch.bfloat16)
            t[p + "mlp.up_proj.weight"] = torch.zeros(n_ff, hidden, dtype=torch.bfloat16)
            t[p + "mlp.down_proj.weight"] = torch.zeros(hidden, n_ff, dtype=torch.bfloat16)
        return t

    # 1) DFlash2DraftModel matching RadixArk/Qwen4-35B-A3B-Dflash2 specforge layout.
    dflash2_dir = tmp_path / "dflash2-hf"
    dflash2_dir.mkdir()
    dflash2_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab_size,
        "num_hidden_layers": 2,
        "intermediate_size": n_ff,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "max_position_embeddings": 1024,
        "rope_theta": 10000000,
        "is_causal": True,
        "use_sliding_window": True,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "has_embed_tokens": False,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": vocab_size - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
            "output_multiplier": 1.0,
        },
    }
    (dflash2_dir / "config.json").write_text(json.dumps(dflash2_cfg), encoding="utf-8")
    t2 = base_layer_tensors("", 2)
    t2["fc.weight"] = torch.zeros(hidden, 5 * hidden, dtype=torch.bfloat16)
    t2["hidden_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    t2["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    t2["candidate_selector.predecessor_codebook"] = torch.zeros(
        vocab_size, 16, dtype=torch.bfloat16
    )
    t2["candidate_selector.successor_codebook"] = torch.zeros(vocab_size, 16, dtype=torch.bfloat16)
    t2["candidate_selector.hidden_projection.weight"] = torch.zeros(
        16, hidden, dtype=torch.bfloat16
    )
    for i in range(2):
        t2[f"layers.{i}.attention_conv.base_kernel"] = torch.zeros(
            2, 2, hidden, dtype=torch.bfloat16
        )
        t2[f"layers.{i}.attention_conv.kernel_projection.weight"] = torch.zeros(
            16, hidden, dtype=torch.bfloat16
        )
        t2[f"layers.{i}.mlp_conv.base_kernel"] = torch.zeros(2, 2, hidden, dtype=torch.bfloat16)
        t2[f"layers.{i}.mlp_conv.kernel_projection.weight"] = torch.zeros(
            16, hidden, dtype=torch.bfloat16
        )
    safetensors_torch.save_file(t2, str(dflash2_dir / "model.safetensors"))

    out_dflash2 = tmp_path / "dflash2.gguf"
    _run_converter(converter, dflash2_dir, target_dir, out_dflash2, gguf.LlamaFileType.MOSTLY_Q8_0)
    r2 = gguf.GGUFReader(str(out_dflash2))
    assert r2.fields["general.architecture"].contents() == "dflash"
    assert r2.fields["tokenizer.ggml.pre"].contents() == "qwen4"
    assert r2.fields["dflash.target_layers"].contents() == [20, 24, 28, 32, 36]
    assert r2.fields["dflash.block_size"].contents() == 8
    assert r2.fields["dflash.conv_kernel_size"].contents() == 2
    assert r2.fields["dflash.conv_group_size"].contents() == 16
    assert r2.fields["dflash.selector_rank"].contents() == 16
    assert r2.fields["dflash.selector_top_k"].contents() == 4
    assert r2.fields["dflash.attention.causal"].contents() is True
    assert r2.fields["dflash.rope.dimension_sections"].contents() == [16, 0, 0, 0]
    assert r2.fields["tokenizer.ggml.mask_token_id"].contents() == vocab_size - 1
    tensors_r2 = {t.name: t for t in r2.tensors}
    assert "selector_predecessor.weight" in tensors_r2
    assert "selector_successor.weight" in tensors_r2
    assert tensors_r2["blk.0.attn_conv_base"].tensor_type == gguf.GGMLQuantizationType.F32
    assert tensors_r2["blk.0.ffn_conv_base"].tensor_type == gguf.GGMLQuantizationType.F32

    # 2) Qwen4DSparkModel with sample_from_anchor=True and confidence head.
    dspark1_dir = tmp_path / "dspark-conf-hf"
    dspark1_dir.mkdir()
    dspark1_cfg = {
        "architectures": ["Qwen4DSparkModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "vocab_size": vocab_size,
        "num_hidden_layers": 2,
        "intermediate_size": n_ff,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "max_position_embeddings": 1024,
        "rope_theta": 10000000,
        "block_size": 8,
        "target_layer_ids": [19, 27, 35],
        "mask_token_id": vocab_size - 1,
    }
    (dspark1_dir / "config.json").write_text(json.dumps(dspark1_cfg), encoding="utf-8")
    ts1 = base_layer_tensors("model.", 2)
    ts1["model.fc.weight"] = torch.zeros(hidden, 3 * hidden, dtype=torch.bfloat16)
    ts1["model.hidden_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    ts1["model.norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    ts1["model.markov_head.markov_w1.weight"] = torch.zeros(vocab_size, 16, dtype=torch.bfloat16)
    ts1["model.markov_head.markov_w2.weight"] = torch.zeros(vocab_size, 16, dtype=torch.bfloat16)
    ts1["model.confidence_head.proj.weight"] = torch.zeros(1, hidden + 16, dtype=torch.bfloat16)
    ts1["model.confidence_head.proj.bias"] = torch.zeros(1, dtype=torch.bfloat16)
    safetensors_torch.save_file(ts1, str(dspark1_dir / "model.safetensors"))

    out_dspark1 = tmp_path / "dspark1.gguf"
    _run_converter(converter, dspark1_dir, target_dir, out_dspark1, gguf.LlamaFileType.MOSTLY_Q8_0)
    rs1 = gguf.GGUFReader(str(out_dspark1))
    assert rs1.fields["general.architecture"].contents() == "dflash"
    assert rs1.fields["dflash.sample_from_anchor"].contents() is True
    assert rs1.fields["dflash.has_confidence_head"].contents() is True
    assert rs1.fields["dflash.target_layers"].contents() == [20, 28, 36]
    tensors_s1 = {t.name: t for t in rs1.tensors}
    assert tensors_s1["conf_proj.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    assert "markov_w1.weight" in tensors_s1 and "markov_w2.weight" in tensors_s1

    # 3) DSparkSpeculator (EAGLE3-style): sample_from_anchor=False, d2t I64 absolute IDs.
    dspark2_dir = tmp_path / "dspark-speculator-hf"
    dspark2_dir.mkdir()
    draft_vocab = 32
    dspark2_cfg = {
        "architectures": ["DSparkSpeculator"],
        "block_size": 8,
        "draft_vocab_size": draft_vocab,
        "aux_hidden_state_layer_ids": [20, 30, 40],
        "mask_token_id": vocab_size - 1,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": hidden,
            "vocab_size": vocab_size,
            "num_hidden_layers": 2,
            "intermediate_size": n_ff,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "max_position_embeddings": 1024,
            "rope_theta": 10000000,
        },
    }
    (dspark2_dir / "config.json").write_text(json.dumps(dspark2_cfg), encoding="utf-8")
    ts2 = base_layer_tensors("", 2)
    ts2["fc.weight"] = torch.zeros(hidden, 3 * hidden, dtype=torch.bfloat16)
    ts2["hidden_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    ts2["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    ts2["lm_head.weight"] = torch.zeros(draft_vocab, hidden, dtype=torch.bfloat16)
    ts2["markov_head.markov_w1.weight"] = torch.zeros(vocab_size, 16, dtype=torch.bfloat16)
    ts2["markov_head.markov_w2.weight"] = torch.zeros(draft_vocab, 16, dtype=torch.bfloat16)
    # Relative offsets d2t[i] = i -> absolute target id = i + i = 2*i.
    ts2["d2t"] = torch.arange(draft_vocab, dtype=torch.int64)
    ts2["t2d"] = torch.zeros(vocab_size, dtype=torch.bool)
    safetensors_torch.save_file(ts2, str(dspark2_dir / "model.safetensors"))

    out_dspark2 = tmp_path / "dspark2.gguf"
    _run_converter(converter, dspark2_dir, target_dir, out_dspark2, gguf.LlamaFileType.MOSTLY_F16)
    rs2 = gguf.GGUFReader(str(out_dspark2))
    assert rs2.fields["dflash.sample_from_anchor"].contents() is False
    assert rs2.fields["dflash.has_confidence_head"].contents() is False
    assert rs2.fields["dflash.target_layers"].contents() == [20, 30, 40]
    tensors_s2 = {t.name: t for t in rs2.tensors}
    assert "t2d" not in tensors_s2
    assert "output.weight" in tensors_s2
    assert tensors_s2["d2t"].tensor_type == gguf.GGMLQuantizationType.I64
    assert list(tensors_s2["d2t"].data) == [2 * i for i in range(draft_vocab)]
