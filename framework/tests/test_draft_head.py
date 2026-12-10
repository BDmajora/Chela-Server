# SPDX-License-Identifier: Apache-2.0
"""A launch drafts with the MTP head published with its model, where the engine drafts with one
and drafting can be faster on the machine."""

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_decode_profiling import setup as gpu_machine
from test_launch_strategy import native, resolved, strategic
from test_machine_command import execute, machine
from test_machine_probes import FakeRunner
from test_strategy_estimate import MAC
from test_strategy_inputs import Q8_0, EngineHost, engine_facts, moe, recorded_facts

from chelaserver.app import catalog, hub
from chelaserver.engine import decode_steps
from chelaserver.launch.live import LiveArtifacts
from chelaserver.launch.recorded import RecordedArtifacts
from chelaserver.launch.typed import draft_head, head_model
from chelaserver.launch.types import Fact, LaunchInput
from chelaserver.machine.characteristics import dumps
from chelaserver.machine.identity import Command
from chelaserver.machine.store import save
from chelaserver.strategy.drafting import drafting, routed_ms
from chelaserver.strategy.estimate import decode_estimate
from chelaserver.strategy.inputs import (
    RuntimeFacts,
    facts_from_engine,
    model_facts_from,
    model_facts_json,
)
from chelaserver.strategy.weights import dense_weights

FLASH = "Qwen3.8-Flash-Next-IQ4_XS-00001-of-00003.gguf"


class Files:
    """A launch state whose draft_heads fact lists this machine's directories."""

    def __init__(self):
        self.artifacts = RecordedArtifacts(LaunchInput("/repo", ()), {})

    def value(self, name, *arguments):
        return self.artifacts(Fact(name, tuple(arguments))).value


def touch(path, size=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"G" * size)
    return str(path)


def test_a_head_names_its_model():
    assert head_model("mtp-Qwen3.8-Flash-Next-Q4_0.gguf") == "qwen3.8-flash-next"
    assert head_model("mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf") == "qwen3.8-flash-next"


def test_heads_beside_above_and_in_an_mtp_directory(tmp_path):
    # bartowski: the heads at the repository's root, a quantization in a directory of its own
    model = touch(tmp_path / "bart" / "Qwen3.8-Flash-Next-IQ4_XS" / FLASH)
    small = touch(tmp_path / "bart" / "mtp-Qwen3.8-Flash-Next-Q4_0.gguf", 4)
    touch(tmp_path / "bart" / "mtp-Qwen3.8-Flash-Next-Q8_0.gguf", 8)
    assert draft_head(Files(), model, os.path) == small
    # unsloth: the heads in an MTP directory; a head borrowing the model's matrices comes first
    model = touch(
        tmp_path / "uns" / "UD-Q4_K_XL" / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
    )
    touch(tmp_path / "uns" / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", 4)
    shared = touch(tmp_path / "uns" / "MTP" / "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", 8)
    assert draft_head(Files(), model, os.path) == shared
    # a head of another model, or none
    model = touch(tmp_path / "other" / "Muse-Spark-Q4_0.gguf")
    touch(tmp_path / "other" / "mtp-Qwen3.8-Flash-Next-Q4_0.gguf")
    assert draft_head(Files(), model, os.path) is None
    assert draft_head(Files(), touch(tmp_path / "alone" / FLASH), os.path) is None


def probe(dense, draft=0.5):
    """What the engine's decode probe prints: dense ms of target steps of 1, 2, ... rows."""
    rows = [
        {"rows": index + 1, "ms": ms + 2, "sink_ms": 2.0, "dense_ms": ms}
        for index, ms in enumerate(dense)
    ]
    step = None if draft is None else {"ms": draft + 0.25, "sink_ms": 0.25, "dense_ms": draft}
    return {"version": 1, "steps": 8, "rows": rows, "draft": step}


# Dense work a step shares across its rows, as a GPU's: drafting pays.
PAYS = probe([10.0, 10.2, 10.4, 10.6])
# Every row as dear as a step of its own: no draft pays.
NEVER = probe([10.0, 20.0, 30.0, 40.0], 5.0)
DRAFT_FACTS = ("draft_model_facts", "decode_steps", "decode_probe")
FLASH_SHAPE = dict(experts=64, used=4, latent=256, hidden=128, gate=Q8_0, up=Q8_0, down=Q8_0)


# A Linux launch names its files with POSIX paths, which a Windows tmp_path is not.
linux_launch = pytest.mark.skipif(sys.platform == "win32", reason="a Linux launch: POSIX paths")


def flash_launch(tmp_path, head=True, measured=PAYS):
    inputs, spec, host, adapter, out = strategic(tmp_path)
    directory = tmp_path / "models" / "Qwen3.8-Flash-Next-IQ4_XS"
    model = touch(directory / "Qwen3.8-Flash-Next-IQ4_XS.gguf")
    shape = FLASH_SHAPE
    host["model_facts"] = recorded_facts(*moe("qwen4exp", layers=2, **shape), path=model)
    heads = touch(tmp_path / "models" / "mtp-Qwen3.8-Flash-Next-Q4_0.gguf") if head else None
    # With the head loaded its routed layer follows the model's.
    loaded = recorded_facts(*moe("qwen4exp", layers=3, **shape), path=model)
    host["draft_model_facts"] = dict(loaded, draft_layers=1)
    if measured is not None:
        host["decode_probe"] = measured
    template = tmp_path / "repo" / "engine/models/templates/muse-spark.jinja"
    spec = replace(spec, model=model, template=str(template), settings_file=None)
    return inputs, spec, adapter, out, heads


def asked(result, name):
    return [fact for fact in result.observations if fact.name == name]


@linux_launch
def test_the_strategy_drafts_with_the_head_and_reads_its_experts(tmp_path):
    inputs, spec, adapter, out, head = flash_launch(tmp_path)
    result, line, stderr = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 6] == [
        "--spec-type",
        "draft-mtp",
        "--spec-draft-model",
        head,
        "--spec-draft-n-max",
        "3",
    ]
    assert native(out, spec).at("expert.source").value == (spec.model, head)
    notes = line["strategy"]["notes"]
    assert f"draft head: {head}, drafts of up to 3 tokens" in notes
    assert notes[-1].startswith("draft head: loaded; drafting 3 a step, all accepted, costs ")
    assert "dense ms of a step of 1 to 4 rows 10.00, 10.20, 10.40, 10.60" in notes[-1]
    # The engine measured the launch it starts, once: the same command, its own run files.
    assert "measuring the model's decode steps with its draft head" in stderr
    (fact,) = asked(result, "decode_probe")
    request = decode_steps.Request.parse(fact.arguments)
    own = {
        str(out / "decode-probe.ssd"): str(out / "settings.ssd"),
        str(out / "decode-probe-events.jsonl"): str(out / "native-events.jsonl"),
    }
    assert [own.get(item, item) for item in request.argv] == argv + ["--ssd-decode-probe"]
    probed = (out / "decode-probe.ssd").read_text()
    assert probed == (out / "settings.ssd").read_text()
    assert request.settings_sha256 == hashlib.sha256(probed.encode()).hexdigest()
    assert (request.model, request.head) == ((spec.model,), head)
    assert request.characteristics_sha256 == line["strategy"]["inputs"]["characteristics_sha256"]


@linux_launch
def test_a_head_that_cannot_pay_is_left_out(tmp_path):
    inputs, spec, adapter, out, head = flash_launch(tmp_path, measured=NEVER)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv and head not in result.argv
    assert native(out, spec).at("expert.source").value == (spec.model,)
    note = line["strategy"]["notes"][-1]
    assert note.startswith(f"draft head: {head} left out; no draft length costs less than the ")
    # The launch is the one derived without the head.
    plain_inputs, plain_spec, plain_adapter, plain_out, _ = flash_launch(
        tmp_path / "plain", head=False
    )
    plain, plain_line, _ = resolved(plain_inputs, plain_spec, plain_adapter, plain_out)
    rebased = [item.replace(str(tmp_path / "plain"), str(tmp_path)) for item in plain.argv]
    assert list(result.argv) == rebased
    assert line["strategy"]["notes"][:-1] == plain_line["strategy"]["notes"]


@linux_launch
def test_a_failed_probe_or_facts_leave_the_head_out(tmp_path):
    reason = "the server exited with status 1: unknown argument: --ssd-decode-probe"
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "probe", measured=reason)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    assert line["strategy"]["notes"][-1] == (
        f"draft head: {head} left out; its decode probe failed: " + reason
    )
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "facts", measured=None)
    adapter.host["draft_model_facts"] = "the engine cannot read the model m.gguf: no head"
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    assert line["strategy"]["notes"][-1] == (
        f"draft head: {head} left out; the engine read no facts: "
        "the engine cannot read the model m.gguf: no head"
    )
    assert not asked(result, "decode_steps") and not asked(result, "decode_probe")


@linux_launch
def test_a_kept_measurement_is_reused_without_the_engine(tmp_path):
    inputs, spec, adapter, out, head = flash_launch(tmp_path, measured=None)
    adapter.host["decode_steps"] = PAYS
    result, line, stderr = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv
    assert line["strategy"]["notes"][-1].startswith("draft head: loaded; ")
    assert len(asked(result, "decode_steps")) == 1 and not asked(result, "decode_probe")
    assert "measuring" not in stderr and not (out / "decode-probe.ssd").exists()


def test_without_a_head_nothing_drafts(tmp_path):
    inputs, spec, adapter, out, _ = flash_launch(tmp_path, head=False)
    result, _, stderr = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    assert native(out, spec).at("expert.source").value == (spec.model,)
    assert not any(asked(result, name) for name in DRAFT_FACTS) and stderr == ""


@linux_launch
def test_a_users_speculative_decoding_wins(tmp_path):
    inputs, spec, adapter, out, head = flash_launch(tmp_path)
    inputs = replace(inputs, extra=("--spec-type", "ngram-simple"))
    adapter = RecordedArtifacts(inputs, adapter.host)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    assert "draft-mtp" not in result.argv and head not in result.argv
    assert list(result.argv[-2:]) == ["--spec-type", "ngram-simple"]
    assert not any(asked(result, name) for name in DRAFT_FACTS)
    assert line["strategy"]["notes"][-1] == "draft head: the user configures speculative decoding"


def test_the_hub_fetches_the_catalog_head(tmp_path, monkeypatch):
    repo = "bartowski/Qwen3.8-Flash-Next-GGUF"
    shards = [
        f"Qwen3.8-Flash-Next-IQ4_XS/Qwen3.8-Flash-Next-IQ4_XS-{n:05}-of-00003.gguf"
        for n in (1, 2, 3)
    ]
    names = shards + [hub.HEADS[repo], "mtp-Qwen3.8-Flash-Next-Q8_0.gguf"]
    info = SimpleNamespace(
        sha="a" * 40, siblings=[SimpleNamespace(rfilename=n, size=4) for n in names]
    )
    api = Mock()
    api.model_info.return_value = info

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            (kwargs["local_dir"] / name).parent.mkdir(parents=True, exist_ok=True)
            (kwargs["local_dir"] / name).write_bytes(b"GGUF")

    snapshot = Mock(side_effect=fetch)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=lambda: api, snapshot_download=snapshot),
    )
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setattr(hub, "native_plan", lambda *args: (shards.copy(), []))
    first = hub.download(repo, "main", tmp_path, binary="engine").model
    assert first.name == shards[0].split("/")[1]
    assert snapshot.call_args.kwargs["allow_patterns"] == shards + [hub.HEADS[repo]]
    assert (tmp_path / repo.replace("/", "--") / hub.HEADS[repo]).is_file()


QWEN = next(model for model in catalog.MODELS if model.head)
# Its Q4_0 head: one routed layer of 640 x 2560 experts at 4.5 bits a weight, beside its own
# attention, embedding and output.
Q4_0_EXPERT = 921600
HEAD_DENSE = 600 << 20


def qwen_facts():
    """Qwen3.8-Flash-Next's facts without and with its Q4_0 head, as the engine reads them."""
    plain = replace(QWEN.facts, dense_read_bytes=QWEN.dense_read_bytes)
    loaded = model_facts_json(plain)
    experts = loaded["experts"]
    experts["layers"] += 1
    for role in ("gate", "up", "down"):
        experts["roles"][role]["formats"].append(["Q4_0", 1, Q4_0_EXPERT])
    experts["expert_bytes"] = 3 * Q4_0_EXPERT
    experts["expert_read_bytes"] = 3 * (Q4_0_EXPERT + 4096)
    experts["format_bytes"].append(["Q4_0", experts["count"] * 3 * Q4_0_EXPERT])
    loaded["dense_bytes"] += HEAD_DENSE
    loaded["dense_read_bytes"] += HEAD_DENSE
    return plain, model_facts_from(dict(loaded, draft_layers=1))


def routed(characteristics, runtime, platform, facts):
    drive = characteristics["storage"][0]["drive_key"]
    return routed_ms(
        decode_estimate(characteristics, facts, facts.dense_read_bytes, runtime, platform, drive)
    )


def test_a_draft_saves_only_the_shared_dense_work():
    choice = drafting([10.0, 11.0, 12.0], 1.0, 20.0, 21.0, 21, 1)
    # e = 21 / 21 = 1 ms a layer: cost(n) = (D(n + 1) + n Dd + (n + 1) 20 e + n e) / (n + 1)
    assert choice.plain_ms == 30.0
    assert choice.costs_ms == ((11 + 1 + 40 + 1) / 2, (12 + 2 + 60 + 2) / 3)
    assert choice.length == 2
    assert drafting([10.0, 20.0], 5.0, 20.0, 21.0, 21, 1).length is None
    assert drafting([10.0], 1.0, 20.0, 21.0, 21, 1).length is None  # no draft length measured


def test_on_a_drive_bound_machine_the_heads_memory_can_cost_more_than_drafts_save():
    # An M5 with 16 GiB: the experts stream from the drive. The head's tensors and its routed
    # layer take expert cache: with 5 GiB each token's experts take more than the dense work the
    # drafts share, with 9 GiB less.
    plain, loaded = qwen_facts()
    runtime = RuntimeFacts(tuple(row["id"] for row in MAC["cpu"]["logical"]), (), 0)
    dense = [24.0, 25.0, 26.0, 27.5]
    for gib, length in ((5, None), (9, 3)):
        memory = replace(runtime, available_bytes=gib << 30)
        without, with_head = (routed(MAC, memory, "darwin", facts) for facts in (plain, loaded))
        # one more routed layer, and fewer cache slots of the head's larger experts for each
        assert with_head / loaded.experts.layers > without / plain.experts.layers
        choice = drafting(dense, 2.0, without, with_head, loaded.experts.layers, 1)
        assert choice.length == length


def test_on_a_gpu_whose_cache_holds_the_experts_drafting_pays():
    characteristics, runtime = gpu_machine()
    plain, loaded = qwen_facts()
    without, with_head = (routed(characteristics, runtime, "linux", f) for f in (plain, loaded))
    assert 0 < without < with_head < 2 * without
    choice = drafting([6.0, 6.3, 6.6, 7.0], 0.7, without, with_head, loaded.experts.layers, 1)
    # Every accepted token still pays its own routed experts.
    assert choice.length == 3 and with_head < choice.costs_ms[2] < choice.plain_ms


def test_without_an_expert_estimate_only_the_dense_work_is_compared():
    for unknown in ((None, 21.0), (20.0, None)):
        choice = drafting([10.0, 11.0], 1.0, *unknown, 21, 1)
        assert (choice.plain_ms, choice.costs_ms) == (10.0, ((11 + 1) / 2,))
    gone = decode_estimate(
        MAC, replace(QWEN.facts, experts=None), 1, RuntimeFacts((0,), (), 0), "darwin", None
    )
    assert routed_ms(gone) is None


def test_a_measured_dense_time_replaces_the_priced_one():
    characteristics, runtime = gpu_machine()
    plain, _ = qwen_facts()
    drive = characteristics["storage"][0]["drive_key"]

    def estimate(**options):
        return decode_estimate(
            characteristics, plain, plain.dense_read_bytes, runtime, "linux", drive, **options
        )

    priced, measured = estimate(), estimate(measured_dense_ms=4.5)
    assert measured.components["dense_ms"] == 4.5 != priced.components["dense_ms"]
    assert routed_ms(measured) == routed_ms(priced)
    assert measured.tokens_per_second == pytest.approx(1e3 / (4.5 + routed_ms(priced)))
    added = set(measured.assumptions) - set(priced.assumptions)
    assert len(added) == 1 and "engine's measurement" in added.pop()
    assert estimate(measured_dense_ms=None) == priced


def test_the_engines_facts_with_the_head(tmp_path):
    model, head = str(tmp_path / "m.gguf"), str(tmp_path / "mtp-m.gguf")
    shape = dict(experts=8, used=2, latent=64, hidden=32, gate=Q8_0, up=Q8_0, down=Q8_0)
    raw = dict(engine_facts(*moe("qwen4exp", layers=3, **shape), path=model), draft_layers=1)
    host = EngineHost(raw)
    adapter = LiveArtifacts(LaunchInput("", ()), host=host)
    value = adapter(Fact("draft_model_facts", ("/bin/server", model, head, "/t/table.gguf"))).value
    assert host.asked == [
        ["/bin/server", "--ssd-model-facts", model, "--shard", "/t/table.gguf"]
        + ["--spec-type", "draft-mtp", "--spec-draft-model", head]
    ]
    facts = model_facts_from(value)
    assert (facts.draft_layers, facts.experts.layers) == (1, 3)
    assert facts.dense_read_bytes == dense_weights(raw).active_bytes
    # Facts without a head say so, or say nothing.
    assert facts_from_engine(dict(raw, draft_layers=0)).draft_layers == 0
    assert "draft_layers" not in model_facts_json(facts_from_engine(dict(raw, draft_layers=0)))

    class Refusing:
        def command(self, argv, timeout=10):
            return Command(1, "", "error: unknown argument: --spec-type\n")

    refused = LiveArtifacts(LaunchInput("", ()), host=Refusing())
    reason = refused(Fact("draft_model_facts", ("/bin/server", model, head))).value
    assert reason == f"the engine cannot read the model {model}: unknown argument: --spec-type"
    recorded = RecordedArtifacts(LaunchInput("", ()), {"draft_model_facts": reason})
    assert recorded(Fact("draft_model_facts", ())).value == reason


def probe_files(tmp_path):
    """A server, a split model and its head on disk, and a request to probe them."""
    (tmp_path / "bin").mkdir()
    server = tmp_path / "bin" / "server"
    server.write_bytes(b"server build 1")
    model = [touch(tmp_path / f"m-0000{n}-of-00002.gguf", 8) for n in (1, 2)]
    head = touch(tmp_path / "mtp-m-Q4_0.gguf", 4)
    argv = (str(server), "-m", model[0], "--ssd-settings", "/run/a/settings.ssd")
    argv += ("--ssd-telemetry", "/run/a/events.jsonl", "--host", "127.0.0.1", "--port", "8080")
    argv += ("--spec-draft-model", head, decode_steps.FLAG)
    return decode_steps.Request("c" * 64, "s" * 64, tuple(model), head, argv), server


class Engine:
    """A server that prints its log, then the decode probe's measurement."""

    def __init__(self, printed=PAYS):
        self.printed, self.asked = printed, []

    def command(self, argv, timeout=10):
        self.asked.append((list(argv), timeout))
        if isinstance(self.printed, Command):
            return self.printed
        return Command(0, "loading the model\n" + json.dumps(self.printed) + "\n")


def test_a_probe_is_measured_once_and_kept_for_what_it_depends_on(tmp_path):
    request, server = probe_files(tmp_path)
    kept = tmp_path / "state" / "decode-steps.json"
    engine = Engine()
    adapter = LiveArtifacts(LaunchInput("", ()), host=engine, measurements=kept)

    def ask(name, request=request):
        return adapter(Fact(name, request.arguments())).value

    assert ask("decode_steps") is None and not engine.asked
    assert ask("decode_probe") == PAYS
    assert engine.asked == [(list(request.argv), decode_steps.TIMEOUT_S)]
    (entry,) = json.loads(kept.read_text())["entries"]
    assert entry["arguments"] == [
        str(server),
        "-m",
        request.model[0],
        "--ssd-settings",
        "sha256:" + "s" * 64,
        "--host",
        "127.0.0.1",
        "--spec-draft-model",
        request.head,
        decode_steps.FLAG,
    ]
    assert entry["model"] == [[path, 8] for path in request.model]
    assert entry["head"] == [request.head, 4]
    # Another run: its own port, telemetry and settings path; the same settings and files.
    again = replace(
        request,
        argv=tuple(
            {"8080": "9090", "/run/a/settings.ssd": "/run/b/s.ssd"}.get(item, item)
            for item in request.argv
        ),
    )
    assert ask("decode_steps", again) == PAYS and len(engine.asked) == 1
    # Other settings, another server build or another model file are measured again.
    assert ask("decode_steps", replace(request, settings_sha256="t" * 64)) is None
    assert ask("decode_steps", replace(request, characteristics_sha256="d" * 64)) is None
    Path(request.model[1]).write_bytes(b"G" * 9)
    assert ask("decode_steps") is None
    Path(request.model[1]).write_bytes(b"G" * 8)
    server.write_bytes(b"server build 2")
    assert ask("decode_steps") is None


def test_a_failed_probe_says_why_and_keeps_nothing(tmp_path):
    request, _ = probe_files(tmp_path)
    kept = tmp_path / "decode-steps.json"
    for printed, reason in (
        (
            Command(1, "", "load\nerror: unknown argument: --ssd-decode-probe\n"),
            "status 1: unknown",
        ),
        (Command(134, "", "GGML_ASSERT failed\n"), "status 134: GGML_ASSERT failed"),
        ({"version": 1, "steps": 8, "rows": [], "draft": None}, "printed no measurement"),
        (dict(PAYS, rows=PAYS["rows"][1:]), "rows[0].rows must be 1"),
    ):
        adapter = LiveArtifacts(LaunchInput("", ()), host=Engine(printed), measurements=kept)
        value = adapter(Fact("decode_probe", request.arguments())).value
        assert isinstance(value, str) and reason in value
        assert not kept.exists()


def test_recorded_decode_probes():
    def recorded(host, name):
        return RecordedArtifacts(LaunchInput("", ()), host)(Fact(name, ("x",))).value

    assert recorded({}, "decode_steps") is None
    assert recorded({"decode_steps": PAYS}, "decode_steps") == PAYS
    assert recorded({"decode_probe": "it failed"}, "decode_probe") == "it failed"
    with pytest.raises(ValueError, match="Missing recorded host fact: decode_probe"):
        recorded({}, "decode_probe")
    with pytest.raises(ValueError, match="Missing recorded host fact: draft_model_facts"):
        recorded({}, "draft_model_facts")
    with pytest.raises(ValueError, match="decode_probe.steps"):
        recorded({"decode_steps": dict(PAYS, steps=0)}, "decode_steps")
    with pytest.raises(ValueError, match="decode_steps"):
        recorded({"decode_steps": "not a measurement"}, "decode_steps")


def test_the_estimates_take_a_kept_measurement_of_the_model(tmp_path):
    host, paths, build = machine(tmp_path)
    profile, runtime = gpu_machine()
    saved = tmp_path / "machine.json"
    save(profile, saved)
    server = build / "bin" / "chelaserver"
    server.write_bytes(b"server build")
    raw = engine_facts(*moe("qwen4exp", layers=2, **FLASH_SHAPE), path=paths[0])
    exported = tmp_path / "facts.json"
    exported.write_text(json.dumps(raw))
    args = ["--show", "--output", str(saved), "--json", "--build", str(build)]
    args += ["--estimate-facts", str(exported)]

    def dense_ms():
        (row,) = json.loads(execute(args, host, FakeRunner({}), tmp_path, runtime=runtime)[1][0])[
            "estimates"
        ]
        return row["components"]["dense_ms"]

    priced = dense_ms()
    # A launch on this machine and engine measured the model with any arguments.
    kept = tmp_path / "state" / "chelaserver" / decode_steps.FILENAME
    entry = {
        "key": "k",
        "server_sha256": decode_steps.file_sha256(str(server)),
        "characteristics_sha256": hashlib.sha256(dumps(profile).encode()).hexdigest(),
        "model": [["/elsewhere/" + Path(paths[0]).name, 1]],
        "head": ["/elsewhere/mtp-head.gguf", 1],
        "arguments": [str(server)],
        "measured_utc": "2026-11-27T00:00:00Z",
        "measurement": probe([3.25, 3.5]),
    }
    kept.parent.mkdir(parents=True)
    kept.write_text(json.dumps({"schema": decode_steps.SCHEMA, "entries": [entry]}))
    assert priced != 3.25 and dense_ms() == 3.25
    # Not another engine's, nor another model's.
    kept.write_text(
        json.dumps({"schema": decode_steps.SCHEMA, "entries": [dict(entry, server_sha256="x")]})
    )
    assert dense_ms() == priced
    entry["model"] = [["/elsewhere/other.gguf", 1]]
    kept.write_text(json.dumps({"schema": decode_steps.SCHEMA, "entries": [entry]}))
    assert dense_ms() == priced


@linux_launch
def test_an_embedded_head_drafts_without_a_separate_head_file(tmp_path):
    inputs, spec, adapter, out, _ = flash_launch(tmp_path, head=False)
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], embedded_draft_layers=1)
    # Even if an external head file sits beside the model, the embedded head takes precedence.
    unused = touch(tmp_path / "models" / "MTP" / "mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0
    argv = list(result.argv)
    start = argv.index("--spec-type")
    assert argv[start : start + 4] == ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    assert "--spec-draft-model" not in argv and unused not in argv
    assert native(out, spec).at("expert.source").value == (spec.model,)
    notes = line["strategy"]["notes"]
    assert "draft head: embedded, drafts of up to 3 tokens" in notes
    assert notes[-1].startswith("draft head: loaded; drafting 3 a step, all accepted, costs ")
    (fact,) = asked(result, "decode_probe")
    request = decode_steps.Request.parse(fact.arguments)
    assert (request.model, request.head) == ((spec.model,), "")


@linux_launch
def test_an_embedded_head_is_left_out_when_unloaded_or_slower(tmp_path):
    inputs, spec, adapter, out, _ = flash_launch(tmp_path / "slow", head=False, measured=NEVER)
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], embedded_draft_layers=1)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    assert line["strategy"]["notes"][-1].startswith(
        "draft head: embedded left out; no draft length costs less than the "
    )

    inputs, spec, adapter, out, _ = flash_launch(tmp_path / "none", head=False, measured=None)
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], embedded_draft_layers=1)
    adapter.host["draft_model_facts"] = dict(adapter.host["model_facts"])
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    assert line["strategy"]["notes"][-1] == (
        "draft head: embedded left out; the model loaded no draft layer"
    )
    assert not asked(result, "decode_steps") and not asked(result, "decode_probe")


def test_embedded_head_facts_and_probe_round_trip(tmp_path):
    model = str(tmp_path / "m.gguf")
    shape = dict(experts=8, used=2, latent=64, hidden=32, gate=Q8_0, up=Q8_0, down=Q8_0)
    plain = engine_facts(*moe("qwen4exp", layers=2, **shape), path=model)
    plain["metadata"] = {"qwen4exp.nextn_predict_layers": 1}
    assert facts_from_engine(plain).embedded_draft_layers == 1
    assert model_facts_from(model_facts_json(facts_from_engine(plain))).embedded_draft_layers == 1
    assert "embedded_draft_layers" not in model_facts_json(
        facts_from_engine(dict(plain, metadata={}))
    )

    loaded = dict(engine_facts(*moe("qwen4exp", layers=3, **shape), path=model), draft_layers=1)
    host = EngineHost(loaded)
    adapter = LiveArtifacts(LaunchInput("", ()), host=host)
    value = adapter(Fact("draft_model_facts", ("/bin/server", model, "", "/t/table.gguf"))).value
    assert host.asked == [
        ["/bin/server", "--ssd-model-facts", model, "--shard", "/t/table.gguf"]
        + ["--spec-type", "draft-mtp"]
    ]
    assert model_facts_from(value).draft_layers == 1

    request, server = probe_files(tmp_path)
    embedded_argv = tuple(
        item for item in request.argv if item not in ("--spec-draft-model", request.head)
    )
    embedded = replace(request, head="", argv=embedded_argv)
    kept = tmp_path / "state" / "decode-steps.json"
    engine = Engine()
    probe_adapter = LiveArtifacts(LaunchInput("", ()), host=engine, measurements=kept)
    assert probe_adapter(Fact("decode_steps", embedded.arguments())).value is None
    assert probe_adapter(Fact("decode_probe", embedded.arguments())).value == PAYS
    (entry,) = json.loads(kept.read_text())["entries"]
    assert entry["head"] is None
    assert probe_adapter(Fact("decode_steps", embedded.arguments())).value == PAYS
    assert len(engine.asked) == 1
    assert (
        decode_steps.dense_ms(
            decode_steps.kept(kept),
            decode_steps.file_sha256(str(server)),
            embedded.characteristics_sha256,
            embedded.model,
        )
        == PAYS["rows"][0]["dense_ms"]
    )


@linux_launch
def test_gpu_homed_probe_with_zero_sink_ms_does_not_double_count_experts(tmp_path):
    # When all routed layers are homed natively on the GPU, decode-probe reports sink_ms == 0
    # and dense_ms already includes routed expert time. Even if a CPU/RAM estimate would penalize
    # loading the head, launch.py must compare measured step times directly.
    gpu_homed = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": ms, "sink_ms": 0.0, "dense_ms": ms}
            for i, ms in enumerate((14.4, 16.7, 20.8, 23.4, 24.8, 26.9, 29.6, 31.4, 35.5))
        ],
        "draft": {"ms": 2.0, "sink_ms": 0.0, "dense_ms": 2.0},
    }
    inputs, spec, adapter, out, head = flash_launch(tmp_path, measured=gpu_homed)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith("draft head: loaded; ")
    assert "routed experts homed natively on GPU and included in measured step times" in note
    assert "against 14.40 ms without it" in note


@linux_launch
def test_target_gpu_homed_with_cpu_sink_draft_layer_charges_full_draft_step(tmp_path):
    # Target layers 0..L-1 ran natively on GPU (rows[*].sink_ms == 0), while the tail MTP draft
    # layer ran on the CPU sink (draft.sink_ms > 0). Launch selection must charge draft.ms
    # (dense_ms + sink_ms) rather than dropping draft.sink_ms and falsely admitting a slow head.
    mixed_probe = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": ms, "sink_ms": 0.0, "dense_ms": ms}
            for i, ms in enumerate((14.4, 16.7, 20.8, 23.4))
        ],
        "draft": {"ms": 18.0, "sink_ms": 16.0, "dense_ms": 2.0},
    }
    inputs, spec, adapter, out, head = flash_launch(tmp_path, measured=mixed_probe)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv and head not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(f"draft head: {head} left out; ")
    assert "and of a draft 18.00" in note
    assert "draft step includes its CPU-sink routed experts" in note


def test_gpu_homed_kept_measurement_avoids_double_counting_and_skips_spilled_budgets(tmp_path):
    import copy

    gib = 1 << 30
    qwen4 = next(m for m in catalog.MODELS if "Qwen4-35B-A3B" in m.repo)
    mac48 = copy.deepcopy(MAC)
    mac48["memory"]["total_bytes"] = 48 * gib
    drive = mac48["storage"][0]["drive_key"]
    cpus = tuple(row["id"] for row in mac48["cpu"]["logical"])

    # Resident 48 GiB budget: measured GPU-homed step (14.66 ms) must not add CPU experts on top.
    fit_est = decode_estimate(
        mac48,
        qwen4.facts,
        qwen4.dense_read_bytes,
        RuntimeFacts(cpus, (), 40 * gib),
        "darwin",
        drive,
        measured_dense_ms=14.66,
        measured_includes_experts=True,
    )
    assert fit_est.tokens_per_second == pytest.approx(1e3 / 14.66)
    assert fit_est.components["dense_ms"] == 14.66
    assert fit_est.components["cpu_experts_ms"] == 0.0
    assert fit_est.components["gpu_experts_ms"] == 0.0
    assert fit_est.components["storage_ms"] == 0.0
    assert fit_est.components["gpu_hit_fraction"] == 1.0
    assert fit_est.components["measured_includes_experts"] == 1.0
    assert routed_ms(fit_est) is None

    # Spilled 8 GiB budget: a kept GPU-homed probe must not be applied or hide SSD spill.
    spilled_plain = decode_estimate(
        mac48,
        qwen4.facts,
        qwen4.dense_read_bytes,
        RuntimeFacts(cpus, (), 8 * gib),
        "darwin",
        drive,
    )
    spilled_with_probe = decode_estimate(
        mac48,
        qwen4.facts,
        qwen4.dense_read_bytes,
        RuntimeFacts(cpus, (), 8 * gib),
        "darwin",
        drive,
        measured_dense_ms=14.66,
        measured_includes_experts=True,
    )
    assert spilled_with_probe.tokens_per_second == spilled_plain.tokens_per_second
    assert spilled_with_probe.components["storage_ms"] > 0.0
    assert "measured_includes_experts" not in spilled_with_probe.components
    assert any("not applied" in note for note in spilled_with_probe.assumptions)

    # End-to-end profile --show --json with a kept GPU-homed decode-steps.json entry.
    host, paths, build = machine(tmp_path)
    profile, runtime = gpu_machine()
    saved = tmp_path / "machine.json"
    save(profile, saved)
    server = build / "bin" / "chelaserver"
    server.write_bytes(b"server build")
    raw = engine_facts(*moe("qwen4exp", layers=2, **FLASH_SHAPE), path=paths[0])
    exported = tmp_path / "facts.json"
    exported.write_text(json.dumps(raw))
    kept = tmp_path / "state" / "chelaserver" / decode_steps.FILENAME
    gpu_homed_measurement = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": 1, "ms": 14.66, "sink_ms": 0.0, "dense_ms": 14.66},
            {"rows": 2, "ms": 16.95, "sink_ms": 0.0, "dense_ms": 16.95},
        ],
        "draft": {"ms": 2.07, "sink_ms": 0.0, "dense_ms": 2.07},
    }
    entry = {
        "key": "k",
        "server_sha256": decode_steps.file_sha256(str(server)),
        "characteristics_sha256": hashlib.sha256(dumps(profile).encode()).hexdigest(),
        "model": [["/elsewhere/" + Path(paths[0]).name, 1]],
        "head": None,
        "arguments": [str(server)],
        "measured_utc": "2026-12-05T00:00:00Z",
        "measurement": gpu_homed_measurement,
    }
    kept.parent.mkdir(parents=True)
    kept.write_text(json.dumps({"schema": decode_steps.SCHEMA, "entries": [entry]}))
    assert decode_steps.step_measurement(
        decode_steps.kept(kept),
        entry["server_sha256"],
        entry["characteristics_sha256"],
        [paths[0]],
    ) == (14.66, True)
    args = ["--show", "--output", str(saved), "--json", "--build", str(build)]
    args += ["--estimate-facts", str(exported)]
    (row,) = json.loads(execute(args, host, FakeRunner({}), tmp_path, runtime=runtime)[1][0])[
        "estimates"
    ]
    assert row["decode_tokens_per_second"] == pytest.approx(1e3 / 14.66)
    assert row["components"]["dense_ms"] == 14.66
    assert row["components"]["cpu_experts_ms"] == 0.0
    assert row["components"]["gpu_experts_ms"] == 0.0
    assert row["components"]["measured_includes_experts"] == 1.0


def test_breakeven_acceptance_for_sequential_and_parallel_gpu_homed_drafting():
    # GPU-homed Qwen4-35B-A3B step timings (rows 1..8) on Apple Silicon / unified GPU.
    rows = (14.66, 16.95, 21.18, 23.75, 24.88, 26.83, 29.50, 31.38)
    mtp = drafting(rows[:4], 2.07, None, None, 41, 1, parallel=False)
    assert mtp.length == 3
    # At n=3: step_ms = 23.75 + 3 * 2.07 = 29.96 ms; beats 14.66 ms once k > 29.96/14.66 - 1.
    expected_mtp = (29.96 / 14.66 - 1.0) / 3.0
    assert mtp.breakeven_acceptance() == pytest.approx(expected_mtp)
    assert 0.0 < mtp.breakeven_acceptance() < 1.0

    dflash2 = drafting(rows, 3.50, None, None, 40, 0, parallel=True)
    assert dflash2.length == 7
    # At n=7: step_ms = 31.38 + 3.50 = 34.88 ms; parallel draft pays once per block.
    expected_df2 = (34.88 / 14.66 - 1.0) / 7.0
    assert dflash2.breakeven_acceptance() == pytest.approx(expected_df2)
    assert dflash2.breakeven_acceptance() < mtp.breakeven_acceptance()

    # A head that cannot beat plain even at 100% acceptance has breakeven >= 1.0.
    slow = drafting((10.0, 20.0), 5.0, None, None, 40, 1, parallel=False)
    assert slow.length is None
    assert slow.breakeven_acceptance() is None
    assert slow.breakeven_acceptance(1) == pytest.approx((25.0 / 10.0 - 1.0) / 1.0)
    assert slow.breakeven_acceptance(1) >= 1.0
    assert slow.breakeven_acceptance(0) is None
    assert slow.breakeven_acceptance(2) is None


def _homed_probe(rows, draft, *, draft_sink=0.0, homes=None):
    out = {
        "version": 1,
        "steps": 8,
        "rows": [
            {"rows": i + 1, "ms": ms, "sink_ms": 0.0, "dense_ms": ms} for i, ms in enumerate(rows)
        ],
        "draft": {"ms": draft + draft_sink, "sink_ms": draft_sink, "dense_ms": draft},
    }
    if homes is not None:
        out["homes"] = homes
    return out


@linux_launch
def test_cold_one_row_outlier_is_clamped_while_preserving_raw_probe_log(tmp_path):
    # Cold 1-row outlier (18.0 ms vs 10.0 ms for 2 rows) would fabricate fake dense savings
    # without a monotonic lower envelope, since (10.0 + 10.5) / 2 = 10.25 < 18.0.
    noisy = _homed_probe((18.0, 10.0, 12.0, 14.0), draft=10.5)
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "one", measured=noisy)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv and head not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(
        f"draft head: {head} left out; no draft length costs less than the "
        "10.00 ms a token without it"
    )
    assert "dense ms of a step of 1 to 4 rows 18.00, 10.00, 12.00, 14.00" in note

    # Multi-row dip: [20.0, 16.0, 10.0, 12.0] clamps to [10.0, 10.0, 10.0, 12.0].
    dip = _homed_probe((20.0, 16.0, 10.0, 12.0), draft=10.5)
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "dip", measured=dip)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv
    note = line["strategy"]["notes"][-1]
    assert "10.00 ms a token without it" in note
    assert "dense ms of a step of 1 to 4 rows 20.00, 16.00, 10.00, 12.00" in note


@linux_launch
def test_breakeven_acceptance_gate_rejects_marginal_heads_and_admits_strong_ones(tmp_path):
    from chelaserver.strategy.launch import MAX_BREAKEVEN_ACCEPTANCE

    assert MAX_BREAKEVEN_ACCEPTANCE == 0.88

    # Direct Drafting.length stays the all-accepted optimum even above MAX_BREAKEVEN_ACCEPTANCE.
    marginal = drafting((100.0, 110.0, 112.8, 113.5), 88.0, None, None, 41, 1)
    assert marginal.length == 3
    assert [marginal.breakeven_acceptance(n) for n in (1, 2, 3)] == pytest.approx(
        [0.980, 0.944, 0.925]
    )

    cases = [
        # (name, rows, draft, expected_admitted, expected_min_be)
        ("discrete_8bit", (100.0, 110.0, 112.8, 113.5), 88.0, False, 0.925),
        ("discrete_16bit_clamped", (100.0, 106.2, 108.6, 112.3), 90.0, False, 0.941),
        ("uma_4bit", (100.0, 115.7, 144.8, 162.4), 14.0, True, 0.297),
        ("uma_8bit", (100.0, 115.6, 134.6, 154.0), 14.0, True, 0.296),
        ("uma_16bit", (100.0, 110.0, 124.0, 142.0), 70.0, True, 0.800),
        # All-accepted optimum is n=3 (cost 91.75, be=0.89 > 0.88), while n=1 has cost 92.50
        # and be=0.85 <= 0.88: gate checks min breakeven across winning lengths, so admitted.
        ("shorter_length_breaks_even", (100.0, 105.0, 118.0, 127.0), 80.0, True, 0.850),
    ]
    for name, rows, draft, want_admitted, want_be in cases:
        measured = _homed_probe(rows, draft)
        choice = drafting(rows, draft, None, None, 41, 1)
        assert min(
            choice.breakeven_acceptance(n)
            for n, c in enumerate(choice.costs_ms, start=1)
            if c < choice.plain_ms
        ) == pytest.approx(want_be)
        inputs, spec, adapter, out, head = flash_launch(tmp_path / name, measured=measured)
        result, line, _ = resolved(inputs, spec, adapter, out)
        assert result.code == 0
        note = line["strategy"]["notes"][-1]
        if want_admitted:
            assert "--spec-type" in result.argv and head in result.argv
            assert note.startswith(
                f"draft head: loaded; drafting {choice.length} a step, all accepted, costs "
            )
        else:
            assert "--spec-type" not in result.argv and head not in result.argv
            assert note.startswith(f"draft head: {head} left out; ")
            assert f"{want_be * 100:.1f}%" in note
            assert "88%" in note
            assert "dense ms of a step of 1 to 4 rows " in note


def test_decode_steps_optional_homes_validation():
    from chelaserver.contracts import ContractError

    assert decode_steps.validate(PAYS) == PAYS
    with_homes = dict(PAYS, homes={"held": 0, "target": 40, "total": 41, "plain_target_fits": True})
    assert decode_steps.validate(with_homes) == with_homes

    for bad in (
        None,
        {"held": 0, "target": 40, "total": 41},
        {"held": -1, "target": 40, "total": 41, "plain_target_fits": False},
        {"held": True, "target": 40, "total": 41, "plain_target_fits": False},
        {"held": 0, "target": 40, "total": 41, "plain_target_fits": 1},
        {"held": 0, "target": 40, "total": 41, "plain_target_fits": False, "extra": 0},
    ):
        with pytest.raises(ContractError):
            decode_steps.validate(dict(PAYS, homes=bad))


@linux_launch
def test_discrete_gpu_homing_loss_guard_with_probe_homes(tmp_path):
    # Unhomed target (sink_ms > 0) where engine reports plain target would have fit: rejected.
    lost = dict(PAYS, homes={"held": 0, "target": 40, "total": 41, "plain_target_fits": True})
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "lost", measured=lost)
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv and head not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(
        f"draft head: {head} left out; loading it breaks full GPU homing of the "
        "target model's routed experts (0/40 held); "
    )
    assert "dense ms of a step of 1 to 4 rows 10.00, 10.20, 10.40, 10.60" in note

    # Engine reports plain target does not fit either -> authoritative homes allows normal pricing
    # even when approximate byte totals straddle gpu_room.
    gib = 1 << 30
    no_fit = dict(PAYS, homes={"held": 0, "target": 40, "total": 41, "plain_target_fits": False})
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "no-fit", measured=no_fit)
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], dense_bytes=20 * gib)
    adapter.host["draft_model_facts"] = dict(
        adapter.host["draft_model_facts"], dense_bytes=40 * gib
    )
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv

    # All target layers held (held == target) -> homing-loss guard steps aside.
    held_all_target = dict(
        PAYS, homes={"held": 40, "target": 40, "total": 41, "plain_target_fits": True}
    )
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "held-eq", measured=held_all_target)
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv

    # target_gpu_homed == True (rows[*].sink_ms == 0) with held == target (e.g. partial homing of
    # target trunk + CPU-sink draft layer): guard steps aside and normal pricing applies.
    partial_homed = _homed_probe(
        (14.4, 16.7, 20.8, 23.4),
        draft=2.0,
        draft_sink=2.0,
        homes={"held": 40, "target": 40, "total": 41, "plain_target_fits": False},
    )
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "partial", measured=partial_homed)
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv


@linux_launch
def test_discrete_gpu_homing_loss_fallback_strict_straddle(tmp_path):
    import copy

    gib = 1 << 30
    # Default flash_launch (both plain and loaded tiny vs GPU room) must not trigger fallback.
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "both-fit", measured=PAYS)
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv

    # Strict straddle on a discrete GPU without decode_compute: plain <= gpu_room < loaded.
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "straddle", measured=PAYS)
    raw_chars = adapter.host["machine_characteristics"]
    chars = copy.deepcopy(json.loads(raw_chars) if isinstance(raw_chars, str) else raw_chars)
    chars["gpus"][0].pop("decode_compute", None)
    chars["gpus"][0]["vram_total_bytes"] = 32 * gib
    adapter.host["machine_characteristics"] = dumps(chars)
    adapter.host["runtime_facts"] = dict(
        adapter.host["runtime_facts"],
        gpus=[{"uuid": chars["gpus"][0]["uuid"], "free_bytes": 30 * gib, "processes": 0}],
    )
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], dense_bytes=28 * gib)
    adapter.host["draft_model_facts"] = dict(
        adapter.host["draft_model_facts"], dense_bytes=31 * gib
    )
    result, line, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and "--spec-type" not in result.argv and head not in result.argv
    note = line["strategy"]["notes"][-1]
    assert note.startswith(
        f"draft head: {head} left out; loading it breaks full GPU homing of the "
        "target model's routed experts ("
    )

    # Both plain and loaded exceed gpu_room -> not a straddle, fallback does not reject.
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "both-over", measured=PAYS)
    adapter.host["machine_characteristics"] = dumps(chars)
    adapter.host["runtime_facts"] = dict(
        adapter.host["runtime_facts"],
        gpus=[{"uuid": chars["gpus"][0]["uuid"], "free_bytes": 20 * gib, "processes": 0}],
    )
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], dense_bytes=28 * gib)
    adapter.host["draft_model_facts"] = dict(
        adapter.host["draft_model_facts"], dense_bytes=31 * gib
    )
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv

    # Unified memory machine (tier_gpu returns None) -> discrete fallback does not fire.
    uma = copy.deepcopy(chars)
    uma["memory"]["unified"] = True
    inputs, spec, adapter, out, head = flash_launch(tmp_path / "uma", measured=PAYS)
    adapter.host["machine_characteristics"] = dumps(uma)
    adapter.host["runtime_facts"] = dict(
        adapter.host["runtime_facts"],
        gpus=[{"uuid": uma["gpus"][0]["uuid"], "free_bytes": 30 * gib, "processes": 0}],
    )
    adapter.host["model_facts"] = dict(adapter.host["model_facts"], dense_bytes=28 * gib)
    adapter.host["draft_model_facts"] = dict(
        adapter.host["draft_model_facts"], dense_bytes=31 * gib
    )
    result, _, _ = resolved(inputs, spec, adapter, out)
    assert result.code == 0 and head in result.argv
