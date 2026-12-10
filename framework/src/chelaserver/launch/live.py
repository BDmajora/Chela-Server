"""Lazy live host facts for explicitly requested native launch preparation.

Constructing this adapter performs no observations. Filesystem artifact effects
remain the existing implementation; each host fact is queried at its original
resolver call point. These observations are not execution admission or a memory
budget guarantee: the worker verifies its actual resource envelope separately.
"""

from __future__ import annotations

import datetime
import os
import platform
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Protocol

from chelaserver.engine import decode_steps
from chelaserver.engine import model as engine_model
from chelaserver.launch.recorded import RecordedArtifacts
from chelaserver.launch.resources import cmake_gpu_backends
from chelaserver.launch.types import Fact, LaunchInput, Reply
from chelaserver.machine.identity import KFD_NODES
from chelaserver.platform.captured_command import run_captured
from chelaserver.platform.resources import scope_memory
from chelaserver.strategy import inputs as strategy_inputs
from chelaserver.strategy.weights import dense_weights


def cpu_count(value: str) -> str:
    """The CPUs a Linux CPU list (cpuset.cpus.effective) names, each once: "0-3,8" is 5."""
    seen: set[int] = set()

    def number(text: str) -> int:
        match = re.match(r"\s*([+-]?\d+)", text)
        return int(match.group(1)) if match else 0

    for part in value.split(","):
        pieces = part.split("-")
        start = number(pieces[0])
        stop = number(pieces[1]) if len(pieces) == 2 else start
        seen.update(range(start, stop + 1))
    return str(len(seen)) if seen else ""


def model_facts(
    binary: str,
    path: str,
    run: engine_model.Run,
    shards: Sequence[str] = (),
    head: Optional[str] = None,
) -> object:
    """The model_facts fact of the model PATH, with its --shard/--ple values SHARDS, as the
    server BINARY would load it (chelaserver.strategy.inputs); with the MTP head HEAD loaded too,
    the draft_model_facts fact."""
    model = engine_model.query(binary, path, run, shards, head)
    facts = strategy_inputs.facts_from_engine(model)
    # what a token reads whole, which the strategy's decode estimates take
    read = dense_weights(model).active_bytes
    return strategy_inputs.model_facts_json(replace(facts, dense_read_bytes=read))


@dataclass(frozen=True)
class Command:
    returncode: int
    stdout: str
    stderr: str = ""


class Host(Protocol):
    def command(self, argv: Sequence[str], timeout: float = 10) -> Command: ...
    def exists(self, path: str) -> bool: ...
    def readable(self, path: str) -> bool: ...
    def which(self, name: str) -> bool: ...
    def text(self, path: str) -> str: ...
    def uid(self) -> int: ...
    def suffix(self) -> str: ...
    def system(self) -> str: ...
    def machine(self) -> str: ...
    def disk_free(self, path: str) -> int: ...


class NativeHost:
    """Concrete standard-library host operations, with bounded command waits."""

    def command(self, argv: Sequence[str], timeout: float = 10) -> Command:
        result = run_captured(argv, timeout=timeout)
        return Command(result.returncode, result.stdout, result.stderr)

    def exists(self, path: str) -> bool:
        return Path(path).exists()

    def readable(self, path: str) -> bool:
        return os.access(path, os.R_OK)

    def which(self, name: str) -> bool:
        return shutil.which(name) is not None

    def text(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8", errors="replace")

    def uid(self) -> int:
        return os.geteuid()

    def suffix(self) -> str:
        return datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid())

    def system(self) -> str:
        return platform.system()

    def machine(self) -> str:
        return platform.machine()

    def disk_free(self, path: str) -> int:
        return shutil.disk_usage(path).free


HOST_FACTS = frozenset(
    "gpu_available ss_available systemd cgroup_v2 scope_memory user_manager memory_controller "
    "euid memory_kib filesystem gpu_memory gpu_processes port_busy scope_suffix "
    "platform_system platform_machine default_threads physical_memory disk_free "
    "runtime_facts model_drive_key engine_gpu_backends cpu_topology model_facts "
    "draft_model_facts decode_steps decode_probe".split()
)


class LiveArtifacts:
    def __init__(
        self,
        inputs: LaunchInput,
        *,
        host: Host,
        machine: Optional[str] = None,
        strategy_host: Optional[strategy_inputs.Host] = None,
        measurements: Optional[Path] = None,
    ) -> None:
        """MACHINE: the characteristics text the launch strategy derives from, if any.

        STRATEGY_HOST reads the strategy's runtime facts; by default this host,
        with the launch's environment. MEASUREMENTS is the file of the decode
        probe measurements this machine keeps; by default the per-user one.
        """
        self.inputs, self.host = inputs, host
        self.machine = machine
        self.strategy_host = strategy_host or strategy_inputs.NativeHost(dict(inputs.environment))
        self.measurements = measurements
        self.artifacts = RecordedArtifacts(inputs, {})

    def __call__(self, fact: Fact) -> Reply:
        if fact.name == "machine_characteristics":
            return Reply(self.machine)
        if fact.name not in HOST_FACTS:
            return self.artifacts(fact)
        value = self.value(fact)
        # Reuse the exact lazy fact-shape contract used by recorded launches.
        return RecordedArtifacts(self.inputs, {fact.name: value})(fact)

    def output(self, argv: Sequence[str], *, check: bool = True) -> str:
        result = self.host.command(argv)
        if check and result.returncode:
            raise RuntimeError(
                f"host command failed ({result.returncode}): {argv[0]}: {result.stderr}"
            )
        return result.stdout.rstrip("\n")

    def value(self, fact: Fact) -> object:
        name, args, host = fact.name, fact.arguments, self.host
        if name == "gpu_available":
            # The VRAM tier's GPUs can be read: NVIDIA's through nvidia-smi, AMD's through amdkfd.
            return host.which("nvidia-smi") or host.exists(KFD_NODES)
        if name == "ss_available":
            return host.which("ss")
        if name == "gpu_memory":
            result = host.command(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
            )
            return result.stdout.splitlines()[0] if not result.returncode and result.stdout else ""
        if name == "gpu_processes":
            return self.output(
                ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
            )
        if name == "port_busy":
            return self.output(["ss", "-Hltn", "sport = :" + args[0]], check=False)
        if name == "systemd":
            # The same test as sd_booted(): systemd is running as the init system.
            return host.exists("/run/systemd/system")
        if name == "cgroup_v2":
            return host.exists("/sys/fs/cgroup/cgroup.controllers")
        if name == "scope_memory":
            # The cgroup a launch without systemd runs in: memory.max and memory.swap.max.
            return list(scope_memory(host.text))
        if name == "memory_kib":
            rows = {
                line.split()[0]: line.split()[1]
                for line in host.text("/proc/meminfo").splitlines()
                if len(line.split()) >= 2
            }
            return int(rows.get("MemTotal:", "0")), int(rows.get("MemAvailable:", "0"))
        if name == "euid":
            return host.uid()
        if name == "user_manager":
            return host.command(["systemctl", "--user", "show-environment"]).returncode == 0
        if name == "memory_controller":
            path = (
                f"/sys/fs/cgroup/user.slice/user-{args[0]}.slice/"
                f"user@{args[0]}.service/cgroup.controllers"
            )
            try:
                return "memory" in host.text(path).split()
            except OSError:
                return False
        if name == "default_threads":
            paths = ("/sys/devices/cpu_core/cpus", "/sys/devices/cpu_atom/cpus")
            if all(host.readable(path) for path in paths):
                value = cpu_count(",".join(host.text(path).strip() for path in paths))
                if value:
                    return value
            return self.output(["nproc"])
        if name == "filesystem":
            ancestor = Path(args[0])
            while not host.exists(str(ancestor)):
                parent = ancestor.parent
                if parent == ancestor:
                    raise FileNotFoundError("no existing ancestor for prompt cache: " + args[0])
                ancestor = parent
            return self.output(["stat", "-f", "-c", "%T", str(ancestor)])
        if name == "scope_suffix":
            return host.suffix()
        if name == "platform_system":
            return host.system()
        if name == "platform_machine":
            return host.machine()
        if name == "physical_memory":
            return self.output(["sysctl", "-n", "hw.memsize"])
        if name == "disk_free":
            return host.disk_free(args[0])
        if name == "runtime_facts":
            facts = strategy_inputs.read_runtime(
                host=self.strategy_host, native_cuda="CUDA" in args
            )
            return strategy_inputs.runtime_facts_json(facts)
        if name == "cpu_topology":
            from chelaserver.machine.profile import TOPOLOGY

            return TOPOLOGY[self.strategy_host.platform()][1](self.strategy_host)
        if name == "model_drive_key":
            return strategy_inputs.model_drive_key(args, self.strategy_host)
        if name == "model_facts":
            # The engine's facts of the model ARGS[1] with its shards ARGS[2:], as the server
            # ARGS[0] would load it.
            return model_facts(
                args[0],
                args[1],
                lambda argv: host.command(argv, timeout=engine_model.TIMEOUT_S),
                args[2:],
            )
        if name == "draft_model_facts":
            # With (BINARY, COMPANION), the standalone companion's facts from --ssd-model-facts;
            # with (BINARY, MODEL, HEAD, *SHARDS), the target model's facts with its MTP head.
            # Where the engine reads none, the launch leaves the candidate out, and the error says
            # why.
            try:
                if len(args) == 2:
                    return model_facts(
                        args[0],
                        args[1],
                        lambda argv: host.command(argv, timeout=engine_model.TIMEOUT_S),
                    )
                return model_facts(
                    args[0],
                    args[1],
                    lambda argv: host.command(argv, timeout=engine_model.TIMEOUT_S),
                    args[3:],
                    args[2],
                )
            except ValueError as error:
                return str(error)
        if name in ("decode_steps", "decode_probe"):
            # A decode probe (chelaserver.engine.decode_steps): the measurement kept for it, or None;
            # or the probe run now, its measurement kept, or why it measured nothing.
            request = decode_steps.Request.parse(args)
            kept = self.measurements or decode_steps.store_path(
                self.strategy_host.platform(), dict(self.inputs.environment)
            )
            if name == "decode_steps":
                return decode_steps.cached(request, kept)
            return decode_steps.probe(
                request, kept, lambda argv: host.command(argv, timeout=decode_steps.TIMEOUT_S)
            )
        if name == "engine_gpu_backends":
            # The build the server executable came from: build/bin/chelaserver lies beside
            # build/CMakeCache.txt.
            build = os.path.dirname(os.path.dirname(args[0]))
            try:
                return list(cmake_gpu_backends(host.text(os.path.join(build, "CMakeCache.txt"))))
            except OSError:
                return None
        raise ValueError("Unknown live host fact: " + name)
