"""Local file facts plus required recorded host facts; never starts an engine."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from chelaserver.engine import decode_steps
from chelaserver.launch.resources import GPU_BACKENDS
from chelaserver.launch.types import Fact, LaunchInput, Reply
from chelaserver.machine import characteristics
from chelaserver.strategy import inputs as strategy_inputs


class RecordedArtifacts:
    """Filesystem effects are local; host observations must be supplied explicitly.

    A missing host field fails only when requested. This object does not call
    nvidia-smi, sysctl, systemd, sockets, /proc or a server executable, so the
    model's facts (the engine's) are recorded too.
    """

    def __init__(self, inputs: LaunchInput, host: Mapping[str, object]):
        self.inputs, self.host = inputs, host

    def __call__(self, fact: Fact) -> Reply:
        name, args = fact.name, fact.arguments
        if name == "is_file":
            return Reply(Path(args[0]).is_file())
        if name == "is_executable":
            return Reply(os.access(args[0], os.X_OK))
        if name == "draft_heads":
            # [path, bytes] of the MTP head files (mtp-*.gguf) in the directory ARGS[0]
            directory = Path(args[0])
            if not directory.is_dir():
                return Reply([])
            return Reply(
                sorted(
                    [str(path), path.stat().st_size]
                    for path in directory.iterdir()
                    if path.name.lower().startswith("mtp-")
                    and path.name.lower().endswith(".gguf")
                    and path.is_file()
                )
            )
        if name == "paired_drafts":
            # [path, bytes] of companion paired drafters (DSpark / DFlash2 / DFlash) in ARGS[0]
            directory = Path(args[0])
            if not directory.is_dir():
                return Reply([])
            return Reply(
                sorted(
                    [str(path), path.stat().st_size]
                    for path in directory.iterdir()
                    if path.name.lower().endswith(".gguf")
                    and any(tag in path.name.lower() for tag in ("dspark", "dflash2", "dflash"))
                    and path.is_file()
                )
            )
        if name == "read_text":
            with open(args[0], encoding="utf-8", newline="") as stream:
                return Reply(stream.read())
        if name == "resolved_path":
            path = args[0]
            if path == "~" or path.startswith("~/"):
                path = dict(self.inputs.environment).get("HOME", str(Path.home())) + path[1:]
            return Reply(str(Path(path).expanduser().resolve()))
        if name == "write_exclusive":
            with Path(args[0]).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(args[1])
            return Reply()
        if name == "cpu_topology" and name not in self.host:
            saved = self.host.get("machine_characteristics")
            if saved is not None:
                data = (
                    characteristics.loads(saved)
                    if isinstance(saved, str)
                    else characteristics.validate(saved)
                )
                return Reply(data["cpu"])
        if (
            name in ("machine_characteristics", "model_drive_key", "engine_gpu_backends")
            and name not in self.host
        ):
            # Absent: no strategy, no drive term in it, or an engine whose GPU backends are unknown.
            return Reply(None)
        if name == "decode_steps" and name not in self.host:
            return Reply(None)  # no decode probe measurement kept on the recorded machine
        if name == "systemd" and name not in self.host:
            # Recordings made before this fact existed came from systemd hosts.
            return Reply(True)
        if name not in self.host:
            raise ValueError(f"Missing recorded host fact: {name}")
        value = self.host[name]
        if name == "cpu_topology":
            return Reply(value)  # The shared RAM thread selector validates this topology.
        boolean = {
            "gpu_available",
            "ss_available",
            "systemd",
            "cgroup_v2",
            "user_manager",
            "memory_controller",
        }
        textual = {
            "filesystem",
            "gpu_memory",
            "gpu_processes",
            "port_busy",
            "scope_suffix",
            "platform_system",
            "platform_machine",
        }
        converted = {"default_threads", "physical_memory", "disk_free"}
        if name == "machine_characteristics":
            # A chelaserver-machine/1 object, or its text; the resolver gets canonical text.
            try:
                if isinstance(value, str):
                    return Reply(characteristics.dumps(characteristics.loads(value)))
                return Reply(characteristics.dumps(characteristics.validate(value)))
            except ValueError as error:
                raise ValueError(f"Recorded host fact {name}: {error}") from error
        if name == "draft_model_facts" and isinstance(value, Mapping) and "paths" not in value:
            head_key = args[1] if len(args) == 2 else (args[2] if len(args) >= 3 else "")
            if head_key not in value:
                raise ValueError(f"Missing recorded host fact: {name} for {head_key!r}")
            value = value[head_key]
        if name == "draft_model_facts" and isinstance(value, str):
            return Reply(value)  # why the engine read no facts of the model with its head
        if name in ("decode_steps", "decode_probe"):
            if isinstance(value, Mapping) and "version" not in value:
                head_key = decode_steps.Request.parse(args).head if args else ""
                if head_key in value:
                    value = value[head_key]
                elif name == "decode_steps":
                    return Reply(None)
                else:
                    raise ValueError(f"Missing recorded host fact: {name} for {head_key!r}")
            # A decode probe's measurement (chelaserver.engine.decode_steps); none kept, or why the
            # probe measured nothing.
            if (name == "decode_steps" and value is None) or (
                name == "decode_probe" and isinstance(value, str)
            ):
                return Reply(value)
            try:
                return Reply(decode_steps.validate(value))
            except ValueError as error:
                raise ValueError(f"Recorded host fact {name}: {error}") from error
        if name in ("model_facts", "draft_model_facts", "runtime_facts"):
            # Serialised strategy inputs, read back strictly and written out again.
            try:
                if name != "runtime_facts":
                    facts = strategy_inputs.model_facts_from(value)
                    return Reply(strategy_inputs.model_facts_json(facts))
                runtime = strategy_inputs.runtime_facts_from(value)
                return Reply(strategy_inputs.runtime_facts_json(runtime))
            except ValueError as error:
                raise ValueError(f"Recorded host fact {name}: {error}") from error
        if name == "model_drive_key":
            if value is not None and not isinstance(value, str):
                raise ValueError(f"Recorded host fact {name}: expected text or null")
            return Reply(value)
        if name == "engine_gpu_backends":
            if value is not None and (
                not isinstance(value, list)
                or any(backend not in GPU_BACKENDS for backend in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(
                    f"Recorded host fact {name}: expected null or distinct names of "
                    + ", ".join(GPU_BACKENDS)
                )
            return Reply(value)
        if name in boolean:
            if not isinstance(value, bool):
                raise ValueError(f"Recorded host fact {name}: expected a JSON boolean")
        elif name == "euid":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Recorded host fact {name}: expected an integer")
        elif name == "memory_kib":
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
            ):
                raise ValueError(
                    f"Recorded host fact {name}: expected two integers [total, available]"
                )
        elif name == "scope_memory":
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or any(not isinstance(item, str) for item in value)
            ):
                raise ValueError(
                    f"Recorded host fact {name}: expected two texts [memory.max, memory.swap.max]"
                )
            value = list(value)
        elif name in textual:
            if not isinstance(value, str):
                raise ValueError(f"Recorded host fact {name}: expected text")
        elif name in converted:
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError(f"Recorded host fact {name}: expected integer text or an integer")
            if name in ("physical_memory", "disk_free"):
                try:
                    int(value)
                except ValueError as error:
                    raise ValueError(f"Recorded host fact {name}: expected integer text") from error
            value = str(value)
        else:
            raise ValueError(f"Unknown recorded host fact: {name}")
        return Reply(value)
