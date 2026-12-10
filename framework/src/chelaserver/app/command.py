# SPDX-License-Identifier: Apache-2.0
"""Friendly commands that prepare inputs for the existing owned launcher."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from chelaserver.app.hub import download
from chelaserver.configuration.settings import host_platform, schema
from chelaserver.launch import typed_command
from chelaserver.launch.resources import data_directory, installed_resources, read_resources
from chelaserver.launch.typed import LOOPBACK, connect_host, listen_host
from chelaserver.platform.captured_command import run_captured
from chelaserver.platform.resources import scope_memory
from chelaserver.platform.windows import win32


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    setting_names = ", ".join(schema()["properties"])
    for mode in ("cli", "serve"):
        parser = commands.add_parser(
            mode,
            help="load a GGUF and "
            + ("chat in the terminal" if mode == "cli" else "start the OpenAI-compatible API"),
            epilog=f"Typed settings for --set: {setting_names}.",
        )
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "-hf", "-hfr", "--hf-repo", help="Hugging Face repository[:quantization]"
        )
        source.add_argument("-m", "--model", type=Path, help="local first GGUF shard (no download)")
        parser.add_argument(
            "-hff", "--hf-file", help="exact GGUF path inside the Hugging Face repo"
        )
        parser.add_argument(
            "--ple",
            "--shard",
            dest="shards",
            action="append",
            default=[],
            metavar="FNAME,...",
            help="extra GGUF shards of the model, comma separated, repeatable: a per-layer "
            "embedding table kept apart from the model, say",
        )
        parser.add_argument(
            "--draft-model",
            metavar="PATH|off",
            help=(
                "external paired draft GGUF (DSpark / DFlash2 / DFlash), "
                "or 'off' to disable automatic drafting"
            ),
        )
        parser.add_argument("--revision", default="main", help="Hugging Face revision")
        parser.add_argument("--model-dir", type=Path, default=data_directory() / "models")
        parser.add_argument(
            "--resources",
            type=Path,
            help="engine descriptor of a source build (the installer sets this)",
        )
        if mode == "serve":
            parser.add_argument(
                "--host",
                default=LOOPBACK,
                help="IPv4 address to listen on: 127.0.0.1 (default) is this machine only; "
                "0.0.0.0 also accepts other devices on your network",
            )
        typed_command.gpu_options(parser)
        parser.add_argument("--port", type=int, default=8080)
        parser.add_argument(
            "--context",
            type=int,
            help="context in tokens (default: the largest multiple of 8192, up to the model's "
            "trained context, that memory holds when full)",
        )
        parser.add_argument(
            "--settings", type=Path, help="typed settings file (see docs/configuration.md)"
        )
        parser.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="override one setting; repeat for more",
        )
        parser.add_argument("--machine", type=Path, help=argparse.SUPPRESS)
        parser.add_argument("--reprofile", action="store_true")
        parser.add_argument(
            "--prompt-cache-mib",
            type=int,
            metavar="N",
            help="size limit of each model's prompt cache on disk, in MiB",
        )
        parser.add_argument(
            "--layer-events",
            action="store_true",
            help="record the engine's event for each layer in the run's events file, for "
            "measuring; left out by default, since a server left running writes them without end",
        )
        if mode == "cli":
            parser.add_argument("-p", "--prompt", help="answer one prompt and exit")
            parser.add_argument("-n", "--max-tokens", type=int, default=512)


def physical_memory() -> int:
    if sys.platform == "win32":
        return win32.system_memory()["physical_total_bytes"]
    if sys.platform == "darwin":
        result = run_captured(["sysctl", "-n", "hw.memsize"], timeout=10)
        result.check_returncode()
        return int(result.stdout)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise ValueError("cannot read system RAM; provide --runtime-policy")


# Present when systemd is the init system, the test sd_booted() makes.
SYSTEMD = "/run/systemd/system"


def memory_budget() -> int:
    """The machine's memory, or in a container the container's memory limit.

    Without systemd as the init system, as in a container, a launch runs in the cgroup it starts
    in (docs/docker.md), so a finite memory.max there is the budget. The launch refuses a cgroup
    without one, or one that allows swap.
    """
    if sys.platform == "linux" and not Path(SYSTEMD).exists():
        limit, _ = scope_memory(lambda path: Path(path).read_text())
        if limit.isdigit():
            return int(limit)
    return physical_memory()


def default_policy(state: Path) -> dict[str, object]:
    """The whole machine (or container): the engine uses what is available and keeps its own
    margin."""
    return {
        "platform": host_platform(),
        "lock_path": str(state / "runtime.lock"),
        "stop_path": str(state / "runtime.stop"),
        "memory_budget_bytes": memory_budget(),
        "minimum_memlock_bytes": 0,
        "cleanup_seconds": 30,
    }


def run(args: argparse.Namespace) -> int:
    from chelaserver.app.chat import chat
    from chelaserver.engine.command import run_native

    if not 1 <= args.port <= 65535 or (args.context is not None and args.context < 1):
        raise ValueError("port must be 1..65535; context must be positive")
    # Terminal chat talks to its own server, so only serve listens beyond this machine.
    host = listen_host(args.host) if args.command == "serve" else LOOPBACK
    if args.command == "cli" and args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    if args.machine and args.reprofile:
        raise ValueError("choose --machine or --reprofile")
    if args.hf_file is not None and not args.hf_repo:
        raise ValueError("--hf-file requires --hf-repo")
    resources = args.resources or installed_resources()
    if not resources.is_file():
        raise ValueError(
            "engine not installed; run the installer (see docs/quickstart.md) "
            "or pass --resources FILE"
        )
    deployment = read_resources(resources)
    if deployment.platform is not None and deployment.platform != host_platform():
        raise ValueError("engine resources target a different platform")
    if not Path(deployment.binary).is_file() or not os.access(deployment.binary, os.X_OK):
        raise ValueError("engine server is missing or not executable; rerun the installer")
    for _, template in deployment.templates:
        if not Path(template).is_file():
            raise ValueError("engine chat template is missing; rerun the installer")
    state = (data_directory() / "state").resolve()
    state.mkdir(parents=True, exist_ok=True)
    policy_path = state / ("policy-" + uuid.uuid4().hex + ".json")
    if args.hf_repo:
        # The managed launcher does not wire --mmproj yet, so skip companion projectors here.
        model = download(
            args.hf_repo,
            args.revision,
            args.model_dir.expanduser().resolve(),
            binary=deployment.binary,
            filename=args.hf_file or "",
            auto_projector=False,
        ).model
    else:
        # Hugging Face snapshot symlinks point to content-addressed blobs. Keep
        # the supplied filename so the loader can find its numbered siblings.
        model = args.model.expanduser().absolute()
        if not model.is_file():
            raise ValueError(f"model file does not exist: {model}")
    policy = default_policy(state)
    # Keep the policy alongside launch receipts for reproducibility.
    policy_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    typed_command.add_command(parser.add_subparsers(dest="command", required=True))
    command = [
        "launch",
        "--execute",
        "--resources",
        str(resources.resolve()),
        "--runtime-policy",
        str(policy_path),
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(args.port),
        "--output-dir",
        str(state / "runs" / uuid.uuid4().hex),
    ]
    for name in ("main_gpu", "split_mode", "tensor_split"):
        option = getattr(args, name)
        if option is not None:
            command.extend(["--" + name.replace("_", "-"), str(option)])
    for shard in args.shards:
        command.extend(["--shard", shard])
    if args.draft_model is not None:
        draft_value = (
            "off"
            if args.draft_model.lower() == "off"
            else str(Path(args.draft_model).expanduser().resolve(strict=True))
        )
        command.extend(["--draft-model", draft_value])
    if args.context is not None:
        command.extend(["--context", str(args.context)])
    for name in ("settings", "machine"):
        if getattr(args, name):
            command.extend(["--" + name, str(getattr(args, name))])
    for value in args.overrides:
        command.extend(["--set", value])
    if args.reprofile:
        command.append("--reprofile")
    if args.prompt_cache_mib is not None:
        command.extend(["--prompt-cache-mib", str(args.prompt_cache_mib)])
    # serve and cli run for a person, for as long as they like: without the per-layer events.
    if not args.layer_events:
        command.append("--no-layer-events")
    launch = parser.parse_args(command)
    if args.command == "serve":
        print(f"Starting API at http://{connect_host(host)}:{args.port}/v1", file=sys.stderr)
        if host == "0.0.0.0":
            print(
                f"Other devices reach it at this machine's network address, port {args.port}",
                file=sys.stderr,
            )
        return typed_command.run(launch)
    return run_native(
        launch,
        typed_command.inputs(launch),
        session=lambda: chat(args.port, args.prompt, args.max_tokens),
    )
