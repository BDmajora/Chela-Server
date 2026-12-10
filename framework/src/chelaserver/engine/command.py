"""Opt-in native launch command; dry-run never imports or invokes this path."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import time
from collections.abc import Callable
from typing import Optional

from chelaserver.engine.core import Engine
from chelaserver.engine.owned import record_controller_event
from chelaserver.engine.runtime import Runtime
from chelaserver.launch.live import NativeHost
from chelaserver.launch.machine import MachineSource
from chelaserver.launch.typed_command import specification
from chelaserver.launch.types import LaunchInput, Output
from chelaserver.platform.host import STOP_SIGNALS
from chelaserver.platform.policy import Policy

# io_uring_setup has this number on every Linux architecture.
IO_URING_SETUP = 425


def io_uring_refusal() -> Optional[int]:
    """The error io_uring_setup returns here, or None where it makes a ring.

    On Linux the engine reads the model through io_uring and through nothing else, so the machine
    profile and the server fail where the kernel or a seccomp filter refuses it, as Docker 25 and
    later do by default.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    parameters = ctypes.create_string_buffer(120)  # struct io_uring_params, zeroed
    fd = libc.syscall(ctypes.c_long(IO_URING_SETUP), ctypes.c_long(1), parameters)
    if fd < 0:
        return ctypes.get_errno()
    os.close(fd)
    return None


def run_native(
    args: argparse.Namespace, inputs: LaunchInput, *, session: Optional[Callable[[], int]] = None
) -> int:
    if args.result is not None:
        raise ValueError("--result is dry-run only; execution writes receipts in --output-dir")
    if args.host_facts is not None:
        raise ValueError("--execute observes the live host; recorded --host-facts are dry-run only")
    if args.runtime_policy is None or args.output_dir is None or args.port is None:
        raise ValueError("--execute requires a runtime policy, a run directory and a port")
    if inputs.mode != "server":
        raise ValueError("owned execution currently supports server mode only")
    data = json.loads(args.runtime_policy.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("runtime policy must be a JSON object")
    policy = Policy.read(data)
    if policy.platform != args.platform:
        raise ValueError("--platform differs from runtime policy")
    if sys.platform == "linux" and policy.platform == "linux":
        refused = io_uring_refusal()
        if refused is not None:
            raise ValueError(
                "the engine reads the model through io_uring, which this system refuses "
                f"(io_uring_setup: {os.strerror(refused)}). In a Docker container, add "
                "--security-opt seccomp=unconfined: Docker 25 and later block io_uring by "
                "default (see docs/docker.md). Elsewhere, check the sysctl "
                "kernel.io_uring_disabled"
            )

    def emit(event: Output) -> None:
        stream = sys.stdout if event.channel == "stdout" and session is None else sys.stderr
        stream.write(event.text)
        stream.flush()

    trigger = "unknown"
    exit_code: Optional[int] = None

    def interrupted(number: int, _frame: object) -> None:
        nonlocal trigger
        trigger = f"signal:{number}"
        raise KeyboardInterrupt(f"signal {number}")

    runtime = Runtime(
        inputs,
        policy,
        host=NativeHost(),
        emit=emit,
        configuration=specification(args, strategy=True),
        machine=MachineSource(args.machine, args.reprofile),
    )
    engine: Optional[Engine] = None
    handlers = {number: signal.signal(number, interrupted) for number in STOP_SIGNALS}
    try:
        engine = runtime.engine(
            str(args.output_dir), args.port, 0, "static", "", list(inputs.extra)
        )
        if not engine.ok:
            trigger = "unhealthy"
            raise RuntimeError("owned server did not become healthy")
        if session is not None:
            trigger = "session_returned"
            exit_code = session()
            return exit_code
        while engine.alive():
            time.sleep(0.5)
        trigger = "alive_ended"
        exit_code = 0
        return exit_code
    except KeyboardInterrupt:
        if trigger == "unknown":
            trigger = "keyboard_interrupt"
        exit_code = 130
        return exit_code
    except BaseException as error:
        if trigger == "unknown":
            trigger = f"exception:{type(error).__name__}"
        raise
    finally:
        try:
            if engine is not None:
                record_controller_event(
                    args.output_dir,
                    "controller_finally",
                    trigger=trigger,
                    exit_code=exit_code,
                    pid=os.getpid(),
                )
                try:
                    engine.stop()
                except BaseException as error:
                    record_controller_event(
                        args.output_dir,
                        "controller_stop_error",
                        error_type=type(error).__name__,
                    )
                    raise
                record_controller_event(
                    args.output_dir,
                    "controller_stop_done",
                    exit_code=exit_code,
                )
        finally:
            for number, previous in handlers.items():
                signal.signal(number, previous)
