"""Controller-side handle for an explicit native guardian and resource worker."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from chelaserver.launch.types import Resolution
from chelaserver.platform.host import (
    Resources,
    acquire_lock,
    borrow_lock,
    descriptor,
    link,
    spawn_detached,
)
from chelaserver.platform.policy import Policy
from chelaserver.platform.run_directory import Reservation
from chelaserver.platform.worker import _file_mtime_utc, _utc_now, cleanup_confirmed, save

CONTROLLER_TRACE_FILE = "controller-exit.jsonl"
SERVER_LOG_TAIL_LINES = 10
SERVER_LOG_TAIL_BYTES = 64 * 1024


def record_controller_event(directory: Path, event: str, **fields: object) -> None:
    """Append one best-effort UTC controller shutdown breadcrumb."""
    entry: dict[str, object] = {"at": _utc_now(), "event": event, **fields}
    try:
        with (directory / CONTROLLER_TRACE_FILE).open(
            "a", encoding="utf-8", newline="\n"
        ) as stream:
            stream.write(json.dumps(entry, separators=(",", ":")) + "\n")
    except OSError:
        pass


def scope_command(resolution: Resolution, policy: Policy) -> tuple[list[str], Optional[str]]:
    if policy.platform in ("darwin", "windows"):
        # The Windows guardian creates the job object that is the scope.
        if resolution.scope:
            raise ValueError(
                {"darwin": "Darwin", "windows": "Windows"}[policy.platform]
                + " launch must not carry a Linux scope"
            )
        return [], None
    prefix = list(resolution.scope)
    if not prefix:
        # Without systemd, as in a container: the cgroup the launch starts in is the scope, and
        # the worker refuses one that does not hold the budget with zero swap.
        return [], None
    if prefix[:2] not in (["systemd-run", "--scope"], ["systemd-run", "--user"]):
        raise ValueError("native Linux launch requires the resolved systemd scope")
    memory = [value.split("=", 1)[1] for value in prefix if value.startswith("MemoryMax=")]
    if memory != [str(policy.memory_budget_bytes)] or "MemorySwapMax=0" not in prefix:
        raise ValueError("resolved scope must match the explicit byte budget and zero swap")
    units = [i for i, value in enumerate(prefix) if value.startswith("--unit=")]
    if len(units) != 1:
        raise ValueError("resolved scope must contain exactly one unit")
    unit = "chelaserver-" + uuid.uuid4().hex + ".scope"
    prefix[units[0]] = "--unit=" + unit
    index = prefix.index("taskset") if "taskset" in prefix else len(prefix)
    prefix[index:index] = ["-p", "Delegate=yes"]
    return prefix, unit


def server_log_tail(directory: Path) -> str:
    """The end of the server's log, where an early exit states its cause."""
    try:
        with (directory / "server.log").open("rb") as log:
            log.seek(max(0, log.seek(0, os.SEEK_END) - SERVER_LOG_TAIL_BYTES))
            lines = log.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    return "\nLast lines of server.log:\n" + "\n".join(lines[-SERVER_LOG_TAIL_LINES:])


def listening_host(argv: Sequence[str]) -> str:
    """The address the server binds: its last --host, else the server's default, loopback."""
    hosts = [value for option, value in zip(argv, argv[1:]) if option == "--host"]
    return hosts[-1] if hosts else "127.0.0.1"


def worker_environment(environment: dict[str, str]) -> dict[str, str]:
    # Engine loaders/knobs belong to the server, not the Python lock owner.
    # Carry them privately in the process environment; never persist values in
    # runtime.json or command arguments. A worker restores them only for Popen.
    prefixes = (
        "GGML_",
        "LLAMA_",
        "SSD_LLAMA_",
        "LD_",
        "DYLD_",
        "CUDA_",
        "HIP_",
        "ROCR_",
        "HSA_",
        "OMP_",
        "KMP_",
        "OPENBLAS_",
    )
    moved = {
        key: value
        for key, value in environment.items()
        if key.startswith(prefixes) or key in ("PYTHONPATH", "PYTHONHOME")
    }
    control = {key: value for key, value in environment.items() if key not in moved}
    control["CHELASERVER_INTERNAL_SERVER_ENV"] = json.dumps(moved)
    return control


class OwnedProcess:
    def __init__(
        self,
        resolution: Resolution,
        directory: str,
        policy: Policy,
        *,
        reservation: Reservation,
        inherited_lock_fd: Optional[int] = None,
        command_mode: bool = False,
    ) -> None:
        if resolution.code != 0 or resolution.needed is not None or not resolution.argv:
            raise ValueError("native launch requires a complete successful resolution")
        reservation.verify()
        if Path(directory).resolve() != reservation.directory:
            raise ValueError("execution directory differs from reservation")
        self.directory, self.policy = reservation.directory, policy
        self.host = listening_host(resolution.argv)
        self.connection: Optional[socket.socket] = None
        self.guardian: Optional[subprocess.Popen[bytes]] = None
        self._lock: Optional[int] = None
        if Path(policy.stop_path).exists() or (self.directory / "STOP").exists():
            raise InterruptedError("STOP exists before native launch")
        scope, unit = scope_command(resolution, policy)
        specification = {
            "argv": list(resolution.argv),
            "directory": str(self.directory.resolve()),
            "scope": scope,
            "unit": unit,
            "policy": asdict(policy),
            "command_mode": command_mode,
        }
        path = self.directory / "runtime.json"
        child_end: Optional[socket.socket] = None
        try:
            if inherited_lock_fd is None:
                self._lock = acquire_lock(policy.lock_path)
            else:
                # The caller's batch lease stays held when this owner's copy closes.
                self._lock = borrow_lock(inherited_lock_fd, policy.lock_path)
            reservation.verify()
            save(path, specification)
            self.connection, child_end = link()
            with (self.directory / "owner.log").open("xb") as log:
                self.guardian = spawn_detached(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "chelaserver.platform.worker",
                        "--guardian",
                        "--spec",
                        str(path),
                        "--controller-fd",
                        str(descriptor(child_end.fileno())),
                        "--lock-fd",
                        str(descriptor(self._lock)),
                    ],
                    env=worker_environment(dict(resolution.effective_environment)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    pass_fds=(child_end.fileno(), self._lock),
                )
        except BaseException:
            if self.connection is not None:
                self.connection.close()
            if self._lock is not None:
                os.close(self._lock)
                self._lock = None
            raise
        finally:
            if child_end is not None:
                child_end.close()

    def state(self) -> dict[str, Any]:
        path = self.directory / "server-state.json"
        if not path.exists():
            return {"pid": None, "returncode": None}
        value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return value

    def poll(self) -> Optional[int]:
        assert self.guardian is not None
        ended = self.guardian.poll()
        if ended is not None:
            return ended
        receipt = self.directory / "ownership.json"
        if (
            receipt.exists()
            and json.loads(receipt.read_text(encoding="utf-8")).get("status") == "failed"
        ):
            return 1
        value = self.state()["returncode"]
        return None if value is None else int(value)

    def confirm_listener(self, port: int) -> None:
        pid = self.state()["pid"]
        if not isinstance(pid, int):
            raise RuntimeError("owned server PID has not been published")
        Resources(self.policy).confirm_listener(pid, self.host, port)

    def stop(self) -> None:
        assert self.guardian is not None
        run_stop = self.directory / "STOP"
        runtime_stop = Path(self.policy.stop_path)
        run_stop_exists = run_stop.exists()
        runtime_stop_exists = runtime_stop.exists()
        record_controller_event(
            self.directory,
            "owner_stop_begin",
            guardian_poll=self.guardian.poll(),
            server_returncode=self.state().get("returncode"),
            run_stop_exists=run_stop_exists,
            run_stop_mtime=_file_mtime_utc(run_stop) if run_stop_exists else None,
            runtime_stop_exists=runtime_stop_exists,
            runtime_stop_mtime=_file_mtime_utc(runtime_stop) if runtime_stop_exists else None,
        )
        run_stop.touch()
        try:
            ended = self.guardian.wait(timeout=self.policy.cleanup_seconds + 15)
        except subprocess.TimeoutExpired as error:
            record_controller_event(self.directory, "guardian_wait_timeout")
            # Do not kill a cleanup owner to satisfy the caller's timeout.
            raise RuntimeError(
                "cleanup is unconfirmed; guardian retains the device lock"
            ) from error
        confirmed = cleanup_confirmed(self.directory / "ownership.json")
        record_controller_event(
            self.directory,
            "guardian_wait_done",
            returncode=ended,
            cleanup_confirmed=confirmed,
        )
        if not confirmed:
            raise RuntimeError("native cleanup receipt is missing or unconfirmed")
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None
        receipt = json.loads((self.directory / "ownership.json").read_text(encoding="utf-8"))
        record_controller_event(
            self.directory,
            "owner_stop_done",
            guardian_returncode=ended,
            receipt_status=receipt.get("status"),
            stop_reason=receipt.get("stop_reason"),
        )
        if ended != 0 or receipt.get("status") != "passed":
            reason = receipt.get("error") or f"guardian exited with {ended}"
            raise RuntimeError(
                f"owned native execution failed: {reason}; see {self.directory}"
                + server_log_tail(self.directory)
            )
