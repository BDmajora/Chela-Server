"""Internal explicit guardian/worker entry; importing the module has no effects.

The controller passes its already-held lock to a guardian. A scoped worker gets
that same open-file-description over SCM_RIGHTS, or on Windows the same handle
by inheritance. Unknown cleanup retains it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

from chelaserver.platform.captured_command import run_captured
from chelaserver.platform.guardian import GuardianNative, guard_worker
from chelaserver.platform.host import (
    STOP_SIGNALS,
    Lease,
    Resources,
    adopt,
    group_exists,
    replace,
    spawn_owned,
    stop_owned,
    watch,
)
from chelaserver.platform.policy import Policy
from chelaserver.platform.process import Process
from chelaserver.platform.resources import scope_pids
from chelaserver.platform.windows.process import JobScope

# The memory samples a run keeps. A server is sampled twice a second for as long as it runs, which
# over a day is a file of hundreds of megabytes that says the same thing on almost every line.
SAMPLES_DENSE_SECONDS = 60.0  # the load, where memory moves: every sample
SAMPLES_SPARSE_SECONDS = 30.0  # after it: one sample this often,
SAMPLES_CHANGE = 0.02  # and any sample whose memory moved by this share since the last one kept


def keep_sample(
    sample: Mapping[str, Any], started: float, written: Optional[Mapping[str, Any]]
) -> bool:
    """Whether SAMPLE goes into the run's memory samples, after the last one WRITTEN there.

    Every sample of the first minute is kept, as the load's course is read from them. After that
    one is kept every 30 seconds, and sooner when the server's memory or the host's available
    memory has moved by 2%, so that a steady run writes little and a run that is running out of
    memory still shows how.
    """
    now = float(sample["monotonic"])
    if written is None or now - started <= SAMPLES_DENSE_SECONDS:
        return True
    if now - float(written["monotonic"]) >= SAMPLES_SPARSE_SECONDS:
        return True
    for name in ("rss_bytes", "available_bytes"):
        before, after = written.get(name), sample.get(name)
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            if abs(after - before) > SAMPLES_CHANGE * max(abs(before), 1):
                return True
    return False


def save(path: Path, value: object) -> None:
    pending = path.with_name(path.name + ".pending")
    with pending.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    replace(str(pending), str(path))


class Effects:
    save = staticmethod(save)
    group_exists = staticmethod(group_exists)

    @staticmethod
    def file_identity(path: Path, hash_file: bool) -> Mapping[str, Any]:
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def systemctl(unit: str, user: bool, *arguments: str) -> subprocess.CompletedProcess[str]:
    return run_captured(["systemctl", *(["--user"] if user else []), *arguments, unit], timeout=10)


def scope_state(unit: str, user: bool) -> dict[str, Any]:
    value = systemctl(
        unit,
        user,
        "show",
        "--property=LoadState",
        "--property=ActiveState",
        "--property=ControlGroup",
    )
    fields = dict(row.split("=", 1) for row in value.stdout.splitlines() if "=" in row)
    group = fields.get("ControlGroup", "")
    pids: list[int] = []
    if group:
        path = Path("/sys/fs/cgroup") / group.lstrip("/")
        if path.exists():
            pids = sorted(scope_pids(path))
    gone = fields.get("LoadState") == "not-found" or (
        value.returncode == 0 and fields.get("ActiveState") in ("inactive", "failed") and not pids
    )
    return {
        "gone": gone and not pids,
        "fields": fields,
        "pids": pids,
        "returncode": value.returncode,
        "stdout": value.stdout,
        "stderr": value.stderr,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _file_mtime_utc(path: Path) -> Optional[str]:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return (
        datetime.fromtimestamp(mtime, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def cleanup_confirmed(path: Path) -> bool:
    try:
        server = json.loads(path.read_text(encoding="utf-8"))["server"]
        return (
            server.get("owned_processes_gone") is True and server.get("resource_scope_gone") is True
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


class Scope(Protocol):
    """The resource scope a guardian proves empty before it releases the lock."""

    @property
    def unit(self) -> Optional[str]:
        """The systemd unit a Linux lease peer must run in."""

    @property
    def native(self) -> Optional[GuardianNative]:
        """The platform's lease, worker start and stop signals, if not POSIX."""

    # The record of stopping the scope, whose state says whether it is gone, or
    # None without a scope, when the worker's receipt is the only evidence.
    def stop(self) -> Optional[dict[str, Any]]: ...
    def request_stop(self, pid: int) -> None: ...
    def close(self) -> None: ...


class Unscoped:
    """Darwin, and Linux without systemd (a container): no scope of the launch's own; the
    worker's receipt is the evidence of its cleanup."""

    unit: Optional[str] = None
    native: Optional[GuardianNative] = None

    def stop(self) -> Optional[dict[str, Any]]:
        return None

    def request_stop(self, pid: int) -> None:
        os.kill(pid, signal.SIGTERM)

    def close(self) -> None:
        pass


class SystemdScope:
    """Linux: a fresh transient scope unit, which the guardian stops and proves gone."""

    native: Optional[GuardianNative] = None

    def __init__(self, unit: str, user: bool) -> None:
        self.unit: Optional[str] = unit
        self.name, self.user = unit, user
        state = scope_state(unit, user)
        if state["fields"].get("LoadState") != "not-found":
            raise RuntimeError("fresh resource scope name is already present or unknown")

    def stop(self) -> Optional[dict[str, Any]]:
        # Only the fresh, prechecked unit from this immutable launch request.
        # Stopping it does not select processes by port, command name or GPU use.
        result = systemctl(self.name, self.user, "stop")
        state = scope_state(self.name, self.user)
        return {"unit": self.name, "stop_returncode": result.returncode, "state": state}

    def request_stop(self, pid: int) -> None:
        value = systemctl(self.name, self.user, "kill", "--signal=SIGTERM", "--kill-whom=all")
        if value.returncode:
            # Only the original owned launcher; a missing/unknown unit will
            # still be checked before the guardian releases its lock.
            os.kill(pid, signal.SIGTERM)

    def close(self) -> None:
        pass


def open_scope(specification: Mapping[str, Any], policy: Policy, out: Path) -> Scope:
    """The guardian's resource scope: a job object, a fresh systemd unit or none."""
    if policy.platform == "windows":
        return JobScope(policy, out)
    unit: Optional[str] = specification["unit"]
    if unit is None:
        return Unscoped()
    return SystemdScope(unit, "--user" in specification["scope"])


def run_guardian(args: argparse.Namespace, specification: dict[str, Any], policy: Policy) -> int:
    out = Path(specification["directory"])
    receipt = out / "ownership.json"
    connection = watch(args.controller_fd)
    lock_fd = adopt(args.lock_fd)
    environment = dict(os.environ, CHELASERVER_RUN_DIR=str(out), CHELASERVER_WRAPPER_RECEIPT=str(receipt))
    prefix: list[str] = specification["scope"]
    command = [
        *prefix,
        sys.executable,
        "-I",
        "-m",
        "chelaserver.platform.worker",
        "--worker",
        "--spec",
        args.spec,
    ]
    confirmed = False

    def interrupted() -> bool:
        try:
            message = connection.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return False
        return message == b"" or bool(message)

    def cleanup(path: Path) -> bool:
        nonlocal confirmed
        record = scope.stop()
        if record is None:
            confirmed = cleanup_confirmed(path)
            return confirmed
        save(out / "scope-cleanup.json", record)
        if record["state"]["gone"]:
            value = (
                json.loads(path.read_text(encoding="utf-8"))
                if path.exists()
                else {"status": "failed", "server": {}, "evidence": []}
            )
            value["server"].update(owned_processes_gone=True, resource_scope_gone=True)
            save(path, value)
            confirmed = True
            return True
        return False

    scope = open_scope(specification, policy, out)
    try:
        return guard_worker(
            command,
            environment,
            lock_fd,
            policy.runtime_seconds,
            effects=Effects(),
            cleanup_confirmed=cleanup,
            lease_unit=scope.unit,
            interrupted=interrupted,
            request_stop=scope.request_stop,
            native=scope.native,
        )
    finally:
        # Keep the inherited original fd even when receipt I/O itself fails.
        # A guardian may be killed only after independently proving cleanup.
        if not confirmed:
            while True:
                try:
                    if cleanup(receipt):
                        break
                except BaseException:
                    pass
                time.sleep(1)
        connection.close()
        os.close(lock_fd)
        scope.close()


def run_worker(args: argparse.Namespace, specification: dict[str, Any], policy: Policy) -> int:
    out = Path(specification["directory"])
    receipt = out / "ownership.json"
    lease = Lease(args.socket, expected_identity=(args.lock_dev, args.lock_ino))
    assert lease.fd is not None
    runtime = Resources(policy)
    child: Optional[Process] = None
    signals: list[int] = []
    handlers = {
        number: signal.signal(number, lambda n, _f: signals.append(n)) for number in STOP_SIGNALS
    }
    failure: Optional[str] = None
    stop_reason: Optional[str] = None
    stop_at: Optional[str] = None
    stop_file_mtime: Optional[str] = None
    clean = False
    try:
        server_environment = dict(os.environ)
        overrides = json.loads(server_environment.pop("CHELASERVER_INTERNAL_SERVER_ENV"))
        if not isinstance(overrides, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in overrides.items()
        ):
            raise ValueError("invalid private server environment transport")
        server_environment.update(overrides)
        for name in ("CHELASERVER_RUN_DIR", "CHELASERVER_WRAPPER_RECEIPT"):
            server_environment.pop(name, None)
        runtime_stop_path = Path(policy.stop_path)
        run_stop_path = out / "STOP"
        if runtime_stop_path.exists():
            stop_reason = "runtime_stop_before_launch"
            stop_at = _utc_now()
            stop_file_mtime = _file_mtime_utc(runtime_stop_path)
            raise InterruptedError("STOP exists before native launch")
        if run_stop_path.exists():
            stop_reason = "run_stop_before_launch"
            stop_at = _utc_now()
            stop_file_mtime = _file_mtime_utc(run_stop_path)
            raise InterruptedError("STOP exists before native launch")
        save(out / "resources-before.json", runtime.prepare())
        with (out / "server.log").open("ab") as log:
            child = spawn_owned(
                specification["argv"],
                env=server_environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(lease.fd,),
            )
        save(out / "server-state.json", {"pid": child.pid, "returncode": None})
        started = time.monotonic()
        written: Optional[dict[str, Any]] = None
        while child.poll() is None:
            lease.check()
            if signals:
                stop_reason = f"signal:{signals[0]}"
                stop_at = _utc_now()
                break
            if runtime_stop_path.exists():
                stop_reason = "runtime_stop"
                stop_at = _utc_now()
                stop_file_mtime = _file_mtime_utc(runtime_stop_path)
                break
            if run_stop_path.exists():
                stop_reason = "run_stop"
                stop_at = _utc_now()
                stop_file_mtime = _file_mtime_utc(run_stop_path)
                break
            # Every sample checks the host's reserve; only the ones worth keeping are written.
            sample = dict(runtime.sample(child.pid), monotonic=time.monotonic())
            if keep_sample(sample, started, written):
                written = sample
                with (out / "memory-samples.jsonl").open(
                    "a", encoding="utf-8", newline="\n"
                ) as stream:
                    stream.write(json.dumps(sample) + "\n")
            time.sleep(0.5)
        if stop_reason is None:
            stop_at = _utc_now()
            if signals:
                stop_reason = f"signal:{signals[0]}"
            elif run_stop_path.exists():
                stop_reason = "run_stop"
                stop_file_mtime = _file_mtime_utc(run_stop_path)
            elif runtime_stop_path.exists():
                stop_reason = "runtime_stop_with_child_exit"
                stop_file_mtime = _file_mtime_utc(runtime_stop_path)
            else:
                stop_reason = f"child_exited:{child.returncode}"
        if child.poll() is not None and not signals and not run_stop_path.exists():
            if specification.get("command_mode") is not True:
                failure = "server exited before a requested stop"
            elif child.returncode != 0:
                failure = f"command exited {child.returncode}"
    except BaseException as error:
        if stop_reason is None:
            stop_reason = f"exception:{type(error).__name__}"
            stop_at = _utc_now()
        failure = f"{type(error).__name__}: {error}"
    finally:
        while True:
            try:
                cleanup = stop_owned(child, policy.cleanup_seconds) if child else None
                clean = cleanup is None or cleanup["group_gone"]
                if (
                    specification.get("command_mode") is True
                    and cleanup
                    and (cleanup["forced_kill"] or cleanup["orphaned_descendants"])
                ):
                    failure = failure or "command left descendants or required forced cleanup"
                if runtime.scope is not None and specification.get("unit") is not None:
                    # A server that escaped its process group remains inside this
                    # scope. Do not release the last lease while it is present.
                    # A container's cgroup also holds the processes that started the
                    # launch; there, as on Darwin, the server's group is the evidence.
                    clean = clean and scope_pids(runtime.scope) == {os.getpid()}
                if clean:
                    break
            except BaseException as error:
                failure = failure or f"cleanup: {type(error).__name__}: {error}"
            try:
                save(
                    out / "worker-quarantine.json",
                    {"pid": os.getpid(), "retaining_lock": True, "reason": failure},
                )
            except OSError:
                pass
            time.sleep(1)
        try:
            if runtime.baseline is not None:
                save(out / "resources-after.json", runtime.sample(None))
        except BaseException as error:
            failure = failure or f"final resource sample: {type(error).__name__}: {error}"
        save(
            out / "server-state.json",
            {"pid": child.pid if child else None, "returncode": child.returncode if child else 1},
        )
        save(
            receipt,
            {
                "status": "failed" if failure else "passed",
                "error": failure,
                "stop_reason": stop_reason,
                "stop_at": stop_at,
                "stop_file_mtime": stop_file_mtime,
                "worker_signals": list(signals),
                "server": {
                    "owned_processes_gone": clean,
                    # Without a scope of the launch's own there is none to remove.
                    "resource_scope_gone": policy.platform == "darwin"
                    or (policy.platform == "linux" and specification.get("unit") is None),
                },
                "evidence": [],
            },
        )
        lease.close()
        for number, previous in handlers.items():
            signal.signal(number, previous)
    return 1 if failure else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--guardian", action="store_true")
    mode.add_argument("--worker", action="store_true")
    parser.add_argument("--spec", required=True)
    for name in ("controller-fd", "lock-fd", "lock-dev", "lock-ino"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--socket")
    args = parser.parse_args()
    specification = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    policy = Policy.read(specification["policy"])
    return (
        run_guardian(args, specification, policy)
        if args.guardian
        else run_worker(args, specification, policy)
    )


if __name__ == "__main__":
    raise SystemExit(main())
