"""Owned-entry fault tests using file locks and substituted process/socket ports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from test_engine_runtime import policy, resolution

from chelaserver.engine import owned
from chelaserver.platform import worker
from chelaserver.platform.run_directory import reserve

if sys.platform != "win32":
    import fcntl

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX owned entry: the flock device lock, systemd scopes and process groups",
)


class Connection:
    def __init__(self, fd=123):
        self.fd, self.closed = fd, False

    def fileno(self):
        return self.fd

    def setblocking(self, value):
        pass

    def recv(self, *args):
        return b""

    def close(self):
        self.closed = True


class Guardian:
    def __init__(self):
        self.returncode, self.timeout = None, False

    def poll(self):
        return self.returncode

    def wait(self, *, timeout):
        if self.timeout:
            raise subprocess.TimeoutExpired("fixture guardian", timeout)
        self.returncode = 0
        return 0


def launch_mock(tmp_path, monkeypatch):
    claim = reserve(str(tmp_path / "run"))
    p, guardian, calls = policy(tmp_path), Guardian(), []
    ends = Connection(101), Connection(102)
    monkeypatch.setattr(owned.socket, "socketpair", lambda: ends)

    def spawn(argv, **kwargs):
        calls.append((argv, kwargs))
        return guardian

    monkeypatch.setattr(owned.subprocess, "Popen", spawn)
    value = owned.OwnedProcess(
        resolution(environment=(("GGML_TEST", "private-value"),)),
        str(claim.directory),
        p,
        reservation=claim,
    )
    return value, guardian, calls, ends


def test_owned_metadata_after_lock_and_stable_module(tmp_path, monkeypatch):
    value, guardian, calls, ends = launch_mock(tmp_path, monkeypatch)
    try:
        args, kw = calls[0]
        assert args[1:4] == ["-I", "-m", "chelaserver.platform.worker"]
        assert kw["pass_fds"] == (102, value._lock)
        assert "GGML_TEST" not in kw["env"]
        assert "private-value" not in (value.directory / "runtime.json").read_text()
        assert ends[1].closed and not ends[0].closed
        other = os.open(value.policy.lock_path, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(other)
        (value.directory / "ownership.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "server": {"owned_processes_gone": True, "resource_scope_gone": True},
                }
            )
        )
        value.stop()
        assert ends[0].closed and value._lock is None
        other = os.open(value.policy.lock_path, os.O_RDWR)
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(other)
    finally:
        if value._lock is not None:
            os.close(value._lock)


def test_busy_device_never_writes_runtime_or_owner_log(tmp_path):
    claim = reserve(str(tmp_path / "run"))
    p = policy(tmp_path)
    fd = os.open(p.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = {x.name: x.read_bytes() for x in claim.directory.iterdir()}
        with pytest.raises(BlockingIOError):
            owned.OwnedProcess(resolution(), str(claim.directory), p, reservation=claim)
        assert before == {x.name: x.read_bytes() for x in claim.directory.iterdir()}
    finally:
        os.close(fd)


def test_unknown_cleanup_retains_lock_and_does_not_kill_guardian(tmp_path, monkeypatch):
    value, guardian, _, ends = launch_mock(tmp_path, monkeypatch)
    guardian.timeout = True
    try:
        with pytest.raises(RuntimeError, match="retains the device lock"):
            value.stop()
        assert value._lock is not None and not ends[0].closed
        assert (value.directory / "STOP").exists()
    finally:
        os.close(value._lock)


def test_failed_but_confirmed_cleanup_releases_then_reports_failure(tmp_path, monkeypatch):
    value, _, _, ends = launch_mock(tmp_path, monkeypatch)
    (value.directory / "ownership.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
            }
        )
    )
    with pytest.raises(RuntimeError, match="execution failed"):
        value.stop()
    assert value._lock is None and ends[0].closed


def test_failure_reports_the_end_of_the_server_log(tmp_path, monkeypatch):
    value, _, _, _ = launch_mock(tmp_path, monkeypatch)
    (value.directory / "ownership.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "error": "server exited before a requested stop",
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
            }
        )
    )
    cause = "failed to initialize the context: layer 0: this quantization is not supported yet"
    (value.directory / "server.log").write_text(
        "".join(f"early line {n}\n" for n in range(50)) + cause + "\n" + "cleanup\n" * 5
    )
    with pytest.raises(RuntimeError) as failure:
        value.stop()
    message = str(failure.value)
    assert "server exited before a requested stop" in message
    assert cause in message
    assert "early line 0" not in message
    assert len(message.splitlines()) == 1 + 1 + owned.SERVER_LOG_TAIL_LINES


def test_failure_without_a_server_log_still_reports_the_reason(tmp_path, monkeypatch):
    value, _, _, _ = launch_mock(tmp_path, monkeypatch)
    (value.directory / "ownership.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "error": "RuntimeError: before the server started",
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
            }
        )
    )
    with pytest.raises(RuntimeError) as failure:
        value.stop()
    assert "before the server started" in str(failure.value)
    assert "server.log" not in str(failure.value)


def test_guardian_entry_literal_under_main_and_disconnect_port(tmp_path, monkeypatch):
    p = policy(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    connection, captured = Connection(), {}
    monkeypatch.setattr(worker, "__name__", "__main__")
    monkeypatch.setattr(worker.socket, "socket", lambda **_: connection)
    monkeypatch.setattr(worker.os, "close", lambda fd: captured.update(closed=fd))

    def guard(argv, environment, lock, deadline, **kwargs):
        captured.update(argv=argv, lock=lock, deadline=deadline)
        assert kwargs["interrupted"]() is True
        worker.save(
            out / "ownership.json",
            {"server": {"owned_processes_gone": True, "resource_scope_gone": True}},
        )
        assert kwargs["cleanup_confirmed"](out / "ownership.json")
        return 0

    monkeypatch.setattr(worker, "guard_worker", guard)
    args = argparse.Namespace(controller_fd=6, lock_fd=7, spec=str(out / "runtime.json"))
    assert worker.run_guardian(args, {"directory": str(out), "scope": [], "unit": None}, p) == 0
    assert captured["argv"][1:4] == ["-I", "-m", "chelaserver.platform.worker"]
    assert captured["closed"] == 7 and connection.closed


@pytest.mark.parametrize(
    "reason", ["stop", "resource", "disconnect", "exited", "spawn", "environment"]
)
def test_worker_cleanup_receipt_precedes_lease_release(tmp_path, monkeypatch, reason):
    p = policy(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    events = []

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            events.append("lease")

        def check(self):
            if reason == "disconnect":
                raise InterruptedError("controller lost")

        def close(self):
            assert worker.cleanup_confirmed(out / "ownership.json")
            events.append("release")

    class Resources:
        baseline, scope = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            if reason == "resource":
                raise RuntimeError("below reserve")
            self.baseline = {}
            return {}

        def sample(self, pid):
            if pid is not None:
                (out / "STOP").touch()
                return {"soft": True}
            return {"after": True}

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: 0 if reason == "exited" else child.returncode

    def spawn(*a, **kw):
        events.append("spawn")
        assert kw["pass_fds"] == (88,)
        assert kw["env"]["GGML_TEST"] == "yes"
        assert "CHELASERVER_INTERNAL_SERVER_ENV" not in kw["env"]
        if reason == "spawn":
            raise OSError("spawn failed")
        return child

    def stop(c, seconds):
        events.append("clean")
        c.returncode = -15
        return {"group_gone": True}

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker.subprocess, "Popen", spawn)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    monkeypatch.setenv(
        "CHELASERVER_INTERNAL_SERVER_ENV", "[]" if reason == "environment" else '{"GGML_TEST":"yes"}'
    )
    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    result = worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    assert result == (0 if reason == "stop" else 1)
    assert events[-1] == "release"
    if reason not in ("resource", "spawn", "environment"):
        assert events.index("clean") < events.index("release")
    receipt = json.loads((out / "ownership.json").read_text())
    assert receipt["server"] == {"owned_processes_gone": True, "resource_scope_gone": True}


def test_worker_stop_before_spawn_proves_empty_without_signalling(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP").touch()
    events = []

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def close(self):
            events.append("release")

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

    # A pre-spawn STOP proves there was no child: no group signalling is allowed.
    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "stop_owned", lambda *_: pytest.fail("no owned child"))
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setenv("CHELASERVER_INTERNAL_SERVER_ENV", "{}")
    assert (
        worker.run_worker(
            argparse.Namespace(socket="x", lock_dev=1, lock_ino=2),
            {"directory": str(out), "argv": ["unused"]},
            policy(tmp_path),
        )
        == 1
    )
    assert events == ["release"]


def test_guardian_nonzero_is_failure_even_if_cleanup_and_worker_receipt_pass(tmp_path, monkeypatch):
    value, guardian, _, _ = launch_mock(tmp_path, monkeypatch)
    guardian.wait = lambda **_: 7
    (value.directory / "ownership.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
            }
        )
    )
    with pytest.raises(RuntimeError, match="execution failed"):
        value.stop()
    assert value._lock is None


def test_worker_waits_for_group_proof_before_releasing(tmp_path, monkeypatch):
    out = tmp_path / "run"
    out.mkdir()
    events = []

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def close(self):
            events.append("release")

    class Resources:
        scope, baseline = None, None

        def __init__(self, _):
            pass

        def prepare(self):
            return {}

    child = SimpleNamespace(pid=123, returncode=1, poll=lambda: 1)

    def stop(*_):
        events.append("check-group")
        return {"group_gone": events.count("check-group") == 2}

    def sleep(_):
        assert "release" not in events
        assert json.loads((out / "worker-quarantine.json").read_text())["retaining_lock"] is True

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker.time, "sleep", sleep)
    monkeypatch.setenv("CHELASERVER_INTERNAL_SERVER_ENV", "{}")
    assert (
        worker.run_worker(
            argparse.Namespace(socket="x", lock_dev=1, lock_ino=2),
            {"directory": str(out), "argv": ["fixture"]},
            policy(tmp_path),
        )
        == 1
    )
    assert events == ["check-group", "check-group", "release"]


def test_preexisting_linux_unit_never_stopped_or_spawned(tmp_path, monkeypatch):
    connection = Connection()
    monkeypatch.setattr(worker.socket, "socket", lambda **_: connection)
    monkeypatch.setattr(worker, "scope_state", lambda *_: {"fields": {"LoadState": "loaded"}})
    monkeypatch.setattr(
        worker, "systemctl", lambda *_: pytest.fail("foreign unit must not be stopped")
    )
    monkeypatch.setattr(worker, "guard_worker", lambda *_a, **_k: pytest.fail("no spawn"))
    with pytest.raises(RuntimeError, match="already present or unknown"):
        worker.run_guardian(
            argparse.Namespace(controller_fd=6, lock_fd=7, spec="fixture"),
            {
                "directory": str(tmp_path),
                "scope": ["systemd-run", "--scope"],
                "unit": "already-present.scope",
            },
            policy(tmp_path, "linux"),
        )


def test_command_owner_borrows_the_same_batch_lock(tmp_path, monkeypatch):
    claim = reserve(str(tmp_path / "run"))
    p = policy(tmp_path)
    fd = os.open(p.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(owned.socket, "socketpair", lambda: (Connection(101), Connection(102)))
    monkeypatch.setattr(owned.subprocess, "Popen", lambda *a, **kw: Guardian())
    value = owned.OwnedProcess(
        resolution(),
        str(claim.directory),
        p,
        reservation=claim,
        inherited_lock_fd=fd,
        command_mode=True,
    )
    try:
        assert json.loads((claim.directory / "runtime.json").read_text())["command_mode"] is True
        (claim.directory / "ownership.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "server": {"owned_processes_gone": True, "resource_scope_gone": True},
                }
            )
        )
        value.stop()
        with open(p.lock_path, "r+") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    "returncode,orphan,force,expected",
    [(0, False, False, 0), (7, False, False, 1), (0, True, False, 1), (0, False, True, 1)],
)
def test_command_mode_checks_natural_exit_and_descendants(
    tmp_path, monkeypatch, returncode, orphan, force, expected
):
    out = tmp_path / "run"
    out.mkdir()

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def close(self):
            pass

    class Resources:
        baseline, scope = None, None

        def __init__(self, *_):
            pass

        def prepare(self):
            return {}

    child = SimpleNamespace(pid=123, returncode=returncode, poll=lambda: returncode)
    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(
        worker,
        "stop_owned",
        lambda *a: {"group_gone": True, "forced_kill": force, "orphaned_descendants": orphan},
    )
    monkeypatch.setenv("CHELASERVER_INTERNAL_SERVER_ENV", "{}")
    result = worker.run_worker(
        argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2),
        {"directory": str(out), "argv": ["fixture"], "command_mode": True},
        policy(tmp_path),
    )
    assert result == expected


@pytest.mark.parametrize("unit", [None, "chelaserver-x.scope"])
def test_a_container_worker_proves_cleanup_by_the_server_group(tmp_path, monkeypatch, unit):
    # A container's cgroup also holds the processes that started the launch: its first process,
    # the controller, the guardian. Only a scope of the launch's own must be left to the worker.
    out = tmp_path / "run"
    out.mkdir()

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    class Resources:
        baseline, scope = None, tmp_path / "cgroup"

        def __init__(self, *_):
            pass

        def prepare(self):
            return {}

        def sample(self, pid):
            return {}

    child = SimpleNamespace(pid=123, returncode=0, poll=lambda: 0)
    sleeps = []

    def sleep(_):
        sleeps.append(1)
        if len(sleeps) > 3:
            raise KeyboardInterrupt("worker kept the lock")

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **kw: child)
    monkeypatch.setattr(
        worker,
        "stop_owned",
        lambda *a: {"group_gone": True, "forced_kill": False, "orphaned_descendants": False},
    )
    monkeypatch.setattr(worker, "scope_pids", lambda _: {1, 7, os.getpid()})
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker.time, "sleep", sleep)
    monkeypatch.setenv("CHELASERVER_INTERNAL_SERVER_ENV", "{}")
    arguments = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    specification = {"directory": str(out), "argv": ["fixture"], "command_mode": True, "unit": unit}
    if unit is not None:
        with pytest.raises(KeyboardInterrupt, match="kept the lock"):
            worker.run_worker(arguments, specification, policy(tmp_path, "linux"))
        return
    assert worker.run_worker(arguments, specification, policy(tmp_path, "linux")) == 0
    receipt = json.loads((out / "ownership.json").read_text())
    assert receipt["server"] == {"owned_processes_gone": True, "resource_scope_gone": True}


def test_inherited_batch_fd_must_match_existing_lock_inode(tmp_path):
    claim = reserve(str(tmp_path / "run"))
    p = policy(tmp_path)
    with open(p.lock_path, "w"), open(tmp_path / "wrong", "w+") as wrong:
        with pytest.raises(ValueError, match="inode"):
            owned.OwnedProcess(
                resolution(),
                str(claim.directory),
                p,
                reservation=claim,
                inherited_lock_fd=wrong.fileno(),
                command_mode=True,
            )
    assert not (claim.directory / "runtime.json").exists()


@pytest.mark.parametrize(
    ("trigger", "expected_reason", "expect_mtime"),
    [
        ("run_stop", "run_stop", True),
        ("runtime_stop", "runtime_stop", True),
        ("signal", "signal:15", False),
        ("child_exit", "child_exited:0", False),
    ],
)
def test_worker_records_stop_reason_in_ownership_receipt(
    tmp_path, monkeypatch, trigger, expected_reason, expect_mtime
):
    from pathlib import Path

    out = tmp_path / "run"
    out.mkdir()
    p = policy(tmp_path, "linux")
    registered = {}

    class Lease:
        fd = 88

        def __init__(self, *a, **kw):
            pass

        def check(self):
            pass

        def close(self):
            pass

    class Resources:
        scope = None
        baseline = {}

        def __init__(self, _policy):
            pass

        def prepare(self):
            return {}

        def sample(self, pid):
            if pid is not None:
                if trigger == "run_stop":
                    (out / "STOP").touch()
                elif trigger == "runtime_stop":
                    Path(p.stop_path).touch()
                elif trigger == "signal":
                    registered[15](15, None)
            return {}

    child = SimpleNamespace(pid=321, returncode=0 if trigger == "child_exit" else None)
    child.poll = lambda: child.returncode

    def stop(c, _seconds):
        if c.returncode is None:
            c.returncode = 0
        return {"group_gone": True}

    monkeypatch.setattr(worker, "Lease", Lease)
    monkeypatch.setattr(worker, "Resources", Resources)
    monkeypatch.setattr(worker, "spawn_owned", lambda *a, **kw: child)
    monkeypatch.setattr(worker, "stop_owned", stop)
    monkeypatch.setattr(worker.signal, "signal", lambda num, fn: registered.setdefault(num, fn))
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    monkeypatch.setenv("CHELASERVER_INTERNAL_SERVER_ENV", "{}")
    args = argparse.Namespace(socket="unused", lock_dev=1, lock_ino=2)
    worker.run_worker(args, {"directory": str(out), "argv": ["/fixture/server"]}, p)
    receipt = json.loads((out / "ownership.json").read_text(encoding="utf-8"))
    assert receipt["stop_reason"] == expected_reason
    assert isinstance(receipt["stop_at"], str) and receipt["stop_at"].endswith("Z")
    assert (receipt["stop_file_mtime"] is not None) is expect_mtime
    assert receipt["worker_signals"] == ([15] if trigger == "signal" else [])


def test_controller_exit_trace_records_pre_touch_stop_state_and_archive(tmp_path):
    from pathlib import Path

    from chelaserver.engine.core import NativeEffects
    from chelaserver.platform.run_directory import RESERVED

    assert "controller-exit.jsonl" in RESERVED
    out = tmp_path / "run"
    out.mkdir()
    (out / "owner.log").write_text("", encoding="utf-8")
    (out / "server.log").write_text("hello server\n", encoding="utf-8")
    (out / "server-state.json").write_text('{"pid":10,"returncode":0}', encoding="utf-8")
    (out / "ownership.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "error": None,
                "stop_reason": "runtime_stop",
                "server": {"owned_processes_gone": True, "resource_scope_gone": True},
                "evidence": [],
            }
        ),
        encoding="utf-8",
    )
    p = policy(tmp_path, "linux")
    Path(p.stop_path).touch()
    handle = object.__new__(owned.OwnedProcess)
    handle.directory = out
    handle.policy = p
    handle.guardian = SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0)
    handle.connection = None
    handle._lock = None

    handle.stop()
    NativeEffects("127.0.0.1").archive(str(out))

    events = [
        json.loads(line)
        for line in (out / "controller-exit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [item["event"] for item in events] == [
        "owner_stop_begin",
        "guardian_wait_done",
        "owner_stop_done",
        "archive_done",
    ]
    assert events[0]["run_stop_exists"] is False
    assert events[0]["runtime_stop_exists"] is True
    assert events[0]["runtime_stop_mtime"] is not None
    assert events[2]["stop_reason"] == "runtime_stop"
    assert events[3]["gz_bytes"] > 0


def test_run_native_records_controller_finally_and_stop_done(tmp_path, monkeypatch):
    from pathlib import Path

    from chelaserver.engine import command as engine_command

    out = tmp_path / "run"
    out.mkdir()
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(policy(tmp_path, "linux").__dict__), encoding="utf-8")

    class FakeEngine:
        ok = True

        def alive(self):
            return False

        def stop(self):
            pass

    class FakeRuntime:
        def __init__(self, *a, **kw):
            pass

        def engine(self, *a, **kw):
            return FakeEngine()

    monkeypatch.setattr(engine_command, "Runtime", FakeRuntime)
    monkeypatch.setattr(engine_command, "NativeHost", lambda: None)
    monkeypatch.setattr(engine_command, "MachineSource", lambda *a, **kw: None)
    monkeypatch.setattr(engine_command, "specification", lambda *a, **kw: None)
    monkeypatch.setattr(engine_command, "io_uring_refusal", lambda: None)
    monkeypatch.setattr(engine_command.signal, "signal", lambda *a: None)

    args = argparse.Namespace(
        result=None,
        host_facts=None,
        runtime_policy=policy_file,
        output_dir=Path(out),
        port=8080,
        platform="linux",
        machine=None,
        reprofile=False,
    )
    inputs = SimpleNamespace(mode="server", extra=[])
    assert engine_command.run_native(args, inputs) == 0
    events = [
        json.loads(line)
        for line in (out / "controller-exit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(item["event"], item.get("exit_code")) for item in events] == [
        ("controller_finally", 0),
        ("controller_stop_done", 0),
    ]
    assert events[0]["trigger"] == "alive_ended"
