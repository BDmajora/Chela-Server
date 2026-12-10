"""Resource checks consume synthetic native files/command replies, never this host."""

from __future__ import annotations

import os
import socket
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_engine_runtime import policy

from chelaserver.engine import owned
from chelaserver.launch.live import Command, LiveArtifacts, NativeHost
from chelaserver.launch.resources import cmake_gpu_backends
from chelaserver.launch.types import Fact, LaunchInput
from chelaserver.platform import resources

if sys.platform != "win32":
    import resource

posix = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX resource envelopes: cgroup v2, rlimits, Darwin counters"
)


def linux_files(monkeypatch, budget):
    files = {
        "/proc/self/cgroup": "0::/fixture.scope\n",
        "/proc/123/cgroup": "0::/fixture.scope\n",
        "/proc/123/limits": "Max locked memory 4096 8192 bytes\n",
        "/proc/meminfo": "MemTotal: 2000000 kB\nMemAvailable: 1000000 kB\n",
    }
    for path, maximum in (("/sys/fs/cgroup", "max"), ("/sys/fs/cgroup/fixture.scope", str(budget))):
        for name, value in {
            "memory.max": maximum,
            "memory.swap.max": "0",
            "memory.current": "100",
            "memory.peak": "200",
            "memory.events": "oom 0\noom_kill 0\n",
        }.items():
            files[path + "/" + name] = value
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: files[str(self)])
    monkeypatch.setattr(Path, "exists", lambda self: str(self) in files)
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(resources.resource, "getrlimit", lambda _: (4096, 8192))
    return files


@posix
def test_linux_actual_budget_memlock_and_oom(tmp_path, monkeypatch):
    p = replace(policy(tmp_path, "linux"), minimum_memlock_bytes=4096)
    files = linux_files(monkeypatch, p.memory_budget_bytes)
    runtime = resources.Resources(p)
    first = runtime.prepare()
    assert first["memlock"] == {"soft": 4096, "hard": 8192, "minimum_bytes": 4096}
    assert runtime.sample(123)["available_bytes"] == 1000000 * 1024
    files["/sys/fs/cgroup/fixture.scope/memory.events"] = "oom 1\noom_kill 0\n"
    with pytest.raises(RuntimeError, match="OOM counters changed"):
        runtime.sample(123)


@posix
@pytest.mark.parametrize(
    "file,value,error",
    [
        ("/sys/fs/cgroup/memory.max", "1024", "ancestor memory"),
        ("/sys/fs/cgroup/fixture.scope/memory.max", "max", "ancestor memory"),
        ("/sys/fs/cgroup/fixture.scope/memory.events", "low 0", "OOM counters unavailable"),
        ("/proc/123/cgroup", "0::/foreign.scope\n", "escaped"),
        ("/proc/123/limits", "Max locked memory 0 8192 bytes\n", "memlock inheritance"),
        ("/proc/meminfo", "MemAvailable: 1 kB\n", "below reserve"),
    ],
)
def test_linux_negative_envelope(tmp_path, monkeypatch, file, value, error):
    p = policy(tmp_path, "linux")
    files = linux_files(monkeypatch, p.memory_budget_bytes)
    runtime = resources.Resources(p)
    runtime.prepare()
    files[file] = value
    with pytest.raises(RuntimeError, match=error):
        runtime.sample(123)


@posix
def test_linux_container_cgroup_is_the_envelope(tmp_path, monkeypatch):
    # In a container's cgroup namespace the process sits at the root, which carries its limits.
    p = policy(tmp_path, "linux")
    files = {
        "/proc/self/cgroup": "0::/\n",
        "/proc/123/cgroup": "0::/\n",
        "/proc/123/limits": "Max locked memory 4096 8192 bytes\n",
        "/proc/meminfo": "MemTotal: 2000000 kB\nMemAvailable: 1000000 kB\n",
        "/sys/fs/cgroup/memory.max": str(p.memory_budget_bytes),
        "/sys/fs/cgroup/memory.swap.max": "0",
        "/sys/fs/cgroup/memory.current": "100",
        "/sys/fs/cgroup/memory.peak": "200",
        "/sys/fs/cgroup/memory.events": "oom 0\noom_kill 0\n",
    }
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: files[str(self)])
    monkeypatch.setattr(Path, "exists", lambda self: str(self) in files)
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(resources.resource, "getrlimit", lambda _: (4096, 8192))
    runtime = resources.Resources(p)
    assert runtime.prepare()["scope"] == "/sys/fs/cgroup"
    assert runtime.sample(123)["available_bytes"] == 1000000 * 1024
    files["/sys/fs/cgroup/memory.swap.max"] = "max"
    with pytest.raises(RuntimeError, match="zero-swap"):
        runtime.sample(123)


@pytest.mark.parametrize(
    "group,expected",
    [
        ("0::/\n", ("17179869184", "0")),  # a container's own cgroup namespace
        ("0::/system.slice/docker-1.scope\n", ("1024", "")),  # the host's; swap not accounted
        ("12:memory:/docker/1\n", ("", "")),  # cgroup v1
    ],
)
def test_scope_memory_reads_the_cgroup_the_process_runs_in(group, expected):
    files = {
        "/proc/self/cgroup": group,
        "/sys/fs/cgroup/memory.max": "17179869184\n",
        "/sys/fs/cgroup/memory.swap.max": "0\n",
        "/sys/fs/cgroup/system.slice/docker-1.scope/memory.max": "1024\n",
    }

    def read(path):
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    assert resources.scope_memory(read) == expected


@posix
@pytest.mark.parametrize(
    "soft,minimum,accepted", [(0, 4096, False), (4096, 4096, True), (None, 1 << 40, True)]
)
def test_memlock_finite_unlimited_insufficient(tmp_path, monkeypatch, soft, minimum, accepted):
    soft = resource.RLIM_INFINITY if soft is None else soft
    p = replace(policy(tmp_path, "linux"), minimum_memlock_bytes=minimum)
    linux_files(monkeypatch, p.memory_budget_bytes)
    monkeypatch.setattr(resources.resource, "getrlimit", lambda _: (soft, resource.RLIM_INFINITY))
    runtime = resources.Resources(p)
    if accepted:
        assert runtime.prepare()["memlock"]["soft"] == soft
    else:
        with pytest.raises(ValueError, match="RLIMIT_MEMLOCK"):
            runtime.prepare()


@posix
def test_darwin_explicit_soft_budget_and_growth(tmp_path, monkeypatch):
    p = replace(policy(tmp_path), memory_budget_bytes=1 << 20, host_reserve_bytes=0)
    replies = {
        "vm_stat": (
            "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
            "Pages free: 10.\nPages inactive: 20.\nPages occupied by compressor: 2.\n"
        ),
        "sysctl": "total = 0.00M used = 0.00M free = 0.00M",
        "ps": "32\n",
    }
    monkeypatch.setattr(resources, "command", lambda argv: replies[argv[0]])
    monkeypatch.setattr(resources.sys, "platform", "darwin")
    monkeypatch.setattr(resources.resource, "getrlimit", lambda _: (0, 0))
    runtime = resources.Resources(p)
    first = runtime.prepare()
    assert "soft" in first["enforcement"] and "no hard" in first["enforcement"]
    assert runtime.sample(123)["rss_bytes"] == 32 * 1024
    replies["ps"] = "2048"
    with pytest.raises(RuntimeError, match="RSS"):
        runtime.sample(123)
    replies["ps"] = "32"
    replies["sysctl"] = "used = 1.00M"
    with pytest.raises(RuntimeError, match="swap growth"):
        runtime.sample(123)
    replies["sysctl"] = "used = 0.00M"
    replies["vm_stat"] = replies["vm_stat"].replace("compressor: 2", "compressor: 3")
    with pytest.raises(RuntimeError, match="compressor growth"):
        runtime.sample(123)


def test_exact_listener_pid_is_required(tmp_path, monkeypatch):
    runtime = resources.Resources(policy(tmp_path))
    monkeypatch.setattr(resources, "command", lambda _: "p999\0n127.0.0.1:8080\0")
    with pytest.raises(RuntimeError, match="exact server PID"):
        runtime.confirm_listener(123, "127.0.0.1", 8080)
    monkeypatch.setattr(resources, "command", lambda _: "p123\0n127.0.0.1:8080\0")
    runtime.confirm_listener(123, "127.0.0.1", 8080)


@pytest.mark.parametrize("host,name", [("0.0.0.0", "*:8080"), ("127.0.0.2", "127.0.0.2:8080")])
def test_listener_is_confirmed_at_the_address_the_server_binds(tmp_path, monkeypatch, host, name):
    runtime = resources.Resources(policy(tmp_path))
    # lsof -F0pn output, with the file descriptor field it also prints.
    monkeypatch.setattr(resources, "command", lambda _: f"p123\0\nf3\0n{name}\0")
    runtime.confirm_listener(123, host, 8080)
    with pytest.raises(RuntimeError, match="exact server PID"):
        runtime.confirm_listener(123, "127.0.0.1", 8080)


@pytest.mark.skipif(sys.platform != "linux", reason="reads this process's /proc/net/tcp")
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_linux_listener_is_found_in_proc_net_tcp(tmp_path, host):
    runtime = resources.Resources(policy(tmp_path, "linux"))
    with socket.socket() as listener:
        listener.bind((host, 0))
        listener.listen()
        port = listener.getsockname()[1]
        runtime.confirm_listener(os.getpid(), host, port)
        other = "0.0.0.0" if host == "127.0.0.1" else "127.0.0.1"
        with pytest.raises(RuntimeError, match="exact server PID"):
            runtime.confirm_listener(os.getpid(), other, port)


@pytest.mark.parametrize(
    "argv,host",
    [
        (["server", "--port", "8080"], "127.0.0.1"),
        (["server", "--host", "0.0.0.0", "--port", "8080"], "0.0.0.0"),
        (["server", "--host", "127.0.0.1", "--host", "127.0.0.2"], "127.0.0.2"),
    ],
)
def test_owner_takes_the_listening_host_from_the_server_argv(argv, host):
    assert owned.listening_host(argv) == host


class Host:
    def __init__(self):
        self.events, self.replies = [], {}

    def command(self, args):
        self.events.append(tuple(args))
        return self.replies[args[0]]

    def which(self, name):
        self.events.append(("which", name))
        return True

    def exists(self, path):
        self.events.append(("exists", path))
        return path == "/fixture"

    def readable(self, path):
        self.events.append(("readable", path))
        return False

    def text(self, path):
        self.events.append(("text", path))
        return "MemTotal: 4000 kB\nMemAvailable: 2000 kB\n"

    def uid(self):
        self.events.append(("uid",))
        return 501

    def suffix(self):
        self.events.append(("suffix",))
        return "fixture"

    def system(self):
        self.events.append(("system",))
        return "Darwin"

    def machine(self):
        self.events.append(("machine",))
        return "arm64"

    def disk_free(self, path):
        self.events.append(("disk", path))
        return 1024


@pytest.mark.skipif(
    sys.platform == "win32", reason="the Linux launcher's facts: /proc, nproc, stat -f"
)
def test_host_is_lazy_and_short_circuits_original_facts():
    host = Host()
    adapter = LiveArtifacts(LaunchInput("/fixture/repo", ()), host=host)
    assert host.events == []
    assert adapter(Fact("memory_kib")).value == (4000, 2000)
    host.replies["nproc"] = Command(0, "8\n")
    assert adapter(Fact("default_threads")).value == "8"
    host.replies["stat"] = Command(0, "ext2/ext3\n")
    assert adapter(Fact("filesystem", ("/fixture/missing/cache",))).value == "ext2/ext3"
    assert host.events[-1] == ("stat", "-f", "-c", "%T", "/fixture")


def test_gpu_failed_or_na_and_checked_command_error():
    host = Host()
    host.replies["nvidia-smi"] = Command(1, "invalid")
    adapter = LiveArtifacts(LaunchInput("/fixture", ()), host=host)
    assert adapter(Fact("gpu_memory")).value == ""
    host.replies["nvidia-smi"] = Command(0, "N/A\n999\n")
    assert adapter(Fact("gpu_memory")).value == "N/A"
    host.replies["nvidia-smi"] = Command(1, "", "failure")
    with pytest.raises(RuntimeError, match="host command failed"):
        adapter(Fact("gpu_processes"))


def test_a_builds_gpu_backends_are_read_from_its_cmake_cache():
    cache = "GGML_CUDA:BOOL=ON\nGGML_METAL:BOOL=OFF\n// comment\nGGML_VULKAN:BOOL=TRUE\n"
    assert cmake_gpu_backends(cache) == ("CUDA", "Vulkan")
    metal = "GGML_METAL:BOOL=ON\nGGML_CUDA_SSD_VRAM_TIER:BOOL=ON\n"
    assert cmake_gpu_backends(metal) == ("Metal",)
    # ggml's HIP backend runs AMD GPUs on ROCm, with the tier built from the CUDA sources.
    hip = "GGML_HIP:BOOL=ON\nGGML_CUDA:BOOL=OFF\nGGML_CUDA_SSD_VRAM_TIER:BOOL=ON\n"
    assert cmake_gpu_backends(hip) == ("ROCm",)
    assert cmake_gpu_backends("") == ()


def test_the_engine_gpu_backends_fact_reads_the_servers_build(tmp_path):
    build = tmp_path / "build-linux-cuda"
    (build / "bin").mkdir(parents=True)
    binary = str(build / "bin" / "chelaserver")
    adapter = LiveArtifacts(LaunchInput(str(tmp_path), ()), host=NativeHost())
    # A server outside a CMake build: its backends are unknown.
    assert adapter(Fact("engine_gpu_backends", (binary,))).value is None
    # A UTF-8 cache, whatever this host's locale: it names the build's paths.
    cache = (
        "CMAKE_HOME_DIRECTORY:INTERNAL=/home/测/Kovač\nGGML_CUDA:BOOL=ON\nGGML_VULKAN:BOOL=OFF\n"
    )
    (build / "CMakeCache.txt").write_bytes(cache.encode())
    assert adapter(Fact("engine_gpu_backends", (binary,))).value == ["CUDA"]
