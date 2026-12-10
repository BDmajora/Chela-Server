"""Explicit deployment resources; paths are relative to the descriptor, never cwd."""

from __future__ import annotations

import json
import ntpath
import os
import posixpath
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from chelaserver.configuration.settings import PLATFORMS, host_platform

# A checkout's build directories, searched in this order: the presets first,
# then the conventional ad hoc ones.
BUILDS = {
    "linux": ("build-linux-cuda", "build-linux-rocm", "build-linux-cpu", "build"),
    "darwin": ("build-macos-metal", "build-mac", "build"),
    "windows": ("build-windows-llvm", "build-x64-windows-llvm-release", "build"),
}
# The machine probes by the name a resource descriptor's probes map gives them.
PROBES = {"ssd": "chelaserver-ssdprobe", "cpu": "chelaserver-cpuprobe", "memory": "chelaserver-memprobe"}
# The GPU backends an engine can be built with, by the name the machine identity
# gives a GPU's backend, and the CMake option that builds each: ROCm is ggml's HIP
# backend, which names its devices ROCm0, ROCm1 and so on.
GPU_BACKENDS = {
    "CUDA": "GGML_CUDA",
    "ROCm": "GGML_HIP",
    "Metal": "GGML_METAL",
    "Vulkan": "GGML_VULKAN",
}


def cmake_gpu_backends(cache: str) -> tuple[str, ...]:
    """The GPU backends a build has, read from the text of its CMakeCache.txt."""
    values = {}
    for line in cache.splitlines():
        name, _, value = line.partition("=")
        values[name.partition(":")[0].strip()] = value.strip().upper()
    return tuple(
        backend
        for backend, option in GPU_BACKENDS.items()
        if values.get(option) in ("ON", "TRUE", "YES", "Y", "1")
    )


def data_directory(
    environ: Mapping[str, str] = os.environ,
    home: Optional[Path] = None,
    platform: Optional[str] = None,
) -> Path:
    """Where the installer keeps the releases, the models and the launch state."""
    named = environ.get("CHELASERVER_HOME")
    if named:
        return Path(named)
    home = home or Path.home()
    if (platform or host_platform()) == "windows":
        local = environ.get("LOCALAPPDATA")
        return (Path(local) if local else home / "AppData" / "Local") / "chelaserver"
    return home / ".local/share/chelaserver"


def cache_directory(
    environ: Mapping[str, str] = os.environ,
    home: Optional[Path] = None,
    platform: Optional[str] = None,
) -> Path:
    """Where this user's chelaserver caches live: the prompt caches and the expert indexes."""
    home = home or Path.home()
    name = platform or host_platform()
    if name == "darwin":
        root = home / "Library" / "Caches"
    elif name == "windows":
        local = environ.get("LOCALAPPDATA")
        root = Path(local) if local else home / "AppData" / "Local"
    else:
        cache = environ.get("XDG_CACHE_HOME")
        root = Path(cache) if cache else home / ".cache"
    return root / "chelaserver"


def installed_resources(
    environ: Mapping[str, str] = os.environ, home: Optional[Path] = None
) -> Path:
    """The installed engine's descriptor: the wrapper's variable, else the current release's."""
    named = environ.get("CHELASERVER_RESOURCES")
    return Path(named) if named else data_directory(environ, home) / "current/engine-resources.json"


@dataclass(frozen=True)
class EngineResources:
    binary: str
    templates: tuple[tuple[str, str], ...]
    probes: tuple[tuple[str, str], ...] = ()
    platform: Optional[str] = None
    revision: str = "unknown"
    # The GPU backends the engine was built with; None in a descriptor written before they
    # were recorded.
    gpu_backends: Optional[tuple[str, ...]] = None
    # The build the engine was made from: the branch's commit count, the commit's day and the
    # branch; None in a descriptor written before they were recorded, or from a source archive.
    build: Optional[int] = None
    date: Optional[str] = None
    branch: Optional[str] = None

    def template(self, profile: str) -> str:
        try:
            return dict(self.templates)[profile]
        except KeyError as error:
            raise ValueError("engine resources have no template for " + profile) from error


def read_resources(path: Path) -> EngineResources:
    path = path.resolve(strict=True)
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "chelaserver-engine 1":
        raise ValueError("expected chelaserver-engine 1 resource descriptor")
    if set(data) - {
        "schema",
        "binary",
        "templates",
        "probes",
        "capabilities",
        "revision",
        "version",
        "tag",
        "build",
        "date",
        "branch",
    }:
        raise ValueError("unknown engine resource field")
    capabilities = data.get("capabilities")
    if not isinstance(capabilities, dict) or capabilities.get("settings") != "chelaserver-settings 1":
        raise ValueError("engine resources must declare chelaserver-settings 1")
    if capabilities.get("telemetry") != 1:
        raise ValueError("engine resources must declare telemetry version 1")
    platform = capabilities.get("platform")
    if platform is not None and platform not in PLATFORMS:
        raise ValueError("unsupported engine resource platform")
    revision = data.get("revision", "unknown")
    if not isinstance(revision, str) or not revision:
        raise ValueError("engine revision must be nonempty text")
    build = data.get("build")
    if build is not None and (not isinstance(build, int) or isinstance(build, bool) or build < 1):
        raise ValueError("engine build must be a positive integer")
    # The version and a release's tag are reported by chelaserver/version.py.
    for key in ("version", "tag", "date", "branch"):
        if data.get(key) is not None and (not isinstance(data[key], str) or not data[key]):
            raise ValueError("engine " + key + " must be nonempty text")
    backends = capabilities.get("gpu_backends")
    if backends is not None and (
        not isinstance(backends, list)
        or any(backend not in GPU_BACKENDS for backend in backends)
        or len(set(backends)) != len(backends)
    ):
        raise ValueError("engine gpu_backends must list distinct " + ", ".join(GPU_BACKENDS))
    vision_cache = capabilities.get("vision_prompt_cache")
    if vision_cache is not None and not isinstance(vision_cache, bool):
        raise ValueError("engine vision_prompt_cache must be a boolean")

    def filename(value: object) -> str:
        if not isinstance(value, str) or not value or "\0" in value:
            raise ValueError("engine resource paths must be nonempty strings")
        return str((path.parent / value).resolve())

    def paths(name: str, required: bool) -> tuple[tuple[str, str], ...]:
        values = data.get(name, {})
        if not isinstance(values, dict) or required and not values:
            raise ValueError(name + " must be a nonempty path map")
        if any(not isinstance(key, str) or not key for key in values):
            raise ValueError(name + " must have nonempty string keys")
        return tuple((key, filename(value)) for key, value in values.items())

    return EngineResources(
        filename(data.get("binary")),
        paths("templates", True),
        paths("probes", False),
        platform,
        revision,
        None if backends is None else tuple(backends),
        build,
        data.get("date"),
        data.get("branch"),
    )


def executable(platform: str, name: str) -> str:
    return name + ".exe" if platform == "windows" else name


def server_binary(
    platform: str,
    binary: Optional[str],
    resources: Optional[EngineResources],
    repo: str,
    is_file: Callable[[str], bool],
) -> Optional[str]:
    """The server executable: BINARY, else the descriptor's, else the first REPO build with one.

    Without one in any build, the first build's path is named, so the error
    names where it was expected. None when there is nowhere to look.
    """
    path = binary or (resources.binary if resources else None)
    if path or not repo:
        return path
    join = ntpath.join if platform == "windows" else posixpath.join
    server = executable(platform, "chelaserver")
    candidates = [join(repo, name, "bin", server) for name in BUILDS[platform]]
    return next((candidate for candidate in candidates if is_file(candidate)), candidates[0])


def probe_paths(
    platform: str,
    binary: Optional[str],
    resources: Optional[EngineResources],
    repo: str,
    is_file: Callable[[str], bool],
) -> dict[str, str]:
    """Each probe found: next to the server BINARY, else in the descriptor, else in a REPO build.

    The repo's builds are searched in the order the server is. A probe found
    nowhere is left out.
    """
    join = ntpath.join if platform == "windows" else posixpath.join
    dirname = ntpath.dirname if platform == "windows" else posixpath.dirname
    named = dict(resources.probes) if resources else {}
    found = {}
    for name, program in PROBES.items():
        filename = executable(platform, program)
        candidates = [join(dirname(binary), filename)] if binary else []
        candidates += [named[name]] if name in named else []
        if repo:
            candidates += [join(repo, build, "bin", filename) for build in BUILDS[platform]]
        path = next((candidate for candidate in candidates if is_file(candidate)), None)
        if path is not None:
            found[name] = path
    return found
