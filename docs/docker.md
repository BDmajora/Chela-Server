<!-- SPDX-License-Identifier: Apache-2.0 -->
# Docker

[Back to the quick start](quickstart.md)

A release includes a Docker image for Linux machines with NVIDIA GPUs, on x86-64 and arm64 (DGX
Spark and other Grace machines), in place of a source build:

```sh
docker pull ghcr.io/wici-ai/inferssd:cuda
```

`cuda` is the latest release; `<version>-cuda` is a release's own, such as `261129.400-cuda`. Each
is one tag for both architectures, and Docker pulls the one for the machine.

## Requirements

- Linux with cgroup v2, the default on current distributions, and Docker Engine. Docker Desktop on
  macOS or Windows runs containers in a virtual machine, which has no Metal and reads the model
  through file sharing: use the [macOS](macos-package.md) or [Windows](windows-package.md) package
  there.
- An NVIDIA driver for CUDA 12.9.1, 575.57.08 or later, and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- The model on a local drive, which the engine reads with direct I/O: a local file system (ext4,
  XFS, Btrfs), not a network file system.

## Run it

```sh
docker run --rm -it --gpus all \
  --memory 100g --memory-swap 100g \
  --security-opt seccomp=unconfined \
  -v /nvme/chelaserver:/var/lib/chelaserver \
  -p 8080:8080 \
  ghcr.io/wici-ai/inferssd:cuda \
  serve --host 0.0.0.0 -hf mrfakename/DeepSeek-V4.1-Flash-1017-GGUF
```

The server is then at `http://localhost:8080/v1`. Each option is needed:

- `--gpus all` gives the container the GPUs, through the NVIDIA Container Toolkit.
- `--memory` and `--memory-swap` of one size. A launch runs its server within a hard memory limit
  and with no swap: on a Linux host, in a systemd scope of its own; in a container, the container's
  own limit is that scope. The engine sizes its caches to the limit, so give the container the
  memory it may use, say the machine's memory less what the host and its other work need. Without
  a limit, or with swap allowed (`--memory` alone allows as much swap again), the launch refuses to
  start and says so.
- `--security-opt seccomp=unconfined`. The engine reads the model through io_uring, and Docker 25
  and later block io_uring in their default seccomp profile. The launch checks this first.
- `-v DIR:/var/lib/chelaserver` keeps what a launch keeps between containers: the models `-hf`
  downloads, the [machine profile](machine-profile.md), each run's logs and the prompt caches. The
  first launch measures the machine, which takes a few minutes; later launches reuse the profile.
  Put the directory on the fast drive: the drive the model is on is the one the engine reads
  experts from.
- `-p 8080:8080` with `--host 0.0.0.0`. The server listens on every interface inside the
  container, and Docker publishes the port; `-p 127.0.0.1:8080:8080` keeps it to this machine.

A model already on disk needs only its directory mounted, read-only if you like:

```sh
docker run --rm -it --gpus all --memory 100g --memory-swap 100g \
  --security-opt seccomp=unconfined \
  -v /nvme/chelaserver:/var/lib/chelaserver -v /nvme/models:/models:ro -p 8080:8080 \
  ghcr.io/wici-ai/inferssd:cuda \
  serve --host 0.0.0.0 -m /models/DeepSeek-V4.1-Flash-1017-Q8_0-00001-of-00010.gguf
```

Every other `serve` option works as on a host: `docker run ... ghcr.io/wici-ai/inferssd:cuda serve --help`
lists them. `docker stop` stops the server, and the launch waits for it to end before it exits.

To give the container only some CPUs, use `--cpuset-cpus`: the launch sizes its thread pools to
the CPUs it may run on. `--cpus` sets a time quota instead, which it cannot see, so its threads
would contend for less time than they expect.

## What the image holds

The engine is built for the GPU architectures CUDA 12.9 compiles, with code for compute capability
8.6 (RTX 30), 8.9 (RTX 40, L4, L40), 12.0 (RTX 50) and 12.1 (GB10) and PTX that other GPUs from
compute capability 5.0 compile when the image first runs on them. Its CPU code is built for a
baseline rather than for one machine: AVX2 on x86-64, as the Windows package, and Armv9-A with Int8
matrix multiply and BF16 on arm64. The framework runs on the image's Python, with Hugging Face
downloads.

## Build it yourself

From a clone with its history (the engine's build number is the commit count):

```sh
docker build -f scripts/docker/cuda.Dockerfile -t chelaserver:cuda .
```

`--build-arg CUDA_ARCHITECTURES="86-real"` builds code for the listed architectures only, which
takes a fraction of the time; `--build-arg ARM_ARCH=...` sets the arm64 CPU baseline; and
`--build-arg CUDA_IMAGE=nvcr.io/nvidia/cuda` takes NVIDIA's CUDA images from NVIDIA's registry
rather than Docker Hub. The Docker
workflow (`.github/workflows/docker.yml`) builds and pushes the image of each release.
