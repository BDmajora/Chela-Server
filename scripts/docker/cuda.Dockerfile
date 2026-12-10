# SPDX-License-Identifier: Apache-2.0
# Chela Server for Linux with NVIDIA GPUs, on x86-64 or arm64: the engine and its probes, built for the
# GPU architectures CUDA 12.9 compiles and for a CPU baseline rather than the build machine's CPU,
# and the framework on the image's Python. How to run it: docs/docker.md.
#
#   docker build -f scripts/docker/cuda.Dockerfile -t chelaserver:cuda .
#
# The engine's build number is the branch's commit count, so the context is a clone with its
# history (not --depth).

# NVIDIA's CUDA images, from Docker Hub; nvcr.io/nvidia/cuda holds the same.
ARG CUDA_IMAGE=docker.io/nvidia/cuda
ARG CUDA_VERSION=12.9.1
ARG UBUNTU_VERSION=24.04

FROM ${CUDA_IMAGE}:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build

# Empty: the engine's own list, every architecture the toolkit builds
# (engine/ggml/src/ggml-cuda/CMakeLists.txt). A semicolon list builds only those.
ARG CUDA_ARCHITECTURES=
# The CPU code's baseline on arm64: Armv9-A with Int8 matrix multiply and BF16, which Grace, GB10
# and Thor have. On x86-64 the engine's baseline without GGML_NATIVE is AVX2, as the Windows
# package's.
ARG ARM_ARCH=armv9-a+i8mm+bf16
# The release tag the image is built for, which the engine descriptor checks against its version.
ARG CHELASERVER_RELEASE_TAG=

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

# The build machine has no GPU driver: the CUDA libraries link against the toolkit's stub, which
# ships as libcuda.so under the name libcuda.so.1 they load.
RUN mkdir /tmp/driver && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/driver/libcuda.so.1

# Each binary finds its libraries beside it ($ORIGIN), not in the build directory, and the server is
# built without OpenSSL, since the framework downloads models.
RUN set -eu; \
    gpu=; [ -z "$CUDA_ARCHITECTURES" ] || gpu="-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES"; \
    cpu=; [ "$(uname -m)" != aarch64 ] || cpu="-DGGML_CPU_ARM_ARCH=$ARM_ARCH"; \
    cmake --preset linux-cuda -G Ninja -B /build -DGGML_NATIVE=OFF $gpu $cpu \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/tmp/driver; \
    cmake --build /build --target chelaserver chelaserver-cpuprobe chelaserver-ssdprobe chelaserver-memprobe

# /opt/chelaserver: the engine, its descriptor and the framework (scripts/docker/package.sh). The
# descriptor's check runs the server once, on the driver stub.
RUN LD_LIBRARY_PATH=/tmp/driver sh scripts/docker/package.sh /build /opt/chelaserver

FROM ${CUDA_IMAGE}:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

# python3 for the framework, ss for the launch's port check, and tini to pass docker stop's signal
# on to the launch, which then stops the server it owns.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 iproute2 tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/chelaserver /opt/chelaserver

# One volume keeps what launches keep: downloaded models and the download cache, the machine
# profile, runs and prompt caches. The profile is measured on the first launch and reused after it.
# Nothing is written to the home directory, so the container may run as any user.
ENV CHELASERVER_HOME=/var/lib/chelaserver \
    XDG_STATE_HOME=/var/lib/chelaserver/state \
    XDG_CACHE_HOME=/var/lib/chelaserver/cache \
    HF_HOME=/var/lib/chelaserver/huggingface \
    CHELASERVER_RESOURCES=/opt/chelaserver/engine-resources.json \
    PATH=/opt/chelaserver/venv/bin:$PATH
VOLUME /var/lib/chelaserver
EXPOSE 8080

ENTRYPOINT ["/usr/bin/tini", "--", "chela-server"]
CMD ["--help"]
