# SPDX-License-Identifier: Apache-2.0
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS cuda-13-0
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build git libssl-dev \
    && rm -rf /var/lib/apt/lists/*

FROM nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:cd530dd9b42a4866c2480b21cad7db0ff7b9c5b48c36455e7284328922963367 AS cuda-13-4
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build git libssl-dev \
    && rm -rf /var/lib/apt/lists/*

FROM rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054 AS rocm-7-2
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build git libssl-dev hipblas-dev rocblas-dev \
    && rm -rf /var/lib/apt/lists/*
