<!-- SPDX-License-Identifier: Apache-2.0 -->
# Documentation

[Back to project README](../README.md)

## Using Chela Server

- [Quick start](quickstart.md): build and launch on macOS or Linux.
- [Supported models](model-compatibility.md): downloads, SSD expert adapters, native GGUF families and multimodal input.
- [macOS package](macos-package.md): the prebuilt Apple Silicon package, how it is made and published.
- [Docker](docker.md): the Linux image for NVIDIA GPUs, and the options a container needs.
- [Apple Silicon deployment](mac-launcher.md): Metal build, cache and thread settings.
- [Configuration](configuration.md): the typed `chelaserver-settings 1` contract.
- [Deployment resources](engine-resources.md): engine descriptors for installations outside a checkout.
- [Machine profile](machine-profile.md): what `chela-server profile` measures, where it keeps the result, and its speed estimates.
- [Usage events](usage-events.md): each request the server records for its host: its route, its caller, its tokens and how it ended.
- [Server log lines the desktop app reads](server-log.md): the log lines the desktop app matches by their text, to change together with it.
- [DeepSeek-V4.1 Engram](deepseek-v41-engram.md): the Engram layouts of published GGUFs, and a table kept apart from the model (`--ple`).
- [Amazon Ergo conversion and validation](ergo.md)
- [Framework commands](../framework/README.md): `serve`, `cli` and `profile`, typed settings and the owned launch.
- [简体中文](README.zh-CN.md): the project README in Simplified Chinese.

## Design

- [How it works](architecture.md): expert sources, caches, batching, layering and the module map.
- [Native observations](architecture/native-observations.md): the routes, layer costs and prefill summaries a run's native events carry.
- [Runtime telemetry](telemetry.md): the versioned JSONL writer and reader.
- [Typed reader configuration](ssd-reader-configuration.md): reader settings, ownership and fixtures.
- Architecture decisions: [owned runtime](adr/0001-owned-runtime.md), [I/O boundaries](adr/0002-io-boundaries.md) (superseded by [one read ring per OS](adr/0005-one-read-ring.md)), [resource admission](adr/0003-resource-admission.md) and [configuration and evidence](adr/0004-configuration-and-evidence.md).

## Benchmarks and testing

- [Benchmark methodology](benchmark.md): hardware, definitions and archived run records.
- [Current 4K comparison data](benchmarks/current-comparison.json): rates and speedups matching the README.
- [Benchmark tools](../bench/README.md): measurement drivers and result contracts.
- [Test gates](testing.md): unit, device and Apple Silicon test coverage.

## Development

- [GPU prefill overhead](development/prefill-overhead.md): the placement cost model for batched GPU work.

