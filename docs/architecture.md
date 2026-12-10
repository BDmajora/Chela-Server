<!-- SPDX-License-Identifier: Apache-2.0 -->
# How it works

[Back to README](../README.md)

The model router chooses the experts needed by each token. Chela Server manages how those expert weights are indexed, read from SSD, cached and executed.

```mermaid
flowchart LR
    S[GGUF or matching expert pack on SSD] --> I[Expert source index]
    M[Model router] --> E[Selected experts]
    I --> R[RAM expert cache]
    E --> R
    R --> C[CPU expert compute]
    R --> G[CUDA or ROCm expert VRAM tier]
    R --> L[GPU lane: Vulkan or Metal]
    C --> O[Model output]
    G --> O
    L --> O
    D[Dense compute: Metal, CUDA, ROCm or Vulkan] --> O
```

## Expert sources and caching

Source indexes locate expert byte ranges in the model's GGUF files, a matching v1 expert pack, or an alias index of other files. The engine indexes GGUF files from their headers with ggml's own reader, without copying the payload. The framework reads no GGUF file: before a launch it asks the server for the model's facts (`chelaserver --ssd-model-facts MODEL`), which the engine builds by the steps of its load, the routed experts' layout among them, without reading a weight or starting a backend. Packs group expert slices by layer and expert with **4 KiB alignment**, preserving the existing quantized bytes. The v1 format has no checkpoint fingerprint, so keep each pack paired with its source checkpoint.

The runtime owns immutable source metadata, readers, host-budget accounting and telemetry for each context. Executors borrow those services. Linux, macOS and Windows run configured experts on the same CPU sink, which reads through the OS read ring (`io_uring` on Linux, IoRing on Windows, persistent reader threads with `F_NOCACHE` on macOS) into its RAM cache; with CUDA, or ROCm for an AMD GPU, the GPU cache tier joins it. A GPU backend without that tier, such as Metal, runs the dense layers, and the sink computes the routed experts on the CPU, but for a prompt's heavy experts on a GPU that shares host memory ([the GPU lane](#the-gpu-lane)). Device and source validation remains necessary for the selected configuration.

## The GPU lane

A GPU that shares host memory and has no CUDA tier takes the heavy experts of a prompt pass through the graph lane (`ggml/src/ggml-ssd/gpu/graph-lane.cpp`), on Vulkan and Metal alike. The lane is written over the ordinary ggml backend interface: it reads the weights in place from the read ring, runs up, gate, the activation and down as one graph over the experts whose reads have landed, and adds the rows into the pass's output. An expert with many tokens costs the GPU far less than the CPU: one matrix is read once for all its rows.

The sink's cost table chooses the experts, from the lines it measures while the pass runs, exactly as it does for the CUDA tier. The lane holds nothing across layers, so decode stays on the CPU, where one row per expert favours it, and the host budget is unchanged. A pass limited by the drive moves little: its compute is already hidden behind its reads.

The first successful graph containing a new weight-format pair, geometry, activation kind or exact expert row count stays out of the steady cost fit. Its execution time and expert/route counts remain in the request's measurements; later graphs of warmed shapes supply fit observations.

`vram.budget = 0` keeps every expert on the CPU. A pass whose working memory the host budget refuses stays on the CPU by itself. The lane supplies F32 input tensors to ggml, but quantized weight kernels may quantize the input and hidden activations internally for integer dot products. CPU and lane rows can differ with the backend's precision, and the plan depends on measured times, so a reply can differ between runs where the lane is in use.

## Expert prediction

Each context's sink keeps a request-level expert predictor (`ggml-ssd/place/expert-trace.h`, typed `trace.*` settings). It sees the routes of every prompt through grouped prefill and the selections of every decode token, and when a request's decode starts it predicts the rate at which each routed expert of each layer will be selected per token. Five sources are mixed:

| Source | What it predicts from | After |
| --- | --- | --- |
| prompt | the experts the request's own prefill routed: decode keeps to the domain of its prompt | DoMoE (IJCAI 2026), prefill-stage domain prediction |
| traced | the decodes of earlier requests whose prompts routed alike: expert activation matrices kept in a bounded collection, matched by mean per-layer cosine similarity, the least matched replaced first | MoE-Infinity (arXiv:2401.14361), request-level activation tracing |
| last | the previous request's decode: consecutive turns of one conversation | |
| profile | a decayed usage profile of every request, kept across runs in `trace.file` | moe-cache usage profiles (warm start) |
| uniform | every expert alike, so that no rate is zero | |

The mixture weights are fitted online to the selections decode makes (online EM for mixture weights); a source with no data for a layer drops out of that layer's mixture. With `trace.prior` the GPU tier starts the request's decode from the predicted rates, turned into the decayed selection counts they would have left (`vram_slot_table::set_prior`), instead of the previous request's heat. Its admissions and evictions then price the experts the request is expected to use as if it had already used them, under the same cost rule as before, and the request's own selections take over within a few half-lives. A prior changes which experts the tier holds, never a result. The RAM cache takes the same prediction for the experts above each layer's mean rate. A replay of a synthetic multi-domain request stream through the slot table (`test-ssd-vram-prior-replay`) is the model-free check of the mechanism; gains on a real model are device measurements.

Within a token, the next layer's router is known before the layer runs: its gate takes the current layer's output, and the sink reads ahead what the hint predicts. With `vram.lookahead` the highest-ranked of those experts also go from RAM to the GPU tier ahead of their selection, as far as the measured uploads fit in the measured time to the next layer (`vram_slot_table::reserve_lookahead`). The expert's count is weighed by how often that rank of the hint proves right, measured per rank, against what it would evict, so a poor hint evicts nothing.

`decode.drop_mass` is approximate, and off by default: it skips, per token and layer, the cold experts of least routing weight, within a budget of that weight, and scales the rest back to the original sum (MoE-Infinity's measured tolerance of low-mass experts, moe-cache's expert skip).

Grouped prefill moves to the GPU the experts whose computation saves the most CPU time, and its GPU lane runs them in Johnson's order for the two-stage flow shop of their copies and computations where the pipeline model ends sooner (ES-MoE's expert-level scheduling, PMLR 235). With one expert size every copy is equal and that is the order by routes in which they are chosen.

The tier's upload streams and compute stream already overlap: a deferred upload runs on its own stream and thread while the layer computes, and a layer's next prepare waits only for what it needs (DeepSpeed-FastGen's overlapped streams and ZeRO-Inference's host offload, in the tier's own form).

## Threads

CPU compute runs on one pool, ggml's threadpool, for dense and expert work alike. A sink node is an ordinary multi-threaded ggml op: every CPU-backend thread of the graph enters it, thread 0 opens a call for the node's thread count and runs the layer, and the other threads join the call as its compute participants until it closes. Each compute phase splits its rows over the participants, by atomic row chunks or explicit row weights; a decode phase uses all of them, or the first `cpu.decode_participants`. A call closes only once every thread of the node has joined it and ggml's barrier after the node waits for each one, so the launch sizes the decode pool to the fewest threads that stream the experts' weights at the best measured rate: past that, memory bandwidth adds nothing and each thread only adds a wait. Between decode tokens the sink also measures the busy time of the CPUs the process may run on that the graph's threads did not take (the GPU backend's threads, the reads, other processes): a decode graph then runs on the pool's threads less that many CPUs, rounded up, and the threads it leaves out wait without polling, since another thread taking a graph thread's CPU would hold that layer's barrier. Grouped prefill and the cache executor dispatch through the same phases. The participants take no lock: thread 0 publishes each phase in one atomic word, and the others poll it for up to 3 ms after a phase, then park on it through the OS's wait-on-address primitive, so one wake reaches all of them.

Placement is ggml's. `-t` and `-tb` set the decode and batch thread counts, `-C` and `-Cb` their CPU masks, and `--cpu-strict` and `--cpu-strict-batch` place thread i on the i-th CPU of its mask in increasing order; `--prio` and `--poll` set priority and polling. The sink keeps only its own I/O thread, its prefetch readers and, on unified memory, a watch thread, all placed by `cpu.io_cpus`.

Thread 0 launches a decode layer's work on the CUDA cache tier itself. The tier's worker and upload threads run on the process's CPUs other than thread 0's (all of them when none is left), set at the tier's first layer and again whenever thread 0's change.

## Batching

Prompt batching lets tokens share weight access. The launch strategy sets the native batch and micro-batch capacities. Each launch's settings stay fixed while it runs; the engine itself sizes its caches to the machine as it goes. A run's native events record placement and prefill; see [native observations](architecture/native-observations.md). The settings used in the recorded Mac benchmark runs are listed in [benchmark methodology](benchmark.md#engine-configurations).

## Modules

The runtime extends the llama.cpp snapshot bundled under `engine/`: commit `8884f83` in the history of `main`, which imports upstream llama.cpp `f42e29fdf1`. [NOTICE](../NOTICE) lists its attribution and the code ported from other sources. Chela Server does not move the snapshot to a newer llama.cpp as a whole. It ports each upstream change it needs on its own, and the commit that ports it names the upstream commit, so `git log --grep=<upstream commit>` finds it. `git diff 8884f83:<path> HEAD:engine/<path>` shows how a bundled file differs from the snapshot.

| Layer | Directory | Owns |
| --- | --- | --- |
| Core | `engine/ggml/src/ggml-ssd/store` | Immutable per-context source indexes (GGUF headers, packs, alias indexes) and the expert layout: each routed layer's format and every expert role's place, described once at load for every executor |
| Core | `engine/ggml/src/ggml-ssd/io` | One read ring per OS (io_uring through system calls, IoRing, reader threads), an instance per reader; portable pread |
| Core | `engine/ggml/src/ggml-ssd/host` | Process host arbiter, per-context leases, expert cache and page accounting |
| Core | `engine/ggml/src/ggml-ssd/place` | Shared placement cost evaluation, learning state and prefetch decisions |
| Core | `engine/ggml/src/ggml-ssd/stream` | The weights a context keeps in host memory or on the drive, streamed to its GPU for each graph: the device ring their copies land in, ahead of their use, and their counters |
| Core | `engine/ggml/src/ggml-ssd/settings`, `telemetry` | Immutable validated settings, source receipts and owned JSONL writers |
| Executors | `engine/ggml/src/ggml-cpu/ssd`, `engine/ggml/src/ggml-cuda/ssd` | CPU scheduling and compute; the VRAM tier, staging, events and format kernels, built into the CUDA backend and, from the same sources, the HIP backend for AMD GPUs |
| Runtime | `engine/src/ssd` | Context assembly, backend registry binding, model sources, model adaptation, graph admission and diagnostics; a model's facts from its headers alone (`--ssd-model-facts`), which the launch strategy reads; where a model without routed experts keeps its layers (the GPU's memory as far as it has room, else pinned host memory within the host budget, else the drive) |
| llama extensions | `engine/src/chelaserver` | KV state codecs and positional state serialization |
| Common | `engine/common/chelaserver` | CLI glue, model chat parsing, reasoning budgets |
| Server | `engine/tools/server/chelaserver` | Prompt cache, checkpoints and request lifecycle |
| Framework | `framework/src/chelaserver` | Standard-library Python package: GGUF and pack metadata preparation (`source/`), probes, plans, typed settings (`configuration/`) and owned launch (`launch/`) |

## Dependency direction

Core code depends only on ggml-base and platform facilities. A CPU executor never links CUDA; a CUDA executor never links CPU. The runtime obtains immutable, size-checked provider tables from the same build through the ordinary backend registries and supplies context-owned services. The scheduler calls a borrowed hook table, so ggml-base has no dependency on the core implementation. Kernels stay in their backend.

Model-specific SSD requirements are described in `engine/src/ssd/model-adapter.h`: expert layout and quantization relationships, and activation and normalization requirements, are validated before the shared MoE bridge creates an executor node. The context uses the same descriptor for its early support check. Executors consume validated operations rather than model identities; the ordinary shared MoE implementation remains in place.

`engine/ggml/src/ggml-ssd/place/runtime-policy.h` owns numeric learning state and placement and prefetch decisions. Executors supply workload, resource and measured cost inputs, execute the returned request and rank plans using their own caches, readers and workers, then publish feedback at fixed update points. Policy code holds no sink, device, file or worker handles. All executors share one placement evaluator, so they apply the same cost arithmetic and selection thresholds.

Run `python3 scripts/chelaserver/check-layering.py` to check these boundaries.

## Runtime ownership

The context owns sources, host registration, the telemetry writer, transport and diagnostics; executors borrow them. A precompute transaction restores touched and purged KV metadata without allocating, and it ends before compute submission. Stateful memory that cannot roll back a submitted failure clears the affected sequences for checkpoint restore or replay. Backend destruction quiesces transport before destroying CUDA streams. The writer and source descriptors close after all borrowers stop.

Allocation admission precedes allocation and first touch; committed allocations invalidate learning intervals when they are later freed or replaced. An admission that does not fit first has the context's expert caches give room back: the executor registers their reclaimer with the context's host client, so every allocation, including the CPU backend's work buffer, gets that room without asking for it. Linux uses finite cgroup constraints; macOS and Windows use the process envelope described in [configuration](configuration.md).

## Settings and deployment

Production configuration uses the typed `chelaserver-settings 1` format described in [configuration](configuration.md). Retired environment names are rejected by name without reporting their values. Only `CHELASERVER_DEBUG` and `CHELASERVER_TRACE_DIR` are observation channels, and trace or profile output requires an owned telemetry writer. The server's `CHELASERVER_USAGE_DIR` selects where it records [usage events](usage-events.md) for its host. Options inherited from llama.cpp keep their upstream behavior.

Deployment paths and capabilities are declared as explicit [engine resources](engine-resources.md), so the installed framework needs no source checkout. Native probes live in `engine/tools/chelaserver-probe` and run only when requested.

The DeepSeek and Muse benchmark configurations retain native expert routing. Throughput alone does not establish model quality; record numerical checks, exact settings and workload evidence alongside each experiment.
