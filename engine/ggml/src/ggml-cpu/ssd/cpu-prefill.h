#pragma once

#include "cpu-sink.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ssd_cpu_prefill;

struct ssd_cpu_prefill_stats {
    struct ssd_cpu_sink_stats stream; // experts/read bytes count the distinct expert union
    uint64_t routed_slots;
    uint64_t expert_token_pairs;       // duplicate slots for one token are computed only once
    uint64_t max_group_tokens;
    uint64_t workspace_bytes;          // excludes the shared sink's ring
    uint64_t gpu_experts;              // distinct retained VRAM hits
    uint64_t gpu_routes;               // token/slot routes computed on GPU
    uint64_t gpu_transient_experts;    // leased RAM Q2 experts uploaded to scratch
    uint64_t gpu_transient_routes;
    uint64_t gpu_transient_upload_bytes;
    double gpu_transient_upload_us;
    uint64_t gpu_ssd_transient_candidates; // direct-read Q2 experts passing the SSD scheduler gate
    uint64_t gpu_ssd_transient_experts;    // staged SSD experts computed through scratch
    uint64_t gpu_ssd_transient_routes;
    uint64_t gpu_ssd_transient_upload_bytes;
    double gpu_ssd_transient_upload_us;
    double gpu_worker_us;              // resident + transient GPU worker wall
    uint64_t ram_experts;              // distinct read-only retained RAM hits
    uint64_t ram_routes;               // token/slot routes sourced from retained RAM
    uint64_t ram_bytes;
    uint64_t ssd_experts;              // distinct direct-read misses
    uint64_t ssd_routes;               // token/slot routes sourced from direct reads
    uint64_t ssd_bytes;
};

// Borrow the decode sink's I/O ring and calls (ssd_cpu_sink_call_open): a run
// computes on the participants of the sink's open call. The sink must outlive
// this context. Do not concurrently destroy either context while a run is active.
GGML_BACKEND_API struct ssd_cpu_prefill * ssd_cpu_prefill_create(
        struct ssd_cpu_sink * sink, char * error, size_t error_size);
GGML_BACKEND_API void ssd_cpu_prefill_destroy(struct ssd_cpu_prefill * prefill);

// Before a prompt pass of `ntokens` tokens, as its graph is reserved: the workspace a run of that pass can need on any
// routed layer of the sink (nslots routes a token, one expert taking every token, SWIGLU's u row and the post-expert
// norm's output where they are used), held at exactly that size: a larger one gives its rows back, and the growth is
// priced to the sink's host-memory ledger, which refuses what the envelope cannot hold. The pass's runs then take no
// host memory of their own. held_bytes, when not null, receives the workspace's bytes.
GGML_BACKEND_API bool ssd_cpu_prefill_reserve(
        struct ssd_cpu_prefill * prefill, int ntokens, int nslots, bool swiglu, bool post_exp_norm,
        uint64_t * held_bytes, char * error, size_t error_size);

// Release every workspace buffer held by `prefill` back to the OS immediately (for example between prefill_refit
// probes, after a refused graph reserve, or when leaving the prefill phase for decode). Safe on null or empty.
GGML_BACKEND_API void ssd_cpu_prefill_release(struct ssd_cpu_prefill * prefill);

// Token-major contiguous input/output [ntokens][latent] and routes
// [ntokens][nslots] of routed layer `layer`. Token count follows the configured ubatch; 0..16 route slots. Layer
// and activation requirements match ssd_cpu_sink_run_activation. Every distinct
// live expert is read once. Each token's routes are added in slot order from its
// first live slot's product, as the graph does, for every batch size; the route
// workspace (about ntokens * nslots * latent floats) is priced to the sink's
// host-memory ledger as it grows, and a run whose envelope cannot hold it fails
// before any read. Negative IDs are skipped. On failure discard output; no
// hidden mmap/GPU fallback is attempted and in-flight reads are drained.
GGML_BACKEND_API bool ssd_cpu_prefill_run_activation(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input,
        const int32_t * ids, const float * weights, int nslots, int ntokens,
        const struct ssd_cpu_sink_activation * activation, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size);

// Compatibility wrapper for Kimi-K3 SiTU callers.
GGML_BACKEND_API bool ssd_cpu_prefill_run(
        struct ssd_cpu_prefill * prefill, int32_t layer, const float * input,
        const int32_t * ids, const float * weights, int nslots, int ntokens,
        float situ_beta, float situ_linear_beta, float * output,
        struct ssd_cpu_prefill_stats * stats, char * error, size_t error_size);

#ifdef __cplusplus
}
#endif
