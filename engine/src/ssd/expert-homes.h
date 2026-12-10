// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

// Elastic per-layer GPU residency for deferred routed-expert tensors.
//
// When a model loads with --defer-experts, its routed expert tensors stay in plain host
// buffers (ordinary mmap under mmap) so the SSD executor can stream them on demand.
// llama_expert_homes records each routed layer's preferred native GPU buffer type (validated
// for GGML_OP_MUL_MAT_ID / GGML_OP_ADD_ID on that layer's GPU) and its backing file spans.
//
// While GPU memory (and host DRAM on unified-memory GPUs) has room, a context can hold a
// contiguous prefix of eligible routed layers (0 .. K-1) directly in per-layer native GPU
// device buffers loaded around the OS page cache. Any held layer runs native inline
// ggml_mul_mat_id on the GPU with zero CPU-sink graph splits; when KV cache growth or a
// large prompt compute buffer needs memory, tail layers (K-1, K-2, ...) are freed back to
// their host mappings immediately and seamlessly fall back to the SSD CPU sink, then can be
// re-promoted once memory frees up again.
class llama_expert_homes {
public:
    llama_expert_homes() = default;
    ~llama_expert_homes();
    llama_expert_homes(const llama_expert_homes &) = delete;
    llama_expert_homes & operator=(const llama_expert_homes &) = delete;

    // Record one deferred routed-expert tensor belonging to layer `il`.
    // `preferred_buft` is the native GPU buffer type the loader would have picked without
    // --defer-experts (nullptr or a host buffer type marks layer `il` ineligible for GPU homing).
    // `file_idx` / `file_offs` identify its backing GGUF span when available (UINT32_MAX = none).
    void add_tensor(
        int il,
        ggml_backend_buffer_type_t preferred_buft,
        ggml_tensor * tensor,
        uint32_t file_idx = UINT32_MAX,
        size_t file_offs = 0);

    // Backing GGUF file paths indexed by `file_idx` (for zero-page-cache direct I/O loading).
    void add_file(std::string path) { files_.push_back(std::move(path)); }
    const std::vector<std::string> & files() const { return files_; }

    // Drop file pages behind mapped host bytes once copied to device memory.
    void set_drop_pages(std::function<void(const void *, size_t)> drop) { drop_pages_ = std::move(drop); }

    // Finalize layer eligibility, device byte sizes, and contiguous holding order.
    void finish();

    bool empty() const { return total_layers_ == 0; }
    bool has_eligible() const { return !order_.empty(); }
    size_t total_layers() const { return total_layers_; }
    size_t eligible_layers() const { return order_.size(); }
    size_t held_layers() const { return n_held_; }
    bool all_held() const { return total_layers_ > 0 && n_held_ == total_layers_; }

    // Fast O(1) query used during graph construction.
    bool is_held(int il) const {
        return il >= 0 && size_t(il) < layers_.size() && layers_[size_t(il)].copy != nullptr;
    }

    size_t total_bytes() const { return total_bytes_; }
    size_t total_bytes_on(ggml_backend_dev_t dev) const;
    size_t held_bytes() const;
    size_t held_bytes_on(ggml_backend_dev_t dev) const;
    size_t held_unified_bytes() const;
    size_t unheld_bytes_on(ggml_backend_dev_t dev) const;
    size_t unheld_unified_bytes() const;
    size_t largest_layer_bytes() const { return largest_layer_bytes_; }

    // Counts and unheld bytes restricted to routed layers with index il < max_layer
    // (e.g. target model layers excluding appended MTP draft layers).
    size_t total_layers_before(int max_layer) const;
    size_t eligible_layers_before(int max_layer) const;
    size_t held_layers_before(int max_layer) const;
    size_t unheld_bytes_before_on(int max_layer, ggml_backend_dev_t dev) const;

    size_t next_bytes() const;
    ggml_backend_dev_t next_device() const;
    size_t order_layer_bytes(size_t order_idx) const;
    ggml_backend_dev_t order_layer_dev(size_t order_idx) const;
    int order_layer_id(size_t order_idx) const;
    std::vector<ggml_backend_dev_t> devices() const { return devices_; }

    // Monotonic counter incremented whenever the set of held layers changes.
    uint64_t generation() const { return generation_; }

    // Compute how many additional layers from the prefix can fit within `dev_budget` (per GPU)
    // and `total_budget` (aggregate across all GPUs), capped at `max_layers` total held layers.
    // Returns the planned layer count `target_held` (>= n_held_) and writes the planned unified
    // device bytes into `planned_unified_bytes` if non-null.
    size_t plan_hold(
        const std::map<ggml_backend_dev_t, size_t> & dev_budget,
        size_t total_budget,
        size_t max_layers,
        size_t * planned_unified_bytes = nullptr) const;

    // Hold layers up to `target_held` (clamped to order_.size()). Allocates one native GPU
    // buffer per layer and populates payloads via parallel direct I/O around the OS page cache
    // (falling back to host_data copy when direct I/O or file paths are unavailable).
    // Returns the newly held device bytes. Caller must have synchronized all GPU work first.
    size_t hold_to(size_t target_held);

    // Give back held layers, last held first, until at least `bytes` of matching device memory
    // have been freed (matching `dev` if non-null, and matching unified-memory GPUs only when
    // `unified_only` is true). Eviction always peels from the tail of the held prefix so the
    // remaining held layers stay a contiguous GPU prefix with zero interior splits.
    // Returns the total device bytes freed. Caller must have synchronized all GPU work first.
    size_t give_back(ggml_backend_dev_t dev, size_t bytes, bool unified_only = false);

private:
    struct matrix {
        ggml_tensor * tensor = nullptr;
        ggml_backend_buffer_t host_buffer = nullptr;
        void * host_data = nullptr;
        ggml_backend_buffer_type_t preferred_buft = nullptr;
        uint32_t file_idx = UINT32_MAX;
        size_t file_offs = 0;
    };

    struct layer {
        int il = -1;
        bool present = false;
        bool eligible = true;
        ggml_backend_dev_t dev = nullptr;
        ggml_backend_buffer_type_t buft = nullptr;
        bool unified = false;
        std::vector<matrix> matrices;
        size_t device_bytes = 0;
        ggml_backend_buffer_t copy = nullptr;
    };

    std::vector<layer> layers_;     // indexed by il
    std::vector<size_t> order_;     // eligible layer indices in ascending il order
    std::vector<ggml_backend_dev_t> devices_;
    size_t total_layers_ = 0;
    size_t total_bytes_ = 0;
    size_t largest_layer_bytes_ = 0;
    size_t n_held_ = 0;             // held prefix length into order_
    uint64_t generation_ = 0;
    std::function<void(const void *, size_t)> drop_pages_;
    std::vector<std::string> files_;

    void restore_layer_to_host(layer & l) noexcept;
};
