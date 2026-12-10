#pragma once

#include "llama.h"
#include "llama-io.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <functional>
#include <stdexcept>
#include <string>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

// The saved state is valid, but the live cache cannot currently admit it.
struct llama_state_capacity_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Shared memory budgets and live accounting across all growable KV caches of one context
// (e.g. attention + indexer caches in hybrid-idx models, or base + SWA caches in iSWA models).
// Layers start resident on their home device and spill layer-by-layer only as needed:
//   discrete GPU VRAM (RESIDENT) -> growable Host RAM (HOST) -> private SSD file mapping (SSD)
//   unified memory / CPU (RESIDENT) -> private SSD file mapping (SSD)
struct llama_kv_spill_budget {
    std::string spill_directory;
    bool host_spill = false;
    ggml_backend_buffer_type_t host_buft = nullptr;
    // Optional fixed-size driver-owned pinned host buffer type override (tests only; nullptr in production).
    ggml_backend_buffer_type_t driver_host_buft = nullptr;
    // Optional query reporting remaining driver-pinned host segment bytes (`avail`, UINT64_MAX when
    // unbounded) and the reserve bytes to keep free (on Windows, WDDM kmt_non_local shared GPU memory).
    // Returns false when the OS budget cannot be read (callers fall back to unpinned growable host RAM).
    std::function<bool(uint64_t & avail, uint64_t & reserve)> driver_host_headroom;
    uint32_t resident_cells = 0;
    // Allow runtime VRAM F16 -> VRAM Q8_0 (+Hadamard) compression for eligible layers before spilling.
    // Requires FlashAttention (updated in llama_context::sched_reserve once auto_fa resolves).
    bool dynamic_q8 = true;

    // Available bytes for growable KV caches, net of fixed non-spillable state.
    size_t host_limit = 0;
    std::map<ggml_backend_dev_t, size_t> device_limit;
    // Optional proactive soft ceilings for uncompressed F16 KV residency when dynamic_q8 is enabled
    // and elastic weight/expert caches (VRAM expert tier, elastic expert/dense homes, or RAM expert cache)
    // compete for the same memory pool. Crossing the soft ceiling triggers in-place RESIDENT F16 -> Q8_0
    // compression (~47% KV savings, zero PCIe/SSD cost) while hard Host/SSD spill keeps host_limit/device_limit.
    // SIZE_MAX disables the separate soft ceiling (compress only at the hard limit).
    size_t host_q8_limit = SIZE_MAX;
    std::map<ggml_backend_dev_t, size_t> device_q8_limit;
    // Whether each GPU device shares host RAM (Apple Silicon, GB10, UMA).
    std::map<ggml_backend_dev_t, bool> device_shared;
    // Max single-layer K+V staging bytes per logical cell on each GPU device.
    std::map<ggml_backend_dev_t, size_t> stage_row_bytes;
    // Current logical cell count of the active growable caches sharing this budget.
    uint32_t active_cells = 0;

    // Live bytes currently committed in memory by all registered growable KV caches.
    size_t host_used = 0;
    std::map<ggml_backend_dev_t, size_t> device_used;
    // Count of layers currently spilled off their home device (HOST or SSD).
    std::map<ggml_backend_dev_t, uint32_t> device_spilled_layers;
    uint32_t total_spilled_layers = 0;

    // Transient flag set by a growing KV cache around commit() when that cache still has
    // compressible resident F16 layers on device, signaling commit/reclaimer paths to defer
    // evicting GPU-homed expert or dense weights until in-place F16 -> Q8_0 compression runs.
    bool defer_homes_evict = false;

    // Adaptive Tier-3 SSD KV OS page-cache residency flag (default false = strict Direct I/O).
    // Toggled only by the owning context's host-arbiter policy (while sched is synchronized)
    // when genuine spare host memory exists and no SSD weight/expert streaming competes.
    std::atomic<bool> ssd_page_cache_allowed{false};

    // Optional policy query invoked right before instantiating a new SSD KV backing so initial
    // spills start directly in cached mmap mode when host headroom already permits it.
    std::function<bool(uint64_t ssd_active_bytes)> should_enable_ssd_page_cache;

    // Called before rebinding any layer's backing storage.
    // spilled_delta is the net change in off-home spilled layers (+k on RESIDENT->HOST/SSD,
    // 0 on HOST<->SSD, -k on HOST/SSD->RESIDENT).
    std::function<void(int32_t spilled_delta)> synchronize;
};

// Proactive F16 -> Q8_0 soft ceiling for a KV memory pool of `hard_limit` bytes shared with
// elastic weight/expert caches having total demand `elastic_demand` and currently held bytes
// `elastic_held`. Reserves min(elastic_demand, 75% of hard_limit), or `elastic_held` when
// larger (e.g. tight full-fit homed expert/dense layers), so dynamic Q8_0 compresses KV in-place
// before uncompressed F16 KV cannibalizes hot experts. Returns SIZE_MAX when no elastic weights
// compete (exact hard-limit behavior). Monotonically non-increasing in demand and held bytes.
inline size_t llama_kv_soft_q8_limit(size_t hard_limit, size_t elastic_demand, size_t elastic_held) {
    if (hard_limit == SIZE_MAX || (elastic_demand == 0 && elastic_held == 0)) {
        return SIZE_MAX;
    }
    const size_t demand_protect = std::min(elastic_demand, (hard_limit / 4) * 3);
    const size_t protect        = std::min(hard_limit, std::max(demand_protect, elastic_held));
    return hard_limit - protect;
}

// Pure policy gate deciding whether Tier-3 SSD-backed KV layers may stay resident in the OS page
// cache (cached mmap) vs strict Direct I/O bypass with per-pass page eviction.
// Self-accounts against ssd::host::room surplus() with hysteresis so clean/dirty KV pages neither
// starve the host floor nor ping-pong between cached and direct modes.
struct llama_ssd_kv_page_cache_input {
    bool     currently_cached  = false;
    bool     is_discrete_host  = false;
    bool     weights_streaming = false; // MoE experts not all_held or dense streamed_bytes > 0
    bool     in_cooldown       = false;
    bool     room_fits         = false;
    uint64_t ssd_active_bytes  = 0;
    uint64_t surplus_bytes     = 0;
    uint64_t available_bytes   = 0;
    uint64_t floor_bytes       = 0;
    uint64_t reclaimable_file  = 0;
    uint64_t other_page_cache  = 0;     // e.g. ple_warmer warmed bytes sharing the arbiter slot
};

struct llama_ssd_kv_page_cache_decision {
    bool         allow  = false;
    const char * reason = "direct";
};

inline llama_ssd_kv_page_cache_decision llama_ssd_kv_eval_page_cache_policy(
        const llama_ssd_kv_page_cache_input & in) noexcept {
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return b > UINT64_MAX - a ? UINT64_MAX : a + b;
    };
    constexpr uint64_t k_exit_margin_min = 512ull << 20;
    constexpr uint64_t k_enter_hyst_min  = 256ull << 20;
    constexpr uint64_t k_enter_hyst_pad  = 128ull << 20;
    constexpr uint64_t k_min_avail_exit  = 768ull << 20;
    constexpr uint64_t k_min_avail_enter = 1024ull << 20;

    if (in.ssd_active_bytes == 0) {
        return { false, "empty" };
    }
    if (in.weights_streaming) {
        return { false, "weight_streaming" };
    }
    if (!in.room_fits) {
        return { false, "pressure" };
    }
    const uint64_t exit_margin = in.is_discrete_host
        ? k_exit_margin_min
        : std::max<uint64_t>(k_exit_margin_min, in.floor_bytes);

    if (in.currently_cached) {
        const uint64_t total_held = sat_add(in.ssd_active_bytes, in.other_page_cache);
        const uint64_t counted    = std::min(total_held, in.reclaimable_file);
        const uint64_t need_surp  = sat_add(counted, exit_margin);
        if (in.available_bytes < k_min_avail_exit || in.surplus_bytes < need_surp) {
            return { false, "pressure" };
        }
        return { true, "surplus" };
    }

    if (in.in_cooldown) {
        return { false, "cooldown" };
    }
    const uint64_t other_counted = std::min(in.other_page_cache, in.reclaimable_file);
    // Account for both the immediate dirty/working-set drop in available memory (1x ssd_active_bytes)
    // and the conservative post-enter reclaimable self-accounting check (up to 1x ssd_active_bytes),
    // preventing enter-then-immediate-exit oscillation on Windows Working Set / dirty file pages.
    const uint64_t enter_kv_band = std::max(
        sat_add(in.ssd_active_bytes, k_enter_hyst_min),
        sat_add(sat_add(in.ssd_active_bytes, in.ssd_active_bytes), k_enter_hyst_pad));
    const uint64_t need_surp  = sat_add(other_counted, sat_add(enter_kv_band, exit_margin));
    const uint64_t need_avail = sat_add(in.ssd_active_bytes, k_min_avail_enter);
    if (in.surplus_bytes >= need_surp && in.available_bytes >= need_avail) {
        return { true, "surplus" };
    }
    return { false, "headroom" };
}

// Inputs for refreshing llama_kv_spill_budget::host_limit at request boundaries.
struct llama_ssd_kv_host_limit_input {
    size_t   current_limit     = 0;
    size_t   initial_limit     = 0;
    size_t   host_used         = 0;
    uint64_t surplus_bytes     = 0;
    uint64_t available_bytes   = 0;
    uint64_t floor_bytes       = 0;
    uint64_t page_cache_held   = 0; // combined Step-0 page-cache holds (PLE + adaptive SSD KV)
    uint64_t reclaimable_file  = 0;
    bool     room_fits         = false;
    bool     is_discrete_host  = true;
    bool     weights_streaming = false;
    bool     in_cooldown       = false;
};

// Pure dynamic Tier-2 host-RAM KV limit evaluator.
// Expands host_limit above startup initial_limit only when host memory has abundant surplus
// (leaving a conservative non-reclaimable margin and refusing while weights stream from SSD
// or in post-reclaim cooldown), clamps previously expanded headroom back toward initial_limit
// as surplus narrows, and caps at host_used immediately when host memory no longer fits.
inline size_t llama_ssd_kv_eval_host_limit(const llama_ssd_kv_host_limit_input & in) noexcept {
    if (in.current_limit == SIZE_MAX) {
        return SIZE_MAX;
    }
    auto sat_add_sz = [](size_t a, uint64_t b) noexcept -> size_t {
        if (b >= uint64_t(SIZE_MAX - a)) {
            return SIZE_MAX - 1; // avoid colliding with the unlimited SIZE_MAX sentinel
        }
        return a + size_t(b);
    };

    constexpr uint64_t k_promote_margin_min = 1024ull << 20; // 1 GiB reserve for non-reclaimable pinned KV
    constexpr uint64_t k_shrink_margin_min  = 512ull << 20;  // 512 MiB reserve before clamping prior growth
    constexpr uint64_t k_min_avail_promote  = 2048ull << 20; // 2 GiB raw available floor for expansion
    constexpr uint64_t k_min_delta          = 32ull << 20;   // 32 MiB deadband against noisy churn

    if (!in.room_fits) {
        return std::min(in.current_limit, in.host_used);
    }
    const uint64_t counted_pc  = std::min(in.page_cache_held, in.reclaimable_file);
    const uint64_t net_surplus = in.surplus_bytes > counted_pc ? (in.surplus_bytes - counted_pc) : 0;
    if (in.available_bytes < k_shrink_margin_min || net_surplus == 0) {
        return std::min(in.current_limit, in.host_used);
    }

    const uint64_t promote_margin = in.is_discrete_host
        ? k_promote_margin_min
        : std::max<uint64_t>(k_promote_margin_min, in.floor_bytes);
    const uint64_t shrink_margin = in.is_discrete_host
        ? k_shrink_margin_min
        : std::max<uint64_t>(k_shrink_margin_min, in.floor_bytes);

    if (!in.weights_streaming && !in.in_cooldown &&
            in.available_bytes > k_min_avail_promote && net_surplus > promote_margin) {
        const uint64_t extra     = std::min(in.available_bytes - k_min_avail_promote, net_surplus - promote_margin);
        const size_t   candidate = sat_add_sz(in.host_used, extra);
        if (candidate > in.current_limit && (candidate - in.current_limit) >= k_min_delta) {
            return candidate;
        }
    }

    if (in.current_limit > in.initial_limit) {
        size_t ceiling = std::max(in.initial_limit, in.host_used);
        if (!in.weights_streaming && in.available_bytes > k_min_avail_promote && net_surplus > shrink_margin) {
            const uint64_t extra = std::min(in.available_bytes - k_shrink_margin_min, net_surplus - shrink_margin);
            ceiling = std::max(in.initial_limit, sat_add_sz(in.host_used, extra));
        }
        if (ceiling < in.current_limit &&
                ((in.current_limit - ceiling) >= k_min_delta || ceiling == in.initial_limit)) {
            return ceiling;
        }
    }

    return in.current_limit;
}

// Returns the driver-owned pinned host buffer type ("CUDA_Host", "ROCm_Host", or "Vulkan_Host")
// on Windows when `dev` owns that buffer type, avoiding WDDM ExistingSysMem (VirtualAlloc +
// host-pointer registration) churn on discrete GPUs.
inline ggml_backend_buffer_type_t llama_kv_driver_pinned_host_buft(ggml_backend_dev_t dev) noexcept {
#if defined(_WIN32)
    if (!dev) {
        return nullptr;
    }
    ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(dev);
    if (!hbuft || ggml_backend_buft_get_device(hbuft) != dev) {
        return nullptr;
    }
    const char * name = ggml_backend_buft_name(hbuft);
    if (name && (std::strcmp(name, "CUDA_Host") == 0 ||
                 std::strcmp(name, "ROCm_Host") == 0 ||
                 std::strcmp(name, "Vulkan_Host") == 0)) {
        return hbuft;
    }
#else
    (void) dev;
#endif
    return nullptr;
}

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // Precompute metadata transaction. Capturing may allocate but cannot
    // publish cells; cancellation after apply must not allocate. Tensor/state
    // writes are excluded: discard the undo immediately before async submit.
    // Every memory type implements it: a ubatch whose graph gets no memory is
    // undone and its batch split again (prefill_refit) on every model, and only
    // what is saved differs by memory type. save_precompute returns false only
    // for a context with no ubatches, which applies nothing to undo.
    virtual bool save_precompute() = 0;
    virtual bool restore_precompute() noexcept = 0;
    virtual void discard_precompute() noexcept = 0;

    [[nodiscard]] bool apply_precompute() {
        precompute_state = state::untouched;
        precompute_saved = save_precompute();
        precompute_state = state::applied;
        return apply();
    }
    [[nodiscard]] bool cancel_precompute() noexcept {
        if (precompute_state == state::untouched || precompute_state == state::restored) {
            discard_precompute();
            return true;
        }
        if (precompute_state == state::applied && precompute_saved) {
            precompute_state = restore_precompute() ? state::restored : state::failed;
            return precompute_state == state::restored;
        }
        return false;
    }
    void submit_precompute() noexcept {
        precompute_state = state::submitted;
        discard_precompute();
    }
    bool precompute_submitted() const noexcept { return precompute_state == state::submitted; }
    bool precompute_rollback_failed() const noexcept { return precompute_state == state::failed; }

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;

    // return true when tensor t (or its underlying view source) resides in a host KV buffer
    // currently pinned for zero-copy GPU DMA (e.g. cudaHostRegister / external host import).
    virtual bool is_kv_tensor_host_pinned(const ggml_tensor * t) const {
        (void) t;
        return false;
    }

private:
    enum class state { untouched, applied, restored, submitted, failed };
    state precompute_state = state::untouched;
    bool precompute_saved = false;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // the memory an MTP draft step decodes into (llama_decode_mtp): the cache of the MTP head's block alone, which
    // the step's rows may enter without the model's other states moving; nullptr where there is none
    virtual llama_memory_i * get_mem_mtp() { return nullptr; }

    // like init_full(), but the worst case only has to cover the first n_ctx_reserve positions;
    // a module whose graph does not grow with the filled context keeps the full reserve
    virtual llama_memory_context_ptr init_reserve(uint32_t n_ctx_reserve) {
        (void) n_ctx_reserve;
        return init_full();
    }

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;
    // Projected memory breakdown if all dynamic-Q8-eligible layers are compressed to Q8_0.
    // Returns an empty map when dynamic Q8 is not eligible.
    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown_dynamic_q8() const { return {}; }

    //
    // cells allocated as they are used (llama_kv_cache)
    //

    // Asked before the cache allocates more memory: room for `host_bytes` of host memory and `device_bytes` of device
    // memory, then `allocate`, which fails when a device has no memory left. `restoring` is true while importing saved
    // state before a request's prefill phase opens. False refuses, and the batch or restore that needed the cells fails.
    // Without one, the cells are just allocated.
    using commit_cb = std::function<bool(size_t host_bytes, size_t device_bytes, bool restoring, const std::function<bool()> & allocate)>;
    virtual void set_commit(const commit_cb & commit) { (void) commit; }

    // Attach shared per-device and host spill budgets computed during context fitting.
    // Synchronize is invoked before rebinding any layer's storage.
    virtual bool set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) {
        (void) budget;
        return false;
    }
    virtual std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const { return {}; }
    // Maximum context cells per sequence that every non-CPU backend holding this memory's tensors
    // can bind in a single shader invocation. Returns UINT32_MAX when unbounded.
    virtual uint32_t max_context_cells() const { return UINT32_MAX; }
    // whether set_kv_spill can move the memory's growing cells to the SSD: context fitting admits a context past
    // memory only for a memory that can (a cache without it keeps the context that fits memory)
    virtual bool can_spill() const { return false; }

    // Whether at least one resident GPU F16 layer can currently compress in-place to Q8_0 (+Hadamard).
    virtual bool has_compressible_device_f16_layers() const { return false; }

    // Compress one resident GPU F16 KV layer in-place to RESIDENT Q8_0 (+Hadamard) without spilling off-device.
    virtual bool compress_one_device_f16_layer() { return false; }

    // Spill one resident GPU KV layer to Host RAM or SSD to free device VRAM for compute/staging reservation.
    virtual bool spill_one_device_layer() { return false; }

    // whether the memory allocates its cells as they are used (or would, sized without allocating: no_alloc), so that
    // a larger context costs memory only once it is filled
    virtual bool get_can_grow() const { return false; }

    // whether n_tokens more tokens than the memory holds now need cells it has not allocated yet
    virtual bool cells_short(uint32_t n_tokens) const { (void) n_tokens; return false; }

    // allocates the cells for n_tokens more tokens than the memory holds now; false when there is no memory for them
    virtual bool reserve_cells(uint32_t n_tokens) { (void) n_tokens; return true; }

    // as reserve_cells, at a request's start: the cells past those, which hold nothing, are given back as well
    virtual bool fit_cells(uint32_t n_tokens) { return reserve_cells(n_tokens); }

    // changes whenever the cells the memory has allocated change: graphs reserved before were sized for the old ones
    virtual uint32_t get_generation() const { return 0; }

    //
    // state write/read
    //

    // Read only the native layout fields; never reserve cells, decode, or transfer tensors.
    virtual void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const = 0;
    // Reserve all required backing storage before replacing any sequence membership or tensor data.
    virtual void state_admit(const llama_state_rows & rows, llama_seq_id dest) = 0;

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    // The state a sequence had after its first n_tokens tokens, saved after more of it has been processed, in the
    // format of state_write(). A memory that can rebuild such an earlier state lets a caller checkpoint a prompt
    // without stopping its batch there. Earlier states are possible at multiples of state_write_at_align() (0: none)
    // where state_can_write_at() holds; n_tokens == seq_pos_max(seq_id) + 1 is the current state.
    virtual uint32_t state_write_at_align() const {
        return 0;
    }

    virtual bool state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const {
        return seq_id >= 0 && n_tokens == seq_pos_max(seq_id) + 1;
    }

    // A memory that cannot rebuild an earlier state can keep the one the next batch goes past when asked before it:
    // the state after the sequence's first n_tokens tokens, which state_can_write_at() and state_write_at() then
    // take. One at a time; false when the memory cannot (see llama_state_seq_keep_at).
    virtual bool state_can_keep_at() const {
        return false;
    }

    virtual bool state_keep_at(llama_seq_id seq_id, llama_pos n_tokens) {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(n_tokens);
        return false;
    }

    virtual void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
        if (!state_can_write_at(seq_id, n_tokens)) {
            throw std::runtime_error("the memory cannot save this earlier state of the sequence");
        }
        state_write(io, seq_id, flags);
    }

    // The first position the state written at n_tokens holds once restored: the sequence can be truncated to any
    // position from there on.  By default a state resumes only after its last position.
    virtual llama_pos state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const {
        GGML_UNUSED(seq_id);
        return n_tokens - 1;
    }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
