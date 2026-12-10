// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/host/arbiter.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ssd {

struct ple_warmer_region {
    std::string path;
    size_t offs  = 0;
    size_t bytes = 0;
};

struct ple_warmer_options {
    size_t chunk_bytes = 4ull << 20;                    // 4 MiB page-aligned sequential chunks
    uint64_t min_target_bytes = 256ull << 20;           // 256 MiB minimum surplus target to begin warming
    uint64_t min_safety_margin_bytes = 1ull << 30;      // 1 GiB minimum safety margin above host floor
    bool clamp_margin_to_floor = true;                  // clamp margin to >= measured floor (preserve UMA headroom)
    std::chrono::milliseconds reclaim_cooldown{5000};   // 5 s cooldown after any reclaim
    std::chrono::milliseconds busy_poll_interval{20};   // yield interval while SSD streaming sink is active
    // Optional sink for publishing total warmed page-cache bytes when sharing context_client's
    // page_cache_held slot with another lowest-priority consumer (e.g. adaptive Tier-3 KV cache).
    std::function<void(uint64_t)> on_held_changed;
};

// Unified elastic background warmer for lazily mapped per-layer embedding (PLE) tables.
//
// Reads page-aligned sequential chunks through a separate buffered file descriptor so the
// shared mmap VMA keeps its random-access advice, self-accounts against host::context_client
// surplus minus safety margin, and yields instantaneously via reclaim() (lowest priority in
// the host arbiter) whenever memory tightens.
class ple_warmer {
public:
    using drop_pages_fn = std::function<bool(size_t region_idx, size_t rel_offs, size_t len)>;
    using set_warmed_fn = std::function<void(size_t region_idx, uint64_t bytes)>;
    using busy_fn       = std::function<bool()>;

    ple_warmer(
        std::vector<ple_warmer_region> regions,
        host::context_client * host,
        drop_pages_fn drop_pages,
        set_warmed_fn set_warmed,
        busy_fn is_busy = {},
        ple_warmer_options options = {});

    ~ple_warmer();

    ple_warmer(const ple_warmer &) = delete;
    ple_warmer & operator=(const ple_warmer &) = delete;

    // Launch the background warming thread (idempotent; no-op if stopped or nothing to warm).
    void start();

    // Wake a parked background warmer to re-check host surplus (e.g. after KV cells shrink).
    void resume();

    // Lowest-priority arbiter reclaimer callback: peels tail warmed slices totaling >= `bytes`
    // (rounded up to page size), drops their OS page-cache pages, and updates host accounting.
    // Safe to call concurrently; never calls host->* while holding the warmer mutex.
    bool reclaim(uint64_t bytes);

    // Stop and join the background thread and drop remaining warmed pages cleanly (idempotent).
    void stop();

    uint64_t warmed_bytes() const;
    // Lock-free per-region warmed watermark (bytes warmed sequentially from region_rel_start(region_idx)).
    // Release-stored after buffered reads finish when growing, and before drop_pages runs when shrinking.
    uint64_t warmed_bytes(size_t region_idx) const noexcept;
    uint64_t region_rel_start(size_t region_idx) const noexcept;
    uint64_t total_warmable_bytes() const noexcept { return total_warmable_bytes_; }
    // Lock-free hint: true while the background warmer thread is actively running (not parked/stopped).
    bool is_warming() const noexcept { return active_warming_.load(std::memory_order_acquire); }

    // Wait until the worker is parked or stopped (for deterministic tests).
    bool wait_idle(std::chrono::milliseconds timeout) const;

private:
    struct region_state {
        size_t region_idx     = 0;
        std::string path;
        uint64_t aligned_start  = 0;
        uint64_t rel_start      = 0;
        uint64_t warmable_bytes = 0;
        uint64_t warmed_bytes   = 0;
        bool failed             = false;
    };

    uint64_t total_warmed_locked() const noexcept;
    bool find_next_region_locked(size_t & out_idx) const noexcept;
    void publish_held_to_host();
    void worker_loop();

    host::context_client * host_ = nullptr;
    drop_pages_fn drop_pages_;
    set_warmed_fn set_warmed_;
    busy_fn is_busy_;
    ple_warmer_options options_;
    size_t page_size_ = 4096;
    uint64_t chunk_bytes_ = 4ull << 20;
    uint64_t total_warmable_bytes_ = 0;

    mutable std::mutex mutex_;
    std::mutex publish_mutex_; // serializes host->set_page_cache_held without holding mutex_
    mutable std::condition_variable cv_;
    mutable std::condition_variable cv_idle_;
    std::vector<region_state> regions_;
    std::unique_ptr<std::atomic<uint64_t>[]> region_warmed_;
    size_t region_count_ = 0;
    std::thread worker_;
    bool started_ = false;
    bool stop_    = false;
    bool parked_  = false;
    std::atomic<bool> active_warming_ { false };
    uint64_t resume_gen_    = 0;
    uint64_t reclaim_epoch_ = 0;
    std::chrono::steady_clock::time_point reclaim_cooldown_until_{};
};

} // namespace ssd
