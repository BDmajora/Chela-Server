// SPDX-License-Identifier: Apache-2.0
#include "ple-warmer.h"

#include "ggml-impl.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/platform/memory.h"
#include "ggml-ssd/platform/threads.h"

#include <algorithm>
#include <cinttypes>
#include <exception>
#include <limits>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#endif

namespace ssd {

namespace {

struct drop_slice {
    size_t region_idx = 0;
    size_t rel_offs   = 0;
    size_t len        = 0;
};

struct scoped_fds {
    std::vector<int> fds;

    explicit scoped_fds(size_t n) : fds(n, -1) {}
    ~scoped_fds() { close_all(); }

    scoped_fds(const scoped_fds &) = delete;
    scoped_fds & operator=(const scoped_fds &) = delete;

    void close_all() noexcept {
        for (int & fd : fds) {
            if (fd >= 0) {
                platform::close_fd(fd);
                fd = -1;
            }
        }
    }
};

} // namespace

ple_warmer::ple_warmer(
    std::vector<ple_warmer_region> regions,
    host::context_client * host,
    drop_pages_fn drop_pages,
    set_warmed_fn set_warmed,
    busy_fn is_busy,
    ple_warmer_options options)
    : host_(host),
      drop_pages_(std::move(drop_pages)),
      set_warmed_(std::move(set_warmed)),
      is_busy_(std::move(is_busy)),
      options_(options) {
    page_size_ = platform::page_size();
    if (page_size_ == 0) {
        page_size_ = 4096;
    }

    const uint64_t req_chunk = std::max<uint64_t>(options_.chunk_bytes, page_size_);
    const uint64_t rem_chunk = req_chunk % page_size_;
    chunk_bytes_ = rem_chunk == 0 ? req_chunk : (req_chunk + (page_size_ - rem_chunk));

    regions_.reserve(regions.size());
    for (size_t i = 0; i < regions.size(); ++i) {
        const auto & src = regions[i];
        region_state st;
        st.region_idx = i;
        st.path = src.path;

        const uint64_t offs = static_cast<uint64_t>(src.offs);
        const uint64_t bytes = static_cast<uint64_t>(src.bytes);
        const uint64_t rem_start = offs % page_size_;
        const uint64_t lead_pad = rem_start == 0 ? 0 : (page_size_ - rem_start);

        if (!src.path.empty() && lead_pad <= bytes && bytes <= UINT64_MAX - offs) {
            const uint64_t aligned_start = offs + lead_pad;
            const uint64_t raw_end = offs + bytes;
            const uint64_t aligned_end = raw_end - (raw_end % page_size_);
            if (aligned_end > aligned_start) {
                st.aligned_start  = aligned_start;
                st.rel_start      = lead_pad;
                st.warmable_bytes = aligned_end - aligned_start;
                total_warmable_bytes_ += st.warmable_bytes;
            }
        }
        regions_.push_back(std::move(st));
    }
    region_count_ = regions_.size();
    if (region_count_ > 0) {
        region_warmed_ = std::make_unique<std::atomic<uint64_t>[]>(region_count_);
        for (size_t i = 0; i < region_count_; ++i) {
            region_warmed_[i].store(0, std::memory_order_relaxed);
        }
    }
}

ple_warmer::~ple_warmer() {
    stop();
}

uint64_t ple_warmer::total_warmed_locked() const noexcept {
    uint64_t total = 0;
    for (const auto & reg : regions_) {
        total += reg.warmed_bytes;
    }
    return total;
}

bool ple_warmer::find_next_region_locked(size_t & out_idx) const noexcept {
    for (size_t i = 0; i < regions_.size(); ++i) {
        const auto & reg = regions_[i];
        if (!reg.failed && reg.warmed_bytes < reg.warmable_bytes) {
            out_idx = i;
            return true;
        }
    }
    return false;
}

void ple_warmer::publish_held_to_host() {
    if (!host_) {
        return;
    }
    std::lock_guard<std::mutex> pub_lock(publish_mutex_);
    uint64_t current = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current = total_warmed_locked();
    }
    if (options_.on_held_changed) {
        options_.on_held_changed(current);
    } else {
        (void) host_->set_page_cache_held(current);
    }
}

void ple_warmer::start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || started_ || !host_ || total_warmable_bytes_ == 0) {
        return;
    }
    started_ = true;
    parked_ = false;
    active_warming_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() { worker_loop(); });
}

void ple_warmer::resume() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || !started_) {
            return;
        }
        ++resume_gen_;
        parked_ = false;
        active_warming_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

bool ple_warmer::reclaim(uint64_t bytes) {
    std::vector<drop_slice> to_drop;
    uint64_t dropped_total = 0;

    uint64_t target_drop = bytes;
#if defined(__linux__)
    // Linux 6.x page cache may pack sequential reads into large folios (up to 2 MiB);
    // round tail peels to at least min(chunk_bytes, 2 MiB) so POSIX_FADV_DONTNEED evicts whole folios.
    const uint64_t evict_unit = std::max<uint64_t>(page_size_, std::min<uint64_t>(chunk_bytes_, 2ull << 20));
#else
    const uint64_t evict_unit = page_size_;
#endif
    if (target_drop > 0 && evict_unit > 0) {
        const uint64_t rem = target_drop % evict_unit;
        if (rem != 0) {
            const uint64_t pad = evict_unit - rem;
            target_drop = (target_drop > UINT64_MAX - pad) ? UINT64_MAX : (target_drop + pad);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++reclaim_epoch_;
        if (options_.reclaim_cooldown.count() > 0) {
            reclaim_cooldown_until_ = std::chrono::steady_clock::now() + options_.reclaim_cooldown;
        }
        if (target_drop > 0) {
            for (size_t i = regions_.size(); i-- > 0 && dropped_total < target_drop;) {
                auto & reg = regions_[i];
                if (reg.warmed_bytes == 0) {
                    continue;
                }
                const uint64_t need = target_drop - dropped_total;
                const uint64_t peel = std::min<uint64_t>(reg.warmed_bytes, need);
                reg.warmed_bytes -= peel;
                region_warmed_[reg.region_idx].store(reg.warmed_bytes, std::memory_order_release);
                if (set_warmed_) {
                    set_warmed_(reg.region_idx, reg.warmed_bytes);
                }
                to_drop.push_back({
                    reg.region_idx,
                    static_cast<size_t>(reg.rel_start + reg.warmed_bytes),
                    static_cast<size_t>(peel),
                });
                dropped_total += peel;
            }
        }
    }

    for (const auto & slice : to_drop) {
        if (drop_pages_) {
            (void) drop_pages_(slice.region_idx, slice.rel_offs, slice.len);
        }
    }

    if (dropped_total > 0) {
        publish_held_to_host();
        if (host_) {
            (void) host_->note_known_memory_change();
        }
    }
    return dropped_total > 0;
}

void ple_warmer::stop() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        active_warming_.store(false, std::memory_order_release);
        if (worker_.joinable()) {
            to_join = std::move(worker_);
        }
    }
    cv_.notify_all();
    cv_idle_.notify_all();
    if (to_join.joinable()) {
        to_join.join();
    }

    std::vector<drop_slice> to_drop;
    uint64_t dropped_total = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = regions_.size(); i-- > 0;) {
            auto & reg = regions_[i];
            if (reg.warmed_bytes > 0) {
                const uint64_t len = reg.warmed_bytes;
                reg.warmed_bytes = 0;
                region_warmed_[reg.region_idx].store(0, std::memory_order_release);
                if (set_warmed_) {
                    set_warmed_(reg.region_idx, 0);
                }
                to_drop.push_back({
                    reg.region_idx,
                    static_cast<size_t>(reg.rel_start),
                    static_cast<size_t>(len),
                });
                dropped_total += len;
            }
        }
    }

    for (const auto & slice : to_drop) {
        if (drop_pages_) {
            (void) drop_pages_(slice.region_idx, slice.rel_offs, slice.len);
        }
    }
    if (dropped_total > 0) {
        publish_held_to_host();
        if (host_) {
            (void) host_->note_known_memory_change();
        }
    }
}

uint64_t ple_warmer::warmed_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_warmed_locked();
}

uint64_t ple_warmer::warmed_bytes(size_t region_idx) const noexcept {
    if (region_idx >= region_count_ || !region_warmed_) {
        return 0;
    }
    return region_warmed_[region_idx].load(std::memory_order_acquire);
}

uint64_t ple_warmer::region_rel_start(size_t region_idx) const noexcept {
    if (region_idx >= region_count_) {
        return 0;
    }
    return regions_[region_idx].rel_start;
}

bool ple_warmer::wait_idle(std::chrono::milliseconds timeout) const {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_idle_.wait_for(lock, timeout, [&]() {
        return !started_ || stop_ || parked_;
    });
}

void ple_warmer::worker_loop() {
    try {
        (void) platform::set_thread_role(platform::thread_role::background);

        scoped_fds open_fds(regions_.size());
        std::vector<uint8_t> scratch;
        auto release_resources = [&]() noexcept {
            std::vector<uint8_t>().swap(scratch);
            open_fds.close_all();
        };

        uint64_t last_logged_warmed = UINT64_MAX;
        auto phase_start = std::chrono::steady_clock::now();

        for (;;) {
            size_t region_idx = SIZE_MAX;
            size_t region_id = 0;
            std::string region_path;
            uint64_t region_aligned_start = 0;
            uint64_t region_rel_start = 0;
            uint64_t region_warmable = 0;
            uint64_t region_warmed = 0;
            uint64_t cur_warmed_total = 0;
            uint64_t epoch = 0;
            uint64_t seen_resume_gen = 0;

            // Step 1: check stop_, completion, and reclaim cooldown.
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (stop_) {
                    break;
                }
                seen_resume_gen = resume_gen_;

                if (!find_next_region_locked(region_idx)) {
                    const uint64_t w = total_warmed_locked();
                    const bool should_log = (w != last_logged_warmed);
                    last_logged_warmed = w;
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - phase_start).count();
                    lock.unlock();
                    release_resources();
                    if (should_log) {
                        GGML_LOG_INFO("[ssd_ple_warmer] state=complete warmed_bytes=%" PRIu64
                                      " total_bytes=%" PRIu64 " elapsed_ms=%" PRId64 "\n",
                                      w, total_warmable_bytes_, static_cast<int64_t>(elapsed_ms));
                    }
                    lock.lock();
                    if (stop_) {
                        break;
                    }
                    if (resume_gen_ == seen_resume_gen) {
                        parked_ = true;
                        active_warming_.store(false, std::memory_order_release);
                        cv_idle_.notify_all();
                        cv_.wait(lock, [&]() { return stop_ || resume_gen_ != seen_resume_gen; });
                        parked_ = false;
                        active_warming_.store(!stop_, std::memory_order_release);
                    }
                    phase_start = std::chrono::steady_clock::now();
                    continue;
                }

                const auto now = std::chrono::steady_clock::now();
                if (now < reclaim_cooldown_until_) {
                    const auto until = reclaim_cooldown_until_;
                    lock.unlock();
                    release_resources();
                    lock.lock();
                    if (stop_) {
                        break;
                    }
                    cv_.wait_until(lock, until, [&]() { return stop_; });
                    phase_start = std::chrono::steady_clock::now();
                    continue;
                }

                const auto & reg = regions_[region_idx];
                region_id = reg.region_idx;
                region_path = reg.path;
                region_aligned_start = reg.aligned_start;
                region_rel_start = reg.rel_start;
                region_warmable = reg.warmable_bytes;
                region_warmed = reg.warmed_bytes;
                cur_warmed_total = total_warmed_locked();
                epoch = reclaim_epoch_;
            }

            // Step 2: yield whenever an SSD streaming sink is actively running inference.
            if (is_busy_ && is_busy_()) {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait_for(lock, options_.busy_poll_interval, [&]() { return stop_; });
                continue;
            }

            // Step 3: measure host memory WITHOUT holding mutex_.
            const auto measured = host_->measure(0, /*full_boost=*/true);

            // Step 4: compute safety_margin and self-accounting target.
            uint64_t target = 0;
            uint64_t counted = 0;
            if (measured && measured.value.fits()) {
                const uint64_t safety_margin = options_.clamp_margin_to_floor
                    ? std::max<uint64_t>(options_.min_safety_margin_bytes, measured.value.floor)
                    : options_.min_safety_margin_bytes;
                const uint64_t surplus = measured.value.surplus();
                counted = std::min<uint64_t>(cur_warmed_total, measured.value.reclaimable_file);
                if (surplus > safety_margin) {
                    target = surplus - safety_margin;
                }
            }

            // Step 5: compare only the portion of our warmed_bytes still counted inside surplus()
            // (`counted = min(cur_warmed_total, reclaimable_file)`) plus `chunk` against `target`.
            // When clean file pages sit below macOS vm_page_filecache_min (reclaimable_file == 0),
            // warming already dropped surplus() 1:1, so counted == 0 avoids double-counting.
            const uint64_t remaining_in_region = region_warmable - region_warmed;
            const uint64_t chunk = std::min<uint64_t>(chunk_bytes_, remaining_in_region);
            const bool below_min_start = (cur_warmed_total == 0 && target < options_.min_target_bytes);
            const bool exceeds_target = (counted >= target) || (chunk > target - counted);
            const uint64_t effective_target = host::add(cur_warmed_total - counted, target);

            if (below_min_start || exceeds_target) {
                release_resources();
                uint64_t w = 0;
                bool should_log = false;
                int64_t elapsed_ms = 0;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    if (stop_) {
                        break;
                    }
                    w = total_warmed_locked();
                    should_log = (w != last_logged_warmed);
                    last_logged_warmed = w;
                    elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - phase_start).count();
                    if (should_log) {
                        lock.unlock();
                        GGML_LOG_INFO("[ssd_ple_warmer] state=paused warmed_bytes=%" PRIu64
                                      " total_bytes=%" PRIu64 " target_bytes=%" PRIu64
                                      " elapsed_ms=%" PRId64 "\n",
                                      w, total_warmable_bytes_, effective_target, elapsed_ms);
                        lock.lock();
                        if (stop_) {
                            break;
                        }
                    }
                    if (resume_gen_ == seen_resume_gen) {
                        parked_ = true;
                        active_warming_.store(false, std::memory_order_release);
                        cv_idle_.notify_all();
                        cv_.wait(lock, [&]() { return stop_ || resume_gen_ != seen_resume_gen; });
                        parked_ = false;
                        active_warming_.store(!stop_, std::memory_order_release);
                    }
                    phase_start = std::chrono::steady_clock::now();
                }
                continue;
            }

            // Open separate buffered fd lazily for this region, leaving POSIX_MADV_RANDOM untouched
            // on the MAP_SHARED mmap VMA.
            int & fd = open_fds.fds[region_idx];
            if (fd < 0) {
                std::string err;
                fd = platform::open_buffered(region_path.c_str(), &err);
                if (fd < 0) {
                    GGML_LOG_WARN("[ssd_ple_warmer] failed to open %s: %s\n",
                                  region_path.c_str(), err.c_str());
                    std::lock_guard<std::mutex> lock(mutex_);
                    regions_[region_idx].failed = true;
                    continue;
                }
#if defined(__linux__)
                (void) posix_fadvise(fd, static_cast<off_t>(region_aligned_start),
                                     static_cast<off_t>(region_warmable), POSIX_FADV_SEQUENTIAL);
#endif
            }

            if (scratch.size() < static_cast<size_t>(chunk)) {
                scratch.resize(static_cast<size_t>(chunk));
            }

            int read_err = 0;
            const bool read_ok = platform::pread_exact(
                fd, scratch.data(), static_cast<size_t>(chunk),
                region_aligned_start + region_warmed, &read_err);
            if (!read_ok) {
                GGML_LOG_WARN("[ssd_ple_warmer] pread failed on %s offset=%" PRIu64
                              " bytes=%" PRIu64 " err=%d\n",
                              region_path.c_str(), region_aligned_start + region_warmed, chunk, read_err);
                std::lock_guard<std::mutex> lock(mutex_);
                regions_[region_idx].failed = true;
                continue;
            }

            bool drop_stale = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_ || reclaim_epoch_ != epoch) {
                    drop_stale = true;
                } else {
                    auto & reg = regions_[region_idx];
                    reg.warmed_bytes += chunk;
                    region_warmed_[reg.region_idx].store(reg.warmed_bytes, std::memory_order_release);
                    if (set_warmed_) {
                        set_warmed_(reg.region_idx, reg.warmed_bytes);
                    }
                }
            }

            if (drop_stale) {
                if (drop_pages_) {
                    (void) drop_pages_(region_id, static_cast<size_t>(region_rel_start + region_warmed),
                                       static_cast<size_t>(chunk));
                }
                if (host_) {
                    (void) host_->note_known_memory_change();
                }
                continue;
            }

            publish_held_to_host();
            if (host_) {
                (void) host_->note_known_memory_change();
            }
        }
    } catch (const std::exception & e) {
        GGML_LOG_WARN("[ssd_ple_warmer] background worker stopped on exception: %s\n", e.what());
    } catch (...) {
        GGML_LOG_WARN("[ssd_ple_warmer] background worker stopped on unknown exception\n");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    parked_ = true;
    active_warming_.store(false, std::memory_order_release);
    cv_idle_.notify_all();
}

} // namespace ssd
