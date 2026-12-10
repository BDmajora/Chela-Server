// SPDX-License-Identifier: Apache-2.0
#include "ple-reader.h"

#include "ggml-ssd/io/read-ring.h"
#if defined(__linux__)
#include "ggml-ssd/io/pool-ring.h"
#endif
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/platform/memory.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace ssd {

namespace {

constexpr size_t k_min_io_align = 4096;

inline uint64_t align_down_u64(uint64_t v, uint64_t align) noexcept {
    return v & ~(align - 1);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1) & ~(align - 1);
}

inline size_t align_up_sz(size_t v, size_t align) noexcept {
    return (v + align - 1) & ~(align - 1);
}

inline bool is_power_of_two(size_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

void * alloc_aligned(size_t bytes, size_t align) noexcept {
    if (bytes == 0) {
        return nullptr;
    }
#if defined(_WIN32)
    return _aligned_malloc(bytes, align);
#else
    void * ptr = nullptr;
    if (::posix_memalign(&ptr, align, bytes) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void free_aligned(void * ptr) noexcept {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline void convert_row_to_f32(
        ggml_type           type,
        ggml_to_float_t     to_float,
        int64_t             ne0,
        const void *        src,
        float *             dst) noexcept {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, size_t(ne0) * sizeof(float));
    } else {
        to_float(src, dst, ne0);
    }
}

uint64_t compute_warmable_bytes(uint64_t offs, uint64_t bytes, size_t os_page) noexcept {
    if (os_page == 0 || bytes == 0 || bytes > UINT64_MAX - offs) {
        return 0;
    }
    const uint64_t rem      = offs % os_page;
    const uint64_t lead_pad = rem == 0 ? 0 : (os_page - rem);
    if (lead_pad > bytes) {
        return 0;
    }
    const uint64_t aligned_start = offs + lead_pad;
    const uint64_t raw_end       = offs + bytes;
    const uint64_t aligned_end   = raw_end - (raw_end % os_page);
    return aligned_end > aligned_start ? (aligned_end - aligned_start) : 0;
}

#if defined(__linux__) || defined(__APPLE__)
// Tiny direct-mapped stack cache avoiding redundant mincore() syscalls when
// multiple rows within the same call fall on the same OS page.
struct residency_cache {
    static constexpr size_t k_entries = 256;
    uintptr_t page[k_entries] = {};
    uint8_t   state[k_entries] = {}; // 0 = unknown, 1 = not resident, 2 = resident

    bool page_resident(uintptr_t page_addr, size_t os_page) noexcept {
        const size_t idx = (page_addr / os_page) & (k_entries - 1);
        if (state[idx] != 0 && page[idx] == page_addr) {
            return state[idx] == 2;
        }
#if defined(__APPLE__)
        char vec = 0;
#else
        unsigned char vec = 0;
#endif
        const int rc = ::mincore(reinterpret_cast<void *>(page_addr), os_page, &vec);
        // If mincore() fails (e.g. ENOSYS/EPERM), avoid spuriously bypassing the warm prefix.
        const bool resident = (rc != 0) || ((vec & 1) != 0);
        page[idx]  = page_addr;
        state[idx] = resident ? 2 : 1;
        return resident;
    }

    bool row_resident(const void * row_ptr, size_t row_bytes, size_t os_page) noexcept {
        if (!row_ptr || row_bytes == 0 || os_page == 0) {
            return true;
        }
        const uintptr_t start   = reinterpret_cast<uintptr_t>(row_ptr);
        const uintptr_t p_first = start & ~(uintptr_t(os_page) - 1);
        const uintptr_t p_last  = (start + row_bytes - 1) & ~(uintptr_t(os_page) - 1);
        for (uintptr_t p = p_first; ; p += os_page) {
            if (!page_resident(p, os_page)) {
                return false;
            }
            if (p == p_last) {
                break;
            }
        }
        return true;
    }
};
#endif

} // namespace

struct ple_reader::impl {
    enum class ring_kind : uint8_t {
        none,
#if defined(__linux__)
        linux_uring,
        pool,
#elif defined(_WIN32)
        win,
#else
        pool,
#endif
    };

    enum class slot_state : uint8_t {
        empty,
        inflight,
        completed,
    };

    struct region_state {
        ple_reader_region desc;
        uint64_t          warmable_bytes = 0;
        int               fd             = -1;
        size_t            io_align       = k_min_io_align;
        bool              open_attempted = false;
        bool              unavailable    = false;
    };

    struct slot_info {
        slot_state state       = slot_state::empty;
        size_t     region_idx  = 0;
        uint64_t   aligned_off = 0;
        size_t     read_len    = 0;
        int32_t    res         = 0;
    };

    struct hit_row {
        size_t  out_idx     = 0;
        int32_t row         = 0;
        size_t  slot_idx    = 0;
        size_t  in_slot_off = 0;
    };

    struct miss_row {
        size_t   out_idx     = 0;
        int32_t  row         = 0;
        uint64_t file_off    = 0;
        uint64_t aligned_off = 0;
        size_t   read_len    = 0;
    };

    mutable std::mutex         mutex;
    std::vector<region_state>  regions;
    std::vector<op_context>    op_ctxs;
    warmed_query_fn            warmed_fn   = nullptr;
    void *                     warmed_ctx  = nullptr;
    warming_query_fn           warming_fn  = nullptr;
    void *                     warming_ctx = nullptr;
    unsigned                   requested_depth = default_depth;
    size_t                     os_page = 4096;

    // Lazily initialized direct-read ring and aligned fixed scratch slab.
    bool       ring_failed = false;
    ring_kind  active_kind = ring_kind::none;
    bool       use_fixed   = false;
    uint8_t *  slab        = nullptr;
    size_t     slab_align  = k_min_io_align;
    size_t     slot_bytes  = 0;
    size_t     n_slots     = 0;
    size_t     used_count  = 0;
    size_t     inflight_count = 0;
    std::vector<slot_info> slots;

#if defined(__linux__)
    std::unique_ptr<io::linux_ring> linux_ring;
    std::unique_ptr<io::pool_ring>  pool_ring;
#elif defined(_WIN32)
    std::unique_ptr<io::win_ring>   win_ring;
#else
    std::unique_ptr<io::pool_ring>  pool_ring;
#endif

    // Reusable per-call scratch vectors to keep steady-state decode allocation-free.
    std::vector<hit_row>  hits;
    std::vector<miss_row> misses;
    std::vector<hit_row>  wave_rows;

    ple_reader_stats stats;

    impl(ple_reader * owner,
         std::vector<ple_reader_region> in_regions,
         warmed_query_fn fn,
         void * ctx,
         unsigned depth)
        : warmed_fn(fn),
          warmed_ctx(ctx),
          requested_depth(std::max<unsigned>(1, depth)) {
        os_page = platform::page_size();
        if (os_page == 0 || !is_power_of_two(os_page)) {
            os_page = 4096;
        }
        regions.reserve(in_regions.size());
        op_ctxs.reserve(in_regions.size());
        for (size_t i = 0; i < in_regions.size(); ++i) {
            region_state st;
            st.desc = std::move(in_regions[i]);
            st.warmable_bytes = compute_warmable_bytes(st.desc.file_offset, st.desc.bytes, os_page);
            if (st.desc.path.empty() || st.desc.bytes == 0) {
                st.open_attempted = true;
                st.unavailable    = true;
            }
            regions.push_back(std::move(st));
            op_ctxs.push_back({ owner, i });
        }
    }

    ~impl() {
        std::lock_guard<std::mutex> lock(mutex);
        teardown_ring_locked();
        for (auto & reg : regions) {
            if (reg.fd >= 0) {
                platform::close_fd(reg.fd);
                reg.fd = -1;
            }
        }
    }

    uint64_t query_warmed_locked(size_t region_idx) const noexcept {
        if (!warmed_fn) {
            return 0;
        }
        return warmed_fn(warmed_ctx, region_idx);
    }

    bool is_warming_locked() const noexcept {
        return warming_fn != nullptr && warming_fn(warming_ctx);
    }

    static void on_completion_cb(void * ud, const io::completion & cqe) noexcept {
        auto * self = static_cast<impl *>(ud);
        if (cqe.user_data < self->slots.size()) {
            slot_info & s = self->slots[size_t(cqe.user_data)];
            if (s.state == slot_state::inflight) {
                s.res   = cqe.res;
                s.state = slot_state::completed;
                if (self->inflight_count > 0) {
                    --self->inflight_count;
                }
            }
        }
    }

    bool ring_active_locked() const noexcept {
        return active_kind != ring_kind::none && slab != nullptr && n_slots > 0;
    }

    const char * backend_name_locked() const noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_ring) { return "io_uring"; }
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->backend_name(); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_ring)           { return win_ring->backend_name(); }
#else
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->backend_name(); }
#endif
        return "none";
    }

    result<void> ring_queue_locked(const io::read_range & src, void * dst, uint64_t tag) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_ring) {
            return linux_ring->queue(src, dst, tag, use_fixed);
        }
        if (active_kind == ring_kind::pool && pool_ring) {
            return pool_ring->queue(src, dst, tag, false);
        }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_ring) {
            return win_ring->queue(src, dst, tag, use_fixed);
        }
#else
        if (active_kind == ring_kind::pool && pool_ring) {
            return pool_ring->queue(src, dst, tag, false);
        }
#endif
        result<void> err;
        err.code = status::invalid;
        return err;
    }

    result<void> ring_submit_locked(unsigned count) noexcept {
        if (count == 0) {
            return {};
        }
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_ring) { return linux_ring->submit(count); }
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->submit(count); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_ring)           { return win_ring->submit(count); }
#else
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->submit(count); }
#endif
        result<void> err;
        err.code = status::invalid;
        return err;
    }

    result<bool> ring_pop_locked(io::completion & cqe) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_ring) { return linux_ring->pop(cqe); }
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->pop(cqe); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_ring)           { return win_ring->pop(cqe); }
#else
        if (active_kind == ring_kind::pool && pool_ring)         { return pool_ring->pop(cqe); }
#endif
        result<bool> err;
        err.code = status::invalid;
        return err;
    }

    void ring_drain_locked() noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_ring) {
            (void) linux_ring->drain(this, &on_completion_cb);
        } else if (active_kind == ring_kind::pool && pool_ring) {
            (void) pool_ring->drain(this, &on_completion_cb);
        }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_ring) {
            (void) win_ring->drain(this, &on_completion_cb);
        }
#else
        if (active_kind == ring_kind::pool && pool_ring) {
            (void) pool_ring->drain(this, &on_completion_cb);
        }
#endif
        // Defensive sweep: if a ring reported an error during drain, mark any remaining
        // inflight slot as failed so callers fall back cleanly to mmap.
        if (inflight_count > 0) {
            for (size_t s = 0; s < used_count; ++s) {
                if (slots[s].state == slot_state::inflight) {
                    slots[s].res   = -1;
                    slots[s].state = slot_state::completed;
                }
            }
            inflight_count = 0;
        }
    }

    void poll_completions_locked() noexcept {
        if (!ring_active_locked() || inflight_count == 0) {
            return;
        }
        io::completion cqe{};
        for (;;) {
            const auto popped = ring_pop_locked(cqe);
            if (!popped || !popped.value) {
                break;
            }
            on_completion_cb(this, cqe);
        }
    }

    void clear_all_slots_locked() noexcept {
        if (inflight_count > 0) {
            ring_drain_locked();
        }
        for (size_t s = 0; s < used_count; ++s) {
            slots[s].state = slot_state::empty;
        }
        used_count = 0;
    }

    void teardown_ring_locked() noexcept {
        clear_all_slots_locked();
#if defined(__linux__)
        if (linux_ring) {
            linux_ring->close_ring();
            linux_ring.reset();
        }
        if (pool_ring) {
            pool_ring->close_ring();
            pool_ring.reset();
        }
#elif defined(_WIN32)
        if (win_ring) {
            win_ring->close_ring();
            win_ring.reset();
        }
#else
        if (pool_ring) {
            pool_ring->close_ring();
            pool_ring.reset();
        }
#endif
        active_kind = ring_kind::none;
        use_fixed   = false;
        free_aligned(slab);
        slab       = nullptr;
        slot_bytes = 0;
        n_slots    = 0;
        slots.clear();
    }

    bool ensure_region_open_locked(size_t region_idx) noexcept {
        region_state & reg = regions[region_idx];
        if (reg.fd >= 0) {
            return true;
        }
        if (reg.open_attempted) {
            return false;
        }
        reg.open_attempted = true;
        const int fd = platform::open_direct(reg.desc.path.c_str(), nullptr);
        if (fd < 0) {
            reg.unavailable = true;
            return false;
        }
        size_t align = platform::direct_alignment(fd);
        if (!is_power_of_two(align) || align < k_min_io_align) {
            align = k_min_io_align;
        }
        reg.fd       = fd;
        reg.io_align = align;
        return true;
    }

    bool ensure_ring_locked(size_t needed_slot_bytes, size_t needed_align) noexcept {
        if (ring_failed) {
            return false;
        }
        const size_t align = std::max<size_t>(k_min_io_align, needed_align);
        const size_t req_slot = align_up_sz(needed_slot_bytes, align);
        if (req_slot == 0 || req_slot > max_slab_bytes ||
            req_slot > size_t(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        if (ring_active_locked() && req_slot <= slot_bytes && align <= slab_align) {
            return true;
        }

        // Preserve any wider previous alignment if growing slot_bytes for another region.
        const size_t new_align = std::max(slab_align, align);
        const size_t new_slot  = align_up_sz(std::max(slot_bytes, req_slot), new_align);
        if (new_slot > max_slab_bytes) {
            return false;
        }
        const size_t cap_slots = std::max<size_t>(1, max_slab_bytes / new_slot);
        const size_t new_count = std::min<size_t>(requested_depth, cap_slots);
        if (new_count > UINT16_MAX) {
            return false;
        }

        teardown_ring_locked();

        void * mem = alloc_aligned(new_count * new_slot, new_align);
        if (!mem) {
            ring_failed = true;
            return false;
        }

        try {
            auto * base = static_cast<uint8_t *>(mem);
#if defined(__linux__) || defined(_WIN32)
            std::vector<io::buffer_span> spans;
            spans.reserve(new_count);
            for (size_t s = 0; s < new_count; ++s) {
                spans.push_back({ base + s * new_slot, new_slot });
            }
#endif

            const unsigned depth = static_cast<unsigned>(new_count);
#if defined(__linux__)
            // Prefer io_uring with registered fixed buffers; fall back to unfixed io_uring
            // (e.g. tight RLIMIT_MEMLOCK) and finally to pool_ring (e.g. seccomp without io_uring).
            {
                auto lr = std::make_unique<io::linux_ring>();
                if (lr->init(depth, /*fixed=*/true)) {
                    if (lr->register_buffers(spans)) {
                        linux_ring  = std::move(lr);
                        active_kind = ring_kind::linux_uring;
                        use_fixed   = true;
                    } else {
                        lr->close_ring();
                        lr = std::make_unique<io::linux_ring>();
                        if (lr->init(depth, /*fixed=*/false)) {
                            linux_ring  = std::move(lr);
                            active_kind = ring_kind::linux_uring;
                            use_fixed   = false;
                        }
                    }
                }
            }
            if (active_kind == ring_kind::none) {
                auto pr = std::make_unique<io::pool_ring>();
                if (pr->init(depth, /*fixed=*/false)) {
                    pool_ring   = std::move(pr);
                    active_kind = ring_kind::pool;
                    use_fixed   = false;
                }
            }
#elif defined(_WIN32)
            // Win11 IoRing with pre-registered fixed buffers avoids per-read MDL setup/teardown;
            // Win10 falls back transparently inside win_ring to overlapped ReadFile.
            {
                auto wr = std::make_unique<io::win_ring>();
                if (wr->init(depth, /*fixed=*/true)) {
                    if (wr->register_buffers(spans)) {
                        win_ring    = std::move(wr);
                        active_kind = ring_kind::win;
                        use_fixed   = true;
                    } else {
                        wr->close_ring();
                        wr = std::make_unique<io::win_ring>();
                        if (wr->init(depth, /*fixed=*/false)) {
                            win_ring    = std::move(wr);
                            active_kind = ring_kind::win;
                            use_fixed   = false;
                        }
                    }
                }
            }
#else
            // macOS (F_NOCACHE) and other POSIX platforms use persistent reader threads.
            {
                auto pr = std::make_unique<io::pool_ring>();
                if (pr->init(depth, /*fixed=*/false)) {
                    pool_ring   = std::move(pr);
                    active_kind = ring_kind::pool;
                    use_fixed   = false;
                }
            }
#endif
            if (active_kind == ring_kind::none) {
                free_aligned(mem);
                ring_failed = true;
                return false;
            }

            slots.assign(new_count, slot_info{});
            slab       = base;
            mem        = nullptr;
            slab_align = new_align;
            slot_bytes = new_slot;
            n_slots    = new_count;
            used_count = 0;
            inflight_count = 0;
            return true;
        } catch (...) {
            teardown_ring_locked();
            free_aligned(mem);
            ring_failed = true;
            return false;
        }
    }

    uint8_t * slot_ptr_locked(size_t slot_idx) const noexcept {
        return slab + slot_idx * slot_bytes;
    }

    // Returns an active slot covering [aligned_off, aligned_off + read_len), or SIZE_MAX.
    size_t find_slot_locked(size_t region_idx, uint64_t aligned_off, size_t read_len) const noexcept {
        for (size_t s = 0; s < used_count; ++s) {
            const slot_info & info = slots[s];
            if (info.state != slot_state::empty &&
                info.region_idx == region_idx &&
                info.aligned_off <= aligned_off &&
                info.read_len >= read_len &&
                (aligned_off - info.aligned_off) <= uint64_t(info.read_len - read_len)) {
                return s;
            }
        }
        return SIZE_MAX;
    }

    bool queue_slot_locked(
            size_t   region_idx,
            int      fd,
            uint64_t aligned_off,
            size_t   read_len,
            size_t & out_slot_idx) noexcept {
        if (used_count >= n_slots || read_len > slot_bytes) {
            return false;
        }
        const size_t s = used_count;
        const io::read_range range{ fd, aligned_off, read_len };
        if (!ring_queue_locked(range, slot_ptr_locked(s), uint64_t(s))) {
            return false;
        }
        slots[s] = { slot_state::inflight, region_idx, aligned_off, read_len, 0 };
        ++used_count;
        ++inflight_count;
        ++stats.direct_reads;
        out_slot_idx = s;
        return true;
    }

    void flush_queued_locked(unsigned queued) noexcept {
        if (queued == 0) {
            return;
        }
        if (!ring_submit_locked(queued)) {
            ring_drain_locked();
        }
    }

    bool compute_sub_offset_locked(
            const region_state & reg,
            const ggml_tensor *  table,
            uint64_t &           out_sub) const noexcept {
        if (!table || !table->data || !reg.desc.data) {
            out_sub = reg.desc.sub_offset;
            return true;
        }
        const uintptr_t r_base  = reinterpret_cast<uintptr_t>(reg.desc.data);
        const uintptr_t t_base  = reinterpret_cast<uintptr_t>(table->data);
        const size_t    t_bytes = ggml_nbytes(table);
        if (t_base < r_base) {
            return false;
        }
        const uint64_t sub = uint64_t(t_base - r_base);
        if (sub > reg.desc.bytes || uint64_t(t_bytes) > reg.desc.bytes - sub) {
            return false;
        }
        out_sub = sub;
        return true;
    }

    static bool is_in_warm_range(
            uint64_t warm_begin,
            uint64_t warm_end,
            uint64_t reg_off,
            size_t   row_bytes) noexcept {
        return warm_end > warm_begin &&
               reg_off >= warm_begin &&
               reg_off <= warm_end &&
               uint64_t(row_bytes) <= warm_end - reg_off;
    }

    bool is_fully_warm_locked(const region_state & reg, uint64_t warmed) const noexcept {
        if (warmed == 0) {
            return false;
        }
        return reg.warmable_bytes > 0 ? (warmed >= reg.warmable_bytes) : (warmed >= reg.desc.bytes);
    }

    void convert_from_mmap(
            const ggml_tensor * table,
            ggml_to_float_t     to_float,
            int32_t             row,
            float *             dst_row) noexcept {
        if (table->data) {
            const auto * src = static_cast<const uint8_t *>(table->data) + size_t(row) * table->nb[1];
            convert_row_to_f32(table->type, to_float, table->ne[0], src, dst_row);
        } else {
            std::memset(dst_row, 0, size_t(table->ne[0]) * sizeof(float));
        }
    }

    void emit_rows_from_slots(
            const ggml_tensor *        table,
            ggml_to_float_t            to_float,
            size_t                     row_bytes,
            float *                    dst,
            size_t                     dst_row_elems,
            const std::vector<hit_row> & list) noexcept {
        for (const auto & item : list) {
            const slot_info & s = slots[item.slot_idx];
            float * out = dst + item.out_idx * dst_row_elems;
            if (s.state == slot_state::completed &&
                s.res >= 0 &&
                uint64_t(s.res) >= uint64_t(item.in_slot_off) + uint64_t(row_bytes)) {
                convert_row_to_f32(
                    table->type, to_float, table->ne[0],
                    slot_ptr_locked(item.slot_idx) + item.in_slot_off, out);
            } else {
                ++stats.fallback_rows;
                convert_from_mmap(table, to_float, item.row, out);
            }
        }
    }
};

ple_reader::ple_reader(
        std::vector<ple_reader_region> regions,
        warmed_query_fn                warmed_fn,
        void *                         warmed_ctx,
        unsigned                       depth)
    : impl_(std::make_unique<impl>(this, std::move(regions), warmed_fn, warmed_ctx, depth)) {}

ple_reader::~ple_reader() = default;

void ple_reader::set_warmed_query(warmed_query_fn warmed_fn, void * warmed_ctx) noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->warmed_fn  = warmed_fn;
    impl_->warmed_ctx = warmed_ctx;
}

void ple_reader::set_warming_query(warming_query_fn warming_fn, void * warming_ctx) noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->warming_fn  = warming_fn;
    impl_->warming_ctx = warming_ctx;
}

void ple_reader::set_region_warm_rel_start(size_t region_idx, uint64_t warm_rel_start) noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (region_idx < impl_->regions.size()) {
        impl_->regions[region_idx].desc.warm_rel_start = warm_rel_start;
    }
}

void ple_reader::set_region_table_hint(size_t region_idx, const ggml_tensor * table) noexcept {
    if (!table) {
        return;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (region_idx >= impl_->regions.size()) {
        return;
    }
    auto & reg = impl_->regions[region_idx];
    uint64_t sub = 0;
    if (!impl_->compute_sub_offset_locked(reg, table, sub)) {
        return;
    }
    reg.desc.sub_offset = sub;
    reg.desc.row_bytes  = ggml_row_size(table->type, table->ne[0]);
    reg.desc.n_rows     = table->ne[1];
}

size_t ple_reader::find_region(const ggml_tensor * table) const noexcept {
    if (!table || !table->data) {
        return SIZE_MAX;
    }
    const uintptr_t t_base  = reinterpret_cast<uintptr_t>(table->data);
    const size_t    t_bytes = ggml_nbytes(table);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    for (size_t i = 0; i < impl_->regions.size(); ++i) {
        const auto & d = impl_->regions[i].desc;
        if (!d.data || d.bytes == 0) {
            continue;
        }
        const uintptr_t r_base = reinterpret_cast<uintptr_t>(d.data);
        if (t_base >= r_base &&
            uint64_t(t_base - r_base) <= d.bytes &&
            uint64_t(t_bytes) <= d.bytes - uint64_t(t_base - r_base)) {
            return i;
        }
    }
    return SIZE_MAX;
}

bool ple_reader::supports_tensor(const ggml_tensor * table) noexcept {
    if (!table || table->ne[0] <= 0 || table->ne[1] <= 0) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(table->type, table->ne[0]);
    if (row_bytes == 0 || table->nb[1] != row_bytes) {
        return false;
    }
    if (table->type == GGML_TYPE_F32) {
        return true;
    }
    const auto * traits = ggml_get_type_traits(table->type);
    return traits != nullptr && traits->to_float != nullptr;
}

bool ple_reader::is_direct_available(size_t region_idx) const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (region_idx >= impl_->regions.size() || impl_->ring_failed) {
        return false;
    }
    return !impl_->regions[region_idx].unavailable;
}

bool ple_reader::is_direct_active(size_t region_idx) const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (region_idx >= impl_->regions.size()) {
        return false;
    }
    return impl_->regions[region_idx].fd >= 0 && impl_->ring_active_locked();
}

void * ple_reader::region_op_context(size_t region_idx) noexcept {
    // op_ctxs is sized once in the constructor and never reallocated.
    if (region_idx >= impl_->op_ctxs.size()) {
        return nullptr;
    }
    return &impl_->op_ctxs[region_idx];
}

void ple_reader::ggml_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    const auto * ctx   = static_cast<const op_context *>(userdata);
    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * rows  = dst->src[1];
    GGML_ASSERT(ctx != nullptr && ctx->reader != nullptr);
    GGML_ASSERT(table != nullptr && rows != nullptr);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && rows->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->ne[0] == table->ne[0]);
    const size_t count         = size_t(ggml_nelements(rows));
    const size_t dst_row_elems = size_t(dst->nb[1] / sizeof(float));
    ctx->reader->gather_f32(
        table, ctx->region_idx,
        static_cast<const int32_t *>(rows->data), count,
        static_cast<float *>(dst->data), dst_row_elems);
}

bool ple_reader::submit_async(size_t region_idx, const int32_t * rows, size_t count) {
    if (!rows || count == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (region_idx >= impl_->regions.size() || impl_->is_warming_locked()) {
        return false;
    }
    auto & reg = impl_->regions[region_idx];
    const size_t   row_bytes = reg.desc.row_bytes;
    const int64_t  n_rows    = reg.desc.n_rows;
    const uint64_t sub_off   = reg.desc.sub_offset;
    if (row_bytes == 0 || n_rows <= 0) {
        return false;
    }

    const uint64_t warmed     = impl_->query_warmed_locked(region_idx);
    const uint64_t warm_begin = reg.desc.warm_rel_start;
    const uint64_t warm_end   = (warmed > UINT64_MAX - warm_begin) ? UINT64_MAX : (warm_begin + warmed);
    const bool     fully_warm = impl_->is_fully_warm_locked(reg, warmed);
    if (fully_warm && warm_begin == 0 && warm_end >= reg.desc.bytes) {
        return true;
    }
#if defined(__linux__) || defined(__APPLE__)
    const bool check_residency = (warmed > 0 && !fully_warm && reg.desc.data != nullptr);
    residency_cache rcache;
#endif

    // Scan lazily: avoid opening direct fd or initializing ring if every row is warm.
    size_t first_cold = count;
    for (size_t i = 0; i < count; ++i) {
        const int32_t r = rows[i];
        if (r < 0 || r >= n_rows) {
            continue;
        }
        const uint64_t reg_off = sub_off + uint64_t(r) * uint64_t(row_bytes);
        if (reg_off > reg.desc.bytes || uint64_t(row_bytes) > reg.desc.bytes - reg_off) {
            continue;
        }
        bool warm = impl::is_in_warm_range(warm_begin, warm_end, reg_off, row_bytes);
#if defined(__linux__) || defined(__APPLE__)
        if (warm && check_residency) {
            const auto * ptr = static_cast<const uint8_t *>(reg.desc.data) + reg_off;
            warm = rcache.row_resident(ptr, row_bytes, impl_->os_page);
        }
#endif
        if (!warm) {
            first_cold = i;
            break;
        }
    }
    if (first_cold == count) {
        return true;
    }

    if (impl_->ring_failed || reg.unavailable) {
        return false;
    }
    if (!impl_->ensure_region_open_locked(region_idx)) {
        return false;
    }
    const size_t io_align = reg.io_align;
    if (row_bytes > SIZE_MAX - (io_align - 1)) {
        return false;
    }
    const size_t needed_slot = align_up_sz(row_bytes + io_align - 1, io_align);
    if (!impl_->ensure_ring_locked(needed_slot, io_align)) {
        return false;
    }

    impl_->poll_completions_locked();

    unsigned queued = 0;
    for (size_t i = first_cold; i < count && impl_->used_count < impl_->n_slots; ++i) {
        const int32_t r = rows[i];
        if (r < 0 || r >= n_rows) {
            continue;
        }
        const uint64_t reg_off = sub_off + uint64_t(r) * uint64_t(row_bytes);
        if (reg_off > reg.desc.bytes || uint64_t(row_bytes) > reg.desc.bytes - reg_off) {
            continue;
        }
        if (i != first_cold) {
            bool warm = impl::is_in_warm_range(warm_begin, warm_end, reg_off, row_bytes);
#if defined(__linux__) || defined(__APPLE__)
            if (warm && check_residency) {
                const auto * ptr = static_cast<const uint8_t *>(reg.desc.data) + reg_off;
                warm = rcache.row_resident(ptr, row_bytes, impl_->os_page);
            }
#endif
            if (warm) {
                continue;
            }
        }
        const uint64_t file_off    = reg.desc.file_offset + reg_off;
        const uint64_t aligned_off = align_down_u64(file_off, io_align);
        const uint64_t span        = (file_off - aligned_off) + uint64_t(row_bytes);
        const size_t   read_len    = size_t(align_up_u64(span, io_align));
        if (impl_->find_slot_locked(region_idx, aligned_off, read_len) != SIZE_MAX) {
            continue;
        }
        size_t slot_idx = 0;
        if (!impl_->queue_slot_locked(region_idx, reg.fd, aligned_off, read_len, slot_idx)) {
            break;
        }
        ++queued;
    }
    impl_->flush_queued_locked(queued);
    return true;
}

void ple_reader::gather_f32(
        const ggml_tensor * table,
        size_t              region_idx,
        const int32_t *     rows,
        size_t              count,
        float *             dst,
        size_t              dst_row_elems) {
    if (!table || !rows || !dst || count == 0) {
        return;
    }
    const ggml_to_float_t to_float = (table->type == GGML_TYPE_F32)
        ? nullptr
        : ggml_get_type_traits(table->type)->to_float;
    GGML_ASSERT(table->type == GGML_TYPE_F32 || to_float != nullptr);

    const size_t  row_bytes = ggml_row_size(table->type, table->ne[0]);
    const int64_t n_rows    = table->ne[1];
    GGML_ASSERT(dst_row_elems >= size_t(table->ne[0]));

    std::lock_guard<std::mutex> lock(impl_->mutex);

    auto fallback_all = [&]() noexcept {
        for (size_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            GGML_ASSERT(r >= 0 && r < n_rows);
            impl_->convert_from_mmap(table, to_float, r, dst + i * dst_row_elems);
            ++impl_->stats.fallback_rows;
        }
        if (impl_->used_count > 0) {
            impl_->clear_all_slots_locked();
        }
    };

    if (region_idx >= impl_->regions.size() || row_bytes == 0 || table->nb[1] != row_bytes ||
            impl_->is_warming_locked()) {
        fallback_all();
        return;
    }

    auto & reg = impl_->regions[region_idx];
    uint64_t sub_off = 0;
    if (!impl_->compute_sub_offset_locked(reg, table, sub_off)) {
        fallback_all();
        return;
    }
    // Remember layout hints so subsequent submit_async() calls work without explicit priming.
    if (reg.desc.row_bytes == 0) {
        reg.desc.sub_offset = sub_off;
        reg.desc.row_bytes  = row_bytes;
        reg.desc.n_rows     = n_rows;
    }

    const uint64_t warmed     = impl_->query_warmed_locked(region_idx);
    const uint64_t warm_begin = reg.desc.warm_rel_start;
    const uint64_t warm_end   = (warmed > UINT64_MAX - warm_begin) ? UINT64_MAX : (warm_begin + warmed);
    const bool     fully_warm = impl_->is_fully_warm_locked(reg, warmed);

    // Fast path: entire region is warmed and no leftover async I/O.
    if (fully_warm && warm_begin == 0 && warm_end >= reg.desc.bytes && table->data != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            const int32_t r = rows[i];
            GGML_ASSERT(r >= 0 && r < n_rows);
            impl_->convert_from_mmap(table, to_float, r, dst + i * dst_row_elems);
        }
        impl_->stats.warm_rows += count;
        if (impl_->used_count > 0) {
            impl_->clear_all_slots_locked();
        }
        return;
    }

#if defined(__linux__) || defined(__APPLE__)
    const bool check_residency = (warmed > 0 && !fully_warm && table->data != nullptr);
    residency_cache rcache;
#endif

    impl_->hits.clear();
    impl_->misses.clear();

    const bool has_existing_slots = impl_->used_count > 0;
    size_t io_align = reg.fd >= 0 ? reg.io_align : k_min_io_align;
    bool direct_checked = false;
    bool direct_ok = false;

    auto ensure_direct = [&]() noexcept -> bool {
        if (direct_checked) {
            return direct_ok;
        }
        direct_checked = true;
        if (impl_->ring_failed || reg.unavailable) {
            return false;
        }
        if (!impl_->ensure_region_open_locked(region_idx)) {
            return false;
        }
        io_align = reg.io_align;
        if (row_bytes > SIZE_MAX - (io_align - 1)) {
            return false;
        }
        const size_t needed_slot = align_up_sz(row_bytes + io_align - 1, io_align);
        direct_ok = impl_->ensure_ring_locked(needed_slot, io_align);
        return direct_ok;
    };

    for (size_t i = 0; i < count; ++i) {
        const int32_t r = rows[i];
        GGML_ASSERT(r >= 0 && r < n_rows);
        const uint64_t reg_off = sub_off + uint64_t(r) * uint64_t(row_bytes);
        if (table->data != nullptr &&
            impl::is_in_warm_range(warm_begin, warm_end, reg_off, row_bytes)) {
            bool resident = true;
#if defined(__linux__) || defined(__APPLE__)
            if (check_residency) {
                const auto * ptr = static_cast<const uint8_t *>(table->data) + size_t(r) * table->nb[1];
                resident = rcache.row_resident(ptr, row_bytes, impl_->os_page);
                if (!resident) {
                    ++impl_->stats.evicted_rows;
                }
            }
#endif
            if (resident) {
                impl_->convert_from_mmap(table, to_float, r, dst + i * dst_row_elems);
                ++impl_->stats.warm_rows;
                continue;
            }
        }

        ++impl_->stats.cold_rows;

        if (!ensure_direct() || reg_off > reg.desc.bytes || uint64_t(row_bytes) > reg.desc.bytes - reg_off) {
            impl_->convert_from_mmap(table, to_float, r, dst + i * dst_row_elems);
            ++impl_->stats.fallback_rows;
            continue;
        }

        const uint64_t file_off    = reg.desc.file_offset + reg_off;
        const uint64_t aligned_off = align_down_u64(file_off, io_align);
        const uint64_t span        = (file_off - aligned_off) + uint64_t(row_bytes);
        const size_t   read_len    = size_t(align_up_u64(span, io_align));

        if (has_existing_slots) {
            const size_t slot_idx = impl_->find_slot_locked(region_idx, aligned_off, read_len);
            if (slot_idx != SIZE_MAX) {
                const size_t in_slot = size_t(file_off - impl_->slots[slot_idx].aligned_off);
                impl_->hits.push_back({ i, r, slot_idx, in_slot });
                ++impl_->stats.async_hits;
                continue;
            }
        }

        impl_->misses.push_back({ i, r, file_off, aligned_off, read_len });
    }

    // Consume any in-flight async hits, overlapping wave-0 misses into free slots before waiting.
    size_t miss_cursor = 0;
    if (!impl_->hits.empty()) {
        impl_->wave_rows.clear();
        unsigned queued = 0;
        while (miss_cursor < impl_->misses.size()) {
            const auto & m = impl_->misses[miss_cursor];
            const size_t existing = impl_->find_slot_locked(region_idx, m.aligned_off, m.read_len);
            if (existing != SIZE_MAX) {
                impl_->wave_rows.push_back({ m.out_idx, m.row, existing, size_t(m.file_off - impl_->slots[existing].aligned_off) });
                ++impl_->stats.dedup_hits;
                ++miss_cursor;
                continue;
            }
            if (impl_->used_count >= impl_->n_slots) {
                break;
            }
            size_t slot_idx = 0;
            if (!impl_->queue_slot_locked(region_idx, reg.fd, m.aligned_off, m.read_len, slot_idx)) {
                break;
            }
            impl_->wave_rows.push_back({ m.out_idx, m.row, slot_idx, size_t(m.file_off - m.aligned_off) });
            ++queued;
            ++miss_cursor;
        }
        impl_->flush_queued_locked(queued);
        impl_->ring_drain_locked();
        impl_->emit_rows_from_slots(table, to_float, row_bytes, dst, dst_row_elems, impl_->hits);
        impl_->emit_rows_from_slots(table, to_float, row_bytes, dst, dst_row_elems, impl_->wave_rows);
        impl_->clear_all_slots_locked();
    } else if (impl_->used_count > 0) {
        // Stale unreferenced slots from a discarded submit_async() batch.
        // If all misses fit into remaining free slots, overlap them with draining stale reads;
        // otherwise drain first to get full n_slots wave parallelism.
        const size_t free_slots = impl_->n_slots - impl_->used_count;
        if (!impl_->misses.empty() && impl_->misses.size() <= free_slots) {
            impl_->wave_rows.clear();
            unsigned queued = 0;
            while (miss_cursor < impl_->misses.size()) {
                const auto & m = impl_->misses[miss_cursor];
                const size_t existing = impl_->find_slot_locked(region_idx, m.aligned_off, m.read_len);
                if (existing != SIZE_MAX) {
                    impl_->wave_rows.push_back({ m.out_idx, m.row, existing, size_t(m.file_off - impl_->slots[existing].aligned_off) });
                    ++impl_->stats.dedup_hits;
                    ++miss_cursor;
                    continue;
                }
                size_t slot_idx = 0;
                if (!impl_->queue_slot_locked(region_idx, reg.fd, m.aligned_off, m.read_len, slot_idx)) {
                    break;
                }
                impl_->wave_rows.push_back({ m.out_idx, m.row, slot_idx, size_t(m.file_off - m.aligned_off) });
                ++queued;
                ++miss_cursor;
            }
            impl_->flush_queued_locked(queued);
            impl_->ring_drain_locked();
            impl_->emit_rows_from_slots(table, to_float, row_bytes, dst, dst_row_elems, impl_->wave_rows);
        }
        impl_->clear_all_slots_locked();
    }

    // Drain remaining cold misses in parallel QD = n_slots waves with intra-wave sector dedup.
    while (miss_cursor < impl_->misses.size()) {
        impl_->wave_rows.clear();
        unsigned queued = 0;
        const size_t start_cursor = miss_cursor;
        while (miss_cursor < impl_->misses.size()) {
            const auto & m = impl_->misses[miss_cursor];
            const size_t existing = impl_->find_slot_locked(region_idx, m.aligned_off, m.read_len);
            if (existing != SIZE_MAX) {
                impl_->wave_rows.push_back({ m.out_idx, m.row, existing, size_t(m.file_off - impl_->slots[existing].aligned_off) });
                ++impl_->stats.dedup_hits;
                ++miss_cursor;
                continue;
            }
            if (impl_->used_count >= impl_->n_slots) {
                break;
            }
            size_t slot_idx = 0;
            if (!impl_->queue_slot_locked(region_idx, reg.fd, m.aligned_off, m.read_len, slot_idx)) {
                break;
            }
            impl_->wave_rows.push_back({ m.out_idx, m.row, slot_idx, size_t(m.file_off - m.aligned_off) });
            ++queued;
            ++miss_cursor;
        }
        if (miss_cursor == start_cursor) {
            // Queue refused even the very first request in an empty ring: fall back for remainder.
            for (; miss_cursor < impl_->misses.size(); ++miss_cursor) {
                const auto & m = impl_->misses[miss_cursor];
                impl_->convert_from_mmap(table, to_float, m.row, dst + m.out_idx * dst_row_elems);
                ++impl_->stats.fallback_rows;
            }
            break;
        }
        impl_->flush_queued_locked(queued);
        impl_->ring_drain_locked();
        impl_->emit_rows_from_slots(table, to_float, row_bytes, dst, dst_row_elems, impl_->wave_rows);
        impl_->clear_all_slots_locked();
    }
}

void ple_reader::drain_inflight() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->clear_all_slots_locked();
}

ple_reader_stats ple_reader::stats() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

void ple_reader::reset_stats() noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stats = {};
}

const char * ple_reader::backend_name() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->backend_name_locked();
}

} // namespace ssd
