// SPDX-License-Identifier: Apache-2.0
#include "kv-backing.h"
#include "llama-impl.h"

#include "ggml-ssd/io/read-ring.h"
#if defined(__linux__)
#include "ggml-ssd/io/pool-ring.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <chrono>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#else
#include <fcntl.h>
#if defined(__linux__)
#include <linux/falloc.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ssd {

namespace {

constexpr size_t   k_max_bounce_bytes    = size_t(4) << 20;   // 4 MiB reusable aligned bounce buffer
constexpr unsigned k_async_ring_depth    = 32;                // io_uring / Windows IoRing queue depth
constexpr unsigned k_pool_ring_depth     = 16;                // pool_ring reader concurrency (macOS / fallback)
constexpr size_t   k_ring_min_sync_bytes = size_t(2) << 20;   // parallel read_ring threshold for sync read_direct
constexpr size_t   k_ring_warm_min_bytes = size_t(256) << 10; // sync read_direct threshold once ring is initialized
constexpr size_t   k_ring_chunk_kernel     = size_t(16) << 20; // 16 MiB chunks for io_uring / Windows IoRing (driver splits internally)
constexpr size_t   k_ring_chunk_pool_small = size_t(2) << 20;  // 2 MiB chunks for 2..16 MiB pool_ring parallel preads
constexpr size_t   k_ring_chunk_pool_large = size_t(4) << 20;  // 4 MiB chunks for > 16 MiB pool_ring parallel preads
constexpr unsigned k_max_chunk_retries   = 8;
constexpr uint64_t k_noop_async_token    = 1;

void noop_ring_completion(void *, const io::completion &) noexcept {}

size_t system_page_size() noexcept {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t ps = info.dwPageSize ? size_t(info.dwPageSize) : 4096;
#else
    const long ps_long = sysconf(_SC_PAGESIZE);
    const size_t ps = ps_long > 0 ? size_t(ps_long) : 4096;
#endif
    return std::max<size_t>(ps, 4096);
}

inline size_t align_down(size_t value, size_t align) noexcept {
    return value & ~(align - 1);
}

inline size_t align_up(size_t value, size_t align) noexcept {
    return (value + align - 1) & ~(align - 1);
}

#ifdef _WIN32

bool win_pread_exact(HANDLE handle, void * buffer, size_t bytes, uint64_t offset) noexcept {
    if (bytes == 0) {
        return true;
    }
    struct scoped_event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~scoped_event() {
            if (h) { CloseHandle(h); }
        }
    } ev;
    if (!ev.h) {
        return false;
    }

    auto * ptr = static_cast<uint8_t *>(buffer);
    size_t done = 0;
    while (done < bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - done, size_t(64) << 20));
        OVERLAPPED ov{};
        const uint64_t pos = offset + uint64_t(done);
        ov.Offset     = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent     = ev.h;
        ResetEvent(ev.h);

        const BOOL ok = ReadFile(handle, ptr + done, chunk, nullptr, &ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            return false;
        }
        DWORD transferred = 0;
        if (!GetOverlappedResult(handle, &ov, &transferred, TRUE) || transferred == 0) {
            return false;
        }
        done += size_t(transferred);
    }
    return true;
}

#else

bool pread_exact_fd(int fd, void * dst, size_t bytes, size_t offset) noexcept {
    auto * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < bytes) {
        // Cap per-call size at 1 GiB (macOS rejects > INT_MAX; Linux caps at ~2 GiB).
        const size_t chunk = std::min<size_t>(bytes - done, size_t(1) << 30);
        const ssize_t n = ::pread(fd, out + done, chunk, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += size_t(n);
    }
    return true;
}

bool pwrite_exact_fd(int fd, const void * src, size_t bytes, size_t offset) noexcept {
    const auto * in = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min<size_t>(bytes - done, size_t(1) << 30);
        const ssize_t n = ::pwrite(fd, in + done, chunk, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += size_t(n);
    }
    return true;
}

#endif

} // namespace

struct kv_backing::impl {
    void * address       = nullptr;
    size_t logical_bytes = 0;
    size_t alloc_bytes   = 0;
    size_t page_size     = 4096;
    size_t direct_align  = 4096;
    bool   direct_io     = false;
    bool   nocache       = false;

    std::mutex bounce_mutex;
    void * bounce_buf = nullptr;
    size_t bounce_cap = 0;

    // Async/parallel direct-read ring state guarded by reader_mutex (enforces single-owner contract
    // on ssd::io::read_ring; never held simultaneously with bounce_mutex).
    enum class ring_kind {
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

    struct async_op {
        uint64_t  token           = 0;
        size_t    offset          = 0;
        uint8_t * dst             = nullptr;
        size_t    bytes           = 0;
        size_t    next_off        = 0;
        size_t    chunk_size      = 0;
        size_t    done_bytes      = 0;
        size_t    inflight_chunks = 0;
        size_t    retry_chunks    = 0;
        size_t    page_start      = 0;
        size_t    page_len        = 0;
        bool      direct_ready    = false;
        bool      sync_done       = false;
        bool      ok              = true;
    };

    struct chunk_req {
        bool     active  = false;
        uint64_t token   = 0;
        size_t   rel_off = 0;
        size_t   len     = 0;
        unsigned retries = 0;
    };

    std::mutex reader_mutex;
    bool       ring_initialized = false;
    ring_kind  active_kind      = ring_kind::none;
    unsigned   ring_depth       = 0;
    size_t     active_chunks    = 0;
    uint64_t   next_token       = k_noop_async_token + 1;
    std::vector<chunk_req>                slots;
    std::deque<chunk_req>                 retry_queue;
    std::unordered_map<uint64_t, async_op> ops;
#if defined(__linux__)
    std::unique_ptr<io::linux_ring> linux_reader;
    std::unique_ptr<io::pool_ring>  pool_reader;
#elif defined(_WIN32)
    std::unique_ptr<io::win_ring>   win_reader;
#else
    std::unique_ptr<io::pool_ring>  pool_reader;
#endif
    std::atomic<bool>         ring_ready{false};
    std::atomic<const char *> ring_backend_name{"uninitialized"};
    std::atomic<bool>         clean_for_direct_read{true};
    std::atomic<bool>         page_cache_allowed{false};
    std::mutex                mode_mtx;
    std::atomic<uint64_t>     stat_async_reads{0};
    std::atomic<uint64_t>     stat_ring_sync_reads{0};
    std::atomic<uint64_t>     stat_ring_bytes{0};
    std::atomic<uint64_t>     stat_fallback_reads{0};
    std::atomic<uint64_t>     stat_flush_batches{0};
    std::atomic<uint64_t>     stat_flush_ranges{0};
    std::atomic<uint64_t>     stat_flush_bytes{0};
    std::atomic<uint64_t>     stat_file_syncs{0};

#ifdef _WIN32
    HANDLE file          = INVALID_HANDLE_VALUE;
    HANDLE direct_file   = INVALID_HANDLE_VALUE; // borrowed alias when direct_crt_fd >= 0
    int    direct_crt_fd = -1;                   // owns direct_file when >= 0; close ONLY via _close()
    HANDLE mapping       = nullptr;

    ~impl() {
        close_async_ring();
        if (bounce_buf) { _aligned_free(bounce_buf); }
        if (address) { UnmapViewOfFile(address); }
        if (mapping) { CloseHandle(mapping); }
        if (direct_crt_fd >= 0) {
            _close(direct_crt_fd);
            direct_crt_fd = -1;
            direct_file   = INVALID_HANDLE_VALUE;
        } else if (direct_file != INVALID_HANDLE_VALUE) {
            CloseHandle(direct_file);
        }
        if (file != INVALID_HANDLE_VALUE) { CloseHandle(file); }
    }
#else
    int file        = -1;
    int direct_file = -1; // companion O_DIRECT fd on Linux; -1 on macOS (F_NOCACHE is set on `file`)

    ~impl() {
        close_async_ring();
        if (bounce_buf) { std::free(bounce_buf); }
        if (address) { munmap(address, alloc_bytes); }
        if (direct_file >= 0) { close(direct_file); }
        if (file >= 0) { close(file); }
    }
#endif

    int ring_fd() const noexcept {
#if defined(__linux__)
        return (direct_io && direct_file >= 0) ? direct_file : -1;
#elif defined(_WIN32)
        return (direct_io && direct_crt_fd >= 0) ? direct_crt_fd : -1;
#else
        return file;
#endif
    }

    bool is_ring_aligned(size_t offset, const void * dst, size_t bytes) const noexcept {
        if (!dst || bytes == 0) {
            return false;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
#if defined(__linux__) || defined(_WIN32)
        const size_t align = std::max<size_t>(direct_align, size_t(4096));
        const size_t mask  = align - 1;
        return ((addr & mask) == 0) && ((offset & mask) == 0) && ((bytes & mask) == 0);
#else
        (void) offset;
        // pool_ring (ring_core::queue) requires 4096-byte aligned destination addresses even when
        // F_NOCACHE allows arbitrary file offsets and lengths.
        return (addr & size_t(4095)) == 0;
#endif
    }

    size_t choose_chunk_size(size_t bytes) const noexcept {
        if (bytes < k_ring_min_sync_bytes) {
            return bytes;
        }
        const bool is_kernel_ring =
#if defined(__linux__)
            active_kind == ring_kind::linux_uring;
#elif defined(_WIN32)
            active_kind == ring_kind::win;
#else
            false;
#endif
        const size_t target  = is_kernel_ring
            ? k_ring_chunk_kernel
            : (bytes <= (size_t(16) << 20) ? k_ring_chunk_pool_small : k_ring_chunk_pool_large);
        const size_t align   = std::max<size_t>(direct_align, size_t(4096));
        const size_t max_len = size_t(std::numeric_limits<int32_t>::max()) & ~(align - 1);
        const size_t aligned = std::min(align_up(target, align), max_len);
        return std::min(bytes, aligned);
    }

    bool ring_active_locked() const noexcept {
        return active_kind != ring_kind::none && ring_depth > 0;
    }

    uint64_t ring_pending_locked() const noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) { return linux_reader->pending(); }
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->pending(); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) { return win_reader->pending(); }
#else
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->pending(); }
#endif
        return 0;
    }

    result<void> ring_queue_locked(const io::read_range & src, void * dst, uint64_t tag) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) {
            return linux_reader->queue(src, dst, tag, /*fixed=*/false);
        }
        if (active_kind == ring_kind::pool && pool_reader) {
            return pool_reader->queue(src, dst, tag, /*fixed=*/false);
        }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) {
            return win_reader->queue(src, dst, tag, /*fixed=*/false);
        }
#else
        if (active_kind == ring_kind::pool && pool_reader) {
            return pool_reader->queue(src, dst, tag, /*fixed=*/false);
        }
#endif
        result<void> err;
        err.code = status::invalid;
        return err;
    }

    result<void> ring_submit_locked(unsigned count) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) { return linux_reader->submit(count); }
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->submit(count); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) { return win_reader->submit(count); }
#else
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->submit(count); }
#endif
        result<void> err;
        err.code = status::invalid;
        return err;
    }

    result<bool> ring_pop_locked(io::completion & cqe) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) { return linux_reader->pop(cqe); }
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->pop(cqe); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) { return win_reader->pop(cqe); }
#else
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->pop(cqe); }
#endif
        result<bool> err;
        err.code = status::invalid;
        return err;
    }

    result<void> ring_wait_locked() noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) { return linux_reader->wait(); }
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->wait(); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) { return win_reader->wait(); }
#else
        if (active_kind == ring_kind::pool && pool_reader) { return pool_reader->wait(); }
#endif
        result<void> err;
        err.code = status::invalid;
        return err;
    }

    void ring_drain_locked(void * ud, void (*cb)(void *, const io::completion &)) noexcept {
#if defined(__linux__)
        if (active_kind == ring_kind::linux_uring && linux_reader) { (void) linux_reader->drain(ud, cb); }
        else if (active_kind == ring_kind::pool && pool_reader) { (void) pool_reader->drain(ud, cb); }
#elif defined(_WIN32)
        if (active_kind == ring_kind::win && win_reader) { (void) win_reader->drain(ud, cb); }
#else
        if (active_kind == ring_kind::pool && pool_reader) { (void) pool_reader->drain(ud, cb); }
#endif
    }

    void ensure_ring_locked() noexcept {
        if (ring_initialized) {
            return;
        }
        ring_initialized = true;
        const char * name = "sync";
        unsigned depth = 0;

        try {
#if defined(__linux__)
            (void) k_pool_ring_depth;
            auto lr = std::make_unique<io::linux_ring>();
            if (lr->init(k_async_ring_depth, /*fixed=*/false)) {
                linux_reader = std::move(lr);
                active_kind  = ring_kind::linux_uring;
                depth        = k_async_ring_depth;
                name         = "io_uring";
            } else {
                auto pr = std::make_unique<io::pool_ring>();
                if (pr->init(k_pool_ring_depth, /*fixed=*/false)) {
                    pool_reader = std::move(pr);
                    active_kind = ring_kind::pool;
                    depth       = k_pool_ring_depth;
                    name        = "pool_ring";
                }
            }
#elif defined(_WIN32)
            (void) k_pool_ring_depth;
            if (direct_crt_fd >= 0) {
                auto wr = std::make_unique<io::win_ring>();
                if (wr->init(k_async_ring_depth, /*fixed=*/false)) {
                    name        = wr->backend_name();
                    win_reader  = std::move(wr);
                    active_kind = ring_kind::win;
                    depth       = k_async_ring_depth;
                }
            }
#else
            (void) k_async_ring_depth;
            auto pr = std::make_unique<io::pool_ring>();
            if (pr->init(k_pool_ring_depth, /*fixed=*/false)) {
                pool_reader = std::move(pr);
                active_kind = ring_kind::pool;
                depth       = k_pool_ring_depth;
                name        = "pool_ring";
            }
#endif
            if (depth > 0) {
                slots.assign(size_t(depth) * 2, chunk_req{});
                ring_depth = depth;
                ring_ready.store(true, std::memory_order_release);
            }
        } catch (...) {
            active_kind = ring_kind::none;
            ring_depth  = 0;
            slots.clear();
#if defined(__linux__)
            linux_reader.reset();
            pool_reader.reset();
#elif defined(_WIN32)
            win_reader.reset();
#else
            pool_reader.reset();
#endif
            name = "sync";
        }

        ring_backend_name.store(name, std::memory_order_release);
        LLAMA_LOG_INFO("[ssd_kv_reader] backend=%s depth=%u direct_io=%d align=%zu\n",
                name, ring_depth, direct_io ? 1 : 0, direct_align);
    }

    void close_async_ring() noexcept {
        std::lock_guard<std::mutex> lock(reader_mutex);
        if (ring_pending_locked() > 0) {
            ring_drain_locked(nullptr, noop_ring_completion);
        }
        const uint64_t n_async = stat_async_reads.load(std::memory_order_relaxed);
        const uint64_t n_sync  = stat_ring_sync_reads.load(std::memory_order_relaxed);
        if (ring_initialized && (n_async > 0 || n_sync > 0)) {
            const double mib  = double(stat_ring_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0);
            const double fmib = double(stat_flush_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0);
            LLAMA_LOG_INFO("[ssd_kv_reader] summary backend=%s async_reads=%llu ring_sync_reads=%llu fallback_reads=%llu ring_mib=%.2f flush_batches=%llu flush_ranges=%llu flush_mib=%.2f file_syncs=%llu\n",
                    ring_backend_name.load(std::memory_order_relaxed),
                    static_cast<unsigned long long>(n_async),
                    static_cast<unsigned long long>(n_sync),
                    static_cast<unsigned long long>(stat_fallback_reads.load(std::memory_order_relaxed)),
                    mib,
                    static_cast<unsigned long long>(stat_flush_batches.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(stat_flush_ranges.load(std::memory_order_relaxed)),
                    fmib,
                    static_cast<unsigned long long>(stat_file_syncs.load(std::memory_order_relaxed)));
        }
#if defined(__linux__)
        if (linux_reader) { linux_reader->close_ring(); linux_reader.reset(); }
        if (pool_reader)  { pool_reader->close_ring();  pool_reader.reset(); }
#elif defined(_WIN32)
        if (win_reader)   { win_reader->close_ring();   win_reader.reset(); }
#else
        if (pool_reader)  { pool_reader->close_ring();  pool_reader.reset(); }
#endif
        active_kind   = ring_kind::none;
        ring_depth    = 0;
        active_chunks = 0;
        slots.clear();
        retry_queue.clear();
        ops.clear();
        ring_ready.store(false, std::memory_order_release);
    }

    uint64_t alloc_token_locked() noexcept {
        uint64_t tok = next_token++;
        if (tok <= k_noop_async_token) {
            tok = k_noop_async_token + 1;
            next_token = tok + 1;
        }
        while (ops.find(tok) != ops.end()) {
            tok = next_token++;
            if (tok <= k_noop_async_token) {
                tok = k_noop_async_token + 1;
                next_token = tok + 1;
            }
        }
        return tok;
    }

    size_t find_free_slot_locked() const noexcept {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!slots[i].active) {
                return i;
            }
        }
        return slots.size();
    }

    void fail_and_drain_all_locked() noexcept {
        if (ring_pending_locked() > 0) {
            ring_drain_locked(nullptr, noop_ring_completion);
        }
        for (auto & sl : slots) {
            sl.active = false;
        }
        active_chunks = 0;
        retry_queue.clear();
        for (auto & kv : ops) {
            if (!kv.second.sync_done) {
                kv.second.ok              = false;
                kv.second.inflight_chunks = 0;
                kv.second.retry_chunks    = 0;
            }
        }
    }

    void pump_submit_locked(uint64_t prefer_token) noexcept {
        if (!ring_active_locked()) {
            return;
        }
        const int fd = ring_fd();
        if (fd < 0) {
            fail_and_drain_all_locked();
            return;
        }

        unsigned queued = 0;
        auto queue_one = [&](async_op & op, size_t rel_off, size_t len, unsigned retries) -> bool {
            const size_t sidx = find_free_slot_locked();
            if (sidx >= slots.size()) {
                return false;
            }
            const io::read_range range{fd, uint64_t(op.offset + rel_off), len};
            if (!ring_queue_locked(range, op.dst + rel_off, uint64_t(sidx))) {
                return false;
            }
            slots[sidx] = chunk_req{true, op.token, rel_off, len, retries};
            ++active_chunks;
            ++op.inflight_chunks;
            ++queued;
            return true;
        };

        // Drain queued retries first (dropping retries for already-failed or erased ops).
        while (!retry_queue.empty() && active_chunks < size_t(ring_depth)) {
            chunk_req r = retry_queue.front();
            retry_queue.pop_front();
            auto it = ops.find(r.token);
            if (it == ops.end()) {
                continue;
            }
            async_op & op = it->second;
            if (op.retry_chunks > 0) {
                --op.retry_chunks;
            }
            if (!op.ok || op.sync_done) {
                continue;
            }
            if (!queue_one(op, r.rel_off, r.len, r.retries)) {
                op.ok = false;
            }
        }

        auto queue_op_chunks = [&](async_op & op) {
            while (op.ok && !op.sync_done && op.next_off < op.bytes && active_chunks < size_t(ring_depth)) {
                const size_t len = std::min(op.chunk_size, op.bytes - op.next_off);
                if (!queue_one(op, op.next_off, len, 0)) {
                    op.ok = false;
                    break;
                }
                op.next_off += len;
            }
        };

        if (prefer_token != 0) {
            auto it = ops.find(prefer_token);
            if (it != ops.end()) {
                queue_op_chunks(it->second);
            }
        }
        if (active_chunks < size_t(ring_depth)) {
            for (auto & kv : ops) {
                if (kv.first == prefer_token) {
                    continue;
                }
                queue_op_chunks(kv.second);
                if (active_chunks >= size_t(ring_depth)) {
                    break;
                }
            }
        }

        if (queued > 0) {
            if (!ring_submit_locked(queued)) {
                fail_and_drain_all_locked();
            }
        }
    }

    void handle_completion_locked(const io::completion & cqe) noexcept {
        if (cqe.user_data >= slots.size()) {
            return;
        }
        chunk_req & sl = slots[size_t(cqe.user_data)];
        if (!sl.active) {
            return;
        }
        const chunk_req req = sl;
        sl.active = false;
        if (active_chunks > 0) {
            --active_chunks;
        }

        auto it = ops.find(req.token);
        if (it == ops.end()) {
            return;
        }
        async_op & op = it->second;
        if (op.inflight_chunks > 0) {
            --op.inflight_chunks;
        }

        if (cqe.res > 0) {
            const size_t got = static_cast<size_t>(cqe.res);
            if (got == req.len) {
                op.done_bytes += got;
            } else if (got < req.len) {
                op.done_bytes += got;
                const size_t rem_off = req.rel_off + got;
                const size_t rem_len = req.len - got;
                if (op.ok && req.retries < k_max_chunk_retries &&
                        is_ring_aligned(op.offset + rem_off, op.dst + rem_off, rem_len)) {
                    try {
                        retry_queue.push_back(chunk_req{true, req.token, rem_off, rem_len, req.retries + 1});
                        ++op.retry_chunks;
                    } catch (...) {
                        op.ok = false;
                    }
                } else {
                    op.ok = false;
                }
            } else {
                op.ok = false;
            }
        } else if ((cqe.res == -EINTR || cqe.res == -EAGAIN) && op.ok && req.retries < k_max_chunk_retries) {
            try {
                retry_queue.push_back(chunk_req{true, req.token, req.rel_off, req.len, req.retries + 1});
                ++op.retry_chunks;
            } catch (...) {
                op.ok = false;
            }
        } else {
            op.ok = false;
        }
    }

    static bool op_finished_locked(const async_op & op) noexcept {
        if (op.sync_done) {
            return true;
        }
        return op.inflight_chunks == 0 && op.retry_chunks == 0 && (!op.ok || op.next_off == op.bytes);
    }

    bool read_direct_sync(size_t offset, void * dst, size_t bytes, bool direct_ready) noexcept {
        const size_t page_start = align_down(offset, page_size);
        const size_t page_end   = std::min(alloc_bytes, align_up(offset + bytes, page_size));
        const size_t page_len   = page_end - page_start;
#if defined(__APPLE__)
        (void) direct_ready;
        const bool ok = pread_exact_fd(file, dst, bytes, offset);
        flush_and_evict_covering(page_start, page_len);
        return ok;
#elif defined(__linux__)
        if (direct_ready && direct_io && direct_file >= 0) {
            const size_t align = direct_align;
            const size_t mask  = align - 1;
            if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
                ((reinterpret_cast<uintptr_t>(dst) & mask) == 0)) {
                if (pread_exact_fd(direct_file, dst, bytes, offset)) {
                    return true;
                }
            }

            std::lock_guard<std::mutex> lock(bounce_mutex);
            void * bounce = ensure_bounce_locked(bytes + 2 * align);
            if (bounce && bounce_cap >= align) {
                auto * out = static_cast<uint8_t *>(dst);
                size_t done = 0;
                bool direct_ok = true;
                while (done < bytes) {
                    const size_t cur_off   = offset + done;
                    const size_t blk_start = align_down(cur_off, align);
                    const size_t head_pad  = cur_off - blk_start;
                    const size_t max_pay   = bounce_cap - head_pad;
                    const size_t pay       = std::min(bytes - done, max_pay);
                    const size_t blk_end   = align_up(cur_off + pay, align);
                    const size_t blk_len   = blk_end - blk_start;

                    if (!pread_exact_fd(direct_file, bounce, blk_len, blk_start)) {
                        direct_ok = false;
                        break;
                    }
                    std::memcpy(out + done, static_cast<const uint8_t *>(bounce) + head_pad, pay);
                    done += pay;
                }
                if (direct_ok) {
                    return true;
                }
            }
        }

        const bool ok = pread_exact_fd(file, dst, bytes, offset);
        (void) posix_fadvise(file, off_t(page_start), off_t(page_len), POSIX_FADV_DONTNEED);
        return ok;
#elif defined(_WIN32)
        if (direct_ready && direct_io && direct_file != INVALID_HANDLE_VALUE) {
            const size_t align = direct_align;
            const size_t mask  = align - 1;
            if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
                ((reinterpret_cast<uintptr_t>(dst) & mask) == 0)) {
                if (win_pread_exact(direct_file, dst, bytes, uint64_t(offset))) {
                    return true;
                }
            }

            std::lock_guard<std::mutex> lock(bounce_mutex);
            void * bounce = ensure_bounce_locked(bytes + 2 * align);
            if (bounce && bounce_cap >= align) {
                auto * out = static_cast<uint8_t *>(dst);
                size_t done = 0;
                bool direct_ok = true;
                while (done < bytes) {
                    const size_t cur_off   = offset + done;
                    const size_t blk_start = align_down(cur_off, align);
                    const size_t head_pad  = cur_off - blk_start;
                    const size_t max_pay   = bounce_cap - head_pad;
                    const size_t pay       = std::min(bytes - done, max_pay);
                    const size_t blk_end   = align_up(cur_off + pay, align);
                    const size_t blk_len   = blk_end - blk_start;

                    if (!win_pread_exact(direct_file, bounce, blk_len, uint64_t(blk_start))) {
                        direct_ok = false;
                        break;
                    }
                    std::memcpy(out + done, static_cast<const uint8_t *>(bounce) + head_pad, pay);
                    done += pay;
                }
                if (direct_ok) {
                    return true;
                }
            }
        }

        std::memcpy(dst, static_cast<const uint8_t *>(address) + offset, bytes);
        (void) VirtualUnlock(static_cast<uint8_t *>(address) + page_start, page_len);
        return true;
#else
        (void) direct_ready;
        (void) page_start;
        (void) page_len;
        return pread_exact_fd(file, dst, bytes, offset);
#endif
    }

    uint64_t begin_read_internal(size_t offset, void * dst, size_t bytes, bool direct_ready, bool count_async) noexcept {
        const size_t page_start = align_down(offset, page_size);
        const size_t page_end   = std::min(alloc_bytes, align_up(offset + bytes, page_size));
        const size_t page_len   = page_end - page_start;

        if (direct_ready && ring_fd() >= 0 && is_ring_aligned(offset, dst, bytes)) {
            std::lock_guard<std::mutex> lock(reader_mutex);
            ensure_ring_locked();
            if (ring_active_locked()) {
                try {
                    const uint64_t tok = alloc_token_locked();
                    async_op op{};
                    op.token        = tok;
                    op.offset       = offset;
                    op.dst          = static_cast<uint8_t *>(dst);
                    op.bytes        = bytes;
                    op.chunk_size   = choose_chunk_size(bytes);
                    op.page_start   = page_start;
                    op.page_len     = page_len;
                    op.direct_ready = direct_ready;
                    ops.emplace(tok, op);
                    pump_submit_locked(tok);
                    if (count_async) {
                        stat_async_reads.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        stat_ring_sync_reads.fetch_add(1, std::memory_order_relaxed);
                    }
                    return tok;
                } catch (...) {
                    // Fall through to synchronous direct/bounce path below.
                }
            }
        }

        const bool sync_ok = read_direct_sync(offset, dst, bytes, direct_ready);
        stat_fallback_reads.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(reader_mutex);
        try {
            const uint64_t tok = alloc_token_locked();
            async_op op{};
            op.token     = tok;
            op.sync_done = true;
            op.ok        = sync_ok;
            ops.emplace(tok, op);
            return tok;
        } catch (...) {
            return 0;
        }
    }

    void * ensure_bounce_locked(size_t need_bytes) noexcept {
        const size_t align = std::max<size_t>(direct_align, 4096);
        const size_t target = std::min<size_t>(k_max_bounce_bytes, std::max<size_t>(align, align_up(need_bytes, align)));
        if (bounce_buf && bounce_cap >= target) {
            return bounce_buf;
        }
        void * next = nullptr;
#ifdef _WIN32
        next = _aligned_malloc(target, align);
        if (!next) {
            return bounce_buf;
        }
        if (bounce_buf) { _aligned_free(bounce_buf); }
#else
        if (posix_memalign(&next, align, target) != 0 || !next) {
            return bounce_buf;
        }
        if (bounce_buf) { std::free(bounce_buf); }
#endif
        bounce_buf = next;
        bounce_cap = target;
        return bounce_buf;
    }

    // Flush any dirty mapped pages in page-aligned [page_start, page_start + page_len) to storage
    // and evict the range from the OS page cache so Direct I/O and mmap remain strictly coherent.
    void flush_and_evict_covering(size_t page_start, size_t page_len) noexcept {
        if (page_len == 0 || !address) {
            return;
        }
        auto * base = static_cast<uint8_t *>(address) + page_start;
#if defined(__linux__)
        (void) msync(base, page_len, MS_SYNC);
        (void) madvise(base, page_len, MADV_DONTNEED);
        (void) posix_fadvise(file, off_t(page_start), off_t(page_len), POSIX_FADV_DONTNEED);
#elif defined(__APPLE__)
        (void) msync(base, page_len, MS_SYNC | MS_INVALIDATE);
#elif defined(_WIN32)
        (void) FlushViewOfFile(base, page_len);
        (void) VirtualUnlock(base, page_len);
#else
        (void) msync(base, page_len, MS_SYNC);
        (void) madvise(base, page_len, MADV_DONTNEED);
#endif
    }

    // Flush dirty mapped pages in page-aligned [page_start, page_start + page_len) to storage
    // without forcing eviction of unrelated resident bytes.
    void flush_covering(size_t page_start, size_t page_len) noexcept {
        if (page_len == 0 || !address) {
            return;
        }
        auto * base = static_cast<uint8_t *>(address) + page_start;
#if defined(_WIN32)
        (void) FlushViewOfFile(base, page_len);
#else
        (void) msync(base, page_len, MS_SYNC);
#endif
    }
};

static std::runtime_error backing_error(const std::filesystem::path & directory,
        const char * operation, int error) {
#ifdef _WIN32
    const std::error_code code(error, std::system_category());
#else
    const std::error_code code(error, std::generic_category());
#endif
    return std::runtime_error("SSD-backed KV cache: " + std::string(operation) + " in '" +
        directory.u8string() + "': " + code.message() +
        ". Use a writable local SSD directory with enough free space for the entire KV cache.");
}

size_t kv_backing::alignment() noexcept {
    return system_page_size();
}

kv_backing::kv_backing(const std::filesystem::path & directory, size_t bytes) : pimpl(new impl) {
    if (!bytes) { throw std::invalid_argument("SSD-backed KV cache: mapping size must be positive"); }
    pimpl->logical_bytes = bytes;
    pimpl->page_size     = system_page_size();

#ifdef _WIN32
    pimpl->direct_align = 4096;
    if (bytes > size_t(std::numeric_limits<LONGLONG>::max()) - pimpl->page_size) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    static std::atomic<unsigned long long> next{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path created_path;
    for (int attempt = 0; attempt < 128; ++attempt) {
        const auto path = directory / ("chelaserver-kv-" + std::to_string(GetCurrentProcessId()) + "-" +
            std::to_string(stamp) + "-" + std::to_string(next.fetch_add(1)) + ".tmp");
        // Omit FILE_ATTRIBUTE_TEMPORARY (which instructs Windows Cache Manager to keep pages
        // resident in RAM aggressively) and FILE_FLAG_RANDOM_ACCESS on the mapped handle (which
        // suppresses clustering during adaptive CACHED-mode prefaults without reducing Direct I/O
        // eviction on VirtualUnlock); the companion unbuffered handle below retains both
        // FILE_FLAG_NO_BUFFERING and FILE_FLAG_RANDOM_ACCESS.
        pimpl->file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
            CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (pimpl->file != INVALID_HANDLE_VALUE) {
            created_path = path;
            break;
        }
        const DWORD error = GetLastError();
        if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS) {
            throw backing_error(directory, "cannot create a private temporary backing file", int(error));
        }
    }
    if (pimpl->file == INVALID_HANDLE_VALUE) {
        throw backing_error(directory, "cannot create a unique backing file", ERROR_FILE_EXISTS);
    }

    // Best-effort companion unbuffered read handle for Direct I/O bulk restore.
    // Writes stay on the coherent mapped view (flushed and trimmed in bounded chunks)
    // because Windows cannot purge active MapViewOfFile pages on non-cached WriteFile.
    HANDLE dh = CreateFileW(created_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (dh != INVALID_HANDLE_VALUE) {
        size_t sector = 4096;
#if _WIN32_WINNT >= 0x0602
        FILE_STORAGE_INFO storage_info{};
        if (GetFileInformationByHandleEx(dh, FileStorageInfo, &storage_info, sizeof(storage_info))) {
            const size_t reported = std::max<size_t>(
                storage_info.LogicalBytesPerSector,
                storage_info.PhysicalBytesPerSectorForAtomicity);
            if (reported > sector && (reported & (reported - 1)) == 0 && reported <= 65536) {
                sector = reported;
            }
        }
#endif
        pimpl->direct_file   = dh;
        // Wrap dh in a CRT fd so ssd::io::win_ring can recover it via ssd::platform::native_handle().
        // When _open_osfhandle succeeds, direct_crt_fd owns dh and ~impl() closes ONLY via _close().
        const int dfd = _open_osfhandle(reinterpret_cast<intptr_t>(dh), _O_RDONLY | _O_BINARY);
        if (dfd >= 0) {
            pimpl->direct_crt_fd = dfd;
        }
        pimpl->direct_align  = sector;
        pimpl->direct_io     = true;
        pimpl->nocache       = true;
    }

    const size_t effective_align = std::max(pimpl->page_size, pimpl->direct_align);
    if (bytes > size_t(std::numeric_limits<LONGLONG>::max()) - effective_align) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    pimpl->alloc_bytes = align_up(bytes, effective_align);

    FILE_ALLOCATION_INFO allocation{};
    allocation.AllocationSize.QuadPart = LONGLONG(pimpl->alloc_bytes);
    if (!SetFileInformationByHandle(pimpl->file, FileAllocationInfo, &allocation, sizeof(allocation))) {
        throw backing_error(directory, "cannot reserve disk space", int(GetLastError()));
    }
    LARGE_INTEGER end{};
    end.QuadPart = LONGLONG(pimpl->alloc_bytes);
    if (!SetFilePointerEx(pimpl->file, end, nullptr, FILE_BEGIN) || !SetEndOfFile(pimpl->file)) {
        throw backing_error(directory, "cannot set the backing file size", int(GetLastError()));
    }
    // Explicitly guarantee zero contents without touching the future mapped pages.
    // SetFileValidData must not be used: it can expose uninitialized disk contents.
    FILE_ZERO_DATA_INFORMATION zero{};
    zero.BeyondFinalZero.QuadPart = LONGLONG(pimpl->alloc_bytes);
    DWORD returned = 0;
    if (!DeviceIoControl(pimpl->file, FSCTL_SET_ZERO_DATA, &zero, sizeof(zero),
            nullptr, 0, &returned, nullptr)) {
        throw backing_error(directory, "cannot zero the backing file", int(GetLastError()));
    }
    FILE_STANDARD_INFO info{};
    if (!GetFileInformationByHandleEx(pimpl->file, FileStandardInfo, &info, sizeof(info))) {
        throw backing_error(directory, "cannot verify reserved disk space", int(GetLastError()));
    }
    if (info.AllocationSize.QuadPart < LONGLONG(pimpl->alloc_bytes)) {
        throw std::runtime_error("SSD-backed KV cache: backing file is not fully allocated; "
            "use an uncompressed, non-sparse local SSD directory");
    }
    pimpl->mapping = CreateFileMappingW(pimpl->file, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!pimpl->mapping) {
        throw backing_error(directory, "cannot create the shared file mapping", int(GetLastError()));
    }
    pimpl->address = MapViewOfFile(pimpl->mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, pimpl->alloc_bytes);
    if (!pimpl->address) {
        throw backing_error(directory, "cannot map the backing file", int(GetLastError()));
    }
#else
    if (bytes > size_t(std::numeric_limits<off_t>::max()) - pimpl->page_size) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    auto name = (directory / "chelaserver-kv-XXXXXX").string();
    std::vector<char> path(name.begin(), name.end());
    path.push_back('\0');
    pimpl->file = mkstemp(path.data()); // private mode 0600, exclusive creation
    if (pimpl->file < 0) { throw backing_error(directory, "cannot create a private backing file", errno); }
    if (fcntl(pimpl->file, F_SETFD, FD_CLOEXEC) == -1) {
        const int error = errno;
        unlink(path.data());
        throw backing_error(directory, "cannot protect the backing descriptor", error);
    }

#if defined(__linux__)
    // Open companion O_DIRECT descriptor BEFORE unlinking the path so both fds share the
    // exact same private anonymous inode with zero path exposure after unlink().
    // Filesystems without O_DIRECT (e.g. tmpfs) return EINVAL and degrade gracefully.
    pimpl->direct_align = 4096;
    {
        const int dfd = ::open(path.data(), O_RDWR | O_DIRECT | O_CLOEXEC | O_NOFOLLOW);
        if (dfd >= 0) {
            struct stat st_main{};
            struct stat st_dir{};
            if (fstat(pimpl->file, &st_main) == 0 && fstat(dfd, &st_dir) == 0 &&
                st_main.st_dev == st_dir.st_dev && st_main.st_ino == st_dir.st_ino) {
                size_t align = 4096;
#if defined(STATX_DIOALIGN)
                struct statx stx{};
                if (statx(dfd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
                    (stx.stx_mask & STATX_DIOALIGN) != 0) {
                    const size_t reported = std::max<size_t>(stx.stx_dio_mem_align, stx.stx_dio_offset_align);
                    if (reported >= 512 && reported <= 65536 && (reported & (reported - 1)) == 0) {
                        align = std::max(align, reported);
                    }
                }
#endif
                pimpl->direct_file  = dfd;
                pimpl->direct_align = align;
                pimpl->direct_io    = true;
                pimpl->nocache      = true;
            } else {
                close(dfd);
            }
        }
    }
#elif defined(__APPLE__)
    pimpl->direct_align = 1; // F_NOCACHE has no sector alignment restriction
#else
    pimpl->direct_align = pimpl->page_size;
#endif

    if (unlink(path.data()) != 0) {
        const int error = errno;
        throw backing_error(directory, "cannot unlink the temporary backing file", error);
    }

    const size_t effective_align = std::max(pimpl->page_size, pimpl->direct_align);
    if (bytes > size_t(std::numeric_limits<off_t>::max()) - effective_align) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    pimpl->alloc_bytes = align_up(bytes, effective_align);

#ifdef __APPLE__
    fstore_t store{};
    store.fst_flags = F_ALLOCATECONTIG | F_ALLOCATEALL;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_length = off_t(pimpl->alloc_bytes);
    if (fcntl(pimpl->file, F_PREALLOCATE, &store) == -1) {
        store.fst_flags = F_ALLOCATEALL;
        if (fcntl(pimpl->file, F_PREALLOCATE, &store) == -1) {
            throw backing_error(directory, "cannot reserve disk space", errno);
        }
    }
    if (store.fst_bytesalloc < off_t(pimpl->alloc_bytes)) {
        throw std::runtime_error("SSD-backed KV cache: filesystem did not reserve the entire backing file");
    }
#else
    const int allocated = posix_fallocate(pimpl->file, 0, off_t(pimpl->alloc_bytes));
    if (allocated) { throw backing_error(directory, "cannot reserve disk space", allocated); }
#endif
    // Extending a fresh POSIX file supplies zero bytes, including allocated but unwritten extents.
    if (ftruncate(pimpl->file, off_t(pimpl->alloc_bytes)) != 0) {
        throw backing_error(directory, "cannot set the backing file size", errno);
    }

#if defined(__APPLE__)
    // Bypass macOS Unified Buffer Cache (UBC) on positional reads/writes and disable speculative
    // sequential readahead so Tier-3 spilled KV never starves Metal or RAM expert caches.
    if (fcntl(pimpl->file, F_NOCACHE, 1) == 0) {
        pimpl->direct_io = true;
        pimpl->nocache   = true;
    }
    (void) fcntl(pimpl->file, F_RDAHEAD, 0);
#elif defined(__linux__)
    (void) posix_fadvise(pimpl->file, 0, 0, POSIX_FADV_RANDOM);
    // Probe one aligned block to confirm the filesystem actually executes O_DIRECT I/O
    // (some stacked filesystems accept open(O_DIRECT) but fail at I/O time with EINVAL).
    if (pimpl->direct_file >= 0) {
        void * probe = nullptr;
        if (posix_memalign(&probe, pimpl->direct_align, pimpl->direct_align) == 0 && probe) {
            const bool ok = pread_exact_fd(pimpl->direct_file, probe, pimpl->direct_align, 0);
            std::free(probe);
            if (!ok) {
                close(pimpl->direct_file);
                pimpl->direct_file = -1;
                pimpl->direct_io   = false;
                pimpl->nocache     = false;
            }
        }
    }
#endif

    void * address = mmap(nullptr, pimpl->alloc_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, pimpl->file, 0);
    if (address == MAP_FAILED) { throw backing_error(directory, "cannot map the backing file", errno); }
    pimpl->address = address;
    (void) madvise(pimpl->address, pimpl->alloc_bytes, MADV_RANDOM);
#endif
}

kv_backing::~kv_backing() = default;
void * kv_backing::data() const noexcept { return pimpl->address; }
size_t kv_backing::size() const noexcept { return pimpl->logical_bytes; }
size_t kv_backing::page_alignment() const noexcept { return std::max(pimpl->page_size, pimpl->direct_align); }
bool   kv_backing::is_direct_io() const noexcept {
    return pimpl->direct_io && !pimpl->page_cache_allowed.load(std::memory_order_acquire);
}
bool   kv_backing::is_hardware_direct_io() const noexcept { return pimpl->direct_io; }
bool   kv_backing::is_nocache() const noexcept {
    return pimpl->nocache && !pimpl->page_cache_allowed.load(std::memory_order_acquire);
}
bool   kv_backing::is_page_cache_allowed() const noexcept {
    return pimpl->page_cache_allowed.load(std::memory_order_acquire);
}
bool   kv_backing::set_page_cache_allowed(bool allow) noexcept {
    if (pimpl->page_cache_allowed.load(std::memory_order_acquire) == allow) {
        return false;
    }
    std::lock_guard<std::mutex> lock(pimpl->mode_mtx);
    const bool prev = pimpl->page_cache_allowed.load(std::memory_order_relaxed);
    if (prev == allow) {
        return false;
    }
#if defined(__APPLE__)
    if (pimpl->nocache && pimpl->file >= 0) {
        (void) fcntl(pimpl->file, F_NOCACHE, allow ? 0 : 1);
    }
#elif defined(__linux__)
    if (pimpl->address && pimpl->alloc_bytes > 0) {
        (void) madvise(pimpl->address, pimpl->alloc_bytes, allow ? MADV_NORMAL : MADV_RANDOM);
    }
    if (pimpl->file >= 0) {
        (void) posix_fadvise(pimpl->file, 0, 0, allow ? POSIX_FADV_NORMAL : POSIX_FADV_RANDOM);
    }
#endif
    pimpl->clean_for_direct_read.store(false, std::memory_order_release);
    pimpl->page_cache_allowed.store(allow, std::memory_order_release);
    return true;
}

bool kv_backing::contains(const void * ptr, size_t bytes, size_t * out_offset) const noexcept {
    if (!ptr || !pimpl->address) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(pimpl->address);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < base) {
        return false;
    }
    const size_t off = static_cast<size_t>(addr - base);
    if (off >= pimpl->logical_bytes || bytes > pimpl->logical_bytes - off) {
        return false;
    }
    if (out_offset) {
        *out_offset = off;
    }
    return true;
}

const char * kv_backing::async_backend_name() const noexcept {
    return pimpl->ring_backend_name.load(std::memory_order_acquire);
}

void kv_backing::mark_mmap_dirty() noexcept {
    pimpl->clean_for_direct_read.store(false, std::memory_order_release);
}

bool kv_backing::is_clean_for_direct_read() const noexcept {
    return pimpl->clean_for_direct_read.load(std::memory_order_acquire);
}

kv_backing::io_stats kv_backing::stats() const noexcept {
    io_stats out{};
    out.async_reads     = pimpl->stat_async_reads.load(std::memory_order_relaxed);
    out.ring_sync_reads = pimpl->stat_ring_sync_reads.load(std::memory_order_relaxed);
    out.ring_bytes      = pimpl->stat_ring_bytes.load(std::memory_order_relaxed);
    out.fallback_reads  = pimpl->stat_fallback_reads.load(std::memory_order_relaxed);
    out.flush_batches   = pimpl->stat_flush_batches.load(std::memory_order_relaxed);
    out.flush_ranges    = pimpl->stat_flush_ranges.load(std::memory_order_relaxed);
    out.flush_bytes     = pimpl->stat_flush_bytes.load(std::memory_order_relaxed);
    out.file_syncs      = pimpl->stat_file_syncs.load(std::memory_order_relaxed);
    return out;
}

bool kv_backing::finalize_dirty_evict() noexcept {
#if defined(_WIN32)
    if (pimpl->direct_io && pimpl->direct_file != INVALID_HANDLE_VALUE) {
        pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
        if (FlushFileBuffers(pimpl->file) == 0) {
            pimpl->clean_for_direct_read.store(false, std::memory_order_release);
            return false;
        }
    }
#endif
    pimpl->clean_for_direct_read.store(true, std::memory_order_release);
    return true;
}

bool kv_backing::flush_ranges(const byte_range * ranges, size_t count, bool evict, bool mark_clean) noexcept {
    if (!pimpl->address) {
        return false;
    }
    if (count == 0 || !ranges) {
        return mark_clean ? finalize_dirty_evict() : true;
    }

    const size_t ps = pimpl->page_size;
    std::vector<std::pair<size_t, size_t>> merged;
    try {
        merged.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const byte_range & r = ranges[i];
            if (r.bytes == 0) {
                continue;
            }
            if (r.offset > pimpl->logical_bytes || r.bytes > pimpl->logical_bytes - r.offset) {
                pimpl->clean_for_direct_read.store(false, std::memory_order_release);
                return false;
            }
            const size_t ps_start = align_down(r.offset, ps);
            const size_t ps_end   = std::min(pimpl->alloc_bytes, align_up(r.offset + r.bytes, ps));
            if (ps_end > ps_start) {
                merged.emplace_back(ps_start, ps_end);
            }
        }
    } catch (...) {
        pimpl->clean_for_direct_read.store(false, std::memory_order_release);
        return false;
    }

    if (merged.empty()) {
        return mark_clean ? finalize_dirty_evict() : true;
    }

    std::sort(merged.begin(), merged.end());
    size_t write_idx = 0;
    for (size_t i = 1; i < merged.size(); ++i) {
        if (merged[i].first <= merged[write_idx].second) {
            merged[write_idx].second = std::max(merged[write_idx].second, merged[i].second);
        } else {
            merged[++write_idx] = merged[i];
        }
    }
    merged.resize(write_idx + 1);

    size_t total_bytes = 0;
    for (const auto & span : merged) {
        total_bytes += (span.second - span.first);
    }
    pimpl->stat_flush_batches.fetch_add(1, std::memory_order_relaxed);
    pimpl->stat_flush_ranges.fetch_add(merged.size(), std::memory_order_relaxed);
    pimpl->stat_flush_bytes.fetch_add(total_bytes, std::memory_order_relaxed);

    auto * base = static_cast<uint8_t *>(pimpl->address);
    bool ok = true;

#if defined(_WIN32)
    for (const auto & span : merged) {
        if (!FlushViewOfFile(base + span.first, span.second - span.first)) {
            ok = false;
        }
    }
    if (pimpl->direct_io && pimpl->direct_file != INVALID_HANDLE_VALUE) {
        pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
        if (FlushFileBuffers(pimpl->file) == 0) {
            ok = false;
        }
    }
    if (evict) {
        for (const auto & span : merged) {
            (void) VirtualUnlock(base + span.first, span.second - span.first);
        }
    }
#elif defined(__linux__)
    if (merged.size() == 1) {
        const size_t len = merged[0].second - merged[0].first;
        if (msync(base + merged[0].first, len, MS_SYNC) != 0) {
            ok = false;
        }
    } else {
        // Kick off dirty writeback across all touched spans in parallel, then commit with one
        // fdatasync() instead of N serial msync(MS_SYNC) journal/NVMe flush barriers.
#if defined(SYNC_FILE_RANGE_WRITE)
        for (const auto & span : merged) {
            (void) sync_file_range(pimpl->file, static_cast<off_t>(span.first),
                                   static_cast<off_t>(span.second - span.first),
                                   SYNC_FILE_RANGE_WRITE);
        }
#endif
        int fds_rc = 0;
        do {
            fds_rc = ::fdatasync(pimpl->file);
        } while (fds_rc < 0 && errno == EINTR);
        if (fds_rc != 0) {
            for (const auto & span : merged) {
                if (msync(base + span.first, span.second - span.first, MS_SYNC) != 0) {
                    ok = false;
                }
            }
        }
    }
    if (evict) {
        for (const auto & span : merged) {
            const size_t len = span.second - span.first;
            (void) madvise(base + span.first, len, MADV_DONTNEED);
            (void) posix_fadvise(pimpl->file, off_t(span.first), off_t(len), POSIX_FADV_DONTNEED);
        }
    }
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
#elif defined(__APPLE__)
    const int flags = evict ? (MS_SYNC | MS_INVALIDATE) : MS_SYNC;
    for (const auto & span : merged) {
        if (msync(base + span.first, span.second - span.first, flags) != 0) {
            ok = false;
        }
    }
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
#else
    for (const auto & span : merged) {
        const size_t len = span.second - span.first;
        if (msync(base + span.first, len, MS_SYNC) != 0) {
            ok = false;
        }
        if (evict) {
            (void) madvise(base + span.first, len, MADV_DONTNEED);
        }
    }
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
#endif

    if (!ok) {
        pimpl->clean_for_direct_read.store(false, std::memory_order_release);
    } else if (mark_clean) {
        pimpl->clean_for_direct_read.store(true, std::memory_order_release);
    }
    return ok;
}

bool kv_backing::flush_for_direct_read(size_t offset, size_t bytes) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }
    const size_t page_start = align_down(offset, pimpl->page_size);
    const size_t page_end   = std::min(pimpl->alloc_bytes, align_up(offset + bytes, pimpl->page_size));
    const size_t page_len   = page_end - page_start;
    pimpl->stat_flush_batches.fetch_add(1, std::memory_order_relaxed);
    pimpl->stat_flush_ranges.fetch_add(1, std::memory_order_relaxed);
    pimpl->stat_flush_bytes.fetch_add(page_len, std::memory_order_relaxed);
#if defined(__APPLE__)
    pimpl->flush_covering(page_start, page_len);
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
    return true;
#elif defined(__linux__)
    pimpl->flush_and_evict_covering(page_start, page_len);
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
    return true;
#elif defined(_WIN32)
    // FlushViewOfFile is asynchronous on Windows; FlushFileBuffers guarantees mapped writes
    // have reached storage before unbuffered ReadFile(FILE_FLAG_NO_BUFFERING) reads from disk.
    pimpl->flush_covering(page_start, page_len);
    if (pimpl->direct_io && pimpl->direct_file != INVALID_HANDLE_VALUE) {
        pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
        return FlushFileBuffers(pimpl->file) != 0;
    }
    return true;
#else
    pimpl->flush_and_evict_covering(page_start, page_len);
    pimpl->stat_file_syncs.fetch_add(1, std::memory_order_relaxed);
    return true;
#endif
}

bool kv_backing::write_direct(size_t offset, const void * src, size_t bytes, bool already_flushed) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (!src || offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }

#if !defined(_WIN32)
    const size_t page_start = align_down(offset, pimpl->page_size);
    const size_t page_end   = std::min(pimpl->alloc_bytes, align_up(offset + bytes, pimpl->page_size));
    const size_t page_len   = page_end - page_start;
#endif

#if defined(__APPLE__)
    // Flush any dirty mapped pages in covering pages (preserving untouched bytes of partial pages)
    // and synchronously invalidate UBC pages before and after pwrite(). Even with F_NOCACHE=1,
    // XNU cluster_write_ext on an active MAP_SHARED mapping (or unaligned user pointer / fresh
    // APFS extent) can leave transient UBC pages unless synchronously invalidated with MS_SYNC.
    if (!already_flushed) {
        pimpl->flush_and_evict_covering(page_start, page_len);
    }
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#elif defined(__linux__)
    // Flush any dirty mmap pages (also ensuring unwritten extent conversions complete cleanly)
    // and drop page-cache entries before Direct I/O so mmap and O_DIRECT stay 100% coherent.
    if (!already_flushed) {
        pimpl->flush_and_evict_covering(page_start, page_len);
    }

    if (pimpl->direct_io && pimpl->direct_file >= 0) {
        const size_t align = pimpl->direct_align;
        const size_t mask  = align - 1;
        if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(src) & mask) == 0)) {
            if (pwrite_exact_fd(pimpl->direct_file, src, bytes, offset)) {
                return true;
            }
        }

        std::lock_guard<std::mutex> lock(pimpl->bounce_mutex);
        void * bounce = pimpl->ensure_bounce_locked(bytes + 2 * align);
        if (bounce && pimpl->bounce_cap >= align) {
            const auto * in = static_cast<const uint8_t *>(src);
            size_t done = 0;
            bool direct_ok = true;
            while (done < bytes) {
                const size_t cur_off   = offset + done;
                const size_t blk_start = align_down(cur_off, align);
                const size_t head_pad  = cur_off - blk_start;
                const size_t max_pay   = pimpl->bounce_cap - head_pad;
                const size_t pay       = std::min(bytes - done, max_pay);
                const size_t blk_end   = align_up(cur_off + pay, align);
                const size_t blk_len   = blk_end - blk_start;
                const size_t tail_pad  = blk_end - (cur_off + pay);

                if (head_pad > 0) {
                    if (!pread_exact_fd(pimpl->direct_file, bounce, align, blk_start)) {
                        direct_ok = false;
                        break;
                    }
                }
                if (tail_pad > 0) {
                    const size_t last_blk = blk_end - align;
                    if (head_pad == 0 || last_blk != blk_start) {
                        if (!pread_exact_fd(pimpl->direct_file,
                                static_cast<uint8_t *>(bounce) + (blk_len - align),
                                align, last_blk)) {
                            direct_ok = false;
                            break;
                        }
                    }
                }

                std::memcpy(static_cast<uint8_t *>(bounce) + head_pad, in + done, pay);
                if (!pwrite_exact_fd(pimpl->direct_file, bounce, blk_len, blk_start)) {
                    direct_ok = false;
                    break;
                }
                done += pay;
            }
            if (direct_ok) {
                return true;
            }
        }
    }

    // Graceful buffered fallback (e.g. tmpfs or filesystem refusing O_DIRECT).
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#elif defined(_WIN32)
    (void) already_flushed;
    // Windows cannot purge resident pages of an active MapViewOfFile section on non-cached
    // WriteFile(FILE_FLAG_NO_BUFFERING), so writing through a companion unbuffered handle would
    // leave stale bytes visible in the mapped view. Write coherently through the mapping in
    // bounded chunks, flushing and trimming each chunk from the working set immediately.
    const auto * in = static_cast<const uint8_t *>(src);
    auto * mapped   = static_cast<uint8_t *>(pimpl->address);
    size_t done = 0;
    while (done < bytes) {
        const size_t cur_off = offset + done;
        const size_t chunk   = std::min(bytes - done, k_max_bounce_bytes);
        std::memcpy(mapped + cur_off, in + done, chunk);
        const size_t cs = align_down(cur_off, pimpl->page_size);
        const size_t ce = std::min(pimpl->alloc_bytes, align_up(cur_off + chunk, pimpl->page_size));
        pimpl->flush_and_evict_covering(cs, ce - cs);
        done += chunk;
    }
    // FlushViewOfFile is asynchronous on Windows; require one FlushFileBuffers before direct reads.
    pimpl->clean_for_direct_read.store(false, std::memory_order_release);
    return true;
#else
    if (!already_flushed) {
        pimpl->flush_and_evict_covering(page_start, page_len);
    }
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#endif
}

bool kv_backing::zero_direct(size_t offset, size_t bytes) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }

#if defined(_WIN32)
    auto * mapped = static_cast<uint8_t *>(pimpl->address);
    size_t done = 0;
    while (done < bytes) {
        const size_t cur_off = offset + done;
        const size_t chunk   = std::min(bytes - done, k_max_bounce_bytes);
        std::memset(mapped + cur_off, 0, chunk);
        const size_t cs = align_down(cur_off, pimpl->page_size);
        const size_t ce = std::min(pimpl->alloc_bytes, align_up(cur_off + chunk, pimpl->page_size));
        pimpl->flush_and_evict_covering(cs, ce - cs);
        done += chunk;
    }
    // FlushViewOfFile is asynchronous on Windows; require one FlushFileBuffers before direct reads.
    pimpl->clean_for_direct_read.store(false, std::memory_order_release);
    return true;
#else
    const size_t page_start = align_down(offset, pimpl->page_size);
    const size_t page_end   = std::min(pimpl->alloc_bytes, align_up(offset + bytes, pimpl->page_size));
    const size_t page_len   = page_end - page_start;
    const size_t align      = std::max(pimpl->page_size, pimpl->direct_align);

    // Flush dirty mapped pages and drop OS page-cache entries once across the entire target range.
    pimpl->flush_and_evict_covering(page_start, page_len);

    auto write_zeros_range = [&](size_t z_off, size_t z_bytes) noexcept -> bool {
        if (z_bytes == 0) {
            return true;
        }
        const size_t buf_sz = std::min(k_max_bounce_bytes, std::max(align, align_up(z_bytes, align)));
        void * zbuf = nullptr;
        if (posix_memalign(&zbuf, align, buf_sz) != 0 || !zbuf) {
            return false;
        }
        std::memset(zbuf, 0, buf_sz);
        bool ok = true;
        size_t done = 0;
        while (done < z_bytes) {
            const size_t chunk = std::min(z_bytes - done, buf_sz);
#if defined(__APPLE__)
            if (!pwrite_exact_fd(pimpl->file, zbuf, chunk, z_off + done)) {
                ok = false;
                break;
            }
#else
            if (!write_direct(z_off + done, zbuf, chunk, /*already_flushed=*/true)) {
                ok = false;
                break;
            }
#endif
            done += chunk;
        }
        std::free(zbuf);
        return ok;
    };

#if defined(__linux__) && defined(FALLOC_FL_ZERO_RANGE) && defined(FALLOC_FL_KEEP_SIZE)
    const size_t mid_start = align_up(offset, align);
    const size_t mid_end   = align_down(offset + bytes, align);
    if (mid_end > mid_start) {
        const size_t mid_len = mid_end - mid_start;
        int rc = -1;
        do {
            rc = ::fallocate(pimpl->file, FALLOC_FL_ZERO_RANGE | FALLOC_FL_KEEP_SIZE,
                             off_t(mid_start), off_t(mid_len));
        } while (rc < 0 && errno == EINTR);
        if (rc == 0) {
            if (pimpl->address) {
                (void) madvise(static_cast<uint8_t *>(pimpl->address) + mid_start, mid_len, MADV_DONTNEED);
            }
            (void) posix_fadvise(pimpl->file, off_t(mid_start), off_t(mid_len), POSIX_FADV_DONTNEED);
            const bool head_ok = write_zeros_range(offset, mid_start - offset);
            const bool tail_ok = head_ok && write_zeros_range(mid_end, (offset + bytes) - mid_end);
            return tail_ok;
        }
    }
#endif

    const bool ok = write_zeros_range(offset, bytes);
#if defined(__APPLE__)
    pimpl->flush_and_evict_covering(page_start, page_len);
#endif
    return ok;
#endif
}

bool kv_backing::read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (!dst || offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }

    const bool direct_ready = already_flushed ? true : flush_for_direct_read(offset, bytes);
    const bool want_ring =
        direct_ready &&
        pimpl->ring_fd() >= 0 &&
        pimpl->is_ring_aligned(offset, dst, bytes) &&
        (bytes >= k_ring_min_sync_bytes ||
         (pimpl->ring_ready.load(std::memory_order_acquire) && bytes >= k_ring_warm_min_bytes));

    if (want_ring) {
        const uint64_t tok = pimpl->begin_read_internal(offset, dst, bytes, direct_ready, /*count_async=*/false);
        if (tok != 0) {
            return wait_read_direct(tok);
        }
    }

    return pimpl->read_direct_sync(offset, dst, bytes, direct_ready);
}

uint64_t kv_backing::begin_read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed) noexcept {
    if (!dst || offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return 0;
    }
    if (bytes == 0) {
        return k_noop_async_token;
    }
    const bool direct_ready = already_flushed ? true : flush_for_direct_read(offset, bytes);
    return pimpl->begin_read_internal(offset, dst, bytes, direct_ready, /*count_async=*/true);
}

bool kv_backing::wait_read_direct(uint64_t token) noexcept {
    if (token == 0) {
        return false;
    }
    if (token == k_noop_async_token) {
        return true;
    }

    impl::async_op done_op{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(pimpl->reader_mutex);
        auto it = pimpl->ops.find(token);
        if (it == pimpl->ops.end()) {
            return false;
        }
        found = true;

        while (!impl::op_finished_locked(it->second)) {
            if (!pimpl->ring_active_locked()) {
                it->second.ok              = false;
                it->second.inflight_chunks = 0;
                it->second.retry_chunks    = 0;
                break;
            }
            pimpl->pump_submit_locked(token);
            it = pimpl->ops.find(token);
            if (it == pimpl->ops.end() || impl::op_finished_locked(it->second)) {
                break;
            }

            bool popped_any = false;
            io::completion cqe{};
            for (;;) {
                const auto popped = pimpl->ring_pop_locked(cqe);
                if (!popped) {
                    pimpl->fail_and_drain_all_locked();
                    break;
                }
                if (!popped.value) {
                    break;
                }
                popped_any = true;
                pimpl->handle_completion_locked(cqe);
            }

            it = pimpl->ops.find(token);
            if (it == pimpl->ops.end() || impl::op_finished_locked(it->second)) {
                break;
            }
            if (popped_any) {
                pimpl->pump_submit_locked(token);
                it = pimpl->ops.find(token);
                if (it == pimpl->ops.end() || impl::op_finished_locked(it->second)) {
                    break;
                }
            }
            if (pimpl->active_chunks == 0) {
                // Defensive guard: avoid blocking in ring_wait with nothing in flight.
                pimpl->pump_submit_locked(token);
                it = pimpl->ops.find(token);
                if (it == pimpl->ops.end() || impl::op_finished_locked(it->second)) {
                    break;
                }
                if (pimpl->active_chunks == 0) {
                    it->second.ok           = false;
                    it->second.retry_chunks = 0;
                    break;
                }
            }
            if (!pimpl->ring_wait_locked()) {
                pimpl->fail_and_drain_all_locked();
                it = pimpl->ops.find(token);
                break;
            }
        }

        if (it != pimpl->ops.end()) {
            done_op = it->second;
            pimpl->ops.erase(it);
        } else {
            found = false;
        }
    }

    if (!found) {
        return false;
    }
    if (done_op.sync_done) {
        return done_op.ok;
    }
    if (done_op.ok && done_op.done_bytes == done_op.bytes) {
        pimpl->stat_ring_bytes.fetch_add(done_op.bytes, std::memory_order_relaxed);
#if defined(__APPLE__)
        // Synchronously invalidate any transient UBC pages populated by pool_ring pread()
        // on active MAP_SHARED APFS extents so XNU UBC residency stays deterministically 0.
        pimpl->flush_and_evict_covering(done_op.page_start, done_op.page_len);
#endif
        return true;
    }

    pimpl->stat_fallback_reads.fetch_add(1, std::memory_order_relaxed);
    return pimpl->read_direct_sync(done_op.offset, done_op.dst, done_op.bytes, done_op.direct_ready);
}

void kv_backing::evict_pages(size_t offset, size_t bytes, bool dirty) noexcept {
    if (bytes == 0 || !pimpl->address || offset >= pimpl->alloc_bytes) {
        return;
    }
    const size_t clamped = std::min(bytes, pimpl->alloc_bytes - offset);
    const size_t ps      = pimpl->page_size;

    const size_t flush_start = align_down(offset, ps);
    const size_t flush_end   = std::min(pimpl->alloc_bytes, align_up(offset + clamped, ps));
    const size_t evict_start = align_up(offset, ps);
    const size_t evict_end   = align_down(offset + clamped, ps);

    auto * base = static_cast<uint8_t *>(pimpl->address);

#if defined(__linux__)
    if (dirty && flush_end > flush_start) {
        (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
    }
    if (evict_end > evict_start) {
        const size_t evict_len = evict_end - evict_start;
        (void) madvise(base + evict_start, evict_len, MADV_DONTNEED);
        (void) posix_fadvise(pimpl->file, off_t(evict_start), off_t(evict_len), POSIX_FADV_DONTNEED);
    }
#elif defined(__APPLE__)
    // On Darwin/XNU writable MAP_SHARED mappings, MS_ASYNC | MS_INVALIDATE does not reliably
    // evict UBC pages synchronously; MS_SYNC | MS_INVALIDATE drops clean pages with zero writes
    // and flushes any dirty pages safely before invalidating so live data is never discarded.
    if (dirty && flush_end > flush_start && flush_start == evict_start && flush_end == evict_end) {
        (void) msync(base + evict_start, evict_end - evict_start, MS_SYNC | MS_INVALIDATE);
    } else {
        if (dirty && flush_end > flush_start) {
            (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
        }
        if (evict_end > evict_start) {
            (void) msync(base + evict_start, evict_end - evict_start, MS_SYNC | MS_INVALIDATE);
        }
    }
#elif defined(_WIN32)
    if (dirty && flush_end > flush_start) {
        (void) FlushViewOfFile(base + flush_start, flush_end - flush_start);
        pimpl->clean_for_direct_read.store(false, std::memory_order_release);
    }
    if (evict_end > evict_start) {
        (void) VirtualUnlock(base + evict_start, evict_end - evict_start);
    }
#else
    if (dirty && flush_end > flush_start) {
        (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
    }
    if (evict_end > evict_start) {
        (void) madvise(base + evict_start, evict_end - evict_start, MADV_DONTNEED);
    }
#endif
}

void kv_backing::prefault_ranges(const byte_range * ranges, size_t count, bool writable) noexcept {
    if (!ranges || count == 0 || !pimpl->address || pimpl->alloc_bytes == 0 || !is_page_cache_allowed()) {
        return;
    }
    const size_t ps = pimpl->page_size;
    std::vector<byte_range> work;
    size_t total_bytes = 0;
    try {
        work.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t offset = ranges[i].offset;
            const size_t bytes  = ranges[i].bytes;
            if (bytes == 0 || offset >= pimpl->alloc_bytes) {
                continue;
            }
            const size_t clamped = std::min(bytes, pimpl->alloc_bytes - offset);
            const size_t start = writable
                ? align_up(offset, ps)
                : align_down(offset, ps);
            const size_t end = writable
                ? align_down(offset + clamped, ps)
                : std::min(pimpl->alloc_bytes, align_up(offset + clamped, ps));
            if (end <= start) {
                continue;
            }
            work.push_back({ start, end - start });
            total_bytes += end - start;
        }
    } catch (...) {
        return;
    }
    if (work.empty()) {
        return;
    }

    auto * base = static_cast<uint8_t *>(pimpl->address);
    std::atomic<size_t> next_idx{0};
    std::atomic<bool>   any_touched{false};
    auto worker = [&]() noexcept {
        uint8_t sink = 0;
        bool local_touched = false;
        for (;;) {
            if (!pimpl->page_cache_allowed.load(std::memory_order_acquire)) {
                break;
            }
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= work.size()) {
                break;
            }
            const size_t end = work[idx].offset + work[idx].bytes;
            size_t pages = 0;
            for (size_t off = work[idx].offset; off < end; off += ps) {
                if ((pages & 63u) == 0 && !pimpl->page_cache_allowed.load(std::memory_order_acquire)) {
                    break;
                }
                volatile uint8_t * p = base + off;
                if (writable) {
                    *p = 0;
                } else {
                    sink ^= *p;
                }
                local_touched = true;
                ++pages;
            }
        }
        (void) sink;
        if (local_touched) {
            any_touched.store(true, std::memory_order_relaxed);
        }
    };

    constexpr size_t k_parallel_min_bytes = size_t(1) << 20;
    constexpr size_t k_max_workers        = 8;
    const size_t hw = std::max<size_t>(1u, size_t(std::thread::hardware_concurrency()));
    const size_t n_threads = (work.size() > 1 && total_bytes >= k_parallel_min_bytes)
        ? std::min(work.size(), std::min(hw, k_max_workers))
        : size_t(1);

    if (n_threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> workers;
        try {
            workers.reserve(n_threads - 1);
            for (size_t t = 1; t < n_threads; ++t) {
                workers.emplace_back(worker);
            }
        } catch (const std::system_error &) {
            // Drain any remaining ranges across already-started workers and the calling thread.
        } catch (const std::bad_alloc &) {
        }
        worker();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    if (writable && any_touched.load(std::memory_order_relaxed)) {
        mark_mmap_dirty();
    }
}

} // namespace ssd
