// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ssd {

struct ple_reader_region {
    std::string  path;
    uint64_t     file_offset    = 0;        // byte offset of the region start in `path`
    uint64_t     bytes          = 0;        // byte length of the mapped region
    const void * data           = nullptr;  // mmap base address (used for tensor matching & partial-warm residency check)
    uint64_t     sub_offset     = 0;        // optional default tensor offset within the region for submit_async()
    size_t       row_bytes      = 0;        // optional default row width hint for submit_async()
    int64_t      n_rows         = 0;        // optional default row count hint for submit_async()
    uint64_t     warm_rel_start = 0;        // region-relative byte offset where ple_warmer begins (page-aligned lead pad)
};

struct ple_reader_stats {
    uint64_t warm_rows     = 0; // rows read directly from warm mmap prefix (zero ring I/O)
    uint64_t cold_rows     = 0; // rows outside warm prefix or passively evicted
    uint64_t async_hits    = 0; // cold rows satisfied by an earlier submit_async() slot
    uint64_t direct_reads  = 0; // unique direct-I/O sector reads issued through read_ring
    uint64_t dedup_hits    = 0; // cold rows coalesced onto an already-queued/in-flight sector
    uint64_t fallback_rows = 0; // cold rows served via mmap fallback (open_direct/ring/IO error)
    uint64_t evicted_rows  = 0; // rows inside partially-warmed prefix found non-resident via mincore()
};

// Cross-OS parallel direct-I/O reader for cold rows of lazily mapped per-layer embedding (PLE)
// tables. Eliminates serialized QD=1 mmap hard faults and OS read-ahead amplification (32 KiB
// Windows / 16 KiB macOS) while serving warm prefix rows directly from `table->data` with zero
// syscalls. Supports overlapping async direct reads across MTP draft steps and decode loops.
//
// Lazily opens per-region direct file descriptors and initializes `ssd::io::read_ring` only on
// the first cold row, so fully-warmed tables open zero descriptors and spawn zero threads.
// Any open_direct / ring / read error falls back silently to `table->data` mmap.
class ple_reader {
public:
    using warmed_query_fn  = uint64_t (*)(void * ctx, size_t region_idx) noexcept;
    using warming_query_fn = bool (*)(void * ctx) noexcept;

    struct op_context {
        ple_reader * reader     = nullptr;
        size_t       region_idx = 0;
    };

    static constexpr unsigned default_depth  = 64;
    static constexpr size_t   max_slab_bytes = size_t(8) << 20; // 8 MiB aligned scratch cap

    explicit ple_reader(
        std::vector<ple_reader_region> regions,
        warmed_query_fn                warmed_fn  = nullptr,
        void *                         warmed_ctx = nullptr,
        unsigned                       depth      = default_depth);

    ~ple_reader();

    ple_reader(const ple_reader &) = delete;
    ple_reader & operator=(const ple_reader &) = delete;

    // Bind or update the warmed-bytes query callback (e.g. after ple_warmer is created).
    void set_warmed_query(warmed_query_fn warmed_fn, void * warmed_ctx) noexcept;

    // Optional lock-free hint indicating whether the background page-cache warmer is actively
    // streaming sequential reads. While true, submit_async()/gather_f32() defer to mmap reads so
    // early decode hits warm OS Standby/page-cache without contending with sequential warming.
    void set_warming_query(warming_query_fn warming_fn, void * warming_ctx) noexcept;

    // Update the region-relative lead pad for a region (must match ple_warmer::region_rel_start).
    void set_region_warm_rel_start(size_t region_idx, uint64_t warm_rel_start) noexcept;

    // Configure default tensor layout hints for submit_async() before the first gather_f32().
    void set_region_table_hint(size_t region_idx, const ggml_tensor * table) noexcept;

    // Locate the region covering [table->data, table->data + ggml_nbytes(table)), or SIZE_MAX.
    size_t find_region(const ggml_tensor * table) const noexcept;

    // True if `table` is a contiguous 2D row table convertible to F32 by gather_f32().
    static bool supports_tensor(const ggml_tensor * table) noexcept;

    // Direct async I/O targets small decode/verify batches where GGML_OP_GET_ROWS runs
    // single-threaded (outputs < 128 KiB in ggml-cpu) and avoids OS read-ahead amplification.
    // Larger prefill batches keep multi-threaded GGML_OP_GET_ROWS + OS prefetch advice so they
    // leverage all CPU threads and warm OS page-cache / Standby hits.
    static bool should_use_direct(int64_t n_tokens, int64_t n_rows, int64_t head_dim) noexcept {
        if (n_tokens <= 0 || n_tokens > 8 || n_rows <= 0 || head_dim <= 0) {
            return false;
        }
        constexpr uint64_t k_serial_get_rows_bytes = 128u << 10;
        const uint64_t row_f32_bytes = uint64_t(head_dim) * sizeof(float);
        return row_f32_bytes < k_serial_get_rows_bytes &&
               uint64_t(n_rows) <= (k_serial_get_rows_bytes - 1) / row_f32_bytes;
    }

    // True if direct I/O has not been disabled for `region_idx` (false if open_direct/ring failed).
    bool is_direct_available(size_t region_idx) const noexcept;

    // True if direct I/O descriptor is currently open and ring is initialized for `region_idx`.
    bool is_direct_active(size_t region_idx) const noexcept;

    // Stable pointer suitable as `userdata` for ggml_custom_4d(..., ple_reader::ggml_op, 1, ud).
    // Valid for the lifetime of this ple_reader.
    void * region_op_context(size_t region_idx) noexcept;

    // ggml_custom_op_t callback: src[0] = weight table, src[1] = I32 row indices, dst = F32 rows.
    static void ggml_op(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    // Non-blocking prefetch of cold rows into in-flight ring slots (up to depth).
    // Returns true if handled (all rows were warm, or cold rows were queued/deduplicated via
    // direct I/O). Returns false when direct I/O is unavailable so callers can fall back to
    // mmap prefetch advice without issuing redundant read-ahead on direct-read rows.
    bool submit_async(size_t region_idx, const int32_t * rows, size_t count);

    // Gather `count` rows of `table` into `dst` (stride `dst_row_elems` floats per row).
    // Warm rows convert straight from `table->data`; cold rows consume matching in-flight
    // async slots or execute parallel direct-I/O waves via read_ring; any error falls back
    // to `table->data`. Drains and clears the in-flight async table before returning.
    void gather_f32(
        const ggml_tensor * table,
        size_t              region_idx,
        const int32_t *     rows,
        size_t              count,
        float *             dst,
        size_t              dst_row_elems);

    // Wait for and discard all currently in-flight async reads.
    void drain_inflight();

    ple_reader_stats stats() const noexcept;
    void reset_stats() noexcept;

    // Name of the active ring backend ("io_uring", "ioring", "overlapped", "pool", or "none").
    const char * backend_name() const noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace ssd
