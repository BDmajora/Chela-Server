// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace ssd {

// A private, zero-filled temporary file mapping with OS page-cache governance and
// Direct I/O bulk transfer support. The file's disk space is reserved before mapping;
// creating the mapping does not fault in its pages.
class kv_backing {
public:
    kv_backing(const std::filesystem::path & directory, size_t bytes);
    ~kv_backing();

    kv_backing(const kv_backing &) = delete;
    kv_backing & operator=(const kv_backing &) = delete;

    // Minimum byte alignment for disjoint per-layer regions (max of OS page size and 4096).
    // Safe to call before constructing a kv_backing instance when laying out layer offsets.
    static size_t alignment() noexcept;

    void * data() const noexcept;
    size_t size() const noexcept;

    // Effective page / direct-I/O alignment for this backing instance (>= alignment()).
    size_t page_alignment() const noexcept;

    // True when bulk Direct I/O cache bypass is currently active on this backing
    // (hardware direct I/O available and adaptive OS page-cache caching is not enabled).
    bool is_direct_io() const noexcept;

    // True when the underlying descriptor/handle supports hardware Direct I/O cache bypass,
    // regardless of the current adaptive page-cache mode.
    bool is_hardware_direct_io() const noexcept;

    // True when page-cache bypass is currently enabled on the backing descriptor/handle.
    bool is_nocache() const noexcept;

    // Toggle adaptive OS page-cache residency for this backing (default false = strict Direct I/O).
    // On macOS toggles F_NOCACHE on the backing descriptor when supported. Marks the mapped view
    // dirty on every transition; callers switching true -> false must flush and evict active ranges
    // before issuing direct reads with already_flushed = true. Returns true if the mode changed.
    bool set_page_cache_allowed(bool allow) noexcept;

    // True when adaptive OS page-cache residency is currently enabled on this backing.
    bool is_page_cache_allowed() const noexcept;

    // Returns true when [ptr, ptr + bytes) falls within [data(), data() + size()).
    // When out_offset is non-null and true is returned, stores byte offset from data().
    bool contains(const void * ptr, size_t bytes, size_t * out_offset = nullptr) const noexcept;

    struct byte_range {
        size_t offset = 0;
        size_t bytes  = 0;
    };

    struct io_stats {
        uint64_t async_reads     = 0;
        uint64_t ring_sync_reads = 0;
        uint64_t ring_bytes      = 0;
        uint64_t fallback_reads  = 0;
        uint64_t flush_batches   = 0;
        uint64_t flush_ranges    = 0;
        uint64_t flush_bytes     = 0;
        uint64_t file_syncs      = 0;
    };

    // Name of the active async direct-read ring backend once initialized ("io_uring",
    // "pool_ring", "ioring", "overlapped", or "sync"), or "uninitialized" beforehand.
    const char * async_backend_name() const noexcept;

    // Mark the mapped view as potentially holding unflushed writes before subsequent direct reads.
    void mark_mmap_dirty() noexcept;

    // True when all known writes since construction or the last full flush have been flushed for
    // coherent direct reads. Note: read_direct/begin_read_direct with already_flushed = false
    // always flush regardless of this flag to keep standalone raw mmap callers 100% coherent.
    bool is_clean_for_direct_read() const noexcept;

    // Coalesce, outward-page-align, flush, and optionally evict the given byte ranges, issuing at
    // most one FlushFileBuffers() on Windows across the entire batch.
    // If mark_clean is true and all flushes succeed, marks clean_for_direct_read = true;
    // on failure marks clean_for_direct_read = false.
    bool flush_ranges(const byte_range * ranges, size_t count, bool evict = true, bool mark_clean = false) noexcept;

    // Complete a batch of evict_pages(..., dirty = true) calls: issues one FlushFileBuffers()
    // on Windows when Direct I/O is active, and marks clean_for_direct_read = true on success.
    bool finalize_dirty_evict() noexcept;

    // Snapshot of cumulative direct-I/O and flush counters for diagnostics and tests.
    io_stats stats() const noexcept;

    // Flush dirty mapped pages covering [offset, offset + bytes) (and invalidate Linux page cache
    // or call FlushFileBuffers once on Windows) so subsequent read_direct / begin_read_direct calls
    // with already_flushed = true are strictly coherent without repeating per-chunk flushes.
    bool flush_for_direct_read(size_t offset, size_t bytes) noexcept;

    // Bulk write [src, src + bytes) to backing range [offset, offset + bytes) bypassing the OS
    // page cache when supported, while maintaining strict coherency with the mmap view.
    // When already_flushed is true, caller guarantees covering mapped pages were already flushed
    // and evicted (avoiding repeated pre-write msync/fadvise on multi-chunk writes).
    // Falls back cleanly to buffered positional writes with page-cache eviction if needed.
    bool write_direct(size_t offset, const void * src, size_t bytes, bool already_flushed = false) noexcept;

    // Zero backing range [offset, offset + bytes) without bloating OS page cache.
    // On Linux uses fallocate(FALLOC_FL_ZERO_RANGE | FALLOC_FL_KEEP_SIZE) over the aligned
    // interior (preserving disk reservation in O(1) metadata time) with a 4 MiB aligned
    // write_direct fallback; on macOS uses a single pre/post flush with 4 MiB F_NOCACHE writes;
    // on Windows zeroes coherently through the mapped view in 4 MiB flushed/trimmed chunks.
    bool zero_direct(size_t offset, size_t bytes) noexcept;

    // Bulk read backing range [offset, offset + bytes) into [dst, dst + bytes) bypassing the OS
    // page cache when supported. When already_flushed is false, flushes any dirty mapped pages in
    // the range first so recent in-place mmap writes are strictly coherent with the direct read.
    // Large aligned reads (>= 2 MiB) execute in parallel through ssd::io::read_ring.
    bool read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed = false) noexcept;

    // Begin an asynchronous direct read of [offset, offset + bytes) into [dst, dst + bytes) via
    // ssd::io::read_ring. Returns a non-zero token for wait_read_direct(), or 0 on invalid args.
    // Caller must keep [dst, dst + bytes) valid until wait_read_direct(token) returns.
    uint64_t begin_read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed = false) noexcept;

    // Wait for an asynchronous read created by begin_read_direct(token). Returns true iff all
    // requested bytes were read coherently into dst. Each non-zero token must be waited once.
    bool wait_read_direct(uint64_t token) noexcept;

    // Evict OS page-cache residency for whole aligned pages inside [offset, offset + bytes).
    // When dirty is true, flushes modified mapped pages to storage before evicting so live data
    // is never discarded. When dirty is false, evicts clean cached pages only.
    void evict_pages(size_t offset, size_t bytes, bool dirty = false) noexcept;

    // Best-effort parallel prefault of mapped byte ranges while OS page-cache residency is enabled.
    // Strict no-op when is_page_cache_allowed() is false.
    // When writable is true, aligns each range inward to whole OS pages and writes a zero byte per
    // page to avoid read-then-write-upgrade double faults; callers must guarantee those ranges hold
    // no live non-zero bytes (partial boundary pages are never touched). Marks mmap dirty if any
    // page is written. When writable is false, aligns outward to whole OS pages and performs a
    // volatile read per page without modifying backing contents.
    void prefault_ranges(const byte_range * ranges, size_t count, bool writable) noexcept;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

} // namespace ssd
