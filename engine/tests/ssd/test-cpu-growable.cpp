// SPDX-License-Identifier: Apache-2.0
// Cross-platform unit test for ggml_backend_cpu_device_buffer_type_growable:
// 1. Discovery of growable buffer type and set_committed/get_committed procs on Linux, macOS, and Windows.
// 2. Non-growable CPU buffer no-op semantics, zero-size buffer, and overflow rejection.
// 3. Page-granular grow, zero-fill guarantee, prefix preservation across growth, shrink/decommit,
//    re-grow zero-fill guarantee, buffer clear (including committed == 0), and SIZE_MAX clamping.
// 4. Windows-specific VirtualQuery state transitions (MEM_RESERVE <-> MEM_COMMIT) and
//    GetProcessMemoryInfo PrivateUsage commit-charge accounting (0 on reserve, released on decommit).
// 5. GGML tensor ops (set_tensor, get_tensor, memset_tensor, cpy_tensor, views) on growable buffers.
// 6. Real GPU backend interop (CUDA/Vulkan/Metal when present): SSD_KV host-buffer DMA pin/unpin
//    and round-trip tensor copies across grow, shrink, and re-grow.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <psapi.h>
#else
#    include <unistd.h>
#endif

namespace {

using growable_buft_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
using set_committed_fn = bool (*)(ggml_backend_buffer_t, size_t);
using get_committed_fn = size_t (*)(ggml_backend_buffer_t);

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

size_t host_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return static_cast<size_t>(info.dwPageSize);
#else
    return static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
}

void fill_pattern(uint8_t * ptr, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = static_cast<uint8_t>((i * 131u + seed) & 0xFFu);
    }
}

bool check_pattern(const uint8_t * ptr, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) {
        if (ptr[i] != static_cast<uint8_t>((i * 131u + seed) & 0xFFu)) {
            return false;
        }
    }
    return true;
}

bool check_byte(const uint8_t * ptr, size_t n, uint8_t expected) {
    for (size_t i = 0; i < n; ++i) {
        if (ptr[i] != expected) {
            return false;
        }
    }
    return true;
}

#if defined(_WIN32)
bool query_private_usage(uint64_t & out) {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
            sizeof(counters))) {
        return false;
    }
    out = static_cast<uint64_t>(counters.PrivateUsage);
    return true;
}

bool check_win32_region(void * addr, DWORD expected_state, size_t min_size, bool exact_size = false,
                        DWORD expected_protect = 0) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(addr, &mbi, sizeof(mbi)) == 0) {
        return false;
    }
    if (mbi.State != expected_state) {
        return false;
    }
    if (exact_size ? (mbi.RegionSize != min_size) : (mbi.RegionSize < min_size)) {
        return false;
    }
    if (expected_protect != 0 && (mbi.Protect & 0xFFu) != expected_protect) {
        return false;
    }
    return true;
}
#endif

bool test_discovery_and_non_growable(
        ggml_backend_dev_t cpu_dev,
        ggml_backend_buffer_type_t & out_buft,
        set_committed_fn & out_set,
        get_committed_fn & out_get) {
    bool ok = true;
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    ok = require(cpu_reg != nullptr, "cpu backend reg present") && ok;
    if (!ok) {
        return false;
    }

    auto fn_grow = reinterpret_cast<growable_buft_fn>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_buffer_type_growable"));
    out_set = reinterpret_cast<set_committed_fn>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
    out_get = reinterpret_cast<get_committed_fn>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

    ok = require(fn_grow != nullptr, "ggml_backend_dev_buffer_type_growable exported") && ok;
    ok = require(out_set != nullptr, "ggml_backend_buffer_set_committed exported") && ok;
    ok = require(out_get != nullptr, "ggml_backend_buffer_get_committed exported") && ok;
    if (!ok) {
        return false;
    }

    out_buft = fn_grow(cpu_dev);
    ok = require(out_buft != nullptr, "cpu growable buffer type non-null") && ok;
    if (!ok) {
        return false;
    }

    ok = require(ggml_backend_buft_is_host(out_buft), "growable buft is host") && ok;
    ok = require(ggml_backend_buft_get_device(out_buft) == cpu_dev, "growable buft device matches cpu_dev") && ok;
    ok = require(ggml_backend_buft_get_alignment(out_buft) >= 32, "growable buft alignment >= 32") && ok;
    ok = require(std::strcmp(ggml_backend_buft_name(out_buft), "CPU") == 0, "growable buft name is CPU") && ok;

    // Non-growable CPU buffer: get_committed reports full size, set_committed is a no-op returning true.
    ggml_backend_buffer_t normal = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096);
    ok = require(normal != nullptr, "alloc normal CPU buffer") && ok;
    if (normal) {
        ok = require(out_get(normal) == 4096, "normal buffer get_committed == size") && ok;
        ok = require(out_set(normal, 1024), "normal buffer set_committed returns true") && ok;
        ok = require(out_get(normal) == 4096, "normal buffer get_committed unchanged") && ok;
        ggml_backend_buffer_free(normal);
    }

    return ok;
}

bool test_zero_size_and_overflow(
        ggml_backend_buffer_type_t buft,
        set_committed_fn set_committed,
        get_committed_fn get_committed) {
    bool ok = true;

    // Overflowing size must fail cleanly without crashing or wrapping.
    ggml_backend_buffer_t overflow_buf = ggml_backend_buft_alloc_buffer(buft, SIZE_MAX);
    ok = require(overflow_buf == nullptr, "alloc_buffer(SIZE_MAX) fails cleanly") && ok;

    // Zero-size dummy buffer (used during llama_kv_cache no_alloc sizing): ggml returns a dummy buffer with null base.
    ggml_backend_buffer_t zero_buf = ggml_backend_buft_alloc_buffer(buft, 0);
    ok = require(zero_buf != nullptr, "alloc_buffer(0) succeeds") && ok;
    if (zero_buf) {
        ok = require(ggml_backend_buffer_get_base(zero_buf) == nullptr, "zero_buf has null base") && ok;
        ok = require(ggml_backend_buffer_get_size(zero_buf) == 0, "zero_buf size == 0") && ok;
        ok = require(get_committed(zero_buf) == 0, "zero_buf starts with committed == 0") && ok;
        ggml_backend_buffer_clear(zero_buf, 0); // must be safe when committed == 0
        ok = require(set_committed(zero_buf, 0), "zero_buf set_committed(0) succeeds") && ok;
        ok = require(get_committed(zero_buf) == 0, "zero_buf committed remains 0") && ok;
        ggml_backend_buffer_free(zero_buf);
    }

    return ok;
}

bool test_page_lifecycle(
        ggml_backend_buffer_type_t buft,
        set_committed_fn set_committed,
        get_committed_fn get_committed) {
    bool ok = true;
    const size_t page = host_page_size();
    ok = require(page >= 4096 && (page & (page - 1)) == 0, "valid power-of-two page size") && ok;

    const size_t n_pages = 8;
    const size_t req_bytes = n_pages * page;
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, req_bytes);
    ok = require(buf != nullptr, "alloc 8-page growable buffer") && ok;
    if (!buf) {
        return false;
    }

    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
    ok = require(base != nullptr && (reinterpret_cast<uintptr_t>(base) % page) == 0, "base is page-aligned") && ok;
    ok = require(ggml_backend_buffer_get_size(buf) == req_bytes, "buffer size matches requested") && ok;
    ok = require(get_committed(buf) == 0, "initial committed == 0") && ok;

    // Clear with committed == 0 must be a safe no-op (must NOT fault on uncommitted Windows pages).
    ggml_backend_buffer_clear(buf, 0xCC);
    ok = require(get_committed(buf) == 0, "committed still 0 after clear") && ok;

#if defined(_WIN32)
    ok = require(check_win32_region(base, MEM_RESERVE, req_bytes), "win32 initial region is MEM_RESERVE") && ok;
#endif

    // Grow by 1 byte -> rounds up to 1 page, zero-initialized.
    ok = require(set_committed(buf, 1), "set_committed(1) succeeds") && ok;
    ok = require(get_committed(buf) == page, "committed rounds up to 1 page") && ok;
    ok = require(check_byte(base, page, 0), "newly committed first page is zeroed") && ok;

    fill_pattern(base, page, 11);
    ok = require(check_pattern(base, page, 11), "first page holds pattern 11") && ok;

    // Idempotent set_committed(page) preserves contents.
    ok = require(set_committed(buf, page), "idempotent set_committed(page) succeeds") && ok;
    ok = require(get_committed(buf) == page, "committed stays 1 page") && ok;
    ok = require(check_pattern(base, page, 11), "idempotent set_committed preserves data") && ok;

    // Grow to 4 pages (via unaligned 4*page - 7): base stays fixed, prefix preserved, new pages zeroed.
    ok = require(set_committed(buf, 4 * page - 7), "grow to 4 pages succeeds") && ok;
    ok = require(get_committed(buf) == 4 * page, "committed == 4 pages") && ok;
    ok = require(ggml_backend_buffer_get_base(buf) == base, "base address unchanged after grow") && ok;
    ok = require(check_pattern(base, page, 11), "page 0 preserved across grow") && ok;
    ok = require(check_byte(base + page, 3 * page, 0), "pages 1..3 zeroed on grow") && ok;
#if defined(_WIN32)
    ok = require(check_win32_region(base, MEM_COMMIT, 4 * page, /*exact_size=*/ true, PAGE_READWRITE),
        "win32 [0, 4*page) is MEM_COMMIT PAGE_READWRITE") && ok;
    ok = require(check_win32_region(base + 4 * page, MEM_RESERVE, 4 * page),
        "win32 [4*page, reserved) remains MEM_RESERVE") && ok;
#endif

    fill_pattern(base + page, 3 * page, 29);
    ok = require(check_pattern(base + page, 3 * page, 29), "pages 1..3 hold pattern 29") && ok;

    // Shrink to 2 pages: prefix [0, 2*page) preserved, tail [2*page, 4*page) decommitted.
    ok = require(set_committed(buf, 2 * page), "shrink to 2 pages succeeds") && ok;
    ok = require(get_committed(buf) == 2 * page, "committed == 2 pages after shrink") && ok;
    ok = require(check_pattern(base, page, 11), "page 0 preserved across shrink") && ok;
    ok = require(check_pattern(base + page, page, 29), "page 1 preserved across shrink") && ok;
#if defined(_WIN32)
    ok = require(check_win32_region(base, MEM_COMMIT, 2 * page, /*exact_size=*/ true, PAGE_READWRITE),
        "win32 [0, 2*page) stays MEM_COMMIT after shrink") && ok;
    ok = require(check_win32_region(base + 2 * page, MEM_RESERVE, 6 * page),
        "win32 [2*page, reserved) returned to MEM_RESERVE after shrink") && ok;
#endif

    // Re-grow to 5 pages: [0, 2*page) intact, previously written [2*page, 4*page) + [4*page, 5*page) read all zeros!
    ok = require(set_committed(buf, 5 * page), "re-grow to 5 pages succeeds") && ok;
    ok = require(get_committed(buf) == 5 * page, "committed == 5 pages after re-grow") && ok;
    ok = require(check_pattern(base, page, 11), "page 0 preserved across re-grow") && ok;
    ok = require(check_pattern(base + page, page, 29), "page 1 preserved across re-grow") && ok;
    ok = require(check_byte(base + 2 * page, 3 * page, 0), "decommitted tail reads all zeros on re-grow") && ok;

    // Buffer clear writes exactly the committed prefix.
    ggml_backend_buffer_clear(buf, 0x5A);
    ok = require(check_byte(base, 5 * page, 0x5A), "clear fills committed prefix with 0x5A") && ok;

    // Shrink all the way to 0, then re-grow to 3 pages -> must read all zeros, not 0x5A.
    ok = require(set_committed(buf, 0), "shrink to 0 succeeds") && ok;
    ok = require(get_committed(buf) == 0, "committed == 0 after shrink to 0") && ok;
#if defined(_WIN32)
    ok = require(check_win32_region(base, MEM_RESERVE, req_bytes),
        "win32 full region back to MEM_RESERVE after set_committed(0)") && ok;
#endif
    ok = require(set_committed(buf, 3 * page), "re-grow from 0 to 3 pages succeeds") && ok;
    ok = require(get_committed(buf) == 3 * page, "committed == 3 pages") && ok;
    ok = require(check_byte(base, 3 * page, 0), "pages re-committed after shrink-to-0 are all zeros") && ok;

    // Clamp bytes > reserved (including SIZE_MAX) cleanly without overflow.
    ok = require(set_committed(buf, SIZE_MAX), "set_committed(SIZE_MAX) clamps to reserved") && ok;
    ok = require(get_committed(buf) == req_bytes, "committed clamped to exact reserved size") && ok;
    ok = require(check_byte(base, req_bytes, 0), "all reserved pages readable and zeroed") && ok;

    ggml_backend_buffer_free(buf);
    return ok;
}

#if defined(_WIN32)
bool test_win32_commit_charge_accounting(
        ggml_backend_buffer_type_t buft,
        set_committed_fn set_committed,
        get_committed_fn get_committed) {
    bool ok = true;
    const size_t reserve_bytes = size_t(64) << 20;
    const size_t commit_bytes  = size_t(32) << 20;
    const size_t margin        = size_t(8) << 20;

    uint64_t before_reserve = 0;
    ok = require(query_private_usage(before_reserve), "query PrivateUsage before reserve") && ok;

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, reserve_bytes);
    ok = require(buf != nullptr, "reserve 64 MiB growable buffer") && ok;
    if (!buf) {
        return false;
    }

    uint64_t after_reserve = 0;
    ok = require(query_private_usage(after_reserve), "query PrivateUsage after reserve") && ok;
    ok = require(after_reserve <= before_reserve + margin, "MEM_RESERVE does not charge commit") && ok;

    ok = require(set_committed(buf, commit_bytes), "commit 32 MiB") && ok;
    ok = require(get_committed(buf) == commit_bytes, "committed == 32 MiB") && ok;
    auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
    std::memset(base, 0x3C, commit_bytes);

    uint64_t after_commit = 0;
    ok = require(query_private_usage(after_commit), "query PrivateUsage after commit") && ok;
    ok = require(after_commit >= after_reserve + commit_bytes - margin, "MEM_COMMIT charges ~32 MiB commit") && ok;

    ok = require(set_committed(buf, 0), "decommit 32 MiB back to 0") && ok;
    ok = require(get_committed(buf) == 0, "committed == 0 after decommit") && ok;

    uint64_t after_decommit = 0;
    ok = require(query_private_usage(after_decommit), "query PrivateUsage after decommit") && ok;
    std::printf("win32 commit charge: reserve=%lluMiB commit=%lluMiB decommit=%lluMiB\n",
        static_cast<unsigned long long>(after_reserve >> 20),
        static_cast<unsigned long long>(after_commit >> 20),
        static_cast<unsigned long long>(after_decommit >> 20));
    ok = require(after_decommit + commit_bytes - margin <= after_commit,
        "MEM_DECOMMIT releases ~32 MiB commit charge") && ok;

    ggml_backend_buffer_free(buf);
    return ok;
}
#endif

bool test_ggml_tensor_ops(
        ggml_backend_buffer_type_t grow_buft,
        set_committed_fn set_committed,
        get_committed_fn get_committed) {
    bool ok = true;
    const int64_t ne0 = 256;
    const int64_t n_rows_max = 2048;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, ne0); // 512 bytes

    ggml_context * gctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * kv = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, ne0, n_rows_max);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, grow_buft);
    ok = require(gbuf != nullptr, "alloc tensor in growable CPU buft") && ok;
    if (!gbuf) {
        ggml_free(gctx);
        return false;
    }

    ggml_backend_buffer_set_usage(gbuf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    ok = require(ggml_backend_buffer_get_usage(gbuf) == GGML_BACKEND_BUFFER_USAGE_SSD_KV,
        "SSD_KV usage preserved on growable buffer") && ok;
    ok = require(ggml_backend_tensor_is_ssd_kv(kv), "tensor reports is_ssd_kv") && ok;
    ok = require(get_committed(gbuf) == 0, "tensor buffer starts uncommitted") && ok;

    // Commit first 256 rows (128 KiB).
    const size_t bytes_256 = 256 * row_bytes;
    ok = require(set_committed(gbuf, bytes_256), "commit 256 rows") && ok;
    ok = require(get_committed(gbuf) >= bytes_256, "committed covers 256 rows") && ok;

    std::vector<uint8_t> src_a(bytes_256);
    std::vector<uint8_t> dst_a(bytes_256, 0);
    fill_pattern(src_a.data(), src_a.size(), 41);

    ggml_backend_tensor_set(kv, src_a.data(), 0, bytes_256);
    ggml_backend_tensor_get(kv, dst_a.data(), 0, bytes_256);
    ok = require(dst_a == src_a, "set_tensor + get_tensor round-trip on committed prefix") && ok;

    // Zero-size tensor ops must be safe no-ops.
    ggml_backend_tensor_set(kv, src_a.data(), 0, 0);
    ggml_backend_tensor_get(kv, dst_a.data(), 0, 0);
    ggml_backend_tensor_memset(kv, 0xFF, 0, 0);

    // memset_tensor on second half of committed prefix.
    ggml_backend_tensor_memset(kv, 0x77, 128 * row_bytes, 128 * row_bytes);
    ggml_backend_tensor_get(kv, dst_a.data(), 0, bytes_256);
    ok = require(check_pattern(dst_a.data(), 128 * row_bytes, 41), "first 128 rows intact after partial memset") && ok;
    ok = require(check_byte(dst_a.data() + 128 * row_bytes, 128 * row_bytes, 0x77),
        "rows 128..255 filled with 0x77") && ok;

    // Test ggml_backend_tensor_copy and direct iface.cpy_tensor between normal CPU buffer and growable view.
    ggml_context * hctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * host_t = ggml_new_tensor_2d(hctx, GGML_TYPE_F16, ne0, 256);
    ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
    ggml_tensor * kv_view_256 = ggml_view_2d(gctx, kv, ne0, 256, kv->nb[1], 0);
    ok = require(ggml_backend_view_init(kv_view_256) == GGML_STATUS_SUCCESS, "init kv_view_256") && ok;
    ok = require(hbuf != nullptr, "alloc normal host tensor") && ok;
    if (hbuf) {
        ggml_backend_tensor_copy(kv_view_256, host_t);
        std::vector<uint8_t> got_host(bytes_256, 0);
        ggml_backend_tensor_get(host_t, got_host.data(), 0, bytes_256);
        ok = require(got_host == dst_a, "copy growable view -> normal CPU tensor") && ok;

        fill_pattern(src_a.data(), bytes_256, 73);
        ggml_backend_tensor_set(host_t, src_a.data(), 0, bytes_256);
        ok = require(gbuf->iface.cpy_tensor(gbuf, host_t, kv_view_256), "iface.cpy_tensor normal -> growable") && ok;
        ggml_backend_tensor_get(kv, dst_a.data(), 0, bytes_256);
        ok = require(dst_a == src_a, "iface.cpy_tensor wrote exact bytes into growable tensor") && ok;

        ggml_backend_buffer_free(hbuf);
    }
    ggml_free(hctx);

    // Grow to 1024 rows, write rows [256, 1024), shrink back to 256, re-grow to 512 -> [256, 512) must be all zeros.
    ok = require(set_committed(gbuf, 1024 * row_bytes), "grow tensor buffer to 1024 rows") && ok;
    std::vector<uint8_t> tail_data(768 * row_bytes);
    fill_pattern(tail_data.data(), tail_data.size(), 99);
    ggml_backend_tensor_set(kv, tail_data.data(), 256 * row_bytes, tail_data.size());

    ok = require(set_committed(gbuf, 256 * row_bytes), "shrink tensor buffer back to 256 rows") && ok;
    ok = require(set_committed(gbuf, 512 * row_bytes), "re-grow tensor buffer to 512 rows") && ok;

    std::vector<uint8_t> got_512(512 * row_bytes, 0xEE);
    ggml_backend_tensor_get(kv, got_512.data(), 0, got_512.size());
    ok = require(check_pattern(got_512.data(), bytes_256, 73), "prefix rows 0..255 preserved") && ok;
    ok = require(check_byte(got_512.data() + bytes_256, bytes_256, 0), "regrown rows 256..511 read all zeros") && ok;

    ggml_backend_buffer_free(gbuf);
    ggml_free(gctx);
    return ok;
}

bool test_gpu_interop(
        ggml_backend_buffer_type_t grow_buft,
        set_committed_fn set_committed,
        get_committed_fn get_committed) {
    bool ok = true;
    int tested_gpus = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) {
            continue;
        }
        ++tested_gpus;

        ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(dev);
        auto pin_fn = gpu_reg ? reinterpret_cast<bool (*)(ggml_backend_dev_t, void *, size_t)>(
            ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_kv_pin_host_rw")) : nullptr;
        auto unpin_fn = gpu_reg ? reinterpret_cast<void (*)(ggml_backend_dev_t, void *)>(
            ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_kv_unpin_host_rw")) : nullptr;

        const int64_t ne0 = 256;
        const int64_t n_rows_max = 1024;
        const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, ne0); // 512 bytes

        ggml_context * hctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
        ggml_tensor * kv_host = ggml_new_tensor_2d(hctx, GGML_TYPE_F16, ne0, n_rows_max);
        ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, grow_buft);
        ok = require(hbuf != nullptr, "gpu_interop: alloc growable host KV tensor") && ok;
        if (!hbuf) {
            ggml_free(hctx);
            ggml_backend_free(gpu);
            continue;
        }
        ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

        ggml_context * dctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
        ggml_tensor * gpu_256 = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, ne0, 256);
        ggml_tensor * gpu_512 = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, ne0, 512);
        ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(dctx, gpu);
        ok = require(dbuf != nullptr, "gpu_interop: alloc GPU staging tensors") && ok;

        if (dbuf) {
            void * base = ggml_backend_buffer_get_base(hbuf);
            bool pinned = false;
            auto try_pin = [&]() {
                if (pin_fn && unpin_fn) {
                    const size_t c = get_committed(hbuf);
                    if (c > 0 && pin_fn(dev, base, c)) {
                        pinned = true;
                    }
                }
            };
            auto do_unpin = [&]() {
                if (pinned && unpin_fn) {
                    unpin_fn(dev, base);
                    pinned = false;
                }
            };

            const size_t bytes_256 = 256 * row_bytes;
            const size_t bytes_512 = 512 * row_bytes;
            ok = require(set_committed(hbuf, bytes_256), "gpu_interop: commit 256 rows") && ok;
            try_pin();

            std::vector<uint8_t> pat_a(bytes_256);
            fill_pattern(pat_a.data(), pat_a.size(), 17);
            ggml_backend_tensor_set(kv_host, pat_a.data(), 0, bytes_256);

            ggml_tensor * view_256 = ggml_view_2d(hctx, kv_host, ne0, 256, kv_host->nb[1], 0);
            ok = require(ggml_backend_view_init(view_256) == GGML_STATUS_SUCCESS, "gpu_interop: init view_256") && ok;
            ggml_backend_tensor_copy(view_256, gpu_256);
            std::vector<uint8_t> readback_256(bytes_256, 0);
            ggml_backend_tensor_get(gpu_256, readback_256.data(), 0, bytes_256);
            ok = require(readback_256 == pat_a, "gpu_interop: growable host -> GPU copy exact") && ok;

            // Reverse copy: GPU -> growable host.
            std::vector<uint8_t> pat_b(bytes_256);
            fill_pattern(pat_b.data(), pat_b.size(), 53);
            ggml_backend_tensor_set(gpu_256, pat_b.data(), 0, bytes_256);
            ggml_backend_tensor_copy(gpu_256, view_256);
            ggml_backend_tensor_get(kv_host, readback_256.data(), 0, bytes_256);
            ok = require(readback_256 == pat_b, "gpu_interop: GPU -> growable host copy exact") && ok;

            // Unpin, grow to 512 rows, re-pin, verify prefix + new suffix copy to GPU.
            do_unpin();
            ok = require(set_committed(hbuf, bytes_512), "gpu_interop: grow to 512 rows") && ok;
            try_pin();

            std::vector<uint8_t> pat_c(bytes_256);
            fill_pattern(pat_c.data(), pat_c.size(), 89);
            ggml_backend_tensor_set(kv_host, pat_c.data(), bytes_256, bytes_256);

            ggml_tensor * view_512 = ggml_view_2d(hctx, kv_host, ne0, 512, kv_host->nb[1], 0);
            ok = require(ggml_backend_view_init(view_512) == GGML_STATUS_SUCCESS, "gpu_interop: init view_512") && ok;
            ggml_backend_tensor_copy(view_512, gpu_512);
            std::vector<uint8_t> readback_512(bytes_512, 0);
            ggml_backend_tensor_get(gpu_512, readback_512.data(), 0, bytes_512);
            ok = require(check_pattern(readback_512.data(), bytes_256, 53),
                "gpu_interop: grown copy preserved first 256 rows") && ok;
            ok = require(check_pattern(readback_512.data() + bytes_256, bytes_256, 89),
                "gpu_interop: grown copy transferred rows 256..511") && ok;

            // Unpin, shrink to 256, re-grow to 512, re-pin, copy to GPU -> tail must be all zeros.
            do_unpin();
            ok = require(set_committed(hbuf, bytes_256), "gpu_interop: shrink to 256 rows") && ok;
            ok = require(set_committed(hbuf, bytes_512), "gpu_interop: re-grow to 512 rows") && ok;
            try_pin();

            ggml_backend_tensor_copy(view_512, gpu_512);
            ggml_backend_tensor_get(gpu_512, readback_512.data(), 0, bytes_512);
            ok = require(check_pattern(readback_512.data(), bytes_256, 53),
                "gpu_interop: prefix intact after shrink+regrow") && ok;
            ok = require(check_byte(readback_512.data() + bytes_256, bytes_256, 0),
                "gpu_interop: tail all zeros after shrink+regrow") && ok;

            std::printf("gpu_interop [%s]: pinned=%d OK\n", ggml_backend_dev_name(dev), pinned ? 1 : 0);
            do_unpin();
            ggml_backend_buffer_free(dbuf);
        }

        ggml_free(dctx);
        ggml_backend_buffer_free(hbuf);
        ggml_free(hctx);
        ggml_backend_free(gpu);
    }

    if (tested_gpus == 0) {
        std::printf("gpu_interop: no GPU device present (CPU-only run)\n");
    }
    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!require(cpu_dev != nullptr, "CPU device found")) {
        return 1;
    }

    ggml_backend_buffer_type_t grow_buft = nullptr;
    set_committed_fn set_committed = nullptr;
    get_committed_fn get_committed = nullptr;

    bool ok = test_discovery_and_non_growable(cpu_dev, grow_buft, set_committed, get_committed);
    if (ok) {
        ok = test_zero_size_and_overflow(grow_buft, set_committed, get_committed) && ok;
        ok = test_page_lifecycle(grow_buft, set_committed, get_committed) && ok;
#if defined(_WIN32)
        ok = test_win32_commit_charge_accounting(grow_buft, set_committed, get_committed) && ok;
#endif
        ok = test_ggml_tensor_ops(grow_buft, set_committed, get_committed) && ok;
        ok = test_gpu_interop(grow_buft, set_committed, get_committed) && ok;
    }

    if (!ok) {
        std::fprintf(stderr, "test-cpu-growable FAILED\n");
        return 1;
    }
    std::printf("test-cpu-growable PASSED\n");
    return 0;
}
