// SPDX-License-Identifier: Apache-2.0
#include "memory.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ssd { namespace platform {

size_t page_size() {
    static const size_t value = [] {
#if defined(_WIN32)
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return size_t(info.dwPageSize);
#else
        return size_t(sysconf(_SC_PAGESIZE));
#endif
    }();
    return value;
}

size_t heap_page_size() {
#if defined(__linux__)
    return page_size() * (page_size() / sizeof(uint64_t));
#else
    return page_size();
#endif
}

void * aligned_alloc_bytes(size_t alignment, size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void * p = nullptr;
    return posix_memalign(&p, alignment, bytes) == 0 ? p : nullptr;
#endif
}

void aligned_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void * arena_reserve(size_t bytes, const uint64_t * units, size_t n, std::string * why) {
#if defined(_WIN32)
    (void) units;
    (void) n;
    void * p = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!p && why) {
        const DWORD error = GetLastError();
        *why = "VirtualAlloc reserve failed: error " + std::to_string(error);
    }
    return p;
#else
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        const int error = errno;
        if (why) { *why = std::string("mmap: ") + std::strerror(error); }
        return nullptr;
    }
#if defined(__APPLE__)
    // Every unit its own VM object, which a discard replaces whole: a fresh mapping over part of one object frees
    // only some of that part's pages at once and keeps the rest out of phys_footprint until the object goes.
    bool whole = units && n && units[0] == 0 && units[n] == bytes;
    for (size_t i = 0; whole && i < n; ++i) {
        whole = units[i + 1] > units[i] && units[i] % page_size() == 0 && units[i + 1] % page_size() == 0;
    }
    if (whole) {
        for (size_t i = 0; i < n; ++i) {
            const size_t at = size_t(units[i]), unit = size_t(units[i + 1] - units[i]);
            if (mmap(static_cast<char *>(p) + at, unit, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED) {
                const int error = errno;
                munmap(p, bytes);
                if (why) { *why = std::string("mmap unit: ") + std::strerror(error); }
                return nullptr;
            }
        }
    }
#else
    (void) units;
    (void) n;
#endif
    return p;
#endif
}

bool arena_commit(void * p, size_t bytes) {
    if (!bytes) { return true; }
#if defined(_WIN32)
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    (void) p; // first touch charges
    return true;
#endif
}

bool arena_discard(void * p, size_t bytes) {
    if (!bytes) { return true; } // VirtualFree would read 0 as the whole region
#if defined(_WIN32)
    return VirtualFree(p, bytes, MEM_DECOMMIT) != 0;
#elif defined(__APPLE__)
    // A fresh mapping over the unit (arena_reserve): its object goes, and its pages are free at once. Reusable pages
    // (MADV_FREE_REUSABLE) would leave phys_footprint but stay resident, and the kernel compresses other memory
    // before it takes them.
    return mmap(p, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) !=
        MAP_FAILED;
#elif defined(__linux__)
    // Replacing the mapping tears down the VMA (MMU_NOTIFY_UNMAP) instead of only zapping PTEs
    // (MMU_NOTIFY_CLEAR). On Linux GPU drivers with deferred MMU-notifier userptr cleanup, MADV_DONTNEED
    // returns 0 and clears residency transiently before the driver's restore worker asynchronously re-faults
    // zero pages back into the intact VMA. Reapplying MADV_NOHUGEPAGE merges the VMA back with adjacent slots.
    const size_t page = page_size();
    if (reinterpret_cast<uintptr_t>(p) % page != 0 || bytes % page != 0) {
        return madvise(p, bytes, MADV_DONTNEED) == 0;
    }
    if (mmap(p, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) ==
            MAP_FAILED) {
        return false;
    }
    (void) madvise(p, bytes, MADV_NOHUGEPAGE);
    return true;
#else
    return madvise(p, bytes, MADV_DONTNEED) == 0;
#endif
}

bool arena_no_hugepage(void * p, size_t bytes) {
#if defined(__linux__)
    return madvise(p, bytes, MADV_NOHUGEPAGE) == 0;
#else
    (void) p;
    (void) bytes;
    return true;
#endif
}

bool arena_populate(void * begin, size_t bytes) {
    if (!bytes) { return true; }
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (madvise(begin, bytes, MADV_POPULATE_WRITE) == 0) { return true; }
#endif
    auto * data = static_cast<volatile char *>(begin);
    const size_t page = page_size();
    for (size_t at = 0; at < bytes; at += page) { data[at] = 0; }
    return false;
}

void arena_release(void * p, size_t bytes) {
    if (!p) { return; }
#if defined(_WIN32)
    (void) bytes;
    const bool released = VirtualFree(p, 0, MEM_RELEASE) != 0;
#else
    const bool released = munmap(p, bytes) == 0;
#endif
    if (!released) {
        std::fprintf(stderr, "[ssd_platform] cannot release arena; aborting\n");
        std::abort();
    }
}

} } // namespace ssd::platform
