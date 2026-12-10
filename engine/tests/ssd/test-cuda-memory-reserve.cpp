#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cuda/ssd/gpu-runtime.h"
#include <cstdio>
#include <cstdlib>
#if defined(__linux__)
#include "../../ggml/src/ggml-ssd/host/budget-linux.h"
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#endif

static constexpr size_t MIB = 1024 * 1024;
static constexpr size_t RESERVE = 576 * MIB;

struct cache_fixture {
    void * ptr = nullptr;
    size_t bytes = 0;
    int calls = 0;
};

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static size_t free_memory() {
    size_t available = 0, total = 0;
    check(cudaMemGetInfo(&available, &total) == cudaSuccess, "memory query failed");
    return available;
}

static int reclaim(void * userdata, size_t, size_t * freed) {
    auto * cache = static_cast<cache_fixture *>(userdata);
    ++cache->calls;
    *freed = 0;
    if (!cache->ptr) {
        return 0;
    }
    check(cudaFree(cache->ptr) == cudaSuccess, "cache release failed");
    cache->ptr = nullptr;
    *freed = cache->bytes;
    return 1;
}

static int reclaim_later(void * userdata, size_t, size_t * freed) {
    ++static_cast<cache_fixture *>(userdata)->calls;
    *freed = 0;
    return GGML_CUDA_RECLAIM_LATER;
}

struct drop_reserve_fixture {
    void * ptr = nullptr;
    size_t bytes = 0;
    size_t lowered_reserve = 0;
    int calls = 0;
};

static int reclaim_drop_reserve(void * userdata, size_t, size_t * freed) {
    auto * f = static_cast<drop_reserve_fixture *>(userdata);
    ++f->calls;
    *freed = 0;
    if (!f->ptr) {
        return 0;
    }
    check(cudaFree(f->ptr) == cudaSuccess, "drop-reserve cache release failed");
    f->ptr = nullptr;
    *freed = f->bytes;
    ggml_cuda_set_memory_reserve(0, f->lowered_reserve);
    return 1;
}

#if defined(__linux__)
static std::string slurp(const char * path) {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

// A unified-memory GPU (DGX Spark): ggml's free device memory is MemAvailable as it reads at the kernel's full
// watermark boost. Nothing large is allocated here: on unified memory the discrete test below would fill the DRAM.
static int unified_tests() {
    const std::string meminfo = slurp("/proc/meminfo");
    uint64_t available = 0;
    check(ssd_memory_boost::meminfo_field(meminfo, "MemAvailable", available), "MemAvailable unreadable");
    const uint64_t headroom = ssd_memory_boost::headroom(meminfo, slurp("/proc/zoneinfo"),
        slurp("/proc/sys/vm/watermark_boost_factor"), uint64_t(sysconf(_SC_PAGESIZE)));
    size_t free = 0, total = 0;
    ggml_backend_cuda_get_device_memory(0, &free, &total);
    const uint64_t expected = available - headroom, slack = 64 * MIB; // two reads of a moving MemAvailable
    std::printf("unified: MemAvailable %.0f MiB, boost headroom %.0f MiB, ggml free %.0f MiB\n",
        available / double(MIB), headroom / double(MIB), free / double(MIB));
    check(free + slack >= expected && free <= expected + slack, "ggml's free memory is not MemAvailable at the full boost");
    std::puts("CUDA unified free memory at the full watermark boost: PASS");

    // Pinned host memory comes out of the same DRAM: with a reserve that leaves 8 MiB, a 256 MiB pinned buffer makes
    // its room first through the OOM reclaimer (a stand-in cache holding 512 MiB), as a device allocation would, and
    // is still pinned. The reserve is published, not filled: nothing large stays allocated.
    cache_fixture cache;
    cache.bytes = 512 * MIB;
    check(cudaMalloc(&cache.ptr, cache.bytes) == cudaSuccess, "cache allocation failed");
    check(ggml_cuda_oom_reclaimer_register(0, reclaim, &cache), "register failed");
    ggml_backend_cuda_get_device_memory(0, &free, &total);
    check(free > 1024 * MIB, "too little free memory for the pinned test");
    ggml_cuda_set_memory_reserve(0, free - 8 * MIB);
    auto * host_buft = ggml_backend_cuda_host_buffer_type();
    auto * pinned = ggml_backend_buft_alloc_buffer(host_buft, 256 * MIB);
    ggml_cuda_set_memory_reserve(0, 0);
    check(pinned != nullptr && ggml_backend_buffer_get_type(pinned) == host_buft, "the pinned buffer was not allocated pinned");
    check(cache.calls == 1 && cache.ptr == nullptr, "pinned host memory did not make its room first");
    ggml_backend_buffer_free(pinned);
    // With the reserve cleared a small pinned allocation is admitted without the reclaimer.
    check(ggml_cuda_admit_host_alloc(1 * MIB) && cache.calls == 1, "a small pinned allocation found no room");
    check(ggml_cuda_oom_reclaimer_unregister(0, reclaim, &cache), "unregister failed");
    std::puts("CUDA unified pinned host memory admitted before allocation: PASS");

    // Reclaimer lowering the dynamic reserve (e.g. dropping host_demand when the last elastic block is freed)
    // must be observed on the very next iteration of ggml_cuda_reserve_memory().
    drop_reserve_fixture drop;
    drop.bytes = 16 * MIB;
    check(cudaMalloc(&drop.ptr, drop.bytes) == cudaSuccess, "drop-reserve allocation failed");
    check(ggml_cuda_oom_reclaimer_register(0, reclaim_drop_reserve, &drop), "drop-reserve register failed");
    ggml_backend_cuda_get_device_memory(0, &free, &total);
    check(free > 1024 * MIB, "too little free memory for dynamic reserve reload test");
    drop.lowered_reserve = free - 512 * MIB;
    ggml_cuda_set_memory_reserve(0, free - 8 * MIB);
    auto * reloaded = ggml_backend_buft_alloc_buffer(host_buft, 256 * MIB);
    ggml_cuda_set_memory_reserve(0, 0);
    check(reloaded != nullptr && drop.calls == 1 && drop.ptr == nullptr,
        "unified reserve loop did not reload lowered dynamic reserve after reclaim");
    ggml_backend_buffer_free(reloaded);
    check(ggml_cuda_oom_reclaimer_unregister(0, reclaim_drop_reserve, &drop), "drop-reserve unregister failed");
    std::puts("CUDA unified dynamic reserve reload after reclaim: PASS");
    return 0;
}
#endif

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("No CUDA device; skipping reserve test");
        return 77;
    }
    auto * buft = ggml_backend_cuda_buffer_type(0);
    check(buft != nullptr, "CUDA device required");
    if (ggml_backend_cuda_device_is_unified(0)) {
#if defined(__linux__)
        return unified_tests();
#else
        std::puts("Unified memory outside Linux; skipping reserve test");
        return 77;
#endif
    }
    const size_t available = free_memory();
    if (available <= RESERVE + 128 * MIB) {
        std::puts("Insufficient free memory; skipping reserve test");
        return 77;
    }

    ggml_cuda_set_memory_reserve(0, RESERVE);

    // This fits physically, but must fail without consuming the configured reserve.
    auto * rejected = ggml_backend_buft_alloc_buffer(buft, available - RESERVE + 64 * MIB);
    check(rejected == nullptr, "allocation consumed reserved memory");
    check(free_memory() >= RESERVE, "reserve lost after rejected allocation");

    // Simulate an elastic expert cache leaving only 8 MiB of allocatable room.
    cache_fixture cache;
    cache.bytes = free_memory() - RESERVE - 8 * MIB;
    check(cudaMalloc(&cache.ptr, cache.bytes) == cudaSuccess, "cache allocation failed");
    check(ggml_cuda_oom_reclaimer_register(0, reclaim, &cache), "register failed");
    auto * buffer = ggml_backend_buft_alloc_buffer(buft, 64 * MIB);
    check(buffer != nullptr, "allocation failed after reclaim");
    check(cache.calls == 1 && cache.ptr == nullptr, "cache was not reclaimed proactively");
    check(free_memory() >= RESERVE, "allocation consumed reserve after reclaim");
    ggml_backend_buffer_free(buffer);
    check(ggml_cuda_oom_reclaimer_unregister(0, reclaim, &cache), "unregister failed");
    ggml_cuda_set_memory_reserve(0, 0);
    std::puts("CUDA reserve rejection and proactive cache reclaim: PASS");

    // Without a reserve an allocation is admitted against the free memory all the same. Past it one fails here, but
    // under WDDM it succeeds with the excess backed by host memory, so the cache must give its room back first.
    cache_fixture full;
    full.bytes = free_memory() - 512 * MIB;
    check(cudaMalloc(&full.ptr, full.bytes) == cudaSuccess, "cache allocation failed");
    check(ggml_cuda_oom_reclaimer_register(0, reclaim, &full), "register failed");
    buffer = ggml_backend_buft_alloc_buffer(buft, 1024 * MIB);
    check(buffer != nullptr && full.calls == 1 && full.ptr == nullptr,
        "cache was not reclaimed before an allocation past the free memory");
    ggml_backend_buffer_free(buffer);
    check(ggml_cuda_oom_reclaimer_unregister(0, reclaim, &full), "unregister failed");
    // A reclaimer that gives memory back only at its next quiescent point lets nothing past the free memory.
    cache_fixture busy;
    check(ggml_cuda_oom_reclaimer_register(0, reclaim_later, &busy), "register failed");
    check(ggml_backend_buft_alloc_buffer(buft, free_memory() + 64 * MIB) == nullptr && busy.calls > 0,
        "an allocation past the free memory was admitted");
    check(ggml_cuda_oom_reclaimer_unregister(0, reclaim_later, &busy), "unregister failed");
    std::puts("CUDA admission against the free memory without a reserve: PASS");

    // Reclaimer lowering the dynamic reserve must take effect on the next loop iteration even when freed < size.
    const size_t free_now = free_memory();
    if (free_now > RESERVE + 128 * MIB) {
        drop_reserve_fixture drop;
        drop.bytes = 16 * MIB;
        drop.lowered_reserve = RESERVE;
        check(cudaMalloc(&drop.ptr, drop.bytes) == cudaSuccess, "drop-reserve allocation failed");
        check(ggml_cuda_oom_reclaimer_register(0, reclaim_drop_reserve, &drop), "drop-reserve register failed");
        const size_t after_dummy = free_memory();
        ggml_cuda_set_memory_reserve(0, after_dummy - 8 * MIB);
        auto * reloaded = ggml_backend_buft_alloc_buffer(buft, 64 * MIB);
        ggml_cuda_set_memory_reserve(0, 0);
        check(reloaded != nullptr && drop.calls == 1 && drop.ptr == nullptr,
            "reserve loop did not reload lowered dynamic reserve after reclaim");
        ggml_backend_buffer_free(reloaded);
        check(ggml_cuda_oom_reclaimer_unregister(0, reclaim_drop_reserve, &drop), "drop-reserve unregister failed");
        std::puts("CUDA discrete dynamic reserve reload after reclaim: PASS");
    }
}
