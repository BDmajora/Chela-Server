#include "argsort.cuh"
#include "top-k.cuh"

#include <cfloat>
#include <climits>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

// Do not dispatch to cub::DeviceTopK::MaxPairs on CCCL >= 3.2: CCCL enforces
// cuda::execution::determinism::not_guaranteed and output_ordering::unsorted,
// producing run-to-run non-deterministic index permutations and tie breaks
// (exposed directly by GGML_FLASH_ATTN_MASK_SPARSE_IDX, which no longer
// canonicalizes order through a dense mask scatter) while also issuing one
// serial per-row launch sequence when nrows > 1. Reuse the deterministic
// row-chunked argsort path below across all CUDA/CCCL versions.

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static size_t top_k_max_scratch_bytes() {
    static const size_t max_bytes = []() -> size_t {
        constexpr size_t default_bytes = size_t(128) << 20; // 128 MiB
        const char * env = std::getenv("GGML_CUDA_TOP_K_MAX_BYTES");
        if (env && env[0] != '\0') {
            char * end = nullptr;
            const unsigned long long val = std::strtoull(env, &end, 10);
            if (end != env && *end == '\0' && val > 0) {
                return (size_t) val;
            }
        }
        return default_bytes;
    }();
    return max_bytes;
}

static int64_t top_k_small_chunk_rows(const int64_t ncols, const int64_t nrows) {
    const size_t  per_row    = size_t(ncols) * sizeof(int);
    const int64_t max_by_mem = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(per_row, 1)));
    const int64_t max_by_int = std::max<int64_t>(1, INT_MAX / ncols);
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, max_by_int));
}

#ifdef GGML_CUDA_USE_CUB
static int64_t top_k_cub_chunk_rows(const int64_t ncols, const int64_t nrows) {
    // tmp_dst (4B) + temp_indices (4B) + temp_keys (4B) + CUB segmented/radix scratch (~12B) per element.
    const size_t  per_row_est = size_t(ncols) * 24;
    const int64_t max_by_mem  = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(per_row_est, 1)));
    const int64_t max_by_grid = std::min<int64_t>(65535, std::max<int64_t>(1, INT_MAX / ncols));
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, max_by_grid));
}
#else
static int64_t top_k_bitonic_large_chunk_rows(const int64_t ncols, const int64_t nrows) {
    const size_t  row_bytes  = argsort_f32_i32_cuda_bitonic_large_row_bytes((int) ncols);
    const int64_t max_by_mem = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(row_bytes, 1)));
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, INT_MAX));
}
#endif

template<int ncols>
static __global__ void top_k_warp_f32_i32(const float * src, int * dst, const int k, const int nrows) {
    constexpr int experts_per_thread = (ncols + WARP_SIZE - 1) / WARP_SIZE;

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int lane = threadIdx.x;
    src += size_t(row) * ncols;
    dst += size_t(row) * k;

    float vals[experts_per_thread];
    uint32_t active_mask = 0;

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        const bool active = idx < ncols;
        if (active) {
            active_mask |= 1u << i;
        }
        float val = active ? src[idx] : -INFINITY;
        vals[i] = __isnanf(val) ? -FLT_MAX : val;
    }

    for (int out = 0; out < k; ++out) {
        float max_val = -INFINITY;
        int   max_idx = INT_MAX;

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int idx = lane + i * WARP_SIZE;
            if (((active_mask >> i) & 1u) && (vals[i] > max_val || (vals[i] == max_val && idx < max_idx))) {
                max_val = vals[i];
                max_idx = idx;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float other_val = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   other_idx = __shfl_xor_sync(0xFFFFFFFF, max_idx, mask, WARP_SIZE);
            if (other_val > max_val || (other_val == max_val && other_idx < max_idx)) {
                max_val = other_val;
                max_idx = other_idx;
            }
        }

        if (lane == out) {
            dst[out] = max_idx;
        }

        if (max_idx < ncols && (max_idx & (WARP_SIZE - 1)) == lane) {
            active_mask &= ~(1u << (max_idx / WARP_SIZE));
        }

        // Volta and newer GPUs schedule warp lanes independently.  Make sure
        // the winning lane has removed this candidate before any lane starts
        // the next selection round, otherwise the top-k order can vary.
        __syncwarp();
    }
}

static bool kimi_pipeline_top_k_enabled() {
    return false; // Frozen production profile: historical unset default.
}

bool ggml_cuda_kimi_pipeline_top_k_self_test(char * digest, size_t digest_size) {
    constexpr int ncols = 896;
    constexpr int nrows = 4;
    constexpr int k = 16;
    constexpr int repeats = 32;

    std::vector<float> src((size_t) ncols * nrows);
    for (int row = 0; row < nrows; ++row) {
        for (int col = 0; col < ncols; ++col) {
            // Repeated values exercise the expert-id tie break.  NaNs exercise
            // the same canonicalization used by the device implementation.
            float value = (float) (((col * 17 + row * 29) % 41) - 20);
            if ((col + row * 7) % 223 == 0) {
                value = NAN;
            }
            src[(size_t) row * ncols + col] = value;
        }
    }

    std::vector<int> expected((size_t) nrows * k);
    for (int row = 0; row < nrows; ++row) {
        std::vector<int> ids(ncols);
        std::iota(ids.begin(), ids.end(), 0);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            float va = src[(size_t) row * ncols + a];
            float vb = src[(size_t) row * ncols + b];
            va = std::isnan(va) ? -FLT_MAX : va;
            vb = std::isnan(vb) ? -FLT_MAX : vb;
            return va != vb ? va > vb : a < b;
        });
        std::copy_n(ids.begin(), k, expected.begin() + (size_t) row * k);
    }

    float * d_src = nullptr;
    int * d_dst = nullptr;
    cudaStream_t stream = nullptr;
    bool ok = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaMalloc((void **) &d_src, src.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc((void **) &d_dst, expected.size() * sizeof(int)) == cudaSuccess;
    std::vector<int> actual(expected.size());
    uint64_t fnv = UINT64_C(1469598103934665603);

    if (ok) {
        ok = cudaMemcpyAsync(d_src, src.data(), src.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    for (int repeat = 0; ok && repeat < repeats; ++repeat) {
        const dim3 grid(1, 1, 1);
        const dim3 block(WARP_SIZE, nrows, 1);
        top_k_warp_f32_i32<ncols><<<grid, block, 0, stream>>>(d_src, d_dst, k, nrows);
        ok = cudaGetLastError() == cudaSuccess &&
            cudaMemcpyAsync(actual.data(), d_dst, actual.size() * sizeof(int),
                cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess &&
            actual == expected;
        if (ok) {
            const unsigned char * bytes = (const unsigned char *) actual.data();
            for (size_t i = 0; i < actual.size() * sizeof(int); ++i) {
                fnv = (fnv ^ bytes[i]) * UINT64_C(1099511628211);
            }
        }
    }

    if (d_dst) cudaFree(d_dst);
    if (d_src) cudaFree(d_src);
    if (stream) cudaStreamDestroy(stream);
    if (digest && digest_size > 0) {
        std::snprintf(digest, digest_size, "%016llx", (unsigned long long) fnv);
    }
    return ok;
}

// Returns whether a warp per row takes the top k; with launch == false it only answers that.
static bool top_k_warp(const float * src, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream,
                       const bool launch = true) {
    if (k <= 0 || k > WARP_SIZE || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }

    constexpr int rows_per_block = 4;
    const dim3 grid((unsigned int) ((nrows + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(WARP_SIZE, rows_per_block, 1);

    switch (ncols) {
        case 128:
            if (launch) {
                top_k_warp_f32_i32<128><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 256:
            if (launch) {
                top_k_warp_f32_i32<256><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 384:
            if (launch) {
                top_k_warp_f32_i32<384><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 512:
            if (launch) {
                top_k_warp_f32_i32<512><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 576:
            if (launch) {
                top_k_warp_f32_i32<576><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 896:
            // Kimi K3 pipeline top-k (k = 16 over 896 columns). With the guard
            // absent, the 896-column path stays byte-for-byte on its former
            // CUB fallback.
            if (k != 16 || !kimi_pipeline_top_k_enabled()) {
                return false;
            }
            if (!launch) {
                return true;
            }
            top_k_warp_f32_i32<896><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true)) {
                    std::fprintf(stderr,
                            "[kimi_pipeline_m1] deterministic top-k active: ncols=896 k=16 tie=expert_id_ascending\n");
                }
            }
            return true;
        default:
            return false;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    if (ncols <= 0 || nrows <= 0 || k <= 0) {
        return;
    }
    ggml_cuda_pool & pool  = ctx.pool();
    if (top_k_warp(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
#ifdef GGML_CUDA_USE_CUB
    // Fall back to row-chunked argsort + copy so pool scratch stays bounded.
    const size_t  max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool    use_cub        = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    const int64_t chunk_rows     = use_cub ? top_k_cub_chunk_rows(ncols, nrows) : top_k_small_chunk_rows(ncols, nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, size_t(ncols) * size_t(chunk_rows));
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
        const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
        if (use_cub) {
            argsort_f32_i32_cuda_cub(pool, src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_bitonic(src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row0 * k, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), n,
                                     cudaMemcpyDeviceToDevice, stream));
    }
#else                             // GGML_CUDA_USE_CUB
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_large      = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;

    if (use_large) {
        const int64_t chunk_rows = top_k_bitonic_large_chunk_rows(ncols, nrows);
        for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
            const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
            argsort_f32_i32_cuda_bitonic_large(pool, src0_d + row0 * ncols, dst_d + row0 * k, (int) ncols, n, (int) k,
                                               GGML_SORT_ORDER_DESC, stream);
        }
    } else {
        const int64_t             chunk_rows = top_k_small_chunk_rows(ncols, nrows);
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, size_t(ncols) * size_t(chunk_rows));
        int *                     tmp_dst = temp_dst_alloc.get();
        for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
            const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
            argsort_f32_i32_cuda_bitonic(src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row0 * k, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), n,
                                         cudaMemcpyDeviceToDevice, stream));
        }
    }
#endif
}

size_t ggml_cuda_op_top_k_pool_size(const ggml_tensor * dst) {
    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];
    if (ncols <= 0 || nrows <= 0 || k <= 0) {
        return 0;
    }
    if (top_k_warp(nullptr, nullptr, ncols, nrows, k, cudaStream_t{}, /*launch=*/false)) {
        return 0;
    }
#ifdef GGML_CUDA_USE_CUB
    GGML_UNUSED(k);
    const size_t  max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool    use_cub        = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    const int64_t chunk_rows     = use_cub ? top_k_cub_chunk_rows(ncols, nrows) : top_k_small_chunk_rows(ncols, nrows);
    size_t        size           = ggml_cuda_pool_alloc_size(size_t(ncols) * size_t(chunk_rows) * sizeof(int));
    if (use_cub) {
        size_t cub_size = argsort_f32_i32_cuda_cub_pool_size((int) ncols, (int) chunk_rows, GGML_SORT_ORDER_DESC);
        const int64_t tail_rows = nrows % chunk_rows;
        if (tail_rows > 0) {
            cub_size = std::max(cub_size, argsort_f32_i32_cuda_cub_pool_size((int) ncols, (int) tail_rows, GGML_SORT_ORDER_DESC));
        }
        size += cub_size;
    }
    return size;
#else
    GGML_UNUSED(k);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_large      = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    if (use_large) {
        const int64_t chunk_rows = top_k_bitonic_large_chunk_rows(ncols, nrows);
        return argsort_f32_i32_cuda_bitonic_large_pool_size((int) ncols, (int) chunk_rows);
    }
    const int64_t chunk_rows = top_k_small_chunk_rows(ncols, nrows);
    return ggml_cuda_pool_alloc_size(size_t(ncols) * size_t(chunk_rows) * sizeof(int));
#endif
}
