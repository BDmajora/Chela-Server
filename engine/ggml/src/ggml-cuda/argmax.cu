#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "argmax.cuh"
#include "common.cuh"

static constexpr int32_t ARGMAX_INVALID_IDX        = INT32_MAX;
static constexpr int32_t ARGMAX_STAGE1_THREADS     = 256;
static constexpr int64_t ARGMAX_STAGE1_CHUNK       = 2048;
static constexpr int64_t ARGMAX_MAX_BLOCKS_PER_ROW = 128;
static constexpr int64_t ARGMAX_TWO_STAGE_MIN_COLS = 32768;
static constexpr int64_t ARGMAX_TWO_STAGE_MAX_ROWS = 4;

struct alignas(8) argmax_pair {
    float   val;
    int32_t idx;
};
static_assert(sizeof(argmax_pair) == 8, "argmax_pair must be 8 bytes");

static __device__ __forceinline__ bool argmax_is_nan(const float x) {
    return (__float_as_int(x) & 0x7FFFFFFF) > 0x7F800000;
}

static __device__ __forceinline__ bool argmax_better(
        const float val, const int32_t col, const float best_val, const int32_t best_col) {
    return (val > best_val) || (val == best_val && col < best_col);
}

static __device__ __forceinline__ void argmax_scan_row(
        const float * __restrict__ rowx,
        const int64_t              ncols,
        const int64_t              gtid,
        const int64_t              gstride,
        float                    & maxval,
        int32_t                  & argmax) {
    // Each thread starts at (-INFINITY, ARGMAX_INVALID_IDX) and visits columns in strictly
    // increasing order with strict '>' comparisons:
    //  - NaN values always fail '>' and never replace maxval.
    //  - Within a thread, an earlier equal value is kept (lowest index wins).
    //  - If rowx[0] is non-NaN and every non-NaN element is -INFINITY (or all are NaN), every
    //    thread keeps ARGMAX_INVALID_IDX and the final store writes 0.
    //  - If rowx[0] is NaN, the final store checks argmax_is_nan(rowx[0]) and writes 0,
    //    matching ggml_vec_argmax_f32 / llama_sampler_greedy_apply / common_sampler_argmax.
    const uintptr_t addr = reinterpret_cast<uintptr_t>(rowx);
    if ((addr & uintptr_t(3)) == 0 && ncols >= 4) {
        const int32_t prefix     = static_cast<int32_t>((4u - static_cast<unsigned int>((addr >> 2) & 3u)) & 3u);
        const int64_t n_vec      = (ncols - prefix) >> 2;
        const int64_t tail_start = prefix + (n_vec << 2);

        if (gtid < prefix) {
            const float val = rowx[gtid];
            if (val > maxval) {
                maxval = val;
                argmax = static_cast<int32_t>(gtid);
            }
        }

        const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(rowx + prefix);
        for (int64_t i = gtid; i < n_vec; i += gstride) {
            const float4  v    = x4[i];
            const int32_t base = static_cast<int32_t>(prefix + (i << 2));
            if (v.x > maxval) { maxval = v.x; argmax = base + 0; }
            if (v.y > maxval) { maxval = v.y; argmax = base + 1; }
            if (v.z > maxval) { maxval = v.z; argmax = base + 2; }
            if (v.w > maxval) { maxval = v.w; argmax = base + 3; }
        }

        const int64_t tail_col = tail_start + gtid;
        if (tail_col < ncols) {
            const float val = rowx[tail_col];
            if (val > maxval) {
                maxval = val;
                argmax = static_cast<int32_t>(tail_col);
            }
        }
    } else {
        for (int64_t col = gtid; col < ncols; col += gstride) {
            const float val = rowx[col];
            if (val > maxval) {
                maxval = val;
                argmax = static_cast<int32_t>(col);
            }
        }
    }
}

static __device__ __forceinline__ void warp_argmax_reduce(float & maxval, int32_t & argmax) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float   val = __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
        const int32_t col = __shfl_xor_sync(0xFFFFFFFF, argmax, offset, WARP_SIZE);
        if (argmax_better(val, col, maxval, argmax)) {
            maxval = val;
            argmax = col;
        }
    }
}

static __device__ __forceinline__ void block_argmax_reduce(float & maxval, int32_t & argmax) {
    warp_argmax_reduce(maxval, argmax);

    const int n_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    const int lane_id = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int warp_id = static_cast<int>(threadIdx.x) / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int      max_warps = 1024 / WARP_SIZE;
        __shared__ float   shared_maxval[max_warps];
        __shared__ int32_t shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            } else {
                maxval = -INFINITY;
                argmax = ARGMAX_INVALID_IDX;
            }
            warp_argmax_reduce(maxval, argmax);
        }
    }
}

static __global__ void argmax_f32_single(
        const float * __restrict__ x,
        int32_t     * __restrict__ dst,
        const int64_t              ncols) {
    const int64_t row  = blockIdx.x;
    const float * rowx = x + row * ncols;

    float   maxval = -INFINITY;
    int32_t argmax = ARGMAX_INVALID_IDX;
    argmax_scan_row(rowx, ncols, static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x), maxval, argmax);
    block_argmax_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = (argmax == ARGMAX_INVALID_IDX || argmax_is_nan(rowx[0])) ? 0 : argmax;
    }
}

static __global__ void argmax_f32_stage1(
        const float * __restrict__ x,
        argmax_pair * __restrict__ partials,
        const int64_t              ncols) {
    const int64_t row     = blockIdx.y;
    const int64_t bidx    = blockIdx.x;
    const float * rowx    = x + row * ncols;
    const int64_t gtid    = bidx * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
    const int64_t gstride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    float   maxval = -INFINITY;
    int32_t argmax = ARGMAX_INVALID_IDX;
    argmax_scan_row(rowx, ncols, gtid, gstride, maxval, argmax);
    block_argmax_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        partials[row * static_cast<int64_t>(gridDim.x) + bidx] = { maxval, argmax };
    }
}

static __global__ void argmax_f32_stage2(
        const argmax_pair * __restrict__ partials,
        const float       * __restrict__ x,
        int32_t           * __restrict__ dst,
        const int32_t                    blocks_per_row,
        const int64_t                    ncols) {
    const int64_t       row          = blockIdx.x;
    const argmax_pair * row_partials = partials + row * static_cast<int64_t>(blocks_per_row);

    float   maxval = -INFINITY;
    int32_t argmax = ARGMAX_INVALID_IDX;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < blocks_per_row; i += static_cast<int32_t>(blockDim.x)) {
        const argmax_pair p = row_partials[i];
        if (argmax_better(p.val, p.idx, maxval, argmax)) {
            maxval = p.val;
            argmax = p.idx;
        }
    }
    block_argmax_reduce(maxval, argmax);

    if (threadIdx.x == 0) {
        dst[row] = (argmax == ARGMAX_INVALID_IDX || argmax_is_nan(x[row * ncols])) ? 0 : argmax;
    }
}

static int32_t argmax_blocks_per_row(const int64_t ne00, const int64_t nrows) {
    if (nrows <= 0 || nrows > ARGMAX_TWO_STAGE_MAX_ROWS || ne00 < ARGMAX_TWO_STAGE_MIN_COLS) {
        return 1;
    }
    const int64_t blocks = (ne00 + ARGMAX_STAGE1_CHUNK - 1) / ARGMAX_STAGE1_CHUNK;
    return static_cast<int32_t>(std::min<int64_t>(ARGMAX_MAX_BLOCKS_PER_ROW, std::max<int64_t>(2, blocks)));
}

size_t ggml_cuda_argmax_pool_size(const ggml_tensor * node) {
    const ggml_tensor * src0  = node->src[0];
    const int64_t       ne00  = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int32_t       bpr   = argmax_blocks_per_row(ne00, nrows);
    if (bpr <= 1) {
        return 0;
    }
    return ggml_cuda_pool_alloc_size(static_cast<size_t>(nrows) * static_cast<size_t>(bpr) * sizeof(argmax_pair));
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    if (ne00 <= 0 || nrows <= 0) {
        return;
    }
    GGML_ASSERT(ne00 <= INT32_MAX);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int32_t bpr = argmax_blocks_per_row(ne00, nrows);
    if (bpr > 1) {
        // Single pool allocation keeps LIFO release and CUDA Graph capture strictly deterministic.
        ggml_cuda_pool_alloc<argmax_pair> partials(ctx.pool(), static_cast<size_t>(nrows) * static_cast<size_t>(bpr));

        const dim3 s1_grid(static_cast<unsigned int>(bpr), static_cast<unsigned int>(nrows), 1);
        const dim3 s1_block(ARGMAX_STAGE1_THREADS, 1, 1);
        argmax_f32_stage1<<<s1_grid, s1_block, 0, stream>>>(src0_d, partials.get(), ne00);

        const int32_t s2_threads = std::min<int32_t>(
            1024, ((bpr + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE);
        const dim3 s2_grid(static_cast<unsigned int>(nrows), 1, 1);
        const dim3 s2_block(static_cast<unsigned int>(s2_threads), 1, 1);
        argmax_f32_stage2<<<s2_grid, s2_block, 0, stream>>>(partials.get(), src0_d, dst_d, bpr, ne00);
        return;
    }

    const int64_t n_work      = (ne00 + 3) / 4;
    const int64_t num_threads = std::min<int64_t>(
        1024, std::max<int64_t>(WARP_SIZE, ((n_work + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE));
    const dim3 blocks_dim(static_cast<unsigned int>(num_threads), 1, 1);
    const dim3 blocks_num(static_cast<unsigned int>(nrows), 1, 1);

    argmax_f32_single<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
