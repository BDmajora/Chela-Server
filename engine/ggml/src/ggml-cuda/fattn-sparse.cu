#include "fattn-sparse.cuh"

#include <cfloat>
#include <cstdint>
#include <cstring>

// Compact finite (> -FLT_MAX/2) FP16 mask column indices and values for each (i1, i3) query row.
// Output layout:
//   sp_buf[0 .. GGML_PAD(n_rows, 32) - 1]         = sp_count[row] (<= n_kv_max)
//   sp_buf[count_ints + row * sp_stride + k]       = raw KV column index (0 <= k < sp_count[row])
//   sp_mask[row * sp_stride + k]                   = finite mask value at that KV column
//   [sp_count[row], GGML_PAD(sp_count[row], 128))  padded with sp_idx[0] and 0.0f so MMA cp.async
//                                                  loads stay strictly in-bounds without OOB checks.
static __global__ void flash_attn_sparse_idx_kernel(
        const char * __restrict__ mask,
        int32_t    * __restrict__ sp_buf,
        half       * __restrict__ sp_mask,
        const int32_t kv_len,
        const int32_t ne01,
        const int32_t nb31,
        const int64_t nb33,
        const int32_t n_kv_max,
        const int32_t sp_stride,
        const int32_t count_ints) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps     = BLOCK_SIZE / warp_size;

    const int tid     = threadIdx.x;
    const int warp_id = tid / warp_size;
    const int lane_id = tid % warp_size;

    const int i1  = blockIdx.x;
    const int i3  = blockIdx.y;
    const int row = i3 * ne01 + i1;

    const char * mask_row_c = mask + int64_t(i3) * nb33 + int64_t(i1) * nb31;
    const half * mask_row   = (const half *) mask_row_c;
    const bool   aligned16  = (((uintptr_t) mask_row_c) & 15u) == 0u;

    int32_t * row_sp_idx  = sp_buf  + count_ints + int64_t(row) * sp_stride;
    half    * row_sp_mask = sp_mask +              int64_t(row) * sp_stride;

    __shared__ int warp_totals[nwarps];
    __shared__ int warp_offsets[nwarps];
    __shared__ int chunk_total;
    __shared__ int first_idx_sh;

    constexpr float neg_limit = -FLT_MAX / 2.0f;
    constexpr int   STEP      = BLOCK_SIZE * 8;

    int total = 0;
    for (int base = 0; base < kv_len; base += STEP) {
        const int j0 = base + tid * 8;
        half vals[8];
        uint32_t bits = 0u;

        if (aligned16 && j0 + 8 <= kv_len) {
            const uint4 v = *reinterpret_cast<const uint4 *>(mask_row + j0);
            memcpy(vals, &v, sizeof(vals));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (__half2float(vals[e]) > neg_limit) {
                    bits |= (1u << e);
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (j0 + e < kv_len) {
                    vals[e] = mask_row[j0 + e];
                    if (__half2float(vals[e]) > neg_limit) {
                        bits |= (1u << e);
                    }
                }
            }
        }

        const int local_cnt = __popc(bits);
        const int warp_inc  = warp_prefix_inclusive_sum<int, warp_size>(local_cnt);
        const int warp_exc  = warp_inc - local_cnt;

        if (lane_id == warp_size - 1) {
            warp_totals[warp_id] = warp_inc;
        }
        __syncthreads();

        if (warp_id == 0) {
            const int v = lane_id < nwarps ? warp_totals[lane_id] : 0;
            const int inc = warp_prefix_inclusive_sum<int, warp_size>(v);
            if (lane_id < nwarps) {
                warp_offsets[lane_id] = inc - v;
            }
            if (lane_id == nwarps - 1) {
                chunk_total = inc;
            }
        }
        __syncthreads();

        const int step_tot = chunk_total;
        if (bits != 0u) {
            int pos = total + warp_offsets[warp_id] + warp_exc;
            while (bits != 0u) {
                const int b = __ffs(bits) - 1;
                if (pos < n_kv_max) {
                    row_sp_idx[pos]  = j0 + b;
                    row_sp_mask[pos] = vals[b];
                    if (pos == 0) {
                        first_idx_sh = j0 + b;
                    }
                }
                ++pos;
                bits &= bits - 1u;
            }
        }

        total += step_tot;
        if (total >= n_kv_max) {
            break;
        }
    }

    const int final_cnt = total < n_kv_max ? total : n_kv_max;
    if (tid == 0) {
        sp_buf[row] = final_cnt;
    }

    if (final_cnt > 0) {
        __syncthreads();
        const int  fill_idx = first_idx_sh;
        const int  pad_end  = (final_cnt + 127) & ~127;
        const half zero_h   = __float2half(0.0f);
        for (int k = final_cnt + tid; k < pad_end; k += BLOCK_SIZE) {
            row_sp_idx[k]  = fill_idx;
            row_sp_mask[k] = zero_h;
        }
    }
}

// Compact valid (0 <= idx < kv_len) I32 sparse KV indices for each (i1, i3) query row in O(idx_len).
static __global__ void flash_attn_sparse_idx_i32_kernel(
        const char * __restrict__ mask,
        int32_t    * __restrict__ sp_buf,
        const int32_t idx_len,
        const int32_t kv_len,
        const int32_t ne01,
        const int32_t nb31,
        const int64_t nb33,
        const int32_t n_kv_max,
        const int32_t sp_stride,
        const int32_t count_ints) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps     = BLOCK_SIZE / warp_size;

    const int tid     = threadIdx.x;
    const int warp_id = tid / warp_size;
    const int lane_id = tid % warp_size;

    const int i1  = blockIdx.x;
    const int i3  = blockIdx.y;
    const int row = i3 * ne01 + i1;

    const char    * mask_row_c = mask + int64_t(i3) * nb33 + int64_t(i1) * nb31;
    const int32_t * mask_row   = (const int32_t *) mask_row_c;
    const bool      aligned16  = (((uintptr_t) mask_row_c) & 15u) == 0u;

    int32_t * row_sp_idx = sp_buf + count_ints + int64_t(row) * sp_stride;

    __shared__ int warp_totals[nwarps];
    __shared__ int warp_offsets[nwarps];
    __shared__ int chunk_total;
    __shared__ int first_idx_sh;

    constexpr int STEP = BLOCK_SIZE * 8;

    int total = 0;
    for (int base = 0; base < idx_len; base += STEP) {
        const int j0 = base + tid * 8;
        int32_t vals[8];
        uint32_t bits = 0u;

        if (aligned16 && j0 + 8 <= idx_len) {
            const int4 v0 = *reinterpret_cast<const int4 *>(mask_row + j0);
            const int4 v1 = *reinterpret_cast<const int4 *>(mask_row + j0 + 4);
            vals[0] = v0.x; vals[1] = v0.y; vals[2] = v0.z; vals[3] = v0.w;
            vals[4] = v1.x; vals[5] = v1.y; vals[6] = v1.z; vals[7] = v1.w;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (vals[e] >= 0 && vals[e] < kv_len) {
                    bits |= (1u << e);
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (j0 + e < idx_len) {
                    vals[e] = mask_row[j0 + e];
                    if (vals[e] >= 0 && vals[e] < kv_len) {
                        bits |= (1u << e);
                    }
                }
            }
        }

        const int local_cnt = __popc(bits);
        const int warp_inc  = warp_prefix_inclusive_sum<int, warp_size>(local_cnt);
        const int warp_exc  = warp_inc - local_cnt;

        if (lane_id == warp_size - 1) {
            warp_totals[warp_id] = warp_inc;
        }
        __syncthreads();

        if (warp_id == 0) {
            const int v = lane_id < nwarps ? warp_totals[lane_id] : 0;
            const int inc = warp_prefix_inclusive_sum<int, warp_size>(v);
            if (lane_id < nwarps) {
                warp_offsets[lane_id] = inc - v;
            }
            if (lane_id == nwarps - 1) {
                chunk_total = inc;
            }
        }
        __syncthreads();

        const int step_tot = chunk_total;
        if (bits != 0u) {
            int pos = total + warp_offsets[warp_id] + warp_exc;
            while (bits != 0u) {
                const int b = __ffs(bits) - 1;
                if (pos < n_kv_max) {
                    row_sp_idx[pos] = vals[b];
                    if (pos == 0) {
                        first_idx_sh = vals[b];
                    }
                }
                ++pos;
                bits &= bits - 1u;
            }
        }

        total += step_tot;
        if (total >= n_kv_max) {
            break;
        }
    }

    const int final_cnt = total < n_kv_max ? total : n_kv_max;
    if (tid == 0) {
        sp_buf[row] = final_cnt;
    }

    if (final_cnt > 0) {
        __syncthreads();
        const int fill_idx = first_idx_sh;
        const int pad_end  = (final_cnt + 127) & ~127;
        for (int k = final_cnt + tid; k < pad_end; k += BLOCK_SIZE) {
            row_sp_idx[k] = fill_idx;
        }
    }
}

void ggml_cuda_flash_attn_sparse_compact(
        const ggml_tensor * Q,
        const ggml_tensor * K,
        const ggml_tensor * mask,
        int32_t           * sp_buf,
        half              * sp_mask,
        int32_t             n_kv_max,
        int32_t             sp_stride,
        cudaStream_t        stream) {
    const int64_t n_rows     = Q->ne[1] * mask->ne[3];
    const int32_t count_ints = (int32_t) GGML_PAD(n_rows, 32);

    const dim3 blocks_num((unsigned) Q->ne[1], (unsigned) mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);

    if (mask->type == GGML_TYPE_I32) {
        flash_attn_sparse_idx_i32_kernel<<<blocks_num, block_dim, 0, stream>>>(
            (const char *) mask->data,
            sp_buf,
            (int32_t) mask->ne[0],
            (int32_t) K->ne[1],
            (int32_t) Q->ne[1],
            (int32_t) mask->nb[1],
            (int64_t) mask->nb[3],
            n_kv_max,
            sp_stride,
            count_ints);
    } else {
        flash_attn_sparse_idx_kernel<<<blocks_num, block_dim, 0, stream>>>(
            (const char *) mask->data,
            sp_buf,
            sp_mask,
            (int32_t) K->ne[1],
            (int32_t) Q->ne[1],
            (int32_t) mask->nb[1],
            (int64_t) mask->nb[3],
            n_kv_max,
            sp_stride,
            count_ints);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Generic FP32-accumulated sparse FlashAttention fallback kernel covering all head dims <= 576,
// MHA, ALiBi, softcap, sinks, unaligned strides, quantized KV (converted to F16), and non-MMA GPUs.
static __global__ void flash_attn_sparse_fallback_kernel(
        const char    * __restrict__ Q,
        const char    * __restrict__ K,
        const char    * __restrict__ V,
        const int32_t * __restrict__ sp_buf,
        const half    * __restrict__ sp_mask,
        const float   * __restrict__ sinks,
        float         * __restrict__ dst,
        float2        * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t DKQ, const int32_t DV,
        const int32_t ne01, const int32_t ne02,
        const int32_t nb01, const int32_t nb02, const int64_t nb03,
        const int32_t ne12,
        const int32_t nb11, const int32_t nb12, const int64_t nb13,
        const int32_t nb21, const int32_t nb22, const int64_t nb23,
        const int32_t ne33,
        const int32_t sp_stride,
        const int32_t count_ints) {
    constexpr int BLOCK_SIZE = 128;
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps     = BLOCK_SIZE / warp_size;
    constexpr int MAX_DV_PER_LANE = 512 / warp_size; // 16 on wave32, 8 on wave64

    const int tid     = threadIdx.x;
    const int warp_id = tid / warp_size;
    const int lane_id = tid % warp_size;

    const int j        = blockIdx.x;
    const int pb       = blockIdx.y;
    const int sequence = blockIdx.z / ne02;
    const int head     = blockIdx.z - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;
    const int head_kv   = head / gqa_ratio;

    const int mask_row = (sequence % ne33) * ne01 + j;
    const int sp_cnt   = sp_buf[mask_row];

    const int32_t * row_idx  = sp_buf  + count_ints + int64_t(mask_row) * sp_stride;
    const half    * row_mask = sp_mask ? (sp_mask + int64_t(mask_row) * sp_stride) : nullptr;

    const float * Q_row = (const float *) (Q + nb03 * sequence + int64_t(nb02) * head + int64_t(nb01) * j);
    const char  * K_hd  = K + nb13 * sequence + int64_t(nb12) * head_kv;
    const char  * V_hd  = V + nb23 * sequence + int64_t(nb22) * head_kv;

    __shared__ float q_sh[576];
    for (int d = tid; d < DKQ; d += BLOCK_SIZE) {
        q_sh[d] = Q_row[d] * scale;
    }
    __syncthreads();

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1);

    float m_w = -FLT_MAX / 2.0f;
    float l_w = 0.0f;
    float acc[MAX_DV_PER_LANE];
#pragma unroll
    for (int r = 0; r < MAX_DV_PER_LANE; ++r) {
        acc[r] = 0.0f;
    }

    const int dkq2 = DKQ / 2;
    const int dv2  = DV  / 2;

    for (int k = pb * nwarps + warp_id; k < sp_cnt; k += gridDim.y * nwarps) {
        const int kv_idx = row_idx[k];
        const half2 * K_row2 = (const half2 *) (K_hd + int64_t(kv_idx) * nb11);
        const half2 * V_row2 = (const half2 *) (V_hd + int64_t(kv_idx) * nb21);

        float dot = 0.0f;
        for (int d2 = lane_id; d2 < dkq2; d2 += warp_size) {
            const float2 kf = __half22float2(K_row2[d2]);
            dot += kf.x * q_sh[2 * d2 + 0] + kf.y * q_sh[2 * d2 + 1];
        }
        dot = warp_reduce_sum<warp_size>(dot);

        if (logit_softcap != 0.0f) {
            dot = logit_softcap * tanhf(dot);
        }
        if (row_mask) {
            dot += slope * __half2float(row_mask[k]);
        }

        const float m_new = fmaxf(m_w, dot);
        const float diff_old = m_w - m_new;
        const float alpha = diff_old >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_old) : 0.0f;
        const float p     = expf(dot - m_new);
        m_w = m_new;
        l_w = l_w * alpha + p;

        int r = 0;
        for (int d2 = lane_id; d2 < dv2; d2 += warp_size, r += 2) {
            const float2 vf = __half22float2(V_row2[d2]);
            acc[r + 0] = acc[r + 0] * alpha + p * vf.x;
            acc[r + 1] = acc[r + 1] * alpha + p * vf.y;
        }
    }

    __shared__ float warp_m[nwarps];
    __shared__ float warp_l[nwarps];
    __shared__ float warp_v[nwarps][512];

    if (lane_id == 0) {
        warp_m[warp_id] = m_w;
        warp_l[warp_id] = l_w;
    }
    {
        int r = 0;
        for (int d2 = lane_id; d2 < dv2; d2 += warp_size, r += 2) {
            warp_v[warp_id][2 * d2 + 0] = acc[r + 0];
            warp_v[warp_id][2 * d2 + 1] = acc[r + 1];
        }
    }
    __syncthreads();

    float m_all = warp_m[0];
#pragma unroll
    for (int w = 1; w < nwarps; ++w) {
        m_all = fmaxf(m_all, warp_m[w]);
    }
    float sink_val = -FLT_MAX / 2.0f;
    if (sinks && pb == 0) {
        sink_val = sinks[head];
        m_all = fmaxf(m_all, sink_val);
    }

    float scales[nwarps];
    float l_all = 0.0f;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        const float diff = warp_m[w] - m_all;
        scales[w] = diff >= SOFTMAX_FTZ_THRESHOLD ? expf(diff) : 0.0f;
        l_all += scales[w] * warp_l[w];
    }
    if (sinks && pb == 0) {
        const float diff_s = sink_val - m_all;
        l_all += diff_s >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_s) : 0.0f;
    }

    const int j_dst_unrolled = ((sequence * ne01 + j) * ne02 + head) * gridDim.y + pb;
    const float inv_l = (gridDim.y == 1) ? (l_all == 0.0f ? 0.0f : 1.0f / l_all) : 1.0f;

    float * dst_out = dst + int64_t(j_dst_unrolled) * DV;
    for (int d = tid; d < DV; d += BLOCK_SIZE) {
        float val = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            val += scales[w] * warp_v[w][d];
        }
        dst_out[d] = val * inv_l;
    }

    if (gridDim.y > 1 && tid == 0) {
        dst_meta[j_dst_unrolled] = make_float2(m_all, l_all);
    }
}

static __global__ void flash_attn_sparse_combine_kernel(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float        * __restrict__ dst,
        const int32_t DV,
        const int32_t parallel_blocks) {
    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int64_t j_dst_unrolled = (int64_t(sequence) * ne01 + col) * ne02 + head;
    VKQ_parts += j_dst_unrolled * parallel_blocks * DV;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled * DV;

    extern __shared__ float2 meta[];
    for (int i = threadIdx.x; i < parallel_blocks; i += blockDim.x) {
        meta[i] = VKQ_meta[i];
    }
    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = fmaxf(kqmax, meta[l].x);
    }

    for (int d = threadIdx.x; d < DV; d += blockDim.x) {
        float num = 0.0f;
        float den = 0.0f;
        for (int l = 0; l < parallel_blocks; ++l) {
            const float diff = meta[l].x - kqmax;
            const float sc   = diff >= SOFTMAX_FTZ_THRESHOLD ? expf(diff) : 0.0f;
            num += sc * VKQ_parts[int64_t(l) * DV + d];
            den += sc * meta[l].y;
        }
        dst[d] = den == 0.0f ? 0.0f : (num / den);
    }
}

void ggml_cuda_flash_attn_ext_sparse_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    ggml_tensor * KQV = dst;

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const bool is_sparse_idx = mask && ggml_flash_attn_ext_get_mask_mode(dst) == GGML_FLASH_ATTN_MASK_SPARSE_IDX;
    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);
    GGML_ASSERT(Q->ne[0] <= 576 && V->ne[0] <= 512 && Q->ne[0] % 2 == 0 && V->ne[0] % 2 == 0);
    GGML_ASSERT(mask && (is_sparse_idx ? mask->type == GGML_TYPE_I32 : mask->type == GGML_TYPE_F16) && mask->ne[2] == 1);

    const int32_t n_kv_max   = ggml_cuda_flash_attn_sparse_n_kv_max(dst);
    GGML_ASSERT(n_kv_max > 0);
    const int32_t sp_stride  = (int32_t) GGML_PAD((int64_t) n_kv_max, 128);
    const int64_t n_rows     = Q->ne[1] * mask->ne[3];
    const int64_t count_ints = GGML_PAD(n_rows, 32);
    const size_t  sp_buf_el  = size_t(count_ints + n_rows * sp_stride);
    const size_t  sp_mask_el = is_sparse_idx ? 0 : size_t(n_rows * sp_stride);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;

    size_t * pool_size_query = ggml_cuda_fattn_pool_size_query;
    auto counted = [pool_size_query](size_t bytes) {
        *pool_size_query += ggml_cuda_pool_alloc_size(bytes);
    };

    ggml_cuda_pool_alloc<half>    K_f16(pool);
    ggml_cuda_pool_alloc<half>    V_f16(pool);
    ggml_cuda_pool_alloc<int32_t> sp_buf(pool);
    ggml_cuda_pool_alloc<half>    sp_mask(pool);
    ggml_cuda_pool_alloc<float>   dst_tmp(pool);
    ggml_cuda_pool_alloc<float2>  dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    if (K->type != GGML_TYPE_F16 && pool_size_query) {
        counted(ggml_nelements(K) * sizeof(half));
    } else if (K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);
        K_f16.alloc(ggml_nelements(K));
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16.ptr, ggml_nelements(K), main_stream);
            nb11 = nb11 * bs * sizeof(half) / ts;
            nb12 = nb12 * bs * sizeof(half) / ts;
            nb13 = nb13 * bs * sizeof(half) / ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            to_fp16(K_data, K_f16.ptr, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                    nb11 / ts, nb12 / ts, nb13 / ts, main_stream);
            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16.ptr;
    }

    if (V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else if (pool_size_query) {
            counted(ggml_nelements(V) * sizeof(half));
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);
            V_f16.alloc(ggml_nelements(V));
            if (ggml_is_contiguously_allocated(V)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16.ptr, ggml_nelements(V), main_stream);
                nb21 = nb21 * bs * sizeof(half) / ts;
                nb22 = nb22 * bs * sizeof(half) / ts;
                nb23 = nb23 * bs * sizeof(half) / ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                to_fp16(V_data, V_f16.ptr, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                        nb21 / ts, nb22 / ts, nb23 / ts, main_stream);
                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16.ptr;
        }
    }

    if (pool_size_query) {
        counted(sp_buf_el  * sizeof(int32_t));
        if (!is_sparse_idx) {
            counted(sp_mask_el * sizeof(half));
        }
    } else {
        sp_buf.alloc(sp_buf_el);
        if (!is_sparse_idx) {
            sp_mask.alloc(sp_mask_el);
        }
        ggml_cuda_flash_attn_sparse_compact(Q, K, mask, sp_buf.ptr, is_sparse_idx ? nullptr : sp_mask.ptr, n_kv_max, sp_stride, main_stream);
    }

    const int64_t ntiles_dst = Q->ne[1] * Q->ne[2] * Q->ne[3];
    int parallel_blocks = 1;
    if (n_kv_max >= 64 && ntiles_dst < nsm * 4) {
        const int target = (int) ((nsm * 4) / std::max<int64_t>(1, ntiles_dst));
        parallel_blocks = std::max(1, std::min(32, std::min(target, n_kv_max / 32)));
    }

    if (parallel_blocks > 1) {
        if (pool_size_query) {
            counted(size_t(parallel_blocks) * ggml_nelements(KQV) * sizeof(float));
            counted(size_t(parallel_blocks) * ggml_nrows(KQV)     * sizeof(float2));
        } else {
            dst_tmp.alloc(size_t(parallel_blocks) * ggml_nelements(KQV));
            dst_tmp_meta.alloc(size_t(parallel_blocks) * ggml_nrows(KQV));
        }
    }

    if (pool_size_query) {
        return;
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = (uint32_t) Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const dim3 blocks_num((unsigned) Q->ne[1], (unsigned) parallel_blocks, (unsigned) (Q->ne[2] * Q->ne[3]));
    const dim3 block_dim(128, 1, 1);

    flash_attn_sparse_fallback_kernel<<<blocks_num, block_dim, 0, main_stream>>>(
        (const char *) Q->data,
        K_data,
        V_data,
        sp_buf.ptr,
        is_sparse_idx ? nullptr : sp_mask.ptr,
        sinks ? (const float *) sinks->data : nullptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data,
        dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        (int32_t) Q->ne[0], (int32_t) V->ne[0],
        (int32_t) Q->ne[1], (int32_t) Q->ne[2],
        (int32_t) Q->nb[1], (int32_t) Q->nb[2], (int64_t) Q->nb[3],
        (int32_t) K->ne[2],
        (int32_t) nb11, (int32_t) nb12, (int64_t) nb13,
        (int32_t) nb21, (int32_t) nb22, (int64_t) nb23,
        (int32_t) mask->ne[3],
        sp_stride,
        (int32_t) count_ints);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 blocks_num_combine((unsigned) Q->ne[1], (unsigned) Q->ne[2], (unsigned) Q->ne[3]);
        const dim3 block_dim_combine(std::min<unsigned>(256u, (unsigned) V->ne[0]), 1, 1);
        const size_t nbytes_shared_combine = size_t(parallel_blocks) * sizeof(float2);

        flash_attn_sparse_combine_kernel<<<blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream>>>(
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, (int32_t) V->ne[0], parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}
