#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

static constexpr size_t GGML_CUDA_FA_SPARSE_MAX_BYTES = 256ull * 1024ull * 1024ull;

// Returns the finite-entry upper bound n_kv_max when sparse execution applies, or 0 for dense execution.
static inline int32_t ggml_cuda_flash_attn_sparse_n_kv_max(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    if (!mask || mask->ne[2] != 1) {
        return 0;
    }
    const auto is_turbo = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_TURBO2_0 || t->type == GGML_TYPE_TURBO3_0 || t->type == GGML_TYPE_TURBO4_0;
    };
    if (is_turbo(K) || is_turbo(dst->src[2])) {
        return 0; // the sparse kernels read no TurboQuant blocks
    }
    const enum ggml_flash_attn_mask_mode mask_mode = ggml_flash_attn_ext_get_mask_mode(dst);
    if (mask_mode == GGML_FLASH_ATTN_MASK_SPARSE_IDX) {
        if (mask->type != GGML_TYPE_I32 || mask->ne[0] < 1 || Q->ne[1] <= 0 || mask->ne[3] <= 0) {
            return 0;
        }
        int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
        if (n_kv_max <= 0 || n_kv_max > mask->ne[0]) {
            n_kv_max = (int32_t) mask->ne[0];
        }
        const int64_t sp_stride = GGML_PAD((int64_t) n_kv_max, 128);
        const size_t  one_row_bytes = size_t(32 + sp_stride) * sizeof(int32_t);
        if (one_row_bytes > GGML_CUDA_FA_SPARSE_MAX_BYTES) {
            return 0;
        }
        return n_kv_max;
    }
    if (mask_mode != GGML_FLASH_ATTN_MASK_DENSE || mask->type != GGML_TYPE_F16) {
        return 0;
    }
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t kv       = K->ne[1];
    if (n_kv_max <= 0 || kv < ggml_flash_attn_sparse_min_kv(n_kv_max)) {
        return 0;
    }
    const int64_t sp_stride = GGML_PAD((int64_t) n_kv_max, 128);
    const int64_t n_rows    = Q->ne[1] * mask->ne[3];
    if (n_rows <= 0) {
        return 0;
    }
    const int64_t count_ints = GGML_PAD(n_rows, 32);
    const size_t  idx_bytes  = size_t(count_ints + n_rows * sp_stride) * sizeof(int32_t);
    const size_t  mask_bytes = size_t(n_rows * sp_stride) * sizeof(half);
    if (idx_bytes + mask_bytes > GGML_CUDA_FA_SPARSE_MAX_BYTES) {
        return 0;
    }
    return n_kv_max;
}

void ggml_cuda_flash_attn_sparse_compact(
        const ggml_tensor * Q,
        const ggml_tensor * K,
        const ggml_tensor * mask,
        int32_t           * sp_buf,
        half              * sp_mask,
        int32_t             n_kv_max,
        int32_t             sp_stride,
        cudaStream_t        stream);

void ggml_cuda_flash_attn_ext_sparse_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Stream-K fixup kernels matching the L2-friendly (sequence, z_KV, jt, zt_gqa, k) sparse grid ordering.
template<int D, int ncols1, int ncols2>
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform_sparse(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_z) {
    constexpr int ncols = ncols1*ncols2;

    const int tile_idx = blockIdx.x;
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_z);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int jt       = dm2.x;
    const int zt_gqa   = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2;

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];
        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    *dst = rowsum == 0.0f ? 0.0f : (dst_val / rowsum);
}

template <int D, int ncols1, int ncols2>
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general_sparse(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_z,
        const uint3 fd_iter_k) {
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    const uint2 dm0 = fast_div_modulo(kbc0,  fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_z);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int jt       = dm2.x;
    const int zt_gqa   = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2;

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while (true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) {
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];
        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    *dst = rowsum == 0.0f ? 0.0f : (dst_val / rowsum);
}

template <int DV, int ncols1, int ncols2>
void launch_fattn_sparse_mma(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps,
    const size_t nbytes_shared, const int nbatch_fa, const int warp_size = WARP_SIZE
) {
    constexpr int ncols = ncols1 * ncols2;
    static_assert(ncols1 == 1, "sparse MMA requires ncols1 == 1");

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
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    size_t * pool_size_query = ggml_cuda_fattn_pool_size_query;
    auto counted = [pool_size_query](size_t bytes) {
        *pool_size_query += ggml_cuda_pool_alloc_size(bytes);
    };

    ggml_cuda_pool_alloc<half>    K_f16(pool);
    ggml_cuda_pool_alloc<half>    V_f16(pool);
    ggml_cuda_pool_alloc<int32_t> sp_buf(pool);
    ggml_cuda_pool_alloc<half>    sp_mask(pool);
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
        counted(ggml_nelements(K)*sizeof(half));
    } else if (K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        K_f16.alloc(ggml_nelements(K));
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16.ptr, ggml_nelements(K), main_stream);
            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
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
            counted(ggml_nelements(V)*sizeof(half));
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            V_f16.alloc(ggml_nelements(V));
            if (ggml_is_contiguously_allocated(V)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16.ptr, ggml_nelements(V), main_stream);
                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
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

    const int ntiles_x     = (int) Q->ne[1];
    const int gqa_ratio    = (int) (Q->ne[2] / K->ne[2]);
    const int ntiles_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * (int) K->ne[2] * (int) Q->ne[3];
    const int ntiles_KV    = (n_kv_max + nbatch_fa - 1) / nbatch_fa;

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);

    const int max_blocks = max_blocks_per_sm * nsm;
    const int tiles_nwaves = (ntiles_dst + max_blocks - 1) / max_blocks;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks * tiles_nwaves);

    const bool use_stream_k = cc >= GGML_CUDA_CC_ADA_LOVELACE || amd_wmma_available(cc) || tiles_efficiency_percent < 75;

    dim3 blocks_num(ntiles_dst, 1, 1);
    if (use_stream_k) {
        const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV * ntiles_dst);
        const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
        const int max_efficiency_loss_percent = 5;
        const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
            ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
            : 100;
        const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
            ? nblocks_stream_k_rounded
            : nblocks_stream_k_raw;
        blocks_num.x = nblocks_stream_k;
    }

    if (ntiles_dst % blocks_num.x != 0) {
        if (pool_size_query) {
            counted(size_t(blocks_num.x) * ncols * (2 + DV/2) * sizeof(float2));
        } else {
            dst_tmp_meta.alloc(size_t(blocks_num.x) * ncols * (2 + DV/2));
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
    const uint3 ne01 = init_fastdiv_values((uint32_t) Q->ne[1]);

    const int32_t sp_mask_nb31 = sp_stride * (int32_t) sizeof(half);
    const int64_t sp_mask_nb33 = (int64_t) Q->ne[1] * sp_mask_nb31;

    GGML_ASSERT(block_dim.x % warp_size == 0);
    fattn_kernel<<<blocks_num, block_dim, nbytes_shared, main_stream>>>(
        (const char *) Q->data,
        K_data,
        V_data,
        (const char *) (is_sparse_idx ? nullptr : sp_mask.ptr),
        sinks ? ((const char *) sinks->data) : nullptr,
        sp_buf.ptr,
        (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01, Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], n_kv_max, K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        Q->ne[1], 1, mask->ne[3],
        sp_mask_nb31, sp_mask_nb33, sp_mask_nb33
    );
    CUDA_CHECK(cudaGetLastError());

    if ((int) blocks_num.x % ntiles_dst == 0 && (int) blocks_num.x > ntiles_dst) {
        const int nblocks_sk = (int) blocks_num.x;
        const int bpt        = nblocks_sk / ntiles_dst;

        const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
        const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
        const uint3 fd2 = init_fastdiv_values(ntiles_z_gqa);

        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine = {(unsigned) ntiles_dst, ncols1, ncols2};

        flash_attn_stream_k_fixup_uniform_sparse<DV, ncols1, ncols2>
            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
            ((float *) KQV->data, dst_tmp_meta.ptr,
             Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
             gqa_ratio, bpt, fd0, fd1, fd2);
    } else if (ntiles_dst % blocks_num.x != 0) {
        const int total_work = ntiles_KV * ntiles_dst;

        const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
        const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
        const uint3 fd_k_z        = init_fastdiv_values(ntiles_KV * ntiles_z_gqa);
        const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

        flash_attn_stream_k_fixup_general_sparse<DV, ncols1, ncols2>
            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
            ((float *) KQV->data, dst_tmp_meta.ptr,
             Q->ne[1], Q->ne[2], gqa_ratio, total_work,
             fd_k_j_z_ne12, fd_k_j_z, fd_k_z, fd_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

#define DECL_FATTN_MMA_F16_SPARSE_CASE(DKQ, DV, ncols1, ncols2)                    \
    template void ggml_cuda_flash_attn_ext_mma_f16_sparse_case                     \
    <DKQ, DV, ncols1, ncols2>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

template <int DKQ, int DV, int ncols1, int ncols2>
void ggml_cuda_flash_attn_ext_mma_f16_sparse_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

extern DECL_FATTN_MMA_F16_SPARSE_CASE( 64,  64, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE( 64,  64, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(128, 128, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(128, 128, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(256, 256, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(256, 256, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(512, 512, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(512, 512, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(576, 512, 1, 16);
