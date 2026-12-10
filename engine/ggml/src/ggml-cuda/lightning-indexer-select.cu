// SPDX-License-Identifier: Apache-2.0
#include "lightning-indexer-select.cuh"
#include "lightning-indexer.cuh"
#include "row-mask.cuh"
#include "top-k-mask.cuh"
#include "top-k.cuh"

#include <algorithm>

// Keep grid.y comfortably beneath the 65535 hardware limit in row_mask_kernel / lightning_indexer.
static constexpr int64_t CUDA_LIS_MAX_TILE_ROWS = 32768;

static ggml_tensor cuda_slice_dim(const ggml_tensor * t, int dim, int64_t r0, int64_t rows) {
    ggml_tensor s = *t;
    const size_t offset = (size_t) r0 * t->nb[dim];
    s.ne[dim] = rows;
    s.data = (char *) t->data + offset;
    if (t->view_src) {
        s.view_offs += offset;
    }
    return s;
}

static ggml_tensor cuda_scratch_2d(ggml_type type, int64_t ne0, int64_t ne1, void * data) {
    ggml_tensor t = {};
    const size_t row_bytes = ggml_row_size(type, ne0);
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = row_bytes;
    t.nb[2] = row_bytes * (size_t) ne1;
    t.nb[3] = t.nb[2];
    t.data  = data;
    return t;
}

size_t ggml_cuda_op_lightning_indexer_select_pool_size(const ggml_tensor * dst) {
    const int64_t n_tokens  = dst->src[0]->ne[2];
    const int64_t n_pool    = dst->src[1]->ne[2];
    const int32_t n_top     = ggml_get_op_params_i32(dst, 0);
    const int32_t n_tile    = ggml_get_op_params_i32(dst, 4);
    const bool    need_mask = dst->src[3]->type == GGML_TYPE_I32;

    if (n_tokens <= 0 || n_pool <= 0 || n_top <= 0 || n_tile <= 0) {
        return 0;
    }

    const int64_t tile_cap = std::min<int64_t>({ (int64_t) n_tile, n_tokens, CUDA_LIS_MAX_TILE_ROWS });
    size_t size = 0;
    if (need_mask) {
        size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_F16, n_pool) * (size_t) tile_cap);
    }
    size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_F32, n_pool) * (size_t) tile_cap);
    size += ggml_cuda_pool_alloc_size(ggml_row_size(GGML_TYPE_I32, n_top)  * (size_t) tile_cap);

    ggml_tensor score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, tile_cap, nullptr);
    ggml_tensor topk_t  = cuda_scratch_2d(GGML_TYPE_I32, n_top,  tile_cap, nullptr);
    topk_t.op     = GGML_OP_TOP_K;
    topk_t.src[0] = &score_t;
    size_t topk_pool = ggml_cuda_op_top_k_pool_size(&topk_t);

    const int64_t tail = n_tokens % tile_cap;
    if (tail > 0) {
        score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, tail, nullptr);
        topk_t  = cuda_scratch_2d(GGML_TYPE_I32, n_top,  tail, nullptr);
        topk_t.op     = GGML_OP_TOP_K;
        topk_t.src[0] = &score_t;
        topk_pool = std::max(topk_pool, ggml_cuda_op_top_k_pool_size(&topk_t));
    }

    return size + topk_pool;
}

void ggml_cuda_op_lightning_indexer_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q           = dst->src[0];
    ggml_tensor       * k           = dst->src[1];
    const ggml_tensor * w           = dst->src[2];
    const ggml_tensor * mask_or_vis = dst->src[3];
    ggml_tensor       * blocks      = dst->src[4];
    const ggml_tensor * extra       = dst->src[5];

    const int64_t n_tokens   = q->ne[2];
    const int64_t n_pool     = k->ne[2];
    const int32_t n_top      = ggml_get_op_params_i32(dst, 0);
    const int32_t n_kv       = ggml_get_op_params_i32(dst, 1);
    const int32_t idx_offset = ggml_get_op_params_i32(dst, 2);
    const int32_t flags      = ggml_get_op_params_i32(dst, 3);
    const int32_t n_tile     = ggml_get_op_params_i32(dst, 4);

    if (n_tokens == 0) {
        return;
    }

    const int64_t orig_tile_cap = std::min<int64_t>(n_tile, n_tokens);
    const int64_t tile_cap      = std::min<int64_t>(orig_tile_cap, CUDA_LIS_MAX_TILE_ROWS);
    const bool    uniform_w     = (orig_tile_cap < n_tokens) && (w->ne[1] == orig_tile_cap);
    const bool    need_mask     = mask_or_vis->type == GGML_TYPE_I32;
    const bool    use_score     = (flags & GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE) != 0;

    ggml_cuda_pool_alloc<half> mask_alloc(ctx.pool());
    if (need_mask) {
        mask_alloc.alloc((size_t) n_pool * (size_t) tile_cap);
    }
    ggml_cuda_pool_alloc<float>   score_alloc(ctx.pool(), (size_t) n_pool * (size_t) tile_cap);
    ggml_cuda_pool_alloc<int32_t> topk_alloc (ctx.pool(), (size_t) n_top  * (size_t) tile_cap);

    for (int64_t row0 = 0; row0 < n_tokens; row0 += tile_cap) {
        const int64_t n = std::min<int64_t>(tile_cap, n_tokens - row0);

        ggml_tensor vis_r;
        ggml_tensor mask_t;
        if (need_mask) {
            vis_r  = cuda_slice_dim(mask_or_vis, 0, row0, n);
            mask_t = cuda_scratch_2d(GGML_TYPE_F16, n_pool, n, mask_alloc.get());
            mask_t.op     = GGML_OP_ROW_MASK;
            mask_t.src[0] = &vis_r;
            ggml_cuda_op_row_mask(ctx, &mask_t);
        } else {
            mask_t = cuda_slice_dim(mask_or_vis, 1, row0, n);
        }

        ggml_tensor q_r = cuda_slice_dim(q, 2, row0, n);
        ggml_tensor w_r = cuda_slice_dim(w, 1, uniform_w ? 0 : row0, n);

        ggml_tensor score_t = cuda_scratch_2d(GGML_TYPE_F32, n_pool, n, score_alloc.get());
        score_t.op     = GGML_OP_LIGHTNING_INDEXER;
        score_t.src[0] = &q_r;
        score_t.src[1] = k;
        score_t.src[2] = &w_r;
        score_t.src[3] = &mask_t;
        ggml_cuda_op_lightning_indexer(ctx, &score_t);

        ggml_tensor topk_t = cuda_scratch_2d(GGML_TYPE_I32, n_top, n, topk_alloc.get());
        topk_t.op     = GGML_OP_TOP_K;
        topk_t.src[0] = &score_t;
        ggml_cuda_op_top_k(ctx, &topk_t);

        ggml_tensor extra_r;
        if (extra) {
            extra_r = cuda_slice_dim(extra, 1, row0, n);
        }
        ggml_tensor dst_t = cuda_slice_dim(dst, 1, row0, n);
        dst_t.op     = GGML_OP_TOP_K_MASK;
        dst_t.src[0] = &topk_t;
        dst_t.src[1] = use_score ? nullptr : &mask_t;
        dst_t.src[2] = use_score ? &score_t : nullptr;
        dst_t.src[3] = blocks;
        dst_t.src[4] = extra ? &extra_r : nullptr;
        ggml_set_op_params_i32(&dst_t, 0, n_kv);
        ggml_set_op_params_i32(&dst_t, 1, idx_offset);
        ggml_cuda_op_top_k_mask(ctx, &dst_t);
    }
}
