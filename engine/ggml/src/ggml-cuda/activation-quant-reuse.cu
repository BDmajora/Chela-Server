// SPDX-License-Identifier: Apache-2.0
#include "activation-quant-reuse.cuh"
#include "activation-quant-reuse.h"
#include "mmvq.cuh"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

static_assert(GGML_CUDA_MMVQ_MAX_BATCH == MMVQ_MAX_BATCH_SIZE,
    "activation-quant-reuse MMVQ batch constant mismatch");
static_assert(GGML_CUDA_ACT_QUANT_ROW_PADDING == MATRIX_ROW_PADDING,
    "activation-quant-reuse MATRIX_ROW_PADDING mismatch");
static_assert(GGML_CUDA_ACT_QUANT_QK8_1 == QK8_1,
    "activation-quant-reuse QK8_1 mismatch");
static_assert(GGML_CUDA_ACT_QUANT_BLOCK_Q8_1_BYTES == sizeof(block_q8_1),
    "activation-quant-reuse block_q8_1 size mismatch");
static_assert(ggml_cuda_pool_alloc_size(1) == GGML_CUDA_ACT_QUANT_POOL_ALIGN,
    "activation-quant-reuse pool alignment mismatch");

namespace {

static bool activation_quant_reuse_enabled() {
    return true;
}

struct activation_quant_reuse_state {
    ggml_backend_cuda_context * ctx = nullptr;
    ggml_cuda_pool *            pool = nullptr;
    void *                      slab_ptr = nullptr;
    size_t                      slab_actual_size = 0;
    size_t                      depth = 0;
    ggml_cuda_act_quant_cache   cache;
};

static thread_local std::vector<activation_quant_reuse_state> activation_quant_reuse_states;

static activation_quant_reuse_state * activation_quant_reuse_find(
        ggml_backend_cuda_context & ctx) {
    for (activation_quant_reuse_state & state : activation_quant_reuse_states) {
        if (state.ctx == &ctx) {
            return &state;
        }
    }
    return nullptr;
}

static void activation_quant_reuse_release(activation_quant_reuse_state & state) {
    if (state.slab_ptr != nullptr) {
        GGML_ASSERT(state.pool != nullptr);
        state.pool->free(state.slab_ptr, state.slab_actual_size);
        state.slab_ptr = nullptr;
        state.slab_actual_size = 0;
        state.pool = nullptr;
    }
    state.cache.reset();
}

} // namespace

size_t ggml_cuda_activation_quant_reuse_pool_size(
        const ggml_cgraph *       cgraph,
        int                       cc,
        ggml_cuda_is_split_buf_fn is_split_buf) {
    if (!activation_quant_reuse_enabled() || !cgraph || cgraph->n_nodes <= 1) {
        return 0;
    }
    ggml_cuda_act_quant_slab_plan plan;
    ggml_cuda_act_quant_build_plan(
        cgraph,
        plan,
        [cc](enum ggml_type t) { return get_mmvq_mmid_max_batch(t, cc); },
        [is_split_buf](ggml_backend_buffer_t buf) { return is_split_buf != nullptr && is_split_buf(buf); },
        /*keep_candidates=*/ false);
    return plan.slab_bytes > 0 ? ggml_cuda_pool_alloc_size(plan.slab_bytes) : 0;
}

void ggml_cuda_activation_quant_reuse_begin(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}

void ggml_cuda_activation_quant_reuse_begin(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        int                         cc,
        ggml_cuda_is_split_buf_fn   is_split_buf) {
    if (!activation_quant_reuse_enabled()) {
        return;
    }
    activation_quant_reuse_state * state = activation_quant_reuse_find(ctx);
    if (state == nullptr) {
        activation_quant_reuse_states.emplace_back();
        state = &activation_quant_reuse_states.back();
        state->ctx = &ctx;
    }
    GGML_ASSERT(state->depth != 0 || state->slab_ptr == nullptr);
    state->depth++;
    if (state->depth != 1 || !cgraph || ctx.curr_stream_no != 0) {
        return;
    }

    state->cache.reset();
    ggml_cuda_act_quant_build_plan(
        cgraph,
        state->cache.plan,
        [cc](enum ggml_type t) { return get_mmvq_mmid_max_batch(t, cc); },
        [is_split_buf](ggml_backend_buffer_t buf) { return is_split_buf != nullptr && is_split_buf(buf); },
        /*keep_candidates=*/ true);

    const size_t slab_bytes = state->cache.plan.slab_bytes;
    if (slab_bytes == 0) {
        return;
    }

    ggml_cuda_pool & pool = ctx.pool();
    const size_t needed = ggml_cuda_pool_alloc_size(slab_bytes);
    const size_t cap = pool.capacity();
    if (ctx.stream_capturing && cap != std::numeric_limits<size_t>::max() && needed > cap) {
        // Never trigger device allocation growth inside CUDA graph capture if caller skipped graph_reserve.
        state->cache.reset();
        return;
    }

    state->pool = &pool;
    state->slab_ptr = pool.alloc(needed, &state->slab_actual_size);
    state->cache.bind_slab(state->slab_ptr);
}

void ggml_cuda_activation_quant_reuse_end(ggml_backend_cuda_context & ctx) {
    activation_quant_reuse_state * state = activation_quant_reuse_find(ctx);
    if (state == nullptr || state->depth == 0) {
        return;
    }
    state->depth--;
    if (state->depth == 0) {
        activation_quant_reuse_release(*state);
    }
}

void * ggml_cuda_activation_quant_reuse_acquire(
        ggml_backend_cuda_context &     ctx,
        const ggml_tensor *             src,
        ggml_cuda_activation_quant_type type,
        size_t                          size,
        bool                            req_need_sum,
        bool &                          hit,
        bool &                          quantize_with_sum) {
    hit = false;
    quantize_with_sum = req_need_sum;
    if (type != GGML_CUDA_ACTIVATION_QUANT_Q8_1 || ctx.curr_stream_no != 0) {
        return nullptr;
    }
    activation_quant_reuse_state * state = activation_quant_reuse_find(ctx);
    if (state == nullptr || state->depth == 0 || state->slab_ptr == nullptr) {
        return nullptr;
    }
    return state->cache.acquire(src, size, req_need_sum, hit, quantize_with_sum);
}

void * ggml_cuda_activation_quant_reuse_acquire(
        ggml_backend_cuda_context &     ctx,
        const ggml_tensor *             src,
        ggml_cuda_activation_quant_type type,
        size_t                          size,
        bool &                          hit) {
    bool quantize_with_sum = true;
    return ggml_cuda_activation_quant_reuse_acquire(
        ctx, src, type, size, /*req_need_sum=*/ true, hit, quantize_with_sum);
}

void ggml_cuda_activation_quant_reuse_invalidate_range(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph *         cgraph,
        int                         start_idx,
        int                         end_idx) {
    if (!cgraph || start_idx > end_idx) {
        return;
    }
    activation_quant_reuse_state * state = activation_quant_reuse_find(ctx);
    if (state == nullptr || state->depth == 0 || state->cache.active_count == 0) {
        return;
    }
    const int lo = start_idx < 0 ? 0 : start_idx;
    const int hi = end_idx >= cgraph->n_nodes ? cgraph->n_nodes - 1 : end_idx;
    const auto get_nbytes = [](const ggml_tensor * t) -> size_t {
        return t ? ggml_nbytes(t) : 0;
    };
    const auto get_compute_alloc_size = [](const ggml_tensor * t) -> size_t {
        if (!t || !t->buffer || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return 0;
        }
        return ggml_backend_buffer_get_alloc_size(t->buffer, t);
    };
    for (int idx = lo; idx <= hi && state->cache.active_count > 0; ++idx) {
        state->cache.invalidate_node_writes(cgraph->nodes[idx], get_nbytes, get_compute_alloc_size);
    }
}
