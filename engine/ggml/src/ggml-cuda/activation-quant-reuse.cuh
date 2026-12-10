// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.cuh"

enum ggml_cuda_activation_quant_type {
    GGML_CUDA_ACTIVATION_QUANT_Q8_1,
    GGML_CUDA_ACTIVATION_QUANT_Q8_K,
};

typedef bool (*ggml_cuda_is_split_buf_fn)(ggml_backend_buffer_t buf);

// Returns the pool reservation (in bytes, already aligned to ggml_cuda_pool_alloc_size)
// required by the bounded Q8_1 activation-quantization reuse slab for `cgraph`.
size_t ggml_cuda_activation_quant_reuse_pool_size(
        const ggml_cgraph * cgraph,
        int cc,
        ggml_cuda_is_split_buf_fn is_split_buf);

// Legacy 1-arg hook retained as a no-op for backend proc-address compatibility;
// reuse is automatically scoped per graph capture/evaluation pass with a bounded slab.
void ggml_cuda_activation_quant_reuse_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_activation_quant_reuse_begin(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int cc,
        ggml_cuda_is_split_buf_fn is_split_buf);
void ggml_cuda_activation_quant_reuse_end(ggml_backend_cuda_context & ctx);

void * ggml_cuda_activation_quant_reuse_acquire(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_cuda_activation_quant_type type,
        size_t size,
        bool req_need_sum,
        bool & hit,
        bool & quantize_with_sum);

// 5-arg overload retained for existing Q8_K callers (returns nullptr for Q8_K).
void * ggml_cuda_activation_quant_reuse_acquire(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_cuda_activation_quant_type type,
        size_t size,
        bool & hit);

// Invalidates any cached slot whose underlying source byte interval overlaps any tensor
// written by nodes in cgraph->nodes[start_idx .. end_idx] (inclusive).
void ggml_cuda_activation_quant_reuse_invalidate_range(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int start_idx,
        int end_idx);
