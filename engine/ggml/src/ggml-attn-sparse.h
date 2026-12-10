// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Sparse Flash Attention dispatch requires at least 64 KV cells and at most half
// of them visible. A compact input must still meet the same backend thresholds.
static constexpr int64_t ggml_flash_attn_sparse_min_kv(int32_t n_kv_max) {
    return n_kv_max < 32 ? 64 : int64_t(n_kv_max)*2;
}

// CUDA checks this KV alignment when choosing its grouped-query kernel.
static constexpr int GGML_FLASH_ATTN_KQ_STRIDE = 256;
