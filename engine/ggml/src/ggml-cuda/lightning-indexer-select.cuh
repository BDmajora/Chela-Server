// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.cuh"

#include <cstddef>

void ggml_cuda_op_lightning_indexer_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

size_t ggml_cuda_op_lightning_indexer_select_pool_size(const ggml_tensor * dst);
