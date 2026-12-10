#include "common.cuh"

#include <cstddef>

void   ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
size_t ggml_cuda_argmax_pool_size(const ggml_tensor * node);
