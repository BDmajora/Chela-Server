// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"
#include "gpu/provider.h"

#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {

// Return codes for Vulkan OOM reclaimer callbacks (matching CUDA's convention):
//   > 0: freed *freed_bytes, retry allocation
//     0: nothing could be freed
//   < 0: reclaimer error / poisoned
using vk_oom_reclaimer_fn = int (*)(void * userdata, size_t requested_bytes, size_t * freed_bytes);

bool vk_oom_reclaimer_register(int device, vk_oom_reclaimer_fn callback, void * userdata);
bool vk_oom_reclaimer_unregister(int device, vk_oom_reclaimer_fn callback, void * userdata);
// Suppresses invoking the OOM reclaimer on the calling thread while the tier itself allocates blocks.
struct vk_oom_reclaimer_suppress {
    bool prev;
    vk_oom_reclaimer_suppress();
    ~vk_oom_reclaimer_suppress();
    vk_oom_reclaimer_suppress(const vk_oom_reclaimer_suppress &) = delete;
    vk_oom_reclaimer_suppress & operator=(const vk_oom_reclaimer_suppress &) = delete;
};

int vk_backend_device_index(ggml_backend_t backend);
ggml_backend_dev_t vk_device_from_index(int index);
bool vk_device_is_rebar(int index);

struct vk_prefill_scatter_item {
    size_t   down_offset;
    size_t   idx_offset;
    size_t   w_offset;
    uint32_t nr;
};

// Asynchronously zero [offset, offset + size) of a Vulkan device buffer on the backend compute queue.
bool vk_prefill_zero_async(ggml_backend_t backend, ggml_backend_buffer_t buf, size_t offset, size_t size);

// Asynchronously scatter-add weighted (and optionally post-normalized) expert outputs from down_buf
// into acc_buf in deterministic item order on the backend compute queue.
bool vk_prefill_scatter_add_async(ggml_backend_t backend,
                                  ggml_backend_buffer_t down_buf,
                                  ggml_backend_buffer_t idx_buf,
                                  ggml_backend_buffer_t w_buf,
                                  ggml_backend_buffer_t norm_buf,
                                  ggml_backend_buffer_t acc_buf,
                                  uint32_t latent,
                                  float post_norm_eps,
                                  const vk_prefill_scatter_item * items,
                                  size_t count);

// Resident VRAM tier provider for discrete Vulkan GPUs.
const provider_v1 * vulkan_vram_tier_provider();

}} // namespace ssd::gpu
