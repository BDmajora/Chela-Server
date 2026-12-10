// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml-backend.h"
#include "vram-tier-api.h"
#include "transport.h"
#include "../gpu-tier-settings.h"
#include "../testing/tier.h"

namespace ssd { namespace gpu {
// Same-build L1 contract. L3 borrows the immutable table from the normal backend
// registry, retains that registry, and attaches context-owned services before use.
struct provider_v1 {
    uint32_t version; // 2: no cache-location view
    size_t size;
    const ssd_vram_tier_api * api;
    const ssd_vram_residency_api * residency;
    const ssd_vram_format_api * format;
    const ssd_vram_prefill_api * prefill;
    const ssd_vram_elastic_api * elastic;
    const ssd_vram_deferred_api * deferred;
    const ssd_vram_host_api * host;
    const ssd_vram_policy_api * policy;
    const settings_api * settings;
    const testing::api * testing;
    const transport_v2 * transport;
    bool (*device_is_unified)(int);
    int (*device_ordinal)(ggml_backend_t);
    bool (*attach_services)(ggml_backend_t, const runtime_services *, char *, size_t) noexcept;
    void * (*stream)(ggml_backend_t);
    const ssd_vram_prior_api * prior; // optional: null leaves the tier's counts to its own history
};
using get_provider_v1 = const provider_v1 * (*)();
using get_dev_provider_v1 = const provider_v1 * (*)(ggml_backend_dev_t);
}} // namespace ssd::gpu
