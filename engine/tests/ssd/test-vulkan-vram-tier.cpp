// SPDX-License-Identifier: Apache-2.0
// End-to-end contract and numerical tests for the discrete Vulkan VRAM tier:
//   1. Provider discovery via ggml_backend_ssd_dev_provider_v1
//   2. Decode admission, residency->held(), SWIGLU / SWIGLU_CLAMP / SITU accuracy
//   3. Deferred uploads (admit, collect, wait)
//   4. Multi-row speculative decode (prepare_rows, launch_rows)
//   5. Grouped prefill with mixed resident hits + RAM/SSD transients + post_norm + stage credits
//   6. Prefill seeding (seed_routes, seed_host, seed_wait, phase_complete -> decode hits)
//   7. Load-time preload (reserve, preload_slots, preload) and mixed-format size classes
#include "ggml-backend.h"
#include "ggml-quants.h"
#include "gpu/provider.h"
#include "testing/tier.h"
#include "declared-layout.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <vector>

namespace {
constexpr int latent = 512, hidden = 256, experts = 16, tokens = 48, nslots = 3;

[[noreturn]] void fail(const char * what) {
    std::fprintf(stderr, "test-vulkan-vram-tier: FAIL: %s\n", what);
    std::exit(1);
}

std::vector<float> make_normal(size_t n, unsigned seed) {
    std::mt19937 engine(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> out(n);
    for (auto & v : out) { v = dist(engine); }
    return out;
}

void matvec(const float * w, int rows, int cols, const float * x, std::vector<float> & out,
            bool quantize_x = false) {
    std::vector<float> qx;
    if (quantize_x) {
        std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q8_0, cols));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, x, packed.data(), 0, 1, cols, nullptr);
        qx.resize(size_t(cols));
        dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(packed.data()), qx.data(), cols);
        x = qx.data();
    }
    out.assign(size_t(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) { sum += double(w[size_t(r) * cols + c]) * x[c]; }
        out[size_t(r)] = float(sum);
    }
}

void expert_ref(const std::vector<float> & up, const std::vector<float> & gate, const std::vector<float> & down,
                const float * x, int act_kind, float limit, float beta, float linear_beta,
                const std::vector<float> * post_norm, float post_norm_eps, std::vector<float> & d,
                bool quantize_x = false) {
    std::vector<float> u, g, h(hidden);
    matvec(up.data(), hidden, latent, x, u, quantize_x);
    matvec(gate.data(), hidden, latent, x, g, quantize_x);
    const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    for (int i = 0; i < hidden; ++i) {
        if (act_kind == SSD_VRAM_ACTIVATION_SWIGLU) {
            h[i] = silu(g[i]) * u[i];
        } else if (act_kind == SSD_VRAM_ACTIVATION_SWIGLU_CLAMP) {
            h[i] = silu(std::min(g[i], limit)) * std::clamp(u[i], -limit, limit);
        } else {
            h[i] = beta * std::tanh(g[i] / beta) / (1.0f + std::exp(-g[i])) *
                   linear_beta * std::tanh(u[i] / linear_beta);
        }
    }
    matvec(down.data(), latent, hidden, h.data(), d, quantize_x);
    if (post_norm && !post_norm->empty()) {
        double sum = 0.0;
        for (int i = 0; i < latent; ++i) {
            d[i] *= (*post_norm)[size_t(i)];
            sum += double(d[i]) * d[i];
        }
        const float scale = 1.0f / std::sqrt(float(sum / latent) + post_norm_eps);
        for (int i = 0; i < latent; ++i) { d[i] *= scale; }
    }
}

double rel_l2(const float * got, const float * want, size_t n) {
    double diff = 0.0, norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(want[i]);
        diff += d * d;
        norm += double(want[i]) * double(want[i]);
    }
    return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

ssd_vram_request make_request(int32_t layer, int32_t expert, float weight,
                              size_t up_bytes, size_t gate_bytes, size_t down_bytes) {
    ssd_vram_request r = {};
    r.layer = layer;
    r.expert = expert;
    r.weight = weight;
    const size_t bytes[3] = { up_bytes, gate_bytes, down_bytes };
    for (int k = 0; k < 3; ++k) {
        r.role[k].device = 1;
        r.role[k].inode = uint64_t(layer + 1);
        r.role[k].size = 1ull << 30;
        r.role[k].offset = uint64_t(expert) * 1000000ull + uint64_t(k) * 100000ull;
        r.role[k].bytes = bytes[k];
    }
    return r;
}

struct stage_tracker {
    int failing = -1;
    int released = 0;
    static int call(void * ctx, int32_t req, int phase) {
        auto & self = *static_cast<stage_tracker *>(ctx);
        if (phase == 1) { ++self.released; return 1; }
        if (phase == 2) { return 1; }
        return req != self.failing;
    }
};
} // namespace

int main() {
    ggml_backend_load_all();
    const ssd::gpu::provider_v1 * provider = nullptr;
    ggml_backend_dev_t device = nullptr;
    int ordinal = -1;
    int unified_checked = 0;
    for (size_t r = 0; r < ggml_backend_reg_count(); ++r) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(r);
        const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
        if (!get_dev) { continue; }
        const bool is_vk_reg = std::strcmp(ggml_backend_reg_name(reg), "Vulkan") == 0;
        for (size_t d = 0; d < ggml_backend_reg_dev_count(reg); ++d) {
            ggml_backend_dev_t cand = ggml_backend_reg_dev_get(reg, d);
            const auto dev_type = ggml_backend_dev_type(cand);
            const ssd::gpu::provider_v1 * p = get_dev(cand);
            if (!p) { continue; }
            if (is_vk_reg && (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
                ggml_backend_t check_be = ggml_backend_dev_init(cand, nullptr);
                if (check_be) {
                    const int ord = p->device_ordinal(check_be);
                    ggml_backend_free(check_be);
                    if (ord >= 0) {
                        const bool want_unified = dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU;
                        if (p->device_is_unified(ord) != want_unified) {
                            fail("Vulkan provider device_is_unified mismatch for device type");
                        }
                        if (p->device_is_unified(-1) || p->device_is_unified(9999)) {
                            fail("Vulkan provider device_is_unified must return false for invalid ordinals");
                        }
                        ++unified_checked;
                    }
                }
            }
            if (provider || dev_type != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            if (!p->residency || !p->format || !p->prefill || !p->elastic || !p->deferred || !p->testing) {
                continue;
            }
            ggml_backend_t backend = ggml_backend_dev_init(cand, nullptr);
            if (!backend) { continue; }
            const int ord = p->device_ordinal(backend);
            ggml_backend_free(backend);
            if (ord >= 0 && !p->device_is_unified(ord)) {
                if (is_vk_reg) {
                    // Verify vulkan_vram_tier_provider's vk_device_is_unified matches every Vulkan device ordinal.
                    for (size_t k = 0; k < ggml_backend_reg_dev_count(reg); ++k) {
                        const bool want = ggml_backend_dev_type(ggml_backend_reg_dev_get(reg, k)) == GGML_BACKEND_DEVICE_TYPE_IGPU;
                        if (p->device_is_unified(int(k)) != want) {
                            fail("vk_device_is_unified disagreed with Vulkan device type");
                        }
                    }
                }
                provider = p;
                device = cand;
                ordinal = ord;
            }
        }
    }
    if (unified_checked > 0) {
        std::printf("VULKAN_UNIFIED_CHECK_PASS devices=%d\n", unified_checked);
    }
    if (!provider) {
        std::printf("VULKAN_VRAM_TIER_SKIP no discrete Vulkan GPU available\n");
        return 0;
    }
    std::printf("testing Vulkan VRAM tier on %s (ordinal %d)\n",
        ggml_backend_dev_description(device), ordinal);

    // Prepare quantized experts for layer 0 (Q8_0) and layer 1 (Q4_K / Q8_0 mixed sizes).
    const size_t up0_bytes   = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
    const size_t gate0_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
    const size_t down0_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
    const size_t exp0_bytes  = up0_bytes + gate0_bytes + down0_bytes;

    const size_t up1_bytes   = ggml_row_size(GGML_TYPE_Q4_K, latent) * hidden;
    const size_t gate1_bytes = ggml_row_size(GGML_TYPE_Q4_K, latent) * hidden;
    const size_t down1_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
    const size_t exp1_bytes  = up1_bytes + gate1_bytes + down1_bytes;

    std::vector<uint8_t> weights0(size_t(experts) * exp0_bytes);
    std::vector<uint8_t> weights1(size_t(experts) * exp1_bytes);
    std::vector<std::vector<float>> up0(experts), gate0(experts), down0(experts);
    std::vector<std::vector<float>> up1(experts), gate1(experts), down1(experts);

    const auto decode_q8 = [](const uint8_t * q, std::vector<float> & out, int rows, int cols) {
        for (int r = 0; r < rows; ++r) {
            dequantize_row_q8_0(
                reinterpret_cast<const block_q8_0 *>(q + size_t(r) * ggml_row_size(GGML_TYPE_Q8_0, cols)),
                out.data() + size_t(r) * cols, cols);
        }
    };
    const auto decode_q4k = [](const uint8_t * q, std::vector<float> & out, int rows, int cols) {
        for (int r = 0; r < rows; ++r) {
            dequantize_row_q4_K(
                reinterpret_cast<const block_q4_K *>(q + size_t(r) * ggml_row_size(GGML_TYPE_Q4_K, cols)),
                out.data() + size_t(r) * cols, cols);
        }
    };

    for (int e = 0; e < experts; ++e) {
        up0[e]   = make_normal(size_t(latent) * hidden, 100 + e);
        gate0[e] = make_normal(size_t(latent) * hidden, 200 + e);
        down0[e] = make_normal(size_t(latent) * hidden, 300 + e);
        uint8_t * b0 = weights0.data() + size_t(e) * exp0_bytes;
        ggml_quantize_chunk(GGML_TYPE_Q8_0, up0[e].data(),   b0, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, gate0[e].data(), b0 + up0_bytes, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, down0[e].data(), b0 + up0_bytes + gate0_bytes, 0, latent, hidden, nullptr);
        decode_q8(b0, up0[e], hidden, latent);
        decode_q8(b0 + up0_bytes, gate0[e], hidden, latent);
        decode_q8(b0 + up0_bytes + gate0_bytes, down0[e], latent, hidden);

        up1[e]   = make_normal(size_t(latent) * hidden, 400 + e);
        gate1[e] = make_normal(size_t(latent) * hidden, 500 + e);
        down1[e] = make_normal(size_t(latent) * hidden, 600 + e);
        uint8_t * b1 = weights1.data() + size_t(e) * exp1_bytes;
        ggml_quantize_chunk(GGML_TYPE_Q4_K, up1[e].data(),   b1, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, gate1[e].data(), b1 + up1_bytes, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, down1[e].data(), b1 + up1_bytes + gate1_bytes, 0, latent, hidden, nullptr);
        decode_q4k(b1, up1[e], hidden, latent);
        decode_q4k(b1 + up1_bytes, gate1[e], hidden, latent);
        decode_q8(b1 + up1_bytes + gate1_bytes, down1[e], latent, hidden);
    }

    auto role0 = [&](int e, int r) -> const void * {
        const uint8_t * b = weights0.data() + size_t(e) * exp0_bytes;
        return r == 0 ? b : (r == 1 ? b + up0_bytes : b + up0_bytes + gate0_bytes);
    };
    auto role1 = [&](int e, int r) -> const void * {
        const uint8_t * b = weights1.data() + size_t(e) * exp1_bytes;
        return r == 0 ? b : (r == 1 ? b + up1_bytes : b + up1_bytes + gate1_bytes);
    };

    const declared_layout layout(latent, hidden, experts, {
        { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
        { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 },
    });

    ssd::gpu::testing::tier_options opts;
    opts.fixture = true;
    opts.safety_mib = 32;
    opts.margin_mib = 32;
    opts.low_mib = 32;
    opts.high_mib = 96;
    opts.async_upload = true;
    opts.deferred_upload = true;
    opts.keep_across_requests = true;
    opts.elastic = true;
    opts.demand_reclaim = true;
    opts.global = true;
    opts.count_policy = true;
    opts.min_count = 0.0;
    opts.half_life = 4.0;
    opts.max_slots = 32;

    char err[512] = {};
    void * tier = provider->testing->create(64ull << 20, &opts, err, sizeof(err));
    if (!tier) { fail(err); }
    if (provider->api->declare(tier, &layout.c, err, sizeof(err))) { fail(err); }

    const auto x_input = make_normal(size_t(tokens) * latent, 77);
    const auto post_norm = make_normal(latent, 99);
    const float post_norm_eps = 1e-5f;
    const float limit = 1.0f, beta = 1.5f, linear_beta = 2.0f;

    // ---- Test 1: Decode cold miss -> deferred admit -> collect -> hit on SWIGLU / SWIGLU_CLAMP / SITU ----
    if (provider->api->begin(tier, 1, 1, 1, err, sizeof(err))) { fail(err); }
    ssd_vram_request dec_reqs[4];
    const float dec_w[4] = { 0.4f, 0.3f, 0.2f, 0.1f };
    for (int i = 0; i < 4; ++i) {
        dec_reqs[i] = make_request(0, i, dec_w[i], up0_bytes, gate0_bytes, down0_bytes);
    }
    int slots[4] = {};
    if (provider->format->prepare(tier, dec_reqs, 4, slots, err, sizeof(err))) { fail(err); }
    for (int i = 0; i < 4; ++i) {
        if (slots[i] != -1) { fail("expected cold miss on token 1"); }
    }
    const ssd_vram_activation act_swiglu = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
    if (provider->format->launch(tier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
        fail(err);
    }
    // Queue deferred uploads for experts 0..3.
    for (int i = 0; i < 4; ++i) {
        int queued = 0;
        if (provider->deferred->admit(tier, &dec_reqs[i], role0(i, 0), role0(i, 1), role0(i, 2), &queued, err, sizeof(err))) {
            fail(err);
        }
        if (!queued) { fail("deferred admit did not queue cold expert"); }
    }
    std::vector<float> contrib(4 * size_t(latent), -999.0f);
    if (provider->api->finish(tier, contrib.data(), size_t(latent), err, sizeof(err))) { fail(err); }
    // Collect deferred uploads.
    ssd_vram_request completed[8] = {};
    int32_t aborted[8] = {};
    int collected = 0;
    if (provider->deferred->collect(tier, SSD_VRAM_COLLECT_ALL, completed, aborted, 8, &collected, err, sizeof(err))) {
        fail(err);
    }
    if (collected != 4) { fail("expected 4 collected deferred uploads"); }
    for (int i = 0; i < 4; ++i) {
        if (aborted[i]) { fail("unexpected aborted deferred upload"); }
    }

    // Verify residency->held().
    const int32_t check_ids[6] = { 0, 1, 2, 3, 4, 5 };
    uint8_t held_flags[6] = {};
    provider->residency->held(tier, 0, check_ids, 6, held_flags);
    for (int i = 0; i < 4; ++i) { if (!held_flags[i]) { fail("expected expert to be held"); } }
    for (int i = 4; i < 6; ++i) { if (held_flags[i]) { fail("expected expert not to be held"); } }

    // Token 2..4: Verify SWIGLU, SWIGLU_CLAMP, SITU hits match reference!
    const int kinds[3] = { SSD_VRAM_ACTIVATION_SWIGLU, SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, SSD_VRAM_ACTIVATION_SITU };
    for (int k = 0; k < 3; ++k) {
        if (provider->api->begin(tier, 1, uint64_t(2 + k), 1, err, sizeof(err))) { fail(err); }
        if (provider->format->prepare(tier, dec_reqs, 4, slots, err, sizeof(err))) { fail(err); }
        for (int i = 0; i < 4; ++i) {
            if (slots[i] < 0) { fail("expected resident hit on decode"); }
        }
        const ssd_vram_activation act = { kinds[k], beta, linear_beta, limit };
        if (provider->format->launch(tier, x_input.data(), size_t(latent) * sizeof(float), &act, err, sizeof(err))) {
            fail(err);
        }
        contrib.assign(4 * size_t(latent), 0.0f);
        if (provider->api->finish(tier, contrib.data(), size_t(latent), err, sizeof(err))) { fail(err); }
        for (int i = 0; i < 4; ++i) {
            std::vector<float> ref;
            expert_ref(up0[i], gate0[i], down0[i], x_input.data(), kinds[k], limit, beta, linear_beta, nullptr, 0.0f, ref);
            for (auto & v : ref) { v *= dec_w[i]; }
            const double e = rel_l2(contrib.data() + size_t(i) * latent, ref.data(), size_t(latent));
            if (e > 5e-3) {
                std::fprintf(stderr, "decode kind=%d expert=%d rel_l2=%g\n", kinds[k], i, e);
                fail("decode numerical mismatch");
            }
        }
    }

    // ---- Test 2: Layer 1 mixed format (Q4_K / Q8_0) sync admit + hit ----
    if (provider->api->begin(tier, 1, 5, 1, err, sizeof(err))) { fail(err); }
    ssd_vram_request l1_reqs[2] = {
        make_request(1, 0, 0.6f, up1_bytes, gate1_bytes, down1_bytes),
        make_request(1, 1, 0.4f, up1_bytes, gate1_bytes, down1_bytes),
    };
    int l1_slots[2] = {};
    if (provider->format->prepare(tier, l1_reqs, 2, l1_slots, err, sizeof(err))) { fail(err); }
    if (provider->format->launch(tier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
        fail(err);
    }
    for (int i = 0; i < 2; ++i) {
        if (provider->api->admit(tier, &l1_reqs[i], role1(i, 0), role1(i, 1), role1(i, 2), 0, err, sizeof(err))) {
            fail(err);
        }
    }
    if (provider->api->finish(tier, contrib.data(), size_t(latent), err, sizeof(err))) { fail(err); }

    if (provider->api->begin(tier, 1, 6, 1, err, sizeof(err))) { fail(err); }
    if (provider->format->prepare(tier, l1_reqs, 2, l1_slots, err, sizeof(err))) { fail(err); }
    if (l1_slots[0] < 0 || l1_slots[1] < 0) { fail("expected layer 1 Q4_K experts to be hits"); }
    if (provider->format->launch(tier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
        fail(err);
    }
    contrib.assign(2 * size_t(latent), 0.0f);
    if (provider->api->finish(tier, contrib.data(), size_t(latent), err, sizeof(err))) { fail(err); }
    for (int i = 0; i < 2; ++i) {
        std::vector<float> ref;
        expert_ref(up1[i], gate1[i], down1[i], x_input.data(), SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, ref);
        for (auto & v : ref) { v *= l1_reqs[i].weight; }
        const double e = rel_l2(contrib.data() + size_t(i) * latent, ref.data(), size_t(latent));
        if (e > 2e-2) {
            std::fprintf(stderr, "layer1 Q4_K expert=%d rel_l2=%g\n", i, e);
            fail("layer 1 Q4_K decode mismatch");
        }
    }

    // ---- Test 3: Multi-row speculative decode (prepare_rows + launch_rows) ----
    if (provider->api->begin(tier, 1, 7, 1, err, sizeof(err))) { fail(err); }
    int row_slots[4] = {};
    if (provider->format->prepare_rows(tier, dec_reqs, 4, 2, row_slots, err, sizeof(err))) { fail(err); }
    const int32_t r_req[6] = { 0, 1, 0, 2, 1, 3 };
    const int32_t r_row[6] = { 0, 0, 1, 1, 2, 2 };
    const float   r_w[6]   = { 0.5f, 0.5f, 0.3f, 0.7f, 0.25f, 0.75f };
    if (provider->format->launch_rows(tier, x_input.data(), size_t(latent) * sizeof(float),
            r_req, r_row, r_w, 6, &act_swiglu, err, sizeof(err))) { fail(err); }
    std::vector<float> row_out(6 * size_t(latent), 0.0f);
    if (provider->api->finish(tier, row_out.data(), size_t(latent), err, sizeof(err))) { fail(err); }
    for (int k = 0; k < 6; ++k) {
        std::vector<float> ref_f32, ref_q8;
        expert_ref(up0[r_req[k]], gate0[r_req[k]], down0[r_req[k]],
                   x_input.data() + size_t(r_row[k]) * latent,
                   SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, ref_f32, false);
        expert_ref(up0[r_req[k]], gate0[r_req[k]], down0[r_req[k]],
                   x_input.data() + size_t(r_row[k]) * latent,
                   SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, ref_q8, true);
        for (auto & v : ref_f32) { v *= r_w[k]; }
        for (auto & v : ref_q8) { v *= r_w[k]; }
        const double e = std::min(
            rel_l2(row_out.data() + size_t(k) * latent, ref_f32.data(), size_t(latent)),
            rel_l2(row_out.data() + size_t(k) * latent, ref_q8.data(), size_t(latent)));
        if (e > 5e-3) {
            std::fprintf(stderr, "launch_rows route=%d rel_l2=%g\n", k, e);
            fail("launch_rows numerical mismatch");
        }
    }

    // ---- Test 4: Grouped prefill with resident hits (0..3) + 7 RAM transients (4..10) +
    //              4 SSD transients (11..14, forcing 3 ping-pong bank swaps) + host seed (15) + post_norm ----
    if (provider->api->begin(tier, 1, 0, 0, err, sizeof(err))) { fail(err); }
    if (provider->elastic->reserve_pass(tier, tokens, err, sizeof(err))) { fail(err); }
    if (provider->elastic->reserve_accumulate(tier, tokens, err, sizeof(err))) { fail(err); }
    if (!provider->prefill->transient_available(tier)) { fail("prefill transient scratch unavailable"); }

    std::vector<ssd_vram_request> pre_reqs(experts);
    for (int e = 0; e < experts; ++e) {
        pre_reqs[size_t(e)] = make_request(0, e, 1.0f, up0_bytes, gate0_bytes, down0_bytes);
    }
    // Give experts 14 (SSD transient) and 15 (host-seeded) the highest route counts so they get seeded!
    int32_t seed_counts[experts] = {};
    for (int e = 0; e < experts; ++e) { seed_counts[e] = 1 + e; }
    seed_counts[14] = 40;
    seed_counts[15] = 50;
    if (provider->prefill->seed_routes(tier, seed_counts, experts, err, sizeof(err))) { fail(err); }
    std::vector<int> pre_slots(experts, -1);
    if (provider->prefill->prepare(tier, pre_reqs.data(), experts, pre_slots.data(), err, sizeof(err))) { fail(err); }
    for (int e = 0; e < 4; ++e) {
        if (pre_slots[size_t(e)] < 0) { fail("expected resident hit in prefill"); }
    }
    for (int e = 4; e < experts; ++e) {
        if (pre_slots[size_t(e)] != -1) { fail("expected non-resident miss in prefill"); }
    }
    ssd_vram_prefill_lane lane_info = {};
    provider->prefill->lane(tier, &lane_info);
    if (lane_info.engine != SSD_VRAM_PREFILL_ENGINE_BATCHED || !lane_info.post_norm) {
        fail("expected batched prefill lane with post_norm support");
    }

    // Build routes for tokens: experts 0..14 run on GPU (0..3 resident, 4..10 RAM transient, 11..14 SSD transient);
    // expert 15 runs on CPU (not in GPU transient list, seeded via seed_host!).
    std::vector<int32_t> pre_routes(size_t(tokens) * nslots, -1);
    std::vector<float>   pre_weights(size_t(tokens) * nslots, 0.0f);
    std::mt19937 rng(123);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < nslots; ++s) {
            const size_t idx = size_t(t) * nslots + size_t(s);
            const int pick = int((t * nslots + s) % experts);
            pre_routes[idx] = pick;
            pre_weights[idx] = 0.1f + 0.1f * float(rng() % 9);
        }
    }
    stage_tracker tracker;
    ssd_vram_prefill_transient transients[11] = {};
    for (int i = 0; i < 7; ++i) {
        const int e = 4 + i;
        transients[i] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, { role0(e, 0), role0(e, 1), role0(e, 2) }, nullptr, nullptr };
    }
    for (int i = 0; i < 4; ++i) {
        const int e = 11 + i;
        transients[7 + i] = { e, SSD_VRAM_PREFILL_TRANSIENT_SSD, { role0(e, 0), role0(e, 1), role0(e, 2) }, stage_tracker::call, &tracker };
    }

    const ssd_vram_prefill_launch pre_opts = {
        { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f },
        post_norm.data(), post_norm_eps, 0
    };
    if (provider->prefill->launch(tier, x_input.data(), size_t(latent) * sizeof(float),
            pre_routes.data(), pre_weights.data(), nslots, tokens, transients, 11, &pre_opts, err, sizeof(err))) {
        fail(err);
    }
    // Concurrently seed expert 15 from host (CPU-computed expert) while ping-pong staging runs!
    if (provider->prefill->seed_host(tier, 15, role0(15, 0), role0(15, 1), role0(15, 2), err, sizeof(err))) { fail(err); }
    if (provider->prefill->seed_wait(tier, 15, err, sizeof(err))) { fail(err); }

    std::vector<float> pre_out(size_t(tokens) * latent, 0.0f);
    ssd_vram_prefill_stats pre_stats = {};
    if (provider->prefill->finish(tier, pre_out.data(), size_t(latent), &pre_stats, err, sizeof(err))) { fail(err); }
    if (tracker.released != 4) { fail("SSD transient ring credits were not all released"); }
    if (pre_stats.resident_experts != 4 || pre_stats.ram_transient_experts != 7 || pre_stats.ssd_transient_experts != 4) {
        fail("unexpected prefill expert breakdown");
    }

    // Compare GPU prefill output (experts 0..14) against hand reference (allowing Q8_1 MMQ activation quant)!
    std::vector<float> pre_ref_f32(size_t(tokens) * latent, 0.0f);
    std::vector<float> pre_ref_q8(size_t(tokens) * latent, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < nslots; ++s) {
            const size_t idx = size_t(t) * nslots + size_t(s);
            const int e = pre_routes[idx];
            if (e < 0 || e == 15) { continue; }
            std::vector<float> d_f32, d_q8;
            expert_ref(up0[size_t(e)], gate0[size_t(e)], down0[size_t(e)],
                       x_input.data() + size_t(t) * latent,
                       SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, d_f32, false);
            expert_ref(up0[size_t(e)], gate0[size_t(e)], down0[size_t(e)],
                       x_input.data() + size_t(t) * latent,
                       SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, d_q8, true);
            for (int c = 0; c < latent; ++c) {
                pre_ref_f32[size_t(t) * latent + size_t(c)] += d_f32[size_t(c)] * pre_weights[idx];
                pre_ref_q8[size_t(t) * latent + size_t(c)]  += d_q8[size_t(c)]  * pre_weights[idx];
            }
        }
    }
    const double pre_err = std::min(
        rel_l2(pre_out.data(), pre_ref_f32.data(), pre_ref_f32.size()),
        rel_l2(pre_out.data(), pre_ref_q8.data(), pre_ref_q8.size()));
    if (pre_err > 5e-3) {
        std::fprintf(stderr, "prefill rel_l2=%g\n", pre_err);
        fail("grouped prefill numerical mismatch");
    }

    // Complete prefill -> decode: seeds (14 & 15) should now be published and resident hits!
    if (provider->elastic->phase_complete(tier, 1, err, sizeof(err))) { fail(err); }
    const int32_t seeded_ids[2] = { 14, 15 };
    uint8_t seeded_held[2] = {};
    provider->residency->held(tier, 0, seeded_ids, 2, seeded_held);
    if (!seeded_held[0] || !seeded_held[1]) {
        fail("expected prefill-seeded experts 14 and 15 to be resident after phase_complete(decode)");
    }

    // Verify costs2 reports measured copy bandwidth and resident latency.
    ssd_vram_host_costs costs = {};
    provider->host->costs2(tier, &costs);
    if (!(costs.pageable_us_per_mb > 0.0) || !(costs.resident_call_us > 0.0 || costs.resident_expert_us > 0.0)) {
        fail("costs2 did not report measured Vulkan timings");
    }

    provider->api->destroy(tier);

    // ---- Test 5: Automatic-budget elastic reserve() + preload_slots() + preload() -> decode hit ----
    {
        ssd::gpu::testing::tier_options auto_opts = opts;
        auto_opts.max_slots = 16;
        void * ptier = provider->testing->create(UINT64_MAX, &auto_opts, err, sizeof(err));
        if (!ptier) { fail(err); }
        if (provider->api->declare(ptier, &layout.c, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve(ptier, err, sizeof(err))) { fail(err); }
        int avail = 0;
        if (provider->elastic->preload_slots(ptier, &avail, err, sizeof(err))) { fail(err); }
        if (avail < 2) { fail("expected preload_slots >= 2 after reserve()"); }
        ssd_vram_request pre_r[2] = {
            make_request(0, 0, 0.7f, up0_bytes, gate0_bytes, down0_bytes),
            make_request(0, 1, 0.3f, up0_bytes, gate0_bytes, down0_bytes),
        };
        for (int i = 0; i < 2; ++i) {
            int accepted = 0;
            if (provider->elastic->preload(ptier, &pre_r[i], role0(i, 0), role0(i, 1), role0(i, 2), &accepted, err, sizeof(err))) {
                fail(err);
            }
            if (!accepted) { fail("expected preload() to accept expert"); }
        }
        if (provider->api->begin(ptier, 1, 1, 1, err, sizeof(err))) { fail(err); }
        int pslots[2] = {};
        if (provider->format->prepare(ptier, pre_r, 2, pslots, err, sizeof(err))) { fail(err); }
        if (pslots[0] < 0 || pslots[1] < 0) { fail("expected preloaded experts to be immediate decode hits"); }
        if (provider->format->launch(ptier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> pout(2 * size_t(latent), 0.0f);
        if (provider->api->finish(ptier, pout.data(), size_t(latent), err, sizeof(err))) { fail(err); }
        for (int i = 0; i < 2; ++i) {
            std::vector<float> ref;
            expert_ref(up0[i], gate0[i], down0[i], x_input.data(), SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, ref);
            for (auto & v : ref) { v *= pre_r[i].weight; }
            const double e = rel_l2(pout.data() + size_t(i) * latent, ref.data(), size_t(latent));
            if (e > 5e-3) {
                std::fprintf(stderr, "preload decode expert=%d rel_l2=%g\n", i, e);
                fail("preloaded decode numerical mismatch");
            }
        }
        provider->api->destroy(ptier);
    }

    // ---- Test 6: Regression for 3-way deadlock between streaming SSD stage(0) and CPU seed_host/seed_wait ----
    // Reproduces the ring-credit dependency in cpu-sink grouped prefill:
    //   1. upload_thread blocks in item.stage(..., 0) waiting for an SSD ring read.
    //   2. CPU thread calls seed_host() + seed_wait() BEFORE releasing its SSD ring slot.
    //   3. The SSD ring read for item.stage(..., 0) can only complete AFTER seed_wait() returns.
    {
        struct blocking_stage {
            std::mutex m;
            std::condition_variable cv;
            bool entered = false;
            bool cpu_released = false;
            bool timed_out = false;
            int released = 0;

            static int call(void * p, int32_t, int phase) {
                auto * s = static_cast<blocking_stage *>(p);
                std::unique_lock<std::mutex> lock(s->m);
                if (phase == 0) {
                    s->entered = true;
                    s->cv.notify_all();
                    const bool ok = s->cv.wait_for(lock, std::chrono::seconds(10), [&] { return s->cpu_released; });
                    if (!ok) { s->timed_out = true; }
                    return ok ? 1 : 0;
                }
                if (phase == 2) { return s->cpu_released ? 1 : 0; }
                if (phase == 1) { ++s->released; return 1; }
                return 0;
            }
        } bstage;

        ssd::gpu::testing::tier_options auto_opts = opts;
        auto_opts.max_slots = 16;
        void * dtier = provider->testing->create(UINT64_MAX, &auto_opts, err, sizeof(err));
        if (!dtier) { fail(err); }
        if (provider->api->declare(dtier, &layout.c, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve(dtier, err, sizeof(err))) { fail(err); }
        if (provider->api->begin(dtier, 1, 0, 0, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_pass(dtier, tokens, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_accumulate(dtier, tokens, err, sizeof(err))) { fail(err); }

        int32_t dcounts[experts] = {};
        for (int e = 0; e < experts; ++e) { dcounts[e] = 1 + e; }
        dcounts[15] = 100;
        if (provider->prefill->seed_routes(dtier, dcounts, experts, err, sizeof(err))) { fail(err); }
        std::vector<int> dslots(experts, -1);
        if (provider->prefill->prepare(dtier, pre_reqs.data(), experts, dslots.data(), err, sizeof(err))) { fail(err); }

        ssd_vram_prefill_transient one_ssd = {
            11, SSD_VRAM_PREFILL_TRANSIENT_SSD, { role0(11, 0), role0(11, 1), role0(11, 2) },
            blocking_stage::call, &bstage
        };
        if (provider->prefill->launch(dtier, x_input.data(), size_t(latent) * sizeof(float),
                pre_routes.data(), pre_weights.data(), nslots, tokens, &one_ssd, 1, &pre_opts, err, sizeof(err))) {
            fail(err);
        }
        {
            std::unique_lock<std::mutex> lock(bstage.m);
            if (!bstage.cv.wait_for(lock, std::chrono::seconds(10), [&] { return bstage.entered; })) {
                fail("timed out waiting for upload_thread to enter blocking SSD stage(0)");
            }
        }
        // Now upload_thread is blocked inside stage(0). seed_host + seed_wait MUST complete
        // independently so the CPU consumer can release its ring credit.
        if (provider->prefill->seed_host(dtier, 15, role0(15, 0), role0(15, 1), role0(15, 2), err, sizeof(err))) { fail(err); }
        if (provider->prefill->seed_wait(dtier, 15, err, sizeof(err))) { fail(err); }
        {
            std::lock_guard<std::mutex> lock(bstage.m);
            bstage.cpu_released = true;
        }
        bstage.cv.notify_all();

        std::vector<float> dout(size_t(tokens) * latent, 0.0f);
        ssd_vram_prefill_stats dstats = {};
        if (provider->prefill->finish(dtier, dout.data(), size_t(latent), &dstats, err, sizeof(err))) { fail(err); }
        if (bstage.timed_out || bstage.released != 1) {
            fail("streaming SSD stage deadlocked or failed to release ring credit");
        }
        if (provider->elastic->phase_complete(dtier, 1, err, sizeof(err))) { fail(err); }
        const int32_t id15 = 15;
        uint8_t held15 = 0;
        provider->residency->held(dtier, 0, &id15, 1, &held15);
        if (!held15) { fail("expected host-seeded expert 15 to be published after concurrent SSD stage"); }
        provider->api->destroy(dtier);
    }

    // ---- Test 7: Unfused up/gate fallback (mismatched up/gate quant types) with multi-expert breadth-first decode ----
    {
        const size_t mix_up_bytes   = ggml_row_size(GGML_TYPE_Q4_K, latent) * hidden;
        const size_t mix_gate_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
        const size_t mix_down_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
        const size_t mix_exp_bytes  = mix_up_bytes + mix_gate_bytes + mix_down_bytes;
        std::vector<uint8_t> mix_weights(2 * mix_exp_bytes);
        for (int e = 0; e < 2; ++e) {
            uint8_t * base = mix_weights.data() + size_t(e) * mix_exp_bytes;
            std::memcpy(base, weights1.data() + size_t(e) * exp1_bytes, mix_up_bytes);
            std::memcpy(base + mix_up_bytes, weights0.data() + size_t(e) * exp0_bytes + up0_bytes, mix_gate_bytes);
            std::memcpy(base + mix_up_bytes + mix_gate_bytes, weights0.data() + size_t(e) * exp0_bytes + up0_bytes + gate0_bytes, mix_down_bytes);
        }
        const declared_layout mix_layout(latent, hidden, 2, {
            { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
        });

        ssd::gpu::testing::tier_options mix_opts = opts;
        mix_opts.max_slots = 4;
        void * mtier = provider->testing->create(64ull << 20, &mix_opts, err, sizeof(err));
        if (!mtier) { fail(err); }
        if (provider->api->declare(mtier, &mix_layout.c, err, sizeof(err))) { fail(err); }

        std::vector<ssd_vram_request> mreqs = {
            make_request(0, 0, 0.7f, mix_up_bytes, mix_gate_bytes, mix_down_bytes),
            make_request(0, 1, 0.3f, mix_up_bytes, mix_gate_bytes, mix_down_bytes),
        };
        if (provider->api->begin(mtier, 1, 1, 1, err, sizeof(err))) { fail(err); }
        std::vector<int> mslots(2, -1);
        if (provider->format->prepare(mtier, mreqs.data(), 2, mslots.data(), err, sizeof(err))) { fail(err); }
        if (provider->format->launch(mtier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
            fail(err);
        }
        for (int e = 0; e < 2; ++e) {
            const uint8_t * base = mix_weights.data() + size_t(e) * mix_exp_bytes;
            int queued = 0;
            if (provider->deferred->admit(mtier, &mreqs[size_t(e)], base, base + mix_up_bytes, base + mix_up_bytes + mix_gate_bytes, &queued, err, sizeof(err))) {
                fail(err);
            }
            if (!queued) { fail("mixed-quant deferred admit did not queue expert"); }
        }
        std::vector<float> mout(2 * size_t(latent), 0.0f);
        if (provider->api->finish(mtier, mout.data(), size_t(latent), err, sizeof(err))) { fail(err); }
        ssd_vram_request mcomp[4] = {};
        int32_t mabort[4] = {};
        int mcol = 0;
        if (provider->deferred->collect(mtier, SSD_VRAM_COLLECT_ALL, mcomp, mabort, 4, &mcol, err, sizeof(err))) { fail(err); }
        if (mcol != 2 || mabort[0] || mabort[1]) { fail("mixed-quant deferred collect mismatch"); }

        // Both experts are now resident; run 2-expert breadth-first decode with unfused up/gate.
        if (provider->api->begin(mtier, 1, 2, 1, err, sizeof(err))) { fail(err); }
        if (provider->format->prepare(mtier, mreqs.data(), 2, mslots.data(), err, sizeof(err))) { fail(err); }
        if (mslots[0] < 0 || mslots[1] < 0) { fail("expected resident slots for mixed-quant unfused decode"); }
        if (provider->format->launch(mtier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
            fail(err);
        }
        if (provider->api->finish(mtier, mout.data(), size_t(latent), err, sizeof(err))) { fail(err); }
        for (int e = 0; e < 2; ++e) {
            std::vector<float> ref;
            expert_ref(up1[e], gate0[e], down0[e], x_input.data(), SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, ref);
            for (auto & v : ref) { v *= mreqs[size_t(e)].weight; }
            const double me = rel_l2(mout.data() + size_t(e) * latent, ref.data(), size_t(latent));
            if (me > 5e-3) {
                std::fprintf(stderr, "unfused mixed-quant decode expert=%d rel_l2=%g\n", e, me);
                fail("unfused mixed-quant decode numerical mismatch");
            }
        }
        provider->api->destroy(mtier);
    }

    // ---- Test 8: Constant high-residency decode calls keep costs2 anchored on fixed call overhead ----
    ssd_vram_host_costs const8_costs = {};
    {
        ssd::gpu::testing::tier_options c8_opts = opts;
        c8_opts.max_slots = 32;
        c8_opts.elastic = false;
        c8_opts.watermark = false;
        c8_opts.async_upload = false;
        c8_opts.deferred_upload = false;
        void * ctier = provider->testing->create(64ull << 20, &c8_opts, err, sizeof(err));
        if (!ctier) { fail(err); }
        if (provider->api->declare(ctier, &layout.c, err, sizeof(err))) { fail(err); }

        std::vector<ssd_vram_request> c8_reqs;
        c8_reqs.reserve(8);
        for (int e = 0; e < 8; ++e) {
            c8_reqs.push_back(make_request(0, e, 0.125f, up0_bytes, gate0_bytes, down0_bytes));
        }
        std::vector<int> c8_slots(8, -1);
        std::vector<float> c8_out(8 * size_t(latent), 0.0f);
        if (provider->api->begin(ctier, 1, 1, 1, err, sizeof(err))) { fail(err); }
        if (provider->format->prepare(ctier, c8_reqs.data(), 8, c8_slots.data(), err, sizeof(err))) { fail(err); }
        for (int e = 0; e < 8; ++e) {
            if (provider->api->admit(ctier, &c8_reqs[size_t(e)], role0(e, 0), role0(e, 1), role0(e, 2), 0, err, sizeof(err))) {
                fail(err);
            }
        }
        if (provider->api->finish(ctier, c8_out.data(), size_t(latent), err, sizeof(err))) { fail(err); }

        for (int iter = 0; iter < 16; ++iter) {
            if (provider->api->begin(ctier, 1, uint64_t(iter + 2), 1, err, sizeof(err))) { fail(err); }
            if (provider->format->prepare(ctier, c8_reqs.data(), 8, c8_slots.data(), err, sizeof(err))) { fail(err); }
            for (int e = 0; e < 8; ++e) {
                if (c8_slots[size_t(e)] < 0) { fail("expected all 8 experts resident in constant-k costs2 test"); }
            }
            if (provider->format->launch(ctier, x_input.data(), size_t(latent) * sizeof(float), &act_swiglu, err, sizeof(err))) {
                fail(err);
            }
            if (provider->api->finish(ctier, c8_out.data(), size_t(latent), err, sizeof(err))) { fail(err); }
        }
        provider->host->costs2(ctier, &const8_costs);
        const double pred8 = const8_costs.resident_call_us + 8.0 * const8_costs.resident_expert_us;
        if (!std::isfinite(const8_costs.resident_call_us) || !std::isfinite(const8_costs.resident_expert_us) ||
                !(const8_costs.resident_call_us > 0.0) || !(const8_costs.resident_expert_us > 0.0) ||
                const8_costs.resident_call_us > 120.0 + 1e-6 ||
                const8_costs.resident_call_us > 0.5 * pred8 + 1e-6) {
            std::fprintf(stderr, "const8 costs2 call_us=%.2f expert_us=%.2f pred8=%.2f\n",
                const8_costs.resident_call_us, const8_costs.resident_expert_us, pred8);
            fail("constant-k costs2 fit inflated resident_call_us or collapsed slope");
        }
        provider->api->destroy(ctier);
    }

    // ---- Test 9: Multi-layer GPU prefill accumulation edge cases (duplicate routes, 0-route rows,
    //              non-zero CPU output preservation, sparse compaction, zero-GPU-route layer, cancel/reuse) ----
    double pre_edge_err = 0.0;
    {
        ssd::gpu::testing::tier_options edge_opts = opts;
        edge_opts.max_slots = 16;
        void * etier = provider->testing->create(64ull << 20, &edge_opts, err, sizeof(err));
        if (!etier) { fail(err); }
        if (provider->api->declare(etier, &layout.c, err, sizeof(err))) { fail(err); }

        // Preload 2 experts on layer 0 and 1 expert on layer 1 so we have resident hits across layers.
        if (provider->api->begin(etier, 1, 1, 1, err, sizeof(err))) { fail(err); }
        ssd_vram_request init_l0[2] = {
            make_request(0, 0, 0.5f, up0_bytes, gate0_bytes, down0_bytes),
            make_request(0, 1, 0.5f, up0_bytes, gate0_bytes, down0_bytes),
        };
        int islots[2] = {};
        if (provider->format->prepare(etier, init_l0, 2, islots, err, sizeof(err))) { fail(err); }
        for (int e = 0; e < 2; ++e) {
            if (provider->api->admit(etier, &init_l0[e], role0(e, 0), role0(e, 1), role0(e, 2), 0, err, sizeof(err))) {
                fail(err);
            }
        }
        std::vector<float> dummy_out(2 * size_t(latent), 0.0f);
        if (provider->api->finish(etier, dummy_out.data(), size_t(latent), err, sizeof(err))) { fail(err); }

        if (provider->api->begin(etier, 1, 2, 1, err, sizeof(err))) { fail(err); }
        ssd_vram_request init_l1 = make_request(1, 0, 1.0f, up1_bytes, gate1_bytes, down1_bytes);
        int islot1 = -1;
        if (provider->format->prepare(etier, &init_l1, 1, &islot1, err, sizeof(err))) { fail(err); }
        if (provider->api->admit(etier, &init_l1, role1(0, 0), role1(0, 1), role1(0, 2), 0, err, sizeof(err))) {
            fail(err);
        }
        if (provider->api->finish(etier, dummy_out.data(), size_t(latent), err, sizeof(err))) { fail(err); }

        // Enter retained prefill phase.
        if (provider->api->begin(etier, 1, 0, 0, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_pass(etier, tokens, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_accumulate(etier, tokens, err, sizeof(err))) { fail(err); }

        // 9a: Layer 0 without post_norm, SWIGLU_CLAMP, 0-route rows, duplicate (tok, expert) routes,
        // and non-zero pre-existing CPU output values.
        std::vector<int> eslots(experts, -1);
        if (provider->prefill->prepare(etier, pre_reqs.data(), experts, eslots.data(), err, sizeof(err))) { fail(err); }
        if (eslots[0] < 0 || eslots[1] < 0) { fail("expected prefill resident hits in edge test 9a"); }

        std::vector<int32_t> routes_9a(size_t(tokens) * nslots, -1);
        std::vector<float>   weights_9a(size_t(tokens) * nslots, 0.0f);
        std::vector<uint8_t> untouched_9a(size_t(tokens), 0);
        for (int t = 0; t < tokens; ++t) {
            if (t == 0 || t == 1 || t == 17 || t == tokens - 1) {
                untouched_9a[size_t(t)] = 1;
                // Mix of -1 and CPU-only expert 15 (not resident, not transient).
                routes_9a[size_t(t) * nslots + 0] = (t == 17) ? 15 : -1;
                weights_9a[size_t(t) * nslots + 0] = 0.5f;
                continue;
            }
            if (t == 5) {
                // Duplicate resident expert 0 on the same token.
                routes_9a[size_t(t) * nslots + 0] = 0; weights_9a[size_t(t) * nslots + 0] = 0.25f;
                routes_9a[size_t(t) * nslots + 1] = 0; weights_9a[size_t(t) * nslots + 1] = 0.35f;
                routes_9a[size_t(t) * nslots + 2] = 4; weights_9a[size_t(t) * nslots + 2] = 0.40f;
            } else if (t == 6) {
                // Duplicate transient expert 4 on the same token.
                routes_9a[size_t(t) * nslots + 0] = 4; weights_9a[size_t(t) * nslots + 0] = 0.30f;
                routes_9a[size_t(t) * nslots + 1] = 4; weights_9a[size_t(t) * nslots + 1] = 0.20f;
                routes_9a[size_t(t) * nslots + 2] = 1; weights_9a[size_t(t) * nslots + 2] = 0.50f;
            } else {
                const int gpu_pool[4] = { 0, 1, 4, 5 };
                for (int s = 0; s < nslots; ++s) {
                    routes_9a[size_t(t) * nslots + size_t(s)] = gpu_pool[(t + s) % 4];
                    weights_9a[size_t(t) * nslots + size_t(s)] = 0.2f + 0.15f * float(s);
                }
            }
        }
        ssd_vram_prefill_transient trans_9a[2] = {
            { 4, SSD_VRAM_PREFILL_TRANSIENT_RAM, { role0(4, 0), role0(4, 1), role0(4, 2) }, nullptr, nullptr },
            { 5, SSD_VRAM_PREFILL_TRANSIENT_RAM, { role0(5, 0), role0(5, 1), role0(5, 2) }, nullptr, nullptr },
        };
        const ssd_vram_prefill_launch opts_9a = {
            { SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, 0.0f, 0.0f, limit },
            nullptr, 0.0f, 0
        };
        if (provider->prefill->launch(etier, x_input.data(), size_t(latent) * sizeof(float),
                routes_9a.data(), weights_9a.data(), nslots, tokens, trans_9a, 2, &opts_9a, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> base_out(size_t(tokens) * latent);
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < latent; ++c) {
                base_out[size_t(t) * latent + size_t(c)] = 0.5f + 0.01f * float(t) - 0.0005f * float(c);
            }
        }
        std::vector<float> out_9a = base_out;
        ssd_vram_prefill_stats st_9a = {};
        if (provider->prefill->finish(etier, out_9a.data(), size_t(latent), &st_9a, err, sizeof(err))) { fail(err); }

        std::vector<float> ref_9a_f32 = base_out;
        std::vector<float> ref_9a_q8  = base_out;
        for (int t = 0; t < tokens; ++t) {
            if (untouched_9a[size_t(t)]) {
                for (int c = 0; c < latent; ++c) {
                    if (out_9a[size_t(t) * latent + size_t(c)] != base_out[size_t(t) * latent + size_t(c)]) {
                        fail("0-route token row was modified in prefill 9a");
                    }
                }
                continue;
            }
            for (int s = 0; s < nslots; ++s) {
                const int e = routes_9a[size_t(t) * nslots + size_t(s)];
                const float w = weights_9a[size_t(t) * nslots + size_t(s)];
                if (e < 0 || e == 15) { continue; }
                std::vector<float> df, dq;
                expert_ref(up0[size_t(e)], gate0[size_t(e)], down0[size_t(e)], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, limit, 0, 0, nullptr, 0, df, false);
                expert_ref(up0[size_t(e)], gate0[size_t(e)], down0[size_t(e)], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, limit, 0, 0, nullptr, 0, dq, true);
                for (int c = 0; c < latent; ++c) {
                    ref_9a_f32[size_t(t) * latent + size_t(c)] += df[size_t(c)] * w;
                    ref_9a_q8[size_t(t) * latent + size_t(c)]  += dq[size_t(c)] * w;
                }
            }
        }
        const double err_9a = std::min(
            rel_l2(out_9a.data(), ref_9a_f32.data(), ref_9a_f32.size()),
            rel_l2(out_9a.data(), ref_9a_q8.data(), ref_9a_q8.size()));
        if (err_9a > 5e-3) {
            std::fprintf(stderr, "prefill 9a (dup/0-route/no-norm/clamp) rel_l2=%g\n", err_9a);
            fail("prefill edge test 9a numerical mismatch");
        }
        pre_edge_err = std::max(pre_edge_err, err_9a);

        // 9b: Layer 1 (Q4_K/Q4_K/Q8_0) sparse GPU routing (12/48 = 25% active -> triggers compaction) + post_norm ON.
        std::vector<ssd_vram_request> l1_pre_reqs(experts);
        for (int e = 0; e < experts; ++e) {
            l1_pre_reqs[size_t(e)] = make_request(1, e, 1.0f, up1_bytes, gate1_bytes, down1_bytes);
        }
        std::vector<int> eslots_l1(experts, -1);
        if (provider->prefill->prepare(etier, l1_pre_reqs.data(), experts, eslots_l1.data(), err, sizeof(err))) { fail(err); }
        if (eslots_l1[0] < 0) { fail("expected layer 1 resident hit in edge test 9b"); }

        std::vector<int32_t> routes_9b(size_t(tokens) * nslots, -1);
        std::vector<float>   weights_9b(size_t(tokens) * nslots, 0.0f);
        for (int t = 0; t < tokens; ++t) {
            if (t % 4 != 1) { continue; } // 12 active tokens out of 48 (< 75% threshold)
            routes_9b[size_t(t) * nslots + 0] = 0; weights_9b[size_t(t) * nslots + 0] = 0.6f;
            routes_9b[size_t(t) * nslots + 1] = 2; weights_9b[size_t(t) * nslots + 1] = 0.4f;
        }
        ssd_vram_prefill_transient trans_9b = {
            2, SSD_VRAM_PREFILL_TRANSIENT_RAM, { role1(2, 0), role1(2, 1), role1(2, 2) }, nullptr, nullptr
        };
        if (provider->prefill->launch(etier, x_input.data(), size_t(latent) * sizeof(float),
                routes_9b.data(), weights_9b.data(), nslots, tokens, &trans_9b, 1, &pre_opts, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> out_9b = base_out;
        ssd_vram_prefill_stats st_9b = {};
        if (provider->prefill->finish(etier, out_9b.data(), size_t(latent), &st_9b, err, sizeof(err))) { fail(err); }

        std::vector<float> ref_9b_f32 = base_out;
        std::vector<float> ref_9b_q8  = base_out;
        for (int t = 0; t < tokens; ++t) {
            if (t % 4 != 1) {
                for (int c = 0; c < latent; ++c) {
                    if (out_9b[size_t(t) * latent + size_t(c)] != base_out[size_t(t) * latent + size_t(c)]) {
                        fail("inactive token row was modified in sparse compacted prefill 9b");
                    }
                }
                continue;
            }
            const int es[2] = { 0, 2 };
            const float ws[2] = { 0.6f, 0.4f };
            for (int k = 0; k < 2; ++k) {
                std::vector<float> df, dq;
                expert_ref(up1[size_t(es[k])], gate1[size_t(es[k])], down1[size_t(es[k])], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, df, false);
                expert_ref(up1[size_t(es[k])], gate1[size_t(es[k])], down1[size_t(es[k])], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, dq, true);
                for (int c = 0; c < latent; ++c) {
                    ref_9b_f32[size_t(t) * latent + size_t(c)] += df[size_t(c)] * ws[k];
                    ref_9b_q8[size_t(t) * latent + size_t(c)]  += dq[size_t(c)] * ws[k];
                }
            }
        }
        const double err_9b = std::min(
            rel_l2(out_9b.data(), ref_9b_f32.data(), ref_9b_f32.size()),
            rel_l2(out_9b.data(), ref_9b_q8.data(), ref_9b_q8.size()));
        if (err_9b > 2e-2) {
            std::fprintf(stderr, "prefill 9b (sparse compact + post_norm + Q4_K) rel_l2=%g\n", err_9b);
            fail("prefill edge test 9b numerical mismatch");
        }

        // 9c: Zero-GPU-route layer with SSD transient stage credit drain.
        if (provider->prefill->prepare(etier, pre_reqs.data(), experts, eslots.data(), err, sizeof(err))) { fail(err); }
        std::vector<int32_t> empty_routes(size_t(tokens) * nslots, -1);
        std::vector<float>   empty_weights(size_t(tokens) * nslots, 0.0f);
        stage_tracker empty_tracker;
        ssd_vram_prefill_transient empty_ssd = {
            6, SSD_VRAM_PREFILL_TRANSIENT_SSD, { role0(6, 0), role0(6, 1), role0(6, 2) },
            stage_tracker::call, &empty_tracker
        };
        if (provider->prefill->launch(etier, x_input.data(), size_t(latent) * sizeof(float),
                empty_routes.data(), empty_weights.data(), nslots, tokens, &empty_ssd, 1, &opts_9a, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> out_9c = base_out;
        if (provider->prefill->finish(etier, out_9c.data(), size_t(latent), nullptr, err, sizeof(err))) { fail(err); }
        if (empty_tracker.released != 1) { fail("zero-GPU-route prefill failed to release SSD stage credit"); }
        if (out_9c != base_out) { fail("zero-GPU-route prefill modified output buffer"); }

        // 9d: cancel() cleanup followed by a valid prefill pass.
        if (provider->prefill->prepare(etier, pre_reqs.data(), experts, eslots.data(), err, sizeof(err))) { fail(err); }
        if (provider->prefill->launch(etier, x_input.data(), size_t(latent) * sizeof(float),
                routes_9a.data(), weights_9a.data(), nslots, tokens, trans_9a, 2, &opts_9a, err, sizeof(err))) {
            fail(err);
        }
        if (provider->prefill->cancel(etier, err, sizeof(err))) { fail(err); }

        if (provider->prefill->prepare(etier, pre_reqs.data(), experts, eslots.data(), err, sizeof(err))) { fail(err); }
        if (provider->prefill->launch(etier, x_input.data(), size_t(latent) * sizeof(float),
                routes_9a.data(), weights_9a.data(), nslots, tokens, trans_9a, 2, &opts_9a, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> out_9d = base_out;
        if (provider->prefill->finish(etier, out_9d.data(), size_t(latent), nullptr, err, sizeof(err))) { fail(err); }
        const double err_9d = std::min(
            rel_l2(out_9d.data(), ref_9a_f32.data(), ref_9a_f32.size()),
            rel_l2(out_9d.data(), ref_9a_q8.data(), ref_9a_q8.size()));
        if (err_9d > 5e-3) {
            std::fprintf(stderr, "prefill 9d (post-cancel reuse) rel_l2=%g\n", err_9d);
            fail("prefill post-cancel reuse numerical mismatch");
        }

        // ---- Test 10a: Large n_tokens (> prefill_max_chunk_rows = 2048) chunked GPU scatter-add ----
        constexpr int big_tokens = 2200;
        constexpr int uniq_x = 16;
        if (provider->elastic->reserve_pass(etier, big_tokens, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_accumulate(etier, big_tokens, err, sizeof(err))) { fail(err); }
        if (provider->prefill->prepare(etier, pre_reqs.data(), experts, eslots.data(), err, sizeof(err))) { fail(err); }

        std::vector<float> big_x(size_t(big_tokens) * latent);
        for (int t = 0; t < big_tokens; ++t) {
            std::memcpy(big_x.data() + size_t(t) * latent,
                x_input.data() + size_t(t % uniq_x) * latent, size_t(latent) * sizeof(float));
        }
        std::vector<int32_t> big_routes(size_t(big_tokens) * 2, -1);
        std::vector<float>   big_weights(size_t(big_tokens) * 2, 0.0f);
        for (int t = 0; t < big_tokens; ++t) {
            big_routes[size_t(t) * 2 + 0]  = 0; // resident expert 0 sees all 2200 tokens (> 2048 chunk limit)
            big_weights[size_t(t) * 2 + 0] = 0.3f + 0.0002f * float(t % 500);
            big_routes[size_t(t) * 2 + 1]  = 4; // RAM transient expert 4 also sees all 2200 tokens
            big_weights[size_t(t) * 2 + 1] = 0.7f - 0.0002f * float(t % 500);
        }
        ssd_vram_prefill_transient big_trans = {
            4, SSD_VRAM_PREFILL_TRANSIENT_RAM, { role0(4, 0), role0(4, 1), role0(4, 2) }, nullptr, nullptr
        };
        const ssd_vram_prefill_launch opts_10a = {
            { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f },
            nullptr, 0.0f, 0
        };
        if (provider->prefill->launch(etier, big_x.data(), size_t(latent) * sizeof(float),
                big_routes.data(), big_weights.data(), 2, big_tokens, &big_trans, 1, &opts_10a, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> big_out(size_t(big_tokens) * latent, 0.0f);
        if (provider->prefill->finish(etier, big_out.data(), size_t(latent), nullptr, err, sizeof(err))) { fail(err); }

        std::array<std::vector<float>, uniq_x> e0_f32, e0_q8, e4_f32, e4_q8;
        for (int u = 0; u < uniq_x; ++u) {
            expert_ref(up0[0], gate0[0], down0[0], x_input.data() + size_t(u) * latent,
                SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, e0_f32[size_t(u)], false);
            expert_ref(up0[0], gate0[0], down0[0], x_input.data() + size_t(u) * latent,
                SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, e0_q8[size_t(u)], true);
            expert_ref(up0[4], gate0[4], down0[4], x_input.data() + size_t(u) * latent,
                SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, e4_f32[size_t(u)], false);
            expert_ref(up0[4], gate0[4], down0[4], x_input.data() + size_t(u) * latent,
                SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, nullptr, 0, e4_q8[size_t(u)], true);
        }
        std::vector<float> big_ref_f32(size_t(big_tokens) * latent, 0.0f);
        std::vector<float> big_ref_q8(size_t(big_tokens) * latent, 0.0f);
        for (int t = 0; t < big_tokens; ++t) {
            const size_t u = size_t(t % uniq_x);
            const float w0 = big_weights[size_t(t) * 2 + 0];
            const float w4 = big_weights[size_t(t) * 2 + 1];
            for (int c = 0; c < latent; ++c) {
                big_ref_f32[size_t(t) * latent + size_t(c)] = e0_f32[u][size_t(c)] * w0 + e4_f32[u][size_t(c)] * w4;
                big_ref_q8[size_t(t) * latent + size_t(c)]  = e0_q8[u][size_t(c)]  * w0 + e4_q8[u][size_t(c)]  * w4;
            }
        }
        const double err_10a = std::min(
            rel_l2(big_out.data(), big_ref_f32.data(), big_ref_f32.size()),
            rel_l2(big_out.data(), big_ref_q8.data(), big_ref_q8.size()));
        if (err_10a > 5e-3) {
            std::fprintf(stderr, "prefill 10a (2200-token chunked GPU accum) rel_l2=%g\n", err_10a);
            fail("large-token chunked prefill numerical mismatch");
        }
        pre_edge_err = std::max(pre_edge_err, err_10a);
        provider->api->destroy(etier);
    }

    // ---- Test 10b: Unfused mixed-quant (up != gate) grouped prefill with GPU scatter-add ----
    {
        const size_t mix_up_bytes   = ggml_row_size(GGML_TYPE_Q4_K, latent) * hidden;
        const size_t mix_gate_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
        const size_t mix_down_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
        const size_t mix_exp_bytes  = mix_up_bytes + mix_gate_bytes + mix_down_bytes;
        std::vector<uint8_t> mix_weights(2 * mix_exp_bytes);
        for (int e = 0; e < 2; ++e) {
            uint8_t * base = mix_weights.data() + size_t(e) * mix_exp_bytes;
            std::memcpy(base, weights1.data() + size_t(e) * exp1_bytes, mix_up_bytes);
            std::memcpy(base + mix_up_bytes, weights0.data() + size_t(e) * exp0_bytes + up0_bytes, mix_gate_bytes);
            std::memcpy(base + mix_up_bytes + mix_gate_bytes, weights0.data() + size_t(e) * exp0_bytes + up0_bytes + gate0_bytes, mix_down_bytes);
        }
        const declared_layout mix_layout(latent, hidden, 2, {
            { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
        });
        ssd::gpu::testing::tier_options mix_opts = opts;
        mix_opts.max_slots = 4;
        void * mptier = provider->testing->create(64ull << 20, &mix_opts, err, sizeof(err));
        if (!mptier) { fail(err); }
        if (provider->api->declare(mptier, &mix_layout.c, err, sizeof(err))) { fail(err); }

        std::vector<ssd_vram_request> mreqs = {
            make_request(0, 0, 0.7f, mix_up_bytes, mix_gate_bytes, mix_down_bytes),
            make_request(0, 1, 0.3f, mix_up_bytes, mix_gate_bytes, mix_down_bytes),
        };
        if (provider->api->begin(mptier, 1, 0, 0, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_pass(mptier, tokens, err, sizeof(err))) { fail(err); }
        if (provider->elastic->reserve_accumulate(mptier, tokens, err, sizeof(err))) { fail(err); }
        std::vector<int> mslots(2, -1);
        if (provider->prefill->prepare(mptier, mreqs.data(), 2, mslots.data(), err, sizeof(err))) { fail(err); }

        std::vector<int32_t> mroutes(size_t(tokens) * 2, -1);
        std::vector<float>   mweights(size_t(tokens) * 2, 0.0f);
        for (int t = 0; t < tokens; ++t) {
            mroutes[size_t(t) * 2 + 0] = 0; mweights[size_t(t) * 2 + 0] = 0.65f;
            mroutes[size_t(t) * 2 + 1] = 1; mweights[size_t(t) * 2 + 1] = 0.35f;
        }
        const uint8_t * b0 = mix_weights.data();
        const uint8_t * b1 = mix_weights.data() + mix_exp_bytes;
        ssd_vram_prefill_transient mtrans[2] = {
            { 0, SSD_VRAM_PREFILL_TRANSIENT_RAM, { b0, b0 + mix_up_bytes, b0 + mix_up_bytes + mix_gate_bytes }, nullptr, nullptr },
            { 1, SSD_VRAM_PREFILL_TRANSIENT_RAM, { b1, b1 + mix_up_bytes, b1 + mix_up_bytes + mix_gate_bytes }, nullptr, nullptr },
        };
        if (provider->prefill->launch(mptier, x_input.data(), size_t(latent) * sizeof(float),
                mroutes.data(), mweights.data(), 2, tokens, mtrans, 2, &pre_opts, err, sizeof(err))) {
            fail(err);
        }
        std::vector<float> mpout(size_t(tokens) * latent, 0.0f);
        if (provider->prefill->finish(mptier, mpout.data(), size_t(latent), nullptr, err, sizeof(err))) { fail(err); }

        std::vector<float> mref_f32(size_t(tokens) * latent, 0.0f);
        std::vector<float> mref_q8(size_t(tokens) * latent, 0.0f);
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < 2; ++e) {
                const float w = mweights[size_t(t) * 2 + size_t(e)];
                std::vector<float> df, dq;
                expert_ref(up1[size_t(e)], gate0[size_t(e)], down0[size_t(e)], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, df, false);
                expert_ref(up1[size_t(e)], gate0[size_t(e)], down0[size_t(e)], x_input.data() + size_t(t) * latent,
                    SSD_VRAM_ACTIVATION_SWIGLU, 0, 0, 0, &post_norm, post_norm_eps, dq, true);
                for (int c = 0; c < latent; ++c) {
                    mref_f32[size_t(t) * latent + size_t(c)] += df[size_t(c)] * w;
                    mref_q8[size_t(t) * latent + size_t(c)]  += dq[size_t(c)] * w;
                }
            }
        }
        const double err_10b = std::min(
            rel_l2(mpout.data(), mref_f32.data(), mref_f32.size()),
            rel_l2(mpout.data(), mref_q8.data(), mref_q8.size()));
        if (err_10b > 2e-2) {
            std::fprintf(stderr, "prefill 10b (unfused mixed-quant GPU accum) rel_l2=%g\n", err_10b);
            fail("unfused mixed-quant prefill numerical mismatch");
        }
        provider->api->destroy(mptier);
    }

    // ---- Test 11: Proactive DEVICE_LOCAL budget admission and elastic OOM reclaim ----
    // Verifies that discrete Vulkan allocations exceeding free VK_EXT_memory_budget do not
    // silently spill to host GTT / WDDM shared memory: a disarmed tier rejects the excess
    // cleanly, whereas an armed prefill tier proactively reclaims elastic blocks before
    // vkAllocateMemory and regrows once the allocation is released.
    {
        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(device);
        const size_t buft_max = dev_buft ? ggml_backend_buft_get_max_size(dev_buft) : 0;
        size_t free_init = 0, total_vram = 0;
        ggml_backend_dev_memory(device, &free_init, &total_vram);
        if (dev_buft && buft_max >= (1024ull << 20) && free_init >= (2048ull << 20)) {
            std::vector<int32_t> big_ids(16);
            for (int i = 0; i < 16; ++i) { big_ids[size_t(i)] = i; }
            const declared_layout big_layout = declared_layout::uniform(
                4096, 2048, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, big_ids);
            ssd::gpu::testing::tier_options rec_opts = opts;
            rec_opts.safety_mib = 512;
            rec_opts.margin_mib = 512;
            rec_opts.low_mib = 256;
            rec_opts.high_mib = 640;
            rec_opts.max_slots = 4096;
            rec_opts.elastic = true;
            rec_opts.demand_reclaim = true;
            rec_opts.global = true;
            rec_opts.keep_across_requests = true;

            void * rtier = provider->testing->create(UINT64_MAX, &rec_opts, err, sizeof(err));
            if (!rtier) { fail(err); }
            if (provider->api->declare(rtier, &big_layout.c, err, sizeof(err))) { fail(err); }
            if (provider->elastic->reserve(rtier, err, sizeof(err))) { fail(err); }
            // Transition to decode to grow the elastic tier down to safety_mib with reclaimer disarmed.
            if (provider->elastic->phase_complete(rtier, 1, err, sizeof(err))) { fail(err); }

            int slots_before = 0;
            if (provider->elastic->preload_slots(rtier, &slots_before, err, sizeof(err))) { fail(err); }
            size_t free_after_grow = 0, total_after_grow = 0;
            ggml_backend_dev_memory(device, &free_after_grow, &total_after_grow);

            // Exceed free_after_grow by 512 MiB (> 1 elastic block of ~408 MiB) so reclaiming
            // frees at least 2 blocks and subsequent decode regrowth stays well above safety_mib.
            const size_t probe_bytes = ((free_after_grow + (512ull << 20)) / (1ull << 20)) * (1ull << 20);
            if (slots_before > 32 && probe_bytes <= buft_max) {
                // 11a: Reclaimer disarmed -> must reject exceeding DEVICE_LOCAL budget instead of spilling to GTT.
                ggml_backend_buffer_t rejected = ggml_backend_buft_alloc_buffer(dev_buft, probe_bytes);
                if (rejected) {
                    ggml_backend_buffer_free(rejected);
                    provider->api->destroy(rtier);
                    fail("disarmed Vulkan DEVICE_LOCAL alloc exceeded free budget (silent GTT spillover)");
                }

                // 11b: Arm prefill reclaimer -> must proactively reclaim elastic blocks and succeed.
                if (provider->api->begin(rtier, 1, 0, 0, err, sizeof(err))) { fail(err); }
                ggml_backend_buffer_t admitted = ggml_backend_buft_alloc_buffer(dev_buft, probe_bytes);
                if (!admitted) {
                    provider->api->destroy(rtier);
                    fail("armed Vulkan DEVICE_LOCAL alloc failed to proactively reclaim elastic VRAM");
                }
                int slots_after = 0;
                if (provider->elastic->preload_slots(rtier, &slots_after, err, sizeof(err))) {
                    ggml_backend_buffer_free(admitted);
                    provider->api->destroy(rtier);
                    fail(err);
                }
                if (!(slots_after < slots_before)) {
                    ggml_backend_buffer_free(admitted);
                    provider->api->destroy(rtier);
                    fail("armed Vulkan DEVICE_LOCAL alloc succeeded without shrinking elastic slots");
                }

                // 11c: Release buffer and return to decode -> tier regrows into freed VRAM.
                ggml_backend_buffer_free(admitted);
                if (provider->elastic->phase_complete(rtier, 1, err, sizeof(err))) {
                    provider->api->destroy(rtier);
                    fail(err);
                }
                int slots_regrown = 0;
                if (provider->elastic->preload_slots(rtier, &slots_regrown, err, sizeof(err))) {
                    provider->api->destroy(rtier);
                    fail(err);
                }
                if (!(slots_regrown > slots_after)) {
                    provider->api->destroy(rtier);
                    fail("elastic Vulkan tier did not regrow after buffer release");
                }
                std::printf("  PASS proactive_budget_reclaim (probe=%.0f MiB, free_before=%.0f MiB, slots %d -> %d -> %d)\n",
                    probe_bytes / 1048576.0, free_after_grow / 1048576.0, slots_before, slots_after, slots_regrown);
            }
            provider->api->destroy(rtier);
        }
    }

    std::printf("VULKAN_VRAM_TIER_PASS prefill_rel_l2=%.6f edge_rel_l2=%.6f copy_gbps=%.2f const8_call_us=%.1f const8_expert_us=%.1f\n",
        pre_err, pre_edge_err, costs.pageable_us_per_mb > 0.0 ? 1e3 / costs.pageable_us_per_mb : 0.0,
        const8_costs.resident_call_us, const8_costs.resident_expert_us);
    return 0;
}
