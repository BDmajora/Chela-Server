// SPDX-License-Identifier: Apache-2.0
// Boundary verification for Vulkan compute dispatches whose row/token dimensions exceed
// Vulkan's minimum guaranteed maxComputeWorkGroupCount (65535), such as 66k-token prefill ubatches.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int64_t N_LARGE = 66000;

void fill_pattern(ggml_tensor * t, uint32_t seed) {
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> buf(n);
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t h = (uint32_t(i) * 2654435761u) ^ (seed * 2246822519u);
            buf[i] = float(int32_t(h & 0xFFFFu) - 32768) / 32768.0f;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> buf(n);
        for (int64_t i = 0; i < n; ++i) {
            buf[i] = int32_t((uint64_t(i) + seed) % 4u);
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(int32_t));
    }
}

bool run_case(ggml_backend_t vk, ggml_backend_t cpu, const char * name,
              const std::function<ggml_tensor *(ggml_context *)> & build,
              float max_abs_tol = 1e-4f) {
    auto eval = [&](ggml_backend_t backend, std::vector<float> & out) -> bool {
        ggml_init_params params { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * dst = build(ctx);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(gf, dst);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            ggml_free(ctx);
            return false;
        }
        uint32_t seed = 1;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                if (t->type == GGML_TYPE_I32 && std::strcmp(t->name, "pos") == 0) {
                    const int64_t n = ggml_nelements(t);
                    std::vector<int32_t> pos(n);
                    for (int64_t i = 0; i < n; ++i) {
                        pos[i] = int32_t(i % 2048);
                    }
                    ggml_backend_tensor_set(t, pos.data(), 0, n * sizeof(int32_t));
                } else {
                    fill_pattern(t, seed++);
                }
            }
        }
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref, got;
    if (!eval(cpu, ref)) {
        std::fprintf(stderr, "%s: CPU eval failed\n", name);
        return false;
    }
    if (!eval(vk, got)) {
        std::fprintf(stderr, "%s: Vulkan eval failed\n", name);
        return false;
    }
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        return false;
    }
    float max_diff = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool ref_inf = std::isinf(ref[i]);
        const bool got_inf = std::isinf(got[i]);
        if (ref_inf || got_inf) {
            if (ref_inf != got_inf || std::signbit(ref[i]) != std::signbit(got[i])) {
                std::fprintf(stderr, "%s: inf mismatch at %zu (got=%g ref=%g)\n", name, i, got[i], ref[i]);
                return false;
            }
            continue;
        }
        if (std::isnan(got[i]) || std::isnan(ref[i])) {
            std::fprintf(stderr, "%s: NaN at %zu (got=%g ref=%g)\n", name, i, got[i], ref[i]);
            return false;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_diff) {
            max_diff = d;
            worst_idx = i;
        }
    }
    if (max_diff > max_abs_tol) {
        std::fprintf(stderr, "%s: max_diff=%g at %zu (got=%g ref=%g)\n",
                     name, max_diff, worst_idx, got[worst_idx], ref[worst_idx]);
        return false;
    }
    std::printf("  PASS %-32s (n=%zu, max_diff=%.3g)\n", name, ref.size(), max_diff);
    return true;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strncmp(name, "Vulkan", 6) == 0) {
            vk_dev = dev;
            break;
        }
    }
    if (!vk_dev) {
        std::printf("SKIP: no Vulkan backend available\n");
        return 0;
    }

    ggml_backend_t vk = ggml_backend_dev_init(vk_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!vk || !cpu) {
        std::fprintf(stderr, "failed to initialize Vulkan or CPU backend\n");
        if (vk) { ggml_backend_free(vk); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    std::printf("Vulkan large-ubatch boundary suite on %s (N=%lld)\n",
                ggml_backend_dev_description(vk_dev), (long long) N_LARGE);

    bool ok = true;

    // 1. RMS_NORM X-dim > 65535 (hidden-dim norm)
    ok = ok && run_case(vk, cpu, "rms_norm_x_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        return ggml_rms_norm(ctx, a, 1e-6f);
    });

    // 2. RMS_NORM Y-dim > 65535 (per-head Q/K norm)
    ok = ok && run_case(vk, cpu, "rms_norm_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        return ggml_rms_norm(ctx, a, 1e-6f);
    });

    // 3. Fused RMS_NORM + MUL Y-dim > 65535
    ok = ok && run_case(vk, cpu, "rms_norm_mul_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        return ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), w);
    });

    // 4. Fused RMS_NORM + MUL + ROPE (NEOX) Y-dim > 65535
    ok = ok && run_case(vk, cpu, "rms_norm_mul_rope_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_LARGE);
        ggml_set_name(pos, "pos");
        ggml_tensor * norm = ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), w);
        return ggml_rope_ext(ctx, norm, pos, nullptr, 16, GGML_ROPE_TYPE_NEOX, 0,
                             10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    });

    // 5. ADD_ID Y-dim > 65535 (MoE bias add)
    ok = ok && run_case(vk, cpu, "add_id_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, N_LARGE);
        return ggml_add_id(ctx, a, b, ids);
    });

    // 6. DSV4_HC_PRE Y-dim > 65535
    ok = ok && run_case(vk, cpu, "dsv4_hc_pre_y_66k", [](ggml_context * ctx) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, N_LARGE);
        return ggml_dsv4_hc_pre(ctx, x, w);
    });

    // 7. DSV4_HC_POST Z-dim > 65535
    ok = ok && run_case(vk, cpu, "dsv4_hc_post_z_66k", [](ggml_context * ctx) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, N_LARGE);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, N_LARGE);
        ggml_tensor * comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, N_LARGE);
        return ggml_dsv4_hc_post(ctx, x, res, post, comb);
    });

    // 8. DIAG_MASK_INF nrows > 65535
    ok = ok && run_case(vk, cpu, "diag_mask_inf_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, N_LARGE / 2);
        return ggml_diag_mask_inf(ctx, a, 1);
    });

    // 9. Fused UNARY_MUL contiguous + broadcast-rhs > 262144 elements (3D dispatch)
    ok = ok && run_case(vk, cpu, "unary_mul_silu_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        return ggml_mul(ctx, b, ggml_silu(ctx, a));
    });

    ok = ok && run_case(vk, cpu, "unary_mul_sigmoid_bcast_66k", [](ggml_context * ctx) {
        ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N_LARGE);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        return ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
    });

    // 10. Fused SSM_CONV + SILU > 65535 tokens
    ok = ok && run_case(vk, cpu, "ssm_conv_silu_66k", [](ggml_context * ctx) {
        ggml_tensor * sx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 + N_LARGE, 16);
        ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16);
        return ggml_silu(ctx, ggml_ssm_conv(ctx, sx, c));
    });

    // 11. Transposed CONCAT > 65535 columns/rows (GDN conv input layout)
    ok = ok && run_case(vk, cpu, "concat_transpose_66k", [](ggml_context * ctx) {
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 16);
        ggml_tensor * seq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        return ggml_concat(ctx, state, ggml_transpose(ctx, seq), 0);
    });

    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
