// SPDX-License-Identifier: Apache-2.0
// Regression tests for ggml_backend_sched_plan detach/swap sharing reserved galloc buffers,
// buffer-epoch invalidation on reallocation (including ggml_gallocr_alloc_reserved and unified
// SSD scheduler hooks with n_stream == 0), and mixed-quant MUL_MAT_ID cache/alignment parity.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct linear_graph {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * graph = nullptr;
    ggml_tensor  * x     = nullptr;
    ggml_tensor  * y     = nullptr;
    int32_t        n     = 0;

    ~linear_graph() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

bool build_linear_graph(linear_graph & g, ggml_tensor * w, int32_t n_tokens) {
    g.n = n_tokens;
    const size_t mem_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false);
    ggml_init_params gp = { mem_size, nullptr, true };
    g.ctx = ggml_init(gp);
    if (!g.ctx) {
        return false;
    }

    g.x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, w->ne[0], n_tokens);
    ggml_set_input(g.x);

    ggml_tensor * h = ggml_mul_mat(g.ctx, w, g.x);
    ggml_tensor * s = ggml_silu(g.ctx, h);
    g.y = ggml_scale(g.ctx, s, 0.5f);
    ggml_set_output(g.y);

    g.graph = ggml_new_graph_custom(g.ctx, 32, false);
    ggml_build_forward_expand(g.graph, g.y);
    return true;
}

std::vector<float> expected_output(const std::vector<float> & w_data, int32_t k, int32_t m,
        const std::vector<float> & x_data, int32_t n) {
    std::vector<float> out((size_t) m * n, 0.0f);
    for (int32_t col = 0; col < n; ++col) {
        for (int32_t row = 0; row < m; ++row) {
            float dot = 0.0f;
            for (int32_t i = 0; i < k; ++i) {
                dot += w_data[(size_t) row * k + i] * x_data[(size_t) col * k + i];
            }
            const float silu = dot / (1.0f + std::exp(-dot));
            out[(size_t) col * m + row] = 0.5f * silu;
        }
    }
    return out;
}

bool test_plan_detach_swap_and_epoch(ggml_backend_t cpu) {
    constexpr int32_t k = 16;
    constexpr int32_t m = 12;

    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, m);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);

    std::vector<float> w_data((size_t) k * m);
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = 0.05f * (float) ((int) (i % 13) - 6);
    }
    ggml_backend_tensor_set(w, w_data.data(), 0, w_data.size() * sizeof(float));

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);

    // Detaching an unallocated scheduler must return NULL.
    if (ggml_backend_sched_plan_detach(sched) != nullptr) {
        std::fprintf(stderr, "sched_plan_cache: detach succeeded before allocation\n");
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }

    // Reserve for n = 8 so n = 2 and n = 6 both fit without growing buffers.
    {
        linear_graph reserve_g;
        build_linear_graph(reserve_g, w, 8);
        if (!ggml_backend_sched_reserve(sched, reserve_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: initial reserve failed\n");
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return false;
        }
    }

    linear_graph g2;
    linear_graph g6;
    build_linear_graph(g2, w, 2);
    build_linear_graph(g6, w, 6);

    // Allocate shape A (n=2), detach it, then allocate shape B (n=6).
    if (!ggml_backend_sched_alloc_graph(sched, g2.graph)) {
        std::fprintf(stderr, "sched_plan_cache: alloc g2 failed\n");
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }
    ggml_backend_sched_plan_t plan_a = ggml_backend_sched_plan_detach(sched);
    if (!plan_a) {
        std::fprintf(stderr, "sched_plan_cache: detach g2 failed\n");
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }

    if (!ggml_backend_sched_alloc_graph(sched, g6.graph)) {
        std::fprintf(stderr, "sched_plan_cache: alloc g6 failed\n");
        ggml_backend_sched_plan_free(plan_a);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }

    auto run_and_check = [&](linear_graph & g, float bias) -> bool {
        std::vector<float> x_data((size_t) k * g.n);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = bias + 0.03f * (float) ((int) (i % 11) - 5);
        }
        ggml_backend_tensor_set(g.x, x_data.data(), 0, x_data.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "sched_plan_cache: compute failed for n=%d\n", g.n);
            return false;
        }
        std::vector<float> got((size_t) m * g.n);
        ggml_backend_tensor_get(g.y, got.data(), 0, got.size() * sizeof(float));
        const auto want = expected_output(w_data, k, m, x_data, g.n);
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - want[i]) > 1e-4f) {
                std::fprintf(stderr, "sched_plan_cache: mismatch n=%d idx=%zu got=%g want=%g\n",
                        g.n, i, got[i], want[i]);
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    // Run B -> swap A -> run A -> swap B -> run B -> swap A -> run A
    ok = ok && run_and_check(g6, 0.25f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g2, -0.5f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g6, 0.75f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g2, 0.1f);

    // Force a buffer reallocation via a much larger reserve; plan_a (holding B's old epoch)
    // must now be rejected by ggml_backend_sched_plan_swap.
    if (ok) {
        linear_graph big_g;
        build_linear_graph(big_g, w, 512);
        if (!ggml_backend_sched_reserve(sched, big_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: large reserve failed\n");
            ok = false;
        } else if (ggml_backend_sched_plan_swap(sched, plan_a)) {
            std::fprintf(stderr, "sched_plan_cache: swap succeeded after galloc buffer reallocation\n");
            ok = false;
        }
    }

    ggml_backend_sched_plan_free(plan_a);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// Verifies unified SSD scheduler compatibility:
// 1. plan_detach / plan_swap succeeds when ssd_hooks != NULL and n_stream == 0 (the unified
//    --defer-experts / chelaserver path with GPU-resident dense weights) via prepare/reserve/alloc_prepared.
// 2. ggml_gallocr_alloc_reserved growth bumps ggml_gallocr_get_buffer_epoch and invalidates a detached plan.
bool test_ssd_hooks_prepared_plan_and_alloc_reserved_epoch(ggml_backend_t cpu) {
    constexpr int32_t k = 16;
    constexpr int32_t m = 12;

    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, m);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);

    std::vector<float> w_data((size_t) k * m);
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = 0.04f * (float) ((int) (i % 11) - 5);
    }
    ggml_backend_tensor_set(w, w_data.data(), 0, w_data.size() * sizeof(float));

    // Direct gallocr epoch check on probe_n_size + alloc_reserved.
    bool ok = true;
    {
        ggml_backend_buffer_type_t bufts[1] = { ggml_backend_get_default_buffer_type(cpu) };
        ggml_gallocr_t galloc = ggml_gallocr_new_n(bufts, 1);

        linear_graph g8, g4, g512;
        build_linear_graph(g8, w, 8);
        build_linear_graph(g4, w, 4);
        build_linear_graph(g512, w, 512);

        size_t sizes[1] = { 0 };
        bool needs_realloc[1] = { false };

        ggml_gallocr_probe_n_size(galloc, g8.graph, nullptr, nullptr, sizes, needs_realloc);
        if (!needs_realloc[0] || !ggml_gallocr_alloc_reserved(galloc)) {
            std::fprintf(stderr, "sched_plan_cache: initial gallocr_alloc_reserved failed\n");
            ok = false;
        }
        const uint64_t epoch_initial = ggml_gallocr_get_buffer_epoch(galloc);
        if (ok && epoch_initial == 0) {
            std::fprintf(stderr, "sched_plan_cache: initial gallocr_alloc_reserved did not increment buffer_epoch\n");
            ok = false;
        }

        // Smaller graph must not reallocate or bump buffer_epoch.
        ggml_gallocr_probe_n_size(galloc, g4.graph, nullptr, nullptr, sizes, needs_realloc);
        if (ok && (needs_realloc[0] || !ggml_gallocr_alloc_reserved(galloc) ||
                ggml_gallocr_get_buffer_epoch(galloc) != epoch_initial)) {
            std::fprintf(stderr, "sched_plan_cache: same-size gallocr_alloc_reserved unexpectedly bumped buffer_epoch\n");
            ok = false;
        }

        // Larger graph must keep live epoch during probe, then bump buffer_epoch on alloc_reserved.
        ggml_gallocr_probe_n_size(galloc, g512.graph, nullptr, nullptr, sizes, needs_realloc);
        if (ok && (!needs_realloc[0] || ggml_gallocr_get_buffer_epoch(galloc) != epoch_initial)) {
            std::fprintf(stderr, "sched_plan_cache: probe_n_size mutated buffer_epoch prematurely\n");
            ok = false;
        }
        if (ok && (!ggml_gallocr_alloc_reserved(galloc) ||
                ggml_gallocr_get_buffer_epoch(galloc) <= epoch_initial)) {
            std::fprintf(stderr, "sched_plan_cache: growing gallocr_alloc_reserved failed to bump buffer_epoch\n");
            ok = false;
        }

        ggml_gallocr_free(galloc);
    }

    if (!ok) {
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }

    // Unified SSD scheduler test: attach ssd_hooks with zero streamed weights (n_stream == 0).
    static const ggml_backend_sched_ssd_hooks hooks = {
        /* .version        = */ 2,
        /* .size           = */ sizeof(ggml_backend_sched_ssd_hooks),
        /* .stream_home    = */ [](void *, const ggml_tensor *) -> bool { return false; },
        /* .stream_place   = */ [](void *, ggml_backend_t, const ggml_tensor * const *, ggml_tensor * const *, int) -> bool { return false; },
        /* .stream_copy    = */ [](void *, ggml_backend_t, int) -> bool { return false; },
        /* .stream_release = */ [](void *, ggml_backend_t, int) {},
        /* .phase          = */ [](void *, int) {},
        /* .stats          = */ [](void *, ggml_backend_sched_ssd_copy_stats * s) { if (s) { *s = {}; } },
        /* .reset          = */ [](void *) {},
    };

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);
    ggml_backend_sched_set_ssd_runtime(sched, &hooks, nullptr);
    ggml_backend_sched_set_auto_reserve(sched, false);

    auto prepare_and_alloc = [&](ggml_cgraph * gf) -> bool {
        size_t req[1] = { 0 };
        if (!ggml_backend_sched_prepare_graph(sched, gf, req)) {
            return false;
        }
        if (!ggml_backend_sched_reserve_prepared(sched, gf)) {
            return false;
        }
        return ggml_backend_sched_alloc_prepared(sched, gf);
    };

    {
        linear_graph reserve_g;
        build_linear_graph(reserve_g, w, 8);
        if (!ggml_backend_sched_reserve(sched, reserve_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: ssd-hooks initial reserve failed\n");
            ok = false;
        }
    }

    linear_graph g2;
    linear_graph g6;
    linear_graph g512;
    build_linear_graph(g2, w, 2);
    build_linear_graph(g6, w, 6);
    build_linear_graph(g512, w, 512);

    ggml_backend_sched_plan_t plan_a = nullptr;

    if (ok && !prepare_and_alloc(g2.graph)) {
        std::fprintf(stderr, "sched_plan_cache: ssd-hooks prepare_and_alloc g2 failed\n");
        ok = false;
    }
    if (ok) {
        plan_a = ggml_backend_sched_plan_detach(sched);
        if (!plan_a) {
            std::fprintf(stderr, "sched_plan_cache: detach failed when ssd_hooks != NULL and n_stream == 0\n");
            ok = false;
        }
    }
    if (ok) {
        // While a graph is prepared (before alloc_prepared), plan_swap must fail cleanly.
        size_t req[1] = { 0 };
        if (!ggml_backend_sched_prepare_graph(sched, g6.graph, req)) {
            std::fprintf(stderr, "sched_plan_cache: ssd-hooks prepare g6 failed\n");
            ok = false;
        } else if (ggml_backend_sched_plan_swap(sched, plan_a)) {
            std::fprintf(stderr, "sched_plan_cache: swap unexpectedly succeeded while prepared_graph != NULL\n");
            ok = false;
        } else if (!ggml_backend_sched_reserve_prepared(sched, g6.graph) ||
                !ggml_backend_sched_alloc_prepared(sched, g6.graph)) {
            std::fprintf(stderr, "sched_plan_cache: ssd-hooks reserve/alloc_prepared g6 failed\n");
            ok = false;
        }
    }

    auto run_and_check = [&](linear_graph & g, float bias) -> bool {
        std::vector<float> x_data((size_t) k * g.n);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = bias + 0.02f * (float) ((int) (i % 9) - 4);
        }
        ggml_backend_tensor_set(g.x, x_data.data(), 0, x_data.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "sched_plan_cache: ssd-hooks compute failed for n=%d\n", g.n);
            return false;
        }
        std::vector<float> got((size_t) m * g.n);
        ggml_backend_tensor_get(g.y, got.data(), 0, got.size() * sizeof(float));
        const auto want = expected_output(w_data, k, m, x_data, g.n);
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - want[i]) > 1e-4f) {
                std::fprintf(stderr, "sched_plan_cache: ssd-hooks mismatch n=%d idx=%zu got=%g want=%g\n",
                        g.n, i, got[i], want[i]);
                return false;
            }
        }
        return true;
    };

    ok = ok && run_and_check(g6, 0.3f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g2, -0.4f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g6, 0.6f);

    // Growing compute buffers through prepare_graph -> reserve_prepared (ggml_gallocr_alloc_reserved)
    // must bump buffer_epoch and invalidate plan_a.
    if (ok) {
        ggml_backend_sched_reset(sched);
        if (!prepare_and_alloc(g512.graph)) {
            std::fprintf(stderr, "sched_plan_cache: ssd-hooks prepare_and_alloc g512 failed\n");
            ok = false;
        } else if (ggml_backend_sched_plan_swap(sched, plan_a)) {
            std::fprintf(stderr, "sched_plan_cache: swap succeeded after alloc_reserved buffer growth\n");
            ok = false;
        }
    }

    ggml_backend_sched_plan_free(plan_a);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// Exercises mixed-quant MUL_MAT_ID (Q4_K, Q8_0, Q4_K, Q6_K, Q5_K, IQ4_XS) sharing one ids tensor
// on GPU vs CPU across N=1 and grouped N=2,4 with ne00=512 (testing both even and odd Q6_K blocks
// and mmid_cache reuse + invalidation across non-K-quant intervening MUL_MAT_ID ops).
bool test_gpu_mixed_quant_mul_mat_id(ggml_backend_t cpu) {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        return true; // headless CPU CI
    }
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        return true;
    }

    constexpr int32_t ne00 = 512; // 2 QK_K super-blocks -> exercises odd block_q6_K alignment
    constexpr int32_t ne01 = 64;
    constexpr int32_t ne02 = 8;
    constexpr int32_t ne20 = 2;

    const ggml_type types[6] = {
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q8_0,   // non-K-quant intervening MUL_MAT_ID (tests mmid_cache invalidation)
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_IQ4_XS,
    };

    // Prepare shared quantized weights (identical bytes on CPU and GPU).
    std::vector<std::vector<uint8_t>> raw_weights(6);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float) (uint32_t) (rng >> 40) / (float) (1u << 24)) * 2.0f - 1.0f;
    };

    for (int t = 0; t < 6; ++t) {
        const size_t n_elems = (size_t) ne00 * ne01 * ne02;
        std::vector<float> f32(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            f32[i] = 0.2f * next_f();
        }
        const size_t row_bytes = ggml_row_size(types[t], ne00);
        raw_weights[t].resize(row_bytes * (size_t) ne01 * ne02);
        ggml_quantize_chunk(types[t], f32.data(), raw_weights[t].data(), 0, ne01 * ne02, ne00, nullptr);
    }

    auto run_on = [&](ggml_backend_t backend, int32_t ne21,
            const std::vector<float> & x_data, const std::vector<int32_t> & ids_data,
            std::vector<float> & out, bool * skipped) -> bool {
        if (skipped) {
            *skipped = false;
        }
        ggml_init_params wp = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * ws[6];
        for (int t = 0; t < 6; ++t) {
            ws[t] = ggml_new_tensor_3d(wctx, types[t], ne00, ne01, ne02);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) {
            ggml_free(wctx);
            return false;
        }
        for (int t = 0; t < 6; ++t) {
            ggml_backend_tensor_set(ws[t], raw_weights[t].data(), 0, raw_weights[t].size());
        }

        const size_t gmem = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false);
        ggml_init_params gp = { gmem, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne00, 1, ne21);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, ne20, ne21);
        ggml_set_input(x);
        ggml_set_input(ids);

        ggml_tensor * acc = ggml_mul_mat_id(gctx, ws[0], x, ids);
        for (int t = 1; t < 6; ++t) {
            ggml_tensor * cur = ggml_mul_mat_id(gctx, ws[t], x, ids);
            acc = ggml_add(gctx, acc, cur);
        }
        ggml_set_output(acc);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        // Skip cleanly on GPU devices that do not support MUL_MAT_ID (e.g. paravirtualized
        // Metal devices in macOS CI without simdgroup reductions/matrix ops).
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, node)) {
                std::fprintf(stderr,
                        "sched_plan_cache: skipping mixed-quant MUL_MAT_ID on %s (unsupported op %s, src0=%s)\n",
                        ggml_backend_name(backend), ggml_op_name(node->op),
                        node->src[0] ? ggml_type_name(node->src[0]->type) : "none");
                if (skipped) {
                    *skipped = true;
                }
                ggml_free(gctx);
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
                return true;
            }
        }

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        bool ok = ggml_gallocr_alloc_graph(alloc, gf);
        if (ok) {
            ggml_backend_tensor_set(x,   x_data.data(),   0, x_data.size()   * sizeof(float));
            ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            if (ok) {
                out.resize((size_t) ggml_nelements(acc));
                ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            }
        }
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return ok;
    };

    bool ok = true;
    const int32_t batches[3] = { 1, 2, 4 };
    for (int32_t ne21 : batches) {
        std::vector<float> x_data((size_t) ne00 * ne21);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = 0.5f * next_f();
        }
        std::vector<int32_t> ids_data((size_t) ne20 * ne21);
        for (int32_t tok = 0; tok < ne21; ++tok) {
            ids_data[(size_t) tok * ne20 + 0] = (tok * 3) % ne02;
            ids_data[(size_t) tok * ne20 + 1] = (tok * 3 + 5) % ne02;
        }

        std::vector<float> ref;
        std::vector<float> got;
        bool gpu_skipped = false;
        if (!run_on(gpu, ne21, x_data, ids_data, got, &gpu_skipped)) {
            std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID GPU run failed for ne21=%d\n", ne21);
            ok = false;
            break;
        }
        if (gpu_skipped) {
            break;
        }
        if (!run_on(cpu, ne21, x_data, ids_data, ref, nullptr)) {
            std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID CPU run failed for ne21=%d\n", ne21);
            ok = false;
            break;
        }
        // Also compute exact F32 reference from dequantized weights (CPU dot kernels quantize x to Q8_K/Q8_0,
        // while Metal multiplies dequantized weights directly by F32 x).
        std::vector<float> exact((size_t) ne01 * ne20 * ne21, 0.0f);
        for (int t = 0; t < 6; ++t) {
            const auto * traits = ggml_get_type_traits(types[t]);
            const size_t row_bytes = ggml_row_size(types[t], ne00);
            std::vector<float> row_f32((size_t) ne00);
            for (int32_t tok = 0; tok < ne21; ++tok) {
                for (int32_t slot = 0; slot < ne20; ++slot) {
                    const int32_t exp_id = ids_data[(size_t) tok * ne20 + slot];
                    const float * x_row = x_data.data() + (size_t) tok * ne00;
                    for (int32_t r = 0; r < ne01; ++r) {
                        const uint8_t * w_ptr = raw_weights[t].data() +
                            ((size_t) exp_id * ne01 + (size_t) r) * row_bytes;
                        traits->to_float(w_ptr, row_f32.data(), ne00);
                        float dot = 0.0f;
                        for (int32_t c = 0; c < ne00; ++c) {
                            dot += row_f32[c] * x_row[c];
                        }
                        exact[((size_t) tok * ne20 + (size_t) slot) * ne01 + (size_t) r] += dot;
                    }
                }
            }
        }
        float max_diff_exact = 0.0f;
        double err_sq = 0.0, ref_sq = 0.0;
        double exact_err_sq = 0.0, exact_sq = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_diff_exact = std::max(max_diff_exact, std::fabs(exact[i] - got[i]));
            const double d = (double) ref[i] - (double) got[i];
            err_sq += d * d;
            ref_sq += (double) ref[i] * (double) ref[i];
            const double de = (double) exact[i] - (double) got[i];
            exact_err_sq += de * de;
            exact_sq += (double) exact[i] * (double) exact[i];
        }
        const double nmse       = ref_sq   > 0.0 ? err_sq       / ref_sq   : err_sq;
        const double nmse_exact = exact_sq > 0.0 ? exact_err_sq / exact_sq : exact_err_sq;
        const char * bname = ggml_backend_name(gpu);
        const bool is_metal = bname && (std::strncmp(bname, "MTL", 3) == 0 || std::strncmp(bname, "Metal", 5) == 0);
        if ((is_metal && !(max_diff_exact < 1e-4f)) || !(nmse < 1e-3) || !(nmse_exact < 1e-3)) {
            std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID ne21=%d max_diff_exact=%g nmse=%g nmse_exact=%g\n",
                    ne21, max_diff_exact, nmse, nmse_exact);
            ok = false;
            break;
        }
        std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID ne21=%d OK (max_diff_exact=%g, nmse=%g, nmse_exact=%g)\n",
                ne21, max_diff_exact, nmse, nmse_exact);
    }

    ggml_backend_free(gpu);
    return ok;
}

// Verifies the optional ggml_backend_buffer_i::set_usage callback:
// - A buffer whose init_tensor is cleared on GGML_BACKEND_BUFFER_USAGE_COMPUTE becomes stateless
//   for ggml_gallocr_buffers_stateless(), and restores init_tensor when switched to WEIGHTS.
// - A genuinely stateful buffer (init_tensor != NULL, set_usage == NULL) remains non-stateless.
enum ggml_status mock_noop_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}

void mock_buf_free(ggml_backend_buffer_t buffer) {
    std::free(buffer->context);
}

void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

void mock_buf_memset(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset((char *) tensor->data + offset, value, size);
}

void mock_buf_set(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy((char *) tensor->data + offset, data, size);
}

void mock_buf_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, (const char *) tensor->data + offset, size);
}

void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer->context, value, buffer->size);
}

void mock_buf_set_usage_stateless_compute(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    buffer->iface.init_tensor = (usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE)
        ? nullptr
        : mock_noop_init_tensor;
}

const char * mock_buft_stateless_name(ggml_backend_buffer_type_t) { return "mock_stateless_compute"; }
const char * mock_buft_stateful_name(ggml_backend_buffer_type_t) { return "mock_stateful"; }
size_t mock_buft_align(ggml_backend_buffer_type_t) { return 32; }
size_t mock_buft_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) { return ggml_nbytes(t); }
bool mock_buft_is_host(ggml_backend_buffer_type_t) { return true; }

ggml_backend_buffer_t mock_buft_alloc_stateless(ggml_backend_buffer_type_t buft, size_t size) {
    static const ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ mock_buf_free,
        /* .get_base      = */ mock_buf_get_base,
        /* .init_tensor   = */ mock_noop_init_tensor,
        /* .memset_tensor = */ mock_buf_memset,
        /* .set_tensor    = */ mock_buf_set,
        /* .get_tensor    = */ mock_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ mock_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ mock_buf_set_usage_stateless_compute,
    };
    void * mem = std::calloc(1, size > 0 ? size : 1);
    return mem ? ggml_backend_buffer_init(buft, iface, mem, size) : nullptr;
}

ggml_backend_buffer_t mock_buft_alloc_stateful(ggml_backend_buffer_type_t buft, size_t size) {
    static const ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ mock_buf_free,
        /* .get_base      = */ mock_buf_get_base,
        /* .init_tensor   = */ mock_noop_init_tensor,
        /* .memset_tensor = */ mock_buf_memset,
        /* .set_tensor    = */ mock_buf_set,
        /* .get_tensor    = */ mock_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ mock_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    void * mem = std::calloc(1, size > 0 ? size : 1);
    return mem ? ggml_backend_buffer_init(buft, iface, mem, size) : nullptr;
}

bool test_buffer_set_usage_stateless_hook(ggml_backend_t cpu) {
    static ggml_backend_buffer_type stateless_buft = {
        {
            mock_buft_stateless_name,
            mock_buft_alloc_stateless,
            mock_buft_align,
            nullptr,
            mock_buft_alloc_size,
            mock_buft_is_host,
        },
        nullptr,
        nullptr,
    };
    static ggml_backend_buffer_type stateful_buft = {
        {
            mock_buft_stateful_name,
            mock_buft_alloc_stateful,
            mock_buft_align,
            nullptr,
            mock_buft_alloc_size,
            mock_buft_is_host,
        },
        nullptr,
        nullptr,
    };

    // Direct set_usage toggle check.
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(&stateless_buft, 256);
    if (!buf || buf->iface.init_tensor != mock_noop_init_tensor) {
        std::fprintf(stderr, "sched_plan_cache: mock buffer missing initial init_tensor\n");
        if (buf) { ggml_backend_buffer_free(buf); }
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (buf->iface.init_tensor != nullptr) {
        std::fprintf(stderr, "sched_plan_cache: set_usage(COMPUTE) did not clear init_tensor\n");
        ggml_backend_buffer_free(buf);
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (buf->iface.init_tensor != mock_noop_init_tensor) {
        std::fprintf(stderr, "sched_plan_cache: set_usage(WEIGHTS) did not restore init_tensor\n");
        ggml_backend_buffer_free(buf);
        return false;
    }
    ggml_backend_buffer_free(buf);

    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 8, 8);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);

    linear_graph g;
    build_linear_graph(g, w, 4);

    bool ok = true;
    ggml_backend_buffer_type_t buft_ok[1] = { &stateless_buft };
    ggml_gallocr_t ga_ok = ggml_gallocr_new_n(buft_ok, 1);
    if (!ggml_gallocr_reserve_n(ga_ok, g.graph, nullptr, nullptr) || !ggml_gallocr_buffers_stateless(ga_ok)) {
        std::fprintf(stderr, "sched_plan_cache: stateless-on-compute buffer was rejected by gallocr_buffers_stateless\n");
        ok = false;
    }
    ggml_gallocr_free(ga_ok);

    ggml_backend_buffer_type_t buft_st[1] = { &stateful_buft };
    ggml_gallocr_t ga_st = ggml_gallocr_new_n(buft_st, 1);
    if (!ggml_gallocr_reserve_n(ga_st, g.graph, nullptr, nullptr) || ggml_gallocr_buffers_stateless(ga_st)) {
        std::fprintf(stderr, "sched_plan_cache: stateful buffer unexpectedly passed gallocr_buffers_stateless\n");
        ok = false;
    }
    ggml_gallocr_free(ga_st);

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// Verifies scheduler plan detach/swap (gf_cache eligibility) on real GPU compute buffers
// (CUDA, ROCm/HIP, MUSA, Vulkan, Metal) when a GPU device is present.
bool test_gpu_plan_detach_swap(ggml_backend_t cpu) {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        return true; // headless CPU CI
    }
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        return true;
    }

    const char * bname = ggml_backend_name(gpu);
    const bool expect_set_usage_toggle = bname != nullptr && (
        std::strncmp(bname, "CUDA",   4) == 0 ||
        std::strncmp(bname, "ROCm",   4) == 0 ||
        std::strncmp(bname, "HIP",    3) == 0 ||
        std::strncmp(bname, "MUSA",   4) == 0 ||
        std::strncmp(bname, "Vulkan", 6) == 0);
    const bool is_metal = bname != nullptr && (
        std::strncmp(bname, "MTL",   3) == 0 ||
        std::strncmp(bname, "Metal", 5) == 0);
    if (!expect_set_usage_toggle && !is_metal) {
        ggml_backend_free(gpu);
        return true;
    }

    if (expect_set_usage_toggle) {
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(gpu);
        ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(gpu_buft, 1024);
        if (!probe) {
            std::fprintf(stderr, "sched_plan_cache: GPU probe alloc failed on %s\n", bname);
            ggml_backend_free(gpu);
            return false;
        }
        const bool had_init = probe->iface.init_tensor != nullptr;
        ggml_backend_buffer_set_usage(probe, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        const bool cleared_on_compute = probe->iface.init_tensor == nullptr;
        ggml_backend_buffer_set_usage(probe, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const bool restored_on_weights = (probe->iface.init_tensor != nullptr) == had_init;
        ggml_backend_buffer_free(probe);
        if (!cleared_on_compute || !restored_on_weights) {
            std::fprintf(stderr,
                    "sched_plan_cache: %s set_usage hook failed (had_init=%d cleared=%d restored=%d)\n",
                    bname, (int) had_init, (int) cleared_on_compute, (int) restored_on_weights);
            ggml_backend_free(gpu);
            return false;
        }
    }

    constexpr int32_t k = 16;
    constexpr int32_t m = 12;

    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, m);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    if (!wbuf) {
        ggml_free(wctx);
        ggml_backend_free(gpu);
        return false;
    }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> w_data((size_t) k * m);
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = 0.05f * (float) ((int) (i % 13) - 6);
    }
    ggml_backend_tensor_set(w, w_data.data(), 0, w_data.size() * sizeof(float));

    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, false);

    bool ok = true;
    {
        linear_graph reserve_g;
        build_linear_graph(reserve_g, w, 8);
        if (!ggml_backend_sched_reserve(sched, reserve_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: GPU reserve failed on %s\n", bname);
            ok = false;
        }
    }

    linear_graph g2;
    linear_graph g6;
    build_linear_graph(g2, w, 2);
    build_linear_graph(g6, w, 6);

    ggml_backend_sched_plan_t plan_a = nullptr;
    if (ok && !ggml_backend_sched_alloc_graph(sched, g2.graph)) {
        std::fprintf(stderr, "sched_plan_cache: GPU alloc g2 failed on %s\n", bname);
        ok = false;
    }
    if (ok) {
        plan_a = ggml_backend_sched_plan_detach(sched);
        if (!plan_a) {
            std::fprintf(stderr, "sched_plan_cache: GPU plan_detach returned NULL on %s (compute buffer not stateless)\n", bname);
            ok = false;
        }
    }
    if (ok && !ggml_backend_sched_alloc_graph(sched, g6.graph)) {
        std::fprintf(stderr, "sched_plan_cache: GPU alloc g6 failed on %s\n", bname);
        ok = false;
    }

    auto run_and_check = [&](linear_graph & g, float bias) -> bool {
        std::vector<float> x_data((size_t) k * g.n);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = bias + 0.03f * (float) ((int) (i % 11) - 5);
        }
        ggml_backend_tensor_set(g.x, x_data.data(), 0, x_data.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "sched_plan_cache: GPU compute failed on %s for n=%d\n", bname, g.n);
            return false;
        }
        std::vector<float> got((size_t) m * g.n);
        ggml_backend_tensor_get(g.y, got.data(), 0, got.size() * sizeof(float));
        const auto want = expected_output(w_data, k, m, x_data, g.n);
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - want[i]) > 1e-3f) {
                std::fprintf(stderr, "sched_plan_cache: GPU mismatch on %s n=%d idx=%zu got=%g want=%g\n",
                        bname, g.n, i, got[i], want[i]);
                return false;
            }
        }
        return true;
    };

    using begin_phase_fn = void (*)(ggml_backend_t, int);
    using end_phase_fn   = void (*)(ggml_backend_t, int, bool);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
    auto begin_phase = reg ? reinterpret_cast<begin_phase_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_begin_phase")) : nullptr;
    auto end_phase = reg ? reinterpret_cast<end_phase_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_cache_end_phase")) : nullptr;

    if (ok && begin_phase && end_phase) {
        begin_phase(gpu, 2);
    }

    // Exercise warmup, capture, and replay while alternating plans A (n=2) and B (n=6).
    for (int iter = 0; ok && iter < 4; ++iter) {
        const float b = 0.1f * (float) (iter - 1);
        ok = ok && run_and_check(g6, b + 0.25f);
        ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
        ok = ok && run_and_check(g2, b - 0.5f);
        ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    }

    // Exercise cross-phase retention across repeated draft-like g2 steps before verify-like g6.
    if (ok && begin_phase && end_phase) {
        end_phase(gpu, 2, true);
        begin_phase(gpu, 2);
        ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
        ok = ok && run_and_check(g2, 0.2f);
        ok = ok && run_and_check(g2, -0.3f);
        ok = ok && run_and_check(g2, 0.4f);
        ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
        ok = ok && run_and_check(g6, 0.7f);
        end_phase(gpu, 2, false);
    }

    // Buffer growth via larger reserve must invalidate detached plan_a.
    if (ok) {
        linear_graph big_g;
        build_linear_graph(big_g, w, 512);
        if (!ggml_backend_sched_reserve(sched, big_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: GPU large reserve failed on %s\n", bname);
            ok = false;
        } else if (ggml_backend_sched_plan_swap(sched, plan_a)) {
            std::fprintf(stderr, "sched_plan_cache: GPU swap succeeded after buffer reallocation on %s\n", bname);
            ok = false;
        }
    }

    if (plan_a) {
        ggml_backend_sched_plan_free(plan_a);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(gpu);
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool ok = true;
    ok = test_plan_detach_swap_and_epoch(cpu) && ok;
    ok = test_ssd_hooks_prepared_plan_and_alloc_reserved_epoch(cpu) && ok;
    ok = test_buffer_set_usage_stateless_hook(cpu) && ok;
    ok = test_gpu_plan_detach_swap(cpu) && ok;
    ok = test_gpu_mixed_quant_mul_mat_id(cpu) && ok;
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
