// SPDX-License-Identifier: Apache-2.0
// Regression tests for ggml_gallocr TOPK_MOE fusion input-lifetime preservation:
// 1. Multi-row TOPK_MOE router subgraphs (SOFTMAX, SIGMOID, SQRT_SOFTPLUS, DELAYED_SOFTMAX,
//    with/without bias, CLAMP/SCALE_BIAS norm, and trailing SCALE) must not reuse the `logits`
//    (or `bias`) memory range for `ids` or `weights` when `logits` is allocated by gallocr.
// 2. Covers shifted offsets / multi-layer reuse, view-sourced `logits`, and computed `bias`.
// 3. Keeps subgraph outputs consumed outside the router subgraph (mirroring real MoE graphs so
//    GPU backends fuse 100% of layers), verifies exact reserve-size probing, and checks numeric
//    parity against CPU reference on any available GPU backend (Metal, Vulkan, CUDA).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

enum moe_gate_kind {
    GATE_SOFTMAX,
    GATE_SIGMOID,
    GATE_SQRT_SOFTPLUS,
    GATE_DELAYED_SOFTMAX,
};

enum moe_norm_kind {
    NORM_NONE,
    NORM_CLAMP,
    NORM_SCALE_BIAS,
};

struct moe_case {
    const char *  name;
    moe_gate_kind gate;
    moe_norm_kind norm;
    bool          with_bias;
    bool          computed_bias;
    bool          with_scale;
    bool          view_logits;
    int64_t       n_experts;
    int64_t       n_expert_used;
    int64_t       n_rows;
    int           n_layers;
    int64_t       prefix_pad_elems;
};

struct moe_layer_tensors {
    ggml_tensor * logits      = nullptr;
    ggml_tensor * bias        = nullptr;
    ggml_tensor * ids         = nullptr;
    ggml_tensor * weights     = nullptr;
    ggml_tensor * ids_out     = nullptr;
    ggml_tensor * weights_out = nullptr;
};

const ggml_tensor * base_tensor(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    a = base_tensor(a);
    b = base_tensor(b);
    if (!a || !b || !a->buffer || !b->buffer || a->buffer != b->buffer) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

struct built_moe_graph {
    ggml_context *                 ctx      = nullptr;
    ggml_cgraph *                  graph    = nullptr;
    ggml_tensor *                  x_in     = nullptr;
    ggml_tensor *                  id_table = nullptr;
    ggml_tensor *                  w_zero   = nullptr;
    std::vector<ggml_tensor *>     gate_w;
    std::vector<ggml_tensor *>     bias_in;
    std::vector<ggml_tensor *>     pad_in;
    std::vector<moe_layer_tensors> layers;

    ~built_moe_graph() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

void build_moe_graph(const moe_case & cfg, built_moe_graph & out) {
    const int64_t n_embd    = 32;
    const size_t  n_tensors = (size_t) (cfg.n_layers * 36 + 32);
    const size_t  mem_size  = ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(n_tensors * 2, false);
    ggml_init_params params { mem_size, nullptr, true };
    out.ctx   = ggml_init(params);
    out.graph = ggml_new_graph_custom(out.ctx, (int) (n_tensors * 2), false);

    out.x_in = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, cfg.n_rows);
    ggml_set_name(out.x_in, "x_in");
    ggml_set_input(out.x_in);

    // Lookup table [1, n_experts, n_rows] holding 0..n_experts-1 per row so GET_ROWS(id_table, selected_experts)
    // captures exact integer IDs outside the TOPK_MOE subgraph without marking internal nodes OUTPUT.
    out.id_table = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, 1, cfg.n_experts, cfg.n_rows);
    ggml_set_name(out.id_table, "id_table");
    ggml_set_input(out.id_table);

    out.w_zero = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, 1, cfg.n_expert_used, cfg.n_rows);
    ggml_set_name(out.w_zero, "w_zero");
    ggml_set_input(out.w_zero);

    ggml_tensor * cur = out.x_in;

    for (int il = 0; il < cfg.n_layers; ++il) {
        if (cfg.prefix_pad_elems > 0) {
            // Optional dummy scratch ops of varying sizes to shift gallocr free blocks.
            const int64_t pad_cols = cfg.prefix_pad_elems + il * 17;
            ggml_tensor * p = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, pad_cols);
            ggml_set_input(p);
            out.pad_in.push_back(p);
            ggml_tensor * p_s = ggml_scale(out.ctx, p, 1.0f);
            ggml_build_forward_expand(out.graph, p_s);
        }

        ggml_tensor * w = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, cfg.n_experts);
        ggml_set_input(w);
        out.gate_w.push_back(w);

        // Produce logits inside the graph (gallocr-owned), matching real LLM router graphs.
        ggml_tensor * logits = nullptr;
        if (cfg.view_logits) {
            // Contiguous 2D row-slice of a larger computed buffer: non-inplace for probs,
            // yet still eligible for TOPK_MOE fusion on GPU backends.
            ggml_tensor * big_x = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, cfg.n_rows + 4);
            ggml_set_input(big_x);
            out.pad_in.push_back(big_x);
            ggml_tensor * raw_logits = ggml_mul_mat(out.ctx, w, big_x); // [n_experts, n_rows + 4]
            ggml_prec_set_acc(raw_logits, GGML_PREC_F32);
            logits = ggml_view_2d(out.ctx, raw_logits, cfg.n_experts, cfg.n_rows, raw_logits->nb[1], 0);
        } else {
            logits = ggml_mul_mat(out.ctx, w, cur); // [n_experts, n_rows]
            ggml_prec_set_acc(logits, GGML_PREC_F32);
        }

        ggml_tensor * bias = nullptr;
        if (cfg.with_bias) {
            ggml_tensor * b = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, cfg.n_experts);
            ggml_set_input(b);
            out.bias_in.push_back(b);
            bias = cfg.computed_bias ? ggml_scale(out.ctx, b, 1.0f) : b;
        }

        ggml_tensor * probs = nullptr;
        switch (cfg.gate) {
            case GATE_SOFTMAX:
                probs = ggml_soft_max(out.ctx, logits);
                break;
            case GATE_SIGMOID:
                probs = ggml_sigmoid(out.ctx, logits);
                break;
            case GATE_SQRT_SOFTPLUS:
                probs = ggml_sqrt(out.ctx, ggml_softplus(out.ctx, logits));
                break;
            case GATE_DELAYED_SOFTMAX:
                probs = logits;
                break;
        }

        ggml_tensor * selection_probs = probs;
        if (bias != nullptr) {
            selection_probs = ggml_add(out.ctx, probs, bias);
        }

        ggml_tensor * selected_experts = ggml_argsort_top_k(out.ctx, selection_probs, cfg.n_expert_used);
        ggml_tensor * probs_3d         = ggml_reshape_3d(out.ctx, probs, 1, cfg.n_experts, cfg.n_rows);
        ggml_tensor * weights          = ggml_get_rows(out.ctx, probs_3d, selected_experts);

        if (cfg.gate == GATE_DELAYED_SOFTMAX) {
            weights = ggml_reshape_2d(out.ctx, weights, cfg.n_expert_used, cfg.n_rows);
            weights = ggml_soft_max(out.ctx, weights);
            weights = ggml_reshape_3d(out.ctx, weights, 1, cfg.n_expert_used, cfg.n_rows);
        }

        if (cfg.norm != NORM_NONE) {
            weights = ggml_reshape_2d(out.ctx, weights, cfg.n_expert_used, cfg.n_rows);
            ggml_tensor * w_sum = ggml_sum_rows(out.ctx, weights);
            if (cfg.norm == NORM_CLAMP) {
                w_sum = ggml_clamp(out.ctx, w_sum, 6.103515625e-5f, std::numeric_limits<float>::infinity());
            } else {
                w_sum = ggml_scale_bias(out.ctx, w_sum, 1.0f, 1e-20f);
            }
            weights = ggml_div(out.ctx, weights, w_sum);
            weights = ggml_reshape_3d(out.ctx, weights, 1, cfg.n_expert_used, cfg.n_rows);
        }

        if (cfg.with_scale) {
            weights = ggml_scale(out.ctx, weights, 2.5f);
        }

        // Consume both router outputs outside the TOPK_MOE subgraph (like MUL_MAT_ID + weighted sum
        // in build_moe_ffn), keeping internal nodes free of OUTPUT flags so backends can fuse them.
        // Build weights first so the TOPK_MOE nodes remain strictly contiguous in graph order.
        ggml_tensor * weights_out = ggml_add(out.ctx, weights, out.w_zero);
        ggml_set_output(weights_out);
        ggml_build_forward_expand(out.graph, weights_out);

        ggml_tensor * ids_out = ggml_get_rows(out.ctx, out.id_table, selected_experts);
        ggml_set_output(ids_out);
        ggml_build_forward_expand(out.graph, ids_out);

        moe_layer_tensors lt;
        lt.logits      = logits;
        lt.bias        = bias;
        lt.ids         = selected_experts;
        lt.weights     = weights;
        lt.ids_out     = ids_out;
        lt.weights_out = weights_out;
        out.layers.push_back(lt);

        // Chain cur slightly so layers remain ordered in the graph without FP16 rounding drift.
        cur = ggml_scale(out.ctx, cur, 1.0f);
        ggml_build_forward_expand(out.graph, cur);
    }
}

void fill_inputs(const built_moe_graph & g, const moe_case & cfg) {
    // Use exact dyadic (FP16- and FP32-exact) values so GPU matmuls (including FP16 coopmat
    // paths) compute bit-exact logits matching the CPU reference with tie-free top-k margins:
    // column 0 gives each expert a unique fractional part perm[e]/512 in [0, 1), while columns
    // 1..2 add row-varying integer offsets in {-2, -1, 0, +1} so total logits stay in [-2, +2)
    // (where FP16 ULP <= 1/1024) and distinct experts never collide in any row.
    auto fill_x = [](ggml_tensor * t) {
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        std::vector<float> buf((size_t) (ne0 * ne1), 0.0f);
        for (int64_t r = 0; r < ne1; ++r) {
            buf[(size_t) (r * ne0 + 0)] = 1.0f;
            buf[(size_t) (r * ne0 + 1)] = (r % 2 == 0) ? 1.0f : -1.0f;
            buf[(size_t) (r * ne0 + 2)] = ((r / 2) % 2 == 0) ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
    };

    auto fill_w = [](ggml_tensor * t, uint32_t seed) {
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        std::vector<float> buf((size_t) (ne0 * ne1), 0.0f);
        std::vector<int> perm((size_t) ne1);
        for (int64_t e = 0; e < ne1; ++e) {
            perm[(size_t) e] = (int) e;
        }
        uint32_t s = seed;
        for (int64_t e = ne1 - 1; e > 0; --e) {
            s = s * 1664525u + 1013904223u;
            std::swap(perm[(size_t) e], perm[(size_t) (s % (uint32_t) (e + 1))]);
        }
        for (int64_t e = 0; e < ne1; ++e) {
            buf[(size_t) (e * ne0 + 0)] = (float) perm[(size_t) e] * (1.0f / 512.0f);
            s = s * 1664525u + 1013904223u;
            buf[(size_t) (e * ne0 + 1)] = ((s >> 31) & 1u) ? 1.0f : 0.0f;
            s = s * 1664525u + 1013904223u;
            buf[(size_t) (e * ne0 + 2)] = ((s >> 31) & 1u) ? -1.0f : 0.0f;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(float));
    };

    auto fill_bias = [](ggml_tensor * t, uint32_t seed) {
        const size_t n = ggml_nelements(t);
        std::vector<float> buf(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            // Small exact bias with unique per-expert nudge so biased scores stay distinct.
            buf[i] = (float) ((int) ((s >> 29) & 3u) - 1) * 0.125f + (float) (i % 16) * (1.0f / 1024.0f);
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
    };

    fill_x(g.x_in);

    std::vector<float> id_tbl((size_t) (cfg.n_experts * cfg.n_rows));
    for (int64_t r = 0; r < cfg.n_rows; ++r) {
        for (int64_t e = 0; e < cfg.n_experts; ++e) {
            id_tbl[(size_t) (r * cfg.n_experts + e)] = (float) e;
        }
    }
    ggml_backend_tensor_set(g.id_table, id_tbl.data(), 0, id_tbl.size() * sizeof(float));

    std::vector<float> zeros(ggml_nelements(g.w_zero), 0.0f);
    ggml_backend_tensor_set(g.w_zero, zeros.data(), 0, zeros.size() * sizeof(float));

    for (size_t i = 0; i < g.gate_w.size(); ++i) {
        fill_w(g.gate_w[i], 0x9e3779b9u + (uint32_t) i * 7919u);
    }
    for (size_t i = 0; i < g.bias_in.size(); ++i) {
        fill_bias(g.bias_in[i], 0x517cc1b7u + (uint32_t) i * 3571u);
    }
    for (size_t i = 0; i < g.pad_in.size(); ++i) {
        if (g.pad_in[i]->ne[1] > 1) {
            fill_x(g.pad_in[i]);
        } else {
            fill_bias(g.pad_in[i], 0x243f6a88u + (uint32_t) i * 1009u);
        }
    }
}

struct layer_output {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
};

std::vector<layer_output> read_outputs(const built_moe_graph & g, const moe_case & cfg) {
    std::vector<layer_output> res(g.layers.size());
    const size_t n = (size_t) (cfg.n_expert_used * cfg.n_rows);
    std::vector<float> ids_f32(n);
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto & lt = g.layers[il];
        ggml_backend_tensor_get(lt.ids_out, ids_f32.data(), 0, n * sizeof(float));
        res[il].ids.resize(n);
        for (size_t i = 0; i < n; ++i) {
            res[il].ids[i] = (int32_t) std::lrint(ids_f32[i]);
        }

        res[il].weights.resize(n);
        ggml_backend_tensor_get(lt.weights_out, res[il].weights.data(), 0, n * sizeof(float));
    }
    return res;
}

bool backend_supports_graph(
        ggml_backend_t backend,
        ggml_cgraph * gf,
        const char ** first_unsupported_op = nullptr) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_NONE ||
            node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (!ggml_backend_supports_op(backend, node)) {
            if (first_unsupported_op) {
                *first_unsupported_op = ggml_op_name(node->op);
            }
            return false;
        }
    }
    return true;
}

bool run_case_on_backend(
        const moe_case & cfg,
        ggml_backend_t backend,
        const char * backend_label,
        std::vector<layer_output> * out_values,
        const std::vector<layer_output> * ref_values,
        bool * compute_skipped = nullptr) {
    if (compute_skipped) {
        *compute_skipped = false;
    }
    built_moe_graph g;
    build_moe_graph(cfg, g);

    // Run backend graph_optimize first (matching ggml_backend_sched order).
    if (backend->iface.graph_optimize) {
        backend->iface.graph_optimize(backend, g.graph);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);

    // Verify reserve_n_size matches actual held buffer size.
    size_t probed_size = 0;
    ggml_gallocr_reserve_n_size(galloc, g.graph, nullptr, nullptr, &probed_size);
    if (!ggml_gallocr_reserve(galloc, g.graph)) {
        std::fprintf(stderr, "FAIL [%s/%s]: ggml_gallocr_reserve failed\n", backend_label, cfg.name);
        ggml_gallocr_free(galloc);
        return false;
    }
    const size_t actual_size = ggml_gallocr_get_buffer_size(galloc, 0);
    if (probed_size != actual_size) {
        std::fprintf(stderr, "FAIL [%s/%s]: probed size %zu != actual size %zu\n",
            backend_label, cfg.name, probed_size, actual_size);
        ggml_gallocr_free(galloc);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc, g.graph)) {
        std::fprintf(stderr, "FAIL [%s/%s]: ggml_gallocr_alloc_graph failed\n", backend_label, cfg.name);
        ggml_gallocr_free(galloc);
        return false;
    }

    // Check non-overlap invariant for every multi-row TOPK_MOE layer.
    bool ok = true;
    if (cfg.n_rows > 1) {
        for (size_t il = 0; il < g.layers.size(); ++il) {
            const auto & lt = g.layers[il];
            if (tensors_overlap(lt.weights, lt.logits)) {
                std::fprintf(stderr, "FAIL [%s/%s] layer %zu: weights (%p) overlaps logits (%p)\n",
                    backend_label, cfg.name, il, base_tensor(lt.weights)->data, base_tensor(lt.logits)->data);
                ok = false;
            }
            if (tensors_overlap(lt.ids, lt.logits)) {
                std::fprintf(stderr, "FAIL [%s/%s] layer %zu: ids (%p) overlaps logits (%p)\n",
                    backend_label, cfg.name, il, base_tensor(lt.ids)->data, base_tensor(lt.logits)->data);
                ok = false;
            }
            if (lt.bias && tensors_overlap(lt.weights, lt.bias)) {
                std::fprintf(stderr, "FAIL [%s/%s] layer %zu: weights overlaps bias\n", backend_label, cfg.name, il);
                ok = false;
            }
            if (lt.bias && tensors_overlap(lt.ids, lt.bias)) {
                std::fprintf(stderr, "FAIL [%s/%s] layer %zu: ids overlaps bias\n", backend_label, cfg.name, il);
                ok = false;
            }
            if (tensors_overlap(lt.ids, lt.weights)) {
                std::fprintf(stderr, "FAIL [%s/%s] layer %zu: ids overlaps weights\n", backend_label, cfg.name, il);
                ok = false;
            }
        }
    }

    const char * unsupported_op = nullptr;
    if (!backend_supports_graph(backend, g.graph, &unsupported_op)) {
        if (out_values) {
            std::fprintf(stderr, "FAIL [%s/%s]: reference backend does not support op '%s'\n",
                backend_label, cfg.name, unsupported_op ? unsupported_op : "unknown");
            ggml_gallocr_free(galloc);
            return false;
        }
        if (compute_skipped) {
            *compute_skipped = true;
        }
        ggml_gallocr_free(galloc);
        return ok;
    }

    fill_inputs(g, cfg);
    const ggml_status st = ggml_backend_graph_compute(backend, g.graph);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s/%s]: graph_compute failed (%d)\n", backend_label, cfg.name, (int) st);
        ggml_gallocr_free(galloc);
        return false;
    }
    ggml_backend_synchronize(backend);

    auto vals = read_outputs(g, cfg);
    if (ref_values) {
        float max_w_diff    = 0.0f;
        int   id_mismatches = 0;
        for (size_t il = 0; il < vals.size(); ++il) {
            const auto & got = vals[il];
            const auto & ref = (*ref_values)[il];
            for (int64_t r = 0; r < cfg.n_rows; ++r) {
                for (int64_t k = 0; k < cfg.n_expert_used; ++k) {
                    const size_t idx = (size_t) (r * cfg.n_expert_used + k);
                    if (got.ids[idx] != ref.ids[idx]) {
                        id_mismatches++;
                    }
                    const float diff = std::fabs(got.weights[idx] - ref.weights[idx]);
                    if (std::isnan(diff) || diff > max_w_diff) {
                        max_w_diff = std::isnan(diff) ? 999.0f : diff;
                    }
                }
            }
        }
        if (id_mismatches > 0 || max_w_diff > 1e-4f) {
            std::fprintf(stderr, "FAIL [%s/%s]: numeric mismatch vs CPU ref (id_mismatches=%d, max_w_diff=%g)\n",
                backend_label, cfg.name, id_mismatches, max_w_diff);
            ok = false;
        }
    }
    if (out_values) {
        *out_values = std::move(vals);
    }

    ggml_gallocr_free(galloc);
    return ok;
}

bool run_sched_case(
        const moe_case & cfg,
        ggml_backend_t primary,
        ggml_backend_t cpu,
        const char * label,
        const std::vector<layer_output> & ref_values,
        bool * compute_skipped = nullptr) {
    if (compute_skipped) {
        *compute_skipped = false;
    }
    built_moe_graph g;
    build_moe_graph(cfg, g);

    ggml_backend_t backends[2] = { primary, cpu };
    const int n_backends = (primary == cpu) ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, 4096, false, true);

    if (!ggml_backend_sched_reserve(sched, g.graph)) {
        std::fprintf(stderr, "FAIL [sched/%s/%s]: sched_reserve failed\n", label, cfg.name);
        ggml_backend_sched_free(sched);
        return false;
    }
    if (!ggml_backend_sched_alloc_graph(sched, g.graph)) {
        std::fprintf(stderr, "FAIL [sched/%s/%s]: sched_alloc_graph failed\n", label, cfg.name);
        ggml_backend_sched_free(sched);
        return false;
    }

    bool ok = true;
    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto & lt = g.layers[il];
        if (tensors_overlap(lt.weights, lt.logits) ||
            tensors_overlap(lt.ids, lt.logits) ||
            (lt.bias && (tensors_overlap(lt.weights, lt.bias) || tensors_overlap(lt.ids, lt.bias))) ||
            tensors_overlap(lt.ids, lt.weights)) {
            std::fprintf(stderr, "FAIL [sched/%s/%s] layer %zu: hazardous overlap detected\n", label, cfg.name, il);
            ok = false;
        }
    }

    if (primary != cpu && !backend_supports_graph(primary, g.graph)) {
        if (compute_skipped) {
            *compute_skipped = true;
        }
        ggml_backend_sched_free(sched);
        return ok;
    }

    fill_inputs(g, cfg);
    const ggml_status st = ggml_backend_sched_graph_compute(sched, g.graph);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [sched/%s/%s]: sched_graph_compute failed (%d)\n", label, cfg.name, (int) st);
        ggml_backend_sched_free(sched);
        return false;
    }

    auto vals = read_outputs(g, cfg);
    float max_w_diff    = 0.0f;
    int   id_mismatches = 0;
    for (size_t il = 0; il < vals.size(); ++il) {
        const auto & got = vals[il];
        const auto & ref = ref_values[il];
        for (size_t idx = 0; idx < got.ids.size(); ++idx) {
            if (got.ids[idx] != ref.ids[idx]) {
                id_mismatches++;
            }
            const float diff = std::fabs(got.weights[idx] - ref.weights[idx]);
            if (std::isnan(diff) || diff > max_w_diff) {
                max_w_diff = std::isnan(diff) ? 999.0f : diff;
            }
        }
    }
    if (id_mismatches > 0 || max_w_diff > 1e-4f) {
        std::fprintf(stderr, "FAIL [sched/%s/%s]: numeric mismatch (id_mismatches=%d, max_w_diff=%g)\n",
            label, cfg.name, id_mismatches, max_w_diff);
        ok = false;
    }

    ggml_backend_sched_free(sched);
    return ok;
}

} // namespace

int main() {
    const std::vector<moe_case> cases = {
        // Qwen3.8 / Qwen3.6 pattern: SOFTMAX + CLAMP norm across prefill/MTP/decode row counts & shifted pads
        { "softmax_clamp_r4_8L",          GATE_SOFTMAX,         NORM_CLAMP,      false, false, false, false, 512, 10,   4, 8,    0 },
        { "softmax_clamp_r29_8L_pad",     GATE_SOFTMAX,         NORM_CLAMP,      false, false, false, false, 512, 10,  29, 8,  113 },
        { "softmax_clamp_r512_6L",        GATE_SOFTMAX,         NORM_CLAMP,      false, false, false, false, 512, 10, 512, 6,  257 },
        { "softmax_clamp_r1_decode",      GATE_SOFTMAX,         NORM_CLAMP,      false, false, false, false, 512, 10,   1, 4,    0 },

        // DeepSeek-V3 pattern: SIGMOID + bias + CLAMP norm + SCALE
        { "sigmoid_bias_clamp_scale_r64", GATE_SIGMOID,         NORM_CLAMP,      true,  false, true,  false, 256,  8,  64, 6,   64 },

        // DeepSeek-V4.1 pattern: SQRT_SOFTPLUS + bias + SCALE_BIAS norm + SCALE
        { "softplus_bias_sb_scale_r64",   GATE_SQRT_SOFTPLUS,   NORM_SCALE_BIAS, true,  false, true,  false, 384,  6,  64, 6,  192 },
        { "softplus_bias_sb_scale_r512",  GATE_SQRT_SOFTPLUS,   NORM_SCALE_BIAS, true,  false, true,  false, 384,  6, 512, 4,    0 },

        // Delayed softmax (gpt-oss / Qwen3-Next): without and with bias
        { "delayed_softmax_r32",          GATE_DELAYED_SOFTMAX, NORM_NONE,       false, false, false, false, 128,  4,  32, 6,   32 },
        { "delayed_softmax_bias_r32",     GATE_DELAYED_SOFTMAX, NORM_NONE,       true,  false, true,  false, 128,  4,  32, 4,   48 },

        // No-norm with trailing SCALE
        { "softmax_scale_only_r32",       GATE_SOFTMAX,         NORM_NONE,       false, false, true,  false, 128,  8,  32, 6,   16 },

        // View-sourced logits (probs cannot run in-place -> tests ids-vs-logits aliasing hazard)
        { "view_logits_softmax_r32",      GATE_SOFTMAX,         NORM_CLAMP,      false, false, false, true,  128,  8,  32, 4,   24 },

        // Computed bias (gallocr-owned -> tests bias-vs-ids/weights aliasing hazard)
        { "computed_bias_sigmoid_r32",    GATE_SIGMOID,         NORM_CLAMP,      true,  true,  true,  false, 128,  8,  32, 4,   24 },
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool ok = true;

    std::vector<std::vector<layer_output>> cpu_refs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        const bool pass = run_case_on_backend(cases[i], cpu, "CPU", &cpu_refs[i], nullptr);
        std::printf("  [CPU] %-32s %s\n", cases[i].name, pass ? "OK" : "FAIL");
        ok = ok && pass;
    }
    {
        // Verify the ggml_backend_sched path on CPU as well.
        const bool pass0 = run_sched_case(cases[0], cpu, cpu, "CPU", cpu_refs[0]);
        const bool pass5 = run_sched_case(cases[5], cpu, cpu, "CPU", cpu_refs[5]);
        std::printf("  [CPU/sched] %-26s %s\n", cases[0].name, pass0 ? "OK" : "FAIL");
        std::printf("  [CPU/sched] %-26s %s\n", cases[5].name, pass5 ? "OK" : "FAIL");
        ok = ok && pass0 && pass5;
    }

    ggml_backend_load_all();
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) {
            continue;
        }
        const char * dev_name = ggml_backend_dev_name(dev);
        std::printf("testing real GPU backend: %s\n", dev_name);
        for (size_t i = 0; i < cases.size(); ++i) {
            bool skipped = false;
            const bool pass = run_case_on_backend(cases[i], gpu, dev_name, nullptr, &cpu_refs[i], &skipped);
            std::printf("  [%s] %-32s %s\n", dev_name, cases[i].name,
                !pass ? "FAIL" : (skipped ? "OK (alloc-only; unsupported op)" : "OK"));
            ok = ok && pass;
        }
        for (size_t idx : { (size_t) 0, (size_t) 1, (size_t) 5, (size_t) 7 }) {
            bool skipped = false;
            const bool pass = run_sched_case(cases[idx], gpu, cpu, dev_name, cpu_refs[idx], &skipped);
            std::printf("  [%s/sched] %-26s %s\n", dev_name, cases[idx].name,
                !pass ? "FAIL" : (skipped ? "OK (alloc-only; unsupported op)" : "OK"));
            ok = ok && pass;
        }
        ggml_backend_free(gpu);
    }

    ggml_backend_free(cpu);
    std::printf("gallocr_topk_moe_fusion: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
