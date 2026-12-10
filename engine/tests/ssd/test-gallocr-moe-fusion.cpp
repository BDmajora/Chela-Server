// SPDX-License-Identifier: Apache-2.0
// Regression tests for MoE routed-expert Fusion A (MUL_MAT_ID+GLU) and Fusion B
// (MUL_MAT_ID+reduce / MUL_MAT_ID+MUL) gallocr lifetime preservation and parity:
// 1. Verifies gallocr never aliases {x, ids, w_gate, w_up} with glu, or
//    {act, ids, probs, w_down} with weighted/moe_out across multi-layer graphs.
// 2. Covers separate (gate, up), reversed (up, gate), merged gate_up + 2x VIEW
//    (normal and swapped), with/without shared expert, weight_before_ffn, views-first
//    and interleaved DFS reductions, all 7 GLU ops, k in {2,4,8,10}, n_tokens in {1..4},
//    and all 10 weight types (F32, F16, BF16, Q4_0, Q8_0, MXFP4, Q4_K, Q5_K, Q6_K, IQ4_XS).
// 3. Verifies dropped-route (-1 sentinel) safety and warmup (n_views != down->ne[1]) fallback.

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
#include <vector>

namespace {

enum gate_up_layout {
    LAYOUT_SEP_GATE_UP,
    LAYOUT_SEP_UP_GATE,
    LAYOUT_MERGED_VIEWS,
    LAYOUT_MERGED_VIEWS_SWAPPED,
};

enum drop_mode {
    DROP_NONE,
    DROP_SOME,
    DROP_ALL_ONE_TOKEN,
};

struct moe_fusion_case {
    const char *   name;
    ggml_type      wtype;
    gate_up_layout layout;
    ggml_glu_op    glu_op;
    bool           with_shared;
    bool           weight_before_ffn;
    bool           interleaved_adds;
    drop_mode      drop;
    int64_t        n_embd;
    int64_t        n_ff;
    int64_t        n_experts;
    int64_t        k;              // down->ne[1] (n_expert_used in graph)
    int64_t        n_views;        // 0 => same as k; non-zero != k => warmup fallback test
    int64_t        n_tokens;
    int            n_layers;
    int64_t        prefix_pad;
};

struct layer_tensors {
    ggml_tensor * w_gate   = nullptr;
    ggml_tensor * w_up     = nullptr;
    ggml_tensor * w_down   = nullptr;
    ggml_tensor * x        = nullptr;
    ggml_tensor * ids      = nullptr;
    ggml_tensor * glu      = nullptr;
    ggml_tensor * probs    = nullptr;
    ggml_tensor * weighted = nullptr;
    ggml_tensor * moe_out  = nullptr;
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

ggml_tensor * make_glu(ggml_context * ctx, ggml_tensor * g, ggml_tensor * u, ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_REGLU:
            return ggml_reglu_split(ctx, g, u);
        case GGML_GLU_OP_GEGLU:
            return ggml_geglu_split(ctx, g, u);
        case GGML_GLU_OP_SWIGLU:
            return ggml_swiglu_split(ctx, g, u);
        case GGML_GLU_OP_SWIGLU_OAI:
            return ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
        case GGML_GLU_OP_GEGLU_ERF:
            return ggml_geglu_erf_split(ctx, g, u);
        case GGML_GLU_OP_GEGLU_QUICK:
            return ggml_geglu_quick_split(ctx, g, u);
        case GGML_GLU_OP_SWIGLU_CLAMP:
            return ggml_swiglu_clamp(ctx, g, u, 7.0f);
        default:
            GGML_ABORT("unsupported glu_op");
    }
}

struct built_graph {
    ggml_context *             ctx      = nullptr;
    ggml_cgraph *              graph    = nullptr;
    ggml_tensor *              x_in     = nullptr;
    ggml_tensor *              out      = nullptr;
    std::vector<ggml_tensor *> weights_q;
    std::vector<ggml_tensor *> ids_in;
    std::vector<ggml_tensor *> probs_in;
    std::vector<ggml_tensor *> pad_in;
    std::vector<layer_tensors> layers;

    ~built_graph() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

void build_graph(const moe_fusion_case & cfg, built_graph & out) {
    const int64_t n_views   = cfg.n_views > 0 ? cfg.n_views : cfg.k;
    const size_t  n_tensors = (size_t) (cfg.n_layers * (64 + 4 * n_views) + 64);
    const size_t  mem_size  = ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(n_tensors * 2, false);
    ggml_init_params params { mem_size, nullptr, true };
    out.ctx   = ggml_init(params);
    out.graph = ggml_new_graph_custom(out.ctx, (int) (n_tensors * 2), false);

    out.x_in = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, cfg.n_embd, cfg.n_tokens);
    ggml_set_name(out.x_in, "x_in");
    ggml_set_input(out.x_in);

    ggml_tensor * cur = out.x_in;

    for (int il = 0; il < cfg.n_layers; ++il) {
        if (cfg.prefix_pad > 0) {
            ggml_tensor * p = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, cfg.prefix_pad + il * 23);
            ggml_set_input(p);
            out.pad_in.push_back(p);
            ggml_tensor * ps = ggml_scale(out.ctx, p, 1.0f);
            ggml_build_forward_expand(out.graph, ps);
        }

        // Produce gallocr-owned x, ids, probs per layer to genuinely test gallocr lifetime pinning.
        ggml_tensor * x_layer = ggml_scale(out.ctx, cur, 1.0f);
        ggml_build_forward_expand(out.graph, x_layer);

        ggml_tensor * ids_raw = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, cfg.k, cfg.n_tokens);
        ggml_set_input(ids_raw);
        out.ids_in.push_back(ids_raw);
        ggml_tensor * ids = ggml_cont(out.ctx, ids_raw);
        ggml_build_forward_expand(out.graph, ids);

        ggml_tensor * probs_raw = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, 1, cfg.k, cfg.n_tokens);
        ggml_set_input(probs_raw);
        out.probs_in.push_back(probs_raw);
        ggml_tensor * probs = ggml_scale(out.ctx, probs_raw, 1.0f);
        ggml_build_forward_expand(out.graph, probs);

        ggml_tensor * ffn_in = ggml_reshape_3d(out.ctx, x_layer, cfg.n_embd, 1, cfg.n_tokens);
        if (cfg.weight_before_ffn) {
            ggml_tensor * rep = ggml_repeat_4d(out.ctx, ffn_in, cfg.n_embd, cfg.k, cfg.n_tokens, 1);
            ffn_in = ggml_mul(out.ctx, rep, probs);
        }

        ggml_tensor * w_gate = nullptr;
        ggml_tensor * w_up   = nullptr;
        ggml_tensor * glu    = nullptr;

        if (cfg.layout == LAYOUT_MERGED_VIEWS || cfg.layout == LAYOUT_MERGED_VIEWS_SWAPPED) {
            w_gate = ggml_new_tensor_3d(out.ctx, cfg.wtype, cfg.n_embd, cfg.n_ff * 2, cfg.n_experts);
            ggml_set_input(w_gate);
            out.weights_q.push_back(w_gate);
            w_up = w_gate;

            ggml_tensor * gate_up = ggml_mul_mat_id(out.ctx, w_gate, ffn_in, ids);
            ggml_tensor * v0 = ggml_view_3d(out.ctx, gate_up, cfg.n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], 0);
            ggml_tensor * v1 = ggml_view_3d(out.ctx, gate_up, cfg.n_ff, gate_up->ne[1], gate_up->ne[2],
                gate_up->nb[1], gate_up->nb[2], (size_t) cfg.n_ff * gate_up->nb[0]);
            if (cfg.layout == LAYOUT_MERGED_VIEWS_SWAPPED) {
                glu = make_glu(out.ctx, v1, v0, cfg.glu_op);
            } else {
                glu = make_glu(out.ctx, v0, v1, cfg.glu_op);
            }
        } else {
            w_gate = ggml_new_tensor_3d(out.ctx, cfg.wtype, cfg.n_embd, cfg.n_ff, cfg.n_experts);
            w_up   = ggml_new_tensor_3d(out.ctx, cfg.wtype, cfg.n_embd, cfg.n_ff, cfg.n_experts);
            ggml_set_input(w_gate);
            ggml_set_input(w_up);
            out.weights_q.push_back(w_gate);
            out.weights_q.push_back(w_up);

            if (cfg.layout == LAYOUT_SEP_UP_GATE) {
                ggml_tensor * up = ggml_mul_mat_id(out.ctx, w_up, ffn_in, ids);
                ggml_build_forward_expand(out.graph, up);
                ggml_tensor * gate = ggml_mul_mat_id(out.ctx, w_gate, ffn_in, ids);
                glu = make_glu(out.ctx, gate, up, cfg.glu_op);
            } else {
                ggml_tensor * gate = ggml_mul_mat_id(out.ctx, w_gate, ffn_in, ids);
                ggml_tensor * up   = ggml_mul_mat_id(out.ctx, w_up,   ffn_in, ids);
                glu = make_glu(out.ctx, gate, up, cfg.glu_op);
            }
        }

        ggml_tensor * w_down = ggml_new_tensor_3d(out.ctx, cfg.wtype, cfg.n_ff, cfg.n_embd, cfg.n_experts);
        ggml_set_input(w_down);
        out.weights_q.push_back(w_down);

        ggml_tensor * down = ggml_mul_mat_id(out.ctx, w_down, glu, ids);
        ggml_tensor * experts = down;
        ggml_tensor * weighted = nullptr;
        if (!cfg.weight_before_ffn) {
            experts  = ggml_mul(out.ctx, down, probs);
            weighted = experts;
        }

        std::vector<ggml_tensor *> views((size_t) n_views, nullptr);
        if (!cfg.interleaved_adds) {
            ggml_build_forward_expand(out.graph, experts);
            for (int64_t i = 0; i < n_views; ++i) {
                views[(size_t) i] = ggml_view_2d(out.ctx, experts, cfg.n_embd, cfg.n_tokens,
                    experts->nb[2], (size_t) i * experts->nb[1]);
                ggml_build_forward_expand(out.graph, views[(size_t) i]);
            }
        } else {
            for (int64_t i = 0; i < n_views; ++i) {
                views[(size_t) i] = ggml_view_2d(out.ctx, experts, cfg.n_embd, cfg.n_tokens,
                    experts->nb[2], (size_t) i * experts->nb[1]);
            }
        }

        ggml_tensor * moe_out = views[0];
        for (int64_t i = 1; i < n_views; ++i) {
            moe_out = ggml_add(out.ctx, moe_out, views[(size_t) i]);
            if (!cfg.interleaved_adds) {
                ggml_build_forward_expand(out.graph, moe_out);
            }
        }
        if (cfg.interleaved_adds) {
            ggml_build_forward_expand(out.graph, moe_out);
        }

        ggml_tensor * layer_out = moe_out;
        if (cfg.with_shared) {
            ggml_tensor * ws_g = ggml_new_tensor_2d(out.ctx, cfg.wtype, cfg.n_embd, cfg.n_ff);
            ggml_tensor * ws_u = ggml_new_tensor_2d(out.ctx, cfg.wtype, cfg.n_embd, cfg.n_ff);
            ggml_tensor * ws_d = ggml_new_tensor_2d(out.ctx, cfg.wtype, cfg.n_ff,   cfg.n_embd);
            ggml_set_input(ws_g);
            ggml_set_input(ws_u);
            ggml_set_input(ws_d);
            out.weights_q.push_back(ws_g);
            out.weights_q.push_back(ws_u);
            out.weights_q.push_back(ws_d);

            ggml_tensor * sg = ggml_mul_mat(out.ctx, ws_g, x_layer);
            ggml_tensor * su = ggml_mul_mat(out.ctx, ws_u, x_layer);
            ggml_tensor * sa = make_glu(out.ctx, sg, su, cfg.glu_op);
            ggml_tensor * sd = ggml_mul_mat(out.ctx, ws_d, sa);
            layer_out = ggml_add(out.ctx, moe_out, sd);
            ggml_build_forward_expand(out.graph, layer_out);
        }

        layer_tensors lt;
        lt.w_gate   = w_gate;
        lt.w_up     = w_up;
        lt.w_down   = w_down;
        lt.x        = ffn_in;
        lt.ids      = ids;
        lt.glu      = glu;
        lt.probs    = cfg.weight_before_ffn ? nullptr : probs;
        lt.weighted = weighted;
        lt.moe_out  = moe_out;
        out.layers.push_back(lt);

        cur = layer_out;
    }

    out.out = ggml_scale(out.ctx, cur, 1.0f);
    ggml_set_output(out.out);
    ggml_build_forward_expand(out.graph, out.out);
}

void fill_quantized_tensor(ggml_tensor * t, uint32_t seed) {
    const int64_t n_per_row = t->ne[0];
    const int64_t nrows     = ggml_nrows(t);
    const size_t  n_elems   = (size_t) (n_per_row * nrows);

    // Scale weights as O(1/sqrt(n_per_row)) so multi-layer unnormalized GLU stacks stay well-conditioned
    // across both n_embd=64 and n_embd=256 instead of exponentially amplifying CPU Q8_K vs GPU F32 rounding.
    const float wscale = 1.0f / (160.0f * std::sqrt((float) n_per_row));
    std::vector<float> f32(n_elems);
    uint32_t s = seed;
    for (size_t i = 0; i < n_elems; ++i) {
        s = s * 1664525u + 1013904223u;
        const int v = (int) ((s >> 24) & 0xFFu) - 128;
        f32[i] = (float) v * wscale;
    }

    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, f32.data(), raw.data(), 0, nrows, n_per_row, nullptr);
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

void fill_inputs(const built_graph & g, const moe_fusion_case & cfg) {
    {
        const size_t n = (size_t) ggml_nelements(g.x_in);
        std::vector<float> x(n);
        uint32_t s = 0x13579bdfu;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            x[i] = (float) ((int) ((s >> 25) & 0x7Fu) - 64) * (1.0f / 64.0f);
        }
        ggml_backend_tensor_set(g.x_in, x.data(), 0, x.size() * sizeof(float));
    }

    for (size_t i = 0; i < g.pad_in.size(); ++i) {
        std::vector<float> p((size_t) ggml_nelements(g.pad_in[i]), 0.25f);
        ggml_backend_tensor_set(g.pad_in[i], p.data(), 0, p.size() * sizeof(float));
    }

    for (size_t i = 0; i < g.weights_q.size(); ++i) {
        fill_quantized_tensor(g.weights_q[i], 0x9e3779b9u + (uint32_t) i * 7919u);
    }

    for (size_t il = 0; il < g.ids_in.size(); ++il) {
        std::vector<int32_t> ids((size_t) (cfg.k * cfg.n_tokens));
        std::vector<float>   probs((size_t) (cfg.k * cfg.n_tokens));

        for (int64_t t = 0; t < cfg.n_tokens; ++t) {
            float wsum = 0.0f;
            for (int64_t j = 0; j < cfg.k; ++j) {
                const size_t idx = (size_t) (t * cfg.k + j);
                // Distinct valid expert IDs per token with realistic cross-token overlap.
                int32_t eid = (int32_t) (((int64_t) il * 3 + t * 2 + j) % cfg.n_experts);
                float   w   = 0.1f + 0.05f * (float) ((j + t) % 5);
                if (cfg.drop == DROP_SOME && ((t + j) % 3 == 2)) {
                    eid = -1;
                    w   = 0.0f;
                } else if (cfg.drop == DROP_ALL_ONE_TOKEN && t == cfg.n_tokens - 1) {
                    eid = -1;
                    w   = 0.0f;
                }
                ids[idx]   = eid;
                probs[idx] = w;
                wsum += w;
            }
            if (wsum > 0.0f) {
                for (int64_t j = 0; j < cfg.k; ++j) {
                    probs[(size_t) (t * cfg.k + j)] /= wsum;
                }
            }
        }
        ggml_backend_tensor_set(g.ids_in[il],   ids.data(),   0, ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(g.probs_in[il], probs.data(), 0, probs.size() * sizeof(float));
    }
}

bool backend_supports_graph(ggml_backend_t backend, ggml_cgraph * gf, const char ** first_unsupported = nullptr) {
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
            if (first_unsupported) {
                *first_unsupported = ggml_op_name(node->op);
            }
            return false;
        }
    }
    return true;
}

bool check_non_overlap(const built_graph & g, const moe_fusion_case & cfg, const char * label) {
    const bool is_warmup = (cfg.n_views > 0 && cfg.n_views != cfg.k);
    bool ok = true;

    for (size_t il = 0; il < g.layers.size(); ++il) {
        const auto & lt = g.layers[il];

        // Fusion A non-aliasing: glu must not overlap {x, ids, w_gate, w_up} for ne21 < 32.
        if (tensors_overlap(lt.glu, lt.x)) {
            std::fprintf(stderr, "FAIL [%s/%s] layer %zu: glu overlaps x\n", label, cfg.name, il);
            ok = false;
        }
        if (tensors_overlap(lt.glu, lt.ids)) {
            std::fprintf(stderr, "FAIL [%s/%s] layer %zu: glu overlaps ids\n", label, cfg.name, il);
            ok = false;
        }
        if (tensors_overlap(lt.glu, lt.w_gate) || tensors_overlap(lt.glu, lt.w_up)) {
            std::fprintf(stderr, "FAIL [%s/%s] layer %zu: glu overlaps weight\n", label, cfg.name, il);
            ok = false;
        }

        // Fusion B non-aliasing (non-warmup):
        // - At n_tokens == 1 (Fusion B1 full reduce), moe_out must not overlap {act(glu), ids, probs, w_down}.
        // - At n_tokens >= 1 (Fusion B2 down + MUL(probs)), weighted must not overlap {act(glu), ids, probs, w_down}.
        if (!is_warmup) {
            if (cfg.n_tokens == 1) {
                if (tensors_overlap(lt.moe_out, lt.glu)) {
                    std::fprintf(stderr, "FAIL [%s/%s] layer %zu: moe_out overlaps act(glu)\n", label, cfg.name, il);
                    ok = false;
                }
                if (tensors_overlap(lt.moe_out, lt.ids)) {
                    std::fprintf(stderr, "FAIL [%s/%s] layer %zu: moe_out overlaps ids\n", label, cfg.name, il);
                    ok = false;
                }
                if (lt.probs && tensors_overlap(lt.moe_out, lt.probs)) {
                    std::fprintf(stderr, "FAIL [%s/%s] layer %zu: moe_out overlaps probs\n", label, cfg.name, il);
                    ok = false;
                }
                if (tensors_overlap(lt.moe_out, lt.w_down)) {
                    std::fprintf(stderr, "FAIL [%s/%s] layer %zu: moe_out overlaps w_down\n", label, cfg.name, il);
                    ok = false;
                }
            }
            if (lt.weighted) {
                if (tensors_overlap(lt.weighted, lt.glu) ||
                    tensors_overlap(lt.weighted, lt.ids) ||
                    (lt.probs && tensors_overlap(lt.weighted, lt.probs)) ||
                    tensors_overlap(lt.weighted, lt.w_down)) {
                    std::fprintf(stderr, "FAIL [%s/%s] layer %zu: weighted overlaps inputs\n", label, cfg.name, il);
                    ok = false;
                }
            }
        }
    }
    return ok;
}

bool compare_outputs(
        const std::vector<float> & got,
        const std::vector<float> & ref,
        const moe_fusion_case & cfg,
        const char * label) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s/%s]: size mismatch %zu vs %zu\n", label, cfg.name, got.size(), ref.size());
        return false;
    }
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL [%s/%s]: non-finite output at %zu (%g)\n", label, cfg.name, i, got[i]);
            return false;
        }
        const float diff = std::fabs(got[i] - ref[i]);
        const float denom = std::max(1.0f, std::fabs(ref[i]));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / denom);
    }
    const float tol = ggml_is_quantized(cfg.wtype) ? 5e-3f : 1e-3f;
    if (max_rel > tol) {
        std::fprintf(stderr, "FAIL [%s/%s]: numeric mismatch vs CPU ref (max_abs=%g, max_rel=%g, tol=%g)\n",
            label, cfg.name, max_abs, max_rel, tol);
        return false;
    }
    return true;
}

bool run_case_on_backend(
        const moe_fusion_case & cfg,
        ggml_backend_t backend,
        const char * label,
        std::vector<float> * out_vals,
        const std::vector<float> * ref_vals,
        bool * compute_skipped = nullptr) {
    if (compute_skipped) {
        *compute_skipped = false;
    }
    built_graph g;
    build_graph(cfg, g);

    if (backend->iface.graph_optimize) {
        backend->iface.graph_optimize(backend, g.graph);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);

    size_t probed_size = 0;
    ggml_gallocr_reserve_n_size(galloc, g.graph, nullptr, nullptr, &probed_size);
    if (!ggml_gallocr_reserve(galloc, g.graph)) {
        std::fprintf(stderr, "FAIL [%s/%s]: ggml_gallocr_reserve failed\n", label, cfg.name);
        ggml_gallocr_free(galloc);
        return false;
    }
    const size_t actual_size = ggml_gallocr_get_buffer_size(galloc, 0);
    if (probed_size != actual_size) {
        std::fprintf(stderr, "FAIL [%s/%s]: probed size %zu != actual size %zu\n",
            label, cfg.name, probed_size, actual_size);
        ggml_gallocr_free(galloc);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc, g.graph)) {
        std::fprintf(stderr, "FAIL [%s/%s]: ggml_gallocr_alloc_graph failed\n", label, cfg.name);
        ggml_gallocr_free(galloc);
        return false;
    }

    bool ok = check_non_overlap(g, cfg, label);

    const char * unsupported = nullptr;
    if (!backend_supports_graph(backend, g.graph, &unsupported)) {
        if (out_vals) {
            std::fprintf(stderr, "FAIL [%s/%s]: CPU ref backend does not support op '%s'\n",
                label, cfg.name, unsupported ? unsupported : "unknown");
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
        std::fprintf(stderr, "FAIL [%s/%s]: graph_compute failed (%d)\n", label, cfg.name, (int) st);
        ggml_gallocr_free(galloc);
        return false;
    }
    ggml_backend_synchronize(backend);

    std::vector<float> vals((size_t) ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, vals.data(), 0, vals.size() * sizeof(float));

    // When all routes of the last token are dropped (-1) and there is no shared expert,
    // the last token's output must be identically zero.
    if (cfg.drop == DROP_ALL_ONE_TOKEN && !cfg.with_shared) {
        const size_t off = (size_t) ((cfg.n_tokens - 1) * cfg.n_embd);
        for (int64_t c = 0; c < cfg.n_embd; ++c) {
            if (vals[off + (size_t) c] != 0.0f) {
                std::fprintf(stderr, "FAIL [%s/%s]: expected exact 0.0f for all-dropped token, got %g at col %lld\n",
                    label, cfg.name, vals[off + (size_t) c], (long long) c);
                ok = false;
                break;
            }
        }
    }

    if (ref_vals) {
        ok = compare_outputs(vals, *ref_vals, cfg, label) && ok;
    }
    if (out_vals) {
        *out_vals = std::move(vals);
    }

    ggml_gallocr_free(galloc);
    return ok;
}

bool run_sched_case(
        const moe_fusion_case & cfg,
        ggml_backend_t primary,
        ggml_backend_t cpu,
        const char * label,
        const std::vector<float> & ref_vals,
        bool * compute_skipped = nullptr) {
    if (compute_skipped) {
        *compute_skipped = false;
    }
    built_graph g;
    build_graph(cfg, g);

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

    bool ok = check_non_overlap(g, cfg, label);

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

    std::vector<float> vals((size_t) ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, vals.data(), 0, vals.size() * sizeof(float));
    ok = compare_outputs(vals, ref_vals, cfg, label) && ok;

    ggml_backend_sched_free(sched);
    return ok;
}

} // namespace

int main() {
    const std::vector<moe_fusion_case> cases = {
        // 1. All 10 supported weight types across separate (gate, up), reversed (up, gate), and merged gate_up + 2x VIEW
        { "sep_f32_k4_t1",          GGML_TYPE_F32,    LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       false, false, false, DROP_NONE,          256, 256, 16,  4, 0, 1, 3,   0 },
        { "sep_q4k_k8_t1_shared",   GGML_TYPE_Q4_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,          256, 256, 16,  8, 0, 1, 3,  64 },
        { "sep_q5k_k4_t2",          GGML_TYPE_Q5_K,   LAYOUT_SEP_UP_GATE,          GGML_GLU_OP_SWIGLU,       false, false, false, DROP_NONE,          256, 256, 16,  4, 0, 2, 2,  32 },
        { "sep_q6k_k8_t3",          GGML_TYPE_Q6_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,          256, 256, 16,  8, 0, 3, 2,  48 },
        { "sep_iq4xs_k10_t1",       GGML_TYPE_IQ4_XS, LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,          256, 256, 16, 10, 0, 1, 2,  16 },
        { "sep_q80_k4_t4",          GGML_TYPE_Q8_0,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_GEGLU,        false, false, false, DROP_NONE,           64,  64, 16,  4, 0, 4, 2,  24 },
        { "merged_bf16_k10_t1",     GGML_TYPE_BF16,   LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,           64,  64, 16, 10, 0, 1, 3,  32 },
        { "merged_f16_k8_t2",       GGML_TYPE_F16,    LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_GEGLU,        true,  false, false, DROP_NONE,           64,  64, 16,  8, 0, 2, 3,  16 },
        { "merged_q40_k2_t3",       GGML_TYPE_Q4_0,   LAYOUT_MERGED_VIEWS_SWAPPED, GGML_GLU_OP_REGLU,        false, false, false, DROP_NONE,           64,  64, 12,  2, 0, 3, 2,  40 },
        { "merged_mxfp4_k4_t1",     GGML_TYPE_MXFP4,  LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU_OAI,   false, false, false, DROP_NONE,           64,  64, 12,  4, 0, 1, 3,  12 },
        { "merged_mxfp4_k4_t4",     GGML_TYPE_MXFP4,  LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU_OAI,   true,  false, false, DROP_NONE,           64,  64, 12,  4, 0, 4, 2,  20 },

        // 2. Remaining GLU variants, weight_before_ffn (no MUL(probs) in Fusion B), interleaved DFS adds, and odd-row tail
        { "glu_geglu_erf_k2_t1",    GGML_TYPE_F16,    LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_GEGLU_ERF,    false, false, true,  DROP_NONE,           64,  64,  8,  2, 0, 1, 2,   8 },
        { "glu_geglu_quick_k4_t1",  GGML_TYPE_F32,    LAYOUT_SEP_UP_GATE,          GGML_GLU_OP_GEGLU_QUICK,  false, true,  false, DROP_NONE,           64,  64,  8,  4, 0, 1, 2,   0 },
        { "glu_swiglu_clamp_k8_t1", GGML_TYPE_Q4_0,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU_CLAMP, true,  false, true,  DROP_NONE,           64,  64, 16,  8, 0, 1, 2,  16 },
        { "glu_swiglu_clamp_k8_t2", GGML_TYPE_Q8_0,   LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU_CLAMP, false, true,  false, DROP_NONE,           64,  64, 16,  8, 0, 2, 2,   0 },

        // 3. Dropped-route (-1 sentinel) safety: single-token & multi-token, partial & all-dropped
        { "drop_some_q4k_k8_t1",    GGML_TYPE_Q4_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       false, false, false, DROP_SOME,          256, 256, 16,  8, 0, 1, 2,  16 },
        { "drop_all_f16_k4_t1",     GGML_TYPE_F16,    LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU,       false, false, false, DROP_ALL_ONE_TOKEN,  64,  64,  8,  4, 0, 1, 2,   0 },
        { "drop_some_mxfp4_k4_t2",  GGML_TYPE_MXFP4,  LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       false, false, false, DROP_SOME,           64,  64,  8,  4, 0, 2, 2,   8 },
        { "drop_all_q40_k4_t4",     GGML_TYPE_Q4_0,   LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_SWIGLU,       false, false, false, DROP_ALL_ONE_TOKEN,  64,  64,  8,  4, 0, 4, 2,   8 },

        // 4. Warmup fallback safety: n_views (2) != down->ne[1] (8)
        { "warmup_q4k_k8_v2_t1",    GGML_TYPE_Q4_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       false, false, false, DROP_NONE,          256, 256,  8,  8, 2, 1, 2,   0 },
        { "warmup_f16_k8_v2_t2",    GGML_TYPE_F16,    LAYOUT_MERGED_VIEWS,         GGML_GLU_OP_GEGLU,        true,  false, false, DROP_NONE,           64,  64,  8,  8, 2, 2, 2,   0 },

        // 5. High-k (k = 16 -> raw subgraph length 34 >= 32, exercises ggml_can_fuse_subgraph_ext),
        //    multi-token verify (T = 4), trailing shared-expert ADD, interleaved order, and dropped routes.
        { "sep_q4k_k16_t1_shared",  GGML_TYPE_Q4_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,          256, 256, 24, 16, 0, 1, 2,  16 },
        { "sep_q6k_k16_t4_interl",  GGML_TYPE_Q6_K,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       false, false, true,  DROP_NONE,          256, 256, 24, 16, 0, 4, 2,  16 },
        { "sep_iq4xs_k8_t4_shared", GGML_TYPE_IQ4_XS, LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_NONE,          256, 256, 16,  8, 0, 4, 2,  16 },
        { "drop_some_q80_k16_t4",   GGML_TYPE_Q8_0,   LAYOUT_SEP_GATE_UP,          GGML_GLU_OP_SWIGLU,       true,  false, false, DROP_SOME,           64,  64, 24, 16, 0, 4, 2,   8 },
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool ok = true;

    std::vector<std::vector<float>> cpu_refs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        const bool pass = run_case_on_backend(cases[i], cpu, "CPU", &cpu_refs[i], nullptr);
        std::printf("  [CPU] %-28s %s\n", cases[i].name, pass ? "OK" : "FAIL");
        ok = ok && pass;
    }

    for (size_t idx : { (size_t) 0, (size_t) 1, (size_t) 6, (size_t) 9, (size_t) 15, (size_t) 19 }) {
        const bool pass = run_sched_case(cases[idx], cpu, cpu, "CPU", cpu_refs[idx]);
        std::printf("  [CPU/sched] %-22s %s\n", cases[idx].name, pass ? "OK" : "FAIL");
        ok = ok && pass;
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
            std::printf("  [%s] %-28s %s\n", dev_name, cases[i].name,
                !pass ? "FAIL" : (skipped ? "OK (alloc-only; unsupported op)" : "OK"));
            ok = ok && pass;
        }
        for (size_t idx : { (size_t) 0, (size_t) 1, (size_t) 6, (size_t) 9, (size_t) 15, (size_t) 19 }) {
            bool skipped = false;
            const bool pass = run_sched_case(cases[idx], gpu, cpu, dev_name, cpu_refs[idx], &skipped);
            std::printf("  [%s/sched] %-22s %s\n", dev_name, cases[idx].name,
                !pass ? "FAIL" : (skipped ? "OK (alloc-only; unsupported op)" : "OK"));
            ok = ok && pass;
        }
        ggml_backend_free(gpu);
    }

    ggml_backend_free(cpu);
    std::printf("gallocr_moe_fusion: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
