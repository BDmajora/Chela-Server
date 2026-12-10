// SPDX-License-Identifier: Apache-2.0
// Standalone host unit tests for ggml-cuda Round 6 MoE reduce subgraph matcher
// (moe-fusion.h) and bounded Q8_1 activation-quantization reuse cache (activation-quant-reuse.h).

#include "ggml-cuda/moe-fusion.h"
#include "ggml-cuda/activation-quant-reuse.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static int g_failures = 0;

static void check(bool cond, const char * msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "test-cuda-moe-fusion FAILED (line %d): %s\n", line, msg);
        g_failures++;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

static size_t mock_type_size(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_I32:     return 4;
        case GGML_TYPE_Q1_0:    return 18;
        case GGML_TYPE_Q2_0:    return 10;
        case GGML_TYPE_Q4_0:    return 18;
        case GGML_TYPE_Q4_1:    return 20;
        case GGML_TYPE_Q5_0:    return 22;
        case GGML_TYPE_Q5_1:    return 24;
        case GGML_TYPE_Q8_0:    return 34;
        case GGML_TYPE_MXFP4:   return 17;
        case GGML_TYPE_NVFP4:   return 36;
        case GGML_TYPE_Q2_K:    return 84;
        case GGML_TYPE_Q3_K:    return 110;
        case GGML_TYPE_Q4_K:    return 144;
        case GGML_TYPE_Q5_K:    return 176;
        case GGML_TYPE_Q6_K:    return 210;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS:  return 74;
        case GGML_TYPE_IQ2_S:   return 82;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ1_S:   return 50;
        case GGML_TYPE_IQ1_M:   return 56;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_IQ4_XS:  return 136;
        case GGML_TYPE_IQ3_S:   return 110;
        default:                return 4;
    }
}

static int64_t mock_blck_size(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I32:
            return 1;
        case GGML_TYPE_Q1_0:
            return 128;
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_NL:
            return 32;
        case GGML_TYPE_NVFP4:
            return 64;
        default:
            return 256;
    }
}

static size_t mock_nbytes(const struct ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] <= 0) {
            return 0;
        }
    }
    const size_t bs = (size_t) mock_blck_size(t->type);
    const size_t ts = mock_type_size(t->type);
    size_t nb = (bs == 1) ? ts : ((size_t) t->ne[0] * t->nb[0] / bs);
    for (int i = (bs == 1 ? 0 : 1); i < GGML_MAX_DIMS; ++i) {
        nb += (size_t) (t->ne[i] - 1) * t->nb[i];
    }
    return nb;
}

static struct ggml_tensor make_tensor(
        enum ggml_type        type,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        enum ggml_op          op,
        ggml_backend_buffer_t buf,
        void *                data,
        int32_t               flags = GGML_TENSOR_FLAG_COMPUTE) {
    struct ggml_tensor t;
    std::memset(&t, 0, sizeof(t));
    t.type   = type;
    t.buffer = buf;
    t.ne[0]  = ne0;
    t.ne[1]  = ne1;
    t.ne[2]  = ne2;
    t.ne[3]  = ne3;
    const size_t ts = mock_type_size(type);
    const size_t bs = (size_t) mock_blck_size(type);
    t.nb[0]  = ts;
    t.nb[1]  = ((size_t) ne0 / bs) * ts;
    t.nb[2]  = (size_t) ne1 * t.nb[1];
    t.nb[3]  = (size_t) ne2 * t.nb[2];
    t.op     = op;
    t.flags  = flags;
    t.data   = data;
    return t;
}

static struct ggml_tensor make_view_2d(
        struct ggml_tensor * base,
        int64_t              ne0,
        int64_t              ne1,
        size_t               nb1,
        size_t               offset) {
    struct ggml_tensor v;
    std::memset(&v, 0, sizeof(v));
    v.type      = base->type;
    v.buffer    = base->buffer;
    v.ne[0]     = ne0;
    v.ne[1]     = ne1;
    v.ne[2]     = 1;
    v.ne[3]     = 1;
    v.nb[0]     = base->nb[0];
    v.nb[1]     = nb1;
    v.nb[2]     = nb1 * (size_t) ne1;
    v.nb[3]     = v.nb[2];
    v.op        = GGML_OP_VIEW;
    v.flags     = GGML_TENSOR_FLAG_COMPUTE;
    v.src[0]    = base;
    v.view_src  = base;
    v.view_offs = offset;
    v.data      = base->data ? (static_cast<char *>(base->data) + offset) : nullptr;
    return v;
}

static struct ggml_tensor make_reshape(
        struct ggml_tensor * base,
        int64_t              ne0,
        int64_t              ne1,
        int64_t              ne2,
        int64_t              ne3) {
    struct ggml_tensor r = make_tensor(base->type, ne0, ne1, ne2, ne3, GGML_OP_RESHAPE, base->buffer, base->data);
    r.src[0]    = base;
    r.view_src  = base;
    r.view_offs = 0;
    return r;
}

// Mirrors ggml_can_fuse_subgraph_ext() in ggml.c without asserting count < 32.
struct mock_graph {
    std::vector<struct ggml_tensor *> nodes;
    std::vector<int>                  extra_uses; // simulates external consumers outside subgraph
    struct ggml_cgraph                cg{};

    void finalize() {
        std::memset(&cg, 0, sizeof(cg));
        cg.n_nodes = (int) nodes.size();
        cg.nodes   = nodes.data();
        if (extra_uses.size() < nodes.size()) {
            extra_uses.resize(nodes.size(), 0);
        }
    }

    int total_uses(int idx) const {
        const struct ggml_tensor * target = nodes[(size_t) idx];
        int uses = extra_uses[(size_t) idx];
        for (int i = idx + 1; i < (int) nodes.size(); ++i) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nodes[(size_t) i]->src[s] == target) {
                    uses++;
                }
            }
        }
        return uses;
    }

    bool can_fuse_subgraph_ext(
            const struct ggml_cgraph * cgraph,
            const int *                node_idxs,
            int                        count,
            const enum ggml_op *       ops,
            const int *                outputs,
            int                        num_outputs) const {
        if (!cgraph || !outputs || num_outputs <= 0) {
            return false;
        }
        auto in_list = [&](const int * list, int len, const struct ggml_tensor * t) -> bool {
            for (int m = 0; m < len; ++m) {
                if (list[m] < cgraph->n_nodes && cgraph->nodes[list[m]] == t) {
                    return true;
                }
            }
            return false;
        };
        for (int i = 0; i < count; ++i) {
            if (node_idxs[i] < 0 || node_idxs[i] >= cgraph->n_nodes) {
                return false;
            }
            const struct ggml_tensor * node = cgraph->nodes[node_idxs[i]];
            if (node->op != ops[i] || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                return false;
            }
            if (in_list(outputs, num_outputs, node)) {
                continue;
            }
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
            int sub_uses = 0;
            for (int j = i + 1; j < count; ++j) {
                const struct ggml_tensor * other = cgraph->nodes[node_idxs[j]];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (other->src[s] == node) {
                        sub_uses++;
                    }
                }
            }
            if (sub_uses != total_uses(node_idxs[i])) {
                return false;
            }
            struct ggml_tensor * vs = node->view_src;
            while (vs) {
                if (!in_list(node_idxs, count, vs)) {
                    return false;
                }
                vs = vs->view_src;
            }
        }
        return true;
    }
};

static bool run_moe_match(
        const mock_graph &                         mg,
        int                                        raw_idx,
        int                                        mmid_max_batch,
        struct ggml_cuda_mul_mat_id_reduce_match * out_match,
        size_t                                     src0_extra_pad = 0) {
    return ggml_cuda_match_mul_mat_id_reduce_impl(
        &mg.cg,
        raw_idx,
        mmid_max_batch,
        out_match,
        mock_type_size,
        mock_blck_size,
        mock_nbytes,
        [src0_extra_pad](const struct ggml_tensor * s0) {
            return mock_nbytes(s0) + src0_extra_pad;
        },
        [&](const struct ggml_cgraph * cg, const int * idxs, int cnt,
            const enum ggml_op * ops, const int * outs, int nouts) {
            return mg.can_fuse_subgraph_ext(cg, idxs, cnt, ops, outs, nouts);
        });
}

// Synthetic opaque buffer tokens (never dereferenced).
static ggml_backend_buffer_t fake_buf(uintptr_t id) {
    return reinterpret_cast<ggml_backend_buffer_t>(id);
}

static void * fake_ptr(uintptr_t addr) {
    return reinterpret_cast<void *>(addr);
}

// ============================================================================
// Part 1 tests: MoE down + [MUL(probs)] + k-expert reduce [+ ADD(prior)]
// ============================================================================

struct moe_graph_fixture {
    struct ggml_tensor w{};
    struct ggml_tensor act{};
    struct ggml_tensor ids{};
    struct ggml_tensor probs{};
    struct ggml_tensor prior{};
    struct ggml_tensor down{};
    struct ggml_tensor mul{};
    std::vector<struct ggml_tensor> views;
    std::vector<struct ggml_tensor> adds;
    struct ggml_tensor trail_add{};
    mock_graph mg;

    void build(
            enum ggml_type wtype,
            int64_t        k,
            int64_t        T,
            bool           with_probs,
            bool           probs_on_lhs,
            bool           interleaved,
            bool           balanced_tree,
            bool           permute_views,
            bool           with_trail_add,
            bool           trail_inplace_prior,
            int64_t        act_ne1 = -1,
            int64_t        n_views_override = -1) {
        const int64_t n_embd    = 256;
        const int64_t K         = 256;
        const int64_t n_experts = 64;
        const ggml_backend_buffer_t buf_w = fake_buf(0x1001);
        const ggml_backend_buffer_t buf_c = fake_buf(0x2002);

        w     = make_tensor(wtype, K, n_embd, n_experts, 1, GGML_OP_NONE, buf_w, fake_ptr(0x10000000), 0);
        act   = make_tensor(GGML_TYPE_F32, K, act_ne1 > 0 ? act_ne1 : k, T, 1, GGML_OP_NONE, buf_c, fake_ptr(0x20000000), 0);
        ids   = make_tensor(GGML_TYPE_I32, k, T, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x21000000), 0);
        probs = make_tensor(GGML_TYPE_F32, 1, k, T, 1, GGML_OP_NONE, buf_c, fake_ptr(0x22000000), 0);
        prior = make_tensor(GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x23000000), 0);

        down = make_tensor(GGML_TYPE_F32, n_embd, k, T, 1, GGML_OP_MUL_MAT_ID, buf_c, fake_ptr(0x24000000));
        down.src[0] = &w;
        down.src[1] = &act;
        down.src[2] = &ids;

        mg.nodes.clear();
        mg.extra_uses.clear();
        mg.nodes.push_back(&down);

        struct ggml_tensor * weighted = &down;
        if (with_probs) {
            mul = make_tensor(GGML_TYPE_F32, n_embd, k, T, 1, GGML_OP_MUL, buf_c, fake_ptr(0x25000000));
            mul.src[0] = probs_on_lhs ? &probs : &down;
            mul.src[1] = probs_on_lhs ? &down : &probs;
            mg.nodes.push_back(&mul);
            weighted = &mul;
        }

        const int64_t nv = (n_views_override > 0) ? n_views_override : k;
        views.resize((size_t) nv);
        adds.resize((size_t) (nv > 1 ? nv - 1 : 0));

        for (int64_t j = 0; j < nv; ++j) {
            const int64_t slot = permute_views ? (nv - 1 - j) : j;
            views[(size_t) j] = make_view_2d(weighted, n_embd, T, weighted->nb[2], (size_t) slot * weighted->nb[1]);
        }

        if (interleaved) {
            mg.nodes.push_back(&views[0]);
            if (nv >= 2) {
                mg.nodes.push_back(&views[1]);
                adds[0] = make_tensor(GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_ADD, buf_c, fake_ptr(0x26000000));
                adds[0].src[0] = &views[0];
                adds[0].src[1] = &views[1];
                mg.nodes.push_back(&adds[0]);
                for (int64_t j = 2; j < nv; ++j) {
                    mg.nodes.push_back(&views[(size_t) j]);
                    adds[(size_t) (j - 1)] = make_tensor(
                        GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_ADD, buf_c,
                        fake_ptr(0x26000000 + (uintptr_t) j * 0x10000));
                    adds[(size_t) (j - 1)].src[0] = (j % 2 == 0) ? &adds[(size_t) (j - 2)] : &views[(size_t) j];
                    adds[(size_t) (j - 1)].src[1] = (j % 2 == 0) ? &views[(size_t) j] : &adds[(size_t) (j - 2)];
                    mg.nodes.push_back(&adds[(size_t) (j - 1)]);
                }
            }
        } else {
            for (int64_t j = 0; j < nv; ++j) {
                mg.nodes.push_back(&views[(size_t) j]);
            }
            if (balanced_tree && nv >= 2) {
                std::vector<struct ggml_tensor *> cur_level;
                for (int64_t j = 0; j < nv; ++j) {
                    cur_level.push_back(&views[(size_t) j]);
                }
                size_t add_i = 0;
                while (cur_level.size() > 1) {
                    std::vector<struct ggml_tensor *> next_level;
                    for (size_t p = 0; p + 1 < cur_level.size(); p += 2) {
                        adds[add_i] = make_tensor(
                            GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_ADD, buf_c,
                            fake_ptr(0x26000000 + (uintptr_t) add_i * 0x10000));
                        adds[add_i].src[0] = cur_level[p];
                        adds[add_i].src[1] = cur_level[p + 1];
                        mg.nodes.push_back(&adds[add_i]);
                        next_level.push_back(&adds[add_i]);
                        add_i++;
                    }
                    if (cur_level.size() % 2 == 1) {
                        next_level.push_back(cur_level.back());
                    }
                    cur_level = std::move(next_level);
                }
            } else if (nv >= 2) {
                struct ggml_tensor * acc = &views[0];
                for (int64_t j = 1; j < nv; ++j) {
                    adds[(size_t) (j - 1)] = make_tensor(
                        GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_ADD, buf_c,
                        fake_ptr(0x26000000 + (uintptr_t) j * 0x10000));
                    adds[(size_t) (j - 1)].src[0] = acc;
                    adds[(size_t) (j - 1)].src[1] = &views[(size_t) j];
                    mg.nodes.push_back(&adds[(size_t) (j - 1)]);
                    acc = &adds[(size_t) (j - 1)];
                }
            }
        }

        if (with_trail_add && !adds.empty()) {
            void * trail_data = trail_inplace_prior ? prior.data : fake_ptr(0x28000000);
            trail_add = make_tensor(GGML_TYPE_F32, n_embd, T, 1, 1, GGML_OP_ADD, buf_c, trail_data);
            trail_add.src[0] = trail_inplace_prior ? &prior : &adds.back();
            trail_add.src[1] = trail_inplace_prior ? &adds.back() : &prior;
            if (trail_inplace_prior) {
                trail_add.view_src = &prior;
            }
            mg.nodes.push_back(&trail_add);
        }

        mg.finalize();
    }
};

static void test_moe_reduce_supported_types() {
    const enum ggml_type supported[23] = {
        GGML_TYPE_Q1_0,    GGML_TYPE_Q2_0,    GGML_TYPE_Q4_0,    GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1,    GGML_TYPE_Q8_0,    GGML_TYPE_MXFP4,
        GGML_TYPE_NVFP4,   GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,    GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,    GGML_TYPE_Q6_K,    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ4_NL,  GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ3_S,
    };
    for (enum ggml_type t : supported) {
        CHECK(ggml_cuda_mmvq_type_supported(t));
        const bool expected_sum = (t != GGML_TYPE_MXFP4 && t != GGML_TYPE_NVFP4 && t != GGML_TYPE_IQ4_XS);
        CHECK(ggml_cuda_q8_1_type_needs_sum(t) == expected_sum);
    }
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_F32));
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_F16));
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_BF16));
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_Q8_K));
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_TQ1_0));
    CHECK(!ggml_cuda_mmvq_type_supported(GGML_TYPE_TQ2_0));
}

static void test_moe_reduce_matcher_variants() {
    ggml_cuda_mul_mat_id_reduce_match m{};

    // 1. Standard views-first k=8, T=1, with probs on rhs
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, false, false);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_start == 0);
        CHECK(m.raw_count == 1 + 1 + 8 + 7);
        CHECK(m.down == &f.down && m.probs == &f.probs && m.prior == nullptr && m.out == &f.adds.back());
    }

    // 2. Large k=16 and k=64 (raw_count = 130 > 32 -> must NOT hit count < 32 limit!)
    for (int64_t k : { int64_t(2), int64_t(16), int64_t(64) }) {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q6_K, k, 4, true, true, false, false, false, true, false);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == (int) (1 + 1 + k + (k - 1) + 1));
        CHECK(m.probs == &f.probs && m.prior == &f.prior && m.out == &f.trail_add);
    }

    // 3. No probs (weight_before_ffn) + broadcast act (ne11 == 1) + interleaved DFS order
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_IQ4_XS, 8, 4, false, false, true, false, false, false, false, /*act_ne1=*/ 1);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 8 + 7);
        CHECK(m.probs == nullptr && m.prior == nullptr && m.out == &f.adds.back());
    }

    // 4. Permuted views + balanced binary reduction tree
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q8_0, 8, 2, true, false, false, true, true, false, false);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 1 + 8 + 7);
        CHECK(m.out == &f.adds.back());
    }

    // 5. Trailing ADD exact in-place on prior is SAFE and accepted
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, true, true);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 1 + 8 + 7 + 1);
        CHECK(m.prior == &f.prior && m.out == &f.trail_add);
    }

    // 6. Trailing ADD overlapping `act` falls back cleanly to base match (without trailing ADD)
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, true, false);
        f.trail_add.data = f.act.data;
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 1 + 8 + 7);
        CHECK(m.prior == nullptr && m.out == &f.adds.back());
    }

    // 7. Trailing ADD partially overlapping `prior` (shifted by 4 bytes) falls back cleanly to base match
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, true, false);
        f.trail_add.data = static_cast<char *>(f.prior.data) + sizeof(float);
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 1 + 8 + 7);
        CHECK(m.prior == nullptr && m.out == &f.adds.back());
    }

    // 8. moe_out having external use (use_count > 1) falls back cleanly to base match
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, true, false);
        const int moe_out_idx = (int) f.mg.nodes.size() - 2;
        f.mg.extra_uses[(size_t) moe_out_idx] = 1;
        CHECK(run_moe_match(f.mg, 0, 8, &m));
        CHECK(m.raw_count == 1 + 1 + 8 + 7);
        CHECK(m.prior == nullptr && m.out == &f.adds.back());
    }

    // 9. Warmup safety: down->ne[1] == 8, only 2 views built -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 8, 1, true, false, false, false, false, false, false, -1, /*n_views=*/ 2);
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }

    // 10. Extra consecutive view past k -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 4, 1, true, false, false, false, false, false, false, -1, /*n_views=*/ 5);
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }

    // 11. Duplicate view offset (missing expert 3, duplicate expert 0) -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 4, 1, true, false, false, false, false, false, false);
        f.views[3].view_offs = f.views[0].view_offs;
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }

    // 12. Wrong view nb[1] stride (must equal weighted->nb[2]) -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 4, 4, true, false, false, false, false, false, false);
        f.views[1].nb[1] = f.mul.nb[1];
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }

    // 13. Batch exceeding mmid_max_batch -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q3_K, 4, 6, true, false, false, false, false, false, false);
        CHECK(!run_moe_match(f.mg, 0, 5, &m));
        CHECK(run_moe_match(f.mg, 0, 6, &m));
    }

    // 14. Base output overlapping probs or ids or src0 padding -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 4, 1, true, false, false, false, false, false, false);
        f.adds.back().data = f.probs.data;
        CHECK(!run_moe_match(f.mg, 0, 8, &m));

        f.adds.back().data = f.ids.data;
        CHECK(!run_moe_match(f.mg, 0, 8, &m));

        // Same numeric address in a DIFFERENT backend buffer is disjoint -> MUST accept!
        f.adds.back().buffer = fake_buf(0x9999);
        f.adds.back().data   = f.ids.data;
        CHECK(run_moe_match(f.mg, 0, 8, &m));

        // Compute-buffer src0 tail padding overlap -> MUST reject!
        f.adds.back().buffer = f.w.buffer;
        f.adds.back().data   = static_cast<char *>(f.w.data) + mock_nbytes(&f.w);
        CHECK(run_moe_match(f.mg, 0, 8, &m, /*src0_extra_pad=*/ 0));
        CHECK(!run_moe_match(f.mg, 0, 8, &m, /*src0_extra_pad=*/ 256));
    }

    // 15. Nested view_src base buffer comparison
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_Q4_K, 4, 1, true, false, false, false, false, false, false);
        struct ggml_tensor root_ids = make_tensor(GGML_TYPE_I32, 16, 1, 1, 1, GGML_OP_NONE, fake_buf(0x2002), fake_ptr(0x21000000), 0);
        struct ggml_tensor mid_ids  = make_reshape(&root_ids, 4, 1, 1, 1);
        f.ids.view_src = &mid_ids;
        f.ids.buffer   = nullptr; // buffer lives only on root view_src
        f.adds.back().data = f.ids.data;
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }

    // 16. Unsupported type (F16) and external use on intermediate `down` -> MUST reject
    {
        moe_graph_fixture f;
        f.build(GGML_TYPE_F16, 4, 1, true, false, false, false, false, false, false);
        CHECK(!run_moe_match(f.mg, 0, 8, &m));

        f.build(GGML_TYPE_Q4_K, 4, 1, true, false, false, false, false, false, false);
        f.mg.extra_uses[0] = 1; // down used externally
        CHECK(!run_moe_match(f.mg, 0, 8, &m));
    }
}

// ============================================================================
// Part 2 tests: Q8_1 activation quantization reuse plan, LRU, reshape, invalidation
// ============================================================================

static void test_act_quant_reuse_reshape_and_sum_promotion() {
    const ggml_backend_buffer_t buf_w = fake_buf(0x1001);
    const ggml_backend_buffer_t buf_c = fake_buf(0x2002);

    const int64_t K = 2048;
    const int64_t T = 4;

    // Weight tensors: IQ4_XS (no sum) and Q4_K (needs sum)
    struct ggml_tensor w_iq4 = make_tensor(GGML_TYPE_IQ4_XS, K, 512, 1, 1, GGML_OP_NONE, buf_w, fake_ptr(0x10000000), 0);
    struct ggml_tensor w_q4k = make_tensor(GGML_TYPE_Q4_K,   K, 512, 8, 1, GGML_OP_NONE, buf_w, fake_ptr(0x11000000), 0);
    struct ggml_tensor w_mx  = make_tensor(GGML_TYPE_MXFP4,  K, 512, 1, 1, GGML_OP_NONE, buf_w, fake_ptr(0x12000000), 0);
    struct ggml_tensor w_nv  = make_tensor(GGML_TYPE_NVFP4,  K, 512, 1, 1, GGML_OP_NONE, buf_w, fake_ptr(0x13000000), 0);
    struct ggml_tensor ids   = make_tensor(GGML_TYPE_I32,    2, T,   1, 1, GGML_OP_NONE, buf_c, nullptr, 0);

    // Pre-alloc graph_reserve pass: compute tensor data pointers are nullptr!
    struct ggml_tensor cur   = make_tensor(GGML_TYPE_F32, K, T, 1, 1, GGML_OP_RMS_NORM, nullptr, nullptr);
    struct ggml_tensor cur_r = make_reshape(&cur, K, 1, T, 1);
    struct ggml_tensor cur_4 = make_reshape(&cur_r, K, 1, 1, T);

    // Second multi-use activation consumed ONLY by MXFP4 + NVFP4 (need_sum stays false!)
    struct ggml_tensor nosum_act = make_tensor(GGML_TYPE_F32, K, 1, 1, 1, GGML_OP_RMS_NORM, nullptr, nullptr);

    // Single-use activation (must NOT be inserted into slab or evict hot slots)
    struct ggml_tensor single_act = make_tensor(GGML_TYPE_F32, K, T, 1, 1, GGML_OP_ADD, nullptr, nullptr);

    struct ggml_tensor mm0 = make_tensor(GGML_TYPE_F32, 512, T, 1, 1, GGML_OP_MUL_MAT, nullptr, nullptr);
    mm0.src[0] = &w_iq4; mm0.src[1] = &cur;

    struct ggml_tensor mm1 = make_tensor(GGML_TYPE_F32, 512, 2, T, 1, GGML_OP_MUL_MAT_ID, nullptr, nullptr);
    mm1.src[0] = &w_q4k; mm1.src[1] = &cur_r; mm1.src[2] = &ids;

    struct ggml_tensor mm2 = make_tensor(GGML_TYPE_F32, 512, 1, 1, T, GGML_OP_MUL_MAT, nullptr, nullptr);
    mm2.src[0] = &w_mx; mm2.src[1] = &cur_4;

    struct ggml_tensor mm_ns0 = make_tensor(GGML_TYPE_F32, 512, 1, 1, 1, GGML_OP_MUL_MAT, nullptr, nullptr);
    mm_ns0.src[0] = &w_mx; mm_ns0.src[1] = &nosum_act;
    struct ggml_tensor mm_ns1 = make_tensor(GGML_TYPE_F32, 512, 1, 1, 1, GGML_OP_MUL_MAT, nullptr, nullptr);
    mm_ns1.src[0] = &w_nv; mm_ns1.src[1] = &nosum_act;

    struct ggml_tensor mm_s = make_tensor(GGML_TYPE_F32, 512, T, 1, 1, GGML_OP_MUL_MAT, nullptr, nullptr);
    mm_s.src[0] = &w_q4k; mm_s.src[1] = &single_act;

    mock_graph mg;
    mg.nodes = { &cur, &cur_r, &cur_4, &mm0, &mm1, &mm2, &nosum_act, &mm_ns0, &mm_ns1, &single_act, &mm_s };
    mg.finalize();

    auto get_max_b = [](enum ggml_type) { return 8; };
    auto no_split  = [](ggml_backend_buffer_t) { return false; };

    ggml_cuda_act_quant_slab_plan reserve_plan;
    ggml_cuda_act_quant_build_plan(&mg.cg, reserve_plan, get_max_b, no_split, false);
    CHECK(reserve_plan.num_slots == 2); // cur (T=4) and nosum_act (T=1)
    const size_t expected_slot = ggml_cuda_act_quant_align_bytes((size_t) T * (size_t) (K / 32) * 36u);
    CHECK(reserve_plan.slot_stride == expected_slot);
    CHECK(reserve_plan.slab_bytes == 2 * expected_slot);
    CHECK(reserve_plan.slab_bytes <= GGML_CUDA_ACT_QUANT_REUSE_MAX_SLAB_BYTES);

    // Assign allocated device pointers and reorder nodes -> plan MUST be identical!
    cur.buffer = cur_r.buffer = cur_4.buffer = buf_c;
    cur.data = cur_r.data = cur_4.data = fake_ptr(0x30000000);
    nosum_act.buffer = buf_c; nosum_act.data = fake_ptr(0x30040000);
    single_act.buffer = buf_c; single_act.data = fake_ptr(0x30080000);
    std::reverse(mg.nodes.begin(), mg.nodes.end());
    mg.finalize();

    ggml_cuda_act_quant_cache cache;
    ggml_cuda_act_quant_build_plan(&mg.cg, cache.plan, get_max_b, no_split, true);
    CHECK(cache.plan.num_slots == reserve_plan.num_slots);
    CHECK(cache.plan.slot_stride == reserve_plan.slot_stride);
    CHECK(cache.plan.slab_bytes == reserve_plan.slab_bytes);
    CHECK(cache.plan.candidates.size() == 2);

    std::vector<uint8_t> slab(cache.plan.slab_bytes);
    cache.bind_slab(slab.data());

    const size_t q8_cur_bytes = (size_t) T * (size_t) (K / 32) * 36u;
    const size_t q8_ns_bytes  = (size_t) 1 * (size_t) (K / 32) * 36u;

    // First acquire by IQ4_XS (req_need_sum=false) MUST promote quantize_with_sum=true because mm1 uses Q4_K!
    bool hit = false, with_sum = false;
    void * p0 = cache.acquire(&cur, q8_cur_bytes, false, hit, with_sum);
    CHECK(p0 != nullptr && !hit && with_sum);

    // Second acquire via reshape_3d [K, 1, T] by Q4_K (req_need_sum=true) MUST HIT!
    void * p1 = cache.acquire(&cur_r, q8_cur_bytes, true, hit, with_sum);
    CHECK(p1 == p0 && hit && with_sum);

    // Third acquire via nested reshape_4d [K, 1, 1, T] by MXFP4 MUST HIT!
    void * p2 = cache.acquire(&cur_4, q8_cur_bytes, false, hit, with_sum);
    CHECK(p2 == p0 && hit && with_sum);

    // Strided tensor at same address with different nb[1] MUST NOT collide!
    struct ggml_tensor cur_strided = cur;
    cur_strided.nb[1] = (size_t) (K * 2) * sizeof(float);
    void * ps = cache.acquire(&cur_strided, q8_cur_bytes, false, hit, with_sum);
    CHECK(ps == nullptr && !hit);

    // MXFP4 + NVFP4 only activation keeps quantize_with_sum == false!
    void * pns0 = cache.acquire(&nosum_act, q8_ns_bytes, false, hit, with_sum);
    CHECK(pns0 != nullptr && pns0 != p0 && !hit && !with_sum);
    void * pns1 = cache.acquire(&nosum_act, q8_ns_bytes, false, hit, with_sum);
    CHECK(pns1 == pns0 && hit && !with_sum);

    // Defensive upgrade: if an unexpected sum-requiring consumer accesses pns0, it misses and upgrades in-place!
    void * pns2 = cache.acquire(&nosum_act, q8_ns_bytes, true, hit, with_sum);
    CHECK(pns2 == pns0 && !hit && with_sum);
    void * pns3 = cache.acquire(&nosum_act, q8_ns_bytes, true, hit, with_sum);
    CHECK(pns3 == pns0 && hit && with_sum);

    // Single-use activation returns nullptr and does NOT evict `cur` or `nosum_act`!
    void * psingle = cache.acquire(&single_act, q8_cur_bytes, true, hit, with_sum);
    CHECK(psingle == nullptr && !hit);
    CHECK(cache.acquire(&cur, q8_cur_bytes, true, hit, with_sum) == p0 && hit);
    CHECK(cache.acquire(&nosum_act, q8_ns_bytes, false, hit, with_sum) == pns0 && hit);
}

static void test_act_quant_reuse_lru_cap_and_invalidation() {
    const ggml_backend_buffer_t buf_w = fake_buf(0x1001);
    const ggml_backend_buffer_t buf_c = fake_buf(0x2002);
    const ggml_backend_buffer_t buf_o = fake_buf(0x3003);

    const int64_t K = 1024;
    struct ggml_tensor w = make_tensor(GGML_TYPE_Q4_K, K, 256, 1, 1, GGML_OP_NONE, buf_w, fake_ptr(0x10000000), 0);

    // 1. Zero multi-use candidates -> slab_bytes == 0
    {
        struct ggml_tensor x = make_tensor(GGML_TYPE_F32, K, 1, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x40000000), 0);
        struct ggml_tensor m = make_tensor(GGML_TYPE_F32, 256, 1, 1, 1, GGML_OP_MUL_MAT, buf_c, fake_ptr(0x40010000));
        m.src[0] = &w; m.src[1] = &x;
        mock_graph mg;
        mg.nodes = { &m };
        mg.finalize();
        ggml_cuda_act_quant_slab_plan plan;
        ggml_cuda_act_quant_build_plan(&mg.cg, plan, [](enum ggml_type) { return 8; }, [](ggml_backend_buffer_t) { return false; });
        CHECK(plan.slab_bytes == 0 && plan.num_slots == 0);
    }

    // 2. Hard 512 KiB slab cap for large activations (K=20480, T=8 -> ~184 KiB/slot -> max 2 slots = 368 KiB <= 512 KiB)
    {
        const int64_t big_K = 20480;
        struct ggml_tensor wb = make_tensor(GGML_TYPE_Q4_K, big_K, 64, 1, 1, GGML_OP_NONE, buf_w, fake_ptr(0x10000000), 0);
        struct ggml_tensor xs[6];
        struct ggml_tensor ms[12];
        mock_graph mg;
        for (int i = 0; i < 6; ++i) {
            xs[i] = make_tensor(GGML_TYPE_F32, big_K, 8, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x50000000 + (uintptr_t) i * 0x100000), 0);
            for (int u = 0; u < 2; ++u) {
                ms[i * 2 + u] = make_tensor(GGML_TYPE_F32, 64, 8, 1, 1, GGML_OP_MUL_MAT, buf_c, fake_ptr(0x60000000));
                ms[i * 2 + u].src[0] = &wb;
                ms[i * 2 + u].src[1] = &xs[i];
                mg.nodes.push_back(&ms[i * 2 + u]);
            }
        }
        mg.finalize();
        ggml_cuda_act_quant_slab_plan plan;
        ggml_cuda_act_quant_build_plan(&mg.cg, plan, [](enum ggml_type) { return 8; }, [](ggml_backend_buffer_t) { return false; });
        CHECK(plan.num_slots == 2);
        CHECK(plan.slab_bytes <= GGML_CUDA_ACT_QUANT_REUSE_MAX_SLAB_BYTES);
    }

    // 3. Split src0 weights are excluded from plan
    {
        struct ggml_tensor x = make_tensor(GGML_TYPE_F32, K, 1, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x40000000), 0);
        struct ggml_tensor m0 = make_tensor(GGML_TYPE_F32, 256, 1, 1, 1, GGML_OP_MUL_MAT, buf_c, fake_ptr(0x40010000));
        struct ggml_tensor m1 = m0;
        m0.src[0] = &w; m0.src[1] = &x;
        m1.src[0] = &w; m1.src[1] = &x;
        mock_graph mg;
        mg.nodes = { &m0, &m1 };
        mg.finalize();
        ggml_cuda_act_quant_slab_plan plan;
        ggml_cuda_act_quant_build_plan(&mg.cg, plan, [](enum ggml_type) { return 8; },
            [buf_w](ggml_backend_buffer_t b) { return b == buf_w; });
        CHECK(plan.slab_bytes == 0);
    }

    // 4. K=4 LRU eviction + post-node overlap invalidation across direct & src-mutating ops
    {
        struct ggml_tensor xs[5];
        struct ggml_tensor ms[10];
        mock_graph mg;
        for (int i = 0; i < 5; ++i) {
            xs[i] = make_tensor(GGML_TYPE_F32, K, 1, 1, 1, GGML_OP_NONE, buf_c, fake_ptr(0x70000000 + (uintptr_t) i * 0x4000), 0);
            for (int u = 0; u < 2; ++u) {
                ms[i * 2 + u] = make_tensor(GGML_TYPE_F32, 256, 1, 1, 1, GGML_OP_MUL_MAT, buf_c, fake_ptr(0x71000000));
                ms[i * 2 + u].src[0] = &w;
                ms[i * 2 + u].src[1] = &xs[i];
                mg.nodes.push_back(&ms[i * 2 + u]);
            }
        }
        mg.finalize();

        ggml_cuda_act_quant_cache cache;
        ggml_cuda_act_quant_build_plan(&mg.cg, cache.plan, [](enum ggml_type) { return 8; }, [](ggml_backend_buffer_t) { return false; }, true);
        CHECK(cache.plan.num_slots == 4);

        std::vector<uint8_t> slab(cache.plan.slab_bytes);
        cache.bind_slab(slab.data());

        const size_t q8_b = (size_t) (K / 32) * 36u;
        bool hit = false, ws = false;
        void * p0 = cache.acquire(&xs[0], q8_b, true, hit, ws); CHECK(p0 && !hit);
        void * p1 = cache.acquire(&xs[1], q8_b, true, hit, ws); CHECK(p1 && !hit);
        void * p2 = cache.acquire(&xs[2], q8_b, true, hit, ws); CHECK(p2 && !hit);
        void * p3 = cache.acquire(&xs[3], q8_b, true, hit, ws); CHECK(p3 && !hit);

        // Touch xs[0] so xs[1] becomes the LRU victim.
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) == p0 && hit);
        void * p4 = cache.acquire(&xs[4], q8_b, true, hit, ws);
        CHECK(p4 == p1 && !hit); // evicted xs[1]
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) == p0 && hit);
        CHECK(cache.acquire(&xs[2], q8_b, true, hit, ws) == p2 && hit);
        CHECK(cache.acquire(&xs[3], q8_b, true, hit, ws) == p3 && hit);

        auto no_pad = [](const struct ggml_tensor *) -> size_t { return 0; };

        // Write to same address in DIFFERENT buffer must NOT invalidate xs[0]!
        struct ggml_tensor other_buf_w = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_ADD, buf_o, xs[0].data);
        cache.invalidate_node_writes(&other_buf_w, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) == p0 && hit);

        // View-only op overlapping xs[0] must NOT invalidate xs[0]!
        struct ggml_tensor view_op = make_view_2d(&xs[0], 16, 1, 64, 0);
        cache.invalidate_node_writes(&view_op, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) == p0 && hit);

        // Partial tail overlap write invalidates xs[0] only
        struct ggml_tensor part_w = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_ADD, buf_c,
            static_cast<char *>(xs[0].data) + mock_nbytes(&xs[0]) - 4);
        cache.invalidate_node_writes(&part_w, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) != nullptr && !hit);
        CHECK(cache.acquire(&xs[2], q8_b, true, hit, ws) == p2 && hit);

        // CPY mutating src[1] invalidates xs[2]
        struct ggml_tensor cpy_op = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_CPY, buf_o, fake_ptr(0x80000000));
        cpy_op.src[1] = &xs[2];
        cache.invalidate_node_writes(&cpy_op, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[2], q8_b, true, hit, ws) != nullptr && !hit);

        // GATED_DELTA_NET mutating src[6] (`planes`) invalidates xs[3]
        struct ggml_tensor gdn_op = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_GATED_DELTA_NET, buf_o, fake_ptr(0x81000000));
        gdn_op.src[6] = &xs[3];
        cache.invalidate_node_writes(&gdn_op, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[3], q8_b, true, hit, ws) != nullptr && !hit);

        // OPT_STEP_ADAMW mutating src[0], src[2], src[3] invalidates xs[4]
        struct ggml_tensor adam_op = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_OPT_STEP_ADAMW, buf_o, fake_ptr(0x82000000));
        adam_op.src[2] = &xs[4];
        cache.invalidate_node_writes(&adam_op, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[4], q8_b, true, hit, ws) != nullptr && !hit);

        // OPT_STEP_SGD mutating src[0] invalidates xs[0]
        struct ggml_tensor sgd_op = make_tensor(GGML_TYPE_F32, 16, 1, 1, 1, GGML_OP_OPT_STEP_SGD, buf_o, fake_ptr(0x83000000));
        sgd_op.src[0] = &xs[0];
        cache.invalidate_node_writes(&sgd_op, mock_nbytes, no_pad);
        CHECK(cache.acquire(&xs[0], q8_b, true, hit, ws) != nullptr && !hit);
    }
}

} // namespace

int main() {
    test_moe_reduce_supported_types();
    test_moe_reduce_matcher_variants();
    test_act_quant_reuse_reshape_and_sum_promotion();
    test_act_quant_reuse_lru_cap_and_invalidation();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-cuda-moe-fusion: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "test-cuda-moe-fusion: ALL PASSED\n");
    return 0;
}
