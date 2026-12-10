// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <limits>

// Maximum raw subgraph length for MUL_MAT_ID(down) + [MUL(probs)] + k*VIEW + (k-1)*ADD + [ADD(prior)]
// with 2 <= k <= 64: 1 + 1 + 64 + 63 + 1 = 130.
static constexpr int     GGML_CUDA_MOE_REDUCE_MAX_EXPERTS = 64;
static constexpr int     GGML_CUDA_MOE_REDUCE_MAX_NODES   = 132;
static constexpr int64_t GGML_CUDA_MMVQ_MAX_BATCH         = 8;

static inline bool ggml_cuda_mmvq_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

// Matches quantize_row_q8_1_launch() in quantize.cu: only MXFP4/NVFP4/IQ4_XS omit ds.y (sum).
static inline bool ggml_cuda_q8_1_type_needs_sum(enum ggml_type type) {
    return type != GGML_TYPE_MXFP4 && type != GGML_TYPE_NVFP4 && type != GGML_TYPE_IQ4_XS;
}

static inline const struct ggml_tensor * ggml_cuda_tensor_root(
        const struct ggml_tensor * t,
        size_t *                   out_view_offs = nullptr) {
    size_t offs = 0;
    while (t && t->view_src) {
        offs += t->view_offs;
        t = t->view_src;
    }
    if (out_view_offs) {
        *out_view_offs = offs;
    }
    return t;
}

static inline ggml_backend_buffer_t ggml_cuda_tensor_base_buffer(const struct ggml_tensor * t) {
    const struct ggml_tensor * root = ggml_cuda_tensor_root(t);
    return root ? root->buffer : nullptr;
}

static inline uintptr_t ggml_cuda_range_end_clamped(uintptr_t start, size_t nbytes) {
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    return (start > max_u - nbytes) ? max_u : (start + nbytes);
}

// Returns true if two tensors overlap (or if either non-empty tensor lacks an allocated data pointer).
// Compares underlying root view_src base buffers and exact [data, data + nbytes) byte intervals.
static inline bool ggml_cuda_tensors_overlap_bytes(
        const struct ggml_tensor * a,
        size_t                     a_bytes,
        const struct ggml_tensor * b,
        size_t                     b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    if (!a->data || !b->data) {
        return true;
    }
    const ggml_backend_buffer_t a_buf = ggml_cuda_tensor_base_buffer(a);
    const ggml_backend_buffer_t b_buf = ggml_cuda_tensor_base_buffer(b);
    if (a_buf != nullptr && b_buf != nullptr && a_buf != b_buf) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = ggml_cuda_range_end_clamped(a0, a_bytes);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = ggml_cuda_range_end_clamped(b0, b_bytes);
    return a0 < b1 && b0 < a1;
}

static inline bool ggml_cuda_tensors_exact_inplace_bytes(
        const struct ggml_tensor * a,
        size_t                     a_bytes,
        const struct ggml_tensor * b,
        size_t                     b_bytes) {
    if (!a || !b || !a->data || !b->data || a_bytes == 0 || a_bytes != b_bytes) {
        return false;
    }
    const ggml_backend_buffer_t a_buf = ggml_cuda_tensor_base_buffer(a);
    const ggml_backend_buffer_t b_buf = ggml_cuda_tensor_base_buffer(b);
    if (a_buf != b_buf) {
        return false;
    }
    return (uintptr_t) a->data == (uintptr_t) b->data;
}

static inline bool ggml_cuda_tensor_is_f32_contiguous(const struct ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return false;
    }
    size_t expected = sizeof(float);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0) {
            return false;
        }
        if (d > 0 && t->ne[d] > 1 && t->nb[d] != expected) {
            return false;
        }
        expected *= (size_t) t->ne[d];
    }
    return true;
}

static inline bool ggml_cuda_tensors_same_shape(
        const struct ggml_tensor * a,
        const struct ggml_tensor * b) {
    return a && b &&
        a->ne[0] == b->ne[0] &&
        a->ne[1] == b->ne[1] &&
        a->ne[2] == b->ne[2] &&
        a->ne[3] == b->ne[3];
}

struct ggml_cuda_mul_mat_id_reduce_match {
    int                  raw_start = -1;
    int                  raw_count = 0;
    struct ggml_tensor * down      = nullptr;
    struct ggml_tensor * probs     = nullptr;
    struct ggml_tensor * prior     = nullptr;
    struct ggml_tensor * out       = nullptr;
};

// Matches:
//   down = MUL_MAT_ID(w, act, ids)            // [n_embd, k, T, 1], 2 <= k <= 64, 1 <= T <= mmid_max_batch
//   [weighted = MUL(down, probs)]             // optional, probs F32 [1, k, T, 1]
//   k * VIEW(weighted) + (k - 1) * ADD        // views-first (chain or tree) OR interleaved DFS order
//   [out = ADD(moe_out, prior)]               // optional trailing F32 [n_embd, T, 1, 1] contiguous add
//
// If the optional trailing ADD fails subgraph fusion or overlap checks, falls back cleanly
// to the base match ending at moe_out.
//
// Uses parameterized callbacks for type_size, blck_size, nbytes, src0_check, and
// can_fuse_subgraph_ext so the exact matcher compiles both inside ggml-cuda.cu and
// in standalone host unit tests without linking libggml.
template <
    typename TypeSizeFn,
    typename BlckSizeFn,
    typename NbytesFn,
    typename Src0ExtraBytesFn,
    typename CanFuseSubgraphExtFn>
static inline bool ggml_cuda_match_mul_mat_id_reduce_impl(
        const struct ggml_cgraph *           gf,
        int                                  raw_idx,
        int                                  mmid_max_batch,
        struct ggml_cuda_mul_mat_id_reduce_match * match,
        TypeSizeFn &&                        get_type_size,
        BlckSizeFn &&                        get_blck_size,
        NbytesFn &&                          get_nbytes,
        Src0ExtraBytesFn &&                  get_src0_span_bytes,
        CanFuseSubgraphExtFn &&              can_fuse_subgraph_ext) {
    if (!gf || raw_idx < 0 || raw_idx >= gf->n_nodes) {
        return false;
    }
    if (mmid_max_batch < 1) {
        return false;
    }
    if (mmid_max_batch > (int) GGML_CUDA_MMVQ_MAX_BATCH) {
        mmid_max_batch = (int) GGML_CUDA_MMVQ_MAX_BATCH;
    }

    const int             n_nodes = gf->n_nodes;
    struct ggml_tensor * const * nodes = gf->nodes;
    struct ggml_tensor *  down    = nodes[raw_idx];
    if (!down || down->op != GGML_OP_MUL_MAT_ID || down->view_src != nullptr ||
        (down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !ggml_cuda_tensor_is_f32_contiguous(down) ||
        down->ne[3] != 1) {
        return false;
    }

    const int64_t n_embd = down->ne[0];
    const int64_t k      = down->ne[1];
    const int64_t T      = down->ne[2];
    if (n_embd <= 0 || k < 2 || k > GGML_CUDA_MOE_REDUCE_MAX_EXPERTS ||
        T < 1 || T > mmid_max_batch) {
        return false;
    }

    const struct ggml_tensor * src0 = down->src[0];
    const struct ggml_tensor * src1 = down->src[1];
    const struct ggml_tensor * ids  = down->src[2];
    if (!src0 || !src1 || !ids) {
        return false;
    }

    if (!ggml_cuda_mmvq_type_supported(src0->type)) {
        return false;
    }
    const size_t  ts0 = get_type_size(src0->type);
    const int64_t bs0 = get_blck_size(src0->type);
    if (ts0 == 0 || bs0 <= 0) {
        return false;
    }
    if (src0->ne[0] <= 0 || (src0->ne[0] % bs0) != 0 ||
        src0->ne[1] != n_embd || src0->ne[2] <= 0 || src0->ne[3] != 1 ||
        src0->nb[0] != ts0 || (src0->nb[1] % ts0) != 0 || (src0->nb[2] % ts0) != 0) {
        return false;
    }
    // Ensure single-expert row*stride_row_x block index stays within signed 32-bit int
    // (expert offset itself is applied in 64-bit bytes).
    const size_t stride_row_x = src0->nb[1] / ts0;
    if ((uint64_t) n_embd > (uint64_t) std::numeric_limits<int32_t>::max() ||
        stride_row_x > (size_t) std::numeric_limits<int32_t>::max() ||
        (uint64_t) n_embd * (uint64_t) stride_row_x > (uint64_t) std::numeric_limits<int32_t>::max() ||
        (uint64_t) src0->ne[2] > (uint64_t) std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 ||
        src1->ne[0] != src0->ne[0] ||
        (uint64_t) src1->ne[0] > (uint64_t) std::numeric_limits<uint32_t>::max() - 512u ||
        (src1->ne[1] != k && src1->ne[1] != 1) ||
        src1->ne[2] != T || src1->ne[3] != 1 ||
        src1->nb[0] != sizeof(float) ||
        (src1->nb[1] % sizeof(float)) != 0 ||
        (src1->nb[2] % sizeof(float)) != 0 ||
        (src1->nb[3] % sizeof(float)) != 0) {
        return false;
    }

    if (ids->type != GGML_TYPE_I32 ||
        ids->ne[0] != k || ids->ne[1] != T || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) ||
        (ids->nb[1] % sizeof(int32_t)) != 0 ||
        (ids->nb[1] / sizeof(int32_t)) > (size_t) std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    int cur = raw_idx + 1;
    struct ggml_tensor * probs    = nullptr;
    struct ggml_tensor * weighted = down;

    if (cur < n_nodes && nodes[cur] && nodes[cur]->op == GGML_OP_MUL) {
        struct ggml_tensor * mul = nodes[cur];
        const bool d0 = (mul->src[0] == down && mul->src[1] != nullptr && mul->src[1] != down);
        const bool d1 = (mul->src[1] == down && mul->src[0] != nullptr && mul->src[0] != down);
        if (d0 || d1) {
            struct ggml_tensor * cand_probs = d0 ? mul->src[1] : mul->src[0];
            if (mul->view_src == nullptr &&
                ggml_cuda_tensor_is_f32_contiguous(mul) &&
                ggml_cuda_tensors_same_shape(mul, down) &&
                cand_probs->type == GGML_TYPE_F32 &&
                cand_probs->ne[0] == 1 &&
                cand_probs->ne[1] == k &&
                cand_probs->ne[2] == T &&
                cand_probs->ne[3] == 1 &&
                cand_probs->nb[0] == sizeof(float) &&
                (cand_probs->nb[1] % sizeof(float)) == 0 &&
                (cand_probs->nb[2] % sizeof(float)) == 0 &&
                (cand_probs->nb[1] / sizeof(float)) <= (size_t) std::numeric_limits<uint32_t>::max() &&
                (cand_probs->nb[2] / sizeof(float)) <= (size_t) std::numeric_limits<uint32_t>::max()) {
                probs    = cand_probs;
                weighted = mul;
                cur++;
            }
        }
    }

    const size_t expert_stride_bytes = weighted->nb[1];
    if (expert_stride_bytes == 0) {
        return false;
    }

    auto parse_view_idx = [&](const struct ggml_tensor * v, int & out_j) -> bool {
        if (!v ||
            v->op != GGML_OP_VIEW ||
            v->src[0] != weighted ||
            v->view_src != weighted ||
            v->type != GGML_TYPE_F32 ||
            v->ne[0] != n_embd ||
            v->ne[1] != T ||
            v->ne[2] != 1 ||
            v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) ||
            v->nb[1] != weighted->nb[2] ||
            (v->view_offs % expert_stride_bytes) != 0) {
            return false;
        }
        const size_t j = v->view_offs / expert_stride_bytes;
        if (j >= (size_t) k) {
            return false;
        }
        out_j = (int) j;
        return true;
    };

    auto valid_reduce_add = [&](const struct ggml_tensor * add) -> bool {
        return add != nullptr &&
            add->op == GGML_OP_ADD &&
            add->type == GGML_TYPE_F32 &&
            add->view_src == nullptr &&
            add->ne[0] == n_embd &&
            add->ne[1] == T &&
            add->ne[2] == 1 &&
            add->ne[3] == 1 &&
            add->nb[0] == sizeof(float) &&
            add->src[0] != nullptr &&
            add->src[1] != nullptr &&
            add->src[0] != add->src[1];
    };

    auto adds_pair = [](const struct ggml_tensor * add,
                        const struct ggml_tensor * a,
                        const struct ggml_tensor * b) -> bool {
        return (add->src[0] == a && add->src[1] == b) ||
               (add->src[1] == a && add->src[0] == b);
    };

    if (cur + (int) (2 * k - 1) > n_nodes) {
        return false;
    }

    int j0 = -1;
    int j1 = -1;
    if (!parse_view_idx(nodes[cur], j0) || !parse_view_idx(nodes[cur + 1], j1) || j0 == j1) {
        return false;
    }

    const uint64_t full_mask = (k == 64) ? ~uint64_t(0) : ((uint64_t(1) << k) - 1u);
    uint64_t seen_mask = (uint64_t(1) << j0) | (uint64_t(1) << j1);

    struct ggml_tensor * moe_out = nullptr;
    if (k == 2) {
        // Warmup safety: make sure there isn't a 3rd view of weighted immediately after.
        if (!valid_reduce_add(nodes[cur + 2]) || !adds_pair(nodes[cur + 2], nodes[cur], nodes[cur + 1])) {
            return false;
        }
        moe_out = nodes[cur + 2];
        cur += 3;
    } else if (nodes[cur + 2] && nodes[cur + 2]->op == GGML_OP_VIEW) {
        // Views-first order (build_moe_ffn): count consecutive views of weighted and verify n_views == k.
        int n_views = 0;
        while (cur + n_views < n_nodes &&
               nodes[cur + n_views] &&
               nodes[cur + n_views]->op == GGML_OP_VIEW &&
               nodes[cur + n_views]->src[0] == weighted) {
            n_views++;
        }
        if (n_views != (int) k) {
            return false;
        }

        const struct ggml_tensor * avail[GGML_CUDA_MOE_REDUCE_MAX_EXPERTS];
        avail[0] = nodes[cur];
        avail[1] = nodes[cur + 1];
        for (int v = 2; v < (int) k; ++v) {
            int jv = -1;
            if (!parse_view_idx(nodes[cur + v], jv)) {
                return false;
            }
            const uint64_t bit = uint64_t(1) << jv;
            if ((seen_mask & bit) != 0) {
                return false;
            }
            seen_mask |= bit;
            avail[v] = nodes[cur + v];
        }
        if (seen_mask != full_mask) {
            return false;
        }

        // Accept any binary reduction tree/chain consuming each of the k views exactly once.
        int n_avail = (int) k;
        for (int a = 0; a < (int) k - 1; ++a) {
            struct ggml_tensor * add = nodes[cur + (int) k + a];
            if (!valid_reduce_add(add)) {
                return false;
            }
            int idx_a = -1;
            int idx_b = -1;
            for (int u = 0; u < n_avail; ++u) {
                if (avail[u] == add->src[0]) {
                    idx_a = u;
                } else if (avail[u] == add->src[1]) {
                    idx_b = u;
                }
            }
            if (idx_a < 0 || idx_b < 0 || idx_a == idx_b) {
                return false;
            }
            const int lo = idx_a < idx_b ? idx_a : idx_b;
            const int hi = idx_a < idx_b ? idx_b : idx_a;
            avail[lo] = add;
            avail[hi] = avail[n_avail - 1];
            n_avail--;
        }
        if (n_avail != 1) {
            return false;
        }
        moe_out = nodes[cur + (int) (2 * k - 1) - 1];
        if (avail[0] != moe_out) {
            return false;
        }
        cur += (int) (2 * k - 1);
    } else if (nodes[cur + 2] && nodes[cur + 2]->op == GGML_OP_ADD) {
        // Interleaved DFS order: v0, v1, add1, v2, add2, ..., v_{k-1}, add_{k-1}.
        if (!valid_reduce_add(nodes[cur + 2]) || !adds_pair(nodes[cur + 2], nodes[cur], nodes[cur + 1])) {
            return false;
        }
        struct ggml_tensor * acc = nodes[cur + 2];
        for (int v = 2; v < (int) k; ++v) {
            struct ggml_tensor * vj   = nodes[cur + 2 * v - 1];
            struct ggml_tensor * addj = nodes[cur + 2 * v];
            int jv = -1;
            if (!parse_view_idx(vj, jv)) {
                return false;
            }
            const uint64_t bit = uint64_t(1) << jv;
            if ((seen_mask & bit) != 0) {
                return false;
            }
            seen_mask |= bit;
            if (!valid_reduce_add(addj) || !adds_pair(addj, acc, vj)) {
                return false;
            }
            acc = addj;
        }
        if (seen_mask != full_mask) {
            return false;
        }
        moe_out = acc;
        cur += (int) (2 * k - 1);
    } else {
        return false;
    }

    if (!moe_out || moe_out->view_src != nullptr || !ggml_cuda_tensor_is_f32_contiguous(moe_out) ||
        moe_out->ne[0] != n_embd || moe_out->ne[1] != T || moe_out->ne[2] != 1 || moe_out->ne[3] != 1) {
        return false;
    }

    const int base_count = cur - raw_idx;
    if (base_count < 4 || base_count > GGML_CUDA_MOE_REDUCE_MAX_NODES - 1) {
        return false;
    }

    int          idxs[GGML_CUDA_MOE_REDUCE_MAX_NODES];
    enum ggml_op ops[GGML_CUDA_MOE_REDUCE_MAX_NODES];
    for (int j = 0; j < base_count; ++j) {
        idxs[j] = raw_idx + j;
        ops[j]  = nodes[raw_idx + j]->op;
    }

    const size_t src0_bytes  = get_src0_span_bytes(src0);
    const size_t src1_bytes  = get_nbytes(src1);
    const size_t ids_bytes   = get_nbytes(ids);
    const size_t probs_bytes = probs ? get_nbytes(probs) : 0;

    auto out_overlaps_core_inputs = [&](const struct ggml_tensor * out_t, size_t out_bytes) -> bool {
        return ggml_cuda_tensors_overlap_bytes(out_t, out_bytes, src0, src0_bytes) ||
               ggml_cuda_tensors_overlap_bytes(out_t, out_bytes, src1, src1_bytes) ||
               ggml_cuda_tensors_overlap_bytes(out_t, out_bytes, ids, ids_bytes) ||
               (probs && ggml_cuda_tensors_overlap_bytes(out_t, out_bytes, probs, probs_bytes));
    };

    // First try extending with optional trailing ADD(moe_out, prior_tensor).
    if (cur < n_nodes && nodes[cur] && nodes[cur]->op == GGML_OP_ADD) {
        struct ggml_tensor * add = nodes[cur];
        const bool m0 = (add->src[0] == moe_out && add->src[1] != nullptr && add->src[1] != moe_out);
        const bool m1 = (add->src[1] == moe_out && add->src[0] != nullptr && add->src[0] != moe_out);
        if (m0 || m1) {
            struct ggml_tensor * prior = m0 ? add->src[1] : add->src[0];
            bool prior_in_subgraph = false;
            for (int j = 0; j < base_count; ++j) {
                if (nodes[raw_idx + j] == prior) {
                    prior_in_subgraph = true;
                    break;
                }
            }
            const bool view_ok = (add->view_src == nullptr ||
                                  add->view_src == prior ||
                                  add->view_src == moe_out);
            if (!prior_in_subgraph &&
                view_ok &&
                ggml_cuda_tensor_is_f32_contiguous(add) &&
                ggml_cuda_tensor_is_f32_contiguous(prior) &&
                ggml_cuda_tensors_same_shape(add, moe_out) &&
                ggml_cuda_tensors_same_shape(prior, moe_out)) {
                idxs[base_count] = cur;
                ops[base_count]  = GGML_OP_ADD;
                const int ext_count   = base_count + 1;
                const int ext_outs[1] = { cur };
                const size_t add_bytes   = get_nbytes(add);
                const size_t prior_bytes = get_nbytes(prior);
                const bool prior_ok =
                    !ggml_cuda_tensors_overlap_bytes(add, add_bytes, prior, prior_bytes) ||
                    ggml_cuda_tensors_exact_inplace_bytes(add, add_bytes, prior, prior_bytes);
                if (prior_ok &&
                    !out_overlaps_core_inputs(add, add_bytes) &&
                    can_fuse_subgraph_ext(gf, idxs, ext_count, ops, ext_outs, 1)) {
                    if (match) {
                        match->raw_start = raw_idx;
                        match->raw_count = ext_count;
                        match->down      = down;
                        match->probs     = probs;
                        match->prior     = prior;
                        match->out       = add;
                    }
                    return true;
                }
            }
        }
    }

    // Base match ending at moe_out (without trailing ADD).
    const int base_outs[1] = { cur - 1 };
    const size_t moe_out_bytes = get_nbytes(moe_out);
    if (out_overlaps_core_inputs(moe_out, moe_out_bytes)) {
        return false;
    }
    if (!can_fuse_subgraph_ext(gf, idxs, base_count, ops, base_outs, 1)) {
        return false;
    }

    if (match) {
        match->raw_start = raw_idx;
        match->raw_count = base_count;
        match->down      = down;
        match->probs     = probs;
        match->prior     = nullptr;
        match->out       = moe_out;
    }
    return true;
}
