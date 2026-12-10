// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "moe-fusion.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

static constexpr size_t  GGML_CUDA_ACT_QUANT_REUSE_MAX_SLOTS      = 4;
static constexpr size_t  GGML_CUDA_ACT_QUANT_REUSE_MAX_SLAB_BYTES = 512 * 1024; // 512 KiB hard cap
static constexpr size_t  GGML_CUDA_ACT_QUANT_POOL_ALIGN           = 128;        // matches ggml_cuda_pool_alloc_size
static constexpr int64_t GGML_CUDA_ACT_QUANT_ROW_PADDING          = 512;        // matches MATRIX_ROW_PADDING
static constexpr int64_t GGML_CUDA_ACT_QUANT_QK8_1                = 32;         // matches QK8_1
static constexpr size_t  GGML_CUDA_ACT_QUANT_BLOCK_Q8_1_BYTES     = 36;         // matches sizeof(block_q8_1)

static inline size_t ggml_cuda_act_quant_align_bytes(size_t size) {
    return (size + (GGML_CUDA_ACT_QUANT_POOL_ALIGN - 1u)) & ~(GGML_CUDA_ACT_QUANT_POOL_ALIGN - 1u);
}

static inline int64_t ggml_cuda_act_quant_pad_row(int64_t ne10) {
    const int64_t rem = ne10 % GGML_CUDA_ACT_QUANT_ROW_PADDING;
    return rem == 0 ? ne10 : (ne10 + (GGML_CUDA_ACT_QUANT_ROW_PADDING - rem));
}

// Canonical reshape-aware stride signature for F32 row-major quantization.
// Any two shapes whose rows r in [0, total_rows) lie at identical offsets x[r * row_stride]
// produce the exact same signature (e.g. [K, T, 1, 1], [K, 1, T, 1], [K, 1, 1, T], [K, 2, 2, 1]).
struct ggml_cuda_act_quant_stride_sig {
    bool    uniform_rows     = false;
    size_t  row_stride_bytes = 0;
    int64_t ne1              = 0;
    int64_t ne2              = 0;
    size_t  nb1              = 0;
    size_t  nb2              = 0;
    size_t  nb3              = 0;

    bool operator==(const ggml_cuda_act_quant_stride_sig & o) const {
        return uniform_rows == o.uniform_rows &&
            row_stride_bytes == o.row_stride_bytes &&
            ne1 == o.ne1 && ne2 == o.ne2 &&
            nb1 == o.nb1 && nb2 == o.nb2 && nb3 == o.nb3;
    }
};

struct ggml_cuda_act_quant_logical_key {
    const struct ggml_tensor *     root        = nullptr;
    size_t                         view_offs   = 0;
    int64_t                        ne10        = 0;
    int64_t                        total_rows  = 0;
    int64_t                        ne10_padded = 0;
    ggml_cuda_act_quant_stride_sig stride;

    bool operator==(const ggml_cuda_act_quant_logical_key & o) const {
        return root == o.root &&
            view_offs == o.view_offs &&
            ne10 == o.ne10 &&
            total_rows == o.total_rows &&
            ne10_padded == o.ne10_padded &&
            stride == o.stride;
    }
};

struct ggml_cuda_act_quant_mem_key {
    ggml_backend_buffer_t          base_buf    = nullptr;
    const void *                   src_data    = nullptr;
    int64_t                        ne10        = 0;
    int64_t                        total_rows  = 0;
    int64_t                        ne10_padded = 0;
    ggml_cuda_act_quant_stride_sig stride;

    bool operator==(const ggml_cuda_act_quant_mem_key & o) const {
        return base_buf == o.base_buf &&
            src_data == o.src_data &&
            ne10 == o.ne10 &&
            total_rows == o.total_rows &&
            ne10_padded == o.ne10_padded &&
            stride == o.stride;
    }
};

static inline bool ggml_cuda_act_quant_make_keys(
        const struct ggml_tensor *        src,
        ggml_cuda_act_quant_logical_key * out_logical,
        ggml_cuda_act_quant_mem_key *     out_mem,
        size_t *                          out_q8_1_bytes,
        size_t *                          out_src_span_bytes) {
    if (!src || src->type != GGML_TYPE_F32 || src->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t ne10 = src->ne[0];
    const int64_t ne11 = src->ne[1];
    const int64_t ne12 = src->ne[2];
    const int64_t ne13 = src->ne[3];
    if (ne10 <= 0 || ne11 <= 0 || ne12 <= 0 || ne13 <= 0) {
        return false;
    }
    if (ne11 > GGML_CUDA_MMVQ_MAX_BATCH ||
        ne12 > GGML_CUDA_MMVQ_MAX_BATCH ||
        ne13 > GGML_CUDA_MMVQ_MAX_BATCH) {
        return false;
    }
    const int64_t total_rows = ne11 * ne12 * ne13;
    if (total_rows < 1 || total_rows > GGML_CUDA_MMVQ_MAX_BATCH) {
        return false;
    }

    ggml_cuda_act_quant_stride_sig sig{};
    bool   uniform = true;
    bool   have_row_stride = false;
    size_t row_stride_bytes = (size_t) ne10 * sizeof(float);
    size_t expected_next = 0;
    size_t span_bytes = (size_t) ne10 * sizeof(float);

    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] <= 1) {
            continue;
        }
        if ((src->nb[d] % sizeof(float)) != 0) {
            return false;
        }
        span_bytes += (size_t) (src->ne[d] - 1) * src->nb[d];
        if (uniform) {
            if (!have_row_stride) {
                row_stride_bytes = src->nb[d];
                have_row_stride = true;
            } else if (src->nb[d] != expected_next) {
                uniform = false;
            }
            expected_next = src->nb[d] * (size_t) src->ne[d];
        }
    }

    if (uniform) {
        sig.uniform_rows     = true;
        sig.row_stride_bytes = row_stride_bytes;
    } else {
        sig.uniform_rows = false;
        sig.ne1 = ne11;
        sig.ne2 = ne12;
        sig.nb1 = ne11 > 1 ? src->nb[1] : 0;
        sig.nb2 = ne12 > 1 ? src->nb[2] : 0;
        sig.nb3 = ne13 > 1 ? src->nb[3] : 0;
    }

    if (ne10 > std::numeric_limits<int64_t>::max() - GGML_CUDA_ACT_QUANT_ROW_PADDING) {
        return false;
    }
    const int64_t ne10_padded = ggml_cuda_act_quant_pad_row(ne10);
    const uint64_t n_blocks = (uint64_t) total_rows * (uint64_t) (ne10_padded / GGML_CUDA_ACT_QUANT_QK8_1);
    if (n_blocks > std::numeric_limits<size_t>::max() / GGML_CUDA_ACT_QUANT_BLOCK_Q8_1_BYTES) {
        return false;
    }
    const size_t q8_1_bytes = (size_t) (n_blocks * GGML_CUDA_ACT_QUANT_BLOCK_Q8_1_BYTES);

    size_t view_offs = 0;
    const struct ggml_tensor * root = ggml_cuda_tensor_root(src, &view_offs);

    if (out_logical) {
        out_logical->root        = root;
        out_logical->view_offs   = view_offs;
        out_logical->ne10        = ne10;
        out_logical->total_rows  = total_rows;
        out_logical->ne10_padded = ne10_padded;
        out_logical->stride      = sig;
    }
    if (out_mem) {
        out_mem->base_buf    = root ? root->buffer : nullptr;
        out_mem->src_data    = src->data;
        out_mem->ne10        = ne10;
        out_mem->total_rows  = total_rows;
        out_mem->ne10_padded = ne10_padded;
        out_mem->stride      = sig;
    }
    if (out_q8_1_bytes) {
        *out_q8_1_bytes = q8_1_bytes;
    }
    if (out_src_span_bytes) {
        *out_src_span_bytes = span_bytes;
    }
    return true;
}

struct ggml_cuda_act_quant_candidate {
    ggml_cuda_act_quant_logical_key key;
    size_t                          aligned_bytes = 0;
    uint32_t                        use_count     = 0;
    bool                            need_sum      = false;
};

static inline size_t ggml_cuda_act_quant_hash_logical_key(const ggml_cuda_act_quant_logical_key & k) {
    size_t h = (size_t) (uintptr_t) k.root;
    h ^= (k.view_offs + 0x9e3779b9u + (h << 6) + (h >> 2));
    h ^= ((size_t) k.ne10 + 0x9e3779b9u + (h << 6) + (h >> 2));
    h ^= ((size_t) k.total_rows + 0x9e3779b9u + (h << 6) + (h >> 2));
    h ^= (k.stride.row_stride_bytes + 0x9e3779b9u + (h << 6) + (h >> 2));
    return h;
}

struct ggml_cuda_act_quant_slab_plan {
    std::vector<ggml_cuda_act_quant_candidate> candidates; // filtered to use_count >= 2 && fits in slab
    std::vector<int32_t>                       buckets;    // power-of-two open-addressing index table
    size_t num_slots   = 0;
    size_t slot_stride = 0;
    size_t slab_bytes  = 0;

    const ggml_cuda_act_quant_candidate * find(const ggml_cuda_act_quant_logical_key & key) const {
        if (candidates.empty() || buckets.empty()) {
            return nullptr;
        }
        const size_t mask = buckets.size() - 1;
        size_t b = ggml_cuda_act_quant_hash_logical_key(key) & mask;
        while (buckets[b] != -1) {
            const ggml_cuda_act_quant_candidate & c = candidates[(size_t) buckets[b]];
            if (c.key == key) {
                return &c;
            }
            b = (b + 1) & mask;
        }
        return nullptr;
    }
};

// Deterministic, order-invariant, data-pointer-independent pre-scan so graph_reserve()
// (where compute tensor data pointers are still null) and graph_compute() always compute
// the exact same slab_bytes.
template <typename GetMmidMaxBatchFn, typename IsSplitBufFn>
static inline void ggml_cuda_act_quant_build_plan(
        const struct ggml_cgraph *      cgraph,
        ggml_cuda_act_quant_slab_plan & plan,
        GetMmidMaxBatchFn &&            get_mmid_max_batch,
        IsSplitBufFn &&                 is_split_buf,
        bool                            keep_candidates = true) {
    plan.candidates.clear();
    plan.buckets.clear();
    plan.num_slots   = 0;
    plan.slot_stride = 0;
    plan.slab_bytes  = 0;

    if (!cgraph || cgraph->n_nodes <= 1) {
        return;
    }

    // Small flat hash table keyed by (root, view_offs, ne10, total_rows) to keep pre-scan O(n_nodes).
    std::vector<ggml_cuda_act_quant_candidate> seen;
    seen.reserve(64);

    // Open-addressing index table (size power-of-two, resized when load > 50%).
    std::vector<int32_t> buckets(128, -1);

    auto rehash = [&]() {
        const size_t new_cap = buckets.size() * 2;
        buckets.assign(new_cap, -1);
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < seen.size(); ++i) {
            size_t b = ggml_cuda_act_quant_hash_logical_key(seen[i].key) & mask;
            while (buckets[b] != -1) {
                b = (b + 1) & mask;
            }
            buckets[b] = (int32_t) i;
        }
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (!node || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        if (node->type != GGML_TYPE_F32) {
            continue;
        }
        const struct ggml_tensor * src0 = node->src[0];
        const struct ggml_tensor * src1 = node->src[1];
        if (!src0 || !src1 || !ggml_cuda_mmvq_type_supported(src0->type)) {
            continue;
        }
        if (src0->buffer && is_split_buf(src0->buffer)) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            if (src1->ne[1] > GGML_CUDA_MMVQ_MAX_BATCH) {
                continue;
            }
        } else {
            const int mmid_max = get_mmid_max_batch(src0->type);
            if (node->ne[2] < 1 || node->ne[2] > GGML_CUDA_MMVQ_MAX_BATCH || node->ne[2] > mmid_max) {
                continue;
            }
        }

        ggml_cuda_act_quant_logical_key lkey{};
        size_t q8_1_bytes = 0;
        if (!ggml_cuda_act_quant_make_keys(src1, &lkey, nullptr, &q8_1_bytes, nullptr)) {
            continue;
        }
        const size_t aligned = ggml_cuda_act_quant_align_bytes(q8_1_bytes);
        if (aligned == 0 || aligned > GGML_CUDA_ACT_QUANT_REUSE_MAX_SLAB_BYTES) {
            continue;
        }

        const bool need_sum = ggml_cuda_q8_1_type_needs_sum(src0->type);

        if ((seen.size() + 1) * 2 > buckets.size()) {
            rehash();
        }
        const size_t mask = buckets.size() - 1;
        size_t b = ggml_cuda_act_quant_hash_logical_key(lkey) & mask;
        int32_t found = -1;
        while (buckets[b] != -1) {
            const int32_t idx = buckets[b];
            if (seen[(size_t) idx].key == lkey) {
                found = idx;
                break;
            }
            b = (b + 1) & mask;
        }
        if (found >= 0) {
            seen[(size_t) found].use_count++;
            seen[(size_t) found].need_sum = seen[(size_t) found].need_sum || need_sum;
        } else {
            ggml_cuda_act_quant_candidate cand{};
            cand.key           = lkey;
            cand.aligned_bytes = aligned;
            cand.use_count     = 1;
            cand.need_sum      = need_sum;
            buckets[b] = (int32_t) seen.size();
            seen.push_back(cand);
        }
    }

    size_t n_multi = 0;
    size_t max_cand_bytes = 0;
    for (const auto & c : seen) {
        if (c.use_count >= 2) {
            n_multi++;
            if (c.aligned_bytes > max_cand_bytes) {
                max_cand_bytes = c.aligned_bytes;
            }
        }
    }

    if (n_multi == 0 || max_cand_bytes == 0) {
        return;
    }

    const size_t max_fit = GGML_CUDA_ACT_QUANT_REUSE_MAX_SLAB_BYTES / max_cand_bytes;
    plan.num_slots   = std::min(GGML_CUDA_ACT_QUANT_REUSE_MAX_SLOTS, std::min(n_multi, max_fit));
    plan.slot_stride = max_cand_bytes;
    plan.slab_bytes  = plan.num_slots * plan.slot_stride;

    if (keep_candidates && plan.num_slots > 0) {
        plan.candidates.reserve(n_multi);
        size_t bcap = 16;
        while (bcap < n_multi * 2) {
            bcap *= 2;
        }
        plan.buckets.assign(bcap, -1);
        const size_t bmask = bcap - 1;
        for (const auto & c : seen) {
            if (c.use_count >= 2 && c.aligned_bytes <= plan.slot_stride) {
                const int32_t idx = (int32_t) plan.candidates.size();
                plan.candidates.push_back(c);
                size_t b = ggml_cuda_act_quant_hash_logical_key(c.key) & bmask;
                while (plan.buckets[b] != -1) {
                    b = (b + 1) & bmask;
                }
                plan.buckets[b] = idx;
            }
        }
    }
}

struct ggml_cuda_act_quant_slot {
    bool                        valid     = false;
    ggml_cuda_act_quant_mem_key mem_key;
    uintptr_t                   src_start = 0;
    uintptr_t                   src_end   = 0;
    size_t                      size      = 0;
    bool                        has_sum   = false;
    uint64_t                    last_used = 0;
    void *                      ptr       = nullptr;
};

struct ggml_cuda_act_quant_cache {
    ggml_cuda_act_quant_slab_plan plan;
    std::array<ggml_cuda_act_quant_slot, GGML_CUDA_ACT_QUANT_REUSE_MAX_SLOTS> slots{};
    size_t   active_count = 0;
    uint64_t clock        = 0;
    char *   slab_base    = nullptr;

    void reset() {
        plan.candidates.clear();
        plan.buckets.clear();
        plan.num_slots   = 0;
        plan.slot_stride = 0;
        plan.slab_bytes  = 0;
        for (auto & s : slots) {
            s = ggml_cuda_act_quant_slot{};
        }
        active_count = 0;
        clock        = 0;
        slab_base    = nullptr;
    }

    void bind_slab(void * base) {
        slab_base = static_cast<char *>(base);
        active_count = 0;
        clock = 0;
        for (size_t i = 0; i < GGML_CUDA_ACT_QUANT_REUSE_MAX_SLOTS; ++i) {
            slots[i] = ggml_cuda_act_quant_slot{};
            if (slab_base != nullptr && i < plan.num_slots) {
                slots[i].ptr = slab_base + i * plan.slot_stride;
            }
        }
    }

    // Attempts to acquire a cached slot for F32 tensor `src`.
    // Returns nullptr if no slab is bound, `src` does not fit, or `src` is a single-use miss.
    void * acquire(
            const struct ggml_tensor * src,
            size_t                     size,
            bool                       req_need_sum,
            bool &                     hit,
            bool &                     quantize_with_sum) {
        hit = false;
        quantize_with_sum = req_need_sum;
        if (!slab_base || plan.num_slots == 0 || !src || !src->data ||
            size == 0 || size > plan.slot_stride) {
            return nullptr;
        }

        ggml_cuda_act_quant_logical_key lkey{};
        ggml_cuda_act_quant_mem_key     mkey{};
        size_t expected_q8_bytes = 0;
        size_t src_span_bytes    = 0;
        if (!ggml_cuda_act_quant_make_keys(src, &lkey, &mkey, &expected_q8_bytes, &src_span_bytes)) {
            return nullptr;
        }
        if (expected_q8_bytes != size || src_span_bytes == 0) {
            return nullptr;
        }

        // 1. Check live slots by exact physical memory key first (covers reshapes and any aliases).
        for (size_t i = 0; i < plan.num_slots; ++i) {
            auto & s = slots[i];
            if (s.valid && s.size == size && s.mem_key == mkey) {
                s.last_used = ++clock;
                if (s.has_sum || !req_need_sum) {
                    hit = true;
                    quantize_with_sum = s.has_sum;
                    return s.ptr;
                }
                // Upgrade existing slot in-place to include ds.y sum (defensive fallback).
                s.has_sum = true;
                hit = false;
                quantize_with_sum = true;
                return s.ptr;
            }
        }

        // 2. Only insert multi-use candidates from the pre-scan so single-use ops never evict hot slots.
        const ggml_cuda_act_quant_candidate * cand = plan.find(lkey);
        if (!cand) {
            return nullptr;
        }

        // 3. Choose an empty slot if available; otherwise evict least-recently-used slot.
        size_t victim = 0;
        bool found_empty = false;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < plan.num_slots; ++i) {
            if (!slots[i].valid) {
                victim = i;
                found_empty = true;
                break;
            }
            if (slots[i].last_used < oldest) {
                oldest = slots[i].last_used;
                victim = i;
            }
        }

        auto & s = slots[victim];
        if (!found_empty) {
            // Reusing a valid slot keeps active_count unchanged.
        } else {
            active_count++;
        }
        const uintptr_t start = (uintptr_t) src->data;
        s.valid     = true;
        s.mem_key   = mkey;
        s.src_start = start;
        s.src_end   = ggml_cuda_range_end_clamped(start, src_span_bytes);
        s.size      = size;
        s.has_sum   = cand->need_sum || req_need_sum;
        s.last_used = ++clock;

        hit = false;
        quantize_with_sum = s.has_sum;
        return s.ptr;
    }

    void invalidate_bytes(ggml_backend_buffer_t w_buf, uintptr_t w_start, uintptr_t w_end) {
        if (active_count == 0 || w_start >= w_end) {
            return;
        }
        for (size_t i = 0; i < plan.num_slots; ++i) {
            auto & s = slots[i];
            if (!s.valid) {
                continue;
            }
            if (w_buf != nullptr && s.mem_key.base_buf != nullptr && w_buf != s.mem_key.base_buf) {
                continue;
            }
            if (s.src_start < w_end && w_start < s.src_end) {
                s.valid = false;
                active_count--;
            }
        }
    }

    void invalidate_tensor_bytes(const struct ggml_tensor * t, size_t nbytes) {
        if (active_count == 0 || !t || !t->data || nbytes == 0) {
            return;
        }
        const ggml_backend_buffer_t buf = ggml_cuda_tensor_base_buffer(t);
        const uintptr_t start = (uintptr_t) t->data;
        invalidate_bytes(buf, start, ggml_cuda_range_end_clamped(start, nbytes));
    }

    template <typename GetNbytesFn, typename GetComputeAllocSizeFn>
    void invalidate_node_writes(
            const struct ggml_tensor * node,
            GetNbytesFn &&             get_nbytes,
            GetComputeAllocSizeFn &&   get_compute_alloc_size) {
        if (active_count == 0 || !node) {
            return;
        }
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                return;
            default:
                break;
        }

        // Standard destination write (covers both out-of-place and in-place view_src outputs).
        invalidate_tensor_bytes(node, get_nbytes(node));

        // Additional ops in ggml-cuda that mutate src operand buffers directly.
        switch (node->op) {
            case GGML_OP_CPY:
                if (node->src[1]) {
                    invalidate_tensor_bytes(node->src[1], get_nbytes(node->src[1]));
                }
                break;
            case GGML_OP_GATED_DELTA_NET:
                if (node->src[5]) {
                    invalidate_tensor_bytes(node->src[5], get_nbytes(node->src[5]));
                }
                if (node->src[6]) {
                    invalidate_tensor_bytes(node->src[6], get_nbytes(node->src[6]));
                }
                break;
            case GGML_OP_OPT_STEP_ADAMW:
                if (node->src[0]) {
                    invalidate_tensor_bytes(node->src[0], get_nbytes(node->src[0]));
                }
                if (node->src[2]) {
                    invalidate_tensor_bytes(node->src[2], get_nbytes(node->src[2]));
                }
                if (node->src[3]) {
                    invalidate_tensor_bytes(node->src[3], get_nbytes(node->src[3]));
                }
                break;
            case GGML_OP_OPT_STEP_SGD:
                if (node->src[0]) {
                    invalidate_tensor_bytes(node->src[0], get_nbytes(node->src[0]));
                }
                break;
            case GGML_OP_SET:
            case GGML_OP_ACC:
            case GGML_OP_FILL:
                if (node->view_src) {
                    invalidate_tensor_bytes(node->view_src, get_nbytes(node->view_src));
                }
                if (node->src[0] && node->view_src == node->src[0]) {
                    invalidate_tensor_bytes(node->src[0], get_nbytes(node->src[0]));
                }
                break;
            case GGML_OP_SET_ROWS:
                if (node->view_src) {
                    invalidate_tensor_bytes(node->view_src, get_nbytes(node->view_src));
                }
                break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
                if (node->src[0] && !node->src[0]->view_src && node->src[0]->data) {
                    const size_t data_bytes  = get_nbytes(node->src[0]);
                    const size_t alloc_bytes = get_compute_alloc_size(node->src[0]);
                    if (alloc_bytes > data_bytes) {
                        const uintptr_t pad_start = ggml_cuda_range_end_clamped((uintptr_t) node->src[0]->data, data_bytes);
                        const uintptr_t pad_end   = ggml_cuda_range_end_clamped((uintptr_t) node->src[0]->data, alloc_bytes);
                        invalidate_bytes(ggml_cuda_tensor_base_buffer(node->src[0]), pad_start, pad_end);
                    }
                }
                break;
            default:
                break;
        }
    }
};
