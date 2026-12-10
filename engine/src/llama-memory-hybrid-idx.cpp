// SPDX-License-Identifier: MIT
// Ported from llama.cpp 2e0d86bebc.
#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                 uint32_t   n_rs_seq) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, offload, unified,
        filter_attn, filter_recr, llama_kv_cache::n_grow_default, n_rs_seq),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token slots and the pooled key side by side
        // (qwen4exp: key | pooled = 2, glm5-next: key | gate | pooled = 3)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // an MLA cache keeps no V tensors, and the indexer reads none
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        // The indexer reads half rows of its cache (raw key | pooled key) back through get_rows, and
        // TurboQuant blocks are rotated across 128 padded values, so they cannot be split or gathered.
        // The attention cache keeps the TurboQuant type; this small single-head cache uses a plain one.
        const auto idx_type = [&](ggml_type type) {
            if (type != GGML_TYPE_TURBO2_0 && type != GGML_TYPE_TURBO3_0 && type != GGML_TYPE_TURBO4_0) {
                return type;
            }
            const ggml_type plain = model.hparams.indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0) == 0
                ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            LLAMA_LOG_INFO("%s: indexer KV cache uses %s instead of %s\n", __func__,
                    ggml_type_name(plain), ggml_type_name(type));
            return plain;
        };
        const ggml_type type_k_idx = idx_type(type_k);
        const ggml_type type_v_idx = idx_type(type_v);

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        // The indexer takes the attention cache's cells (mirrored slot layouts), so it holds at least as many: it grows
        // with the attention cache (idx_follow), and holds every cell from the start when that cache does.
        return new llama_kv_cache(
            model, hparams_idx, type_k_idx, type_v_idx, v_trans, offload, unified,
            kv_size, n_seq_max, n_pad, n_swa, swa_type,
            filter_idx, nullptr, "idx_",
            get_mem_attn()->get_can_grow() ? llama_kv_cache::n_grow_default : 0);
    }()) {
    GGML_ASSERT(!mem_idx || mem_idx->get_size() >= get_mem_attn()->get_size());
}

void llama_memory_hybrid_idx::set_commit(const commit_cb & commit) {
    llama_memory_hybrid::set_commit(commit);
    if (mem_idx) {
        mem_idx->set_commit(commit);
    }
}

bool llama_memory_hybrid_idx::set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) {
    return llama_memory_hybrid::set_kv_spill(budget) &&
           (!mem_idx || mem_idx->set_kv_spill(std::move(budget)));
}

std::map<ggml_backend_dev_t, size_t> llama_memory_hybrid_idx::kv_stage_bytes() const {
    auto result = llama_memory_hybrid::kv_stage_bytes();
    if (mem_idx) {
        for (const auto & [device, bytes] : mem_idx->kv_stage_bytes()) {
            result[device] += bytes;
        }
    }
    return result;
}

uint32_t llama_memory_hybrid_idx::max_context_cells() const {
    return std::min(llama_memory_hybrid::max_context_cells(),
                    mem_idx ? mem_idx->max_context_cells() : UINT32_MAX);
}

bool llama_memory_hybrid_idx::cells_short(uint32_t n_tokens) const {
    return llama_memory_hybrid::cells_short(n_tokens) || (mem_idx && mem_idx->cells_short(n_tokens));
}

bool llama_memory_hybrid_idx::reserve_cells(uint32_t n_tokens) {
    if (!mem_idx) {
        return llama_memory_hybrid::reserve_cells(n_tokens);
    }
    // Grow the smaller hot indexer cache first so shared VRAM stays preferentially with it
    // before bulky attention layers spill, rolling back if attention growth fails.
    const uint32_t needed = std::max(get_mem_attn()->max_stream_used(), mem_idx->max_stream_used()) + n_tokens;
    if (!mem_idx->grow_cells(needed)) {
        return false;
    }
    if (!get_mem_attn()->grow_cells(needed)) {
        mem_idx->trim_cells(get_mem_attn()->get_size());
        return false;
    }
    return idx_follow();
}

bool llama_memory_hybrid_idx::fit_cells(uint32_t n_tokens) {
    if (!mem_idx) {
        return llama_memory_hybrid::fit_cells(n_tokens);
    }
    const uint32_t needed = std::max(get_mem_attn()->max_stream_used(), mem_idx->max_stream_used()) + n_tokens;
    // Trim both caches before growing so freed memory is available to the shared spill budget.
    mem_idx->trim_cells(needed);
    get_mem_attn()->trim_cells(needed);
    // Re-check promotion of the hot indexer cache after attention trim freed room.
    mem_idx->trim_cells(needed);
    if (!mem_idx->grow_cells(needed)) {
        return false;
    }
    if (!get_mem_attn()->grow_cells(needed)) {
        mem_idx->trim_cells(get_mem_attn()->get_size());
        return false;
    }
    return idx_follow();
}

bool llama_memory_hybrid_idx::get_can_grow() const {
    return llama_memory_hybrid::get_can_grow() && (!mem_idx || mem_idx->get_can_grow());
}

uint32_t llama_memory_hybrid_idx::get_generation() const {
    return llama_memory_hybrid::get_generation() + (mem_idx ? mem_idx->get_generation() : 0);
}

// The indexer holds the cells the attention cache holds, cell j one token in both: grown to them, and the ones past them
// given back. Without memory for its growth, the attention cache gives back the cells it just took, which hold nothing.
bool llama_memory_hybrid_idx::idx_follow(bool restoring) {
    if (!mem_idx) {
        return true;
    }
    const uint32_t n = get_mem_attn()->get_size();
    mem_idx->trim_cells(n);
    if (mem_idx->grow_cells(n, restoring)) {
        return true;
    }
    get_mem_attn()->trim_cells(mem_idx->get_size());
    return false;
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                ubatch = balloc.split_equal(n_ubatch, !unified);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_i * llama_memory_hybrid_idx::get_mem_mtp() {
    return get_mem_attn();
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // the destination gets the source's cells, rep rows included: the source keeps its pooled keys,
        // the destination rebuilds its layout and re-pools into the rows of its own grouping
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown_dynamic_q8() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown_dynamic_q8();
    if (mb.empty()) {
        return {};
    }

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    llama_memory_hybrid::state_admit(rows, dest);
    if (rows.count(mem_idx.get()) && !idx_follow(true)) {
        throw llama_state_capacity_error("no memory for the indexer cache's cells");
    }
}

void llama_memory_hybrid_idx::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_check(io, flags);
    if (mem_idx && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_idx->state_check(io, flags);
    }
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the attention cache, so it uses the same PARTIAL_ONLY gate.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (mem_idx) {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
    llama_memory_hybrid::state_write_at(io, seq_id, flags, n_tokens);
    // The indexer suffix mirrors the attention cells included in the prefix.
    if (mem_idx && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_idx->state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), n_tokens - 1);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (mem_idx) {
                // the attention restore may have grown its cells, which the mirrored layout points into
                if (!idx_follow(true)) {
                    throw llama_state_capacity_error("no memory for the indexer cache's cells");
                }
                mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
                // a restore that rewrites cells does it behind the pool layout's back
                if (!sinfos_attn.empty()) {
                    mem_idx_stale_set(seq_id, 0);
                }
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->seq_rm(seq_id, -1, -1);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->seq_rm(seq_id, -1, -1);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
// Pool k of a sequence is cells[k*kpool, (k + 1)*kpool): consecutive cells in sequence order, whatever their positions.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // position and stream local cell pairs, sorted by position
        std::vector<uint32_t> pools;                       // pool start indices when indexer_kpool_by_order is false
        size_t j_next = 0;

        uint32_t n_pool(uint32_t kpool, bool by_order = true) const {
            return by_order ? (uint32_t) (cells.size() / kpool) : (uint32_t) pools.size();
        }
        size_t pool_offset(uint32_t pi, uint32_t kpool, bool by_order) const {
            return by_order ? (size_t) pi * kpool : (size_t) pools[pi];
        }
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;

    // scratch generation-tagged rep occupancy table for large pad_cell fallbacks in set_input_kpool
    mutable std::vector<uint32_t> pad_rep_gen;
    mutable uint32_t              pad_gen = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
    bool     prefix_mask = false;
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// The rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

void llama_memory_hybrid_idx::kpool_layout_drop() noexcept {
    if (!kpool_lay) { return; }
    for (auto & sq : kpool_lay->seqs) {
        sq.cells.clear();
        sq.pools.clear();
        sq.j_next = 0;
    }
    kpool_lay->n_pool_real = 0;
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools follow the sequence order, so the layout survives a plain append.
// A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const bool     by_order    = get_kpool_by_order();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        if (mem_idx_stale[s] == POS_CLEAN && !sq.cells.empty() && !sp.empty() &&
                sq.pos_min == sp.begin()->first) {
            for (auto it = sp.upper_bound(sq.cells.back()); it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
        }

        // the appended tail accounts for every cell only if nothing before it was dropped, but an edit can
        // regroup a sequence without changing its cell count, so a stale sequence must rebuild regardless
        if (sq.cells.size() != sp.size() || mem_idx_stale[s] != POS_CLEAN) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        if (!by_order) {
            size_t j = sq.j_next;
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
            sq.j_next = j;
        }

        lay.n_pool_real += sq.n_pool(kpool, by_order);
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        // the reserved graph is sized for every pool the cache can hold
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr : mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)),
    // sequence edits force the touched positions to re-pool
    mem_idx_stale_batch(mem->mem_idx_stale_get()) {}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // clear only after a successful ubatch
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

// the indexer cache is published with the attention and the recurrent cache, and apply() extends the pool layout
bool llama_memory_hybrid_idx_context::save_precompute() {
    const bool base = llama_memory_hybrid_context::save_precompute();
    const bool idx  = !ctx_idx || ctx_idx->save_precompute();
    return base && idx;
}

bool llama_memory_hybrid_idx_context::restore_precompute() noexcept {
    if (mem != nullptr && mem->get_mem_idx() != nullptr) { mem->kpool_layout_drop(); }
    const bool idx  = !ctx_idx || ctx_idx->restore_precompute();
    const bool base = llama_memory_hybrid_context::restore_precompute();
    return base && idx;
}

void llama_memory_hybrid_idx_context::discard_precompute() noexcept {
    llama_memory_hybrid_context::discard_precompute();
    if (ctx_idx) { ctx_idx->discard_precompute(); }
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // extend the pool layout with this ubatch's cells, then pick what it must re-pool
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    return ctx_idx ? llama_memory_status_combine(llama_memory_hybrid_context::get_status(), ctx_idx->get_status())
                   : llama_memory_hybrid_context::get_status();
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // derived from mem instead of being cached
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (qwen4exp: key, glm5-next: key | gate), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // pool indices can refer to other streams, so the views cover the whole storage
    keys   = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_keys(ggml_tensor * idxs) const {
    GGML_ASSERT(keys->ne[0] == pooled->ne[0]);
    return ggml_get_rows(ctx, keys, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    GGML_ASSERT(keys->ne[0] == 2*pooled->ne[0]);
    return ggml_get_rows(ctx, keys, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// sizes only, used by the full cache context so get_n_kpool() works during graph reserve
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto &   lay      = mem->kpool_layout_get();
    const uint32_t kpool    = mem->get_kpool();
    const bool     by_order = mem->get_kpool_by_order();

    uint32_t active_pool_seqs = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (lay.seqs[s].n_pool(kpool, by_order) > 0) {
            ++active_pool_seqs;
        }
    }

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;
    st.prefix_mask = by_order && active_pool_seqs <= 1;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's raw key into its idx cache row, its pooled slot zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid raw keys, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx      = mem->get_mem_idx();
    const uint32_t kv_size  = idx->get_size();
    const uint32_t kpool    = mem->get_kpool();
    const bool     by_order = mem->get_kpool_by_order();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.prefix_mask = by_order;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, uint32_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pool_offset(k, kpool, by_order) + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const uint32_t n_pool = sq.n_pool(kpool, by_order);
        pool_start[s] = ip;
        ip += n_pool;

        // a sequence edit invalidates only pools ending after the edited position
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        // the pool ends are sorted, as the cells are
        uint32_t k = 0;
        while (k < n_pool && sq.cells[sq.pool_offset(k, kpool, by_order) + kpool - 1].first < stale_from) {
            ++k;
        }
        for (; k < n_pool; ++k) {
            mark(s, k);
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const auto &   sinfo = sinfos_kpool[i_cur];
    const uint32_t n_tps = (uint32_t) sinfo.size();

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (pool_start[ubatch.seq_id[i][0]] != 0) {
            st.prefix_mask = false;
        }
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo.idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((uint32_t) (r / kpool) < sq.n_pool(kpool, true)) {
                    mark(s, (uint32_t) (r / kpool));
                }
            } else {
                auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                        [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
                if (it != sq.pools.begin()) {
                    --it;
                    if (p <= sq.cells[*it + kpool - 1].first) {
                        mark(s, (uint32_t) (it - sq.pools.begin()));
                    }
                }
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_real);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::get_kpool_prefix_mask() const {
    return kpool_cur().prefix_mask;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, const llama_ubatch * ubatch) const {
    set_input_kpool(pool_cells, pool_idxs, pool_mask, nullptr, tail_idxs, new_pool_idxs, new_pool_rep, nullptr, ubatch, sel_mask);
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * pool_visible,
        ggml_tensor * tail_idxs, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
        const llama_ubatch * ubatch, ggml_tensor * sel_mask) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT((pool_mask != nullptr) != (pool_visible != nullptr));
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(pool_idxs->buffer));
    GGML_ASSERT(pool_mask == nullptr || ggml_backend_buffer_is_host_accessible(pool_mask->buffer));
    GGML_ASSERT(pool_visible == nullptr || ggml_backend_buffer_is_host_accessible(pool_visible->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(tail_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_pos == nullptr || ggml_backend_buffer_is_host_accessible(new_pool_pos->buffer));
    GGML_ASSERT(pool_mask == nullptr || pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(pool_visible == nullptr || pool_visible->type == GGML_TYPE_I32);

    const uint32_t kpool    = mem->get_kpool();
    const bool     by_order = mem->get_kpool_by_order();
    const uint32_t n_kv     = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_real));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask == nullptr || (pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens));
    GGML_ASSERT(pool_visible == nullptr || (st.prefix_mask && pool_visible->ne[0] == (int64_t) n_tokens));
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    GGML_ASSERT(new_pool_pos == nullptr || new_pool_pos->ne[0] == 4*(int64_t) n_new_g);

    const uint32_t kv_size     = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // sequences present in this ubatch, pools of absent sequences must fall on the scatter sentinel row
    std::array<uint8_t, LLAMA_MAX_SEQ> seq_in_ub{};
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0;
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::array<uint32_t, LLAMA_MAX_SEQ> seq_pool_start{};
    std::vector<llama_pos> pool_end;
    if (!by_order) {
        pool_end.reserve(st.n_pool_real);
    }
    uint32_t n_pool_real = 0;

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // Track which low cell indices [0, 64) are live pool reps so padded decode entries find free cells in O(1).
    uint64_t used_low = 0;

    uint32_t i_new = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = n_pool_real;

        const bool inert = n_stream_kv > 1 && !seq_in_ub[s];
        const uint32_t sq_n_pool = sq.n_pool(kpool, by_order);

        for (uint32_t pi = 0; pi < sq_n_pool; ++pi) {
            const size_t   j  = sq.pool_offset(pi, kpool, by_order);
            const uint32_t ip = n_pool_real++;
            GGML_ASSERT(ip + 1 < n_pool);

            // the pooled key lives in the last member's row
            const uint32_t rep   = sq.cells[j + kpool - 1].second;
            const int64_t  rep_g = gcell(sq, rep);
            pcell[ip] = (int32_t) rep_g;
            if ((uint64_t) rep_g < 64u) {
                used_low |= (uint64_t(1) << rep_g);
            }

            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = inert ? sentinel : (int32_t) sq.cells[j + k].second;
            }
            if (!by_order) {
                pool_end.push_back(sq.cells[j + kpool - 1].first);
            }

            if (st.is_new[ip] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = rep_g;
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member; read ext from the
                    // mirrored attention cache (mem_idx disables rope_type so it does not serialize 2D ext)
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_attn()->get_cells(sq.strm).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }
        }
    }
    GGML_ASSERT(i_new == n_new);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        const int64_t total_cells = (int64_t) kv_size * n_stream_kv;
        const int64_t low_limit   = std::min<int64_t>(64, total_cells);
        uint32_t i = n_new;
        for (int64_t pad_cell = 0; pad_cell < low_limit && i < n_new_g; ++pad_cell) {
            if ((used_low & (uint64_t(1) << pad_cell)) == 0) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
                }
                nrep[i] = pad_cell;
                ++i;
            }
        }
        if (i < n_new_g) {
            // Fallback for large n_new_g - n_new or dense low cells: O(n_pool_real) generation-tagged table, no sort.
            if (lay.pad_rep_gen.size() < (size_t) total_cells) {
                lay.pad_rep_gen.resize((size_t) total_cells, 0);
            }
            if (++lay.pad_gen == 0) {
                std::fill(lay.pad_rep_gen.begin(), lay.pad_rep_gen.end(), 0);
                lay.pad_gen = 1;
            }
            const uint32_t pgen = lay.pad_gen;
            for (uint32_t ip = 0; ip < n_pool_real; ++ip) {
                lay.pad_rep_gen[(size_t) pcell[ip]] = pgen;
            }
            int64_t pad_cell = low_limit;
            for (; i < n_new_g; ++i, ++pad_cell) {
                while (pad_cell < total_cells && lay.pad_rep_gen[(size_t) pad_cell] == pgen) {
                    ++pad_cell;
                }
                GGML_ASSERT(pad_cell < total_cells);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
                }
                nrep[i] = pad_cell;
            }
        }
    }

    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    if (pool_visible != nullptr) {
        int32_t * vis = (int32_t *) pool_visible->data;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            GGML_ASSERT(seq_pool_start[s] == 0);
            const uint32_t nv = std::min(lay.seqs[s].n_pool(kpool), (uint32_t) ((rank[i] + 1)/kpool));
            vis[i] = (int32_t) nv;
        }
    } else {
        const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

        ggml_fp16_t * data = (ggml_fp16_t *) pool_mask->data;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            ggml_fp16_t * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t sq_n_pool = lay.seqs[s].n_pool(kpool, by_order);
            const uint32_t nv = by_order
                ? std::min(sq_n_pool, (uint32_t) ((rank[i] + 1)/kpool))
                : (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p0 + sq_n_pool, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                      grow + (size_t) nvc*kpool,   0.0f);
                std::fill(grow + (size_t) nvc*kpool, grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const auto &    sq = lay.seqs[ubatch->seq_id[i][0]];
        const llama_pos p  = ubatch->pos[i];

        const uint32_t n_tail = by_order
            ? (uint32_t) ((rank[i] + 1) % kpool)
            : (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                cell = (int32_t) sq.cells[rank[i] - k].second;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
