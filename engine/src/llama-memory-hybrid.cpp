#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

#include <limits>
#include <stdexcept>

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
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
                 uint32_t   attn_n_grow,
                 uint32_t   n_rs_seq) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_pad,
        n_swa,
        swa_type,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recurrent(il); }
            : filter_attn,
        nullptr,
        "",
        attn_n_grow
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recurrent(il); }
            : filter_recr
    )) {}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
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
                const bool unified = (mem_attn->get_n_stream() == 1);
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
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift != 0) {
        keep_cells_moved(seq_id, p0, p1, [shift](llama_pos pos) { return pos + shift; });
    }
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d != 1) {
        keep_cells_moved(seq_id, p0, p1, [d](llama_pos pos) { return pos / d; });
    }
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

// Another sequence's positions [p0, p1) moved: the attention cells it shares with the kept sequence move for that one
// too (a cell has one position). The kept sequence's own positions go to llama_memory_recurrent::keep_changed. Other
// operations of another sequence leave the kept sequence's cells as they are: a removal takes only that sequence off
// a shared cell, a copy into it shares the cells without changing them, and its decodes take free cells.
void llama_memory_hybrid::keep_cells_moved(llama_seq_id seq_id, llama_pos p0, llama_pos p1,
                                           const std::function<llama_pos(llama_pos)> & to) {
    const llama_seq_id kept = mem_recr->keep.seq_id;
    if (kept < 0 || seq_id < 0 || seq_id == kept) {
        return;
    }
    p0 = std::max<llama_pos>(p0, 0);
    p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;
    const llama_kv_cells & cells = mem_attn->get_cells(seq_id);
    for (uint32_t i = 0; i < cells.size() && mem_recr->keep.seq_id >= 0; ++i) {
        if (cells.is_empty(i) || !cells.seq_has(i, seq_id) || !cells.seq_has(i, kept)) {
            continue;
        }
        const llama_pos pos = cells.pos_get(i);
        if (p0 <= pos && pos < p1) {
            mem_recr->keep_moved(pos, to(pos));
        }
    }
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown_dynamic_q8() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown_dynamic_q8();
    if (mb.empty()) {
        return {};
    }
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    mem_attn->state_admit(rows, dest);
    mem_recr->state_admit(rows, dest);
}

void llama_memory_hybrid::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_check(io, flags);
    }
    mem_recr->state_check(io, flags);
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_write(io, seq_id, flags);
    }
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_read(io, seq_id, flags);
    }
    mem_recr->state_read(io, seq_id, flags);
}

bool llama_memory_hybrid::state_can_keep_at() const {
    return mem_recr->state_can_keep_at();
}

bool llama_memory_hybrid::state_keep_at(llama_seq_id seq_id, llama_pos n_tokens) {
    return mem_recr->state_keep_at(seq_id, n_tokens);
}

bool llama_memory_hybrid::state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const {
    // the recurrent memory's state after n_tokens (its current state, or the one it kept and no operation changed
    // since: llama_memory_recurrent::keep_changed), with the attention cells of the same tokens
    return seq_id >= 0 && n_tokens <= mem_attn->seq_pos_max(seq_id) + 1 && mem_recr->state_can_write_at(seq_id, n_tokens) &&
           prefix_at_indices(seq_id, n_tokens);
}

// The recurrent state is the one after position n_tokens - 1 and the attention half the cells below n_tokens: both are
// the sequence's first n_tokens tokens only where the attention cells below n_tokens are positions 0 .. n_tokens - 1,
// one each (M-RoPE positions can jump, and an image's repeat).
bool llama_memory_hybrid::prefix_at_indices(llama_seq_id seq_id, llama_pos n_tokens) const {
    const auto & cells = mem_attn->get_cells(seq_id).seq_pos_get(seq_id);
    llama_pos expected = 0;
    for (auto it = cells.begin(); it != cells.end() && it->first < n_tokens; ++it, ++expected) {
        if (it->first != expected) {
            return false;
        }
    }
    return expected == n_tokens;
}

void llama_memory_hybrid::state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
    if (!state_can_write_at(seq_id, n_tokens)) {
        throw std::runtime_error("the hybrid memory cannot save this earlier state of the sequence");
    }
    // Keep the layout of state_write(), including only the requested prefix of the attention cache.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_attn->state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), n_tokens - 1);
    }
    mem_recr->state_write_at(io, seq_id, flags, n_tokens);
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

// apply() publishes the attention and the recurrent cache together, so the undo covers both
bool llama_memory_hybrid_context::save_precompute() {
    const bool attn = ctx_attn->save_precompute();
    const bool recr = ctx_recr->save_precompute();
    return attn && recr;
}

bool llama_memory_hybrid_context::restore_precompute() noexcept {
    const bool recr = ctx_recr->restore_precompute();
    const bool attn = ctx_attn->restore_precompute();
    return attn && recr;
}

void llama_memory_hybrid_context::discard_precompute() noexcept {
    ctx_attn->discard_precompute();
    ctx_recr->discard_precompute();
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

bool llama_memory_hybrid_context::is_kv_tensor_host_pinned(const ggml_tensor * t) const {
    return ctx_attn != nullptr && ctx_attn->is_kv_tensor_host_pinned(t);
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
