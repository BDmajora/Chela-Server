// SPDX-License-Identifier: MIT
#include "llama-kv-cache-dsa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <numeric>

//
// llama_kv_cache_dsa
//

// Ported from ggml-org/llama.cpp src/llama-kv-cache-dsa.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Fork adaptations are marked "fork:".

llama_kv_cache_dsa::llama_kv_cache_dsa(
        const llama_model & model,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
    const layer_filter_cb & filter_mla,
    const layer_filter_cb & filter_lid,
    const  layer_reuse_cb & reuse) :
    hparams_lid(model.hparams), n_stream(unified ? 1 : n_seq_max) {

    LLAMA_LOG_INFO("%s: creating main KV cache, size = %u cells\n", __func__, kv_size);

    kv_mla = std::make_unique<llama_kv_cache>(
            model, model.hparams, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max, n_pad,
            n_swa, swa_type, filter_mla, reuse);

    // we use llama_kv_cache for caching indexer keys
    // by hand-tweaking some hparams we fool it to create
    // indexer key cache tensors with correct dimensions
    // https://github.com/ggml-org/llama.cpp/pull/21149#discussion_r3015940823

    // DSA lightning indexer uses MQA with single key head
    std::fill(hparams_lid.n_head_kv_arr.begin(), hparams_lid.n_head_kv_arr.end(), 1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;

    // a pooled indexer caches the value and the gate of each token, the pooled key is built from them in the graph
    // the cached rows carry no position, the pooled key is rotated in the graph, so a K-shift must leave them alone
    if (model.hparams.indexer_kpool > 0) {
        hparams_lid.n_embd_head_k_full *= 2;
        std::fill(hparams_lid.rope_pattern.begin(), hparams_lid.rope_pattern.end(), 0);
    }

    // KV sharing applies to the MLA cache only, each indexer owns its keys
    std::iota(hparams_lid.kv_source_impl.begin(), hparams_lid.kv_source_impl.end(), 0);

    LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

    // fork: tag tensor names with "lid_" and match kv_mla's grow capability so cell indices remain aligned
    kv_lid = std::make_unique<llama_kv_cache>(
            model, hparams_lid, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max, n_pad,
            n_swa, swa_type, filter_lid, nullptr, "lid_",
            kv_mla->get_can_grow() ? llama_kv_cache::n_grow_default : 0);

    GGML_ASSERT(kv_lid->get_size() == kv_mla->get_size());
}

void llama_kv_cache_dsa::clear(bool data) {
    kv_mla->clear(data);
    kv_lid->clear(data);
}

bool llama_kv_cache_dsa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_mla->seq_rm(seq_id, p0, p1);
    res = res & kv_lid->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_kv_cache_dsa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_mla->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_lid->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_dsa::seq_keep(llama_seq_id seq_id) {
    kv_mla->seq_keep(seq_id);
    kv_lid->seq_keep(seq_id);
}

void llama_kv_cache_dsa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_mla->seq_add(seq_id, p0, p1, shift);
    kv_lid->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_dsa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_mla->seq_div(seq_id, p0, p1, d);
    kv_lid->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_dsa::seq_pos_min(llama_seq_id seq_id) const {
    return kv_mla->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_dsa::seq_pos_max(llama_seq_id seq_id) const {
    return kv_mla->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_mla->memory_breakdown();
    for (const auto & buft_size : kv_lid->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_kv_cache_dsa::set_commit(const commit_cb & commit) {
    kv_mla->set_commit(commit);
    kv_lid->set_commit(commit);
}

bool llama_kv_cache_dsa::set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) {
    return kv_mla->set_kv_spill(budget) &&
           kv_lid->set_kv_spill(std::move(budget));
}

std::map<ggml_backend_dev_t, size_t> llama_kv_cache_dsa::kv_stage_bytes() const {
    auto result = kv_mla->kv_stage_bytes();
    for (const auto & [device, bytes] : kv_lid->kv_stage_bytes()) {
        result[device] += bytes;
    }
    return result;
}

uint32_t llama_kv_cache_dsa::max_context_cells() const {
    return std::min(kv_mla->max_context_cells(), kv_lid->max_context_cells());
}

bool llama_kv_cache_dsa::can_spill() const {
    return kv_mla->can_spill() && kv_lid->can_spill();
}

bool llama_kv_cache_dsa::spill_one_device_layer() {
    // Evict bulky MLA layers before touching the smaller hot indexer cache.
    return kv_mla->spill_one_device_layer() || kv_lid->spill_one_device_layer();
}

bool llama_kv_cache_dsa::cells_short(uint32_t n_tokens) const {
    return kv_mla->cells_short(n_tokens) || kv_lid->cells_short(n_tokens);
}

bool llama_kv_cache_dsa::lid_follow(bool restoring) {
    const uint32_t n = kv_mla->get_size();
    kv_lid->trim_cells(n);
    if (kv_lid->grow_cells(n, restoring)) {
        return true;
    }
    kv_mla->trim_cells(kv_lid->get_size());
    return false;
}

bool llama_kv_cache_dsa::reserve_cells(uint32_t n_tokens) {
    const uint32_t needed = std::max(kv_mla->max_stream_used(), kv_lid->max_stream_used()) + n_tokens;
    if (!kv_lid->grow_cells(needed)) {
        return false;
    }
    if (!kv_mla->grow_cells(needed)) {
        kv_lid->trim_cells(kv_mla->get_size());
        return false;
    }
    return lid_follow();
}

bool llama_kv_cache_dsa::fit_cells(uint32_t n_tokens) {
    const uint32_t needed = std::max(kv_mla->max_stream_used(), kv_lid->max_stream_used()) + n_tokens;
    kv_lid->trim_cells(needed);
    kv_mla->trim_cells(needed);
    kv_lid->trim_cells(needed);
    if (!kv_lid->grow_cells(needed)) {
        return false;
    }
    if (!kv_mla->grow_cells(needed)) {
        kv_lid->trim_cells(kv_mla->get_size());
        return false;
    }
    return lid_follow();
}

bool llama_kv_cache_dsa::get_can_grow() const {
    return kv_mla->get_can_grow() && kv_lid->get_can_grow();
}

uint32_t llama_kv_cache_dsa::get_generation() const {
    return kv_mla->get_generation() + kv_lid->get_generation();
}

llama_memory_context_ptr llama_kv_cache_dsa::init_batch(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        bool embd_all) {
    GGML_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            // fork: split_equal takes 2 args in this tree (no n_keep_tail parameter)
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_mla->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        // fork: mirror MLA slot layout verbatim so cell indices stay aligned across both caches
        auto sinfos_lid = sinfos_mla;

        return std::make_unique<llama_kv_cache_dsa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_dsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_dsa::init_full() {
    return std::make_unique<llama_kv_cache_dsa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_dsa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsa_context>(this, lctx, optimize);
}

bool llama_kv_cache_dsa::get_can_shift() const {
    // fork: per-model indexer RoPE type/offset and NoPE layers are not yet wired into
    // llama_kv_cache::build_rope_shift (upstream PR #31683); disable shift to prevent corruption
    return false;
}

void llama_kv_cache_dsa::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    kv_mla->state_check(io, flags);
    kv_lid->state_check(io, flags);
}

void llama_kv_cache_dsa::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    kv_mla->state_admit(rows, dest);
    kv_lid->state_admit(rows, dest);
    if (rows.count(kv_lid.get()) && !lid_follow(true)) {
        throw llama_state_capacity_error("no memory for the indexer cache's cells");
    }
}

void llama_kv_cache_dsa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    kv_mla->state_write(io, seq_id, flags);
    kv_lid->state_write(io, seq_id, flags);
}

void llama_kv_cache_dsa::state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
    kv_mla->state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), n_tokens - 1);
    kv_lid->state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), n_tokens - 1);
}

void llama_kv_cache_dsa::state_drop(llama_seq_id seq_id) {
    if (seq_id < 0) {
        clear(true);
        return;
    }
    kv_mla->seq_rm(seq_id, -1, -1);
    kv_lid->seq_rm(seq_id, -1, -1);
}

void llama_kv_cache_dsa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // fork: restore kv_lid using kv_mla's chosen slot layout (matching llama_memory_hybrid_idx)
    llama_kv_cache::slot_info_vec_t sinfos_mla;

    try {
        kv_mla->state_read_sinfo(io, seq_id, flags, &sinfos_mla, nullptr);
        if (!lid_follow(true)) {
            throw llama_state_capacity_error("no memory for the indexer cache's cells");
        }
        kv_lid->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_mla);
    } catch (...) {
        // the MLA part may already be restored - undo both so a failed restore leaves nothing behind
        state_drop(seq_id);
        throw;
    }
}

llama_kv_cache * llama_kv_cache_dsa::get_mla() const {
    return kv_mla.get();
}

llama_kv_cache * llama_kv_cache_dsa::get_lid() const {
    return kv_lid.get();
}

//
// llama_kv_cache_dsa_context
//

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv) :
    ctx_mla(kv->get_mla()->init_full()),
    ctx_lid(kv->get_lid()->init_full()),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_mla(kv->get_mla()->init_update(lctx, optimize)),
    ctx_lid(kv->get_lid()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv,
        slot_info_vec_t sinfos_mla,
        slot_info_vec_t sinfos_lid,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_mla(new llama_kv_cache_context(kv->get_mla(), std::move(sinfos_mla), this->ubatches)),
    ctx_lid(new llama_kv_cache_context(kv->get_lid(), std::move(sinfos_lid), this->ubatches)),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

llama_kv_cache_dsa_context::~llama_kv_cache_dsa_context() = default;

bool llama_kv_cache_dsa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_mla->next();
    ctx_lid->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_dsa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_mla->apply();
    res = res & ctx_lid->apply();

    return res;
}

bool llama_kv_cache_dsa_context::save_precompute() {
    const bool mla = ctx_mla->save_precompute();
    const bool lid = ctx_lid->save_precompute();
    return mla && lid;
}

bool llama_kv_cache_dsa_context::restore_precompute() noexcept {
    const bool lid = ctx_lid->restore_precompute();
    const bool mla = ctx_mla->restore_precompute();
    return mla && lid;
}

void llama_kv_cache_dsa_context::discard_precompute() noexcept {
    ctx_mla->discard_precompute();
    ctx_lid->discard_precompute();
}

llama_memory_status llama_kv_cache_dsa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_mla() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_mla.get());
}

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_lid() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_lid.get());
}
