// SPDX-License-Identifier: MIT
#pragma once

#include "llama-kv-cache.h"

#include <memory>
#include <vector>

//
// llama_kv_cache_dsa
//

// Ported from ggml-org/llama.cpp src/llama-kv-cache-dsa.h (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Utilizes two instances of llama_kv_cache:
// - the first instance is for caching key tensors of the model,
// - the second instance is for caching lightning indexer key tensors.

class llama_kv_cache_dsa : public llama_memory_i {
public:
    llama_kv_cache_dsa(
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
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache_dsa() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // fork: forward dynamic KV growth and spill hooks while keeping kv_mla and kv_lid cell-aligned
    void set_commit(const commit_cb & commit) override;
    bool set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) override;
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override;
    uint32_t max_context_cells() const override;
    bool can_spill() const override;
    bool spill_one_device_layer() override;
    bool cells_short(uint32_t n_tokens) const override;
    bool reserve_cells(uint32_t n_tokens) override;
    bool fit_cells(uint32_t n_tokens) override;
    bool get_can_grow() const override;
    uint32_t get_generation() const override;

    // state write/load

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;
    void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const override;

    //
    // llama_kv_cache_dsa specific API
    //

    llama_kv_cache * get_mla() const;
    llama_kv_cache * get_lid() const;

private:
    // fork: keep indexer cache size locked to MLA cache size
    bool lid_follow(bool restoring = false);
    void state_drop(llama_seq_id seq_id);

    // we keep indexer KV cache hparams instance here as llama_kv_cache stores only reference to it
    llama_hparams hparams_lid;
    const uint32_t n_stream = 1;

    std::unique_ptr<llama_kv_cache> kv_mla;
    std::unique_ptr<llama_kv_cache> kv_lid;
};

class llama_kv_cache_dsa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_kv_cache_dsa_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_kv_cache_dsa_context(llama_kv_cache_dsa * kv);

    // used to create an update context
    llama_kv_cache_dsa_context(
            llama_kv_cache_dsa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_dsa_context(
            llama_kv_cache_dsa * kv,
            slot_info_vec_t sinfos_mla,
            slot_info_vec_t sinfos_lid,
            std::vector<llama_ubatch> ubatches);

    ~llama_kv_cache_dsa_context() override;

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    bool save_precompute() override;
    bool restore_precompute() noexcept override;
    void discard_precompute() noexcept override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_dsa_context specific API
    //

    const llama_kv_cache_context * get_mla() const;
    const llama_kv_cache_context * get_lid() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_mla;
    const llama_memory_context_ptr ctx_lid;

    const llama_memory_status status;
};
