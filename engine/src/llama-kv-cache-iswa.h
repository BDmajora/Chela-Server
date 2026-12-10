#pragma once

#include "llama-kv-cache.h"

#include <vector>

//
// llama_kv_cache_iswa
//

// utilizes two instances of llama_kv_cache
//   the first instance is for the non-SWA layers of the model and the second instance is for the SWA layers

class llama_kv_cache_iswa : public llama_memory_i {
public:
    llama_kv_cache_iswa(
            const llama_model & model,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
                     uint32_t   n_pad,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    // same as above, but with explicit hparams instead of model.hparams (must outlive the cache)
    llama_kv_cache_iswa(
            const llama_model & model,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   swa_full,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
                     uint32_t   n_pad,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache_iswa() = default;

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
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown_dynamic_q8() const override;

    void set_commit(const commit_cb & commit) override {
        kv_base->set_commit(commit);
        kv_swa ->set_commit(commit);
    }
    bool set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) override {
        return kv_base->set_kv_spill(budget) &&
               kv_swa->set_kv_spill(budget);
    }
    bool can_spill() const override { return kv_base->can_spill() && kv_swa->can_spill(); }
    bool has_compressible_device_f16_layers() const override {
        return kv_base->has_compressible_device_f16_layers() || kv_swa->has_compressible_device_f16_layers();
    }
    bool compress_one_device_f16_layer() override {
        return kv_base->compress_one_device_f16_layer() || kv_swa->compress_one_device_f16_layer();
    }
    bool spill_one_device_layer() override {
        return kv_base->spill_one_device_layer() || kv_swa->spill_one_device_layer();
    }
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override {
        auto result = kv_base->kv_stage_bytes();
        for (const auto & [device, bytes] : kv_swa->kv_stage_bytes()) {
            result[device] = std::max(result[device], bytes);
        }
        return result;
    }
    uint32_t max_context_cells() const override {
        uint32_t limit = kv_base->max_context_cells();
        const uint32_t swa_limit = kv_swa->max_context_cells();
        if (swa_full || swa_limit < kv_swa->get_size_max()) {
            limit = std::min(limit, swa_limit);
        }
        return limit;
    }
    bool cells_short(uint32_t n_tokens) const override {
        return kv_base->cells_short(n_tokens) || kv_swa->cells_short(n_tokens);
    }
    bool reserve_cells(uint32_t n_tokens) override {
        return kv_base->reserve_cells(n_tokens) && kv_swa->reserve_cells(n_tokens);
    }
    bool fit_cells(uint32_t n_tokens) override {
        return kv_base->fit_cells(n_tokens) && kv_swa->fit_cells(n_tokens);
    }
    bool get_can_grow() const override {
        return kv_base->get_can_grow() && kv_swa->get_can_grow();
    }
    uint32_t get_generation() const override {
        return kv_base->get_generation() + kv_swa->get_generation();
    }

    // state write/load

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t state_write_at_align() const override;
    bool     state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const override;
    void     state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const override;
    llama_pos state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const override;

    //
    // llama_kv_cache_iswa specific API
    //

    llama_kv_cache * get_base() const;
    llama_kv_cache * get_swa () const;

private:
    // the first position that the last position before n_tokens attends to in the SWA layers
    llama_pos window_start(llama_pos n_tokens) const;

    const llama_hparams & hparams;

    const bool unified;
    const bool swa_full;

    std::unique_ptr<llama_kv_cache> kv_base;
    std::unique_ptr<llama_kv_cache> kv_swa;
};

class llama_kv_cache_iswa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_iswa_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv);

    // used to create an update context
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_iswa_context(
            llama_kv_cache_iswa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_iswa_context();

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
    bool                 is_kv_tensor_host_pinned(const ggml_tensor * t) const override;

    //
    // llama_kv_cache_iswa_context specific API
    //

    const llama_kv_cache_context * get_base() const;
    const llama_kv_cache_context * get_swa()  const;

private:
    //llama_kv_cache_iswa * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_base;
    const llama_memory_context_ptr ctx_swa;

    const llama_memory_status status;
};
