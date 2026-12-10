#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <memory>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void set_commit(const commit_cb & cb) override { commit = cb; }

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // A state kept inside a ubatch (state_keep_at): the graph of the ubatch that goes past the requested place runs
    // the recurrence up to it and on from it, and copies the state there into the *_keep rows, so the
    // prompt is checkpointed there without ending a batch. Only where the model's graph does it (keep_supported).
    bool state_can_keep_at() const override;
    bool state_keep_at(llama_seq_id seq_id, llama_pos n_tokens) override;
    bool state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const override;
    void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const override;

    // Where the ubatch keeps the requested state: the number of its tokens before that place (1 .. n_seq_tokens), -1
    // if it keeps none (no request, another sequence, or a ubatch of several sequences).
    int64_t keep_index(const llama_ubatch & ubatch) const;

    // The kept state for (seq_id, n_tokens) is valid while the cells it is made of are what they were when the graph
    // kept it: the sequence's recurrent history up to n_tokens, and the attention cells of exactly positions
    // 0 .. n_tokens - 1 (llama_memory_hybrid::prefix_at_indices, which is also the check of the positions at the
    // place). A cell has one position for every sequence it holds (a copy shares them), so an operation changes the
    // kept state's cells when it changes that sequence's positions below its place, or when another sequence moves a
    // position of a cell the kept sequence shares from or to below it. Every operation that changes a sequence's
    // positions reports it to keep_changed(), the one place that applies this: a change to positions [p0, p1) of
    // seq_id (-1: every sequence), moved to start at q0 (p0 for a removal or a replacement), for the sequence itself;
    // keep_moved() for a cell another sequence moves (from llama_memory_hybrid::seq_add and seq_div for the attention
    // cells, here for a shared recurrent cell).
    void keep_changed(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos q0);
    // a cell of the kept sequence that another sequence moves from position `from` to `to`
    void keep_moved(llama_pos from, llama_pos to);

    struct keep_request {
        llama_seq_id seq_id   = -1;
        llama_pos    n_tokens = 0;
        bool         kept     = false; // a ubatch's graph writes it
    };
    keep_request keep;

    // per layer, one row each: the kept MTP hidden, PLE conv, GDN conv and recurrent states (allocated at the first request)
    std::vector<ggml_tensor *> h_keep;
    std::vector<ggml_tensor *> p_keep;
    std::vector<ggml_tensor *> r_keep;
    std::vector<ggml_tensor *> s_keep;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // States a sequence can roll back by, for the rows of a draft its verification rejects: each state tensor holds
    // 1 + n_rs_seq planes of `size` rows, plane j the state from j tokens before the last ubatch's end.
    uint32_t n_rs_seq = 0;

    // per sequence: the plane its next ubatch reads its state from (a rollback seq_rm made), 0 for the state itself
    std::vector<uint32_t> rs_idx;

    // whether a ubatch of this many tokens a sequence leaves the planes of its states behind (the graph writes them)
    bool keeps_planes(uint32_t n_seq_tokens) const {
        return n_rs_seq > 0 && n_seq_tokens >= 2 && n_seq_tokens <= 1 + n_rs_seq;
    }

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // tokens the state can still roll back by: the planes the last ubatch wrote, less the rollbacks since
        uint32_t  rs_max = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // What find_slot changes, kept whole: the cache holds one cell per sequence, so the copy is small. A ubatch
    // whose graph gets no memory is undone with it before anything reads its states. Saving may allocate,
    // restoring swaps the copy back and does not.
    struct metadata_undo {
        uint32_t head = 0;
        uint32_t used = 0;
        uint32_t n    = 0;
        int32_t  rs_z = -1;
        std::vector<mem_cell> cells;
        std::vector<uint32_t> rs_idx;
        keep_request keep;
    };

    std::unique_ptr<metadata_undo> save_metadata() const;
    void restore_metadata(metadata_undo & saved) noexcept;

    // per layer
    std::vector<ggml_tensor *> h_l; // the MTP head's blocks: the hidden state of a sequence's last position
    std::vector<ggml_tensor *> p_l;
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;

private:
    const llm_arch        arch;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // the graphs of the model keep a requested state inside a ubatch: the gated delta net layers of Qwen3-Next,
    // Qwen3.5, Qwen3.5-MoE, and Qwen4 (including PLE conv histories and MTP hidden states)
    bool keep_supported = false;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> keep_bufs;

    commit_cb commit;
    bool alloc_keep();

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;

    uint32_t n_mtp_states() const;
    bool     can_skip_mtp_state(uint32_t saved_n_mtp) const;

    void state_check_data(llama_state_format_reader & io, uint32_t cell_count) const;
    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
                          const std::vector<ggml_tensor *> & r, const std::vector<ggml_tensor *> & p,
                          const std::vector<ggml_tensor *> & h, const std::vector<ggml_tensor *> & s) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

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
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    // where the current ubatch keeps the requested state (llama_memory_recurrent::keep_index), -1 for none, and the
    // rows it keeps it in
    int64_t       get_keep() const;
    ggml_tensor * get_p_keep(int32_t il) const;
    ggml_tensor * get_h_keep(int32_t il) const;
    ggml_tensor * get_r_keep(int32_t il) const;
    ggml_tensor * get_s_keep(int32_t il) const;

    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_h_l(int32_t il) const;
    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;

    int32_t s_copy(int i) const;

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    std::unique_ptr<llama_memory_recurrent::metadata_undo> precompute_undo;

    int64_t keep_cur = -1; // the current ubatch's keep_index, taken when it is applied

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
