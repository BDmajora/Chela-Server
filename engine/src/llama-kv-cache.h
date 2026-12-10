#pragma once

#include "ssd/kv-backing.h"

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

// The device's buffer type whose buffers hold memory for a prefix of their addresses, grown and shrunk at its end
// (ggml_backend_dev_buffer_type_growable): null where it has none.
ggml_backend_buffer_type_t llama_kv_growable_buft(ggml_backend_dev_t dev);

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // The cells a cache allocates at a time as it is used (n_grow); 0 allocates all of them at once.
    static constexpr uint32_t n_grow_default = 8192;

    llama_kv_cache(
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
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
              const char * name_tag = "",
                 uint32_t   n_grow = n_grow_default,
       ggml_backend_dev_t   dev_override = nullptr);

    // same as above, but with explicit hparams instead of model.hparams
    // note: the cache keeps a reference to hparams, so it must outlive the cache
    //       (e.g. DSV4 passes per-sub-cache copies owned by llama_kv_cache_dsv4)
    llama_kv_cache(
            const llama_model & model,
          const llama_hparams & hparams,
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
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
              const char * name_tag = "",
                 uint32_t   n_grow = n_grow_default,
       ggml_backend_dev_t   dev_override = nullptr,
                 uint32_t   cell_ratio = 1);

    ~llama_kv_cache();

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

    enum class kv_tier : uint8_t {
        RESIDENT, // layer's original home growable buffer (VRAM / UMA / CPU)
        HOST,     // spilled from discrete GPU to growable Host RAM buffer
        SSD,      // spilled to private mmap backing file in spill_directory
    };

    void set_commit(const commit_cb & commit) override;
    bool set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) override;
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override;
    uint32_t max_context_cells() const override;
    // a cache that grows (or would, sized with no_alloc) can spill layers as it grows past memory
    bool can_spill() const override { return get_can_grow(); }
    bool has_compressible_device_f16_layers() const override;
    bool compress_one_device_f16_layer() override;
    bool spill_one_device_layer() override;
    bool get_can_grow() const override;
    bool cells_short(uint32_t n_tokens) const override;
    bool reserve_cells(uint32_t n_tokens) override;
    bool fit_cells(uint32_t n_tokens) override;
    uint32_t get_generation() const override;

    // layer residency inspection (for telemetry and tests)
    kv_tier  get_layer_tier(int32_t il) const;
    uint32_t get_n_layers_in_tier(kv_tier tier) const;
    bool     is_tensor_host_pinned(const ggml_tensor * t) const noexcept;
    bool     has_ssd_backing() const;
    bool     ssd_backing_direct_io() const;
    bool     ssd_backing_nocache() const;
    bool     ssd_backing_page_cache_allowed() const;
    void     set_ssd_page_cache_allowed(bool allow, bool evict_on_disable = true) noexcept;
    size_t   ssd_backing_alignment() const;
    size_t   ssd_active_bytes() const noexcept;
    ssd::kv_backing::io_stats ssd_backing_stats() const noexcept;
    void     evict_ssd_pages(bool flush_dirty = false) const noexcept;
    static bool has_ssd_backing_for_budget(const llama_kv_spill_budget * budget) noexcept;
    static size_t ssd_active_bytes_for_budget(const llama_kv_spill_budget * budget) noexcept;
    static bool set_ssd_page_cache_allowed_for_budget(
            llama_kv_spill_budget * budget, bool allow, bool evict_on_disable = true) noexcept;
    static void evict_ssd_clean_pages_threadsafe_for_budget(const llama_kv_spill_budget * budget) noexcept;
    static void evict_ssd_pages_for_budget(const llama_kv_spill_budget * budget, bool flush_dirty = false) noexcept;
    static ggml_backend_kv_direct_reader make_kv_direct_reader(const llama_kv_spill_budget * budget) noexcept;
    bool     is_layer_quantized(int32_t il) const;
    uint32_t get_n_layers_quantized() const;
    bool     get_can_dynamic_q8() const;
    ggml_type get_layer_type_k(int32_t il) const;
    ggml_type get_layer_type_v(int32_t il) const;

    // whether every stream holding n cells needs more than it has allocated
    bool needs_cells(uint32_t n) const;
    // the largest used cell count across streams
    uint32_t max_stream_used() const;
    // allocates n cells a stream (rounded up to n_grow, at most get_size_max()); false when there is no memory for them
    bool grow_cells(uint32_t n, bool restoring = false);
    // gives back the cells past the first n (rounded up to n_grow) that hold nothing
    void trim_cells(uint32_t n);

    // state write/load

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;
    void state_read_sinfo(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, slot_info_vec_t * sinfos_out, const slot_info_vec_t * sinfos_in);

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    // the cells each stream has allocated, and the cells it may grow to
    uint32_t get_size()      const;
    uint32_t get_size_max()  const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream()  const;

    // the stream holding seq_id's cells
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_write() of only the cells at positions in [p0, p1], for an owner that saves part of what the cache holds
    void state_write_range(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos p0, llama_pos p1) const;

    // whether the sequence has a cell at every position in [p0, p1]
    bool seq_has_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // model layer ids of the layers that own storage in this cache (layers that reuse another layer are not listed)
    std::vector<uint32_t> get_layer_ids() const;

    // the whole K tensor [n_embd_k_gqa, kv_size, n_stream] backing layer il
    ggml_tensor * get_k_storage(int32_t il) const;
    ggml_tensor * get_v_storage(int32_t il) const;

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    struct metadata_undo {
        std::vector<uint32_t> heads;
        std::vector<std::pair<uint32_t, llama_kv_cells::metadata_undo>> streams;
        bool cells_ever_applied = false;
        bool cells_emptied      = false;
    };
    // Captures written cells AND old cells purged by SWA overwrite. No tensor data.
    std::unique_ptr<metadata_undo> save_ubatch_metadata(const slot_info & sinfo) const;
    [[nodiscard]] bool restore_ubatch_metadata(metadata_undo & saved) noexcept;

    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont, llama_seq_id replacing = -1) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    ggml_tensor * get_k_rot(int32_t il) const;
    ggml_tensor * get_v_rot(int32_t il) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    bool can_use_range_kq_mask(const llama_ubatch & ubatch, uint32_t n_kv, bool is_full, const llama_cparams & cparams) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv = -1) const;
    void set_input_kq_mask_sparse_idx(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    // Optional page-locked DMA registration for a host-spilled KV store targeting a discrete GPU.
    // Unpins automatically before the owning buffer is unmapped or resized.
    struct kv_host_pin {
        ggml_backend_dev_t target_dev = nullptr;
        void * pinned_ptr             = nullptr;
        void (*unpin_fn)(ggml_backend_dev_t, void *) = nullptr;

        kv_host_pin() = default;
        kv_host_pin(const kv_host_pin &) = delete;
        kv_host_pin & operator=(const kv_host_pin &) = delete;

        kv_host_pin(kv_host_pin && other) noexcept
            : target_dev(other.target_dev), pinned_ptr(other.pinned_ptr), unpin_fn(other.unpin_fn) {
            other.target_dev = nullptr;
            other.pinned_ptr = nullptr;
            other.unpin_fn   = nullptr;
        }

        kv_host_pin & operator=(kv_host_pin && other) noexcept {
            if (this != &other) {
                clear();
                target_dev       = other.target_dev;
                pinned_ptr       = other.pinned_ptr;
                unpin_fn         = other.unpin_fn;
                other.target_dev = nullptr;
                other.pinned_ptr = nullptr;
                other.unpin_fn   = nullptr;
            }
            return *this;
        }

        ~kv_host_pin() {
            clear();
        }

        void unpin_keep_target() noexcept {
            if (pinned_ptr && unpin_fn) {
                unpin_fn(target_dev, pinned_ptr);
            }
            pinned_ptr = nullptr;
            unpin_fn   = nullptr;
        }

        void clear() noexcept {
            unpin_keep_target();
            target_dev = nullptr;
        }

        void pin(ggml_backend_dev_t dev, void * ptr, size_t nbytes) noexcept {
            clear();
            target_dev = dev;
            if (!dev || !ptr || nbytes == 0) {
                return;
            }
            if (const char * env = std::getenv("GGML_SCHED_KV_STREAM_SLOTS")) {
                if (std::atoi(env) == 0) {
                    return;
                }
            }
            if (llama_kv_driver_pinned_host_buft(dev) != nullptr) {
                // Never fall back to VirtualAlloc + cudaHostRegister (ExistingSysMem) on Windows CUDA.
                return;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (!reg) {
                return;
            }
            auto * pin_fn = (bool (*)(ggml_backend_dev_t, void *, size_t))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_pin_host_rw");
            auto * ufn = (void (*)(ggml_backend_dev_t, void *))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_unpin_host_rw");
            if (pin_fn && ufn && pin_fn(dev, ptr, nbytes)) {
                pinned_ptr = ptr;
                unpin_fn   = ufn;
            }
        }
    };

    // A K or V tensor in a context and buffer of its own. The tensor holds every cell; in a cache that grows, its
    // buffer holds memory for the cells allocated, a prefix that grows and shrinks at its end
    // (ggml_backend_dev_buffer_type_growable), so nothing in it moves.
    struct kv_store {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_type type = GGML_TYPE_COUNT;
        int64_t ne0 = 0;
        std::string name;

        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        // Declared after buf so ~kv_store() unpins host memory before buf unmaps it.
        kv_host_pin pin;
        // True when buf was allocated directly from a driver-owned pinned host buffer type
        // (e.g. Windows CUDA_Host via cudaMallocHost), sized to alloc_cells instead of size_max.
        bool     driver_pinned = false;
        uint32_t alloc_cells   = 0;

        ggml_tensor * t = nullptr;
        std::vector<ggml_tensor *> streams;

        kv_store() = default;
        kv_store(const kv_store &) = delete;
        kv_store & operator=(const kv_store &) = delete;

        kv_store(kv_store && other) noexcept
            : buft(other.buft),
              type(other.type),
              ne0(other.ne0),
              name(std::move(other.name)),
              ctx(std::move(other.ctx)),
              buf(std::move(other.buf)),
              pin(std::move(other.pin)),
              driver_pinned(other.driver_pinned),
              alloc_cells(other.alloc_cells),
              t(other.t),
              streams(std::move(other.streams)) {
            other.driver_pinned = false;
            other.alloc_cells   = 0;
            other.t             = nullptr;
        }

        kv_store & operator=(kv_store && other) noexcept {
            if (this != &other) {
                // Unpin the current buffer before replacing buf (which frees/unmaps it).
                pin.clear();
                buft          = other.buft;
                type          = other.type;
                ne0           = other.ne0;
                name          = std::move(other.name);
                ctx           = std::move(other.ctx);
                buf           = std::move(other.buf);
                pin           = std::move(other.pin);
                driver_pinned = other.driver_pinned;
                alloc_cells   = other.alloc_cells;
                t             = other.t;
                streams       = std::move(other.streams);
                other.driver_pinned = false;
                other.alloc_cells   = 0;
                other.t             = nullptr;
            }
            return *this;
        }
    };

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        // the storage of k and v (v's holds no tensor when the layer has none);
        // k_store.buft and v_store.buft always retain the layer's home growable buffer type.
        kv_store k_store;
        kv_store v_store;

        kv_tier tier = kv_tier::RESIDENT;
        bool quantized = false; // dynamically compressed from F16 -> Q8_0 (+Hadamard)
        uint32_t n_committed = 0; // committed cells in RAM/VRAM (0 while in SSD tier)
        uint32_t reuse_count = 1; // model layers referencing this storage (1 = unshared)
        ggml_backend_dev_t home_dev = nullptr;
        bool home_is_host = false;
        size_t row_bytes = 0;
        size_t ssd_k_offset = 0;
        size_t ssd_k_size = 0;
        size_t ssd_k_slot_bytes = 0;
        mutable size_t ssd_k_prefaulted = 0;
        size_t ssd_v_offset = 0;
        size_t ssd_v_size = 0;
        size_t ssd_v_slot_bytes = 0;
        mutable size_t ssd_v_prefaulted = 0;
    };

    const ggml_type orig_type_k;
    const ggml_type orig_type_v;

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa = 0;

    // env: LLAMA_ATTN_ROT_DISABLE
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // runtime VRAM F16 -> VRAM Q8_0 (+Hadamard) eligibility (env opt-out: LLAMA_KV_DYNAMIC_Q8=0)
    bool dynamic_q8_eligible = false;
    bool cells_ever_applied  = false;
    bool cells_emptied       = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    struct rot_store {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf; // declared after ctx so buf frees before ctx
        ggml_tensor *           k = nullptr;
        ggml_tensor *           v = nullptr;
    };

    // Persistent Walsh-Hadamard rotation matrices initialized once at KV cache creation.
    // When every layer shares one home buffer type, attn_rot lives directly on that device.
    // When layers span multiple devices, attn_rot lives in persistent host memory for
    // single-tensor callers while attn_rot_by_buft keeps a device copy per layer buffer type.
    rot_store attn_rot;
    std::unordered_map<ggml_backend_buffer_type_t, rot_store> attn_rot_by_buft;
    std::vector<ggml_backend_buffer_type_t> layer_rot_buft;

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // the cells each stream may grow to
    const uint32_t size_max;

    // logical tokens represented by one cache cell (> 1 for DSV4 compressed caches)
    const uint32_t cell_ratio = 1;

    // the cells allocated at a time; 0: all of them were allocated at once
    uint32_t n_grow = 0;

    // how many times the cells allocated changed
    uint32_t generation = 0;

    // the cache allocates its cells as they are used, or would if it were allocated (get_can_grow)
    bool can_grow = false;

    commit_cb commit;
    std::shared_ptr<llama_kv_spill_budget> spill_budget;
    std::shared_ptr<ssd::kv_backing> spill;
    size_t ssd_total_bytes = 0;
    uint32_t ssd_prefault_cell_cap = UINT32_MAX;

    static std::shared_ptr<ssd::kv_backing> find_ssd_backing_for_budget(
            const llama_kv_spill_budget * budget, const void * ptr, size_t nbytes, size_t * out_offset) noexcept;

    bool layer_is_shared(const kv_layer & layer) const;
    bool layer_is_discrete(const kv_layer & layer) const;
    bool layer_can_host_spill(const kv_layer & layer) const;
    bool can_ssd_spill() const;
    bool can_dynamic_q8() const;
    int64_t dynamic_nrot_k() const;
    int64_t dynamic_nrot_v() const;
    size_t layer_q8_row_bytes(const kv_layer & layer) const;
    size_t layer_f16_row_bytes(const kv_layer & layer) const;
    void ensure_attn_rot(bool want_k, bool want_v);
    void release_attn_rot();
    size_t layer_device_bytes(const kv_layer & layer, kv_tier tier, uint32_t cells) const;
    size_t layer_host_bytes(const kv_layer & layer, kv_tier tier, uint32_t cells) const;
    size_t device_stage_reserve(ggml_backend_dev_t dev, uint32_t n) const;
    size_t host_stage_reserve(uint32_t n, ggml_backend_dev_t extra_spilled_dev = nullptr) const;
    void budget_account_row_bytes(const kv_layer & layer,
                                  kv_tier old_tier, uint32_t old_cells, size_t old_row_bytes,
                                  kv_tier new_tier, uint32_t new_cells, size_t new_row_bytes);
    void budget_account(const kv_layer & layer, kv_tier old_tier, uint32_t old_cells,
                        kv_tier new_tier, uint32_t new_cells);
    void rebind_layer_views(kv_layer & layer);
    void rebuild_store_ssd(kv_store & store, ggml_type new_type, void * addr, ggml_backend_buffer_ptr & ssd_buf) const;
    bool ensure_ssd_backing(size_t initial_active_bytes = 0);
    void maybe_release_ssd_backing();
    void reset_ssd_prefaulted() const noexcept;
    void prefault_ssd_active_pages() const noexcept;
    void zero_ssd_range(size_t offset, size_t bytes, size_t slot_bytes) const noexcept;
    void write_store_to_ssd(const kv_store & store, size_t ssd_offset, size_t ssd_slot_bytes,
                            uint32_t copy_cells, bool quantize, int64_t nrot) const;
    void read_ssd_to_store(const kv_store & ssd_store, size_t ssd_offset, size_t ssd_slot_bytes,
                           kv_store & dst_store, uint32_t copy_cells, bool quantize, int64_t nrot) const;

    struct layer_move {
        size_t  idx;
        kv_tier target;
        bool    quantize = false; // convert F16 -> Hadamard Q8_0 during this move
    };
    // Compresses eligible RESIDENT F16 layers in-place to RESIDENT Q8_0 (+Hadamard),
    // freeing old F16 buffers before allocating smaller Q8_0 buffers to avoid OOM spikes.
    bool compress_layers_to_q8(const std::vector<size_t> & idxs, bool restoring);
    // Restores dynamically compressed Q8_0 layers back to original F16 when cache is empty.
    void restore_dynamic_q8_layers(bool zero_data);
    // Moves the requested layers to their target tiers, preserving min(n_old, n_target) cells.
    // Returns true if every requested layer transitioned (HOST moves may fall back to SSD if
    // allow_ssd_fallback is true and host allocation is refused).
    bool apply_layer_moves(const std::vector<layer_move> & moves, uint32_t n_old, uint32_t n_target,
                           bool restoring, bool allow_ssd_fallback);
    // Proactive tier adjustment before growing to n cells.
    void plan_and_apply_spills(uint32_t n_old, uint32_t n, bool restoring);
    // Reactive fallback when commit() refuses growth: demotes one layer to free room.
    bool spill_one_reactive(uint32_t n_old, uint32_t n, bool restoring, bool prefer_device, bool allow_host_to_ssd = true);
    // Promotes spilled layers back toward HOST/RESIDENT after cells shrink to cur_n.
    void promote_layers(uint32_t cur_n);

    // Driver-owned pinned host buffer type for `layer` when used instead of growable + pin_host_rw.
    ggml_backend_buffer_type_t driver_pinned_host_buft(const kv_layer & layer) const noexcept;
    // Allocate a Tier-2 HOST store sized for `cells`, preferring driver-owned pinned host memory when
    // enabled and optionally falling back to growable spill_budget->host_buft (never cudaHostRegister on Windows CUDA).
    bool alloc_host_store(kv_store & dst, const kv_layer & layer, ggml_backend_buffer_type_t home_buft,
                          ggml_type type, int64_t ne0, const std::string & name, uint32_t cells,
                          bool zero_init, bool defer_pin = false, bool allow_growable_fallback = true) const;
    // Build a resized copy of a driver-pinned HOST store without mutating `src`.
    bool build_resized_driver_host_store(const kv_store & src, const kv_layer & layer, uint32_t n,
                                         uint32_t copy_rows, bool allow_growable_fallback, kv_store & dst) const;
    // the tensor of `store`, of every cell (or `tensor_cells` when > 0), in a buffer of its own; false on OOM
    bool alloc_tensor(kv_store & store, ggml_backend_buffer_type_t alloc_buft = nullptr, uint32_t tensor_cells = 0) const;
    // a growing cache's store holds memory for its first n cells, the ones past n_old zeroed; false when the device
    // has no room for them
    bool commit_cells(kv_store & store, uint32_t n_old, uint32_t n, bool is_ssd = false) const;
    // the memory a store holds
    size_t store_bytes(const kv_layer & layer, const kv_store & store) const;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    std::vector<llama_kv_cells> v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void reserve_state_cells(llama_seq_id dest, uint32_t count);

    bool can_skip_mtp_layer() const;

    void state_check_data(llama_state_format_reader & io, uint32_t strm, uint32_t cell_count) const;
    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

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
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_generation() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    ggml_tensor * get_k_rot(int32_t il) const;
    ggml_tensor * get_v_rot(int32_t il) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    bool can_use_range_kq_mask(const llama_ubatch & ubatch, const llama_cparams & cparams) const;
    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    std::unique_ptr<llama_kv_cache::metadata_undo> precompute_undo;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
