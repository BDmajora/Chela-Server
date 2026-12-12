#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "ssd/options.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

struct llama_model;
class llama_batch_allocr;

class llama_io_read_i;
class llama_io_write_i;

namespace ssd {
class ple_reader;
class ple_warmer;
}

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;
struct llama_memory_params;
struct llama_kv_spill_budget;
struct llama_ssd_kv_page_cache_input;
struct llama_ssd_kv_page_cache_decision;

// The copies of the streamed weights in one phase of a request (the [dense_stream] line): the prefill from
// the request's start to its end, the decode from there to the request's end.  begin when the phase starts, add the
// tokens of each ubatch, end when it ends with the scheduler's counters then.  end returns the line, without a
// newline, and nothing for a phase that copied no such weight.
struct llama_dense_stream_meter {
    const char * phase = nullptr;       // nullptr: between requests
    uint64_t tokens = 0;
    ggml_backend_sched_ssd_copy_stats start = {};

    void begin(const char * p, const ggml_backend_sched_ssd_copy_stats & now) { phase = p; tokens = 0; start = now; }
    void add(uint32_t n_tokens) { tokens += n_tokens; }
    std::string end(const ggml_backend_sched_ssd_copy_stats & now);
};

// Maximum prompt ubatch targeted by default when every routed expert layer is already resident
// on GPU (zero unheld routed layers): splitting longer prompts into 2048-token GPU ubatches incurs
// zero extra disk reads while bounding peak activation buffers on UMA and discrete GPUs.
constexpr uint32_t LLAMA_PREFILL_RESIDENT_UBATCH_CAP = 2048;

// Minimum prompt ubatch below which an oversized prompt reserve stops refusing in favor of
// prefill_refit() and may evict tail homed expert layers to fit.
constexpr uint32_t LLAMA_PREFILL_REFIT_HOMES_FLOOR = 512;

// The ubatch of a request's prefill graph when a graph of the request's own size, target, does not fit (graphs sized
// to the request).  Every pass of a smaller ubatch reads its layers' experts again, so the search takes the largest
// size that fits: binary, in steps of the granularity, at least 256 tokens and at most half the target, and ending
// with one token.  reserve(n): reserve the graph of n tokens.  Returns the selected ubatch, 0 if none fits.  Each
// reserve replaces the graph the previous one left, so on return the graph reserved is the one of the size returned.
uint32_t llama_prefill_ubatch_search(uint32_t target, uint32_t granularity, const std::function<bool(uint32_t)> & reserve);

struct llama_prefill_ubatch_hint {
    uint32_t requested_tokens      = 0;     // total prompt tokens (for chunk-count boundary snapping)
    uint32_t initial_probe         = 0;     // direct first probe from failure telemetry (0 = none)
    uint32_t min_step              = 256;   // search alignment granularity floor
    bool     target_already_failed = false; // skip redundant reserve(target) call
};

// One-shot ubatch probe derived from a failed reserve's free/needed ratio, aligned to align_step (and
// granularity) and snapped to chunk-count boundaries ceil(requested_tokens / k) when beneficial.
uint32_t llama_prefill_estimate_ubatch(
    uint32_t failed_ubatch,
    uint32_t requested_tokens,
    uint32_t granularity,
    uint64_t avail_bytes,
    uint64_t needed_bytes,
    uint32_t align_step = 128);

uint32_t llama_prefill_ubatch_search(
    uint32_t target,
    uint32_t granularity,
    const std::function<bool(uint32_t)> & reserve,
    const llama_prefill_ubatch_hint & hint);

// Prompt ubatch target for actual-shape prefill graphs: rounds `prefill_tokens` up to `granularity`
// within `configured_ubatch`, and caps causal prompts at LLAMA_PREFILL_RESIDENT_UBATCH_CAP when zero
// routed expert layers are unheld (no SSD read amortization benefit from oversized single-ubatch passes).
uint32_t llama_prefill_target_ubatch(
    uint32_t prefill_tokens,
    uint32_t configured_ubatch,
    uint32_t granularity,
    bool causal_attn,
    size_t unheld_routed_layers);

// Whether an oversized refittable causal prompt graph reserve should refuse before evicting
// GPU-homed expert layers so prefill_refit() shrinks ubatch first instead of degrading homed
// layers to the CPU sink.
bool llama_prefill_refit_protects_homes(
    bool prefill,
    bool actual_shape_active,
    bool reserve_pending,
    bool causal_attn,
    uint32_t ubatch_tokens,
    size_t held_expert_bytes);

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();
    // What sched_reserve() does for the current ubatch size. Throws llama_compute_alloc_error where the devices have no
    // memory for its graphs.
    void sched_reserve_ubatch();
    // Halves the ubatch of a running context whose graphs the devices have no memory for, and returns whether it did:
    // the prompt takes more passes, and the buffers they share are about half as large.
    bool shrink_ubatch();
    // The scheduler and its graphs dropped, a new one reserved on the next sched_reserve().
    // When keep_kv_stage is true, direct-I/O host staging buffers are retained in kv_stage_cache
    // so the replacement scheduler reuses pinned allocations instead of re-locking them.
    void drop_scheduler(bool keep_kv_stage = false);
    uint64_t sched_compute_bytes() const;
    bool shrink_idle_compute_buffers();
    // A new scheduler and graph results holding graphs of up to `max_nodes` nodes, nothing reserved yet.
    void make_scheduler(size_t max_nodes);
    // A stand-in graph of `ubatch` tokens over `horizon` positions reserved in a new scheduler: false, and none, when it
    // does not fit.
    bool reserve_graph_ubatch(uint32_t ubatch, uint32_t horizon);

    void synchronize();

    // Discard failed graph metadata after a C API error, without dropping
    // already processed KV state or allowing reuse of an unallocated graph.
    void discard_failed_graph() noexcept;

    // Request-scoped scheduler/cache exchange used by the default-off K3
    // grouped-prefill capacity ladder.
    bool moe_prefill_phase_workspace(bool active, uint32_t requested_tokens, uint32_t prefill_tokens);
    // The first ubatch of a prompt whose own graph does not fit: a smaller ubatch for the batch's next split.
    bool prefill_refit();
    // at load, after the load's passes: the expert caches filled from the drive (llama_ssd_preload)
    bool ssd_preload();
    // the wall time the CPU expert sink's calls took, in microseconds (llama_ssd_sink_time_us)
    double ssd_sink_time_us() const;
    // snapshot of deferred routed-expert GPU homing state (llama_ssd_homes_status_get)
    bool ssd_homes_status(llama_ssd_homes_status & out) const;
    // release idle retained compute buffers or elastic GPU-resident layers (llama_ssd_reclaim_device_homes)
    bool reclaim_device_homes(size_t bytes);
    // monotonic sum of backend device graph capture / instantiate / exec-update events
    uint64_t backend_graph_captures() const;
    // up, gate and down of every routed layer, in layer order

    // room in host memory for an allocation outside the RAM expert cache (llama_host_reserve)
    bool host_reserve(size_t bytes);
    ssd::result<ssd::host::allocation_ticket> host_take(size_t bytes);
    void host_note_memory_change() noexcept;
    void prefetch_next_tokens(
        const llama_token * prev_tokens, size_t n_prev,
        const llama_token * next_tokens, size_t n_next);


    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);
    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);
    void set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);
    int decode_mtp(const llama_batch & batch_inp, const float * h);
    int decode_mtp_argmax(const llama_batch & batch_inp, const float * h, llama_token * tokens_out);

    //
    // state save/load
    //

    uint64_t state_resource_refusals() const { return n_state_resource_refusals; }
    void     set_state_resource_refusals(uint64_t count) { n_state_resource_refusals = count; }
    uint32_t active_ubatch_tokens() const { return cur_ubatch_tokens; }
    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // the state after the first n_tokens tokens of the sequence; -1: the current state
    uint32_t state_seq_at_align();
    bool     state_seq_can_save_at(llama_seq_id seq_id, int32_t n_tokens);
    bool     state_seq_can_keep_at() const;
    bool     state_seq_keep_at(llama_seq_id seq_id, int32_t n_tokens);
    llama_pos state_seq_pos_min_at(llama_seq_id seq_id, int32_t n_tokens);
    size_t   state_seq_get_size_at(llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens);
    size_t   state_seq_get_data_at(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int32_t n_tokens);
    size_t   state_seq_fwrite_at  (llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags, int32_t n_tokens);
    size_t   state_seq_fread      (llama_seq_id seq_id, FILE * fp, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, llama_memory_context_i * mctx = nullptr);

    // reserve a graph with a dummy ubatch of the specified size
    // `admitted`: what runs once the host ledger has given the graph its room, before its buffers are allocated.
    // pass_tokens: the tokens of the prompt pass the graph is reserved for, whose executor memory is held with it (0: none);
    // pass_graph: the graph's result, whose sink nodes the pass runs
    bool reserve_compute_graph(ggml_cgraph * graph, bool prefill, const std::function<void()> & admitted = {},
        uint32_t pass_tokens = 0, const llm_graph_result * pass_graph = nullptr);

    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    // Async-copy enabled target layer inputs into the paired-drafter staging buffers.
    void extract_layer_inputs(const llm_graph_result * res, const llama_ubatch & ubatch, size_t token_offset);

    void dense_graph_cache_begin_phase(int phase);
    void dense_pool_hold(bool hold);
    void dense_graph_cache_end_phase();
    size_t trim_backend_graph_caches();

    // worst-case memory context for a graph reserve that covers sched_reserve_n_ctx positions
    std::unique_ptr<llama_memory_context_i> memory_init_reserve();
    // positions currently held by the memory module (max over sequences of pos_max + 1)
    uint32_t memory_n_pos() const;

    // The context, a multiple of 8192 up to the trained one, whose KV cache fits memory (resident, plus
    // layer-wise host RAM spill on discrete GPUs and optional SSD spill via kv.spill_directory).
    uint32_t fit_context(const llama_memory_params & params_mem, const std::string & spill_directory,
                         std::shared_ptr<llama_kv_spill_budget> & spill_budget,
                         bool fit_requested, bool * backend_limit_checked = nullptr) const;
    std::shared_ptr<llama_kv_spill_budget> kv_spill_budget;
    std::map<ggml_backend_dev_t, size_t> kv_base_compute_bytes;
    uint32_t kv_spilled_layers = 0;
    bool kv_default_pipeline = false;
    // Update proactive F16 -> Q8_0 soft ceilings on kv_spill_budget so growing KV compresses
    // in-place before cannibalizing hot expert caches or GPU-homed layer weights.
    void update_kv_q8_limits(bool log_quota = false);

    // Adaptive Tier-3 SSD KV OS page-cache gating (shared lowest-priority arbiter slot with ple_warmer).
    void publish_page_cache_held(bool is_ple, uint64_t bytes) noexcept;
    bool reclaim_ssd_kv_page_cache(uint64_t bytes) noexcept;
    bool ssd_weights_streaming_active() const noexcept;
    llama_ssd_kv_page_cache_decision eval_ssd_kv_page_cache(
            uint64_t ssd_bytes, int64_t now_us, llama_ssd_kv_page_cache_input & out_in) const;
    void apply_ssd_kv_page_cache_mode(bool allow, const char * reason,
                                      uint64_t ssd_bytes, uint64_t surplus,
                                      uint64_t avail, uint64_t floor);
    void update_ssd_kv_page_cache_policy(bool force);
    void refresh_kv_host_limit();
    void finish_ssd_kv_pass(bool allow_defer);

    // The layers' matrices the model homes in host memory (llama_dense_homes) with an SSD context on a GPU that
    // streams: the GPU holds those its memory has room for once the graph is reserved, ahead of the expert caches, and
    // gives layers back when the KV cache grows past what the expert caches can give (they stream from then on).
    void hold_dense_layers();
    bool give_dense_layers(size_t bytes);
    // the streamed layers' pinned host copies, as far as the context's host budget has room
    void pin_dense_layers();
    // Deferred routed-expert layers elastically homed on the GPU (llama_expert_homes): held while
    // GPU/host memory has room, evicted from the tail when KV growth or a large compute graph
    // needs memory, and re-promoted when memory frees again.
    void hold_expert_layers(bool reserve_after = true);
    bool give_expert_layers(ggml_backend_dev_t dev, size_t bytes, bool unified_only = false);
    bool prefill_refit_protects_homes(bool prefill, uint32_t pass_tokens) const;
    uint64_t expert_homes_generation() const;
    void sync_cpu_sink_layer_priority();
    bool expert_homes_bound = false;
    bool expert_homes_plain_target_fits = false;
    bool vram_tier_reserved = false;
    // the memory's generation the reserved graphs were sized for (llama_memory_i::get_generation)
    uint32_t memory_generation_reserved = 0;
    // smallest reserve horizon (n_ubatch times a power of two, at most n_ctx) that holds n_pos
    uint32_t reserve_horizon_bucket(uint32_t n_pos) const;

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, int32_t n_tokens = -1);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    std::unique_ptr<llama_ssd_context> ssd_runtime;

    llama_cparams cparams;


    bool dense_gpu_phase_gate_enabled = false;
    bool dense_gpu_prefill_phase_active = false;
    int dense_gpu_scheduler_graph_phase = 0;
    bool cpu_sink_enabled = false; // every pass computes the experts on the CPU sink
    bool cpu_prefill_hint = false; // a sink prefill predicts each next layer's routes for its read-ahead
    llama_dense_stream_meter dense_stream;
    bool cpu_prefill_actual_shape_enabled = false;
    bool cpu_prefill_actual_shape_active = false;
    bool cpu_prefill_compute_retained = false;
    bool cpu_prefill_used_sink = false;
    bool in_reserve_compute_graph = false;
    bool in_refittable_prefill_reserve = false;
    bool in_prefill_refit_probe = false;
    bool cpu_prefill_trimmed_this_request = false;
    bool cpu_prefill_used_memo = false;
    bool last_reserve_refused_cpu_fallback = false;
    struct prefill_refit_failure {
        bool               valid             = false;
        uint32_t           failed_ubatch     = 0;
        uint64_t           avail_bytes       = 0;
        uint64_t           needed_bytes      = 0;
        double             max_bytes_per_tok = 0.0;
        double             min_avail_ratio   = 1.0;
        ggml_backend_dev_t limiting_dev      = nullptr;
        uint64_t           limiting_keep     = 0;
    };
    prefill_refit_failure last_prefill_refit_failure;
    struct prefill_cost_memo {
        bool               valid         = false;
        double             bytes_per_tok = 0.0;
        uint32_t           sample_ubatch = 0;
        uint32_t           mem_gen       = 0;
        uint64_t           homes_gen     = 0;
        ggml_backend_dev_t dev           = nullptr;
        uint64_t           keep_bytes    = 0;
    };
    prefill_cost_memo prefill_memo;
    mutable bool backend_graph_capture_procs_init = false;
    mutable std::vector<std::pair<ggml_backend_t, ggml_backend_graph_captures_t>> backend_graph_capture_procs;
    bool cpu_prefill_output_sizing_enabled = false;
    uint32_t cpu_prefill_configured_ubatch = 0;
    uint32_t cpu_prefill_selected_ubatch = 0;
    uint32_t cpu_prefill_buffer_ubatch = 0;
    uint32_t cpu_prefill_graph_granularity = 1;
    // The names of the decode graph's nodes the scheduler runs on a GPU, and nowhere else: a prompt's graph has to run
    // them on the GPU as well (reserve_compute_graph).
    std::unordered_set<std::string> decode_gpu_nodes;
    bool decode_gpu_nodes_valid = false;
    void clear_decode_gpu_nodes();
    void record_decode_gpu_nodes(ggml_cgraph * graph);
    void refresh_decode_gpu_nodes(uint32_t n_seqs, const llama_memory_context_i * mctx);
    // A prefill phase's graph not yet reserved: its first ubatch reserves it (process_ubatch), over this horizon, for
    // a prompt of this many tokens.
    bool cpu_prefill_reserve_pending = false;
    size_t sched_max_nodes = 0; // the graphs the scheduler and its graph results hold (make_scheduler)
    uint32_t cpu_prefill_horizon = 0;
    uint32_t cpu_prefill_requested_tokens = 0;
    // Graph reserves cover the positions in use instead of the whole n_ctx
    // (LLAMA_RESERVE_HORIZON=0 restores full-context reserves).
    bool reserve_horizon_enabled = false;
    uint32_t sched_reserve_n_ctx = 0; // 0: reserve for the full n_ctx
    uint32_t sched_reserve_n_outputs = 0; // prompt outputs covered by the current scheduler
    uint32_t reserve_horizon_min = 0; // smallest horizon: the configured ubatch
    bool cpu_sink_decode_active = false;
    bool prefill_phase_active = false;
    bool drop_expert_mmap_pages_pending = false;
    uint64_t n_state_resource_refusals = 0;
    uint32_t cur_ubatch_tokens = 0;
    bool cpu_sink_cache_batch_decode = false;
    uint32_t cpu_sink_decode_rows = 1; // rows of the largest decode step the decode graph's reserve holds
    uint32_t cpu_sink_warm_reserve_ubatch = 0; // temporary token floor for warm prefill baseline step-down (does not inflate n_outputs)
    std::unique_ptr<llama_ssd_executor_group> cpu_sink_runtime;
    std::atomic<bool> ssd_sink_pass_active { false };
    std::unique_ptr<ssd::ple_warmer> ple_warmer;
    std::unique_ptr<ssd::ple_reader> ple_reader; // destroyed before ple_warmer (borrows warmer via query callback)
    size_t ple_tok_region_idx = SIZE_MAX;

    mutable std::mutex page_cache_pub_mtx;
    uint64_t ple_page_cache_held = 0;
    uint64_t kv_page_cache_held  = 0;
    bool kv_page_cache_active      = false;
    bool kv_page_cache_is_discrete = false;
    bool kv_page_cache_policy_init = false;
    size_t kv_host_limit_initial   = 0;
    bool   kv_host_limit_init_set  = false;
    uint64_t kv_page_cache_last_ssd_bytes = 0;
    int64_t  kv_page_cache_last_probe_us  = 0;
    std::atomic<int64_t> kv_page_cache_cooldown_until_us { 0 };
    std::atomic<bool>    kv_page_cache_reclaim_requested { false };
    std::atomic<bool>    kv_pass_in_flight               { false };

    llm_spilled_kv_pinned_tuner kv_pinned_tuner;
    bool    kv_pinned_probe_armed         = false;
    int64_t kv_pinned_probe_start_us      = 0;
    bool    kv_pinned_tuner_flip_pending  = false;
    bool    kv_pinned_tuner_reserving_alt = false;

    // an MTP draft step (decode_mtp): the next decode runs the MTP head's block over these hidden states
    bool mtp_draft  = false;
    bool mtp_argmax = false;
    std::vector<float> mtp_h;
    std::vector<llama_token> mtp_tokens;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    std::unique_ptr<llama_memory_i> memory;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // Hidden state used by DFlash's encoder and DSpark's confidence transport.
    buffer_view<float> embd_nextn = {nullptr, 0};

    // Per-layer target hidden states, including the final layer output at index n_layer.
    std::vector<buffer_view<float>> embd_layer_inp;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    struct kv_stage_cache_deleter {
        void operator()(ggml_backend_kv_stage_cache * p) const noexcept {
            ggml_backend_kv_stage_cache_free(p);
        }
    };
    std::unique_ptr<ggml_backend_kv_stage_cache, kv_stage_cache_deleter> kv_stage_cache;
    ggml_backend_sched_ptr sched;

    bool sched_need_reserve       = true;
    bool sched_reserved_once      = false; // a reserve has succeeded: the context is past its first
    uint32_t n_ubatch_full        = 0;     // the ubatch before shrink_ubatch() made it smaller, 0 when it did not
    bool sampler_reserve_deferred = false;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    struct cached_graph_entry {
        llm_graph_result_ptr      res;
        ggml_backend_sched_plan_t plan     = nullptr;
        uint32_t                  n_tokens = 0;

        cached_graph_entry() = default;
        cached_graph_entry(llm_graph_result_ptr r, ggml_backend_sched_plan_t p, uint32_t nt) :
            res(std::move(r)), plan(p), n_tokens(nt) {}
        cached_graph_entry(cached_graph_entry && o) noexcept :
            res(std::move(o.res)), plan(o.plan), n_tokens(o.n_tokens) { o.plan = nullptr; o.n_tokens = 0; }
        cached_graph_entry & operator=(cached_graph_entry && o) noexcept {
            if (this != &o) {
                ggml_backend_sched_plan_free(plan);
                res = std::move(o.res);
                plan = o.plan;
                n_tokens = o.n_tokens;
                o.plan = nullptr;
                o.n_tokens = 0;
            }
            return *this;
        }
        ~cached_graph_entry() { ggml_backend_sched_plan_free(plan); }
        cached_graph_entry(const cached_graph_entry &) = delete;
        cached_graph_entry & operator=(const cached_graph_entry &) = delete;
    };
    static constexpr size_t   GF_CACHE_MAX_ENTRIES          = 16;
    static constexpr size_t   GF_CACHE_MAX_ENTRIES_DISCRETE = 8;
    static constexpr uint32_t GF_CACHE_MAX_TOKENS           = 16;
    std::vector<cached_graph_entry> gf_cache;
    uint32_t                        gf_res_prev_n_tokens = 0;
    void clear_gf_cache() noexcept {
        gf_cache.clear();
        gf_res_prev_n_tokens = 0;
    }

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
