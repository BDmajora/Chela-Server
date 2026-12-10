#include "reserve-budget.h"
#include "vram-slot-table.h"
#include "vram-compute-api.h"
#include "../../ggml-ssd/place/layer-plan.h"
#include "../../ggml-ssd/place/runtime-policy.h"
#include "ggml.h"
#include "backend-functions.h"
#include "../../ggml-ssd/gpu-tier-settings.h"
#include "../../ggml-ssd/testing/tier.h"
#include "../../ggml-ssd/settings/settings.h"
#include "../../ggml-ssd/telemetry/telemetry.h"
#include "../../ggml-ssd/host/arbiter.h"
#include "../../ggml-ssd/platform/threads.h"
#include "gpu-runtime.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <set>

namespace {
void cuda_check(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
struct host_budget_refused : std::runtime_error { using std::runtime_error::runtime_error; };
using tier_options = ssd::gpu::testing::tier_options;
// ggml's own device-memory query (MemAvailable on a unified-memory GPU, against what this process holds under a reserve
// on a discrete one) and its run-time reserve. Looked up at run time like the OOM reclaimer: lifecycle tests link this
// file without the CUDA backend, and may replace these functions with a model of the memory before the first tier asks.
struct ggml_memory_query {
    using get_fn=void (*)(int,size_t *,size_t *);
    using unified_fn=bool (*)(int);
    using reserve_fn=void (*)(int,size_t);
    using anchor_fn=void (*)(int);
    using state_fn=void (*)(int,size_t *,size_t *);
    get_fn get=ggml_cuda_reserve_free_memory;
    unified_fn unified=ggml_backend_cuda_device_is_unified;
    reserve_fn set_reserve=ggml_cuda_set_memory_reserve;
    reserve_fn hold=ggml_cuda_reserve_hold,release=ggml_cuda_reserve_release;
    anchor_fn anchor=ggml_cuda_reserve_anchor;
    state_fn state=ggml_cuda_reserve_state;
    static ggml_memory_query & instance(){static ggml_memory_query q;return q;}
};
using clock_type=std::chrono::steady_clock;
double micros(clock_type::time_point t){return std::chrono::duration<double,std::micro>(clock_type::now()-t).count();}
struct tier {
    const tier_options configuration;
    ssd::host::context_client * host_client = nullptr; // borrowed from L3 through sink lifetime
    static constexpr size_t elastic_block_slots=16;
    static constexpr size_t driver_margin_mib=64;
    size_t engine_held=0;
    // The decode engines' memory (format_api), on the device and page-locked on the host: a decode step of several rows
    // grows it (launch_rows) to its routes to the tier's experts, at most 256 rows. Recounted where an engine is made
    // or replaced, on the thread that runs them, and read by the host ledger from any thread (policy_host_bytes).
    std::atomic<size_t> decode_engine_device{0},decode_engine_host{0};
    static constexpr uint64_t automatic_budget=UINT64_MAX; // vram.budget=auto
    using reclaimer_callback=int (*)(void *,size_t,size_t *);
    using reclaimer_register_fn=bool (*)(int,reclaimer_callback,void *);
    using reclaimer_unregister_fn=bool (*)(int,reclaimer_callback,void *);
    uint64_t budget,epoch=0,token=0,capacity_bytes=0,safety_bytes;
    uint64_t gpu_hits=0,cpu_requests=0,uploads=0,upload_bytes=0,borrowed_uploads=0;
    double upload_us=0,upload_wait_us=0,compute_us=0;
    bool active=false,have_token=false,async_upload=false;
    bool memory_trace=false;
    // Opt-in: keep the arena, slot heat and residency through prefill for the same model/context epoch.
    bool keep_across_requests=false;uint64_t arena_epoch=0;
    // Opt-in timing split (the profile debug channel): launch-to-worker handoff and the sink's wait in finish.
    bool timing=false;uint64_t launches=0;double handoff_us=0,finish_drain_us=0;clock_type::time_point launch_time{};
    uint64_t memory_samples=0,memory_free_min=UINT64_MAX,memory_free_max=0;
    int device=-1,latent=0,hidden=0;
    // Unified memory (DGX Spark, Jetson): the tier's blocks are system memory. It keeps the host-memory ledger's
    // floor (set_host_floor) and the RAM cache's uncommitted slots (set_host_demand) of MemAvailable free and
    // publishes the same reserve to ggml, so an allocation there reclaims tier blocks first.
    bool unified=false;size_t host_floor=0,host_demand=0;
    uint64_t host_reclaims=0,host_reclaim_refusals=0,live_reclaim_refusals=0;
    uint64_t phase_decode_tokens=0; // decode tokens begun since the last decode phase_complete
    // Decode jobs computed from host memory (ssd_vram_host_api): in place where the device reads host pages through
    // its page tables (ATS); on a discrete GPU after a copy from page-locked memory into device memory, the expert's
    // admission reservation or a host scratch slot. device[] is what the engine reads; start/end time the copy.
    bool host_readable=false,layer_input_ready=false;
    struct host_task { ssd_vram_host_job job; const void * device[3]; int scratch; cudaEvent_t start,end; };
    double resident_us_per_expert=0,host_us_per_expert=0;uint64_t host_jobs=0,host_batches=0;
    // A decode layer's engine calls, its residents' (launch_activation) and each batch of its host jobs' (launch_host):
    // the sink's thread launches them and finish collects them. A call takes the engine's rows [first, first + count),
    // and start and end time it on the engine's stream; call_events are free ones.
    struct engine_call { void * engine; int first,count; cudaEvent_t start,end; bool host; std::vector<host_task> tasks; };
    std::vector<engine_call> calls;std::vector<cudaEvent_t> call_events;
    static constexpr size_t host_scratch_slots=2;
    char * host_scratch=nullptr;std::vector<uint8_t> host_scratch_busy;bool host_scratch_wanted=false,host_scratch_failed=false;
    cudaStream_t host_copy_stream=nullptr;std::vector<cudaEvent_t> host_events; // free timing events, two a copied job
    uint64_t host_copies=0,host_reserved_copies=0,host_refused=0;double host_copy_bytes=0,host_copy_us=0;
    // The first page-locked range, until a page-locked copy is measured: a decode token boundary copies it into a
    // scratch slot (asked for at the registration) and the next one reads the copy's time (start_host_probe,
    // finish_host_probe). Without it nothing moves: the plan moves only at a measured copy rate.
    const void * host_probe=nullptr;size_t host_probe_bytes=0,host_probe_copied=0;bool host_probe_taken=false;
    cudaEvent_t host_probe_start=nullptr,host_probe_end=nullptr;
    // The measured lines the sink plans decode and grouped prefill with (ssd_place_table): (experts, us) of each
    // vector-engine call of residents and of host jobs (decode's, and a one-token prefill pass's), (MB, us) of each
    // copy into device memory from page-locked memory (host jobs', deferred admissions', the probe's) and from
    // pageable memory (the start-up probe's, admissions', prefill transients'), the last 64 each.
    struct samples { std::deque<std::pair<double,double>> s; void add(double x,double y){s.emplace_back(x,y);if(s.size()>64)s.pop_front();} };
    samples resident_calls,host_calls,locked_copies,pageable_copies;
    // Grouped prefill passes of at most this many tokens run the vector engine, a call of the layer's residents a
    // token, as a decode token does: the same code and the same lines at one token (ssd_vram_host_costs).
    static constexpr int vector_tokens=1;
    // The measured costs that price decode's replacements (update_admission); MIN_COUNT is the rule until then.
    double ram_us=0,drive_us=0,upload_us_per_expert=0;bool adaptive_admission=false;uint64_t admission_updates=0;
    ssd::place::cost_filter ram_cost,drive_cost;
    uint64_t last_evictions=0;
    // The sink's RAM cache (ssd_vram_policy_api's set_ram_holds / set_ram_demote).
    int (*ram_holds)(void *,int32_t,int32_t)=nullptr;void * ram_holds_arg=nullptr;
    ssd_vram_ram_demote_fn ram_demote=nullptr;void * ram_demote_arg=nullptr;
    uint64_t demotions_attempted=0,demotions_saved=0;
    // The model's expert formats, the declared layout's (declare): each its role bytes and its decode engine. A slot
    // holds an expert of its class's size (class_bytes); stride is the largest expert's. layer_format: a layer ID's
    // format; priority: the routed layers in the layout's order; cur: the format of the layer being prepared, which its
    // jobs on the worker run with. payload: a role's bytes in the layout, which requests name it by and copies move; role_bytes: the role
    // as a slot lays it out, rounded up to 4 KiB.
    // rows: the engine's, the most experts its calls in flight at once take (launch_call): a one-row layer's 16, or a
    // decode step's routes to hits (launch_rows).
    struct expert_format { int type[3]={-1,-1,-1}; size_t role_bytes[3]={},payload[3]={},bytes=0; void * engine=nullptr; int rows=16; };
    std::vector<expert_format> formats;std::vector<int> layer_format,priority,active_priority;size_t cur=0,stride=0;
    // GPU-homed routed layers excluded from active_priority, pool_classes, logical_max, and seed divisors.
    std::vector<int32_t> homed_layers;bool homed_dirty=false;
    struct saved_layer_heat { std::vector<double> counts; uint64_t observed=0; };
    uint64_t saved_heat_step=0;std::vector<saved_layer_heat> saved_heat;
    // Slots by size (vram_slot_table::set_classes): a class for each distinct expert size of the formats, smallest
    // first, its slots' bytes (class_bytes), and each layer ID's class. stride stays the largest expert's, which the
    // scratch and transient slots any layer's expert uses take. A fixed arena's slots lie one after the other, slot i at
    // arena_offsets[i].
    std::vector<uint8_t> layer_class;std::vector<size_t> class_bytes;std::vector<uint64_t> arena_offsets;
    std::vector<uint8_t> pool_classes; // the global pool's classes by slot (vram_slot_table::sequence), every slot it may hold
    char * arena=nullptr;cudaStream_t upload_stream=nullptr;
    struct arena_block { char * data=nullptr;size_t first_slot=0,slot_count=0,bytes=0; };
    std::vector<arena_block> blocks;
    std::vector<char *> slot_locations;
    std::mutex lifecycle_mutex;
    bool elastic_requested=false,elastic_active=false,elastic_demand_reclaim=false,reclaimer_registered=false,reclaimer_armed=false,poisoned=false;
    bool decode_growth_done=false;
    // A discrete GPU's tier made at load starts from one block and grows once the device memory nothing counts has
    // stopped moving (observe_settle): settle_free is the free memory the last prefill layer boundary of this phase saw.
    bool growth_deferred=false,settled=false;size_t settle_free=SIZE_MAX;
    bool init_deferred=false;uint64_t init_deferred_events=0;
    size_t base_slots=0,max_slots=0,elastic_safety_blocks=0,elastic_safety_mib=0,elastic_max_slots=0;
    uint64_t phase_generation=0,grow_events=0,proactive_blocks=0,reactive_blocks=0,base_blocks_reclaimed=0,compaction_moves=0;
    uint64_t phase_reactive_start=0,phase_base_reclaimed_start=0,phase_reclaim_requests=0;
    size_t phase_slots_before=0,phase_free_before=0;
    uint64_t malloc_calls=0,free_calls=0,fail_malloc_at=0,fail_free_at=0;
    // Closed-loop headroom at decode token boundaries (see watermark_tick).
    bool watermark=true;size_t watermark_low_mib=128,watermark_high_mib=448;
    uint64_t watermark_ticks=0,watermark_busy=0,watermark_shrinks=0,watermark_grows=0;size_t watermark_free_min=SIZE_MAX;
    // A discrete card's free memory that no allocation gets (measure_withheld), which mem_info leaves out. owed: a
    // device allocation failed while the tier could not give way (reclaim_one answered later); the next quiescent
    // token boundary gives a block back, and owed_hold keeps it free until the next decode growth.
    size_t withheld=0;bool owed=false,owed_hold=false;
    reclaimer_register_fn reclaimer_register=nullptr;
    reclaimer_unregister_fn reclaimer_unregister=nullptr;
    std::unique_ptr<vram_slot_table> table;
    // The decode engine (ssd_vram_format_api): the generic one, an instance a format.
    const vram_format_compute_api * format_api=nullptr;bool format_mode=false;
    int n_experts=0;ssd_vram_activation activation={};
    std::thread worker;std::mutex mutex;std::condition_variable cv;
    bool stopping=false,prefill_queued=false,done=true;
    // format: the expert's own (its layer's), whose role bytes the copy takes
    struct upload_job { size_t request; int slot; const void * data[3]; bool borrow; const expert_format * format; };
    std::deque<upload_job> upload_jobs;
    std::vector<vram_compute_expert> work;
    std::vector<uint8_t> input;
    std::vector<float> down;
    std::vector<size_t> output_rows;
    std::vector<float> output_weights; // a decode layer's resident rows' weights, beside output_rows
    std::vector<size_t> pending_uploads;
    // Read-only grouped-prefill job. The full distinct-expert union is pinned
    // once; the worker reuses the existing <=16-route format engine per token.
    bool prefill_live=false;
    // A launched grouped-prefill job not yet finished: its copies and chains use the transient slots (under mutex).
    bool prefill_launched=false;
    // Decode can initialize the format again after releasing prefill scratch.
    bool prefill_transient_phase=true;
    uint64_t prefill_generation=0;
    int prefill_nslots=0,prefill_ntokens=0;
    size_t prefill_input_stride=0;
    std::vector<int> prefill_slots;
    std::vector<uint8_t> prefill_input;
    std::vector<int32_t> prefill_routes;
    std::vector<float> prefill_weights,prefill_output;
    std::vector<ssd_vram_prefill_transient> prefill_transient;
    char * prefill_transient_arena=nullptr;
    size_t prefill_transient_bytes=0;
    // A transient's copy timed on the upload stream (B3): its DMA, whatever the worker does meanwhile.
    cudaEvent_t dma_start=nullptr,dma_end=nullptr;
    // The batched prefill engine (group-compute-adapter.cu) for every format the CUDA backend's products serve: one
    // engine for all the model's formats (each layer names its own), reserved for a prefill's
    // passes before their reads start (reserve_prefill_engine), released before decode grows the tier. A pass of it:
    // the input rows of the tokens with GPU work (compact rows, in token order) go up once, each expert's chain runs
    // over its tokens (the residents first, then the transients in their order, each from a device slot after its copy
    // or in place from host memory), the accumulated rows come back once and are added at finish.
    const vram_group_compute_api * group_api=nullptr;void * group=nullptr;
    int group_rows=0,group_wanted_rows=0;
    // The grouped engine's fixed device bytes as its last reservation measured them (vram_group_geometry): a release
    // frees them with the pass's buffers, and the same format reserves the same again. 0 before the first.
    size_t group_fixed_bytes=0;
    bool group_pass=false,group_in_place=false,ungated_prefill=false;
    bool ungated_decode_refused=false;
    uint64_t refused_decode_epoch=0,refused_decode_token=0;
    std::vector<int32_t> prefill_expert_ids;
    std::vector<int32_t> group_tokens,group_first,group_request,group_transient;
    std::vector<vram_group_route> group_routes;
    std::vector<double> group_us;
    std::vector<float> prefill_post_norm;float prefill_post_norm_eps=0;
    const float * group_output=nullptr;
    std::vector<cudaEvent_t> group_dma; // two a transient: its copy's start and end on the upload stream
    static constexpr size_t prefill_transient_slots=2; // the device slots a pass's transients are copied into
    // Storage made outside a decode (a cold prefill, the load) has no decode epoch: the next decode adopts it.
    bool adopt_next_decode=false;
    // Seeds of a prefill (ssd_vram_prefill_api v10): empty slots filled with the prompt's most-routed experts of each
    // layer, published when the prefill completes. A layer plans its share of the free slots (free / layers not yet
    // planned) before its first prepare (plan_sink_seeds).
    struct pending_seed { int slot; ssd_vram_request key; uint8_t roles; };
    std::vector<pending_seed> seeds;
    std::set<int> seed_planned;uint64_t seed_plan_generation=UINT64_MAX;
    cudaStream_t seed_stream=nullptr; // the lane's seed copies
    uint64_t seeds_planned=0,seeds_swapped=0,seeds_published=0,seeds_cancelled=0,seeds_released=0,seed_copies=0,seed_bytes=0;
    uint64_t seed_swap_bytes_used=0;
    double seed_wait_us=0;
    // Prompts begun: a prefill phase after the decode phase began (phase_complete(true), a decode token), or the
    // first. The server can run one prompt in several prefill phases with no decode between them (llama_decode calls:
    // its batch limit, a context checkpoint before the last tokens); they are one prompt, which a seed plan is for. A
    // request that samples no token leaves its prompt open, so the next request's prompt continues its plan.
    uint64_t prompt_count=0;bool prompt_open=false;
    // The routes of the next prepare's union, then each of its requests' reserved seed slot (-1: none) for the layer.
    // A seed the CPU computes is copied on its own stream, an event a request; one on the prefill lane is copied by
    // the worker behind the bytes it already moves.
    std::vector<int32_t> sink_seed_routes;
    std::vector<int> sink_seed_slot;
    std::vector<cudaEvent_t> sink_seed_events,lane_seed_events;
    std::vector<uint8_t> sink_seed_pending;
    cudaStream_t seed_host_stream=nullptr;
    uint64_t cold_prefill_admissions=0,cold_prefill_admission_bytes=0,cold_prefill_admit_calls=0;
    double cold_prefill_admission_us=0;
    ssd_vram_prefill_stats prefill_job_stats={};
    ssd_vram_activation prefill_activation={};
    // Deferred uploads (on with every production tier): a borrowed upload runs on its own thread and
    // stream and may outlive finish; its slot stays reserved until collect publishes it (ssd_vram_deferred_api).
    bool deferred_upload=false;
    // aborted: its slot went with a block an OOM or host reclaim gave back; collect reports it, nothing is published.
    // format: the expert's own; the copy may run while a layer of another format is prepared.
    struct deferred_job { uint64_t id; int slot; ssd_vram_request key; const void * data[3]; bool started, completed, aborted;
        const expert_format * format; };
    std::deque<deferred_job> deferred; // admission order; completed entries wait for collect
    std::thread upload_thread;std::condition_variable upload_cv;cudaStream_t deferred_stream=nullptr;
    size_t deferred_capacity=32,deferred_peak=0; // uploads in flight before admit waits
    uint64_t deferred_sequence=0,deferred_uploads=0,deferred_published=0,deferred_layer_waits=0,deferred_capacity_waits=0,deferred_aborted=0;
    double deferred_wait_us=0;
    bool (*deferred_hook)(void *)=nullptr;void * deferred_hook_arg=nullptr; // tests: runs before each copy, false fails it
    std::string failure;

    explicit tier(uint64_t b, const tier_options & options = {}, ssd::host::context_client * host = nullptr,
            int configured_device = -1) : configuration(options), host_client(host),
        budget(b), safety_bytes(options.safety_mib << 20), async_upload(options.async_upload),
        memory_trace(options.memory_trace), keep_across_requests(options.keep_across_requests), timing(options.timing),
        elastic_requested(options.elastic), elastic_demand_reclaim(options.demand_reclaim || b == automatic_budget),
        elastic_safety_blocks(options.safety_blocks), elastic_safety_mib(options.margin_mib), elastic_max_slots(options.max_slots),
        fail_malloc_at(options.fail_malloc_at), fail_free_at(options.fail_free_at), deferred_upload(options.deferred_upload) {
        device = configured_device;
        watermark = options.watermark;
        watermark_low_mib = options.low_mib;
        watermark_high_mib = options.high_mib;
        if (watermark && watermark_high_mib <= watermark_low_mib) {
            throw std::runtime_error("VRAM watermark high margin must exceed low reserve");
        }
        pending_uploads.reserve(16);
        if(deferred_upload && !async_upload)throw std::runtime_error("deferred VRAM uploads require async uploads");
        // auto sizes an elastic tier only; a fixed arena would take all free memory and could never give it back
        if(budget==automatic_budget && !(elastic_requested && keep_across_requests && configuration.global))
            throw std::runtime_error("an automatic VRAM budget requires an elastic global tier kept across requests");
    }
    ~tier(){
        try {
            disarm_reclaimer();unregister_oom_reclaimer();
            if(table && (table->priors || table->lookaheads))std::fprintf(stderr,"[ssd_vram_prior] priors=%llu lookahead=%llu used=%llu unused=%llu\n",
                (unsigned long long)table->priors,(unsigned long long)table->lookaheads,(unsigned long long)table->lookahead_used,(unsigned long long)table->lookahead_unused);
            // A server can stop after the response while the last deferred
            // upload is complete but has not been collected. release() first
            // aborts those unpublished table reservations, then frees blocks;
            // freeing blocks directly would reject the still-uploading tail.
            release();
            if(unified && device>=0){
                const auto & q=ggml_memory_query::instance();
                if(q.set_reserve)q.set_reserve(device,0);
            }
            memory_token_report();
            {std::lock_guard<std::mutex> lock(mutex);stopping=true;}cv.notify_all();upload_cv.notify_all();
            if(worker.joinable())worker.join();
            if(upload_thread.joinable())upload_thread.join();
            if(device>=0)cuda_check(cudaSetDevice(device));
            report("destroy");
            if(watermark)std::fprintf(stderr,"[ssd_vram_watermark] low_mib=%zu high_mib=%zu ticks=%llu busy=%llu shrinks=%llu grows=%llu free_min=%zu\n",
                watermark_low_mib,watermark_high_mib,(unsigned long long)watermark_ticks,(unsigned long long)watermark_busy,
                (unsigned long long)watermark_shrinks,(unsigned long long)watermark_grows,watermark_free_min==SIZE_MAX?size_t(0):watermark_free_min);
            if(deferred_upload)std::fprintf(stderr,"[ssd_vram_deferred] uploads=%llu published=%llu aborted=%llu layer_waits=%llu capacity_waits=%llu wait_us=%.0f peak=%zu\n",
                (unsigned long long)deferred_uploads,(unsigned long long)deferred_published,(unsigned long long)deferred_aborted,
                (unsigned long long)deferred_layer_waits,(unsigned long long)deferred_capacity_waits,deferred_wait_us,deferred_peak);
            if(unified)std::fprintf(stderr,"[ssd_vram_host_reserve] reason=destroy floor=%zu demand=%zu host_reclaims=%llu host_reclaim_refusals=%llu live_reclaim_refusals=%llu\n",
                host_floor,host_demand,(unsigned long long)host_reclaims,(unsigned long long)host_reclaim_refusals,(unsigned long long)live_reclaim_refusals);
            if(adaptive_admission)admission_log("final ");
            if(seeds_planned || seeds_released)std::fprintf(stderr,"[ssd_vram_seed] reason=destroy planned=%llu swapped=%llu published=%llu cancelled=%llu released_unused=%llu copies=%llu bytes=%llu wait_us=%.0f\n",
                (unsigned long long)seeds_planned,(unsigned long long)seeds_swapped,(unsigned long long)seeds_published,(unsigned long long)seeds_cancelled,
                (unsigned long long)seeds_released,(unsigned long long)seed_copies,(unsigned long long)seed_bytes,seed_wait_us);
            if(host_readable || host_jobs || host_refused || host_probe_taken){
                ssd_vram_host_costs c={};costs2(c);
                std::fprintf(stderr,"[ssd_vram_host] in_place=%d jobs=%llu batches=%llu copies=%llu reserved_copies=%llu refused=%llu copy_mb=%.1f copy_us=%.0f "
                    "resident_us_per_expert=%.1f host_us_per_expert=%.1f resident_call_us=%.1f resident_expert_us=%.1f host_call_us=%.1f host_expert_us=%.1f "
                    "copy_us_per_mb=%.2f scratch_slots=%zu host_floor=%zu\n",
                    int(host_readable),(unsigned long long)host_jobs,(unsigned long long)host_batches,(unsigned long long)host_copies,
                    (unsigned long long)host_reserved_copies,(unsigned long long)host_refused,host_copy_bytes/1e6,host_copy_us,
                    resident_us_per_expert,host_us_per_expert,c.resident_call_us,c.resident_expert_us,c.host_call_us,c.host_expert_us,
                    c.copy_us_per_mb,host_scratch?host_scratch_slots:size_t(0),host_floor);
            }
            if(timing)std::fprintf(stderr,"[ssd_vram_tier_timing] launches=%llu handoff_us=%.0f finish_drain_us=%.0f compute_us=%.0f upload_us=%.0f upload_wait_us=%.0f uploads=%llu hits=%llu cpu_requests=%llu\n",
                (unsigned long long)launches,handoff_us,finish_drain_us,compute_us,upload_us,upload_wait_us,(unsigned long long)uploads,(unsigned long long)gpu_hits,(unsigned long long)cpu_requests);
            if(engine_held)ggml_memory_query::instance().release(device,engine_held);
            for(auto & x:formats)if(x.engine)format_api->destroy(x.engine);
            if(prefill_transient_arena)cuda_check(free_dram(prefill_transient_arena,prefill_transient_bytes));
            if(upload_stream)cuda_check(cudaStreamDestroy(upload_stream));
            if(deferred_stream)cuda_check(cudaStreamDestroy(deferred_stream));
            if(seed_stream)cuda_check(cudaStreamDestroy(seed_stream));
            if(seed_host_stream)cuda_check(cudaStreamDestroy(seed_host_stream));
            for(auto & e:sink_seed_events)if(e)cuda_check(cudaEventDestroy(e));
            for(auto & e:lane_seed_events)if(e)cuda_check(cudaEventDestroy(e));
            if(host_copy_stream)cuda_check(cudaStreamDestroy(host_copy_stream));
            for(cudaEvent_t e:host_events)cuda_check(cudaEventDestroy(e));
            for(cudaEvent_t e:call_events)cuda_check(cudaEventDestroy(e));
            if(dma_start)cuda_check(cudaEventDestroy(dma_start));
            if(dma_end)cuda_check(cudaEventDestroy(dma_end));
            for(cudaEvent_t e:group_dma)cuda_check(cudaEventDestroy(e));
            if(group)group_api->destroy(group);
        } catch(const std::exception & e) {
            std::fprintf(stderr,"[ssd_vram_tier] destroy could not drain owned work: %s\n",e.what());std::abort();
        }
    }
    // Free memory the tier may still take. On unified memory that is MemAvailable, as it reads at the kernel's full
    // watermark boost (ggml's device-memory query), less the ledger's floor and the RAM cache's demand: a boost the
    // kernel raises after the tier grew cannot take MemAvailable under the floor. The envelope bounds it too: the
    // cgroup's room, in which the ledger counts the tier's storage (publish_storage), less the RAM cache's demand.
    void mem_info(size_t * free_bytes,size_t * total){
        const auto & q=ggml_memory_query::instance();
        if(q.get)q.get(device,free_bytes,total);else cuda_check(cudaMemGetInfo(free_bytes,total));
        const size_t keep=sat_add(host_floor,host_demand);
        if(unified)*free_bytes=*free_bytes>keep?*free_bytes-keep:0;
        if(unified && host_client){
            const auto r=host_client->measure(0);
            if(r && r.value.cgroup!=ssd::host::room_unreadable){
                const uint64_t room=r.value.cgroup_shortage?0:r.value.cgroup_surplus;
                *free_bytes=size_t(std::min<uint64_t>(*free_bytes,room>host_demand?room-host_demand:0));
            }
        }
        if(!unified)*free_bytes=*free_bytes>withheld?*free_bytes-withheld:0;
    }
    // cudaMemGetInfo counts as free memory that no allocation gets: an RTX 5090 with driver 580 holds 257 MiB of it
    // back (filled with 287 MiB blocks it reads 467 MiB free, but one allocation gets at most 209 MiB, 2 MiB ones 210
    // MiB in all, and then 257 MiB still read free while not even 4 KiB can be allocated). A card the tier has just
    // filled shows it: what reads free past the largest allocation that still succeeds. Requires lifecycle_mutex and
    // a quiescent tier.
    void measure_withheld(){
        withheld=0;
        size_t raw=0,total=0;mem_info(&raw,&total);
        const auto fits=[](size_t bytes){
            void * p=nullptr;
            if(cudaMalloc(&p,bytes)!=cudaSuccess){(void)cudaGetLastError();return false;}
            cuda_check(cudaFree(p));return true;
        };
        size_t got=raw,over=raw+1; // the largest allocation that succeeds is in [got,over), to a MiB
        if(raw && !fits(raw)){
            got=0;over=raw;
            while(over-got>(size_t(1)<<20)){const size_t bytes=got+(over-got)/2;(fits(bytes)?got:over)=bytes;}
        }
        withheld=raw-got;
        std::fprintf(stderr,"[ssd_vram_elastic] event=withheld free_bytes=%zu allocatable_bytes=%zu withheld_bytes=%zu\n",raw,got,withheld);
    }
    // The tier's storage in this DRAM on unified memory: its slots, the prefill's transient slots and the host jobs'
    // scratch slots. The cgroup does not charge it, so the host-memory ledger counts it in the envelope, which the RAM
    // cache then shares with the tier. Published before a new allocation's ticket commits (with its bytes) and after
    // storage is freed.
    uint64_t storage_bytes() const{return capacity_bytes+prefill_transient_bytes+(host_scratch?stride*host_scratch_slots:0);}
    void publish_storage(uint64_t adding=0){
        if(unified && host_client)(void)host_client->set_device_held(storage_bytes()+adding);
    }
    static size_t sat_add(size_t a,size_t b) noexcept{return b>SIZE_MAX-a?SIZE_MAX:a+b;}
    // host_demand is optional uncommitted RAM-cache appetite so the elastic tier yields before compute crowds out
    // the RAM cache. Once the tier has no elastic blocks left to yield (or is poisoned), keep only host_floor so
    // optional cache demand cannot block mandatory compute allocations.
    size_t published_reserve_bytes() const noexcept{
        return (elastic_active && !poisoned && !blocks.empty())?sat_add(host_floor,host_demand):host_floor;
    }
    void publish_reserve(){
        const auto & q=ggml_memory_query::instance();
        if(unified && device>=0 && q.set_reserve)q.set_reserve(device,published_reserve_bytes());
    }
    // Room on unified memory for `bytes` of host memory about to be allocated outside the tier (the host-memory
    // ledger asks; 0 at a decode token boundary restores the tier's own margin after the floor or the demand grew).
    // Gives the last blocks back while the free memory is below bytes plus the low watermark, keeping one block, and
    // mem_info reads 0 at or under the floor, so a request of nothing still asks for a byte above it;
    // deferred uploads do not stop it (reclaim_last_block). False when a layer is live or not enough could go.
    bool reclaim_host(size_t bytes,const char * reason){
        if(!unified || !elastic_active || !table)return false;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(poisoned)return false;
        const size_t low=watermark_low_mib<<20,need=bytes>SIZE_MAX-low?SIZE_MAX:std::max<size_t>(bytes+low,1);
        size_t free_bytes=0,total=0;cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
        if(free_bytes>=need)return true;
        if(busy()){
            ++host_reclaim_refusals;
            std::fprintf(stderr,"[ssd_vram_elastic] event=host_reclaim status=live reason=%s request_bytes=%zu free_bytes=%zu\n",reason,bytes,free_bytes);
            return false;
        }
        const size_t before=slot_locations.size(),free_before=free_bytes;
        while(free_bytes<need && blocks.size()>1){
            const size_t n=blocks_for_shortfall(need-free_bytes,blocks.size()-1);
            if(!reclaim_last_blocks(n,reason,false))break;
            mem_info(&free_bytes,&total);
        }
        if(slot_locations.size()<before){
            ++host_reclaims;
            std::fprintf(stderr,"[ssd_vram_elastic] event=host_reclaim status=%s reason=%s request_bytes=%zu free_before=%zu free_after=%zu freed_slots=%zu slots=%zu floor=%zu demand=%zu\n",
                free_bytes>=need?"pass":"short",reason,bytes,free_before,free_bytes,before-slot_locations.size(),slot_locations.size(),host_floor,host_demand);
        }
        return free_bytes>=need;
    }
    // Decode's replacements are priced by what a use of an expert saves when the tier serves it
    // (vram_slot_table::candidate_saving): a use outside the tier costs ram_us from the RAM cache and drive_us from
    // the drive (the sink reports both for each decode layer), one the tier serves its resident cost. A candidate's
    // uses outside the tier come from the RAM cache where the sink has one (it has served a use from it), else from
    // the drive. Starts at the token boundary after the sink has reported a cost, and follows the costs at every later
    // token; a source the sink has not used costs what the other does.
    void update_admission(){
        if(!configuration.adaptive_admission || !table || !table->count_decay)return;
        double ram=0,drive=0,hit=0; // the sink and the worker write them under mutex
        {std::lock_guard<std::mutex> lock(mutex);ram=ram_us;drive=drive_us;hit=resident_us_per_expert;}
        if(!(ram>0) && !(drive>0))return;
        const bool ram_cache=ram>0;
        if(!(ram>0))ram=drive;
        if(!(drive>0))drive=ram;
        if(ram>drive)ram=drive;
        table->ram_saving=std::max(0.0,ram-hit);table->drive_saving=std::max(0.0,drive-hit);
        table->candidate_saving=ram_cache?table->ram_saving:table->drive_saving;
        adaptive_admission=true;++admission_updates;last_evictions=table->evictions;
        if(admission_updates==1 || admission_updates%256==0)admission_log("");
    }
    // From the last update, so that it can also report after the table is gone.
    void admission_log(const char * tag){
        std::fprintf(stderr,"[ssd_vram_admission] %sram_us=%.1f drive_us=%.1f hit_us=%.1f upload_us=%.1f evictions=%llu demotions=%llu updates=%llu\n",
            tag,ram_us,drive_us,resident_us_per_expert,upload_us_per_expert,(unsigned long long)last_evictions,
            (unsigned long long)demotions_saved,(unsigned long long)admission_updates);
    }
    void grow_after_first_token(){
        if(!unified || !elastic_active || decode_growth_done || ++phase_decode_tokens<2)return;
        const auto start=clock_type::now(); // the token boundary waits from here: deferred uploads, then growth
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(settle())grow_decode_locked(start); // otherwise (a live layer) the next token boundary tries again
    }
    void detect_unified(){
        const auto & q=ggml_memory_query::instance();
        unified=device>=0 && q.unified && q.unified(device);
        // The GPU may compute experts that sit in host memory only when it reads them in place through
        // the host page tables (ATS); with HMM a GPU read migrates the page into device memory.
        int in_place=0;
        host_readable=device>=0 && cudaDeviceGetAttribute(&in_place,cudaDevAttrPageableMemoryAccessUsesHostPageTables,device)==cudaSuccess && in_place;
        if(host_readable)std::fprintf(stderr,"[ssd_vram_host] device=%d host_page_tables=1 unified=%d\n",device,int(unified));
        if(unified)publish_reserve();
    }
    // Diagnostic only: sample at completed layer boundaries. No allocation or
    // additional stream synchronization; speed runs leave this switch at 0.
    void memory_sample(const char * event=nullptr,double elapsed_us=0){
        if(!memory_trace || device<0)return;
        cuda_check(cudaSetDevice(device));
        size_t available=0,total=0;mem_info(&available,&total);
        if(active && !event){++memory_samples;memory_free_min=std::min(memory_free_min,uint64_t(available));memory_free_max=std::max(memory_free_max,uint64_t(available));}
        if(event)std::fprintf(stderr,"[ssd_vram_memory] event=%s epoch=%llu token=%llu decode=%d budget_bytes=%llu capacity_bytes=%llu free_bytes=%zu total_bytes=%zu safety_bytes=%llu elapsed_us=%.3f\n",
            event,(unsigned long long)epoch,(unsigned long long)token,int(active),
            (unsigned long long)budget,(unsigned long long)capacity_bytes,available,total,(unsigned long long)safety_bytes,elapsed_us);
    }
    void memory_token_report(){
        if(!memory_trace || !memory_samples)return;
        std::fprintf(stderr,"[ssd_vram_memory] event=token_end epoch=%llu token=%llu samples=%llu min_free_bytes=%llu max_free_bytes=%llu capacity_bytes=%llu\n",
            (unsigned long long)epoch,(unsigned long long)token,(unsigned long long)memory_samples,
            (unsigned long long)memory_free_min,(unsigned long long)memory_free_max,(unsigned long long)capacity_bytes);
        memory_samples=0;memory_free_min=UINT64_MAX;memory_free_max=0;
    }
    void report(const char * reason){
        if(device>=0 && !unified){
            const auto & q=ggml_memory_query::instance();
            size_t held=0,reachable=0,card=0,total=0;
            q.state(device,&held,&reachable);
            ggml_backend_cuda_get_device_memory(device,&card,&total);
            std::fprintf(stderr,"[ssd_vram_reserve] reason=%s reserve_mib=%zu held_mib=%zu reachable_mib=%zu card_free_mib=%zu\n",
                reason,watermark_low_mib,held>>20,reachable>>20,card>>20);
        }
        std::fprintf(stderr,"[ssd_vram_tier] reason=%s budget_bytes=%llu capacity_bytes=%llu slots=%zu hits=%llu cpu_requests=%llu uploads=%llu upload_bytes=%llu upload_us=%.3f compute_us=%.3f device_scratch=%zu host_scratch=%zu borrowed_uploads=%llu upload_wait_us=%.3f cold_prefill_admissions=%llu cold_prefill_admission_bytes=%llu cold_prefill_admission_us=%.3f min_count=%.3f async_upload=%d global_pool=%d half_life=%.3f deferred_upload=%d elastic=%d demand_reclaim=%d blocks=%zu base_slots=%zu safety_blocks=%zu safety_mib=%zu proactive_blocks=%llu reactive_blocks=%llu base_blocks_reclaimed=%llu compaction_moves=%llu poisoned=%d\n",
            reason,(unsigned long long)budget,(unsigned long long)capacity_bytes,table?table->slots.size():0,
            (unsigned long long)gpu_hits,(unsigned long long)cpu_requests,(unsigned long long)uploads,
            (unsigned long long)upload_bytes,upload_us,compute_us,engine_scratch(true),
            engine_scratch(false),(unsigned long long)borrowed_uploads,upload_wait_us,
            (unsigned long long)cold_prefill_admissions,(unsigned long long)cold_prefill_admission_bytes,cold_prefill_admission_us,
            table?table->minimum_count:0,int(async_upload),table?int(table->global_pool):0,table?table->half_life:2,int(deferred_upload),int(elastic_active),int(elastic_demand_reclaim),blocks.size(),base_slots,elastic_safety_blocks,elastic_safety_mib,
            (unsigned long long)proactive_blocks,(unsigned long long)reactive_blocks,
            (unsigned long long)base_blocks_reclaimed,(unsigned long long)compaction_moves,int(poisoned));
    }
    // The decode engines' scratch, device or host.
    size_t engine_scratch(bool device_side) const{
        size_t n=0;
        for(const auto & x:formats)if(x.engine)n+=device_side?format_api->device_scratch_bytes(x.engine):format_api->host_scratch_bytes(x.engine);
        return n;
    }
    // After a decode engine is made or replaced: its memory counted where the prefill engine's is.
    void count_decode_engines(){
        decode_engine_device=engine_scratch(true);decode_engine_host=engine_scratch(false);
        publish_engine_held();
    }
    // The format of the layer being prepared, of a layer the declaration lists (null for any other), the largest.
    const expert_format & now() const{return formats.at(cur);}
    const expert_format * format_of(int layer) const{
        if(layer<0 || size_t(layer)>=layer_format.size() || layer_format[size_t(layer)]<0)return nullptr;
        return &formats[size_t(layer_format[size_t(layer)])];
    }
    const expert_format & largest() const{
        return *std::max_element(formats.begin(),formats.end(),[](const expert_format & a,const expert_format & b){return a.bytes<b.bytes;});
    }
    // "up/down" of every format, "up/gate/down" where gate's type is not up's, in declaration order (receipts)
    static std::string format_name(const expert_format & x){
        std::string s=ggml_type_name(ggml_type(x.type[0]));
        if(!x.payload[1])s+="/ungated";
        else if(x.type[1]!=x.type[0])s+=std::string("/")+ggml_type_name(ggml_type(x.type[1]));
        return s+"/"+ggml_type_name(ggml_type(x.type[2]));
    }
    std::string format_names() const{
        std::string s;
        for(const auto & x:formats)s+=std::string(s.empty()?"":",")+format_name(x);
        return s;
    }
    // An expert's three roles at `base`, laid out as its format's.
    static vram_compute_expert roles_at(const char * base,const expert_format & f){
        return {base,f.payload[1]?base+f.role_bytes[0]:nullptr,base+f.role_bytes[0]+f.role_bytes[1]};
    }
    // A request names each role by its bytes in the layout (format k's payload); one that names another is refused.
    void check_roles(size_t k,const ssd_vram_source * role,const char * refused) const{
        const expert_format & f=formats.at(k);
        for(int i=0;i<3;++i)if(role[i].bytes!=f.payload[i])throw std::runtime_error(refused);
    }
    static void check_payload(const void * const * data,const expert_format & f,const char * refused){
        for(int i=0;i<3;++i)if(bool(data[i])!=bool(f.payload[i]))throw std::runtime_error(refused);
    }
    static size_t moved_bytes(const expert_format & f){return f.payload[0]+f.payload[1]+f.payload[2];}
    // An expert's three roles into `dst` as its format lays them out: each role's payload copied, the rest of the
    // role zeroed. A sink's source holds the payload only (Q6_K down of 2304 x 5120 is 9676800 bytes, 2 KiB short of
    // its padded role).
    void copy_roles(char * dst,const void * const src[3],const expert_format & f,cudaMemcpyKind kind,cudaStream_t stream) const{
        for(int i=0;i<3;++i){
            const size_t n=f.payload[i];
            if(n)cuda_check(cudaMemcpyAsync(dst,src[i],n,kind,stream));
            if(f.role_bytes[i]>n)cuda_check(cudaMemsetAsync(dst+n,0,f.role_bytes[i]-n,stream));
            dst+=f.role_bytes[i];
        }
    }
    bool is_homed(int layer) const{
        return std::binary_search(homed_layers.begin(),homed_layers.end(),int32_t(layer));
    }
    void rebuild_active_priority(){
        active_priority.clear();
        active_priority.reserve(priority.size());
        for(int id:priority){if(!is_homed(id))active_priority.push_back(id);}
        pool_classes=(ungated_prefill || active_priority.empty() || n_experts<=0)
            ? std::vector<uint8_t>{}
            : vram_slot_table::sequence(layer_class,active_priority,active_priority.size()*size_t(n_experts));
    }
    void save_table_heat(){
        saved_heat.clear();saved_heat_step=0;
        if(!table || !table->count_decay || table->step==0)return;
        saved_heat_step=table->step;
        saved_heat.resize(table->layers.size());
        for(int id:table->pool_layers){
            if(id>=0 && size_t(id)<table->layers.size()){
                saved_heat[size_t(id)].counts=std::move(table->layers[size_t(id)].counts);
                saved_heat[size_t(id)].observed=table->layers[size_t(id)].observed;
            }
        }
    }
    // Releases only slot storage/table so a changed homed-layer set rebuilds lazily on next use
    // without disrupting active phase flags or prefill engines. Requires lifecycle_mutex and quiescent().
    void release_table_locked(){
        reclaimer_armed=false;
        cancel_seeds();seed_planned.clear();seed_plan_generation=UINT64_MAX;
        save_table_heat();
        if(table)table->abort();
        if(!blocks.empty())free_last_blocks(blocks.size(),"release",false);
        if(arena){cuda_check(cudaSetDevice(device));cuda_check(free_dram(arena,capacity_bytes));arena=nullptr;arena_offsets.clear();}
        table.reset();elastic_active=false;decode_growth_done=false;base_slots=max_slots=0;slot_locations.clear();
        capacity_bytes=0;growth_deferred=settled=false;settle_free=SIZE_MAX;adopt_next_decode=false;
        init_deferred=false;
        publish_storage();
        publish_reserve();
        rebuild_active_priority();
        homed_dirty=false;
    }
    void set_homed_layers(const int32_t * layers,int count){
        if(count<0 || (count>0 && !layers))return;
        std::vector<int32_t> next;
        if(count>0){
            next.reserve(size_t(count));
            for(int i=0;i<count;++i){
                if(layers[i]>=0 && layers[i]<SSD_VRAM_MAX_LAYERS)next.push_back(layers[i]);
            }
            std::sort(next.begin(),next.end());
            next.erase(std::unique(next.begin(),next.end()),next.end());
        }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(next==homed_layers)return;
        homed_layers=std::move(next);
        init_deferred=false;
        if(!table && !has_storage()){
            rebuild_active_priority();
            homed_dirty=false;
            return;
        }
        if(!quiescent()){
            homed_dirty=true;
            return;
        }
        release_table_locked();
    }
    bool has_storage() const{return arena || !blocks.empty();}
    // A slot's bytes: its class's. Layer ranges (a fixture's table without a global pool) give a layer's range its
    // class; the global pool's slots follow pool_classes.
    size_t slot_bytes(size_t slot) const{
        if(table && !table->global_pool)return class_bytes[table->slot_class(slot)];
        if(slot>=pool_classes.size())throw std::runtime_error("VRAM slot past the layout's experts");
        return class_bytes[pool_classes[slot]];
    }
    // The bytes of slots [first, first + n).
    uint64_t span_bytes(size_t first,size_t n) const{
        uint64_t bytes=0;
        for(size_t i=first;i<first+n;++i)bytes+=slot_bytes(i);
        return bytes;
    }
    // The most slots from slot `first` on, up to `most`, that `bytes` holds. Layer ranges (a fixture's pool, sized once
    // from slot 0) give each layer an equal part of n slots, as vram_slot_table does.
    size_t slots_within(size_t first,uint64_t bytes,size_t most,bool global=true) const{
        if(!global){
            if(active_priority.empty())return 0;
            const auto range_bytes=[&](size_t n){
                uint64_t b=0;
                for(size_t i=0;i<active_priority.size();++i)
                    b+=uint64_t(n/active_priority.size()+(i<n%active_priority.size()))*class_bytes[layer_class[size_t(active_priority[i])]];
                return b;};
            size_t low=0,high=most;
            while(low<high){const size_t middle=low+(high-low+1)/2;if(range_bytes(middle)<=bytes)low=middle;else high=middle-1;}
            return low;
        }
        size_t n=0;uint64_t used=0;
        while(n<most && first+n<pool_classes.size()){
            const size_t b=class_bytes[pool_classes[first+n]];
            if(used+b>bytes)break;
            used+=b;++n;
        }
        return n;
    }
    // [ssd_vram_tier] event=slot_classes: each class's slot bytes and layers, when the layers' experts are of more
    // than one size.
    void report_classes() const{
        if(class_bytes.size()<2)return;
        std::string bytes,layers;
        for(size_t c=0;c<class_bytes.size();++c){
            size_t n=0;for(int layer:active_priority)n+=layer_class[size_t(layer)]==c;
            bytes+=(c?",":"")+std::to_string(class_bytes[c]);layers+=(c?",":"")+std::to_string(n);
        }
        std::fprintf(stderr,"[ssd_vram_tier] event=slot_classes classes=%zu slot_bytes=%s layers=%s largest=%zu\n",
            class_bytes.size(),bytes.c_str(),layers.c_str(),stride);
    }
    char * slot_base(size_t slot) const{
        if(!table || slot>=table->slots.size())throw std::runtime_error("VRAM slot address out of range");
        if(!elastic_active){if(!arena)throw std::runtime_error("VRAM arena is unavailable");return arena+arena_offsets[slot];}
        if(slot>=slot_locations.size() || !slot_locations[slot])throw std::runtime_error("VRAM elastic slot is unavailable");
        return slot_locations[slot];
    }
    // Slots in use by anything but a deferred upload: a layer, a residency lease or grouped prefill.
    bool busy(){
        if((table && (table->in_flight || table->lease_generation || table->native_pinned())) || prefill_live)return true;
        std::lock_guard<std::mutex> lock(mutex);
        return !done || prefill_queued || !upload_jobs.empty() || !pending_uploads.empty();
    }
    bool quiescent(){
        if(!table || busy())return false;
        std::lock_guard<std::mutex> lock(mutex);
        return deferred.empty();
    }
    bool deferred_settled(){
        std::lock_guard<std::mutex> lock(mutex);
        return std::all_of(deferred.begin(),deferred.end(),[](const deferred_job & d){return d.completed;});
    }
    // Unified memory resizes at a token boundary the way host reclaim does: deferred uploads do not stop it. Waits
    // for their copies, so that no upload reads the block map while it changes; completed uploads keep their slot
    // reservations for collect (growth only appends, a shrink aborts the ones in the block it frees). False when
    // a layer, lease or batch holds slots. Requires lifecycle_mutex.
    bool settle(){
        if(!table || busy())return false;
        drain_deferred();
        return true;
    }
    static int oom_reclaim_thunk(void * p,size_t requested,size_t * freed){
        auto * t=static_cast<tier *>(p);
        try{return t->reclaim_one(requested,freed);}catch(const std::exception & e){
            std::fprintf(stderr,"[ssd_vram_elastic] event=reactive_reclaim status=fail error=%s\n",e.what());
            if(freed)*freed=0;
            return -1;
        }
    }
    void register_oom_reclaimer(){
        if(!elastic_active || reclaimer_registered)return;
        reclaimer_register=ggml_cuda_oom_reclaimer_register;
        reclaimer_unregister=ggml_cuda_oom_reclaimer_unregister;
        if(!reclaimer_register || !reclaimer_unregister || !reclaimer_register(device,oom_reclaim_thunk,this))
            throw std::runtime_error("CUDA OOM reclaimer registry is unavailable or busy");
        reclaimer_registered=true;
    }
    void unregister_oom_reclaimer(){
        if(!reclaimer_registered)return;
        if(!reclaimer_unregister || !reclaimer_unregister(device,oom_reclaim_thunk,this))
            throw std::runtime_error("CUDA OOM reclaimer unregister failed");
        reclaimer_registered=false;
    }
    void disarm_reclaimer(){
        std::lock_guard<std::mutex> lock(lifecycle_mutex);reclaimer_armed=false;
    }
    // Synchronously rescue an evicted VRAM-only victim into the sink's RAM cache before its device slot is overwritten.
    // Runs on the sink thread outside lifecycle_mutex; any D2H failure falls back cleanly to discarding the victim.
    void demote_victim(int slot,const ssd_vram_request & victim,const ssd_vram_request * promoted){
        if(!ram_demote || unified || poisoned || slot<0 || !table || !upload_stream)return;
        if(size_t(slot)>=table->slots.size())return;
        if(ram_holds && ram_holds(ram_holds_arg,victim.layer,victim.expert))return;
        const expert_format * vf=format_of(victim.layer);
        if(!vf)return;
        for(int role=0;role<3;++role){
            if(victim.role[role].bytes!=vf->payload[role])return;
        }
        struct copy_ctx {
            tier * self;
            size_t slot;
            const expert_format * fmt;
        } ctx{this,size_t(slot),vf};
        auto copy_d2h=[](void * arg,void * up,void * gate,void * down) -> int {
            auto * c=static_cast<copy_ctx *>(arg);
            if(!up || !gate || !down)return 0;
            void * dst[3]={up,gate,down};
            try{
                if(!c->self->table || c->slot>=c->self->table->slots.size())return 0;
                if(cudaSetDevice(c->self->device)!=cudaSuccess){(void)cudaGetLastError();return 0;}
                const char * src=c->self->slot_base(c->slot);
                for(int r=0;r<3;++r){
                    const cudaError_t rc=cudaMemcpyAsync(dst[r],src,c->fmt->payload[r],cudaMemcpyDeviceToHost,c->self->upload_stream);
                    if(rc!=cudaSuccess){(void)cudaGetLastError();return 0;}
                    src+=c->fmt->role_bytes[r];
                }
                if(cudaStreamSynchronize(c->self->upload_stream)!=cudaSuccess){(void)cudaGetLastError();return 0;}
                return 1;
            }catch(...){return 0;}
        };
        ++demotions_attempted;
        if(ram_demote(ram_demote_arg,&victim,promoted,copy_d2h,&ctx))++demotions_saved;
    }
    // A prefill's seeds for one layer (seed_routes before its prepare): delegates quota, bounded prompt heat, and
    // warm-prompt topic-shift swap selection to vram_slot_table::plan_layer_seeds(), then rescues any evicted
    // preloaded VRAM-only victims via D2H after releasing lifecycle_mutex.
    void plan_sink_seeds(const ssd_vram_request * r,int count,const std::vector<int32_t> & routes){
        sink_seed_slot.assign(size_t(count),-1);
        sink_seed_pending.assign(size_t(count),0);
        if(!count || routes.size()!=size_t(count) || !table)return;
        struct seed_demotion { int slot; ssd_vram_request victim; };
        std::vector<seed_demotion> demotions;
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            const int layer=r[0].layer;
            if(poisoned || !has_storage() || is_homed(layer) || std::find(table->pool_layers.begin(),table->pool_layers.end(),layer)==table->pool_layers.end())return;
            if(seed_plan_generation!=prompt_count){seed_plan_generation=prompt_count;seed_planned.clear();seed_swap_bytes_used=0;}
            if(!seed_planned.insert(layer).second)return; // a later pass of the prompt: its first one planned the layer
            size_t left=0,total_class=0;
            const uint8_t cls=table->class_of(layer);
            for(int id:table->pool_layers){
                if(is_homed(id) || table->class_of(id)!=cls)continue;
                ++total_class;
                left+=(id==layer || !seed_planned.count(id));
            }
            const expert_format * lf=format_of(layer);
            const uint64_t xfer_bytes=lf?uint64_t(moved_bytes(*lf)):uint64_t(class_bytes[cls]);
            const auto planned=table->plan_layer_seeds(
                r,routes.data(),size_t(count),left,total_class,prompt_count>1,xfer_bytes,seed_swap_bytes_used);
            for(const auto & p:planned){
                seeds.push_back({p.slot,r[size_t(p.request_index)],0});
                sink_seed_slot[size_t(p.request_index)]=p.slot;
                if(p.swapped)++seeds_swapped;
                if(p.has_evicted)demotions.push_back({p.slot,p.evicted});
            }
            seeds_planned+=planned.size();
        }
        for(const auto & d:demotions)demote_victim(d.slot,d.victim,nullptr);
    }
    // The seed still to copy for request `request` of the prepared union, or null: none planned, already copied, or
    // dropped with a block given back. Looked up by slot, so a dropped one is never written.
    pending_seed * sink_seed(int32_t request){
        if(request<0 || size_t(request)>=sink_seed_slot.size() || sink_seed_slot[size_t(request)]<0)return nullptr;
        for(auto it=seeds.rbegin();it!=seeds.rend();++it){
            if(it->slot==sink_seed_slot[size_t(request)])return it->roles==7?nullptr:&*it;
        }
        return nullptr;
    }
    // The roles of a seed the CPU computes, from its caller's payload (a ring slot or a RAM cache slot) into its slot,
    // on the host seed stream; wait_host_seed returns once they are in. In place the device reads the host's pages, so
    // the copy is a device copy and never staged through a host thread.
    void seed_from_host(int32_t request,const void * const * data){
        pending_seed * s=sink_seed(request);
        if(!s)return;
        for(int role=0;role<3;++role)if(!data[role])throw std::runtime_error("null seed payload");
        const expert_format & F=now();
        cuda_check(cudaSetDevice(device));
        if(!seed_host_stream)cuda_check(cudaStreamCreateWithFlags(&seed_host_stream,cudaStreamNonBlocking));
        if(sink_seed_events.size()<sink_seed_slot.size())sink_seed_events.resize(sink_seed_slot.size(),nullptr);
        cudaEvent_t & done_event=sink_seed_events[size_t(request)];
        if(!done_event)cuda_check(cudaEventCreateWithFlags(&done_event,cudaEventDisableTiming));
        const cudaMemcpyKind kind=host_readable?cudaMemcpyDeviceToDevice:cudaMemcpyHostToDevice;
        copy_roles(slot_base(size_t(s->slot)),data,F,kind,seed_host_stream);
        cuda_check(cudaEventRecord(done_event,seed_host_stream));
        sink_seed_pending[size_t(request)]=1;
        s->roles=7;seed_copies+=3;seed_bytes+=moved_bytes(F);
    }
    void wait_host_seed(int32_t request){
        if(request<0 || size_t(request)>=sink_seed_pending.size() || !sink_seed_pending[size_t(request)])return;
        cuda_check(cudaSetDevice(device));cuda_check(cudaEventSynchronize(sink_seed_events[size_t(request)]));
        sink_seed_pending[size_t(request)]=0;
    }
    // Waits for the seed copies, then drops the seeds in slots from `first` on (a block given back, or all of them).
    // Requires lifecycle_mutex.
    void cancel_seeds(size_t first=0){
        if(seeds.empty())return;
        cuda_check(cudaSetDevice(device));if(seed_stream)cuda_check(cudaStreamSynchronize(seed_stream));
        if(seed_host_stream)cuda_check(cudaStreamSynchronize(seed_host_stream));
        const auto end=std::remove_if(seeds.begin(),seeds.end(),[&](const pending_seed & s){
            if(size_t(s.slot)<first)return false;
            if(table)table->cancel_cold_prefill(size_t(s.slot),s.key);
            ++seeds_cancelled;return true;});
        seeds.erase(end,seeds.end());
    }
    // A pass is over (the prompt's next pass begins, or the decode phase completes the prefill): its seeds are
    // published once their copies are done; one missing a role (its pass ended early) is dropped. Requires
    // lifecycle_mutex.
    void publish_seeds(){
        if(seeds.empty())return;
        const auto start=clock_type::now();
        cuda_check(cudaSetDevice(device));if(seed_stream)cuda_check(cudaStreamSynchronize(seed_stream));
        if(seed_host_stream)cuda_check(cudaStreamSynchronize(seed_host_stream));
        seed_wait_us+=micros(start);
        size_t published=0,cancelled=0;
        for(const auto & s:seeds){
            if(s.roles==7){table->publish_cold_prefill(size_t(s.slot),s.key);++published;}
            else{table->cancel_cold_prefill(size_t(s.slot),s.key);++cancelled;}
        }
        seeds_published+=published;seeds_cancelled+=cancelled;
        std::fprintf(stderr,"[ssd_vram_seed] event=publish layers=%zu seeded=%zu swapped=%llu cancelled=%zu slots=%zu copies=%llu bytes=%llu wait_us=%.0f\n",
            seed_planned.size(),published,(unsigned long long)seeds_swapped,cancelled,table->slots.size(),(unsigned long long)seed_copies,(unsigned long long)seed_bytes,
            seed_wait_us);
        seeds.clear();
    }
    bool allocate_block(size_t count,const char * reason){
        if(!elastic_active || !count || count>elastic_block_slots || slot_locations.size()+count>max_slots)return false;
        ++malloc_calls;
        if(fail_malloc_at && malloc_calls==fail_malloc_at){
            std::fprintf(stderr,"[ssd_vram_elastic] event=grow status=injected_fail reason=%s call=%llu slots=%zu\n",
                reason,(unsigned long long)malloc_calls,count);return false;
        }
        const size_t first=slot_locations.size();
        char * data=nullptr;const size_t bytes=size_t(span_bytes(first,count));
        cuda_check(cudaSetDevice(device));const cudaError_t rc=allocate_dram(&data,bytes);
        if(rc!=cudaSuccess){(void)cudaGetLastError();std::fprintf(stderr,"[ssd_vram_elastic] event=grow status=oom reason=%s slots=%zu bytes=%zu\n",reason,count,bytes);return false;}
        blocks.push_back({data,first,count,bytes});
        for(size_t i=0,at=0;i<count;++i){slot_locations.push_back(data+at);at+=slot_bytes(first+i);}
        capacity_bytes+=bytes;
        if(table && table->slots.size()<slot_locations.size())table->resize_global(slot_locations.size());
        publish_reserve();
        return true;
    }
    // `who`: the tier's own growth (gpu_tier), or a prompt pass's engine (pass), which the RAM cache gives room for
    // and only this process's own limits refuse.
    ssd::host::allocation_ticket take_unified(size_t bytes, ssd::host::requester who = ssd::host::requester::gpu_tier) {
        if (!unified || !host_client) { return {}; } // explicit legacy fixtures have no L3 services
        auto state = host_client->state();
        if (!state || !state.value.configured || !state.value.unified) {
            throw std::runtime_error("unified tier has no configured shared DRAM budget");
        }
        auto reservation = host_client->take(0, bytes, who, false, ssd::host::allocation_class::tracked);
        if (!reservation) {
            if (reservation.code == ssd::status::resource) { throw host_budget_refused(reservation.error); }
            throw std::runtime_error(reservation.error);
        }
        return std::move(reservation.value);
    }
    // Allocation and physical first touch stay inside the pending reservation.
    // Only fresh storage is cleared; valid residents and uploads are untouched.
    cudaError_t allocate_dram(char ** output, size_t bytes) {
        ssd::host::allocation_ticket ticket;
        try { ticket = take_unified(bytes); }
        catch (const host_budget_refused &) { return cudaErrorMemoryAllocation; } // optional cache growth stops safely
        char * data = nullptr;
        cudaError_t rc = cudaMalloc(reinterpret_cast<void **>(&data), bytes);
        if (rc == cudaSuccess && unified && host_client) {
            rc = cudaMemset(data, 0, bytes);
            if (rc == cudaSuccess) { rc = cudaDeviceSynchronize(); }
            if (rc != cudaSuccess) { (void) cudaFree(data); data = nullptr; }
        }
        // the caller adds the storage to its own counts after this returns
        if (rc == cudaSuccess) { ggml_memory_query::instance().hold(device, ssd::gpu::device_pages(bytes)); publish_storage(bytes); ticket.commit(); }
        *output = rc == cudaSuccess ? data : nullptr;
        return rc;
    }
    cudaError_t free_dram(char * data, size_t bytes) {
        ggml_memory_query::instance().release(device, ssd::gpu::device_pages(bytes));
        return cudaFree(data);
    }
    // The engines' device memory is part of what this process holds: the prefill engine's, which grows and goes with
    // each pass, and the decode engines', which a decode step of several rows grows.
    void publish_engine_held() {
        const size_t now = (group ? group_api->device_bytes(group) : 0) + decode_engine_device.load();
        const auto & q = ggml_memory_query::instance();
        if (now > engine_held) { q.hold(device, now - engine_held); }
        else if (now < engine_held) { q.release(device, engine_held - now); }
        engine_held = now;
    }
    // Before a block goes: its most valuable entries move into the slots of the least valuable ones below it, empty
    // ones first (vram_slot_table::compaction), so that a shrink gives up the coldest entries the tier holds rather
    // than whatever the block holds (after a decode, its latest admissions). Whole slots, copied in device memory (a
    // memcpy on unified memory) while no layer runs. Returns the moves.
    size_t compact_into(size_t keep){
        if(!table || !keep)return 0;
        const auto moves=table->compaction(keep);
        if(moves.empty())return 0;
        cuda_check(cudaSetDevice(device));
        for(const auto & m:moves){
            cuda_check(cudaMemcpy(slot_base(m.second),slot_base(m.first),slot_bytes(m.first),cudaMemcpyDefault));
            table->move_entry(m.first,m.second);
        }
        compaction_moves+=moves.size();
        return moves.size();
    }
    size_t blocks_for_shortfall(size_t shortfall,size_t max_blocks) const{
        const size_t limit=std::min(max_blocks,blocks.size());
        if(limit==0)return 0;
        size_t count=0,sum=0;
        while(count<limit){
            const size_t b=blocks[blocks.size()-1-count].bytes;
            sum=b>SIZE_MAX-sum?SIZE_MAX:sum+b;
            ++count;
            if(sum>=shortfall)break;
        }
        return count;
    }
    // Frees the last `n_blocks` blocks with a single cancel_seeds and single-pass compaction
    // straight into [0, keep_slot), avoiding O(k^2) cascading copies across doomed tail blocks.
    bool free_last_blocks(size_t n_blocks,const char * reason,bool reactive){
        n_blocks=std::min(n_blocks,blocks.size());
        if(!n_blocks)return false;
        const size_t keep_slot=blocks[blocks.size()-n_blocks].first_slot;
        cancel_seeds(keep_slot);
        const size_t moved=std::strcmp(reason,"release")?compact_into(keep_slot):0;
        size_t freed_slots=0,freed_bytes=0,freed_count=0;
        bool touched_base=false;
        const auto sync_partial_on_error=[&]() noexcept {
            if(!freed_count)return;
            const size_t rem_slots=blocks.empty()?0:blocks.back().first_slot+blocks.back().slot_count;
            try{if(table)table->resize_global(rem_slots);}catch(...){}
            slot_locations.resize(rem_slots);
            try{publish_storage();}catch(...){}
        };
        cuda_check(cudaSetDevice(device));
        for(size_t i=0;i<n_blocks;++i){
            const auto block=blocks.back();
            ++free_calls;
            if(fail_free_at && free_calls==fail_free_at){
                sync_partial_on_error();poisoned=true;publish_reserve();
                throw std::runtime_error("injected elastic cudaFree failure");
            }
            const cudaError_t rc=free_dram(block.data,block.bytes);
            if(rc!=cudaSuccess){
                (void)cudaGetLastError();
                sync_partial_on_error();poisoned=true;publish_reserve();
                throw std::runtime_error(std::string("elastic cudaFree failed: ")+cudaGetErrorString(rc));
            }
            blocks.pop_back();capacity_bytes-=block.bytes;
            freed_slots+=block.slot_count;freed_bytes+=block.bytes;++freed_count;
            if(block.first_slot<base_slots)touched_base=true;
            if(reactive){++reactive_blocks;if(block.first_slot<base_slots)++base_blocks_reclaimed;}
            else if(!std::strcmp(reason,"prefill"))++proactive_blocks;
        }
        if(table)table->resize_global(keep_slot);
        slot_locations.resize(keep_slot);publish_storage();publish_reserve();
        std::fprintf(stderr,"[ssd_vram_elastic] event=shrink status=pass reason=%s generation=%llu class=%s freed_slots=%zu freed_bytes=%zu moved=%zu slots=%zu blocks=%zu freed_blocks=%zu\n",
            reason,(unsigned long long)phase_generation,touched_base?"base":"elastic",freed_slots,
            freed_bytes,moved,slot_locations.size(),blocks.size(),freed_count);
        return true;
    }
    bool free_last_block(const char * reason,bool reactive){return free_last_blocks(1,reason,reactive);}
    // free_last_blocks while deferred uploads may still be in flight: waits once for their copies,
    // aborts reservations targeting slots >= keep_slot, then compacts and frees all `n_blocks`.
    // Requires lifecycle_mutex and a tier that is not busy().
    bool reclaim_last_blocks(size_t n_blocks,const char * reason,bool reactive){
        n_blocks=std::min(n_blocks,blocks.size());
        if(!n_blocks)return false;
        if(deferred_upload){
            drain_deferred();
            const size_t keep_slot=blocks[blocks.size()-n_blocks].first_slot;
            std::lock_guard<std::mutex> lock(mutex);
            for(auto & d:deferred){
                if(d.aborted || size_t(d.slot)<keep_slot)continue;
                if(table)table->cancel_upload(size_t(d.slot),d.key);
                d.aborted=true;++deferred_aborted;
            }
        }
        return free_last_blocks(n_blocks,reason,reactive);
    }
    bool reclaim_last_block(const char * reason,bool reactive){return reclaim_last_blocks(1,reason,reactive);}
    int reclaim_one(size_t requested,size_t * freed){
        if(!freed)return -1;
        *freed=0;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        // On unified memory every allocation comes out of the DRAM the tier holds, whatever the phase: its blocks answer
        // any that would fail while no layer holds them. A discrete GPU gives them back only while a phase armed the
        // reclaimer (a prefill's reserve); otherwise the next quiescent token boundary does (watermark_tick, owed).
        if(!elastic_active || poisoned)return poisoned?-1:0;
        const int later=!unified && blocks.size()>1?GGML_CUDA_RECLAIM_LATER:0;
        if(!reclaimer_armed && !unified){owed=owed || later;return later;}
        // A live layer holds its slots: the allocation fails as it would without the tier. Deferred uploads alone do
        // not stop a reclaim (reclaim_last_blocks waits for them and aborts the ones in the freed blocks).
        if(busy()){
            ++live_reclaim_refusals;
            std::fprintf(stderr,"[ssd_vram_elastic] event=reactive_reclaim status=live generation=%llu request_bytes=%zu refusals=%llu\n",
                (unsigned long long)phase_generation,requested,(unsigned long long)live_reclaim_refusals);
            owed=owed || later;
            return later;
        }
        ++phase_reclaim_requests;
        size_t n_blocks=1;
        if(requested>0 && blocks.size()>1){
            size_t free_bytes=0,total=0;
            cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
            if(total>0){
                const size_t reserve=(!unified && watermark)?(watermark_low_mib<<20):0;
                constexpr size_t page_bytes=size_t(2)<<20;
                const size_t req_aligned=requested>(SIZE_MAX-(page_bytes-1))?SIZE_MAX:ssd::gpu::device_pages(requested);
                const size_t need=req_aligned>SIZE_MAX-reserve?SIZE_MAX:req_aligned+reserve;
                const size_t shortfall=need>free_bytes?need-free_bytes:0;
                n_blocks=blocks_for_shortfall(shortfall,blocks.size());
            }
        }
        const size_t before=capacity_bytes;
        if(!reclaim_last_blocks(n_blocks,"oom",true))return 0;
        *freed=before-capacity_bytes;
        std::fprintf(stderr,"[ssd_vram_elastic] event=reactive_reclaim status=pass generation=%llu request_bytes=%zu freed_bytes=%zu below_base=%d\n",
            (unsigned long long)phase_generation,requested,*freed,slot_locations.size()<base_slots?1:0);
        return 1;
    }
    // Slots of the first allocation. A byte budget (vram.budget=N) is the base. Without one (auto, elastic only) the
    // tier starts from one block and grows into what is free. The caller has checked that one slot fits above the
    // safety reserve.
    size_t initial_slots(size_t free_bytes,size_t logical_max,bool global) const{
        if(budget==automatic_budget && elastic_requested && global && keep_across_requests){
            const size_t low=watermark_low_mib<<20,above=free_bytes>low?slots_within(0,free_bytes-low,elastic_block_slots,global):0;
            return std::min(logical_max,std::max<size_t>(1,above));
        }
        return slots_within(0,std::min<uint64_t>(budget,free_bytes-safety_bytes),logical_max,global);
    }
    void configure_elastic(bool global,size_t logical_max){
        elastic_active=elastic_requested && global && keep_across_requests;
        max_slots=logical_max;
        if(elastic_max_slots)max_slots=std::min(max_slots,std::max(base_slots,elastic_max_slots));
        if(!elastic_active){
            if(elastic_requested)std::fprintf(stderr,"[ssd_vram_elastic] event=disabled global_pool=%d keep_across_requests=%d\n",int(global),int(keep_across_requests));
            return;
        }
        blocks.reserve((max_slots+elastic_block_slots-1)/elastic_block_slots);
        slot_locations.reserve(max_slots);table->reserve_global(max_slots);
    }
    // The base is what was free at its start less the safety reserve (initial_slots). Device memory keeps moving
    // after that measure (kernels load on first use, the first decode step's buffers), so a block that does not fit
    // ends the base at the blocks already allocated, as a decode growth ends, and the watermarks hold the margin
    // from the next token boundary on. Only a base without a single block fails.
    bool allocate_base(bool allow_defer=false){
        while(slot_locations.size()<base_slots){
            const size_t count=std::min(elastic_block_slots,base_slots-slot_locations.size());
            if(allocate_block(count,"base"))continue;
            if(blocks.empty()){
                if(allow_defer)return false;
                throw std::runtime_error("elastic VRAM base allocation failed");
            }
            std::fprintf(stderr,"[ssd_vram_elastic] event=base_short planned_slots=%zu slots=%zu blocks=%zu\n",
                base_slots,slot_locations.size(),blocks.size());
            base_slots=slot_locations.size();
            if(table)table->resize_global(base_slots);
            break;
        }
        register_oom_reclaimer();
        return true;
    }
    void prepare_prefill_reclaim(){
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(!elastic_active)return;
        if(poisoned)throw std::runtime_error("elastic VRAM tier is poisoned");
        if(!quiescent())throw std::runtime_error("elastic VRAM prefill transition is not quiescent");
        ++phase_generation;reclaimer_armed=false;
        cuda_check(cudaSetDevice(device));size_t total=0;mem_info(&phase_free_before,&total);
        phase_slots_before=slot_locations.size();
        phase_reactive_start=reactive_blocks;phase_base_reclaimed_start=base_blocks_reclaimed;phase_reclaim_requests=0;
        const size_t planned_blocks=elastic_demand_reclaim?0:
            (slot_locations.size()>base_slots?(slot_locations.size()-base_slots+elastic_block_slots-1)/elastic_block_slots:0);
        if(!elastic_demand_reclaim && slot_locations.size()>base_slots){
            size_t n=0;
            while(n<blocks.size() && blocks[blocks.size()-1-n].first_slot+blocks[blocks.size()-1-n].slot_count>base_slots)++n;
            if(n>0)free_last_blocks(n,"prefill",false);
        }
        decode_growth_done=false;
        reclaimer_armed=true;
        const uint64_t safety=uint64_t(elastic_safety_blocks)*uint64_t(elastic_block_slots)*uint64_t(stride)+
            uint64_t(elastic_safety_mib)*uint64_t(1U<<20);
        std::fprintf(stderr,"[ssd_vram_elastic] event=prefill_armed generation=%llu policy=%s free_before=%zu safety_bytes=%llu slots_before=%zu slots_after=%zu planned_blocks=%zu blocks=%zu base_slots=%zu\n",
            (unsigned long long)phase_generation,elastic_demand_reclaim?"demand":"base",phase_free_before,
            (unsigned long long)safety,phase_slots_before,slot_locations.size(),planned_blocks,blocks.size(),base_slots);
    }
    // start: when the caller began to wait for the growth, for the receipt's duration
    void grow_decode_locked(clock_type::time_point start=clock_type::now()){
        if(!elastic_active || poisoned || !table)return;
        if(busy() || !deferred_settled())throw std::runtime_error("elastic VRAM decode grow is not quiescent");
        // a tier made at load takes the card from here: what it offers now, after the allocations nothing counts, is
        // what the reserve is kept against
        if(growth_deferred){ggml_memory_query::instance().anchor(device);growth_deferred=false;}
        size_t free_bytes=0,total=0;cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
        const uint64_t safety=uint64_t(elastic_safety_blocks)*uint64_t(elastic_block_slots)*uint64_t(stride)+
            uint64_t(elastic_safety_mib)*uint64_t(1U<<20);
        const size_t before=slot_locations.size();
        const size_t available=free_bytes>safety?slots_within(before,free_bytes-size_t(safety),max_slots-std::min(max_slots,before)):0;
        const size_t target=std::min(max_slots,before+available);
        while(slot_locations.size()<target){
            const size_t count=std::min(elastic_block_slots,target-slot_locations.size());
            // A block can cost more than the estimate it was planned from (page cache that will not be reclaimed on
            // unified memory, the device's pages on a discrete GPU): measure again before each one.
            size_t now=0,t=0;mem_info(&now,&t);if(now<safety+span_bytes(slot_locations.size(),count))break;
            if(!allocate_block(count,"decode"))break;
        }
        // a card filled to the margin: the margin is what allocations can still get
        if(!unified && target<max_slots){
            measure_withheld();
            size_t now=0,t=0;mem_info(&now,&t);
            while(now<safety && blocks.size()>1){
                const size_t n=blocks_for_shortfall(size_t(safety)-now,blocks.size()-1);
                if(!free_last_blocks(n,"withheld",false))break;
                mem_info(&now,&t);
            }
        }
        owed=owed_hold=false;
        ++grow_events;
        decode_growth_done=true;
        std::fprintf(stderr,"[ssd_vram_elastic] event=decode_grow generation=%llu status=pass epoch=%llu token=%llu decode_token=%llu us=%.0f before_slots=%zu target_slots=%zu after_slots=%zu added_slots=%lld blocks=%zu free_before=%zu safety_blocks=%zu safety_mib=%zu safety_bytes=%llu\n",
            (unsigned long long)phase_generation,(unsigned long long)epoch,(unsigned long long)token,
            (unsigned long long)phase_decode_tokens,micros(start),before,target,slot_locations.size(),
            (long long)slot_locations.size()-(long long)before, // negative when the withheld pass gave blocks back
            blocks.size(),free_bytes,elastic_safety_blocks,elastic_safety_mib,(unsigned long long)safety);
    }
    // Decode growth leaves only the elastic safety margin free, and device memory keeps moving after it:
    // CUDA graphs are instantiated per shape (each time the context crosses a 256-position bucket), a
    // longer context grows the reserved graph, kernels load on first use. Instead of predicting all of
    // that with one fixed margin, measure free memory at every decode token boundary and hold it between
    // the watermarks: below the low one give the last block back, above the high one grow back to the
    // safety margin. An allocation that failed does not show in free memory: one the tier could not give way to
    // (owed) gets a block back at the next boundary, kept free until the next decode growth. A discrete GPU resizes
    // only a quiescent tier; a busy boundary waits for the next one. On unified memory deferred uploads do not stop a
    // resize (they are settled first, and only when there is one).
    void watermark_tick(){
        if(!watermark || !elastic_active || poisoned || !table || !decode_growth_done)return;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        ++watermark_ticks;
        if(unified?busy():!quiescent()){++watermark_busy;return;}
        size_t free_bytes=0,total=0;cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
        watermark_free_min=std::min(watermark_free_min,free_bytes);
        // an allocation failed since the last boundary (a CUDA graph's, which the driver makes): free memory did not
        // show it, so give a block back now and keep it free for the retry
        if(owed){
            owed=false;owed_hold=true;
            if(blocks.size()>1 && free_last_block("owed",true))++watermark_shrinks;
            return;
        }
        const size_t low=watermark_low_mib<<20,high=watermark_high_mib<<20;
        const size_t safety=size_t(elastic_safety_blocks)*elastic_block_slots*stride+(elastic_safety_mib<<20);
        if(free_bytes<low){
            if(blocks.size()>1 && (unified?reclaim_last_block("watermark",false):free_last_block("watermark",false))){
                ++watermark_shrinks;
                std::fprintf(stderr,"[ssd_vram_elastic] event=watermark_shrink token=%llu free_before=%zu low_bytes=%zu slots=%zu shrinks=%llu\n",
                    (unsigned long long)token,free_bytes,low,slot_locations.size(),(unsigned long long)watermark_shrinks);
            }
            return;
        }
        if(owed_hold || free_bytes<=high || free_bytes<=safety || slot_locations.size()>=max_slots)return;
        if(unified && !settle())return;
        const size_t before=slot_locations.size();
        const size_t target=std::min(max_slots,before+slots_within(before,free_bytes-safety,max_slots-std::min(max_slots,before)));
        while(slot_locations.size()<target){
            const size_t count=std::min(elastic_block_slots,target-slot_locations.size());
            size_t now=0,t=0;mem_info(&now,&t);if(now<std::max(high,safety)+span_bytes(slot_locations.size(),count))break;
            if(!allocate_block(count,"watermark"))break;
        }
        if(slot_locations.size()>before){
            ++watermark_grows;
            std::fprintf(stderr,"[ssd_vram_elastic] event=watermark_grow token=%llu free_before=%zu high_bytes=%zu added_slots=%zu slots=%zu grows=%llu\n",
                (unsigned long long)token,free_bytes,high,slot_locations.size()-before,slot_locations.size(),(unsigned long long)watermark_grows);
        }
    }
    // A tier retained from decode leaves only the watermark margin free, often less than the prefill transient
    // scratch; without the scratch the whole prefill falls back to the CPU. Give blocks back for it, as
    // the engine's reserve does.
    void make_room_for_prefill_transient(size_t slots){
        if(!elastic_active || prefill_transient_arena || !stride || !slots)return;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(!quiescent())return;
        size_t free_bytes=0,total=0;
        cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
        const size_t need=stride*slots+watermark_low_mib*size_t(1024*1024);
        while(free_bytes<need && !blocks.empty()){
            const size_t n=blocks_for_shortfall(need-free_bytes,blocks.size());
            if(!free_last_blocks(n,"prefill_scratch",false))break;
            mem_info(&free_bytes,&total);
        }
    }
    void allocate_prefill_transient(size_t slots){
        if(prefill_transient_arena || !stride || !slots)return;
        const size_t bytes=stride*slots;
        cuda_check(cudaSetDevice(device));
        const cudaError_t rc=allocate_dram(&prefill_transient_arena,bytes);
        if(rc==cudaSuccess){
            prefill_transient_bytes=bytes;
            std::fprintf(stderr,"[ssd_vram_prefill_scratch] status=ready bytes=%zu slots=%zu ram_min_routes=%zu ssd_min_routes=%zu displacement_slots=0\n",
                bytes,slots,size_t(0),size_t(0));
        }else{
            (void)cudaGetLastError();
            std::fprintf(stderr,"[ssd_vram_prefill_scratch] status=unavailable bytes=%zu slots=%zu ram_min_routes=%zu ssd_min_routes=%zu error=%s fallback=cpu\n",
                bytes,slots,size_t(0),size_t(0),cudaGetErrorString(rc));
        }
    }
    // The storage at load (ssd_vram_elastic_api reserve), so that the first request's prefill has a tier to seed.
    // Unified memory grows it into mem_info there, as the first decode token would grow it, and the page population
    // leaves the request path; only the first prefill's graph and workspace are taken back and regrown at the token
    // boundary after its first decode step, as for every later request. A discrete card cannot give way to the device
    // memory nothing counts (kernels load on first use, libraries create their handles, and such an allocation that
    // fails is fatal), and most of it comes in the first passes: so its tier starts from one block, and grows into the
    // card at the first phase boundary after a prefill pass showed that memory had stopped moving (observe_settle),
    // or at the first decode token at the latest. Only an automatic elastic tier starts from one block: a byte budget
    // is its base, taken at the first decode token as before.
    void reserve(){
        if(ungated_prefill || table || has_storage() || active_priority.empty())return;
        const auto & q=ggml_memory_query::instance();
        int current=device;
        if(current<0)cuda_check(cudaGetDevice(&current));else cuda_check(cudaSetDevice(current));
        const bool on_unified=q.unified && q.unified(current);
        if(!on_unified && !(budget==automatic_budget && elastic_requested && configuration.global && keep_across_requests))return;
        const auto start=clock_type::now();
        growth_deferred=!on_unified;
        initialize_format(active_priority.front(),true);
        if(!table || !elastic_active){growth_deferred=false;return;}
        if(growth_deferred)return;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        grow_decode_locked(start);
    }
    // At load, after the load's passes (ssd_vram_elastic_api preload_slots): a tier made at load whose memory settled
    // in them grows into the card first, as the first request's begin would have grown it; then the slots no entry
    // holds, which preload may fill.
    size_t preload_slots(){
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(ungated_prefill || !table || !has_storage() || poisoned || active || prefill_live)return 0;
        if(elastic_active && growth_deferred && settled)grow_decode_locked();
        return table->empty_slots();
    }
    // At load (ssd_vram_elastic_api preload): one expert no request has named into an empty slot, its three roles
    // copied from host memory (data, as the layer's format lays them out), the entry preloaded (vram-slot-table.h).
    // False when no slot is empty or the tier holds the expert already.
    bool preload(const ssd_vram_request & r,const void * const * data){
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if(!table || !has_storage() || poisoned || active || prefill_live || is_homed(r.layer) || size_t(r.layer)>=table->layers.size())return false;
        const expert_format * x=format_of(r.layer);
        if(!x)return false;
        static const char * const refused="preloaded expert has another layout than its layer's format";
        for(int role=0;role<3;++role)if(!data[role])throw std::runtime_error(refused);
        check_roles(size_t(x-formats.data()),r.role,refused); // the sink names the roles as decode does: their payload
        const int slot=table->reserve_preload(r);
        if(slot<0)return false;
        try{
            cuda_check(cudaSetDevice(device));
            char * dst=slot_base(size_t(slot));
            bool padded=false;
            for(int role=0;role<3;++role){
                const size_t n=x->payload[role]; // what the source holds: a role's payload, maybe short of the padded role
                cuda_check(cudaMemcpy(dst,data[role],n,cudaMemcpyDefault));
                if(x->role_bytes[role]>n){cuda_check(cudaMemset(dst+n,0,x->role_bytes[role]-n));padded=true;}
                dst+=x->role_bytes[role];
            }
            if(padded)cuda_check(cudaStreamSynchronize(nullptr)); // the memsets, before a tier stream reads the slot
        }catch(...){table->cancel_upload(size_t(slot),r);throw;}
        table->publish_cold_prefill(size_t(slot),r);
        return true;
    }
    // A prefill layer boundary of a tier made at load on a discrete GPU, before the layer takes anything: free memory
    // found where the boundary before it in this phase left it shows that the pass's kernels and library handles hold
    // their memory. On an RTX 5090 with DeepSeek V4.1 they took 110 MiB in the first two layers of the load's first
    // pass and 38 MiB in those of the first long prompt, and nothing in any later layer.
    void observe_settle(){
        size_t free_bytes=0,total=0;cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
        settled=settled || free_bytes==settle_free;
        settle_free=free_bytes;
    }
    // A prefill pass of ntokens tokens, announced before each layer's reads start: the batched engine's buffers for
    // this pass, elastic tier blocks given back for them first. A pass of the vector engine (one token) needs none.
    // They are released before decode grows the tier, so a short pass after a long one reserves for itself.
    void reserve_prefill_engine(int ntokens){
        if(ntokens<1)throw std::runtime_error("invalid grouped prefill engine reserve");
        // a cold prefill's first layer announces its pass before prepare creates the engine, which reserves then
        group_wanted_rows=ungated_prefill || ntokens>vector_tokens?ntokens:0;
        if(group_wanted_rows && group)reserve_group_optional(group_wanted_rows);
    }
    // The engine for a pass of ntokens as the prompt's graph is reserved (ssd_vram_elastic_api reserve_pass): its
    // buffers then come from the room the graph's ubatch is sized in, while the tier can still give blocks back;
    // reserved at the pass's first layer instead, after the graph has taken what was free, they can find none left.
    // Held at exactly this size: a smaller ubatch tried after a larger one was refused gives the larger's rows back.
    void reserve_prefill_pass(int ntokens){
        if(ntokens<0)throw std::runtime_error("invalid grouped prefill pass reserve");
        if(ntokens==0){
            group_wanted_rows=0;
            if(group && group_rows>0){drain();release_group();}
            return;
        }
        const int rows=ungated_prefill || ntokens>vector_tokens?ntokens:0;
        if(group && group_rows>rows){drain();release_group();}
        reserve_prefill_engine(ntokens);
    }
    // rows input rows a layer (and up to 16 routes a row); grows only (release frees it). Made room for like the
    // transient scratch: the pass's buffers, against what is free and the pass buffers the engine frees to grow (it
    // keeps its fixed scratch). An engine without its fixed scratch reserves it again, priced at what its previous
    // reservation measured (group_fixed_bytes); nothing has measured it before the first, which a server's load-time
    // pass makes. The card can give the engine more than these prices (whole 2 MiB pages, kernels loaded on first
    // use), so the reclaimer is armed for the reserve, as for the prefill graph's: the engine's allocations retry
    // through it, and one a price leaves short gets a block back. The graph's reserve has disarmed it by then, and the
    // tier is quiescent until the pass's reads.
    void reserve_group(int rows){
        if(!group || rows<=group_rows)return;
        cuda_check(cudaSetDevice(device));
        const size_t held=group_api->device_bytes(group);
        vram_group_geometry g={};group_api->geometry(group,&g);
        const size_t fixed=held?size_t(g.fixed_bytes):group_fixed_bytes;
        const size_t freed=held>fixed?held-fixed:0;
        const size_t need=size_t(rows)*(2*size_t(latent)*sizeof(float)+16*(sizeof(int32_t)+sizeof(float)))+(held?0:fixed);
        if(elastic_active){
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if(!quiescent())throw std::runtime_error("grouped prefill engine reserve requires a quiescent VRAM tier");
            size_t free_bytes=0,total=0;
            mem_info(&free_bytes,&total);
            const size_t safety=watermark_low_mib*size_t(1024*1024);
            const size_t target=need>SIZE_MAX-safety?SIZE_MAX:need+safety;
            while(!blocks.empty()){
                const size_t avail=free_bytes>SIZE_MAX-freed?SIZE_MAX:free_bytes+freed;
                if(avail>=target)break;
                const size_t n=blocks_for_shortfall(target-avail,blocks.size());
                if(!free_last_blocks(n,"prefill_engine",false))break;
                mem_info(&free_bytes,&total);
            }
        }
        const size_t pass_known=size_t(rows)*(4*size_t(latent)*sizeof(float)+32*(sizeof(int32_t)+sizeof(float)));
        // The pass buffers have an exact host+device price, the fixed scratch its last measured one; device memory
        // beyond them (kernels loaded on first use) remains covered by the process margin. On unified memory they are
        // a prompt pass's memory, as the CPU executor's workspace is (ssd::host::requester::pass).
        auto ticket=take_unified(pass_known+(held?0:fixed),ssd::host::requester::pass);
        char error[512]={};
        bool armed=false;
        if(elastic_active){std::lock_guard<std::mutex> lock(lifecycle_mutex);armed=reclaimer_armed;reclaimer_armed=true;}
        const int rc=group_api->reserve(group,rows,rows*16,error,sizeof(error));
        if(elastic_active){std::lock_guard<std::mutex> lock(lifecycle_mutex);reclaimer_armed=armed;}
        if(rc)throw std::runtime_error(error[0]?error:"grouped prefill engine reserve failed");
        publish_engine_held();
        ticket.commit();
        group_rows=rows;
        {vram_group_geometry reserved={};group_api->geometry(group,&reserved);group_fixed_bytes=size_t(reserved.fixed_bytes);}
        ssd_vram_prefill_lane l={};lane(l);
        std::fprintf(stderr,"[ssd_vram_prefill_engine] format=%s engine=batched in_place=%d route_bytes=%llu token_bytes=%llu "
            "output_bytes=%llu fixed_bytes=%llu bytes_per_token=%llu reserved_rows=%d device_bytes=%zu host_bytes=%zu\n",
            format_names().c_str(),l.in_place,
            (unsigned long long)l.route_bytes,(unsigned long long)l.token_bytes,(unsigned long long)l.output_bytes,
            (unsigned long long)l.fixed_bytes,(unsigned long long)l.bytes_per_token,rows,group_api->device_bytes(group),
            group_api->host_bytes(group));
    }
    void reserve_group_optional(int rows){
        if(!ungated_prefill){reserve_group(rows);return;}
        try{
            reserve_group(rows);
        }catch(const std::exception & e){
            char error[512]={};
            if(group_api->release(group,error,sizeof(error)))throw std::runtime_error(error);
            group_rows=0;group_output=nullptr;publish_engine_held();
            std::fprintf(stderr,"[ssd_vram_prefill_engine] ungated grouped workspace unavailable: %s fallback=cpu\n",e.what());
        }
    }
    void release_group(){
        if(!group || !group_rows)return;
        char error[512]={};
        if(group_api->release(group,error,sizeof(error)))throw std::runtime_error(error[0]?error:"grouped prefill engine release failed");
        publish_engine_held();
        group_rows=0;group_output=nullptr;
    }
    void phase_complete(bool decode){
        if(decode){prefill_transient_phase=false;prompt_open=false;}
        if(decode && group){drain();release_group();}
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        reclaimer_armed=false;
        init_deferred=false;
        if(decode && table)publish_seeds();
        if(decode && prefill_transient_arena){
            if(prefill_live || (table && !quiescent()))
                throw std::runtime_error("prefill scratch release is not quiescent");
            // the slots leave under the tier's lock: a probe copy into one (host_registered) holds it until done
            char * scratch=nullptr;
            {std::lock_guard<std::mutex> jobs(mutex);
                if(!done || prefill_queued || !upload_jobs.empty())
                    throw std::runtime_error("prefill scratch release has pending work");
                scratch=prefill_transient_arena;prefill_transient_arena=nullptr;}
            cuda_check(cudaSetDevice(device));cuda_check(free_dram(scratch,prefill_transient_bytes));
            std::fprintf(stderr,"[ssd_vram_prefill_scratch] status=released bytes=%zu phase=decode\n",prefill_transient_bytes);
            prefill_transient_bytes=0;publish_storage();
        }
        if(!elastic_active)return;
        // The server restores and reserves the decode graph before the first
        // decode cache begin().  A tier created outside decode was grown
        // against a larger graph, so re-arm growth here while the tier is
        // still quiescent.  Waiting for begin() is too late: the next
        // phase-complete callback can be request_end with deferred uploads
        // still in flight.
        if(decode && adopt_next_decode && !have_token)decode_growth_done=false;
        if(decode)phase_decode_tokens=0;
        // On unified memory the first decode step's own allocations (graph instantiation, the RAM cache filling
        // its slots) come out of the same memory, so the tier grows at the token boundary after that step,
        // when they are visible (begin -> grow_after_first_token).
        if(decode && !decode_growth_done && !unified)grow_decode_locked();
        else {
            size_t free_bytes=0,total=0;cuda_check(cudaSetDevice(device));mem_info(&free_bytes,&total);
            // Demand-driven OOM reclaims during prefill graph reservation can land right at zero free VRAM,
            // leaving no room for driver allocations (first-use kernel/module loads, kernargs) once the
            // reclaimer is disarmed. Restore the low watermark margin before prefill compute begins.
            if(!decode && !unified && watermark && quiescent()){
                const size_t headroom=std::max(watermark_low_mib,elastic_safety_mib)<<20;
                while(free_bytes<headroom && blocks.size()>1){
                    const size_t n=blocks_for_shortfall(headroom-free_bytes,blocks.size()-1);
                    if(!free_last_blocks(n,"prefill_headroom",false))break;
                    mem_info(&free_bytes,&total);
                }
            }
            std::fprintf(stderr,"[ssd_vram_elastic] event=prefill_disarmed generation=%llu policy=%s free_before=%zu free_after=%zu slots_before=%zu slots_after=%zu actual_reactive_blocks=%llu base_blocks_reclaimed=%llu allocation_retries=%llu blocks=%zu\n",
                (unsigned long long)phase_generation,elastic_demand_reclaim?"demand":"base",phase_free_before,free_bytes,
                phase_slots_before,slot_locations.size(),(unsigned long long)(reactive_blocks-phase_reactive_start),
                (unsigned long long)(base_blocks_reclaimed-phase_base_reclaimed_start),
                (unsigned long long)phase_reclaim_requests,blocks.size());
        }
    }
    void drain(){
        std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return done;});lock.unlock();
        if(!calls.empty()){cuda_check(cudaSetDevice(device));for(const auto & c:calls)wait_event(c.end);}
        if(upload_stream){const auto t=clock_type::now();cuda_check(cudaSetDevice(device));cuda_check(cudaStreamSynchronize(upload_stream));upload_wait_us+=micros(t);}
        if(host_copy_stream){cuda_check(cudaSetDevice(device));cuda_check(cudaStreamSynchronize(host_copy_stream));}
    }
    // Waits until every deferred upload has reached the device or failed. Completed entries stay for collect.
    void drain_deferred(){
        if(!deferred_upload)return;
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock,[&]{return std::all_of(deferred.begin(),deferred.end(),[](const deferred_job & d){return d.completed;});});
    }
    void release(){
        memory_sample("before_release");
        const auto release_start=memory_trace?clock_type::now():clock_type::time_point{};
        drain();drain_deferred();release_group();
        {std::lock_guard<std::mutex> lock(mutex);deferred.clear();}
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);reclaimer_armed=false;
            cancel_seeds();seed_planned.clear();seed_plan_generation=UINT64_MAX;
            if(table)table->abort();
            if(!blocks.empty())free_last_blocks(blocks.size(),"release",false);
            table.reset();elastic_active=false;decode_growth_done=false;base_slots=max_slots=0;slot_locations.clear();
            saved_heat.clear();saved_heat_step=0;
            if(homed_dirty){rebuild_active_priority();homed_dirty=false;}
            growth_deferred=settled=false;settle_free=SIZE_MAX;
            init_deferred=false;
            publish_reserve();
        }
        if(arena){cuda_check(cudaSetDevice(device));cuda_check(free_dram(arena,capacity_bytes));arena=nullptr;}
        if(prefill_transient_arena){
            cuda_check(cudaSetDevice(device));cuda_check(free_dram(prefill_transient_arena,prefill_transient_bytes));
            prefill_transient_arena=nullptr;prefill_transient_bytes=0;
        }
        capacity_bytes=0;have_token=false;failure.clear();active=false;pending_uploads.clear();
        adopt_next_decode=false;
        prefill_live=false;prefill_generation=0;prefill_queued=false;prefill_slots.clear();prefill_input.clear();
        {std::lock_guard<std::mutex> lock(mutex);prefill_launched=false;}
        prefill_routes.clear();prefill_weights.clear();prefill_output.clear();prefill_transient.clear();prefill_job_stats={};
        work.clear();output_rows.clear();output_weights.clear();
        {std::lock_guard<std::mutex> lock(mutex);release_calls();layer_input_ready=false;}
        free_host_scratch();publish_storage();
        if(memory_trace)memory_sample("after_release",micros(release_start));
    }
    void begin(uint64_t e,uint64_t t,bool decode){
        prefill_transient_phase=!decode;
        if(!decode)init_deferred=false;
        const bool new_prompt=!decode && !prompt_open;
        prompt_count+=new_prompt;prompt_open=!decode;
        if(!decode || !have_token || epoch!=e || token!=t)memory_token_report();
        if(homed_dirty && table){
            drain();drain_deferred();
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if(homed_dirty && quiescent())release_table_locked();
        }
        // Optional retention through prefill. A failure, or a decode token of a
        // different model/context epoch than the arena's, still releases it all.
        if(!decode && keep_across_requests && has_storage()){
            drain();drain_deferred();
            if(failure.empty()){
                have_token=false;active=false;
                free_host_scratch(); // the next decode allocates it again when a batch wants it
                // The pass before is over: its seeds go in, for this pass of its prompt as for the decode. A new prompt
                // gives up the seeds of the one before that its decode never selected; they keep their experts.
                if(table){
                    std::lock_guard<std::mutex> lock(lifecycle_mutex);
                    publish_seeds();
                    if(new_prompt)seeds_released+=table->release_unused_seeds();
                }
                // a tier made at load takes the card once a prefill pass showed the memory nothing counts settled
                if(elastic_active && growth_deferred && settled){std::lock_guard<std::mutex> lock(lifecycle_mutex);grow_decode_locked();}
                settle_free=SIZE_MAX; // this phase's passes compare among themselves
                if(elastic_active)prepare_prefill_reclaim();
                if(group){
                    make_room_for_prefill_transient(prefill_transient_slots);
                    allocate_prefill_transient(prefill_transient_slots);
                }
                return;
            }
            report("phase_release");release();
        }
        // A tier first allocated outside decode has no decode epoch yet. The
        // immediately following decode adopts it; any other epoch mismatch
        // still releases the arena exactly as before.
        if(decode && adopt_next_decode && has_storage() && !have_token){
            arena_epoch=e;
        }
        if(!decode || (have_token && epoch!=e) || (decode && has_storage() && arena_epoch!=e)){if(has_storage())report("phase_release");release();}
        // A decode phase begun without phase_complete(true), by a caller that reserves no decode graph: the prefill's
        // seeds go in before its first token, as they would at that completion.
        if(decode && table && !seeds.empty()){std::lock_guard<std::mutex> lock(lifecycle_mutex);publish_seeds();}
        const bool next_token=decode && (!have_token || epoch!=e || token!=t);
        if(next_token){
            if(table)table->next_token();
            have_token=true;
        }
        epoch=e;token=t;active=decode;
        if(next_token){
            // Give blocks back first if the floor or the demand grew.
            if(unified && elastic_active)reclaim_host(0,"floor");
            grow_after_first_token();watermark_tick();finish_host_probe();allocate_host_scratch();start_host_probe();update_admission();
        }
        if(decode)adopt_next_decode=false;
    }
    // Grouped prefill and the uploads that are not deferred; a decode layer's engine calls are the sink's thread's.
    void worker_loop(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            cv.wait(lock,[&]{return prefill_queued || !upload_jobs.empty() || stopping;});if(stopping)return;
            const bool grouped=prefill_queued;upload_job upload={};
            if(grouped){prefill_queued=false;if(timing)handoff_us+=micros(launch_time);}
            else{upload=upload_jobs.front();upload_jobs.pop_front();}
            lock.unlock();
            const auto t=clock_type::now();std::string error_text;
            try{
                cuda_check(cudaSetDevice(device));
                if(grouped)run_prefill_worker();else copy_upload(upload);
            }
            catch(const std::exception & e){error_text=e.what();}
            lock.lock();
            if(grouped)compute_us+=micros(t);
            if(!error_text.empty()){if(failure.empty())failure=error_text;upload_jobs.clear();}
            done=!prefill_queued && upload_jobs.empty();cv.notify_all();
        }
    }

    // The batched engine's layer, at launch (mutex held, the worker idle): its groups, the residents in request order
    // then the transients in their order; each group's routes, its tokens ascending with the weights of a token's
    // duplicate routes summed (a zero weight adds nothing); the compact rows, the tokens with GPU work in token order,
    // their input rows copied into the engine's page-locked staging.
    void build_group_layer(const uint8_t * q,size_t input_stride){
        const size_t requests=prefill_slots.size();
        std::vector<int32_t> group_of(requests,-1);
        group_request.clear();group_transient.clear();
        for(size_t r=0;r<requests;++r)if(prefill_slots[r]>=0){group_of[r]=int32_t(group_request.size());group_request.push_back(int32_t(r));group_transient.push_back(-1);}
        for(size_t t=0;t<prefill_transient.size();++t){
            const size_t r=size_t(prefill_transient[t].request_index);
            group_of[r]=int32_t(group_request.size());group_request.push_back(int32_t(r));group_transient.push_back(int32_t(t));
        }
        const size_t groups=group_request.size();
        std::vector<std::vector<vram_group_route>> per(groups);
        std::vector<int32_t> row_of(size_t(prefill_ntokens),-1);
        group_tokens.clear();
        for(int token=0;token<prefill_ntokens;++token){
            for(int slot=0;slot<prefill_nslots;++slot){
                const size_t route=size_t(token)*size_t(prefill_nslots)+size_t(slot);
                const int request=prefill_routes[route];
                const float weight=prefill_weights[route];
                if(request<0 || weight==0.0f || group_of[size_t(request)]<0)continue;
                if(row_of[size_t(token)]<0){row_of[size_t(token)]=int32_t(group_tokens.size());group_tokens.push_back(token);}
                auto & list=per[size_t(group_of[size_t(request)])];
                if(!list.empty() && list.back().row==row_of[size_t(token)])list.back().weight+=weight;
                else list.push_back({row_of[size_t(token)],weight});
            }
        }
        group_routes.clear();group_first.assign(1,0);
        for(const auto & list:per){group_routes.insert(group_routes.end(),list.begin(),list.end());group_first.push_back(int32_t(group_routes.size()));}
        // Every pass announces its tokens before its reads (reserve_accumulate, and reserve_pass with the prompt's graph),
        // which sizes the engine: a row for each of them, up to 16 routes a row. The tokens with GPU work are among
        // them, so a pass with more is a caller's fault, and its rows would not fit the engine's staging.
        if(int(group_tokens.size())>group_rows)
            throw std::runtime_error("grouped prefill pass has more tokens with GPU work than its announcement reserved");
        float * rows=group_api->input_rows(group);
        for(size_t row=0;row<group_tokens.size();++row)
            std::memcpy(rows+row*size_t(latent),q+size_t(group_tokens[row])*input_stride,size_t(latent)*sizeof(float));
        group_output=nullptr;
    }
    // The batched engine's pass: the residents' chains first (no wait: they fill the first copy's time), then the
    // transients, each as soon as its read is in: in place from host memory where the GPU reads it so and the caller
    // asked, else its copy into one of two device slots on the upload stream (behind the chain that last read the
    // slot), its chain waiting for the copy on the device. Nothing synchronizes per expert: a streamed transient's ring
    // slot goes back once its copy (or, in place, its chain) is done, polled between transients, and waited for only
    // when no read is in and a slot the I/O thread needs may be held. Times: the chains by the engine's events (each
    // a sample of the device or in-place line), the copies by events on the upload stream.
    void run_group_prefill_worker(){
        const vram_group_activation act={prefill_activation,prefill_post_norm.empty()?nullptr:prefill_post_norm.data(),prefill_post_norm_eps};
        const expert_format & F=now(); // the layer's: its slots' and transients' layout and the engine's format
        char error[512]={};
        const size_t groups=group_request.size(),count=prefill_transient.size(),residents=groups-count;
        if(group_tokens.empty()){
            // no route with a weight on the GPU's experts: nothing to compute; the streamed reads still give their slots back
            for(const auto & job:prefill_transient){
                if(!job.stage)continue;
                if(!job.stage(job.stage_context,job.request_index,0) || !job.stage(job.stage_context,job.request_index,1))
                    throw std::runtime_error("streamed SSD prefill read failed");
            }
            return;
        }
        if(group_api->begin_layer(group,int(cur),int(group_tokens.size()),group_routes.data(),group_first.data(),int(groups),
                &act,error,sizeof(error)))throw std::runtime_error(error[0]?error:"grouped prefill begin failed");
        for(size_t g=0;g<residents;++g){
            const vram_compute_expert w=roles_at(slot_base(size_t(prefill_slots[size_t(group_request[g])])),F);
            if(group_api->compute(group,int(g),&w,nullptr,nullptr,error,sizeof(error)))throw std::runtime_error(error[0]?error:"grouped prefill compute failed");
        }
        while(group_dma.size()<2*count){cudaEvent_t e=nullptr;cuda_check(cudaEventCreate(&e));group_dma.push_back(e);}
        std::vector<uint8_t> issued(count,0),locked(count,0);
        std::vector<double> staged_us(count,0.0);
        std::deque<std::pair<size_t,cudaEvent_t>> handback; // ring slots to give back once their event completes
        cudaEvent_t slot_done[2]={nullptr,nullptr};
        size_t next_slot=0,issued_count=0;
        double layer_read_wait_us=0.0;
        auto give_back=[&](size_t i){
            const auto & job=prefill_transient[i];
            if(job.stage && !job.stage(job.stage_context,job.request_index,1))throw std::runtime_error("streamed SSD prefill release failed");
        };
        auto give_back_done=[&](bool wait){
            while(!handback.empty()){
                const cudaError_t rc=wait?cudaEventSynchronize(handback.front().second):cudaEventQuery(handback.front().second);
                if(rc==cudaErrorNotReady)return;
                cuda_check(rc);
                give_back(handback.front().first);handback.pop_front();
                if(wait)return;
            }
        };
        try{
            while(issued_count<count){
                give_back_done(false);
                // a transient whose read is in (or a RAM one), else the first one left, once no ring slot it may need is
                // held by a copy or chain still running
                size_t i=count;
                for(size_t k=0;k<count && i==count;++k){
                    const auto & job=prefill_transient[k];
                    if(!issued[k] && (!job.stage || job.stage(job.stage_context,job.request_index,2)))i=k;
                }
                if(i==count){
                    if(!handback.empty()){give_back_done(true);continue;}
                    for(size_t k=0;k<count && i==count;++k)if(!issued[k])i=k;
                }
                const auto & job=prefill_transient[i];
                if(job.stage){
                    const auto read_start=clock_type::now();
                    if(!job.stage(job.stage_context,job.request_index,0))throw std::runtime_error("streamed SSD prefill read failed");
                    const double waited=micros(read_start);
                    prefill_job_stats.read_wait_us+=waited;layer_read_wait_us+=waited;
                    handback.push_back({i,nullptr}); // its slot is ours until the event set below completes
                }
                issued[i]=1;++issued_count;
                const int g=int(residents+i);
                cudaEvent_t done=nullptr;
                if(group_in_place){
                    const vram_compute_expert w={job.role[0],job.role[1],job.role[2]};
                    if(group_api->compute(group,g,&w,nullptr,&done,error,sizeof(error)))throw std::runtime_error(error[0]?error:"grouped prefill compute failed");
                    cudaEvent_t back=done;
                    if(pending_seed * s=sink_seed(job.request_index)){
                        // the seed's roles from the bytes the chain reads, behind it: its ring slot goes back after both
                        if(!seed_stream)cuda_check(cudaStreamCreateWithFlags(&seed_stream,cudaStreamNonBlocking));
                        while(lane_seed_events.size()<=i){cudaEvent_t e=nullptr;cuda_check(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));lane_seed_events.push_back(e);}
                        cuda_check(cudaStreamWaitEvent(seed_stream,done,0));
                        {const void * const src[3]={job.role[0],job.role[1],job.role[2]};copy_roles(slot_base(size_t(s->slot)),src,F,cudaMemcpyDeviceToDevice,seed_stream);}
                        back=lane_seed_events[i];cuda_check(cudaEventRecord(back,seed_stream));
                        s->roles=7;seed_copies+=3;seed_bytes+=moved_bytes(F);
                    }
                    if(job.stage)handback.back().second=back;
                    continue;
                }
                const size_t slot=next_slot;next_slot^=1;
                locked[i]=page_locked(job.role[0]);
                if(slot_done[slot]){
                    // a page-locked copy waits on the device; a pageable one is staged by this call, which waits for
                    // the upload stream: the wait for the slot's last chain is taken here, outside the copy's time
                    if(locked[i])cuda_check(cudaStreamWaitEvent(upload_stream,slot_done[slot],0));
                    else{cuda_check(cudaEventSynchronize(slot_done[slot]));cuda_check(cudaStreamSynchronize(upload_stream));}
                }
                char * dst=prefill_transient_arena+slot*stride;
                const auto copy_start=clock_type::now();
                cuda_check(cudaEventRecord(group_dma[2*i],upload_stream));
                {const void * const src[3]={job.role[0],job.role[1],job.role[2]};copy_roles(dst,src,F,cudaMemcpyHostToDevice,upload_stream);}
                cuda_check(cudaEventRecord(group_dma[2*i+1],upload_stream));
                staged_us[i]=micros(copy_start); // a pageable copy is staged by this call: the copy's time
                if(pending_seed * s=sink_seed(job.request_index)){
                    // the seed from the arena slot, on the device: ordered before the next copy into that arena slot
                    const size_t bytes=F.role_bytes[0]+F.role_bytes[1]+F.role_bytes[2];
                    cuda_check(cudaMemcpyAsync(slot_base(size_t(s->slot)),dst,bytes,cudaMemcpyDeviceToDevice,upload_stream));
                    s->roles=7;seed_copies+=3;seed_bytes+=moved_bytes(F);
                }
                const vram_compute_expert w=roles_at(dst,F);
                if(group_api->compute(group,g,&w,group_dma[2*i+1],&done,error,sizeof(error)))throw std::runtime_error(error[0]?error:"grouped prefill compute failed");
                slot_done[slot]=done;
                if(job.stage)handback.back().second=group_dma[2*i+1];
            }
            // the ring slots still held go back as their copies (or chains) end, before the layer's end is awaited:
            // the CPU's reads may be waiting for them
            while(!handback.empty())give_back_done(true);
            group_us.assign(groups,0.0);
            vram_group_layer_stats st={};
            if(group_api->finish_layer(group,&group_output,&st,group_us.data(),error,sizeof(error)))
                throw std::runtime_error(error[0]?error:"grouped prefill finish failed");
            // the stats: each chain a sample of its source's line; the copies' times; the pipeline's stall, the time
            // the chains' stream waited between them (for copies); the engine's own time outside its chains
            for(size_t g=0;g<groups;++g){
                const double routes=double(group_first[g+1]-group_first[g]),us=group_us[g];
                const bool host=group_in_place && group_transient[g]>=0;
                double & n=host?prefill_job_stats.host_fit_experts:prefill_job_stats.gpu_fit_experts;
                double & x=host?prefill_job_stats.host_fit_routes:prefill_job_stats.gpu_fit_routes;
                double & xx=host?prefill_job_stats.host_fit_routes_sq:prefill_job_stats.gpu_fit_routes_sq;
                double & t=host?prefill_job_stats.host_fit_us:prefill_job_stats.gpu_fit_us;
                double & xt=host?prefill_job_stats.host_fit_route_us:prefill_job_stats.gpu_fit_route_us;
                n+=1;x+=routes;xx+=routes*routes;t+=us;xt+=routes*us;
            }
            // the chains' stream idle between them, less the worker's waits for the drive (a lower bound of the copies'
            // stall: a read wait while chains still ran left no idle)
            prefill_job_stats.transient_wait_us+=std::max(0.0,st.span_us-st.us-layer_read_wait_us);
            prefill_job_stats.engine_overhead_us+=st.begin_us+st.finish_us;
            if(!group_in_place)for(size_t i=0;i<count;++i){
                float ms=0;
                const bool timed=cudaEventElapsedTime(&ms,group_dma[2*i],group_dma[2*i+1])==cudaSuccess;
                if(!timed)(void)cudaGetLastError();
                const double us=locked[i]?(timed?1e3*double(ms):0.0):staged_us[i];
                prefill_job_stats.transient_dma_us+=timed?1e3*double(ms):us;
                prefill_job_stats.transient_upload_us+=us;prefill_job_stats.transient_upload_bytes+=moved_bytes(F);
                if(prefill_transient[i].source==SSD_VRAM_PREFILL_TRANSIENT_RAM){
                    prefill_job_stats.ram_transient_upload_us+=us;prefill_job_stats.ram_transient_upload_bytes+=moved_bytes(F);
                }else{
                    prefill_job_stats.ssd_transient_upload_us+=us;prefill_job_stats.ssd_transient_upload_bytes+=moved_bytes(F);
                }
                if(us>0){std::lock_guard<std::mutex> lock(mutex);(locked[i]?locked_copies:pageable_copies).add(double(moved_bytes(F))/1e6,us);}
            }
        }catch(...){
            // a ring payload cannot be reused while a copy or a chain may still read it
            (void)cudaDeviceSynchronize();
            for(const auto & h:handback){const auto & job=prefill_transient[h.first];if(job.stage)(void)job.stage(job.stage_context,job.request_index,1);}
            throw;
        }
    }
    // One-token passes on the vector engine: the tier returns an expert's down row unweighted, and a layer with a
    // per-expert post norm normalizes it as the CPU does (ggml-cpu/ssd/cpu-sink-internal.h, ssd_cpu_sink_normalize_expert)
    // before the routing weight.
    void post_norm_row(float * values){
        if(prefill_post_norm.empty())return;
        double sum=0.0;
        for(int row=0;row<latent;++row){values[row]*=prefill_post_norm[size_t(row)];sum+=double(values[row])*values[row];}
        const float scale=1.0f/std::sqrt(float(sum/latent)+prefill_post_norm_eps);
        for(int row=0;row<latent;++row)values[row]*=scale;
    }
    void run_prefill_worker(){
        if(!format_mode || !prefill_live)throw std::runtime_error("GPU prefill without a prepared format");
        const auto worker_start=clock_type::now();
        if(group_pass){
            if(!group_api || !group)throw std::runtime_error("GPU prefill without the batched engine");
            run_group_prefill_worker();
            prefill_job_stats.total_worker_us=micros(worker_start);
            return;
        }
        const expert_format & F=now();
        if(!format_api || !F.engine)throw std::runtime_error("GPU prefill without the vector engine");
        std::fill(prefill_output.begin(),prefill_output.end(),0.0f);
        // The vector engine, a call of the layer's residents a token: a pass of one token (the decode shape, whatever
        // the format). Its calls are samples of the vector engine's line, as decode's are.
        for(int token_index=0;token_index<prefill_ntokens;++token_index){
            work.clear();output_rows.clear();
            for(int route_slot=0;route_slot<prefill_nslots;++route_slot){
                const size_t route=size_t(token_index)*size_t(prefill_nslots)+size_t(route_slot);
                const int request=prefill_routes[route];
                if(request<0)continue;
                if(size_t(request)>=prefill_slots.size())throw std::runtime_error("grouped prefill route index");
                const int slot=prefill_slots[size_t(request)];
                if(slot<0)continue;
                work.push_back(roles_at(slot_base(size_t(slot)),F));
                output_rows.push_back(route);
            }
            if(work.empty())continue;
            down.resize(work.size()*size_t(latent));
            char error[512]={};
            const uint8_t * token_input=prefill_input.data()+size_t(token_index)*prefill_input_stride;
            const auto call_start=clock_type::now();
            const int rc=format_api->compute(F.engine,work.data(),int(work.size()),token_input,prefill_input_stride,
                    &prefill_activation,down.data(),error,sizeof(error));
            if(rc)throw std::runtime_error(error);
            {const double us=micros(call_start);std::lock_guard<std::mutex> lock(mutex);resident_calls.add(double(work.size()),us);}
            float * destination=prefill_output.data()+size_t(token_index)*size_t(latent);
            // output_rows is in original route-slot order, preserving the GPU
            // subset's deterministic reduction order.
            for(size_t i=0;i<output_rows.size();++i){
                const float weight=prefill_weights[output_rows[i]];
                post_norm_row(down.data()+i*size_t(latent));
                for(int col=0;col<latent;++col){
                    volatile float scaled=down[i*size_t(latent)+size_t(col)]*weight;
                    destination[col]+=scaled;
                }
            }
        }
        // Transients one at a time: a streamed read first waits for its ring slot (the ring handoff); where the device
        // reads host memory in place the engine computes it there, as a decode host job, else its upload goes into the
        // scratch slot. Its ring slot goes back once nothing reads it. The payload leases stay valid through finish, and
        // no decode-resident slot is displaced.
        for(const auto & transient:prefill_transient){
            bool handed_back=!transient.stage;
            auto hand_back=[&]{
                if(handed_back)return;
                handed_back=true;
                if(!transient.stage(transient.stage_context,transient.request_index,1))
                    throw std::runtime_error("streamed SSD prefill release failed");
            };
            try{
                if(transient.stage){
                    const auto read_start=clock_type::now();
                    if(!transient.stage(transient.stage_context,transient.request_index,0))
                        throw std::runtime_error("streamed SSD prefill read failed");
                    prefill_job_stats.read_wait_us+=micros(read_start);
                }
                vram_compute_expert weights={transient.role[0],transient.role[1],transient.role[2]};
                if(!host_readable){
                    const bool locked=page_locked(transient.role[0]);
                    char * dst=prefill_transient_arena;
                    const auto upload_start=clock_type::now();
                    {const void * const src[3]={transient.role[0],transient.role[1],transient.role[2]};
                        copy_roles(dst,src,F,cudaMemcpyHostToDevice,upload_stream);}
                    cuda_check(cudaStreamSynchronize(upload_stream));
                    const double upload_elapsed=micros(upload_start);
                    {std::lock_guard<std::mutex> lock(mutex);(locked?locked_copies:pageable_copies).add(double(moved_bytes(F))/1e6,upload_elapsed);}
                    prefill_job_stats.transient_dma_us+=upload_elapsed;prefill_job_stats.transient_wait_us+=upload_elapsed;
                    prefill_job_stats.transient_upload_us+=upload_elapsed;
                    prefill_job_stats.transient_upload_bytes+=moved_bytes(F);
                    if(transient.source==SSD_VRAM_PREFILL_TRANSIENT_RAM){
                        prefill_job_stats.ram_transient_upload_us+=upload_elapsed;
                        prefill_job_stats.ram_transient_upload_bytes+=moved_bytes(F);
                    }else{
                        prefill_job_stats.ssd_transient_upload_us+=upload_elapsed;
                        prefill_job_stats.ssd_transient_upload_bytes+=moved_bytes(F);
                    }
                    hand_back();
                    weights=roles_at(prefill_transient_arena,F);
                }
                for(int token_index=0;token_index<prefill_ntokens;++token_index){
                    output_rows.clear();
                    for(int route_slot=0;route_slot<prefill_nslots;++route_slot){
                        const size_t route=size_t(token_index)*size_t(prefill_nslots)+size_t(route_slot);
                        if(prefill_routes[route]==transient.request_index)output_rows.push_back(route);
                    }
                    if(output_rows.empty())continue;
                    down.resize(size_t(latent));
                    char error[512]={};
                    const uint8_t * token_input=prefill_input.data()+size_t(token_index)*prefill_input_stride;
                    const auto call_start=clock_type::now();
                    const int rc=format_api->compute(F.engine,&weights,1,token_input,prefill_input_stride,
                            &prefill_activation,down.data(),error,sizeof(error));
                    if(rc)throw std::runtime_error(error);
                    if(host_readable){const double us=micros(call_start);std::lock_guard<std::mutex> lock(mutex);host_calls.add(1.0,us);}
                    float * destination=prefill_output.data()+size_t(token_index)*size_t(latent);
                    post_norm_row(down.data());
                    for(size_t route:output_rows){
                        const float weight=prefill_weights[route];
                        for(int col=0;col<latent;++col){
                            volatile float scaled=down[size_t(col)]*weight;
                            destination[col]+=scaled;
                        }
                    }
                }
                hand_back();
            }catch(...){
                // a ring payload cannot be reused while a copy or a computation may still read it
                if(!handed_back){
                    (void)cudaStreamSynchronize(upload_stream);
                    handed_back=true;(void)transient.stage(transient.stage_context,transient.request_index,1);
                }
                throw;
            }
        }
        prefill_job_stats.total_worker_us=micros(worker_start);
    }
    void upload_loop(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            auto next=deferred.end();
            upload_cv.wait(lock,[&]{
                if(stopping)return true;
                next=std::find_if(deferred.begin(),deferred.end(),[](const deferred_job & d){return !d.started;});
                return next!=deferred.end();});
            if(stopping)return;
            next->started=true;
            const uint64_t id=next->id;const int slot=next->slot;const void * data[3]={next->data[0],next->data[1],next->data[2]};
            const expert_format & F=*next->format;
            const auto hook=deferred_hook;const auto hook_arg=deferred_hook_arg;
            lock.unlock();
            const auto t=clock_type::now();std::string error_text;bool locked=false;
            try{
                if(hook && !hook(hook_arg))throw std::runtime_error("injected deferred VRAM upload error");
                cuda_check(cudaSetDevice(device));
                if(!host_readable){cudaPointerAttributes attr{};
                    if(cudaPointerGetAttributes(&attr,data[0])==cudaSuccess)locked=attr.type==cudaMemoryTypeHost;else (void)cudaGetLastError();}
                char * dst=slot_base(size_t(slot));
                copy_roles(dst,data,F,cudaMemcpyHostToDevice,deferred_stream);
                cuda_check(cudaStreamSynchronize(deferred_stream));
            }
            catch(const std::exception & e){error_text=e.what();}
            lock.lock();
            const auto job=std::find_if(deferred.begin(),deferred.end(),[&](const deferred_job & d){return d.id==id;});
            if(job!=deferred.end())job->completed=true;
            if(error_text.empty()){const double us=micros(t);upload_us+=us;++uploads;upload_bytes+=moved_bytes(F);++borrowed_uploads;
                upload_us_per_expert=upload_us_per_expert>0?0.9*upload_us_per_expert+0.1*us:us;
                (locked?locked_copies:pageable_copies).add(double(moved_bytes(F))/1e6,us);}
            else if(failure.empty())failure=error_text;
            cv.notify_all();
        }
    }
    // The worker and the upload thread run on the CPUs the sink gives them (set_thread_cpus): the process's other than
    // those of its coordinator, which launches a decode layer's engine calls itself and polls through the layer. Until
    // it sets them they keep the CPUs of the thread that started them. Logged at their start and at each placement.
    ssd::platform::cpu_list thread_cpus;
    void place_threads(){
        if(!worker.joinable())return; // placed when they start
        for(std::thread * t:{&worker,&upload_thread})
            if(t->joinable() && !ssd::platform::pin_thread(t->native_handle(),thread_cpus)) // none yet: a no-op
                throw std::runtime_error("GPU tier threads could not be placed on the CPUs the sink gave them");
        ssd::platform::cpu_list cpus=thread_cpus;
        if(cpus.empty())ssd::platform::current_thread_cpus(cpus); // their starter's, which they inherit
        std::fprintf(stderr,"[ssd_vram_tier] event=threads cpus=%zu first_cpu=%d\n",cpus.size(),cpus.empty()?-1:cpus.front());
    }
    // The upload's cost before the first admission, so that admissions are priced from the second decode token,
    // once the first token's misses are measured: one slot's roles copied, as an admission copies them, from pageable
    // host memory (where the RAM cache and the read ring keep a payload) into the empty first slot. The second of two
    // copies, past the driver's first-use cost. Measured uploads replace it.
    void probe_upload(){
        if(upload_us_per_expert>0 || !table || table->slots.empty() || !stride)return;
        // a slot's worth: an expert of the first slot's size
        const expert_format & F=*std::find_if(formats.begin(),formats.end(),[&](const expert_format & x){return x.bytes==slot_bytes(0);});
        std::vector<char> payload(stride);
        cuda_check(cudaSetDevice(device));
        double us=0;
        for(int pass=0;pass<2;++pass){
            char * dst=slot_base(0);const char * src=payload.data();const auto t=clock_type::now();
            for(int i=0;i<3;++i)if(F.role_bytes[i]){
                cuda_check(cudaMemcpyAsync(dst,src,F.role_bytes[i],cudaMemcpyHostToDevice,upload_stream));
                dst+=F.role_bytes[i];src+=F.role_bytes[i];
            }
            cuda_check(cudaStreamSynchronize(upload_stream));
            us=micros(t);
        }
        upload_us_per_expert=us;
        {std::lock_guard<std::mutex> lock(mutex);pageable_copies.add(double(F.bytes)/1e6,us);}
        std::fprintf(stderr,"[ssd_vram_admission] event=upload_probe upload_us=%.1f bytes=%zu\n",us,F.bytes);
    }
    void copy_upload(const upload_job & job){
        const bool locked=!job.borrow && page_locked(job.data[0]);
        const expert_format & F=*job.format;
        char * dst=slot_base(size_t(job.slot));const auto t=clock_type::now();
        {const void * const src[3]={job.data[0],job.data[1],job.data[2]};copy_roles(dst,src,F,cudaMemcpyHostToDevice,upload_stream);}
        if(!job.borrow)cuda_check(cudaStreamSynchronize(upload_stream));
        const double us=micros(t);std::lock_guard<std::mutex> lock(mutex); // the upload thread updates the same counters
        upload_us+=us;++uploads;upload_bytes+=moved_bytes(F);borrowed_uploads+=job.borrow;
        if(!job.borrow){upload_us_per_expert=upload_us_per_expert>0?0.9*upload_us_per_expert+0.1*us:us;
            (locked?locked_copies:pageable_copies).add(double(moved_bytes(F))/1e6,us);}
    }
    // Whether host memory is page-locked (registered or pinned): a copy from it is DMA on its stream; from pageable
    // memory the copying thread stages it. Where the device reads host memory in place nothing needs a copy.
    bool page_locked(const void * pointer){
        cudaPointerAttributes attr{};
        if(cudaPointerGetAttributes(&attr,pointer)!=cudaSuccess){(void)cudaGetLastError();return false;}
        return attr.type==cudaMemoryTypeHost;
    }
    // The routed experts the tier serves, the CPU owner's expert layout, declared once: its formats, each role's bytes
    // as the layout gives them, and which layer has which.
    void declare(const ssd_expert_layout & L){
        if(!formats.empty())throw std::runtime_error("VRAM expert layout declared twice");
        if(L.latent<=0 || L.hidden<=0 || L.latent>16384 || L.hidden>16384 || L.experts<=0 || L.experts>65536)
            throw std::runtime_error("invalid VRAM expert layout geometry");
        std::vector<expert_format> found;
        for(int k=0;k<L.n_formats;++k){
            expert_format x;
            for(int r=0;r<3;++r){
                const ssd_expert_role & role=L.formats[k].role[r];
                if(r==SSD_EXPERT_GATE && !role.bytes){x.type[r]=GGML_TYPE_COUNT;continue;}
                if(role.type<0 || role.type>=int(GGML_TYPE_COUNT) || !role.bytes)throw std::runtime_error("invalid VRAM expert format");
                x.type[r]=role.type;x.payload[r]=size_t(role.bytes);x.role_bytes[r]=(x.payload[r]+4095)&~size_t(4095);
            }
            x.bytes=x.role_bytes[0]+x.role_bytes[1]+x.role_bytes[2];
            found.push_back(x);
        }
        ungated_prefill=!found.empty() && !found.front().payload[SSD_EXPERT_GATE];
        if(std::any_of(found.begin(),found.end(),[&](const expert_format & f){return (f.payload[SSD_EXPERT_GATE]==0)!=ungated_prefill;}))
            throw std::runtime_error("cannot mix gated and ungated CUDA expert formats");
        std::vector<int> map(SSD_VRAM_MAX_LAYERS,-1),order;
        for(int i=0;i<L.n_layers;++i){
            const int layer=L.layers[i].id,k=L.layers[i].format;
            if(layer<0 || layer>=SSD_VRAM_MAX_LAYERS || map[size_t(layer)]>=0 || k<0 || k>=L.n_formats)
                throw std::runtime_error("invalid VRAM expert layout layer list");
            map[size_t(layer)]=k;order.push_back(layer);
        }
        formats=std::move(found);layer_format=std::move(map);priority=std::move(order);
        stride=largest().bytes;
        // one class a distinct expert size, smallest first
        class_bytes.clear();
        for(const auto & x:formats)class_bytes.push_back(x.bytes);
        std::sort(class_bytes.begin(),class_bytes.end());
        class_bytes.erase(std::unique(class_bytes.begin(),class_bytes.end()),class_bytes.end());
        if(class_bytes.size()>UINT8_MAX)throw std::runtime_error("VRAM expert layout has too many expert sizes");
        layer_class.assign(SSD_VRAM_MAX_LAYERS,0);
        for(int layer:priority){
            const size_t b=formats[size_t(layer_format[size_t(layer)])].bytes;
            layer_class[size_t(layer)]=uint8_t(std::lower_bound(class_bytes.begin(),class_bytes.end(),b)-class_bytes.begin());
        }
        latent=L.latent;hidden=L.hidden;n_experts=L.experts;
        rebuild_active_priority();
    }
    // The format a layer's jobs run with until the next layer is prepared.
    void select(int32_t layer){
        const expert_format * x=format_of(layer);
        if(!x)throw std::runtime_error("VRAM expert layer "+std::to_string(layer)+" is not a routed layer of the layout");
        cur=size_t(x-formats.data());
    }
    void open_decode_engines(){
        for(auto & x:formats){
            if(x.engine)continue;
            char error[512]={};
            x.engine=format_api->create(device,latent,hidden,x.rows,x.type[0],x.type[1],x.type[2],error,sizeof(error));
            if(!x.engine)throw std::runtime_error(error);
        }
        count_decode_engines();
    }
    // The declared formats' engines, made at the first layer the tier takes (`layer`, whose format becomes the current
    // one); they share the slot, upload and lease lifecycle.
    void initialize_format(int32_t layer,bool allocate_cache=true){
        if(formats.empty())throw std::runtime_error("VRAM tier used before its expert layout was declared");
        select(layer);
        if(!format_mode){
            if(device<0)cuda_check(cudaGetDevice(&device));else cuda_check(cudaSetDevice(device));
            detect_unified();
            // the generic engine serves every format the CUDA backend has a matrix-vector kernel for, and refuses the
            // others when it is created
            format_api=ssd_vram_generic_format_compute_get_api();
            if(!format_api || format_api->version!=5 || format_api->size!=sizeof(*format_api) || !format_api->create ||
                    !format_api->destroy || !format_api->compute || !format_api->device_scratch_bytes || !format_api->host_scratch_bytes ||
                    !format_api->launch || !format_api->host_rows)
                throw std::runtime_error("explicit-format VRAM engine ABI mismatch");
            if(!ungated_prefill)open_decode_engines();
            format_mode=true;
            worker=std::thread([this]{worker_loop();});
            if(deferred_upload)upload_thread=std::thread([this]{upload_loop();});
            place_threads();
            // The batched prefill engine, one for all the formats. Formats the CUDA backend's products do not serve keep
            // the CPU for their grouped prefill.
            group_api=ssd_vram_group_compute_get_api();
            if(!group_api || group_api->version!=5 || group_api->size!=sizeof(*group_api) || !group_api->create ||
                    !group_api->reserve || !group_api->release || !group_api->begin_layer || !group_api->compute ||
                    !group_api->finish_layer || !group_api->input_rows || !group_api->geometry || !group_api->destroy ||
                    !group_api->device_bytes || !group_api->host_bytes)
                throw std::runtime_error("grouped VRAM engine ABI mismatch");
            std::vector<int32_t> ups,gates,downs;
            for(const auto & x:formats){ups.push_back(x.type[0]);gates.push_back(x.type[1]);downs.push_back(x.type[2]);}
            char error[512]={};
            group_fixed_bytes=0; // a new engine, maybe of another format: nothing measured it yet
            group=group_api->create(device,latent,hidden,n_experts,int(formats.size()),ups.data(),gates.data(),downs.data(),error,sizeof(error));
            if(!group)std::fprintf(stderr,"[ssd_vram_prefill_engine] status=unavailable format=%s error=%s fallback=cpu\n",
                format_names().c_str(),error);
            publish_engine_held();
        }
        if(!upload_stream)cuda_check(cudaStreamCreateWithFlags(&upload_stream,cudaStreamNonBlocking));
        if(deferred_upload && !deferred_stream)cuda_check(cudaStreamCreateWithFlags(&deferred_stream,cudaStreamNonBlocking));
        if(table)return;
        // Transient scratch is outside decode residency. A prefill uses two slots, then returns both before decode
        // cache growth. Failure is a safe CPU fallback reported by transient_available().
        if(group && prefill_transient_phase && !prefill_transient_arena){
            allocate_prefill_transient(prefill_transient_slots);
        }
        // A cold prefill only needs the transient slots and the engine's workspace. Defer the large decode arena until
        // the graph has created its cuBLAS handles and finished capture.
        if(!allocate_cache || active_priority.empty())return;
        const bool auto_elastic=budget==automatic_budget && elastic_requested && configuration.global && keep_across_requests;
        if(auto_elastic && init_deferred)return;
        if(ungated_prefill){
            open_decode_engines();
            if(pool_classes.empty()){
                pool_classes=vram_slot_table::sequence(layer_class,active_priority,active_priority.size()*size_t(n_experts));
            }
        }
        // The tier takes memory from here on: what the card offers now, after the first graph's library allocations
        // (kernels, cuBLAS handles) that nothing counts, is what the reserve is kept against.
        ggml_memory_query::instance().anchor(device);
        size_t free_bytes=0,total=0;mem_info(&free_bytes,&total);
        size_t active_stride=0;
        for(int id:active_priority)active_stride=std::max(active_stride,class_bytes[layer_class[size_t(id)]]);
        if(free_bytes<=safety_bytes || std::min<uint64_t>(budget,free_bytes-safety_bytes)<active_stride){
            if(auto_elastic){
                init_deferred=true;
                ++init_deferred_events;
                std::fprintf(stderr,
                    "[ssd_vram_elastic] event=init_deferred reason=insufficient_free free_bytes=%zu safety_bytes=%llu active_stride=%zu fallback=cpu_ram\n",
                    free_bytes,(unsigned long long)safety_bytes,active_stride);
                return;
            }
            throw std::runtime_error("no VRAM cache capacity after safety reserve: "+std::to_string(free_bytes>>20)+" MiB free, "+
                std::to_string(safety_bytes>>20)+" MiB kept free (vram.reserve_mib plus 64 MiB)");
        }
        const size_t logical_max=size_t(active_priority.size())*size_t(n_experts);
        const bool global = configuration.global;
        const size_t count=initial_slots(free_bytes,logical_max,global);
        base_slots=count;
        table=std::make_unique<vram_slot_table>(count,active_priority,configuration.count_policy,configuration.min_count,
                global,configuration.half_life,0,SSD_VRAM_MAX_LAYERS-1,n_experts);
        table->set_classes(layer_class);
        table->ram_holds=ram_holds;table->ram_holds_arg=ram_holds_arg;
        if(saved_heat_step>0 && table->count_decay){
            table->step=saved_heat_step;
            for(int id:active_priority){
                if(id>=0 && size_t(id)<saved_heat.size() && size_t(id)<table->layers.size() &&
                        saved_heat[size_t(id)].counts.size()==size_t(n_experts)){
                    table->layers[size_t(id)].counts=std::move(saved_heat[size_t(id)].counts);
                    table->layers[size_t(id)].observed=saved_heat[size_t(id)].observed;
                    table->layers[size_t(id)].score_step=0;
                    table->layers[size_t(id)].score_factor=1.0;
                }
            }
        }
        saved_heat.clear();saved_heat_step=0;
        report_classes();
        configure_elastic(global,logical_max);
        memory_sample("before_allocate");
        const auto allocate_start=memory_trace?clock_type::now():clock_type::time_point{};
        if(elastic_active){
            if(!allocate_base(auto_elastic)){
                save_table_heat();
                table.reset();
                elastic_active=false;
                decode_growth_done=false;
                base_slots=max_slots=0;
                slot_locations.clear();
                blocks.clear();
                capacity_bytes=0;
                growth_deferred=false;
                publish_storage();
                publish_reserve();
                init_deferred=true;
                ++init_deferred_events;
                std::fprintf(stderr,
                    "[ssd_vram_elastic] event=init_deferred reason=base_alloc_oom free_bytes=%zu safety_bytes=%llu active_stride=%zu fallback=cpu_ram\n",
                    free_bytes,(unsigned long long)safety_bytes,active_stride);
                return;
            }
        }
        else{
            arena_offsets.assign(count+1,0);
            for(size_t i=0;i<count;++i)arena_offsets[i+1]=arena_offsets[i]+slot_bytes(i);
            const size_t bytes=size_t(arena_offsets[count]);cuda_check(allocate_dram(&arena,bytes));capacity_bytes=bytes;
        }
        init_deferred=false;
        if(memory_trace)memory_sample("after_allocate",micros(allocate_start));
        probe_upload();
        arena_epoch=epoch;table->next_token();adopt_next_decode=!active;
        // On unified memory the rest of the first decode step (the RAM cache committing its slots, graph
        // instantiation) comes out of the same DRAM: grow at the token boundary after it (grow_after_first_token,
        // which counts this step when a decode step allocated the tier).
        if(elastic_active && !unified && !growth_deferred){std::lock_guard<std::mutex> lock(lifecycle_mutex);grow_decode_locked();}
        else if(elastic_active && active)phase_decode_tokens=1;
        report("allocated");
    }
    // A decode layer's experts: a one-row layer's (at most 16), or with counted >= 0 a decode step of several rows' union
    // of its rows' experts (format_prepare_rows: at most 256, the heat counting the first `counted`).
    void prepare_format(const ssd_vram_request * r,int count,int * slots,int counted=-1){
        if(count<0 || count>(counted<0?16:256) || counted>count || (count && (!r || !slots)))throw std::runtime_error("VRAM request count");
        if(count)std::fill(slots,slots+count,-1);
        if(!active || !count)return;
        if(is_homed(r[0].layer)){cpu_requests+=size_t(count);return;}
        if(homed_dirty && table){
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if(homed_dirty && quiescent())release_table_locked();
        }
        if(ungated_prefill && !table){
            if(ungated_decode_refused && refused_decode_epoch==epoch && refused_decode_token==token)return;
            try{
                initialize_format(r[0].layer);
                ungated_decode_refused=false;
            }catch(const std::exception & e){
                refused_decode_epoch=epoch;refused_decode_token=token;ungated_decode_refused=true;
                release();
                for(auto & f:formats)if(f.engine){format_api->destroy(f.engine);f.engine=nullptr;}
                count_decode_engines();
                std::fprintf(stderr,"[ssd_vram_decode] ungated device working set unavailable: %s fallback=cpu\n",e.what());
                return;
            }
        }else{
            initialize_format(r[0].layer);
        }
        if(!table || size_t(r[0].layer)>=table->layers.size()){cpu_requests+=size_t(count);return;}
        for(int j=0;j<count;++j){
            if(!std::isfinite(r[j].weight) || r[j].weight<0)throw std::runtime_error("VRAM routing weight");
            if(r[j].layer!=r[0].layer)throw std::runtime_error("VRAM requests of more than one layer");
            check_roles(cur,r[j].role,"VRAM role bytes are not the layout's");
        }
        table->prepare(r,size_t(count),UINT32_MAX,counted<0?SIZE_MAX:size_t(counted));std::copy(table->hits.begin(),table->hits.end(),slots);
        if(ram_demote && !unified){
            for(size_t j=0;j<table->admissions.size();++j){
                if(table->admissions[j]>=0 && j<table->has_evicted.size() && table->has_evicted[j]){
                    demote_victim(table->admissions[j],table->evicted[j],&r[j]);
                }
            }
        }
        for(int slot:table->hits){gpu_hits+=slot>=0;cpu_requests+=slot<0;}
    }
    bool supports_decode_activation(const ssd_vram_activation & a) const{
        if(ungated_prefill)return a.kind==SSD_VRAM_ACTIVATION_RELU_SQR;
        return a.kind==SSD_VRAM_ACTIVATION_SITU || a.kind==SSD_VRAM_ACTIVATION_SWIGLU_CLAMP ||
            a.kind==SSD_VRAM_ACTIVATION_SWIGLU;
    }
    void launch_activation(const void * q,size_t bytes,const ssd_vram_activation * a){
        if(!active || !table || !table->in_flight)return;
        if(!format_mode || !q || !a)throw std::runtime_error("explicit-format VRAM launch without its format");
        // the engine takes the f32 input row
        if(bytes!=size_t(latent)*sizeof(float))throw std::runtime_error("VRAM input bytes");
        if(!supports_decode_activation(*a))throw std::runtime_error("VRAM activation kind");
        {std::lock_guard<std::mutex> lock(mutex);if(!calls.empty())throw std::runtime_error("GPU job already outstanding");failure.clear();}
        work.clear();output_rows.clear();output_weights.clear();
        for(size_t j=0;j<table->hits.size();++j){
            int slot=table->hits[j];if(slot<0)continue;
            work.push_back(roles_at(slot_base(size_t(slot)),now()));output_rows.push_back(j);output_weights.push_back(table->requests[j].weight);
        }
        // Host-memory jobs of this layer may follow (in place, or copied on a discrete GPU); they need the input even
        // when nothing is resident.
        layer_input_ready=true;
        input.assign(static_cast<const uint8_t *>(q),static_cast<const uint8_t *>(q)+bytes);activation=*a;
        if(work.empty())return;
        if(timing)++launches;
        launch_call(work,nullptr,false,{});
    }
    // A decode step of several rows (format_launch_rows): each row's routes to the prepared hits, in slot order, as one
    // engine call on the row's input, as a one-row layer's residents run; route k's output row is k. The calls stay in
    // flight together until finish, so the engine's rows grow to the step's routes to hits first: no call is in
    // flight here, and the worker runs none in decode. A step's rows take no host jobs (launch_host): those follow a
    // one-row layer's input.
    void launch_rows(const void * q,size_t stride,const int32_t * request,const int32_t * row,const float * weight,int routes,
            const ssd_vram_activation * a){
        if(!active || !table || !table->in_flight)return;
        if(!format_mode || !q || !a || routes<0 || (routes && (!request || !row || !weight)))
            throw std::runtime_error("explicit-format VRAM row launch without its format");
        if(stride<size_t(latent)*sizeof(float))throw std::runtime_error("VRAM input stride");
        if(!supports_decode_activation(*a))throw std::runtime_error("VRAM activation kind");
        {std::lock_guard<std::mutex> lock(mutex);if(!calls.empty())throw std::runtime_error("GPU job already outstanding");failure.clear();}
        work.clear();output_rows.clear();output_weights.clear();
        int resident=0;
        for(int k=0;k<routes;++k){
            if(request[k]<0 || size_t(request[k])>=table->hits.size() || row[k]<0 || (k && row[k]<row[k-1]) ||
                    !std::isfinite(weight[k]) || weight[k]<0)
                throw std::runtime_error("invalid VRAM decode route");
            resident+=table->hits[size_t(request[k])]>=0;
        }
        if(resident>now().rows){
            if(resident>256)throw std::runtime_error("VRAM decode step routes");
            auto & x=formats.at(cur);
            char error[512]={};
            void * engine=format_api->create(device,latent,hidden,resident,x.type[0],x.type[1],x.type[2],error,sizeof(error));
            if(!engine)throw std::runtime_error(error);
            format_api->destroy(x.engine);x.engine=engine;x.rows=resident;
            count_decode_engines();
        }
        activation=*a;
        for(int k=0;k<routes;){
            const int t=row[k];
            work.clear();
            for(;k<routes && row[k]==t;++k){
                const int slot=table->hits[size_t(request[k])];if(slot<0)continue;
                work.push_back(roles_at(slot_base(size_t(slot)),now()));output_rows.push_back(size_t(k));output_weights.push_back(weight[k]);
            }
            if(work.empty())continue;
            const auto * x=static_cast<const uint8_t *>(q)+size_t(t)*stride;
            input.assign(x,x+size_t(latent)*sizeof(float));
            if(timing)++launches;
            launch_call(work,nullptr,false,{});
        }
    }
    // Queues an engine call over the layer's next rows, after `ready` (null: at once), and returns. A refused launch
    // fails the layer at finish, which collects the calls launched before it.
    void launch_call(const std::vector<vram_compute_expert> & experts,cudaEvent_t ready,bool host,std::vector<host_task> tasks){
        engine_call c{now().engine,calls.empty()?0:calls.back().first+calls.back().count,int(experts.size()),
            take_event(),take_event(),host,std::move(tasks)};
        char error[512]={};
        if(format_api->launch(c.engine,experts.data(),c.count,c.first,input.data(),input.size(),&activation,ready,c.start,
                c.end,error,sizeof(error))){
            std::lock_guard<std::mutex> lock(mutex);return_call(c);if(failure.empty())failure=error;
            return;
        }
        calls.push_back(std::move(c));
    }
    cudaEvent_t take_event(){
        if(call_events.empty()){cudaEvent_t e=nullptr;cuda_check(cudaSetDevice(device));cuda_check(cudaEventCreate(&e));return e;}
        cudaEvent_t e=call_events.back();call_events.pop_back();return e;
    }
    // The sink's thread polls through a layer: it yields its CPU between looks rather than sleep.
    static void wait_event(cudaEvent_t e){
        for(;;){
            const cudaError_t rc=cudaEventQuery(e);
            if(rc==cudaSuccess)return;
            if(rc!=cudaErrorNotReady)cuda_check(rc);
            std::this_thread::yield();
        }
    }
    // The layer's calls are done (drain): each one's time on the engine's stream is a sample of the measured lines
    // the sink plans with (costs2), its host jobs' copies those of the copy rate.
    void collect_calls(){
        std::lock_guard<std::mutex> lock(mutex);
        for(const auto & c:calls){
            float ms=0;cuda_check(cudaEventElapsedTime(&ms,c.start,c.end));
            const double us=1e3*double(ms),x=us/double(c.count);compute_us+=us;
            if(!c.host){
                // Measured GPU cost of a resident expert, for the sink's CPU/GPU choice.
                resident_us_per_expert=resident_us_per_expert>0?0.9*resident_us_per_expert+0.1*x:x;
                resident_calls.add(double(c.count),us);
                continue;
            }
            for(const auto & task:c.tasks){
                if(!task.start)continue;
                float copy_ms=0;cuda_check(cudaEventElapsedTime(&copy_ms,task.start,task.end));
                const double mb=double(moved_bytes(now()))/1e6;host_copy_bytes+=double(moved_bytes(now()));host_copy_us+=1e3*copy_ms;
                locked_copies.add(mb,1e3*double(copy_ms));
            }
            host_us_per_expert=host_us_per_expert>0?0.9*host_us_per_expert+0.1*x:x;
            host_calls.add(double(c.count),us);
            host_jobs+=size_t(c.count);++host_batches;
        }
    }
    // mutex held: the events and scratch slots of a call, and of its host jobs, go back.
    void return_call(engine_call & c){
        for(auto & task:c.tasks){
            if(task.scratch>=0 && size_t(task.scratch)<host_scratch_busy.size())host_scratch_busy[size_t(task.scratch)]=0;
            return_host_events(task);
        }
        for(cudaEvent_t e:{c.start,c.end})if(e)call_events.push_back(e);
        c.start=c.end=nullptr;
    }
    // mutex held, the calls done
    void release_calls(){
        for(auto & c:calls)return_call(c);
        calls.clear();
    }
    void admit(const ssd_vram_request & r,const void * const * data,bool borrow){
        if(!active || !table || !table->in_flight)return;
        for(size_t j=0;j<table->admissions.size();++j){
            int slot=table->admissions[j];if(slot<0 || table->slots[slot].valid || table->slots[slot].uploading || std::find(pending_uploads.begin(),pending_uploads.end(),j)!=pending_uploads.end() || !vram_slot_table::same(r,table->requests[j]))continue;
            check_payload(data,now(),"invalid VRAM admission source roles");
            upload_job job{j,slot,{data[0],data[1],data[2]},borrow,&now()};
            if(async_upload){
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if(!failure.empty())throw std::runtime_error(failure);
                    // an upload a request at most: a one-row layer's 16, a decode step's union of its rows' experts
                    if(pending_uploads.size()>=table->requests.size())throw std::runtime_error("VRAM upload queue capacity");
                    upload_jobs.push_back(job);pending_uploads.push_back(j);done=false;
                }
                cv.notify_all();
                // A ring pointer has no lifetime beyond admit. RAM pointers
                // are leased through finish, so the CPU need not wait here.
                if(!borrow){drain();if(!failure.empty())throw std::runtime_error(failure);}
            }else{
                cuda_check(cudaSetDevice(device));copy_upload(job);
                if(borrow)pending_uploads.push_back(j);else table->publish(j);
            }
            break;
        }
    }
    void launch_host(const ssd_vram_host_job * jobs,int count,int * accepted){
        if(!accepted)throw std::runtime_error("null host-memory VRAM acceptance");
        *accepted=0;
        if(count<=0 || !jobs || !active || !table || !table->in_flight || !layer_input_ready || !format_mode)return;
        for(int i=0;i<count;++i){
            if(jobs[i].row<0 || jobs[i].row>=int(table->requests.size()) || !std::isfinite(jobs[i].weight) || jobs[i].weight<0)
                throw std::runtime_error("invalid host-memory VRAM job");
            check_payload(jobs[i].role,now(),"invalid host-memory VRAM payload roles");
            for(int k=0;k<i;++k)if(jobs[k].row==jobs[i].row)throw std::runtime_error("duplicate host-memory VRAM job");
        }
        std::vector<host_task> tasks(static_cast<size_t>(count));
        for(int i=0;i<count;++i)tasks[size_t(i)]={jobs[i],{jobs[i].role[0],jobs[i].role[1],jobs[i].role[2]},-1,nullptr,nullptr};
        if(!host_readable && !copy_host_jobs(tasks))return;
        {std::lock_guard<std::mutex> lock(mutex);if(!failure.empty())throw std::runtime_error(failure);}
        std::vector<vram_compute_expert> experts;
        for(const auto & task:tasks)experts.push_back({task.device[0],task.device[1],task.device[2]});
        // On a discrete GPU the jobs read device memory once their copies, in order on the host copy stream, are done.
        const cudaEvent_t ready=host_readable?nullptr:tasks.back().end;
        launch_call(experts,ready,true,std::move(tasks));*accepted=1;
    }
    // A discrete GPU: every role page-locked, a device target for each job (its admission reservation, else a free
    // scratch slot), then the copies on the host copy stream, timed by a pair of events. False, with nothing copied,
    // when a source is pageable or no target is free; a batch that found no scratch slot asks for them at the next
    // token boundary.
    bool copy_host_jobs(std::vector<host_task> & tasks){
        cuda_check(cudaSetDevice(device));
        for(const auto & task:tasks)for(int role=0;role<3;++role){
            if(!now().payload[role])continue;
            cudaPointerAttributes attr{};
            if(cudaPointerGetAttributes(&attr,task.job.role[role])!=cudaSuccess){(void)cudaGetLastError();++host_refused;return false;}
            if(attr.type!=cudaMemoryTypeHost){++host_refused;return false;}
        }
        std::vector<int> reserved(tasks.size(),-1),scratch(tasks.size(),-1);
        {
            std::lock_guard<std::mutex> lock(mutex);
            size_t free_scratch=0;for(uint8_t busy:host_scratch_busy)free_scratch+=!busy;
            for(size_t i=0;i<tasks.size();++i){
                const size_t j=size_t(tasks[i].job.row);const int slot=j<table->admissions.size()?table->admissions[j]:-1;
                if(slot>=0 && !table->slots[size_t(slot)].valid && !table->slots[size_t(slot)].uploading &&
                        std::find(pending_uploads.begin(),pending_uploads.end(),j)==pending_uploads.end()){reserved[i]=slot;continue;}
                if(!free_scratch){if(!host_scratch && !host_scratch_failed)host_scratch_wanted=true;++host_refused;return false;}
                --free_scratch;
            }
            for(size_t i=0;i<tasks.size();++i){
                if(reserved[i]>=0)continue;
                for(size_t k=0;k<host_scratch_busy.size();++k)if(!host_scratch_busy[k]){host_scratch_busy[k]=1;scratch[i]=int(k);break;}
            }
            for(size_t i=0;i<tasks.size();++i)if(reserved[i]>=0){pending_uploads.push_back(size_t(tasks[i].job.row));++host_reserved_copies;}
            while(host_events.size()<2*tasks.size()){cudaEvent_t e=nullptr;cuda_check(cudaEventCreate(&e));host_events.push_back(e);}
            for(auto & task:tasks){task.start=host_events.back();host_events.pop_back();task.end=host_events.back();host_events.pop_back();}
        }
        if(!host_copy_stream)cuda_check(cudaStreamCreateWithFlags(&host_copy_stream,cudaStreamNonBlocking));
        for(size_t i=0;i<tasks.size();++i){
            auto & task=tasks[i];task.scratch=scratch[i];
            char * dst=reserved[i]>=0?slot_base(size_t(reserved[i])):host_scratch+size_t(scratch[i])*stride;
            cuda_check(cudaEventRecord(task.start,host_copy_stream));
            {const void * const src[3]={task.job.role[0],task.job.role[1],task.job.role[2]};
                const vram_compute_expert at=roles_at(dst,now());
                copy_roles(dst,src,now(),cudaMemcpyHostToDevice,host_copy_stream);
                task.device[0]=at.up;task.device[1]=at.gate;task.device[2]=at.down;}
            cuda_check(cudaEventRecord(task.end,host_copy_stream));
            ++host_copies;
        }
        return true;
    }
    // mutex held, or no other thread
    void return_host_events(host_task & task){
        if(task.start)host_events.push_back(task.start);
        if(task.end)host_events.push_back(task.end);
        task.start=task.end=nullptr;
    }
    // At a decode token boundary, after a batch found no scratch slot: two slots of device memory. An elastic tier
    // that grew into all free memory gives back its last block first (the free memory it reports may not be
    // allocatable: watermark growth fails the same way), and grows back into what is left at later boundaries.
    // Tried once per prefill-to-decode cycle; a failure leaves host jobs to their reservations.
    void allocate_host_scratch(){
        {std::lock_guard<std::mutex> lock(mutex);if(!host_scratch_wanted || host_scratch || host_readable || !stride)return;}
        cuda_check(cudaSetDevice(device));
        const size_t bytes=stride*host_scratch_slots;
        auto attempt=[&]{
            if(allocate_dram(&host_scratch,bytes)==cudaSuccess)return true;
            (void)cudaGetLastError();host_scratch=nullptr;return false;
        };
        bool ok=attempt();
        if(!ok && elastic_active){
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if(busy())return; // a later boundary tries again
            while(!ok && blocks.size()>1 && reclaim_last_block("host_scratch",false))ok=attempt();
        }
        {std::lock_guard<std::mutex> lock(mutex);host_scratch_wanted=false;host_scratch_failed=!ok;if(ok)host_scratch_busy.assign(host_scratch_slots,0);}
        std::fprintf(stderr,"[ssd_vram_host] event=scratch status=%s slots=%zu bytes=%zu tier_slots=%zu\n",ok?"ready":"unavailable",
            host_scratch_slots,bytes,slot_locations.size());
    }
    void free_host_scratch(){
        finish_host_probe();
        if(!host_scratch)return;
        cuda_check(cudaSetDevice(device));
        if(host_copy_stream)cuda_check(cudaStreamSynchronize(host_copy_stream));
        cuda_check(free_dram(host_scratch,stride*host_scratch_slots));host_scratch=nullptr;publish_storage();
        {std::lock_guard<std::mutex> lock(mutex);host_scratch_busy.clear();}
        host_scratch_failed=false;
    }
    // A page-locked range was registered (register_host): the first one measures the copy rate unless a copy already
    // has. With the prefill's transient slots allocated and no launched prefill job using them (the sink page-locks
    // its read ring after a layer's prepare and before its launch, B3; prepared residents pin tier slots only), one
    // copy into transient slot 0 is timed at once, under the tier's lock, which keeps a launch and the slots' release
    // out until it is done, so that the layer's page-locked transients are priced; otherwise the next decode token
    // boundary times it into a scratch slot. Any thread; once a process, a few ms.
    void host_registered(const void * pointer,size_t bytes){
        std::lock_guard<std::mutex> lock(mutex);
        if(host_readable || host_probe_taken || !locked_copies.s.empty())return;
        if(!prefill_transient_arena || prefill_launched || !done || !stride || !upload_stream){
            host_probe_taken=true;host_probe=pointer;host_probe_bytes=bytes;
            if(!host_scratch && !host_scratch_failed)host_scratch_wanted=true;
            return;
        }
        const size_t n=std::min(bytes,stride);
        cudaEvent_t a=nullptr,b=nullptr;
        cuda_check(cudaSetDevice(device));
        cuda_check(cudaEventCreate(&a));cuda_check(cudaEventCreate(&b));
        cuda_check(cudaEventRecord(a,upload_stream));
        cuda_check(cudaMemcpyAsync(prefill_transient_arena,pointer,n,cudaMemcpyHostToDevice,upload_stream));
        cuda_check(cudaEventRecord(b,upload_stream));
        cuda_check(cudaEventSynchronize(b));
        float ms=0;const bool timed=cudaEventElapsedTime(&ms,a,b)==cudaSuccess;if(!timed)(void)cudaGetLastError();
        cuda_check(cudaEventDestroy(a));cuda_check(cudaEventDestroy(b));
        if(!timed || !(ms>0))return;
        locked_copies.add(double(n)/1e6,1e3*double(ms));host_probe_taken=true;
        std::fprintf(stderr,"[ssd_vram_host] event=probe_copy where=prefill bytes=%zu us=%.0f gbs=%.2f\n",n,1e3*double(ms),double(n)/1e6/double(ms));
    }
    // Before a range is unregistered: a probe not started from it is dropped, one in flight is waited for. Sink thread.
    void host_unregistering(const void * pointer){
        bool wait=false;
        {std::lock_guard<std::mutex> lock(mutex);
            if(host_probe!=pointer)return;
            if(host_probe_start)wait=true;else host_probe=nullptr;}
        if(wait && host_copy_stream){cuda_check(cudaSetDevice(device));cuda_check(cudaStreamSynchronize(host_copy_stream));}
    }
    // At a decode token boundary, after the scratch allocation: the probe's copy, one scratch slot's bytes at most.
    void start_host_probe(){
        const void * p=nullptr;size_t bytes=0;
        {std::lock_guard<std::mutex> lock(mutex);
            if(!host_probe || host_probe_start || !host_scratch || !locked_copies.s.empty())return;
            p=host_probe;bytes=std::min(host_probe_bytes,stride);}
        cuda_check(cudaSetDevice(device));
        if(!host_copy_stream)cuda_check(cudaStreamCreateWithFlags(&host_copy_stream,cudaStreamNonBlocking));
        cudaEvent_t a=nullptr,b=nullptr;cuda_check(cudaEventCreate(&a));cuda_check(cudaEventCreate(&b));
        cuda_check(cudaEventRecord(a,host_copy_stream));
        cuda_check(cudaMemcpyAsync(host_scratch,p,bytes,cudaMemcpyHostToDevice,host_copy_stream));
        cuda_check(cudaEventRecord(b,host_copy_stream));
        std::lock_guard<std::mutex> lock(mutex);host_probe_start=a;host_probe_end=b;host_probe_copied=bytes;
    }
    // At the next boundary (or at release): the probe's time is the first page-locked copy sample.
    void finish_host_probe(){
        cudaEvent_t a=nullptr,b=nullptr;size_t bytes=0;
        {std::lock_guard<std::mutex> lock(mutex);a=host_probe_start;b=host_probe_end;bytes=host_probe_copied;}
        if(!b)return;
        cuda_check(cudaSetDevice(device));cuda_check(cudaEventSynchronize(b));
        float ms=0;const bool timed=cudaEventElapsedTime(&ms,a,b)==cudaSuccess;if(!timed)(void)cudaGetLastError();
        cuda_check(cudaEventDestroy(a));cuda_check(cudaEventDestroy(b));
        std::lock_guard<std::mutex> lock(mutex);
        host_probe_start=host_probe_end=nullptr;host_probe=nullptr;
        if(timed && ms>0){locked_copies.add(double(bytes)/1e6,1e3*double(ms));
            std::fprintf(stderr,"[ssd_vram_host] event=probe_copy bytes=%zu us=%.0f gbs=%.2f\n",bytes,1e3*double(ms),double(bytes)/1e6/double(ms));}
    }
    // The measured lines (ssd_vram_host_costs), mutex held. The residents' call: the least-squares line of its time
    // against its experts; when the resident count has little spread (e.g. high residency near top-k), anchor the
    // prior to a fixed GPU call-overhead estimate (~40 us) rather than a fixed per-expert slope, so slower or larger
    // expert formats do not inflate the intercept into a phantom call cost. A host call runs the same engine: its own
    // time is the residents' call (bounded below the measured mean host call time), and the rest per expert, fitted
    // through the origin (in place the transfer is in it). On a discrete GPU, the device targets this layer's jobs can take.
    void costs2(ssd_vram_host_costs & c){
        c={};
        ssd_prefill_fit r;for(const auto & x:resident_calls.s)r.add(x.first,x.second);
        double a=0,b=0;
        if(r.n>=1.0){
            const double mean_x=r.x/r.n,mean_y=std::max(0.0,r.t/r.n);
            const double call_prior=std::min(40.0,0.5*mean_y);
            const double slope_prior=mean_x>0.0?std::max(0.0,mean_y-call_prior)/mean_x:20.0;
            ssd_prefill_fit_line(r,call_prior,slope_prior,a,b);
        }
        c.resident_call_us=a;c.resident_expert_us=b;
        if(!host_calls.s.empty()){
            double hy=0;for(const auto & x:host_calls.s)hy+=x.second;
            const double mean_hy=std::max(0.0,hy/double(host_calls.s.size()));
            const double ha=a>=mean_hy?0.5*mean_hy:a;
            double kk=0,ky=0;for(const auto & x:host_calls.s){kk+=x.first*x.first;ky+=x.first*std::max(0.0,x.second-ha);}
            c.host_call_us=ha;c.host_expert_us=kk>0?ky/kk:0.0;
        }
        double mb=0,us=0;for(const auto & x:locked_copies.s){mb+=x.first;us+=x.second;}
        c.copy_us_per_mb=host_readable || !(mb>0)?0.0:us/mb;
        double pmb=0,pus=0;for(const auto & x:pageable_copies.s){pmb+=x.first;pus+=x.second;}
        c.pageable_us_per_mb=pmb>0?pus/pmb:0.0;
        c.vector_tokens=vector_tokens;
        size_t copying=0;for(const auto & d:deferred)if(!d.completed)copying+=moved_bytes(*d.format);
        c.link_busy_us=double(copying)/1e6*(c.copy_us_per_mb>0?c.copy_us_per_mb:0.0);
        c.in_place=host_readable;
        if(host_readable)return;
        size_t free_scratch=0;for(uint8_t busy:host_scratch_busy)free_scratch+=!busy;
        c.slots=int32_t(host_scratch?free_scratch:host_scratch_failed?0:host_scratch_slots);
        // the reservations copy_host_jobs would copy into
        if(table && table->in_flight)for(size_t j=0;j<table->requests.size() && j<64;++j){
            const int slot=j<table->admissions.size()?table->admissions[j]:-1;
            if(slot>=0 && !table->slots[size_t(slot)].valid && !table->slots[size_t(slot)].uploading &&
                    std::find(pending_uploads.begin(),pending_uploads.end(),j)==pending_uploads.end())c.reserved_rows|=uint64_t(1)<<j;
        }
    }
    void finish(float * output,size_t row_stride){
        if(!active || !table || !table->in_flight)return;
        const auto finish_start=timing?clock_type::now():clock_type::time_point{};
        drain();if(timing)finish_drain_us+=micros(finish_start);
        collect_calls();
        if(!failure.empty())throw std::runtime_error(failure);
        memory_sample();
        for(size_t j:pending_uploads)table->publish(j);
        pending_uploads.clear();
        if(!calls.empty() && (!output || row_stride<size_t(latent)))throw std::runtime_error("VRAM output geometry");
        // A call's rows: the residents' in output_rows' order (from the call's first engine row), a host batch's in its
        // jobs' order.
        for(const auto & c:calls){
            const float * rows=format_api->host_rows(c.engine)+size_t(c.first)*size_t(latent);
            for(int i=0;i<c.count;++i){
                const size_t row=c.host?size_t(c.tasks[size_t(i)].job.row):output_rows[size_t(c.first+i)];
                const float weight=c.host?c.tasks[size_t(i)].job.weight:output_weights[size_t(c.first+i)];
                const float * src=rows+size_t(i)*size_t(latent);
                float * dst=output+row*row_stride;
                for(int col=0;col<latent;++col){const float scaled=src[col]*weight;dst[col]=scaled;}
            }
        }
        layer_input_ready=false;
        {std::lock_guard<std::mutex> lock(mutex);release_calls();std::fill(host_scratch_busy.begin(),host_scratch_busy.end(),0);}
        table->finish();work.clear();output_rows.clear();output_weights.clear();
    }
    void prepare_prefill(const ssd_vram_request * r,int count,int * slots){
        if(count<0 || (count && (!r || !slots)) || count>n_experts)
            throw std::runtime_error("invalid grouped-prefill request union");
        if(count)std::fill(slots,slots+count,-1);
        std::vector<int32_t> seed_routes;seed_routes.swap(sink_seed_routes);
        sink_seed_slot.clear();sink_seed_pending.clear();
        if(prefill_live || prefill_queued || active || have_token)
            throw std::runtime_error("grouped prefill outside a retained prefill phase");
        if((!keep_across_requests && !ungated_prefill) || !count)return;
        if(growth_deferred)observe_settle();
        if(unified)reclaim_host(0,"floor");
        // A prefill without a tier yet (none made at load) reserves its engine and transient scratch here; its decode
        // arena is deferred until the first decode token.
        if(!has_storage() || !table || !format_mode)initialize_format(r[0].layer,false);
        else select(r[0].layer);
        for(int j=0;j<count;++j){
            if(r[j].layer!=r[0].layer || r[j].expert<0 || r[j].expert>=n_experts)
                throw std::runtime_error("invalid grouped-prefill expert key");
            check_roles(cur,r[j].role,"grouped-prefill role bytes are not the layout's");
        }
        prefill_expert_ids.clear();
        if(ungated_prefill)for(int j=0;j<count;++j)prefill_expert_ids.push_back(r[j].expert);
        // no prefill lane (the CUDA backend's products do not serve the formats): the CPU's
        if(!group)return;
        // the batched engine for the pass sizes announced (reserve_accumulate), before any read starts
        if(group && group_wanted_rows>group_rows)reserve_group_optional(group_wanted_rows);
        prefill_slots.resize(size_t(count));
        if(!table || is_homed(r[0].layer) || size_t(r[0].layer)>=table->layers.size()){
            std::fill(prefill_slots.begin(),prefill_slots.end(),-1);
            cpu_requests+=size_t(count);
            return;
        }
        // what the pass routes of the experts preloaded for this layer is the pass's now: its seeds plan around them
        {std::lock_guard<std::mutex> lock(lifecycle_mutex);table->adopt_preloaded(r,size_t(count));}
        if(!ungated_prefill)plan_sink_seeds(r,count,seed_routes);
        prefill_generation=table->acquire_slots(r,size_t(count),prefill_slots.data());
        std::copy(prefill_slots.begin(),prefill_slots.end(),slots);
        const size_t hits=size_t(std::count_if(prefill_slots.begin(),prefill_slots.end(),[](int slot){return slot>=0;}));
        gpu_hits+=hits;cpu_requests+=size_t(count)-hits;
        if(!hits){table->release_ready(prefill_generation);prefill_generation=0;return;}
        prefill_live=true;
    }
    int transient_prefill_available() const{
        return format_mode && group && (!ungated_prefill || (group_rows>0 && group_rows>=group_wanted_rows)) &&
            prefill_transient_arena && prefill_transient_bytes==stride*prefill_transient_slots;
    }
    // The prepared layer's grouped-prefill lane (ssd_vram_prefill_api v9): one engine serves every declared format.
    void lane(ssd_vram_prefill_lane & l) const{
        l={};
        if(!format_mode || !group || (ungated_prefill && (!group_rows || group_wanted_rows>group_rows)))return;
        l.engine=SSD_VRAM_PREFILL_ENGINE_BATCHED;
        l.vector_tokens=ungated_prefill?0:vector_tokens;
        l.in_place=host_readable;l.post_norm=1;
        vram_group_geometry g={};group_api->geometry(group,&g);
        l.route_bytes=g.route_bytes;l.token_bytes=g.token_bytes;l.output_bytes=g.output_bytes;
        l.fixed_bytes=g.fixed_bytes;l.bytes_per_token=g.bytes_per_token;
    }
    void launch_prefill(const void * q,size_t input_stride,const int32_t * routes,const float * weights,
            int nslots,int ntokens,const ssd_vram_prefill_transient * transient,int transient_count,
            const ssd_vram_prefill_launch * options){
        if(transient_count<0 || (transient_count && !transient))throw std::runtime_error("invalid grouped-prefill transient list");
        if(!prefill_live && !transient_count)return;
        if(!q || !routes || !weights || !options || nslots<0 || nslots>16 || ntokens<1 ||
                (nslots && ntokens>std::numeric_limits<int>::max()/nslots))
            throw std::runtime_error("invalid grouped-prefill launch");
        const ssd_vram_activation * a=&options->activation;
        // a pass of more than vector_tokens tokens runs the batched engine; the post norm: the batched engine applies
        // it, and so does the vector path of a one-token pass (as decode's CPU does to the tier's unweighted rows)
        const bool ungated=a->kind==SSD_VRAM_ACTIVATION_RELU_SQR;
        const bool batched=ungated || ntokens>vector_tokens;
        if(!group)throw std::runtime_error("grouped prefill without the batched engine");
        if(options->post_norm && (!std::isfinite(options->post_norm_eps) || options->post_norm_eps<=0))
            throw std::runtime_error("invalid grouped-prefill post norm");
        if(input_stride!=size_t(latent)*sizeof(float) || ungated!=ungated_prefill ||
                (a->kind!=SSD_VRAM_ACTIVATION_SITU && a->kind!=SSD_VRAM_ACTIVATION_SWIGLU_CLAMP &&
                 a->kind!=SSD_VRAM_ACTIVATION_SWIGLU && !ungated))
            throw std::runtime_error("grouped-prefill input or activation format");
        const size_t route_count=size_t(nslots)*size_t(ntokens);
        for(size_t i=0;i<route_count;++i){
            if(routes[i]<-1 || (routes[i]>=0 && size_t(routes[i])>=prefill_slots.size()) ||
                    !std::isfinite(weights[i]) || weights[i]<0)
                throw std::runtime_error("invalid grouped-prefill route");
        }
        if(transient_count){
            if(!transient_prefill_available())
                throw std::runtime_error("grouped-prefill transient scratch is unavailable");
            for(int i=0;i<transient_count;++i){
                const int request=transient[i].request_index;
                if(request<0 || size_t(request)>=prefill_slots.size() || prefill_slots[size_t(request)]>=0)
                    throw std::runtime_error("invalid grouped-prefill transient request");
                if(transient[i].source!=SSD_VRAM_PREFILL_TRANSIENT_RAM &&
                        transient[i].source!=SSD_VRAM_PREFILL_TRANSIENT_SSD)
                    throw std::runtime_error("invalid grouped-prefill transient source");
                check_payload(transient[i].role,now(),"invalid grouped-prefill transient roles");
                for(int j=0;j<i;++j)if(transient[j].request_index==request)
                    throw std::runtime_error("duplicate grouped-prefill transient request");
            }
        }
        if(size_t(ntokens)>std::numeric_limits<size_t>::max()/input_stride ||
                size_t(ntokens)>std::numeric_limits<size_t>::max()/size_t(latent))
            throw std::runtime_error("grouped-prefill workspace overflow");
        std::lock_guard<std::mutex> lock(mutex);
        if(!done)throw std::runtime_error("GPU job already outstanding");
        prefill_routes.assign(routes,routes+route_count);
        prefill_weights.assign(weights,weights+route_count);
        prefill_transient.clear();
        if(transient_count)prefill_transient.assign(transient,transient+transient_count);
        prefill_input_stride=input_stride;prefill_nslots=nslots;prefill_ntokens=ntokens;prefill_activation=*a;
        prefill_post_norm.clear();
        prefill_post_norm_eps=options->post_norm_eps;
        if(options->post_norm && !ungated){
            prefill_post_norm.assign(options->post_norm,options->post_norm+latent);
        }
        group_pass=batched;
        group_in_place=batched && host_readable && options->in_place;
        if(group_pass){
            // the input rows of the tokens with GPU work go straight into the engine's page-locked staging
            prefill_input.clear();prefill_output.clear();
            build_group_layer(static_cast<const uint8_t *>(q),input_stride);
            if(ungated && options->post_norm){
                if(prefill_expert_ids.size()!=prefill_slots.size())throw std::runtime_error("missing grouped-prefill expert IDs");
                prefill_post_norm.resize(group_request.size()*size_t(latent));
                for(size_t g=0;g<group_request.size();++g){
                    const float * scale=options->post_norm+size_t(prefill_expert_ids[size_t(group_request[g])])*latent;
                    std::copy_n(scale,latent,prefill_post_norm.data()+g*latent);
                }
            }
        }else{
            prefill_input.assign(static_cast<const uint8_t *>(q),
                    static_cast<const uint8_t *>(q)+size_t(ntokens)*input_stride);
            prefill_output.resize(size_t(ntokens)*size_t(latent));
        }
        prefill_job_stats={};
        prefill_job_stats.resident_experts=uint64_t(std::count_if(prefill_slots.begin(),prefill_slots.end(),[](int slot){return slot>=0;}));
        prefill_job_stats.transient_experts=uint64_t(transient_count);
        std::vector<int8_t> transient_source(prefill_slots.size(),-1); // per request: its transient's source, or -1
        for(const auto & item:prefill_transient){
            transient_source[size_t(item.request_index)]=int8_t(item.source);
            if(item.source==SSD_VRAM_PREFILL_TRANSIENT_RAM)++prefill_job_stats.ram_transient_experts;
            else ++prefill_job_stats.ssd_transient_experts;
        }
        for(size_t route=0;route<route_count;++route){
            const int request=prefill_routes[route];
            if(request<0)continue;
            if(prefill_slots[size_t(request)]>=0)++prefill_job_stats.resident_routes;
            else if(transient_source[size_t(request)]>=0){
                ++prefill_job_stats.transient_routes;
                if(transient_source[size_t(request)]==SSD_VRAM_PREFILL_TRANSIENT_RAM)++prefill_job_stats.ram_transient_routes;
                else ++prefill_job_stats.ssd_transient_routes;
            }
        }
        prefill_live=true;prefill_launched=true;
        failure.clear();done=false;prefill_queued=true;
        if(timing){launch_time=clock_type::now();++launches;}
        cv.notify_all();
    }
    void finish_prefill(float * output,size_t output_stride,ssd_vram_prefill_stats * stats){
        if(!prefill_live)return;
        const auto finish_start=timing?clock_type::now():clock_type::time_point{};
        drain();if(timing)finish_drain_us+=micros(finish_start);
        if(!failure.empty())throw std::runtime_error(failure);
        if(!output || output_stride<size_t(latent))throw std::runtime_error("grouped-prefill output geometry");
        const auto add_start=clock_type::now();
        if(group_pass){
            // the batched engine's accumulated rows: only the tokens with GPU work
            if(!group_output && !group_tokens.empty())throw std::runtime_error("grouped prefill engine returned no rows");
            for(size_t row=0;row<group_tokens.size();++row){
                float * destination=output+size_t(group_tokens[row])*output_stride;
                const float * source=group_output+row*size_t(latent);
                for(int col=0;col<latent;++col)destination[col]+=source[col];
            }
        }else for(int token_index=0;token_index<prefill_ntokens;++token_index){
            float * destination=output+size_t(token_index)*output_stride;
            const float * source=prefill_output.data()+size_t(token_index)*size_t(latent);
            for(int col=0;col<latent;++col)destination[col]+=source[col];
        }
        prefill_job_stats.output_add_us=micros(add_start);
        if(prefill_generation)table->release_ready(prefill_generation);
        if(stats)*stats=prefill_job_stats;
        if(prefill_job_stats.transient_experts)std::fprintf(stderr,
            "[ssd_vram_prefill_transient] experts=%llu routes=%llu upload_bytes=%llu upload_us=%.3f "
            "ram_experts=%llu ram_routes=%llu ram_upload_bytes=%llu ram_upload_us=%.3f "
            "ssd_experts=%llu ssd_routes=%llu ssd_upload_bytes=%llu ssd_upload_us=%.3f "
            "worker_us=%.3f scratch_bytes=%zu displacement_slots=0\n",
            (unsigned long long)prefill_job_stats.transient_experts,(unsigned long long)prefill_job_stats.transient_routes,
            (unsigned long long)prefill_job_stats.transient_upload_bytes,prefill_job_stats.transient_upload_us,
            (unsigned long long)prefill_job_stats.ram_transient_experts,
            (unsigned long long)prefill_job_stats.ram_transient_routes,
            (unsigned long long)prefill_job_stats.ram_transient_upload_bytes,
            prefill_job_stats.ram_transient_upload_us,
            (unsigned long long)prefill_job_stats.ssd_transient_experts,
            (unsigned long long)prefill_job_stats.ssd_transient_routes,
            (unsigned long long)prefill_job_stats.ssd_transient_upload_bytes,
            prefill_job_stats.ssd_transient_upload_us,
            prefill_job_stats.total_worker_us,prefill_transient_bytes);
        {std::lock_guard<std::mutex> lock(mutex);prefill_launched=false;}
        prefill_live=false;prefill_generation=0;prefill_slots.clear();prefill_input.clear();
        prefill_routes.clear();prefill_weights.clear();prefill_output.clear();prefill_transient.clear();work.clear();output_rows.clear();
        sink_seed_slot.clear();sink_seed_pending.clear();
    }
    void cancel_prefill(){
        {std::lock_guard<std::mutex> lock(lifecycle_mutex);cancel_seeds();}
        if(!prefill_live)return;
        drain();
        {std::lock_guard<std::mutex> lock(mutex);prefill_launched=false;}
        if(table && prefill_generation)table->release_ready(prefill_generation);
        prefill_live=false;prefill_generation=0;prefill_slots.clear();prefill_input.clear();
        prefill_routes.clear();prefill_weights.clear();prefill_output.clear();prefill_transient.clear();work.clear();output_rows.clear();
    }
    // Deferred path (ssd_vram_deferred_api): like a borrowed async admit, but the upload may outlive finish.
    void admit_deferred(const ssd_vram_request & r,const void * const * data,int * queued){
        if(!queued)throw std::runtime_error("null deferred VRAM admission result");
        *queued=0;
        if(!deferred_upload)throw std::runtime_error("deferred VRAM upload is off in the tier");
        if(!active || !table || !table->in_flight)return;
        for(size_t j=0;j<table->admissions.size();++j){
            const int slot=table->admissions[j];
            if(slot<0 || table->slots[slot].valid || table->slots[slot].uploading ||
                    std::find(pending_uploads.begin(),pending_uploads.end(),j)!=pending_uploads.end() || !vram_slot_table::same(r,table->requests[j]))continue;
            check_payload(data,now(),"invalid deferred VRAM admission source roles");
            {
                std::unique_lock<std::mutex> lock(mutex);
                if(!failure.empty())throw std::runtime_error(failure);
                const auto copying=[&]{return size_t(std::count_if(deferred.begin(),deferred.end(),[](const deferred_job & d){return !d.completed;}));};
                if(copying()>=deferred_capacity){
                    ++deferred_capacity_waits;const auto t=clock_type::now();
                    cv.wait(lock,[&]{return !failure.empty() || copying()<deferred_capacity;});
                    deferred_wait_us+=micros(t);
                    if(!failure.empty())throw std::runtime_error(failure);
                }
                table->reserve_upload(j);
                deferred.push_back({++deferred_sequence,slot,table->requests[j],{data[0],data[1],data[2]},false,false,false,&now()});
                ++deferred_uploads;deferred_peak=std::max(deferred_peak,deferred.size());
            }
            upload_cv.notify_one();*queued=1;
            break;
        }
    }
    // The prior ABI's set_prior and lookahead (ssd_vram_prior_api).
    bool set_prior(int32_t layer,const float * rates,int count){
        if(!rates || count!=n_experts)throw std::runtime_error("VRAM prior expert count");
        if(!active || !table || is_homed(layer) || layer<0 || size_t(layer)>=table->layers.size() || !format_of(layer))return false;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        table->set_prior(layer,rates,size_t(count));
        return true;
    }
    bool lookahead(const ssd_vram_request & r,const void * const * data,float probability){
        if(!deferred_upload || !active || !table || !table->in_flight || is_homed(r.layer) || r.layer<0 ||
                size_t(r.layer)>=table->layers.size())return false;
        const expert_format * x=format_of(r.layer);
        if(!x)return false;
        for(int i=0;i<3;++i)if(r.role[i].bytes!=x->payload[i])throw std::runtime_error("VRAM lookahead role bytes are not the layout's");
        check_payload(data,*x,"invalid VRAM lookahead source roles");
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(!failure.empty())throw std::runtime_error(failure);
            if(size_t(std::count_if(deferred.begin(),deferred.end(),[](const deferred_job & d){return !d.completed;}))>=deferred_capacity)return false;
            const int slot=table->reserve_lookahead(r,probability);
            if(slot<0)return false;
            deferred.push_back({++deferred_sequence,slot,r,{data[0],data[1],data[2]},false,false,false,x});
            ++deferred_uploads;deferred_peak=std::max(deferred_peak,deferred.size());
        }
        upload_cv.notify_one();
        return true;
    }
    // wait_layer: a layer to wait for, or SSD_VRAM_COLLECT_ALL, _NONE or _IF_IDLE (ssd_vram_deferred_api).
    void collect(int32_t wait_layer,ssd_vram_request * out,int32_t * aborted,int capacity,int * count){
        if(!count || capacity<0 || (capacity && (!out || !aborted)) || wait_layer<SSD_VRAM_COLLECT_IF_IDLE)throw std::runtime_error("invalid deferred VRAM collect");
        *count=0;
        if(!deferred_upload)throw std::runtime_error("deferred VRAM upload is off in the tier");
        if(table && (table->in_flight || table->lease_generation)){
            if(wait_layer==SSD_VRAM_COLLECT_IF_IDLE)return;
            throw std::runtime_error("deferred VRAM collect inside a layer or a residency lease");
        }
        std::unique_lock<std::mutex> lock(mutex);
        const auto copying=[&]{return std::any_of(deferred.begin(),deferred.end(),[&](const deferred_job & d){
            return !d.completed && (wait_layer==SSD_VRAM_COLLECT_ALL || d.key.layer==wait_layer);});};
        if((wait_layer>=0 || wait_layer==SSD_VRAM_COLLECT_ALL) && copying()){
            ++deferred_layer_waits;const auto t=clock_type::now();
            cv.wait(lock,[&]{return !copying();});
            deferred_wait_us+=micros(t);
        }
        if(!failure.empty())throw std::runtime_error(failure);
        for(auto it=deferred.begin();it!=deferred.end() && *count<capacity;){
            if(!it->completed){++it;continue;}
            if(!it->aborted){
                if(!table)throw std::runtime_error("deferred VRAM upload without a slot table");
                table->publish_upload(size_t(it->slot),it->key);
                ++deferred_published;
            }
            aborted[*count]=it->aborted;out[(*count)++]=it->key;it=deferred.erase(it);
        }
    }
    void wait_deferred(){
        drain_deferred();
        std::lock_guard<std::mutex> lock(mutex);
        if(!failure.empty())throw std::runtime_error(failure);
    }
    // The residency ABI's held(): under lifecycle_mutex, which every resize from another thread (host or OOM reclaim,
    // a prefill's seeds) takes.
    void held(int32_t layer,const int32_t * experts,int count,uint8_t * out){
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        for(int i=0;i<count;++i)out[i]=table && table->holds(layer,experts[i]);
    }
};
int fail(tier * t,char * error,size_t size,const std::exception & e){
    if(size)std::snprintf(error,size,"%s",e.what());
    try{t->release();}catch(const std::exception & drain_error){std::fprintf(stderr,"[ssd_vram_tier] cannot drain after %s: %s\n",e.what(),drain_error.what());std::abort();}
    return 1;
}
// Retired C ABI slots use only a static message before draining. Allocation or
// other drain failures must not escape this C boundary or leave work live.
int reject_implicit_format(void * p,char * error,size_t size,const char * message) noexcept {
    if(error && size)std::snprintf(error,size,"%s",message);
    if(p){
        try{static_cast<tier *>(p)->release();}
        catch(const std::exception & e){std::fprintf(stderr,"[ssd_vram_tier] cannot drain after %s: %s\n",message,e.what());std::abort();}
        catch(...){std::fprintf(stderr,"[ssd_vram_tier] cannot drain after %s: unknown exception\n",message);std::abort();}
    }
    return 1;
}
void * api_create(uint64_t, char * error, size_t size) noexcept {
    if (error && size) { std::snprintf(error, size, "GPU tier creation requires typed settings or explicit fixture policy"); }
    return nullptr;
}
void api_destroy(void * p){delete static_cast<tier *>(p);}
int api_begin(void * p,uint64_t epoch,uint64_t token,int decode,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->begin(epoch,token,decode);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int api_declare(void * p,const ssd_expert_layout * layout,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->declare(ssd::store::checked_layout(layout));return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int api_admit(void * p,const ssd_vram_request * r,const void * up,const void * gate,const void * down,int borrow,char * e,size_t n){auto * t=static_cast<tier *>(p);try{const void * data[]={up,gate,down};t->admit(*r,data,borrow!=0);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int api_finish(void * p,float * output,size_t stride,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->finish(output,stride);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int api_cancel(void * p,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->release();return 0;}catch(const std::exception & x){if(n)std::snprintf(e,n,"%s",x.what());return 1;}}
int deferred_admit(void * p,const ssd_vram_request * r,const void * up,const void * gate,const void * down,int * queued,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(!r)throw std::runtime_error("null deferred VRAM admission");const void * data[]={up,gate,down};t->admit_deferred(*r,data,queued);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int deferred_collect(void * p,int32_t wait_layer,ssd_vram_request * out,int32_t * aborted,int capacity,int * count,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->collect(wait_layer,out,aborted,capacity,count);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int deferred_wait(void * p,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->wait_deferred();return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
// A refused prior changes nothing: the tier keeps running on its own counts.
int prior_set(void * p,int32_t layer,const float * rates,int count,int * applied,char * e,size_t n){
    try{if(!p || !applied)throw std::runtime_error("null VRAM prior");*applied=0;
        *applied=static_cast<tier *>(p)->set_prior(layer,rates,count)?1:0;return 0;}
    catch(const std::exception & x){if(n)std::snprintf(e,n,"%s",x.what());return 1;}}
int prior_lookahead(void * p,const ssd_vram_request * r,const void * up,const void * gate,const void * down,float probability,
        int * queued,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(!r || !queued)throw std::runtime_error("null VRAM lookahead");
        const void * data[]={up,gate,down};*queued=0;*queued=t->lookahead(*r,data,probability)?1:0;return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_phase_complete(void * p,int decode,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->phase_complete(decode!=0);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_reserve_accumulate(void * p,int tokens,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->reserve_prefill_engine(tokens);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_reserve_pass(void * p,int tokens,char * e,size_t n){auto * t=static_cast<tier *>(p);try{t->reserve_prefill_pass(tokens);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_reserve(void * p,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->reserve();return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_preload_slots(void * p,int * slots,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(!slots)throw std::runtime_error("null VRAM preload count");
        *slots=int(std::min<size_t>(t->preload_slots(),size_t(INT32_MAX)));return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int elastic_preload(void * p,const ssd_vram_request * r,const void * up,const void * gate,const void * down,int * copied,
        char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(!r || !copied)throw std::runtime_error("null VRAM preload");
        const void * data[3]={up,gate,down};*copied=t->preload(*r,data)?1:0;return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int format_prepare(void * p,const ssd_vram_request * r,int count,int * slots,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->prepare_format(r,count,slots);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int format_launch(void * p,const void * q,size_t bytes,const ssd_vram_activation * a,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->launch_activation(q,bytes,a);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int format_prepare_rows(void * p,const ssd_vram_request * r,int count,int counted,int * slots,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(counted<0)throw std::runtime_error("VRAM request count");
        t->prepare_format(r,count,slots,counted);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int format_launch_rows(void * p,const void * q,size_t stride,const int32_t * request,const int32_t * row,const float * weight,
        int routes,const ssd_vram_activation * a,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->launch_rows(q,stride,request,row,weight,routes,a);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_prepare(void * p,const ssd_vram_request * r,int count,int * slots,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->prepare_prefill(r,count,slots);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_transient_available(void * p){return p?static_cast<tier *>(p)->transient_prefill_available():0;}
int prefill_launch(void * p,const void * q,size_t stride,const int32_t * routes,const float * weights,
        int nslots,int ntokens,const ssd_vram_prefill_transient * transient,int transient_count,
        const ssd_vram_prefill_launch * options,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->launch_prefill(q,stride,routes,weights,nslots,ntokens,transient,transient_count,options);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
void prefill_lane(void * p,ssd_vram_prefill_lane * lane){
    if(!lane)return;*lane={};if(p)static_cast<tier *>(p)->lane(*lane);}
int prefill_finish(void * p,float * output,size_t stride,ssd_vram_prefill_stats * stats,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{if(stats)*stats={};t->finish_prefill(output,stride,stats);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_cancel(void * p,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->cancel_prefill();return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_seed_routes(void * p,const int32_t * routes,int count,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{
        if(count<0 || (count && !routes))throw std::runtime_error("invalid prefill seed routes");
        t->sink_seed_routes.assign(routes,routes+count);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_seed_host(void * p,int32_t request,const void * up,const void * gate,const void * down,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{const void * data[]={up,gate,down};t->seed_from_host(request,data);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_seed_wait(void * p,int32_t request,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->wait_host_seed(request);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
int prefill_cold_admission_active(void *){return 0;}
int prefill_admit_cold(void * p,const ssd_vram_request *,const void *,const void *,const void *,
        int * admitted,char * e,size_t n){
    if(admitted)*admitted=0;
    return reject_implicit_format(p,e,n,"Q2 cold admission retired; use ordinary explicit-format prefill");
}
void residency_held(void * p,int32_t layer,const int32_t * experts,int count,uint8_t * out){
    if(!out || count<=0)return;
    std::fill(out,out+count,uint8_t(0));if(p && experts)static_cast<tier *>(p)->held(layer,experts,count,out);}
int host_available(void * p){return p && static_cast<tier *>(p)->format_mode;}
int host_launch(void * p,const ssd_vram_host_job * jobs,int count,int * accepted,char * e,size_t n){
    auto * t=static_cast<tier *>(p);try{t->launch_host(jobs,count,accepted);return 0;}catch(const std::exception & x){return fail(t,e,n,x);}}
void host_costs(void * p,double * resident_us,double * host_us){
    auto * t=static_cast<tier *>(p);std::lock_guard<std::mutex> lock(t->mutex);
    if(resident_us)*resident_us=t->resident_us_per_expert;if(host_us)*host_us=t->host_us_per_expert;}
void host_costs2(void * p,ssd_vram_host_costs * c){
    if(!c)return;*c={};auto * t=static_cast<tier *>(p);if(!t)return;
    std::lock_guard<std::mutex> lock(t->mutex);t->costs2(*c);}
// Not through fail(): a refused registration leaves the tier as it was; the caller keeps the memory pageable.
int host_register(void * p,const void * pointer,size_t bytes,char * e,size_t n){
    auto * t=static_cast<tier *>(p);
    if(!t || !pointer || !bytes){if(n)std::snprintf(e,n,"invalid host registration");return 1;}
    if(t->host_readable)return 0;
    if(t->device<0){if(n)std::snprintf(e,n,"host registration before the tier knows its device");return 1;}
    cudaError_t rc=cudaSetDevice(t->device);
    if(rc==cudaSuccess)rc=cudaHostRegister(const_cast<void *>(pointer),bytes,cudaHostRegisterDefault);
    if(rc!=cudaSuccess){(void)cudaGetLastError();if(n)std::snprintf(e,n,"cudaHostRegister: %s",cudaGetErrorString(rc));return 1;}
    // the range is registered: a failed probe copy only leaves the copy unmeasured
    try{t->host_registered(pointer,bytes);}catch(const std::exception & x){
        (void)cudaGetLastError();std::fprintf(stderr,"[ssd_vram_host] event=probe_copy status=fail error=%s\n",x.what());}
    return 0;}
int host_unregister(void * p,const void * pointer,char * e,size_t n){
    auto * t=static_cast<tier *>(p);
    if(!t || !pointer){if(n)std::snprintf(e,n,"invalid host unregistration");return 1;}
    if(t->host_readable)return 0;
    try{t->host_unregistering(pointer);}catch(const std::exception & x){if(n)std::snprintf(e,n,"%s",x.what());return 1;}
    cudaError_t rc=t->device>=0?cudaSetDevice(t->device):cudaSuccess;
    if(rc==cudaSuccess)rc=cudaHostUnregister(const_cast<void *>(pointer));
    if(rc!=cudaSuccess){(void)cudaGetLastError();if(n)std::snprintf(e,n,"cudaHostUnregister: %s",cudaGetErrorString(rc));return 1;}
    return 0;}
void policy_set_host_demand(void * p,uint64_t bytes){
    auto * t=static_cast<tier *>(p);if(!t)return;
    std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
    if(t->host_demand==size_t(bytes))return;
    const size_t before=t->host_demand;
    t->host_demand=size_t(bytes);t->publish_reserve();
    if(t->unified && (before>t->host_demand?before-t->host_demand:t->host_demand-before)>=(size_t(256)<<20))
        std::fprintf(stderr,"[ssd_vram_host_reserve] reason=host_demand demand_before=%zu demand=%zu floor=%zu\n",before,t->host_demand,t->host_floor);}
void policy_set_host_floor(void * p,uint64_t bytes){
    auto * t=static_cast<tier *>(p);if(!t)return;
    std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
    if(t->host_floor==size_t(bytes))return;
    const size_t before=t->host_floor;
    t->host_floor=size_t(bytes);t->publish_reserve();
    if(t->unified)std::fprintf(stderr,"[ssd_vram_host_reserve] reason=floor floor_before=%zu floor=%zu demand=%zu\n",before,t->host_floor,t->host_demand);}
uint64_t policy_host_bytes(void * p){
    auto * t=static_cast<tier *>(p);if(!t)return 0;
    std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
    // on unified memory the engines' page-locked staging comes out of the same DRAM as their device buffers
    return t->unified?t->capacity_bytes+t->prefill_transient_bytes+
        (t->host_scratch?t->stride*t->host_scratch_slots:0)+(t->group?t->group_api->device_bytes(t->group)+t->group_api->host_bytes(t->group):0)+
        t->decode_engine_device.load()+t->decode_engine_host.load():0;}
int policy_reclaim_host(void * p,uint64_t bytes){
    auto * t=static_cast<tier *>(p);if(!t)return 1;
    try{return t->reclaim_host(size_t(std::min<uint64_t>(bytes,SIZE_MAX)),bytes?"host_reserve":"floor")?0:1;}catch(const std::exception & x){
        std::fprintf(stderr,"[ssd_vram_elastic] event=host_reclaim status=fail error=%s\n",x.what());return 1;}}
void policy_set_miss_cost(void * p,double ram_us,double drive_us){
    auto * t=static_cast<tier *>(p);if(!t)return;
    std::lock_guard<std::mutex> lock(t->mutex);
    if(std::isfinite(ram_us) && ram_us>0)t->ram_us=t->ram_cost.observe(ram_us);
    if(std::isfinite(drive_us) && drive_us>0)t->drive_us=t->drive_cost.observe(drive_us);}
void policy_set_ram_holds(void * p,int (*holds)(void *,int32_t,int32_t),void * arg){
    auto * t=static_cast<tier *>(p);if(!t)return;
    t->ram_holds=holds;t->ram_holds_arg=arg;
    if(t->table){t->table->ram_holds=holds;t->table->ram_holds_arg=arg;}}
void policy_set_ram_demote(void * p,ssd_vram_ram_demote_fn demote,void * arg){
    auto * t=static_cast<tier *>(p);if(!t)return;
    t->ram_demote=demote;t->ram_demote_arg=arg;}
void policy_set_homed_layers(void * p,const int32_t * layers,int count){
    auto * t=static_cast<tier *>(p);if(!t)return;
    try{t->set_homed_layers(layers,count);}catch(const std::exception & x){
        std::fprintf(stderr,"[ssd_vram_tier] event=set_homed_layers status=fail error=%s\n",x.what());}}
uint64_t policy_device_bytes(void * p){
    auto * t=static_cast<tier *>(p);if(!t)return 0;
    std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
    return (t->unified || t->poisoned)?0:t->capacity_bytes;}
int policy_release_storage(void * p){
    auto * t=static_cast<tier *>(p);if(!t)return 0;
    try{
        std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
        if(!t->table && !t->has_storage())return 0;
        if(t->poisoned || !t->quiescent())return 1;
        t->release_table_locked();
        return 0;
    }catch(const std::exception & x){
        std::fprintf(stderr,"[ssd_vram_tier] event=release_storage status=fail error=%s\n",x.what());
        return 1;
    }}
int policy_set_thread_cpus(void * p,const int * cpus,int count,char * e,size_t n){
    auto * t=static_cast<tier *>(p);
    if(!t || !cpus || count<1){if(n)std::snprintf(e,n,"invalid GPU tier thread CPUs");return 1;}
    try{t->thread_cpus.assign(cpus,cpus+count);t->place_threads();return 0;}
    catch(const std::exception & x){if(n)std::snprintf(e,n,"%s",x.what());return 1;}}
void * create_test_tier(uint64_t bytes, const tier_options * options, char * error, size_t size) noexcept {
    try {
        if (!options) { throw std::runtime_error("missing explicit CUDA fixture policy"); }
        return new tier(bytes, *options);
    } catch (const std::exception & e) {
        if (error && size) { std::snprintf(error, size, "%s", e.what()); }
        return nullptr;
    }
}
void * create_configured_tier(const ssd::settings::snapshot * input, const ssd::runtime_services * services,
        char * error, size_t size) noexcept {
    try {
        if (!input) { throw std::runtime_error("missing typed GPU tier settings"); }
        if (!services || !services->host) { throw std::runtime_error("missing process host budget client"); }
        if (services->gpu_device < 0) { throw std::runtime_error("invalid configured CUDA device"); }
        const auto settings = *input;
        const auto * budget = settings.vram_budget();
        const auto * reserve = settings.integer("vram.reserve_mib");
        const auto * slots = settings.integer("vram.max_slots");
        if (!budget || !reserve || !slots || *reserve > 8192) {
            throw std::runtime_error("invalid typed GPU tier budget or reserve");
        }
        const uint64_t bytes = budget->automatic ? tier::automatic_budget : budget->bytes;
        if (!bytes || (bytes != tier::automatic_budget && bytes > (64ull << 30))) {
            throw std::runtime_error("GPU tier requires a nonzero typed vram.budget");
        }
        tier_options options;
        options.fixture = false;
        // The tier grows until this is left free: the reserve, and above it what nothing counts or can hold in advance
        // (graph instantiation, kernels), so that it does not come out of the reserve. The free memory the driver
        // never gives out is measured instead (measure_withheld).
        const size_t margin = size_t(*reserve) + tier::driver_margin_mib;
        options.safety_mib = options.margin_mib = margin;
        options.low_mib = size_t(*reserve);
        options.high_mib = margin;
        options.max_slots = size_t(*slots);
        options.async_upload = options.keep_across_requests = options.elastic = options.demand_reclaim = true;
        options.deferred_upload = options.global = options.count_policy = options.adaptive_admission = true;
        options.min_count = 2.5;
        options.half_life = 64;
        if (services && services->debug) {
            const auto debug = *services->debug;
            options.memory_trace = debug.ledger;
            options.timing = debug.profile;
        }
        return new tier(bytes, options, services->host, services->gpu_device);
    } catch (const std::exception & e) {
        if (error && size) { std::snprintf(error, size, "%s", e.what()); }
        return nullptr;
    }
}
} // namespace
extern "C" const ssd_vram_policy_api * ssd_vram_policy_get_api(){
    static const ssd_vram_policy_api api={8,sizeof(ssd_vram_policy_api),policy_set_miss_cost,policy_set_host_demand,
        policy_set_host_floor,policy_reclaim_host,policy_host_bytes,policy_set_thread_cpus,policy_set_ram_holds,
        policy_set_homed_layers,policy_device_bytes,policy_release_storage,policy_set_ram_demote};return &api;
}
extern "C" const ssd_vram_prior_api * ssd_vram_prior_get_api(){
    static const ssd_vram_prior_api api={1,sizeof(ssd_vram_prior_api),prior_set,prior_lookahead};return &api;
}
extern "C" const ssd_vram_host_api * ssd_vram_host_get_api(){
    static const ssd_vram_host_api api={3,sizeof(ssd_vram_host_api),host_available,host_launch,host_costs,
        host_register,host_unregister,host_costs2};return &api;
}
extern "C" const ssd_vram_tier_api * ssd_vram_tier_get_api(){
    static const ssd_vram_tier_api api={3,sizeof(ssd_vram_tier_api),api_create,api_destroy,api_declare,api_begin,api_admit,api_finish,api_cancel};return &api;
}
extern "C" const ssd_vram_residency_api * ssd_vram_residency_get_api(){
    static const ssd_vram_residency_api api={3,sizeof(ssd_vram_residency_api),residency_held};return &api;
}
extern "C" const ssd_vram_deferred_api * ssd_vram_deferred_get_api(){
    static const ssd_vram_deferred_api api={3,sizeof(ssd_vram_deferred_api),deferred_admit,deferred_collect,deferred_wait};return &api;
}
extern "C" const ssd_vram_elastic_api * ssd_vram_elastic_get_api(){
    static const ssd_vram_elastic_api api={8,sizeof(ssd_vram_elastic_api),elastic_phase_complete,elastic_reserve_accumulate,elastic_reserve,
        elastic_preload_slots,elastic_preload,elastic_reserve_pass};return &api;
}
extern "C" const ssd_vram_format_api * ssd_vram_format_get_api(){
    static const ssd_vram_format_api api={5,sizeof(ssd_vram_format_api),format_prepare,format_launch,format_prepare_rows,
        format_launch_rows};return &api;
}
extern "C" const ssd_vram_prefill_api * ssd_vram_prefill_get_api(){
    static const ssd_vram_prefill_api api={12,sizeof(ssd_vram_prefill_api),prefill_prepare,
        prefill_transient_available,prefill_launch,prefill_finish,prefill_cancel,
        prefill_cold_admission_active,prefill_admit_cold,prefill_lane,
        prefill_seed_routes,prefill_seed_host,prefill_seed_wait};return &api;
}

extern "C" const ssd::gpu::settings_api * ggml_backend_cuda_ssd_tier_settings_get_api() {
    static const ssd::gpu::settings_api api = { 2, sizeof(ssd::gpu::settings_api), sizeof(ssd::runtime_services), create_configured_tier };
    return &api;
}

extern "C" const ssd::gpu::testing::api * ggml_ssd_tier_testing_get_api() {
    static const ssd::gpu::testing::api api = { 3, sizeof(ssd::gpu::testing::api), create_test_tier };
    return &api;
}
