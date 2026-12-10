// SPDX-License-Identifier: Apache-2.0
// Resident VRAM expert tier for discrete Vulkan GPUs.
//
// Shares vram_slot_table with the CUDA/ROCm tier for deterministic heat/eviction,
// size classes, elastic block growth/shrink, OOM reclamation with compaction,
// prefill seeding, and deferred background uploads. Executes decode (1-row and
// multi-row) and grouped prefill (resident hits + streamed RAM/SSD transients)
// through a dedicated Vulkan ggml_backend_t so every quant format supported by
// ggml-vulkan runs natively without per-quant custom shaders.
#include "vulkan-vram-tier.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "../ggml-impl.h"

#include "gpu-tier-settings.h"
#include "gpu/vram-slot-table.h"
#include "io/ring-types.h"
#include "place/layer-plan.h"
#include "place/runtime-policy.h"
#include "platform/threads.h"
#include "settings/settings.h"
#include "store/expert-layout.h"
#include "telemetry/telemetry.h"
#include "testing/tier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ssd { namespace gpu {
namespace {

using clock_type = std::chrono::steady_clock;
using tier_options = ssd::gpu::testing::tier_options;

double micros(clock_type::time_point start) {
    return std::chrono::duration<double, std::micro>(clock_type::now() - start).count();
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) { return value; }
    return ((value + alignment - 1) / alignment) * alignment;
}

void set_error(char * error, size_t size, const char * message) {
    if (error && size) { std::snprintf(error, size, "%s", message ? message : "unknown error"); }
}

#if defined(_MSC_VER)
#define SSD_VK_RESTRICT __restrict
#else
#define SSD_VK_RESTRICT __restrict__
#endif

// Upper bound on tensors created per expert in a single ggml_cgraph:
// 3 weights + idx + get_rows + 3 mul_mat + up to 10 activation nodes +
// post_norm mul/rms_norm + weight mul = ~22.
constexpr size_t tensors_per_expert = 32;
constexpr size_t decode_resident_batch_max = 256;
constexpr size_t prefill_resident_batch_experts = 16;
constexpr int    prefill_max_chunk_rows = 1536;
constexpr int    prefill_x_max_rows = 8192;
constexpr int    prefill_acc_max_rows = 8192;

// Batch linear regression y = c * fixed + r * route for grouped prefill calibration.
struct batch_fit {
    double cc = 0, cr = 0, rr = 0, ct = 0, rt = 0;
    void add(double count, double rows, double us) {
        cc += count * count; cr += count * rows; rr += rows * rows; ct += count * us; rt += rows * us;
    }
    void line(double & fixed, double & route) const {
        const double det = cc * rr - cr * cr;
        fixed = det > 0 ? (ct * rr - rt * cr) / det : -1.0;
        route = det > 0 ? (rt * cc - ct * cr) / det : -1.0;
        if (fixed < 0) { fixed = 0; route = rr > 0 ? rt / rr : 0; }
        else if (route < 0) { route = 0; fixed = cc > 0 ? ct / cc : 0; }
    }
};

struct rolling_samples {
    std::deque<std::pair<double, double>> s;
    void add(double x, double y) {
        if (!std::isfinite(x) || !std::isfinite(y) || x <= 0.0 || y < 0.0) { return; }
        s.emplace_back(x, y);
        if (s.size() > 64) { s.pop_front(); }
    }
};

struct vk_tier {
    const tier_options configuration;
    static constexpr size_t   default_block_slots = 16;
    // Keep 384 MiB of Vulkan driver/graph headroom so RADV/TTM and WDDM do not
    // spill decode scratch or staging buffers to host GTT when VRAM is >99% full.
    static constexpr size_t   driver_margin_mib = 384;
    static constexpr uint64_t automatic_budget = UINT64_MAX;
    static constexpr int      vector_tokens = 1;

    uint64_t budget = 0, epoch = 0, token = 0, capacity_bytes = 0, safety_bytes = 0;
    uint64_t gpu_hits = 0, cpu_requests = 0, uploads = 0, upload_bytes = 0, borrowed_uploads = 0;
    double   upload_us = 0, compute_us = 0;
    bool     active = false, have_token = false, async_upload = false;
    bool     keep_across_requests = false, timing = false;
    uint64_t arena_epoch = 0;
    bool     adopt_next_decode = false;

    int device = -1;
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t dev_buft = nullptr;
    size_t dev_alignment = 256;
    size_t buft_max_size = size_t(1) << 30;
    size_t role_align = 4096;
    bool   is_rebar = false;

    int latent = 0, hidden = 0, n_experts = 0;

    struct expert_format {
        int    type[3]        = { -1, -1, -1 };
        size_t payload[3]     = {};
        size_t role_bytes[3]  = {};
        size_t role_offset[3] = {};
        size_t bytes          = 0;
        bool   usable         = false;
        std::set<std::pair<int, size_t>> warmed;
    };
    std::vector<expert_format> formats;
    std::vector<int> layer_format, priority, active_priority;
    // GPU-homed routed layers excluded from active_priority, pool_classes, logical_max, and seed divisors.
    std::vector<int32_t> homed_layers;
    bool homed_dirty = false;
    struct saved_layer_heat { std::vector<double> counts; uint64_t observed = 0; };
    uint64_t saved_heat_step = 0;
    std::vector<saved_layer_heat> saved_heat;
    size_t cur = 0, stride = 0;

    // Size-class metadata for mixed-quant models.
    std::vector<uint8_t> layer_class, pool_classes;
    std::vector<size_t>  class_bytes;

    struct slot_location {
        ggml_backend_buffer_t buffer = nullptr;
        size_t offset = 0;
    };
    struct arena_block {
        ggml_backend_buffer_t buffer = nullptr;
        size_t first_slot = 0, slot_count = 0, bytes = 0;
    };
    std::vector<arena_block>   blocks;
    std::vector<slot_location> slot_locations;

    // Lock ordering: ALWAYS acquire lifecycle_mutex before mutex.
    std::mutex lifecycle_mutex;
    bool   elastic_requested = false, elastic_active = false, elastic_demand_reclaim = false;
    bool   reclaimer_registered = false, reclaimer_armed = false, poisoned = false;
    bool   decode_growth_done = false;
    bool   growth_deferred = false, settled = false;
    bool   init_deferred = false;
    uint64_t init_deferred_events = 0;
    size_t settle_free = SIZE_MAX;
    size_t block_slots = default_block_slots;
    size_t base_slots = 0, max_slots = 0;
    size_t elastic_safety_blocks = 0, elastic_safety_mib = 0, elastic_max_slots = 0;
    uint64_t phase_generation = 0, grow_events = 0, proactive_blocks = 0, reactive_blocks = 0;
    uint64_t base_blocks_reclaimed = 0, compaction_moves = 0;
    uint64_t phase_reactive_start = 0, phase_base_reclaimed_start = 0, phase_reclaim_requests = 0;
    size_t   phase_slots_before = 0, phase_free_before = 0;

    bool   watermark = true;
    size_t watermark_low_mib = 64, watermark_high_mib = 192;
    uint64_t watermark_ticks = 0, watermark_busy = 0, watermark_shrinks = 0, watermark_grows = 0;
    size_t watermark_free_min = SIZE_MAX;
    bool   owed = false, owed_hold = false;

    std::unique_ptr<vram_slot_table> table;
    bool backend_ready = false;

    // Cost calibration & adaptive admission.
    rolling_samples resident_calls, pageable_copies;
    double resident_us_per_expert = 0, ram_us = 0, drive_us = 0, upload_us_per_expert = 0;
    ssd::place::cost_filter ram_cost, drive_cost;
    bool   adaptive_admission = false;
    uint64_t admission_updates = 0;
    int (*ram_holds)(void *, int32_t, int32_t) = nullptr;
    void * ram_holds_arg = nullptr;
    ssd_vram_ram_demote_fn ram_demote = nullptr;
    void * ram_demote_arg = nullptr;
    uint64_t demotions_attempted = 0, demotions_saved = 0;

    // Decode workspace & async worker state.
    struct decode_group {
        int slot = -1;
        std::vector<int32_t> input_rows;
        std::vector<size_t>  out_rows;
        std::vector<float>   weights;
    };
    ggml_backend_buffer_t decode_in_buf = nullptr;
    ggml_backend_buffer_t decode_work_buf = nullptr;
    ggml_backend_buffer_t decode_out_buf = nullptr;
    ggml_backend_buffer_t decode_pinned_in_buf = nullptr;
    ggml_backend_buffer_t decode_pinned_out_buf = nullptr;
    size_t decode_in_bytes = 0, decode_work_bytes = 0, decode_out_bytes = 0;
    size_t decode_pinned_in_bytes = 0, decode_pinned_out_bytes = 0;
    std::vector<uint8_t> decode_graph_mem;
    std::vector<uint8_t> decode_host_in;
    std::vector<uint8_t> decode_host_out;
    std::vector<size_t>  decode_group_out_offsets;

    std::vector<float>        decode_input_rows;
    std::vector<decode_group> decode_groups;
    ssd_vram_activation       decode_activation = {};
    bool                      decode_launched = false;
    std::vector<size_t>       pending_uploads;

    // Prefill workspace & transient staging.
    bool gpu_prefill_gather_ok = false;
    bool gpu_prefill_post_ok = false;
    ggml_backend_buffer_t prefill_in_buf = nullptr;
    ggml_backend_buffer_t prefill_x_buf = nullptr;
    ggml_backend_buffer_t prefill_acc_buf = nullptr;
    ggml_backend_buffer_t prefill_idx_buf = nullptr;
    ggml_backend_buffer_t prefill_w_buf = nullptr;
    ggml_backend_buffer_t prefill_norm_buf = nullptr;
    ggml_backend_buffer_t prefill_work_buf = nullptr;
    ggml_backend_buffer_t prefill_out_buf = nullptr;
    ggml_backend_buffer_t prefill_pinned_buf = nullptr;
    ggml_backend_buffer_t prefill_transient_buf = nullptr;
    size_t prefill_in_bytes = 0, prefill_x_bytes = 0, prefill_acc_bytes = 0, prefill_idx_bytes = 0;
    size_t prefill_w_bytes = 0, prefill_norm_bytes = 0;
    size_t prefill_work_bytes = 0, prefill_out_bytes = 0;
    size_t prefill_pinned_bytes = 0;
    size_t prefill_transient_bytes = 0, prefill_transient_slots = 0;
    size_t prefill_transient_banks = 0, prefill_transient_bank_slots = 0;
    int    prefill_reserved_rows = 0, prefill_x_rows = 0, prefill_acc_rows = 0, prefill_wanted_rows = 0;
    std::vector<uint8_t> prefill_graph_mem;
    std::vector<uint8_t> prefill_host_in;
    std::vector<uint8_t> prefill_host_idx;
    std::vector<uint8_t> prefill_host_w;
    std::vector<uint8_t> prefill_host_out;

    bool     prefill_transient_phase = true;
    bool     prefill_live = false;
    bool     prefill_launched = false;
    bool     prefill_input_in_pinned = false;
    bool     prefill_used_gpu_acc = false;
    bool     prefill_acc_compact = false;
    uint64_t prefill_generation = 0;
    int      prefill_nslots = 0, prefill_ntokens = 0;
    size_t   prefill_input_stride = 0;
    std::vector<int>     prefill_slots;
    std::vector<uint8_t> prefill_input;
    std::vector<int32_t> prefill_routes;
    std::vector<float>   prefill_weights;
    std::vector<ssd_vram_prefill_transient> prefill_transient;
    ssd_vram_activation  prefill_activation = {};
    std::vector<float>   prefill_post_norm;
    float                prefill_post_norm_eps = 0.0f;
    std::vector<int32_t> prefill_active_tokens;
    std::vector<float>   prefill_accumulator;
    std::vector<uint8_t> prefill_touched;
    ssd_vram_prefill_stats prefill_job_stats = {};
    uint64_t prefill_layers_total = 0, prefill_batches_total = 0;
    double   prefill_x_up_us_total = 0, prefill_fill_us_total = 0, prefill_comp_us_total = 0;
    double   prefill_d2h_us_total = 0, prefill_cpu_add_us_total = 0, prefill_out_add_us_total = 0;

    // Prefill seeding (ssd_vram_prefill_api v10).
    struct pending_seed {
        int slot = -1;
        ssd_vram_request key = {};
        uint8_t roles = 0;
    };
    std::vector<pending_seed> seeds;
    std::set<int> seed_planned;
    uint64_t seed_plan_generation = UINT64_MAX;
    uint64_t prompt_count = 0;
    bool     prompt_open = false;
    uint64_t seeds_planned = 0, seeds_swapped = 0, seeds_published = 0, seeds_cancelled = 0, seeds_released = 0;
    uint64_t seed_copies = 0, seed_bytes = 0, seed_swap_bytes_used = 0;
    double   seed_wait_us = 0;
    std::vector<int32_t> sink_seed_routes;
    std::vector<int>     sink_seed_slot;
    std::vector<uint8_t> sink_seed_pending;

    // Worker, transient/deferred upload, and dedicated host-seed threads.
    // Host-seed uploads MUST NOT share upload_thread with prefill_stage:
    // prefill_stage blocks in item.stage(..., 0) waiting for SSD ring reads,
    // while the CPU consumer calls seed_host() + seed_wait() BEFORE releasing
    // its ring slot. Sharing one thread creates a 3-way deadlock:
    // CPU (seed_wait) -> upload_thread (stage wait) -> SSD I/O (ring slot) -> CPU.
    std::thread worker, upload_thread, seed_thread;
    std::mutex mutex;
    std::condition_variable cv, upload_cv, seed_cv;
    bool stopping = false;
    bool decode_queued = false, prefill_queued = false, done = true;

    struct upload_job {
        size_t request = 0;
        int slot = -1;
        slot_location loc = {};
        const void * data[3] = {};
        bool borrow = false;
        const expert_format * fmt = nullptr;
    };
    std::deque<upload_job> upload_jobs;

    struct prefill_expert_job {
        int32_t request = -1;
        slot_location loc = {};
        std::vector<int32_t> rows;
        std::vector<float>   weights;
    };

    // Double-buffered async transient staging handoff (worker -> upload_thread -> worker).
    struct prefill_stage_state {
        bool active = false;
        bool claimed = false;
        bool done = false;
        int  bank = 0;
        size_t start_index = 0;
        size_t row_limit = 0;
        const expert_format * fmt = nullptr;
        std::vector<std::vector<int32_t>> * req_rows = nullptr;
        std::vector<std::vector<float>>   * req_weights = nullptr;

        size_t consumed = 0;
        std::vector<prefill_expert_job> jobs;
        double read_wait_us = 0.0;
        double upload_us = 0.0, ram_upload_us = 0.0, ssd_upload_us = 0.0;
        uint64_t upload_bytes = 0, ram_upload_bytes = 0, ssd_upload_bytes = 0;
        std::string error;
    } prefill_stage;

    struct seed_job {
        int32_t request = -1;
        slot_location loc = {};
        const void * data[3] = {};
        const expert_format * fmt = nullptr;
    };
    std::deque<seed_job> seed_jobs;
    bool seed_running = false;

    // Deferred uploads (ssd_vram_deferred_api v3).
    bool deferred_upload = false;
    struct deferred_job {
        uint64_t id = 0;
        int slot = -1;
        slot_location loc = {};
        ssd_vram_request key = {};
        const void * data[3] = {};
        bool started = false, completed = false, aborted = false;
        const expert_format * fmt = nullptr;
    };
    std::deque<deferred_job> deferred;
    size_t   deferred_capacity = 32, deferred_peak = 0;
    uint64_t deferred_sequence = 0, deferred_uploads = 0, deferred_published = 0;
    uint64_t deferred_layer_waits = 0, deferred_capacity_waits = 0, deferred_aborted = 0;
    double   deferred_wait_us = 0;

    ssd::platform::cpu_list thread_cpus;
    std::string failure;

    explicit vk_tier(uint64_t b, const tier_options & options = {}, int configured_device = -1)
        : configuration(options),
          budget(b),
          safety_bytes(options.safety_mib << 20),
          async_upload(options.async_upload),
          keep_across_requests(options.keep_across_requests),
          timing(options.timing),
          device(configured_device),
          elastic_requested(options.elastic),
          elastic_demand_reclaim(options.demand_reclaim || b == automatic_budget),
          elastic_safety_blocks(options.safety_blocks),
          elastic_safety_mib(options.margin_mib),
          elastic_max_slots(options.max_slots),
          watermark(options.watermark),
          watermark_low_mib(options.low_mib),
          watermark_high_mib(options.high_mib),
          adaptive_admission(options.adaptive_admission),
          deferred_upload(options.deferred_upload) {
        if (watermark && watermark_high_mib <= watermark_low_mib) {
            throw std::runtime_error("Vulkan VRAM watermark high margin must exceed low reserve");
        }
        if (deferred_upload && !async_upload) {
            throw std::runtime_error("deferred Vulkan VRAM uploads require async uploads");
        }
        if (budget == automatic_budget && !(elastic_requested && keep_across_requests && configuration.global)) {
            throw std::runtime_error("an automatic Vulkan VRAM budget requires an elastic global tier kept across requests");
        }
        pending_uploads.reserve(16);
    }

    ~vk_tier() {
        try {
            disarm_reclaimer();
            unregister_oom_reclaimer();
            release();
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping = true;
            }
            cv.notify_all();
            upload_cv.notify_all();
            seed_cv.notify_all();
            if (worker.joinable()) { worker.join(); }
            if (upload_thread.joinable()) { upload_thread.join(); }
            if (seed_thread.joinable()) { seed_thread.join(); }
            report("destroy");
            free_decode_buffers();
            free_prefill_buffers();
            if (backend) { ggml_backend_free(backend); backend = nullptr; }
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("[ssd_vk_vram] destroy error: %s\n", e.what());
        }
    }

    // ---- Low-level Vulkan buffer & memory helpers ----

    void ensure_device() {
        if (dev) { return; }
        if (device < 0) { throw std::runtime_error("Vulkan VRAM tier has no configured device"); }
        dev = vk_device_from_index(device);
        if (!dev) { throw std::runtime_error("Vulkan VRAM tier device index is unavailable"); }
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            throw std::runtime_error("Vulkan VRAM tier serves discrete GPUs only");
        }
        dev_buft = ggml_backend_dev_buffer_type(dev);
        if (!dev_buft) { throw std::runtime_error("Vulkan device has no default buffer type"); }
        dev_alignment = std::max<size_t>(16, ggml_backend_buft_get_alignment(dev_buft));
        buft_max_size = ggml_backend_buft_get_max_size(dev_buft);
        role_align = std::max<size_t>(4096, dev_alignment);
        is_rebar = vk_device_is_rebar(device);
    }

    void mem_info(size_t * free_bytes, size_t * total_bytes) const {
        *free_bytes = 0;
        *total_bytes = 0;
        if (dev) { ggml_backend_dev_memory(dev, free_bytes, total_bytes); }
    }

    static void write_buffer(ggml_backend_buffer_t buf, size_t offset, const void * src, size_t nbytes) {
        if (nbytes == 0) { return; }
        ggml_tensor t = {};
        t.type = GGML_TYPE_I8;
        t.ne[0] = int64_t(nbytes); t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0] = 1; t.nb[1] = nbytes; t.nb[2] = nbytes; t.nb[3] = nbytes;
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buf));
        if (ggml_backend_tensor_alloc(buf, &t, base + offset) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Vulkan VRAM tier cannot bind upload tensor");
        }
        ggml_backend_tensor_set(&t, src, 0, nbytes);
    }

    static void read_buffer(ggml_backend_buffer_t buf, size_t offset, void * dst, size_t nbytes) {
        if (nbytes == 0) { return; }
        ggml_tensor t = {};
        t.type = GGML_TYPE_I8;
        t.ne[0] = int64_t(nbytes); t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0] = 1; t.nb[1] = nbytes; t.nb[2] = nbytes; t.nb[3] = nbytes;
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buf));
        if (ggml_backend_tensor_alloc(buf, &t, base + offset) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Vulkan VRAM tier cannot bind readback tensor");
        }
        ggml_backend_tensor_get(&t, dst, 0, nbytes);
    }

    static void copy_buffer_d2d(ggml_backend_buffer_t dst_buf, size_t dst_offset,
                                ggml_backend_buffer_t src_buf, size_t src_offset, size_t nbytes) {
        if (nbytes == 0) { return; }
        ggml_tensor src_t = {}, dst_t = {};
        src_t.type = dst_t.type = GGML_TYPE_I8;
        src_t.ne[0] = dst_t.ne[0] = int64_t(nbytes);
        src_t.ne[1] = dst_t.ne[1] = 1;
        src_t.ne[2] = dst_t.ne[2] = 1;
        src_t.ne[3] = dst_t.ne[3] = 1;
        src_t.nb[0] = dst_t.nb[0] = 1;
        src_t.nb[1] = dst_t.nb[1] = nbytes;
        src_t.nb[2] = dst_t.nb[2] = nbytes;
        src_t.nb[3] = dst_t.nb[3] = nbytes;
        char * src_base = static_cast<char *>(ggml_backend_buffer_get_base(src_buf));
        char * dst_base = static_cast<char *>(ggml_backend_buffer_get_base(dst_buf));
        if (ggml_backend_tensor_alloc(src_buf, &src_t, src_base + src_offset) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(dst_buf, &dst_t, dst_base + dst_offset) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Vulkan VRAM tier cannot bind compaction tensors");
        }
        ggml_backend_tensor_copy(&src_t, &dst_t);
    }

    static void upload_roles(const slot_location & loc, const expert_format & fmt, const void * const data[3]) {
        for (int r = 0; r < 3; ++r) {
            write_buffer(loc.buffer, loc.offset + fmt.role_offset[r], data[r], fmt.payload[r]);
        }
    }

    static size_t moved_bytes(const expert_format & fmt) {
        return fmt.payload[0] + fmt.payload[1] + fmt.payload[2];
    }

    const expert_format & now() const { return formats.at(cur); }

    const expert_format * format_of(int32_t layer) const {
        if (layer < 0 || size_t(layer) >= layer_format.size()) { return nullptr; }
        const int k = layer_format[size_t(layer)];
        return k >= 0 && size_t(k) < formats.size() ? &formats[size_t(k)] : nullptr;
    }

    const expert_format & largest_format() const {
        return *std::max_element(formats.begin(), formats.end(),
            [](const expert_format & a, const expert_format & b) { return a.bytes < b.bytes; });
    }

    void check_roles(size_t k, const ssd_vram_source * role, const char * refused) const {
        const expert_format & x = formats.at(k);
        for (int r = 0; r < 3; ++r) {
            if (role[r].bytes != x.payload[r]) { throw std::runtime_error(refused); }
        }
    }

    bool is_homed(int layer) const {
        return std::binary_search(homed_layers.begin(), homed_layers.end(), int32_t(layer));
    }

    void rebuild_active_priority() {
        active_priority.clear();
        active_priority.reserve(priority.size());
        for (int id : priority) {
            if (!is_homed(id)) { active_priority.push_back(id); }
        }
        pool_classes = (active_priority.empty() || n_experts <= 0)
            ? std::vector<uint8_t>{}
            : vram_slot_table::sequence(layer_class, active_priority, active_priority.size() * size_t(n_experts));
    }

    void save_table_heat() {
        saved_heat.clear();
        saved_heat_step = 0;
        if (!table || !table->count_decay || table->step == 0) { return; }
        saved_heat_step = table->step;
        saved_heat.resize(table->layers.size());
        for (int id : table->pool_layers) {
            if (id >= 0 && size_t(id) < table->layers.size()) {
                saved_heat[size_t(id)].counts = std::move(table->layers[size_t(id)].counts);
                saved_heat[size_t(id)].observed = table->layers[size_t(id)].observed;
            }
        }
    }

    bool has_storage() const { return !blocks.empty(); }

    size_t slot_bytes(size_t slot) const {
        if (class_bytes.empty()) { return stride; }
        if (table && slot < table->slots.size()) { return class_bytes[table->slot_class(slot)]; }
        if (slot < pool_classes.size()) { return class_bytes[pool_classes[slot]]; }
        return stride;
    }

    uint64_t span_bytes(size_t first, size_t n) const {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i) { total += slot_bytes(first + i); }
        return total;
    }

    size_t slots_within(size_t first, uint64_t bytes, size_t most, bool global = true) const {
        if (class_bytes.size() <= 1) { return stride ? std::min(most, size_t(bytes / stride)) : 0; }
        if (global) {
            size_t n = 0; uint64_t used = 0;
            while (n < most && first + n < pool_classes.size()) {
                const size_t b = slot_bytes(first + n);
                if (used + b > bytes) { break; }
                used += b; ++n;
            }
            return n;
        }
        // Per-layer non-global pool fallback.
        if (active_priority.empty()) { return 0; }
        size_t lo = 0, hi = most;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            uint64_t used = 0;
            for (size_t i = 0; i < active_priority.size(); ++i) {
                const size_t per = mid / active_priority.size() + (i < mid % active_priority.size());
                used += uint64_t(per) * class_bytes[layer_class[size_t(active_priority[i])]];
            }
            if (used <= bytes) { lo = mid; } else { hi = mid - 1; }
        }
        return lo;
    }

    void report(const char * reason) {
        ssd_vram_host_costs c = {};
        {
            std::lock_guard<std::mutex> lock(mutex);
            costs2(c);
        }
        GGML_LOG_INFO("[ssd_vk_vram] reason=%s device=%d rebar=%d slots=%zu blocks=%zu capacity_bytes=%llu "
            "hits=%llu cpu_requests=%llu uploads=%llu upload_bytes=%llu upload_us=%.0f compute_us=%.0f "
            "evictions=%llu admitted=%llu compaction_moves=%llu resident_call_us=%.1f resident_expert_us=%.1f "
            "prefill_layers=%llu prefill_batches=%llu prefill_x_up_ms=%.1f prefill_fill_ms=%.1f "
            "prefill_comp_ms=%.1f prefill_d2h_ms=%.1f prefill_cpu_add_ms=%.1f prefill_out_add_ms=%.1f\n",
            reason, device, int(is_rebar), slot_locations.size(), blocks.size(),
            (unsigned long long) capacity_bytes, (unsigned long long) gpu_hits,
            (unsigned long long) cpu_requests, (unsigned long long) uploads,
            (unsigned long long) upload_bytes, upload_us, compute_us,
            (unsigned long long) (table ? table->evictions : 0),
            (unsigned long long) (table ? table->admitted : 0),
            (unsigned long long) compaction_moves,
            c.resident_call_us, c.resident_expert_us,
            (unsigned long long) prefill_layers_total, (unsigned long long) prefill_batches_total,
            prefill_x_up_us_total / 1e3, prefill_fill_us_total / 1e3, prefill_comp_us_total / 1e3,
            prefill_d2h_us_total / 1e3, prefill_cpu_add_us_total / 1e3, prefill_out_add_us_total / 1e3);
    }

    // ---- Layout declaration & op support check ----

    bool format_supported(const expert_format & fmt) const {
        const auto whole = [&](int t, int cols) {
            return t >= 0 && t < int(GGML_TYPE_COUNT) &&
                   ggml_blck_size(ggml_type(t)) > 0 && cols % ggml_blck_size(ggml_type(t)) == 0;
        };
        if (!whole(fmt.type[0], latent) || !whole(fmt.type[1], latent) || !whole(fmt.type[2], hidden)) {
            return false;
        }
        ggml_init_params params{ ggml_tensor_overhead() * 32, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { return false; }
        struct guard { ggml_context * c; ~guard() { ggml_free(c); } } owner{ ctx };
        bool ok = true;
        for (int64_t nrows : { int64_t(1), int64_t(2) }) {
            ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, nrows);
            ggml_tensor * up   = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[0]), latent, hidden);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[1]), latent, hidden);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[2]), hidden, latent);
            ggml_tensor * u    = ggml_mul_mat(ctx, up, x);
            ggml_tensor * g    = ggml_mul_mat(ctx, gate, x);
            ggml_tensor * d    = ggml_mul_mat(ctx, down, u);
            ggml_tensor * ops[] = {
                u, g, d,
                ggml_mul(ctx, u, u), ggml_silu(ctx, u), ggml_clamp(ctx, u, -1.0f, 1.0f),
                ggml_scale(ctx, u, 2.0f), ggml_tanh(ctx, u), ggml_sigmoid(ctx, u)
            };
            for (ggml_tensor * op : ops) {
                ok = ok && ggml_backend_dev_supports_op(dev, op);
            }
        }
        return ok;
    }

    void probe_prefill_gpu_ops() {
        gpu_prefill_gather_ok = false;
        gpu_prefill_post_ok = false;
        if (!dev) { return; }
        ggml_init_params params{ ggml_tensor_overhead() * 24, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { return; }
        struct guard { ggml_context * c; ~guard() { ggml_free(c); } } owner{ ctx };
        ggml_tensor * x_all  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 4);
        ggml_tensor * idx    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
        ggml_tensor * gather = ggml_get_rows(ctx, x_all, idx);
        gpu_prefill_gather_ok = ggml_backend_dev_supports_op(dev, gather);

        ggml_tensor * out    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 2);
        ggml_tensor * norm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 1);
        ggml_tensor * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
        ggml_tensor * m1     = ggml_mul_inplace(ctx, out, norm_w);
        ggml_tensor * rms    = ggml_rms_norm_inplace(ctx, m1, 1e-5f);
        ggml_tensor * m2     = ggml_mul_inplace(ctx, rms, w);
        gpu_prefill_post_ok  = ggml_backend_dev_supports_op(dev, m1) &&
                               ggml_backend_dev_supports_op(dev, rms) &&
                               ggml_backend_dev_supports_op(dev, m2);
    }

    void declare(const ssd_expert_layout & L) {
        if (!formats.empty()) { throw std::runtime_error("Vulkan VRAM expert layout declared twice"); }
        if (L.latent <= 0 || L.hidden <= 0 || L.latent > 16384 || L.hidden > 16384 ||
                L.experts <= 0 || L.experts > 65536) {
            throw std::runtime_error("invalid Vulkan VRAM expert layout geometry");
        }
        ensure_device();
        latent = L.latent;
        hidden = L.hidden;
        n_experts = L.experts;
        probe_prefill_gpu_ops();

        std::vector<expert_format> found;
        found.reserve(size_t(L.n_formats));
        for (int k = 0; k < L.n_formats; ++k) {
            expert_format x;
            for (int r = 0; r < 3; ++r) {
                const ssd_expert_role & role = L.formats[k].role[r];
                if (role.type < 0 || role.type >= int(GGML_TYPE_COUNT) || !role.bytes) {
                    throw std::runtime_error("invalid Vulkan VRAM expert format");
                }
                x.type[r] = role.type;
                x.payload[r] = size_t(role.bytes);
                x.role_bytes[r] = align_up(x.payload[r], role_align);
            }
            x.role_offset[0] = 0;
            x.role_offset[1] = x.role_bytes[0];
            x.role_offset[2] = x.role_bytes[0] + x.role_bytes[1];
            x.bytes = x.role_bytes[0] + x.role_bytes[1] + x.role_bytes[2];
            x.usable = format_supported(x);
            if (!x.usable) {
                throw std::runtime_error("Vulkan device does not support expert format " +
                    ssd::store::format_name(L.formats[k]));
            }
            found.push_back(std::move(x));
        }

        std::vector<int> map(SSD_VRAM_MAX_LAYERS, -1), order;
        order.reserve(size_t(L.n_layers));
        for (int i = 0; i < L.n_layers; ++i) {
            const int layer = L.layers[i].id, k = L.layers[i].format;
            if (layer < 0 || layer >= SSD_VRAM_MAX_LAYERS || map[size_t(layer)] >= 0 ||
                    k < 0 || k >= L.n_formats) {
                throw std::runtime_error("invalid Vulkan VRAM expert layout layer list");
            }
            map[size_t(layer)] = k;
            order.push_back(layer);
        }
        formats = std::move(found);
        layer_format = std::move(map);
        priority = std::move(order);
        stride = largest_format().bytes;

        class_bytes.clear();
        for (const auto & x : formats) { class_bytes.push_back(x.bytes); }
        std::sort(class_bytes.begin(), class_bytes.end());
        class_bytes.erase(std::unique(class_bytes.begin(), class_bytes.end()), class_bytes.end());
        if (class_bytes.size() > UINT8_MAX) {
            throw std::runtime_error("Vulkan VRAM expert layout has too many expert sizes");
        }
        layer_class.assign(SSD_VRAM_MAX_LAYERS, 0);
        for (int layer : priority) {
            const size_t b = formats[size_t(layer_format[size_t(layer)])].bytes;
            layer_class[size_t(layer)] = uint8_t(
                std::lower_bound(class_bytes.begin(), class_bytes.end(), b) - class_bytes.begin());
        }
        rebuild_active_priority();
    }

    void select(int32_t layer) {
        const expert_format * x = format_of(layer);
        if (!x) {
            throw std::runtime_error("Vulkan VRAM layer " + std::to_string(layer) + " is not in the layout");
        }
        cur = size_t(x - formats.data());
    }

    // ---- OOM reclaimer & elastic block lifecycle ----

    static int oom_reclaim_thunk(void * userdata, size_t requested, size_t * freed) {
        return static_cast<vk_tier *>(userdata)->reclaim_one(requested, freed);
    }

    void register_oom_reclaimer() {
        if (!elastic_active || reclaimer_registered) { return; }
        if (!vk_oom_reclaimer_register(device, oom_reclaim_thunk, this)) {
            throw std::runtime_error("Vulkan OOM reclaimer registry is unavailable or busy");
        }
        reclaimer_registered = true;
    }

    void unregister_oom_reclaimer() {
        if (!reclaimer_registered) { return; }
        (void) vk_oom_reclaimer_unregister(device, oom_reclaim_thunk, this);
        reclaimer_registered = false;
    }

    void disarm_reclaimer() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        reclaimer_armed = false;
    }

    // Requires lifecycle_mutex.
    bool busy() {
        std::lock_guard<std::mutex> lock(mutex);
        return (table && (table->in_flight || table->lease_generation)) ||
               !done || decode_queued || prefill_queued || prefill_launched ||
               !upload_jobs.empty() || !seed_jobs.empty() || seed_running;
    }

    // Requires lifecycle_mutex.
    bool deferred_settled() {
        if (!deferred_upload) { return true; }
        std::lock_guard<std::mutex> lock(mutex);
        return std::all_of(deferred.begin(), deferred.end(),
            [](const deferred_job & d) { return d.completed; });
    }

    // Requires lifecycle_mutex.
    bool deferred_empty() {
        if (!deferred_upload) { return true; }
        std::lock_guard<std::mutex> lock(mutex);
        return deferred.empty();
    }

    // Requires lifecycle_mutex.
    bool quiescent() { return !busy() && deferred_settled(); }

    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return done && !decode_queued && !prefill_queued && upload_jobs.empty(); });
    }

    void drain_deferred() {
        if (!deferred_upload) { return; }
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] {
            return std::all_of(deferred.begin(), deferred.end(),
                [](const deferred_job & d) { return d.completed; });
        });
    }

    void drain_seeds() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return seed_jobs.empty() && !seed_running; });
    }

    // Requires lifecycle_mutex.
    void cancel_seeds(size_t first = 0) {
        if (seeds.empty()) { return; }
        drain_seeds();
        const auto end = std::remove_if(seeds.begin(), seeds.end(), [&](const pending_seed & s) {
            if (size_t(s.slot) < first) { return false; }
            if (table) { table->cancel_cold_prefill(size_t(s.slot), s.key); }
            ++seeds_cancelled;
            return true;
        });
        seeds.erase(end, seeds.end());
    }

    // Requires lifecycle_mutex.
    void publish_seeds() {
        if (seeds.empty()) { return; }
        const auto start = clock_type::now();
        drain_seeds();
        seed_wait_us += micros(start);
        size_t published = 0, cancelled = 0;
        for (const auto & s : seeds) {
            if (s.roles == 7) { table->publish_cold_prefill(size_t(s.slot), s.key); ++published; }
            else { table->cancel_cold_prefill(size_t(s.slot), s.key); ++cancelled; }
        }
        seeds_published += published;
        seeds_cancelled += cancelled;
        GGML_LOG_INFO("[ssd_vram_seed] event=publish layers=%zu seeded=%zu cancelled=%zu slots=%zu "
            "copies=%llu bytes=%llu wait_us=%.0f\n",
            seed_planned.size(), published, cancelled, table ? table->slots.size() : size_t(0),
            (unsigned long long) seed_copies, (unsigned long long) seed_bytes, seed_wait_us);
        seeds.clear();
    }

    // Requires lifecycle_mutex.
    size_t compact_into(size_t keep) {
        if (!table || !keep) { return 0; }
        const auto moves = table->compaction(keep);
        if (moves.empty()) { return 0; }
        for (const auto & m : moves) {
            const slot_location & src = slot_locations.at(m.first);
            const slot_location & dst = slot_locations.at(m.second);
            copy_buffer_d2d(dst.buffer, dst.offset, src.buffer, src.offset, slot_bytes(m.first));
            table->move_entry(m.first, m.second);
        }
        compaction_moves += moves.size();
        return moves.size();
    }

    // Requires lifecycle_mutex.
    bool allocate_block(size_t count, const char * reason) {
        if (!count || slot_locations.size() + count > max_slots) { return false; }
        const size_t first = slot_locations.size();
        // Cap block size to buft_max_size while ensuring at least 1 slot fits.
        size_t fit = 0;
        uint64_t bytes = 0;
        while (fit < count) {
            const size_t b = slot_bytes(first + fit);
            if (fit > 0 && bytes + b > buft_max_size) { break; }
            bytes += b;
            ++fit;
        }
        if (!fit || !bytes) { return false; }
        vk_oom_reclaimer_suppress suppress;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(dev_buft, size_t(bytes));
        if (!buf) {
            GGML_LOG_INFO("[ssd_vram_elastic] event=grow status=oom reason=%s slots=%zu bytes=%llu\n",
                reason, fit, (unsigned long long) bytes);
            return false;
        }
        blocks.push_back({ buf, first, fit, size_t(bytes) });
        for (size_t i = 0, at = 0; i < fit; ++i) {
            slot_locations.push_back({ buf, at });
            at += slot_bytes(first + i);
        }
        capacity_bytes += bytes;
        if (table && elastic_active && table->slots.size() < slot_locations.size()) {
            table->resize_global(slot_locations.size());
        }
        return true;
    }

    size_t blocks_for_shortfall(size_t shortfall, size_t max_blocks) const {
        const size_t limit = std::min(max_blocks, blocks.size());
        if (limit == 0) { return 0; }
        size_t count = 0, sum = 0;
        while (count < limit) {
            const size_t b = blocks[blocks.size() - 1 - count].bytes;
            sum = b > SIZE_MAX - sum ? SIZE_MAX : sum + b;
            ++count;
            if (sum >= shortfall) { break; }
        }
        return count;
    }

    // Requires lifecycle_mutex.
    bool free_last_blocks(size_t n_blocks, const char * reason, bool reactive) {
        n_blocks = std::min(n_blocks, blocks.size());
        if (!n_blocks) { return false; }
        const size_t keep_slot = blocks[blocks.size() - n_blocks].first_slot;
        cancel_seeds(keep_slot);
        const size_t moved = std::strcmp(reason, "release") ? compact_into(keep_slot) : 0;
        size_t freed_slots = 0, freed_bytes = 0;
        bool touched_base = false;
        for (size_t i = 0; i < n_blocks; ++i) {
            const auto block = blocks.back();
            ggml_backend_buffer_free(block.buffer);
            blocks.pop_back();
            capacity_bytes -= block.bytes;
            freed_slots += block.slot_count;
            freed_bytes += block.bytes;
            if (block.first_slot < base_slots) { touched_base = true; }
            if (reactive) {
                ++reactive_blocks;
                if (block.first_slot < base_slots) { ++base_blocks_reclaimed; }
            } else if (!std::strcmp(reason, "prefill")) {
                ++proactive_blocks;
            }
        }
        if (table && elastic_active) { table->resize_global(keep_slot); }
        slot_locations.resize(keep_slot);
        GGML_LOG_INFO("[ssd_vram_elastic] event=shrink status=pass reason=%s generation=%llu class=%s "
            "freed_slots=%zu freed_bytes=%zu moved=%zu slots=%zu blocks=%zu freed_blocks=%zu\n",
            reason, (unsigned long long) phase_generation,
            touched_base ? "base" : "elastic",
            freed_slots, freed_bytes, moved, slot_locations.size(), blocks.size(), n_blocks);
        return true;
    }

    // Requires lifecycle_mutex.
    bool free_last_block(const char * reason, bool reactive) {
        return free_last_blocks(1, reason, reactive);
    }

    // Requires lifecycle_mutex and !busy().
    bool reclaim_last_blocks(size_t n_blocks, const char * reason, bool reactive) {
        n_blocks = std::min(n_blocks, blocks.size());
        if (!n_blocks) { return false; }
        if (deferred_upload) {
            drain_deferred();
            const size_t keep_slot = blocks[blocks.size() - n_blocks].first_slot;
            std::lock_guard<std::mutex> lock(mutex);
            for (auto & d : deferred) {
                if (d.aborted || size_t(d.slot) < keep_slot) { continue; }
                if (table) { table->cancel_upload(size_t(d.slot), d.key); }
                d.aborted = true;
                ++deferred_aborted;
            }
        }
        return free_last_blocks(n_blocks, reason, reactive);
    }

    // Requires lifecycle_mutex and !busy().
    bool reclaim_last_block(const char * reason, bool reactive) {
        return reclaim_last_blocks(1, reason, reactive);
    }

    // Requires lifecycle_mutex, quiescent(), and deferred_empty().
    void release_table_locked() {
        reclaimer_armed = false;
        cancel_seeds();
        seed_planned.clear();
        seed_plan_generation = UINT64_MAX;
        save_table_heat();
        if (table) { table->abort(); }
        if (!blocks.empty()) { free_last_blocks(blocks.size(), "release", false); }
        table.reset();
        elastic_active = false;
        decode_growth_done = false;
        base_slots = max_slots = 0;
        slot_locations.clear();
        capacity_bytes = 0;
        growth_deferred = settled = false;
        settle_free = SIZE_MAX;
        adopt_next_decode = false;
        init_deferred = false;
        rebuild_active_priority();
        homed_dirty = false;
    }

    void set_homed_layers(const int32_t * layers, int count) {
        if (count < 0 || (count > 0 && !layers)) { return; }
        std::vector<int32_t> next;
        if (count > 0) {
            next.reserve(size_t(count));
            for (int i = 0; i < count; ++i) {
                if (layers[i] >= 0 && layers[i] < SSD_VRAM_MAX_LAYERS) { next.push_back(layers[i]); }
            }
            std::sort(next.begin(), next.end());
            next.erase(std::unique(next.begin(), next.end()), next.end());
        }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (next == homed_layers) { return; }
        homed_layers = std::move(next);
        init_deferred = false;
        if (!table && !has_storage()) {
            rebuild_active_priority();
            homed_dirty = false;
            return;
        }
        if (!quiescent() || !deferred_empty()) {
            homed_dirty = true;
            return;
        }
        release_table_locked();
    }

    int reclaim_one(size_t requested, size_t * freed) {
        if (!freed) { return -1; }
        *freed = 0;
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (!elastic_active || poisoned) { return poisoned ? -1 : 0; }
        if (!reclaimer_armed) {
            if (blocks.size() > 1) { owed = true; }
            return 0;
        }
        if (busy()) {
            if (blocks.size() > 1) { owed = true; }
            return 0;
        }
        ++phase_reclaim_requests;
        size_t n_blocks = 1;
        if (requested > 0 && blocks.size() > 1) {
            size_t free_bytes = 0, total = 0;
            mem_info(&free_bytes, &total);
            if (total > 0) {
                const size_t reserve = watermark ? (watermark_low_mib << 20) : 0;
                constexpr size_t vk_page_bytes = size_t(2) << 20;
                const size_t req_aligned = requested > (SIZE_MAX - (vk_page_bytes - 1))
                    ? SIZE_MAX
                    : align_up(requested, vk_page_bytes);
                const size_t need = req_aligned > SIZE_MAX - reserve ? SIZE_MAX : req_aligned + reserve;
                const size_t shortfall = need > free_bytes ? need - free_bytes : 0;
                n_blocks = blocks_for_shortfall(shortfall, blocks.size());
            }
        }
        const uint64_t before = capacity_bytes;
        if (!reclaim_last_blocks(n_blocks, "oom", true)) { return 0; }
        *freed = size_t(before - capacity_bytes);
        GGML_LOG_INFO("[ssd_vram_elastic] event=reactive_reclaim status=pass generation=%llu "
            "request_bytes=%zu freed_bytes=%zu below_base=%d\n",
            (unsigned long long) phase_generation, requested, *freed,
            slot_locations.size() < base_slots ? 1 : 0);
        return 1;
    }

    size_t initial_slots(size_t free_bytes, size_t logical_max, bool global) const {
        if (budget == automatic_budget && elastic_requested && global && keep_across_requests) {
            const size_t low = watermark_low_mib << 20;
            const size_t above = free_bytes > low ? slots_within(0, free_bytes - low, block_slots, global) : 0;
            return std::min(logical_max, std::max<size_t>(1, above));
        }
        const uint64_t usable = free_bytes > safety_bytes ? std::min<uint64_t>(budget, free_bytes - safety_bytes) : 0;
        return slots_within(0, usable, logical_max, global);
    }

    void configure_elastic(bool global, size_t logical_max) {
        elastic_active = elastic_requested && global && keep_across_requests;
        max_slots = logical_max;
        if (elastic_max_slots) { max_slots = std::min(max_slots, std::max(base_slots, elastic_max_slots)); }
        // Keep Vulkan allocation count well below maxMemoryAllocationCount (4096) even on large VRAM GPUs.
        block_slots = std::max<size_t>(default_block_slots, (max_slots + 511) / 512);
        if (stride > 0 && buft_max_size >= stride) {
            block_slots = std::min(block_slots, std::max<size_t>(1, buft_max_size / stride));
        } else {
            block_slots = 1;
        }
        if (!elastic_active) { return; }
        blocks.reserve((max_slots + block_slots - 1) / block_slots + 1);
        slot_locations.reserve(max_slots);
        table->reserve_global(max_slots);
    }

    // Requires lifecycle_mutex (or single-threaded init).
    bool allocate_base(bool allow_defer = false) {
        while (slot_locations.size() < base_slots) {
            const size_t count = std::min(block_slots, base_slots - slot_locations.size());
            if (allocate_block(count, "base")) { continue; }
            if (blocks.empty() || !elastic_active) {
                if (allow_defer && elastic_active && blocks.empty()) {
                    return false;
                }
                throw std::runtime_error("Vulkan VRAM base allocation failed");
            }
            GGML_LOG_INFO("[ssd_vram_elastic] event=base_short planned_slots=%zu slots=%zu blocks=%zu\n",
                base_slots, slot_locations.size(), blocks.size());
            base_slots = slot_locations.size();
            if (table && elastic_active) { table->resize_global(base_slots); }
            break;
        }
        if (elastic_active) { register_oom_reclaimer(); }
        return true;
    }

    void prepare_prefill_reclaim() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (!elastic_active) { return; }
        if (poisoned) { throw std::runtime_error("elastic Vulkan VRAM tier is poisoned"); }
        if (!quiescent()) { throw std::runtime_error("elastic Vulkan VRAM prefill transition is not quiescent"); }
        ++phase_generation;
        reclaimer_armed = false;
        size_t total = 0;
        mem_info(&phase_free_before, &total);
        phase_slots_before = slot_locations.size();
        phase_reactive_start = reactive_blocks;
        phase_base_reclaimed_start = base_blocks_reclaimed;
        phase_reclaim_requests = 0;
        if (!elastic_demand_reclaim && slot_locations.size() > base_slots) {
            size_t n = 0;
            while (n < blocks.size() &&
                    blocks[blocks.size() - 1 - n].first_slot + blocks[blocks.size() - 1 - n].slot_count > base_slots) {
                ++n;
            }
            if (n > 0) { free_last_blocks(n, "prefill", false); }
        }
        decode_growth_done = false;
        reclaimer_armed = true;
        const uint64_t safety = uint64_t(elastic_safety_blocks) * uint64_t(block_slots) * uint64_t(stride) +
                                (uint64_t(elastic_safety_mib) << 20);
        GGML_LOG_INFO("[ssd_vram_elastic] event=prefill_armed generation=%llu policy=%s free_before=%zu "
            "safety_bytes=%llu slots_before=%zu slots_after=%zu blocks=%zu base_slots=%zu\n",
            (unsigned long long) phase_generation, elastic_demand_reclaim ? "demand" : "base",
            phase_free_before, (unsigned long long) safety, phase_slots_before,
            slot_locations.size(), blocks.size(), base_slots);
    }

    // Requires lifecycle_mutex.
    void grow_decode_locked(clock_type::time_point start = clock_type::now()) {
        if (!elastic_active || poisoned || !table) { return; }
        if (busy() || !deferred_settled()) {
            throw std::runtime_error("elastic Vulkan VRAM decode grow is not quiescent");
        }
        growth_deferred = false;
        size_t free_bytes = 0, total = 0;
        mem_info(&free_bytes, &total);
        const uint64_t safety = uint64_t(elastic_safety_blocks) * uint64_t(block_slots) * uint64_t(stride) +
                                (uint64_t(elastic_safety_mib) << 20);
        const size_t before = slot_locations.size();
        // Respect explicit byte budget if non-automatic.
        uint64_t budget_left = UINT64_MAX;
        if (budget != automatic_budget) {
            budget_left = budget > capacity_bytes ? budget - capacity_bytes : 0;
        }
        const uint64_t room = free_bytes > safety ? std::min<uint64_t>(free_bytes - safety, budget_left) : 0;
        const size_t available = room > 0 ? slots_within(before, room, max_slots - std::min(max_slots, before)) : 0;
        const size_t target = std::min(max_slots, before + available);
        while (slot_locations.size() < target) {
            const size_t count = std::min(block_slots, target - slot_locations.size());
            size_t now_free = 0, now_total = 0;
            mem_info(&now_free, &now_total);
            const uint64_t need = span_bytes(slot_locations.size(), count);
            if (now_free < safety + need) { break; }
            if (budget != automatic_budget && capacity_bytes + need > budget) { break; }
            if (!allocate_block(count, "decode")) { break; }
        }
        owed = owed_hold = false;
        ++grow_events;
        decode_growth_done = true;
        GGML_LOG_INFO("[ssd_vram_elastic] event=decode_grow generation=%llu status=pass epoch=%llu token=%llu "
            "us=%.0f before_slots=%zu target_slots=%zu after_slots=%zu added_slots=%lld blocks=%zu "
            "free_before=%zu safety_mib=%zu\n",
            (unsigned long long) phase_generation, (unsigned long long) epoch, (unsigned long long) token,
            micros(start), before, target, slot_locations.size(),
            (long long) slot_locations.size() - (long long) before,
            blocks.size(), free_bytes, elastic_safety_mib);
    }

    void watermark_tick() {
        if (!watermark || !elastic_active || poisoned || !table || !decode_growth_done) { return; }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        ++watermark_ticks;
        if (!quiescent()) { ++watermark_busy; return; }
        size_t free_bytes = 0, total = 0;
        mem_info(&free_bytes, &total);
        watermark_free_min = std::min(watermark_free_min, free_bytes);
        if (owed) {
            owed = false; owed_hold = true;
            if (blocks.size() > 1 && free_last_block("owed", true)) { ++watermark_shrinks; }
            return;
        }
        const size_t low = watermark_low_mib << 20;
        const size_t high = watermark_high_mib << 20;
        const size_t safety = size_t(elastic_safety_blocks) * block_slots * stride + (elastic_safety_mib << 20);
        if (free_bytes < low) {
            if (blocks.size() > 1 && free_last_block("watermark", false)) {
                ++watermark_shrinks;
                GGML_LOG_INFO("[ssd_vram_elastic] event=watermark_shrink token=%llu free_before=%zu "
                    "low_bytes=%zu slots=%zu shrinks=%llu\n",
                    (unsigned long long) token, free_bytes, low, slot_locations.size(),
                    (unsigned long long) watermark_shrinks);
            }
            return;
        }
        if (owed_hold || free_bytes <= high || free_bytes <= safety || slot_locations.size() >= max_slots) {
            return;
        }
        uint64_t budget_left = UINT64_MAX;
        if (budget != automatic_budget) {
            budget_left = budget > capacity_bytes ? budget - capacity_bytes : 0;
        }
        const uint64_t room = std::min<uint64_t>(free_bytes - safety, budget_left);
        const size_t before = slot_locations.size();
        const size_t target = std::min(max_slots,
            before + slots_within(before, room, max_slots - std::min(max_slots, before)));
        while (slot_locations.size() < target) {
            const size_t count = std::min(block_slots, target - slot_locations.size());
            size_t now_free = 0, now_total = 0;
            mem_info(&now_free, &now_total);
            const uint64_t need = span_bytes(slot_locations.size(), count);
            if (now_free < std::max(high, safety) + need) { break; }
            if (budget != automatic_budget && capacity_bytes + need > budget) { break; }
            if (!allocate_block(count, "watermark")) { break; }
        }
        if (slot_locations.size() > before) {
            ++watermark_grows;
            GGML_LOG_INFO("[ssd_vram_elastic] event=watermark_grow token=%llu free_before=%zu "
                "high_bytes=%zu added_slots=%zu slots=%zu grows=%llu\n",
                (unsigned long long) token, free_bytes, high, slot_locations.size() - before,
                slot_locations.size(), (unsigned long long) watermark_grows);
        }
    }

    void observe_settle() {
        size_t free_bytes = 0, total = 0;
        mem_info(&free_bytes, &total);
        // Allow up to 4 MiB jitter from VK_EXT_memory_budget reporting.
        if (settle_free != SIZE_MAX) {
            const size_t diff = free_bytes > settle_free ? free_bytes - settle_free : settle_free - free_bytes;
            if (diff <= (size_t(4) << 20)) { settled = true; }
        }
        settle_free = free_bytes;
    }

    // ---- Decode & Prefill Workspace Buffers ----

    void free_decode_buffers() {
        if (decode_in_buf)         { ggml_backend_buffer_free(decode_in_buf);         decode_in_buf = nullptr;         decode_in_bytes = 0; }
        if (decode_work_buf)       { ggml_backend_buffer_free(decode_work_buf);       decode_work_buf = nullptr;       decode_work_bytes = 0; }
        if (decode_out_buf)        { ggml_backend_buffer_free(decode_out_buf);        decode_out_buf = nullptr;        decode_out_bytes = 0; }
        if (decode_pinned_in_buf)  { ggml_backend_buffer_free(decode_pinned_in_buf);  decode_pinned_in_buf = nullptr;  decode_pinned_in_bytes = 0; }
        if (decode_pinned_out_buf) { ggml_backend_buffer_free(decode_pinned_out_buf); decode_pinned_out_buf = nullptr; decode_pinned_out_bytes = 0; }
    }

    uint8_t * decode_in_host_ptr(size_t need) {
        if (decode_pinned_in_buf && decode_pinned_in_bytes >= need) {
            return static_cast<uint8_t *>(ggml_backend_buffer_get_base(decode_pinned_in_buf));
        }
        if (decode_host_in.size() < need) { decode_host_in.resize(need); }
        return decode_host_in.data();
    }

    uint8_t * decode_out_host_ptr(size_t need) {
        if (decode_pinned_out_buf && decode_pinned_out_bytes >= need) {
            return static_cast<uint8_t *>(ggml_backend_buffer_get_base(decode_pinned_out_buf));
        }
        if (decode_host_out.size() < need) { decode_host_out.resize(need); }
        return decode_host_out.data();
    }

    void ensure_decode_buffers(size_t routes, size_t n_groups) {
        const size_t row_bytes = align_up(size_t(latent) * sizeof(float), dev_alignment);
        const size_t in_need   = std::max<size_t>(dev_alignment, routes * row_bytes + n_groups * dev_alignment);
        const size_t work_need = std::max<size_t>(dev_alignment,
            routes * size_t(6) * size_t(hidden) * sizeof(float) + n_groups * tensors_per_expert * dev_alignment);
        const size_t out_need  = std::max<size_t>(dev_alignment, routes * row_bytes + n_groups * dev_alignment);
        if (decode_in_bytes >= in_need && decode_work_bytes >= work_need && decode_out_bytes >= out_need) {
            return;
        }
        free_decode_buffers();
        decode_in_buf   = ggml_backend_buft_alloc_buffer(dev_buft, in_need);
        decode_work_buf = ggml_backend_buft_alloc_buffer(dev_buft, work_need);
        decode_out_buf  = ggml_backend_buft_alloc_buffer(dev_buft, out_need);
        if (!decode_in_buf || !decode_work_buf || !decode_out_buf) {
            free_decode_buffers();
            throw std::runtime_error("Vulkan VRAM tier cannot allocate decode working buffers");
        }
        decode_in_bytes = in_need;
        decode_work_bytes = work_need;
        decode_out_bytes = out_need;

        // ggml_backend_vk_host_buffer_type() pins memory on Vulkan device 0; use it for
        // zero-copy async D2H readback (and async H2D when !is_rebar) when on device 0.
        if (device == 0) {
            if (ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev)) {
                if (ggml_backend_buffer_t pout = ggml_backend_buft_alloc_buffer(host_buft, out_need)) {
                    if (ggml_backend_buffer_get_base(pout)) {
                        decode_pinned_out_buf = pout;
                        decode_pinned_out_bytes = out_need;
                    } else {
                        ggml_backend_buffer_free(pout);
                    }
                }
                if (!is_rebar) {
                    if (ggml_backend_buffer_t pin = ggml_backend_buft_alloc_buffer(host_buft, in_need)) {
                        if (ggml_backend_buffer_get_base(pin)) {
                            decode_pinned_in_buf = pin;
                            decode_pinned_in_bytes = in_need;
                        } else {
                            ggml_backend_buffer_free(pin);
                        }
                    }
                }
            }
        }
    }

    void free_prefill_buffers() {
        if (prefill_in_buf)         { ggml_backend_buffer_free(prefill_in_buf);         prefill_in_buf = nullptr;         prefill_in_bytes = 0; }
        if (prefill_x_buf)          { ggml_backend_buffer_free(prefill_x_buf);          prefill_x_buf = nullptr;          prefill_x_bytes = 0; }
        if (prefill_acc_buf)        { ggml_backend_buffer_free(prefill_acc_buf);        prefill_acc_buf = nullptr;        prefill_acc_bytes = 0; }
        if (prefill_idx_buf)        { ggml_backend_buffer_free(prefill_idx_buf);        prefill_idx_buf = nullptr;        prefill_idx_bytes = 0; }
        if (prefill_w_buf)          { ggml_backend_buffer_free(prefill_w_buf);          prefill_w_buf = nullptr;          prefill_w_bytes = 0; }
        if (prefill_norm_buf)       { ggml_backend_buffer_free(prefill_norm_buf);       prefill_norm_buf = nullptr;       prefill_norm_bytes = 0; }
        if (prefill_work_buf)       { ggml_backend_buffer_free(prefill_work_buf);       prefill_work_buf = nullptr;       prefill_work_bytes = 0; }
        if (prefill_out_buf)        { ggml_backend_buffer_free(prefill_out_buf);        prefill_out_buf = nullptr;        prefill_out_bytes = 0; }
        if (prefill_pinned_buf)     { ggml_backend_buffer_free(prefill_pinned_buf);     prefill_pinned_buf = nullptr;     prefill_pinned_bytes = 0; }
        if (prefill_transient_buf)  { ggml_backend_buffer_free(prefill_transient_buf);  prefill_transient_buf = nullptr;  prefill_transient_bytes = 0; prefill_transient_slots = 0; prefill_transient_banks = 0; prefill_transient_bank_slots = 0; }
        prefill_reserved_rows = 0;
        prefill_x_rows = 0;
        prefill_acc_rows = 0;
    }

    float * prefill_acc_host_ptr(size_t need_bytes) {
        if (prefill_pinned_buf && prefill_pinned_bytes >= need_bytes) {
            return static_cast<float *>(ggml_backend_buffer_get_base(prefill_pinned_buf));
        }
        if (prefill_host_out.size() < need_bytes) { prefill_host_out.resize(need_bytes); }
        return reinterpret_cast<float *>(prefill_host_out.data());
    }

    void make_room_for_bytes(size_t need, const char * reason) {
        if (!elastic_active) { return; }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (!quiescent()) { return; }
        size_t free_bytes = 0, total = 0;
        mem_info(&free_bytes, &total);
        const size_t low = watermark_low_mib << 20;
        const size_t floor = need > SIZE_MAX - low ? SIZE_MAX : need + low;
        while (free_bytes < floor && blocks.size() > 1) {
            const size_t n = blocks_for_shortfall(floor - free_bytes, blocks.size() - 1);
            if (!free_last_blocks(n, reason, false)) { break; }
            mem_info(&free_bytes, &total);
        }
    }

    void reserve_prefill_buffers(int ntokens) {
        if (!backend_ready || formats.empty() || !stride) { return; }
        const int rows = std::clamp(ntokens, 1, prefill_max_chunk_rows);
        const int x_rows = std::clamp(ntokens, 1, prefill_x_max_rows);
        const int acc_rows = std::clamp(ntokens, 1, prefill_acc_max_rows);
        const bool need_cpu_in = !gpu_prefill_gather_ok || ntokens > prefill_x_max_rows;
        const bool x_ok = !gpu_prefill_gather_ok || !prefill_x_buf || prefill_x_rows >= x_rows;
        const bool acc_ok = !prefill_acc_buf || prefill_acc_rows >= acc_rows;
        const bool in_ok = prefill_in_buf != nullptr || (!need_cpu_in && prefill_x_buf != nullptr && ntokens <= prefill_x_rows);
        if (prefill_reserved_rows >= rows && x_ok && acc_ok && in_ok &&
                prefill_work_buf && prefill_out_buf && prefill_transient_buf) {
            return;
        }
        drain();
        const size_t row_bytes = align_up(size_t(latent) * sizeof(float), dev_alignment);
        const size_t max_experts = std::max<size_t>(prefill_resident_batch_experts, 8);
        const size_t in_need   = size_t(rows) * row_bytes + max_experts * dev_alignment;
        // Default scratch fits fused SWIGLU (get_rows + up_gate + act = 3*hidden + latent);
        // activations that need extra temporaries (SWIGLU_CLAMP, SITU, unfused) grow prefill_work_buf lazily.
        const size_t work_need = size_t(rows) * (size_t(3) * size_t(hidden) + size_t(latent)) * sizeof(float) +
                                 max_experts * tensors_per_expert * dev_alignment;
        const size_t out_need  = size_t(rows) * row_bytes + max_experts * dev_alignment;
        const size_t x_need    = align_up(size_t(x_rows) * size_t(latent) * sizeof(float), dev_alignment);
        const size_t acc_need  = align_up(size_t(acc_rows) * size_t(latent) * sizeof(float), dev_alignment);
        const size_t idx_need  = align_up(size_t(rows) * sizeof(int32_t) + max_experts * dev_alignment, dev_alignment);
        const size_t w_need    = align_up(size_t(rows) * sizeof(float) + max_experts * dev_alignment, dev_alignment);
        const size_t norm_need = align_up(size_t(latent) * sizeof(float), dev_alignment);
        const size_t max_tslots = buft_max_size / std::max<size_t>(1, stride);
        const size_t want_tslots = std::min<size_t>(8, max_tslots);
        const size_t t_need    = want_tslots * stride;
        const size_t total_need = (need_cpu_in ? in_need : 0) + work_need + out_need + x_need + acc_need +
                                  idx_need + w_need + norm_need + t_need;

        free_prefill_buffers();
        make_room_for_bytes(total_need, "prefill_engine");

        // Arm reclaimer around prefill buffer allocation so elastic blocks yield if needed.
        bool prev_armed = false;
        if (elastic_active) {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            prev_armed = reclaimer_armed;
            reclaimer_armed = true;
        }
        struct arm_guard {
            vk_tier * self; bool prev;
            ~arm_guard() {
                if (self->elastic_active) {
                    std::lock_guard<std::mutex> lock(self->lifecycle_mutex);
                    self->reclaimer_armed = prev;
                }
            }
        } guard{ this, prev_armed };

        prefill_work_buf = ggml_backend_buft_alloc_buffer(dev_buft, work_need);
        prefill_out_buf  = ggml_backend_buft_alloc_buffer(dev_buft, out_need);
        if (!prefill_work_buf || !prefill_out_buf) {
            free_prefill_buffers();
            throw std::runtime_error("Vulkan VRAM tier cannot allocate prefill working buffers");
        }
        prefill_work_bytes = work_need;
        prefill_out_bytes = out_need;
        prefill_reserved_rows = rows;

        // Best-effort index, route-weight, and post-norm metadata buffers (used by both GPU gather and GPU scatter-add).
        prefill_idx_buf = ggml_backend_buft_alloc_buffer(dev_buft, idx_need);
        if (prefill_idx_buf) { prefill_idx_bytes = idx_need; }
        prefill_w_buf = ggml_backend_buft_alloc_buffer(dev_buft, w_need);
        if (prefill_w_buf) { prefill_w_bytes = w_need; }
        prefill_norm_buf = ggml_backend_buft_alloc_buffer(dev_buft, norm_need);
        if (prefill_norm_buf) { prefill_norm_bytes = norm_need; }

        // Best-effort GPU input gather & device-resident FP32 accumulator (fall back cleanly to CPU path if unavailable).
        if (gpu_prefill_gather_ok && prefill_idx_buf && x_need <= buft_max_size) {
            prefill_x_buf = ggml_backend_buft_alloc_buffer(dev_buft, x_need);
            if (prefill_x_buf) {
                prefill_x_bytes = x_need;
                prefill_x_rows = x_rows;
            }
        }
        // Allocate CPU-gathered prefill_in_buf eagerly when GPU gather is unavailable or when
        // the reserved pass exceeds prefill_x_rows, so long prefills never attempt a lazy
        // allocation inside a live layer while VRAM is tight and the reclaimer is disarmed.
        if (!prefill_x_buf || ntokens > prefill_x_rows) {
            prefill_in_buf = ggml_backend_buft_alloc_buffer(dev_buft, in_need);
            if (!prefill_in_buf) {
                free_prefill_buffers();
                throw std::runtime_error("Vulkan VRAM tier cannot allocate prefill input buffer");
            }
            prefill_in_bytes = in_need;
        }
        if (prefill_idx_buf && prefill_w_buf && acc_need <= buft_max_size) {
            prefill_acc_buf = ggml_backend_buft_alloc_buffer(dev_buft, acc_need);
            if (prefill_acc_buf) {
                prefill_acc_bytes = acc_need;
                prefill_acc_rows = acc_rows;
            }
        }

        // Single shared pinned Vulkan host buffer on device 0 for layer X H2D (layer start) and
        // accumulator D2H (layer end); their lifetimes never overlap.
        const size_t pin_need = std::max(prefill_x_bytes, prefill_acc_bytes);
        if (device == 0 && pin_need > 0) {
            if (ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev)) {
                const size_t host_max = ggml_backend_buft_get_max_size(host_buft);
                if (pin_need <= host_max) {
                    if (ggml_backend_buffer_t pin = ggml_backend_buft_alloc_buffer(host_buft, pin_need)) {
                        if (ggml_backend_buffer_get_base(pin)) {
                            prefill_pinned_buf = pin;
                            prefill_pinned_bytes = pin_need;
                        } else {
                            ggml_backend_buffer_free(pin);
                        }
                    }
                }
            }
        }

        // Allocate double-buffered transient staging (2 banks x 4 slots = 8, fallback 2x2 or 2x1).
        for (size_t per_bank : { size_t(4), size_t(2), size_t(1) }) {
            const size_t try_slots = 2 * per_bank;
            if (try_slots > max_tslots) { continue; }
            prefill_transient_buf = ggml_backend_buft_alloc_buffer(dev_buft, try_slots * stride);
            if (prefill_transient_buf) {
                prefill_transient_banks = 2;
                prefill_transient_bank_slots = per_bank;
                prefill_transient_slots = try_slots;
                prefill_transient_bytes = try_slots * stride;
                break;
            }
        }
        GGML_LOG_INFO("[ssd_vram_prefill_engine] backend=vulkan reserved_rows=%d x_rows=%d acc_rows=%d work_bytes=%zu "
            "transient_banks=%zu transient_slots=%zu transient_bytes=%zu gpu_gather=%d gpu_acc=%d gpu_post=%d "
            "pinned_io=%d\n",
            prefill_reserved_rows, prefill_x_rows, prefill_acc_rows,
            prefill_in_bytes + prefill_work_bytes + prefill_out_bytes + prefill_x_bytes + prefill_acc_bytes +
                prefill_idx_bytes + prefill_w_bytes + prefill_norm_bytes,
            prefill_transient_banks, prefill_transient_slots, prefill_transient_bytes,
            int(prefill_x_buf != nullptr), int(prefill_acc_buf != nullptr), int(prefill_w_buf != nullptr),
            int(prefill_pinned_buf != nullptr));
    }

    // ---- Backend & Storage Initialization ----

    void probe_upload() {
        if (blocks.empty() || formats.empty()) { return; }
        const size_t first_bytes = slot_bytes(0);
        const auto it = std::find_if(formats.begin(), formats.end(),
            [&](const expert_format & x) { return x.bytes == first_bytes; });
        const expert_format & f = it != formats.end() ? *it : formats.front();
        std::vector<uint8_t> zeros(std::max({ f.payload[0], f.payload[1], f.payload[2] }), 0);
        const void * ptrs[3] = { zeros.data(), zeros.data(), zeros.data() };
        const auto start = clock_type::now();
        upload_roles(slot_locations[0], f, ptrs);
        const double us = micros(start);
        const double mb = double(moved_bytes(f)) / 1e6;
        std::lock_guard<std::mutex> lock(mutex);
        pageable_copies.add(mb, us);
    }

    void place_threads() {
        if (thread_cpus.empty()) { return; }
        if (worker.joinable()) {
            (void) ssd::platform::pin_thread(worker.native_handle(), thread_cpus);
        }
        if (upload_thread.joinable()) {
            (void) ssd::platform::pin_thread(upload_thread.native_handle(), thread_cpus);
        }
        if (seed_thread.joinable()) {
            (void) ssd::platform::pin_thread(seed_thread.native_handle(), thread_cpus);
        }
    }

    void initialize_format(int32_t layer, bool allocate_cache = true) {
        if (formats.empty()) { throw std::runtime_error("Vulkan VRAM tier used before declare"); }
        select(layer);
        if (!backend_ready) {
            ensure_device();
            backend = ggml_backend_dev_init(dev, nullptr);
            if (!backend) { throw std::runtime_error("Vulkan VRAM tier cannot open device backend"); }
            backend_ready = true;
            worker = std::thread([this] { worker_loop(); });
            upload_thread = std::thread([this] { upload_loop(); });
            seed_thread = std::thread([this] { seed_loop(); });
            place_threads();
        }
        if (table) { return; }
        if (prefill_transient_phase && prefill_wanted_rows > 0) {
            reserve_prefill_buffers(prefill_wanted_rows);
        }
        if (!allocate_cache || active_priority.empty()) { return; }
        const bool auto_elastic = budget == automatic_budget && elastic_requested &&
            configuration.global && keep_across_requests;
        if (auto_elastic && init_deferred) { return; }

        size_t free_bytes = 0, total = 0;
        mem_info(&free_bytes, &total);
        size_t active_stride = 0;
        for (int id : active_priority) {
            active_stride = std::max(active_stride, class_bytes[layer_class[size_t(id)]]);
        }
        if (free_bytes <= safety_bytes || std::min<uint64_t>(budget, free_bytes - safety_bytes) < active_stride) {
            if (auto_elastic) {
                init_deferred = true;
                ++init_deferred_events;
                GGML_LOG_INFO(
                    "[ssd_vram_elastic] event=init_deferred reason=insufficient_free "
                    "free_bytes=%zu safety_bytes=%llu active_stride=%zu fallback=cpu_ram\n",
                    free_bytes, (unsigned long long) safety_bytes, active_stride);
                return;
            }
            throw std::runtime_error("no Vulkan VRAM cache capacity after safety reserve: " +
                std::to_string(free_bytes >> 20) + " MiB free, " +
                std::to_string(safety_bytes >> 20) + " MiB kept free");
        }
        const size_t logical_max = active_priority.size() * size_t(n_experts);
        const bool global = configuration.global;
        // Pre-compute block_slots before initial_slots so automatic budget starts cleanly.
        block_slots = std::max<size_t>(default_block_slots, (logical_max + 511) / 512);
        if (stride > 0 && buft_max_size >= stride) {
            block_slots = std::min(block_slots, std::max<size_t>(1, buft_max_size / stride));
        } else {
            block_slots = 1;
        }
        const size_t count = initial_slots(free_bytes, logical_max, global);
        if (!count) { throw std::runtime_error("Vulkan VRAM budget fits zero expert slots"); }
        base_slots = count;
        table = std::make_unique<vram_slot_table>(count, active_priority, configuration.count_policy,
            configuration.min_count, global, configuration.half_life, 0, SSD_VRAM_MAX_LAYERS - 1, n_experts);
        table->set_classes(layer_class);
        table->ram_holds = ram_holds;
        table->ram_holds_arg = ram_holds_arg;
        if (saved_heat_step > 0 && table->count_decay) {
            table->step = saved_heat_step;
            for (int id : active_priority) {
                if (id >= 0 && size_t(id) < saved_heat.size() && size_t(id) < table->layers.size() &&
                        saved_heat[size_t(id)].counts.size() == size_t(n_experts)) {
                    table->layers[size_t(id)].counts = std::move(saved_heat[size_t(id)].counts);
                    table->layers[size_t(id)].observed = saved_heat[size_t(id)].observed;
                    table->layers[size_t(id)].score_step = 0;
                    table->layers[size_t(id)].score_factor = 1.0;
                }
            }
        }
        saved_heat.clear();
        saved_heat_step = 0;
        configure_elastic(global, logical_max);
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if (!allocate_base(auto_elastic)) {
                save_table_heat();
                table.reset();
                elastic_active = false;
                decode_growth_done = false;
                base_slots = max_slots = 0;
                slot_locations.clear();
                blocks.clear();
                capacity_bytes = 0;
                growth_deferred = false;
                init_deferred = true;
                ++init_deferred_events;
                GGML_LOG_INFO(
                    "[ssd_vram_elastic] event=init_deferred reason=base_alloc_oom "
                    "free_bytes=%zu safety_bytes=%llu active_stride=%zu fallback=cpu_ram\n",
                    free_bytes, (unsigned long long) safety_bytes, active_stride);
                return;
            }
        }
        init_deferred = false;
        probe_upload();
        arena_epoch = epoch;
        table->next_token();
        adopt_next_decode = !active;
        if (elastic_active && !growth_deferred) {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            grow_decode_locked();
        }
        report("allocated");
    }

    // ---- Activation & Graph Construction ----

    ggml_tensor * activate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up,
                           const ssd_vram_activation & act) const {
        switch (act.kind) {
            case SSD_VRAM_ACTIVATION_SWIGLU: {
                ggml_tensor * fused = ggml_swiglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(dev, fused)
                    ? fused
                    : ggml_mul(ctx, ggml_silu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_CLAMP: {
                const float limit = act.swiglu_limit;
                ggml_tensor * fused = ggml_swiglu_clamp(ctx, gate, up, limit);
                if (ggml_backend_dev_supports_op(dev, fused)) { return fused; }
                ggml_tensor * bounded = ggml_clamp(ctx, gate, -std::numeric_limits<float>::max(), limit);
                return ggml_mul(ctx, ggml_silu(ctx, bounded), ggml_clamp(ctx, up, -limit, limit));
            }
            case SSD_VRAM_ACTIVATION_SITU: {
                const float beta = act.situ_beta, linear = act.situ_linear_beta;
                ggml_tensor * bounded = ggml_scale(ctx, gate, 1.0f / beta);
                bounded = ggml_tanh_inplace(ctx, bounded);
                bounded = ggml_scale_inplace(ctx, bounded, beta);
                bounded = ggml_mul_inplace(ctx, bounded, ggml_sigmoid(ctx, gate));
                if (linear > 0.0f) {
                    up = ggml_scale_inplace(ctx, up, 1.0f / linear);
                    up = ggml_tanh_inplace(ctx, up);
                    up = ggml_scale_inplace(ctx, up, linear);
                }
                return ggml_mul_inplace(ctx, bounded, up);
            }
            default:
                throw std::runtime_error("Vulkan VRAM tier: unsupported activation kind");
        }
    }

    static void bind_expert_weights(const slot_location & loc, const expert_format & fmt,
                                    ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down) {
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(loc.buffer));
        ggml_tensor * role_t[3] = { up, gate, down };
        for (int r = 0; r < 3; ++r) {
            if (ggml_backend_tensor_alloc(loc.buffer, role_t[r],
                    base + loc.offset + fmt.role_offset[r]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind resident expert weight tensor");
            }
        }
    }

    static void apply_post_norm(float * row, int latent_dim, const std::vector<float> & w, float eps) {
        double sum = 0.0;
        for (int c = 0; c < latent_dim; ++c) {
            row[c] *= w[size_t(c)];
            sum += double(row[c]) * double(row[c]);
        }
        const float scale = 1.0f / std::sqrt(float(sum / latent_dim) + eps);
        for (int c = 0; c < latent_dim; ++c) { row[c] *= scale; }
    }

    // ---- Decode Worker Execution ----

    void run_decode_worker() {
        const auto start = clock_type::now();
        const size_t n_groups = decode_groups.size();
        if (n_groups == 0) { return; }
        const expert_format & fmt = now();

        size_t total_routes = 0;
        for (const auto & g : decode_groups) { total_routes += g.input_rows.size(); }
        ensure_decode_buffers(total_routes, n_groups);

        const size_t nodes = n_groups * tensors_per_expert + 2;
        const size_t graph_bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
        if (decode_graph_mem.size() < graph_bytes) { decode_graph_mem.resize(graph_bytes); }
        ggml_init_params params{ graph_bytes, decode_graph_mem.data(), true };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("Vulkan VRAM tier cannot build decode graph"); }
        struct ctx_guard { ggml_context * c; ~ctx_guard() { ggml_free(c); } } owner{ ctx };

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        char * in_base  = static_cast<char *>(ggml_backend_buffer_get_base(decode_in_buf));
        char * out_base = static_cast<char *>(ggml_backend_buffer_get_base(decode_out_buf));

        // Gather input rows into decode_host_in (sharing a single [latent, 1] x for 1-row decode).
        const size_t row_f32_bytes = size_t(latent) * sizeof(float);
        const bool shared_single_row =
            decode_input_rows.size() == size_t(latent) &&
            std::all_of(decode_groups.begin(), decode_groups.end(), [](const decode_group & g) {
                return g.input_rows.size() == 1 && g.input_rows[0] == 0;
            });
        std::vector<size_t> in_offsets(n_groups, 0);
        decode_group_out_offsets.resize(n_groups);
        size_t in_cursor = 0, out_cursor = 0;
        if (shared_single_row) {
            in_cursor = align_up(row_f32_bytes, dev_alignment);
        }
        for (size_t i = 0; i < n_groups; ++i) {
            const size_t g_bytes = decode_groups[i].input_rows.size() * row_f32_bytes;
            if (!shared_single_row) {
                in_offsets[i] = in_cursor;
                in_cursor = align_up(in_cursor + g_bytes, dev_alignment);
            }
            decode_group_out_offsets[i] = out_cursor;
            out_cursor = align_up(out_cursor + g_bytes, dev_alignment);
        }
        uint8_t * host_in  = decode_in_host_ptr(in_cursor);
        uint8_t * host_out = decode_out_host_ptr(out_cursor);

        ggml_tensor * shared_x = nullptr;
        if (shared_single_row) {
            std::memcpy(host_in, decode_input_rows.data(), row_f32_bytes);
            shared_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 1);
            if (ggml_backend_tensor_alloc(decode_in_buf, shared_x, in_base) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind shared decode input tensor");
            }
        }

        const bool can_fuse_up_gate =
            fmt.type[0] == fmt.type[1] &&
            fmt.role_offset[1] == fmt.role_offset[0] + fmt.payload[0] &&
            fmt.payload[0] == ggml_row_size(ggml_type(fmt.type[0]), latent) * size_t(hidden) &&
            fmt.payload[1] == fmt.payload[0];

        std::vector<ggml_tensor *> ug_nodes;
        std::vector<ggml_tensor *> up_nodes;
        std::vector<ggml_tensor *> gate_nodes;
        std::vector<ggml_tensor *> act_nodes(n_groups);
        std::vector<ggml_tensor *> outputs(n_groups);
        if (can_fuse_up_gate) {
            ug_nodes.resize(n_groups);
        } else {
            up_nodes.resize(n_groups);
            gate_nodes.resize(n_groups);
        }

        for (size_t i = 0; i < n_groups; ++i) {
            const auto & g = decode_groups[i];
            const int64_t nr = int64_t(g.input_rows.size());
            ggml_tensor * x = shared_x;
            if (!shared_single_row) {
                char * dst_in = reinterpret_cast<char *>(host_in) + in_offsets[i];
                for (size_t r = 0; r < g.input_rows.size(); ++r) {
                    const float * src_row = decode_input_rows.data() + size_t(g.input_rows[r]) * size_t(latent);
                    std::memcpy(dst_in + r * row_f32_bytes, src_row, row_f32_bytes);
                }
                x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, nr);
                if (ggml_backend_tensor_alloc(decode_in_buf, x, in_base + in_offsets[i]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Vulkan VRAM tier cannot bind decode input tensor");
                }
            }

            const slot_location & loc = slot_locations.at(size_t(g.slot));
            char * w_base = static_cast<char *>(ggml_backend_buffer_get_base(loc.buffer));
            ggml_tensor * down = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[2]), hidden, latent);

            if (can_fuse_up_gate) {
                ggml_tensor * up_gate = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[0]), latent, 2 * hidden);
                if (ggml_backend_tensor_alloc(loc.buffer, up_gate,
                        w_base + loc.offset + fmt.role_offset[0]) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(loc.buffer, down,
                        w_base + loc.offset + fmt.role_offset[2]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Vulkan VRAM tier cannot bind fused resident expert weight tensor");
                }
                ggml_tensor * ug = ggml_mul_mat(ctx, up_gate, x);
                ug_nodes[i] = ug;

                ggml_tensor * act = nullptr;
                if (decode_activation.kind == SSD_VRAM_ACTIVATION_SWIGLU) {
                    ggml_tensor * fused = ggml_swiglu_swapped(ctx, ug);
                    if (ggml_backend_dev_supports_op(dev, fused)) {
                        act = fused;
                    }
                }
                if (!act) {
                    ggml_tensor * u  = ggml_view_2d(ctx, ug, hidden, nr, ug->nb[1], 0);
                    ggml_tensor * gt = ggml_view_2d(ctx, ug, hidden, nr, ug->nb[1], size_t(hidden) * sizeof(float));
                    act = activate(ctx, gt, u, decode_activation);
                }
                act_nodes[i] = act;
            } else {
                ggml_tensor * up   = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[0]), latent, hidden);
                ggml_tensor * gate = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[1]), latent, hidden);
                bind_expert_weights(loc, fmt, up, gate, down);

                ggml_tensor * u  = ggml_mul_mat(ctx, up, x);
                ggml_tensor * gt = ggml_mul_mat(ctx, gate, x);
                up_nodes[i]   = u;
                gate_nodes[i] = gt;
                act_nodes[i]  = activate(ctx, gt, u, decode_activation);
            }
            outputs[i] = ggml_mul_mat(ctx, down, act_nodes[i]);
        }

        // Expand breadth-first by wave (all up/gate matvecs -> all activations -> all down matvecs)
        // so shared_x is quantized once into prealloc_y and independent experts execute concurrently.
        if (can_fuse_up_gate) {
            for (size_t i = 0; i < n_groups; ++i) { ggml_build_forward_expand(graph, ug_nodes[i]); }
        } else {
            for (size_t i = 0; i < n_groups; ++i) {
                ggml_build_forward_expand(graph, up_nodes[i]);
                ggml_build_forward_expand(graph, gate_nodes[i]);
            }
        }
        for (size_t i = 0; i < n_groups; ++i) { ggml_build_forward_expand(graph, act_nodes[i]); }
        for (size_t i = 0; i < n_groups; ++i) { ggml_build_forward_expand(graph, outputs[i]); }

        // Bind outputs into decode_out_buf first, then allocate intermediates in decode_work_buf.
        for (size_t i = 0; i < n_groups; ++i) {
            if (ggml_backend_tensor_alloc(decode_out_buf, outputs[i],
                    out_base + decode_group_out_offsets[i]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind decode output tensor");
            }
        }
        ggml_tallocr scratch = ggml_tallocr_new(decode_work_buf);
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            if (node->buffer) { continue; }
            const ggml_status st = node->view_src
                ? ggml_backend_view_init(node)
                : ggml_tallocr_alloc(&scratch, node);
            if (st != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier decode working buffer too small");
            }
        }

        if (is_rebar) {
            write_buffer(decode_in_buf, 0, host_in, in_cursor);
        } else if (in_cursor > 0) {
            ggml_tensor in_blob = {};
            in_blob.type = GGML_TYPE_I8;
            in_blob.ne[0] = int64_t(in_cursor); in_blob.ne[1] = 1; in_blob.ne[2] = 1; in_blob.ne[3] = 1;
            in_blob.nb[0] = 1; in_blob.nb[1] = in_cursor; in_blob.nb[2] = in_cursor; in_blob.nb[3] = in_cursor;
            if (ggml_backend_tensor_alloc(decode_in_buf, &in_blob, in_base) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind decode input upload tensor");
            }
            ggml_backend_tensor_set_async(backend, &in_blob, host_in, 0, in_cursor);
        }

        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Vulkan VRAM tier decode graph execution failed");
        }

        if (out_cursor > 0) {
            ggml_tensor out_blob = {};
            out_blob.type = GGML_TYPE_I8;
            out_blob.ne[0] = int64_t(out_cursor); out_blob.ne[1] = 1; out_blob.ne[2] = 1; out_blob.ne[3] = 1;
            out_blob.nb[0] = 1; out_blob.nb[1] = out_cursor; out_blob.nb[2] = out_cursor; out_blob.nb[3] = out_cursor;
            if (ggml_backend_tensor_alloc(decode_out_buf, &out_blob, out_base) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind decode readback tensor");
            }
            ggml_backend_tensor_get_async(backend, &out_blob, host_out, 0, out_cursor);
        }
        ggml_backend_synchronize(backend);

        const double us = micros(start);
        const double per_expert = us / double(total_routes);
        {
            std::lock_guard<std::mutex> lock(mutex);
            compute_us += us;
            resident_us_per_expert = resident_us_per_expert > 0.0
                ? 0.9 * resident_us_per_expert + 0.1 * per_expert
                : per_expert;
            resident_calls.add(double(total_routes), us);
        }
    }

    // ---- Grouped Prefill Worker Execution ----

    void run_prefill_batch(const prefill_expert_job * batch, size_t count,
                           const size_t * row_starts, const size_t * row_counts,
                           batch_fit & fit, bool gpu_gather_ready, bool gpu_acc_ready,
                           bool gpu_post_ready, int acc_rows) {
        if (!count) { return; }
        const auto fill_start = clock_type::now();
        expert_format & fmt = formats.at(cur);

        const size_t nodes = count * tensors_per_expert + 4;
        const size_t graph_bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
        if (prefill_graph_mem.size() < graph_bytes) { prefill_graph_mem.resize(graph_bytes); }
        ggml_init_params params{ graph_bytes, prefill_graph_mem.data(), true };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("Vulkan VRAM tier cannot build prefill graph"); }
        struct ctx_guard { ggml_context * c; ~ctx_guard() { ggml_free(c); } } owner{ ctx };

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        const bool need_idx = gpu_gather_ready || gpu_acc_ready;
        const bool need_w   = gpu_acc_ready || gpu_post_ready;
        char * idx_base = need_idx ? static_cast<char *>(ggml_backend_buffer_get_base(prefill_idx_buf)) : nullptr;
        char * w_base   = need_w   ? static_cast<char *>(ggml_backend_buffer_get_base(prefill_w_buf))   : nullptr;
        char * out_base = static_cast<char *>(ggml_backend_buffer_get_base(prefill_out_buf));

        const size_t row_f32_bytes = size_t(latent) * sizeof(float);
        std::vector<size_t> in_offsets(count, 0), idx_offsets(count, 0), w_offsets(count, 0), out_offsets(count, 0);
        size_t in_cursor = 0, idx_cursor = 0, w_cursor = 0, out_cursor = 0;
        uint64_t batch_rows = 0;
        for (size_t i = 0; i < count; ++i) {
            const size_t nr = row_counts[i];
            batch_rows += nr;
            const size_t g_bytes = nr * row_f32_bytes;
            if (need_idx) {
                idx_offsets[i] = idx_cursor;
                idx_cursor = align_up(idx_cursor + nr * sizeof(int32_t), dev_alignment);
            }
            if (!gpu_gather_ready) {
                in_offsets[i] = in_cursor;
                in_cursor = align_up(in_cursor + g_bytes, dev_alignment);
            }
            if (need_w) {
                w_offsets[i] = w_cursor;
                w_cursor = align_up(w_cursor + nr * sizeof(float), dev_alignment);
            }
            out_offsets[i] = out_cursor;
            out_cursor = align_up(out_cursor + g_bytes, dev_alignment);
        }
        if (!gpu_gather_ready && (!prefill_in_buf || prefill_in_bytes < in_cursor)) {
            if (prefill_in_buf) { ggml_backend_buffer_free(prefill_in_buf); prefill_in_buf = nullptr; prefill_in_bytes = 0; }
            const size_t row_bytes = align_up(row_f32_bytes, dev_alignment);
            const size_t max_experts = std::max<size_t>(prefill_resident_batch_experts, 8);
            const size_t alloc_in = std::max(in_cursor, size_t(prefill_reserved_rows) * row_bytes + max_experts * dev_alignment);
            prefill_in_buf = ggml_backend_buft_alloc_buffer(dev_buft, alloc_in);
            if (!prefill_in_buf) {
                throw std::runtime_error("Vulkan VRAM tier cannot lazily allocate prefill input buffer");
            }
            prefill_in_bytes = alloc_in;
        }
        char * in_base = !gpu_gather_ready ? static_cast<char *>(ggml_backend_buffer_get_base(prefill_in_buf)) : nullptr;
        if (need_idx && prefill_host_idx.size() < idx_cursor) { prefill_host_idx.resize(idx_cursor); }
        if (!gpu_gather_ready && prefill_host_in.size() < in_cursor) { prefill_host_in.resize(in_cursor); }
        if (need_w && prefill_host_w.size() < w_cursor) { prefill_host_w.resize(w_cursor); }
        if (!gpu_acc_ready && prefill_host_out.size() < out_cursor) { prefill_host_out.resize(out_cursor); }

        const uint8_t * in_src = prefill_input_in_pinned && prefill_pinned_buf
            ? static_cast<const uint8_t *>(ggml_backend_buffer_get_base(prefill_pinned_buf))
            : prefill_input.data();

        ggml_tensor * x_all = nullptr;
        if (gpu_gather_ready) {
            x_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, acc_rows);
            if (ggml_backend_tensor_alloc(prefill_x_buf, x_all,
                    ggml_backend_buffer_get_base(prefill_x_buf)) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind prefill X buffer");
            }
        }
        ggml_tensor * norm_w = nullptr;
        if (!gpu_acc_ready && gpu_post_ready && !prefill_post_norm.empty()) {
            norm_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 1);
            if (ggml_backend_tensor_alloc(prefill_norm_buf, norm_w,
                    ggml_backend_buffer_get_base(prefill_norm_buf)) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind prefill post_norm tensor");
            }
        }

        const bool can_fuse_up_gate =
            fmt.type[0] == fmt.type[1] &&
            fmt.role_offset[1] == fmt.role_offset[0] + fmt.payload[0] &&
            fmt.payload[0] == ggml_row_size(ggml_type(fmt.type[0]), latent) * size_t(hidden) &&
            fmt.payload[1] == fmt.payload[0];

        std::vector<ggml_tensor *> x_nodes(count, nullptr);
        std::vector<ggml_tensor *> ug_nodes;
        std::vector<ggml_tensor *> up_nodes;
        std::vector<ggml_tensor *> gate_nodes;
        std::vector<ggml_tensor *> act_nodes(count, nullptr);
        std::vector<ggml_tensor *> down_outputs(count, nullptr);
        std::vector<ggml_tensor *> post_outputs;
        if (can_fuse_up_gate) {
            ug_nodes.resize(count, nullptr);
        } else {
            up_nodes.resize(count, nullptr);
            gate_nodes.resize(count, nullptr);
        }
        if (!gpu_acc_ready && gpu_post_ready) {
            post_outputs.resize(count, nullptr);
        }

        for (size_t i = 0; i < count; ++i) {
            const auto & job = batch[i];
            const size_t first_row = row_starts[i];
            const size_t nr = row_counts[i];

            if (need_idx) {
                std::memcpy(prefill_host_idx.data() + idx_offsets[i],
                    job.rows.data() + first_row, nr * sizeof(int32_t));
            }
            if (need_w) {
                std::memcpy(prefill_host_w.data() + w_offsets[i],
                    job.weights.data() + first_row, nr * sizeof(float));
            }

            ggml_tensor * x = nullptr;
            if (gpu_gather_ready) {
                if (nr == size_t(acc_rows) && first_row == 0) {
                    x = x_all;
                } else {
                    ggml_tensor * idx_i = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(nr));
                    if (ggml_backend_tensor_alloc(prefill_idx_buf, idx_i, idx_base + idx_offsets[i]) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("Vulkan VRAM tier cannot bind prefill index tensor");
                    }
                    x = ggml_get_rows(ctx, x_all, idx_i);
                }
            } else {
                char * dst_in = reinterpret_cast<char *>(prefill_host_in.data()) + in_offsets[i];
                for (size_t r = 0; r < nr; ++r) {
                    const int32_t tok = job.rows[first_row + r];
                    std::memcpy(dst_in + r * row_f32_bytes,
                        in_src + size_t(tok) * prefill_input_stride, row_f32_bytes);
                }
                x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, int64_t(nr));
                if (ggml_backend_tensor_alloc(prefill_in_buf, x, in_base + in_offsets[i]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Vulkan VRAM tier cannot bind prefill input tensor");
                }
            }
            x_nodes[i] = x;

            char * w_loc_base = static_cast<char *>(ggml_backend_buffer_get_base(job.loc.buffer));
            ggml_tensor * down = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[2]), hidden, latent);
            if (can_fuse_up_gate) {
                ggml_tensor * up_gate = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[0]), latent, 2 * hidden);
                if (ggml_backend_tensor_alloc(job.loc.buffer, up_gate,
                        w_loc_base + job.loc.offset + fmt.role_offset[0]) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(job.loc.buffer, down,
                        w_loc_base + job.loc.offset + fmt.role_offset[2]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Vulkan VRAM tier cannot bind fused prefill expert weight tensor");
                }
                ggml_tensor * ug = ggml_mul_mat(ctx, up_gate, x);
                ug_nodes[i] = ug;

                ggml_tensor * act = nullptr;
                if (prefill_activation.kind == SSD_VRAM_ACTIVATION_SWIGLU) {
                    ggml_tensor * fused = ggml_swiglu_swapped(ctx, ug);
                    if (ggml_backend_dev_supports_op(dev, fused)) {
                        act = fused;
                    }
                }
                if (!act) {
                    ggml_tensor * u  = ggml_view_2d(ctx, ug, hidden, int64_t(nr), ug->nb[1], 0);
                    ggml_tensor * gt = ggml_view_2d(ctx, ug, hidden, int64_t(nr), ug->nb[1], size_t(hidden) * sizeof(float));
                    act = activate(ctx, gt, u, prefill_activation);
                }
                act_nodes[i] = act;
            } else {
                ggml_tensor * up   = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[0]), latent, hidden);
                ggml_tensor * gate = ggml_new_tensor_2d(ctx, ggml_type(fmt.type[1]), latent, hidden);
                bind_expert_weights(job.loc, fmt, up, gate, down);
                up_nodes[i]   = ggml_mul_mat(ctx, up, x);
                gate_nodes[i] = ggml_mul_mat(ctx, gate, x);
                act_nodes[i]  = activate(ctx, gate_nodes[i], up_nodes[i], prefill_activation);
            }

            down_outputs[i] = ggml_mul_mat(ctx, down, act_nodes[i]);

            if (!gpu_acc_ready && gpu_post_ready) {
                ggml_tensor * out_node = down_outputs[i];
                ggml_tensor * w_i = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, int64_t(nr));
                if (ggml_backend_tensor_alloc(prefill_w_buf, w_i, w_base + w_offsets[i]) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("Vulkan VRAM tier cannot bind prefill weight tensor");
                }
                if (norm_w) {
                    out_node = ggml_mul_inplace(ctx, out_node, norm_w);
                    out_node = ggml_rms_norm_inplace(ctx, out_node, prefill_post_norm_eps);
                }
                out_node = ggml_mul_inplace(ctx, out_node, w_i);
                post_outputs[i] = out_node;
            }
        }

        // Breadth-first wave expansion across batched experts minimizes GPU barriers between independent dispatches.
        if (gpu_gather_ready) {
            for (size_t i = 0; i < count; ++i) {
                if (x_nodes[i] != x_all) { ggml_build_forward_expand(graph, x_nodes[i]); }
            }
        }
        if (can_fuse_up_gate) {
            for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, ug_nodes[i]); }
        } else {
            for (size_t i = 0; i < count; ++i) {
                ggml_build_forward_expand(graph, up_nodes[i]);
                ggml_build_forward_expand(graph, gate_nodes[i]);
            }
        }
        for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, act_nodes[i]); }
        for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, down_outputs[i]); }
        if (!gpu_acc_ready && gpu_post_ready) {
            for (size_t i = 0; i < count; ++i) { ggml_build_forward_expand(graph, post_outputs[i]); }
        }

        for (size_t i = 0; i < count; ++i) {
            if (ggml_backend_tensor_alloc(prefill_out_buf, down_outputs[i],
                    out_base + out_offsets[i]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier cannot bind prefill output tensor");
            }
        }
        size_t need_work = 0;
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            if (node->buffer || node->view_src) { continue; }
            need_work = align_up(need_work + ggml_backend_buft_get_alloc_size(dev_buft, node), dev_alignment);
        }
        if (need_work > prefill_work_bytes) {
            const size_t max_experts = std::max<size_t>(prefill_resident_batch_experts, 8);
            const size_t grow_work = std::max(need_work,
                size_t(prefill_reserved_rows) * (size_t(6) * size_t(hidden) + size_t(latent)) * sizeof(float) +
                max_experts * tensors_per_expert * dev_alignment);
            ggml_backend_buffer_free(prefill_work_buf);
            prefill_work_buf = nullptr;
            prefill_work_bytes = 0;
            ggml_backend_buffer_t grown = ggml_backend_buft_alloc_buffer(dev_buft, grow_work);
            if (!grown) {
                throw std::runtime_error("Vulkan VRAM tier cannot grow prefill working buffer");
            }
            prefill_work_buf = grown;
            prefill_work_bytes = grow_work;
        }
        ggml_tallocr scratch = ggml_tallocr_new(prefill_work_buf);
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            if (node->buffer) { continue; }
            const ggml_status st = node->view_src
                ? ggml_backend_view_init(node)
                : ggml_tallocr_alloc(&scratch, node);
            if (st != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier prefill working buffer too small");
            }
        }

        if (need_idx && idx_cursor > 0) {
            write_buffer(prefill_idx_buf, 0, prefill_host_idx.data(), idx_cursor);
        }
        if (!gpu_gather_ready && in_cursor > 0) {
            write_buffer(prefill_in_buf, 0, prefill_host_in.data(), in_cursor);
        }
        if (need_w && w_cursor > 0) {
            write_buffer(prefill_w_buf, 0, prefill_host_w.data(), w_cursor);
        }
        const double fill_us = micros(fill_start);

        const auto compute_start = clock_type::now();
        if (gpu_acc_ready) {
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier prefill graph execution failed");
            }
            std::vector<vk_prefill_scatter_item> scatter(count);
            for (size_t i = 0; i < count; ++i) {
                scatter[i] = { out_offsets[i], idx_offsets[i], w_offsets[i], uint32_t(row_counts[i]) };
            }
            ggml_backend_buffer_t norm_b = prefill_post_norm.empty() ? nullptr : prefill_norm_buf;
            if (!vk_prefill_scatter_add_async(backend, prefill_out_buf, prefill_idx_buf, prefill_w_buf,
                    norm_b, prefill_acc_buf, uint32_t(latent), prefill_post_norm_eps,
                    scatter.data(), count)) {
                throw std::runtime_error("Vulkan VRAM tier prefill GPU scatter-add failed");
            }
            ggml_backend_synchronize(backend);
        } else {
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("Vulkan VRAM tier prefill graph execution failed");
            }
        }
        const double comp_us = micros(compute_start);

        double add_us = 0.0;
        if (!gpu_acc_ready) {
            const auto add_start = clock_type::now();
            read_buffer(prefill_out_buf, 0, prefill_host_out.data(), out_cursor);
            for (size_t i = 0; i < count; ++i) {
                const auto & job = batch[i];
                const size_t first_row = row_starts[i];
                const size_t nr = row_counts[i];
                float * from = reinterpret_cast<float *>(prefill_host_out.data() + out_offsets[i]);
                for (size_t r = 0; r < nr; ++r, from += latent) {
                    const size_t tok = size_t(job.rows[first_row + r]);
                    float * SSD_VK_RESTRICT to = prefill_accumulator.data() + tok * size_t(latent);
                    prefill_touched[tok] = 1;
                    if (gpu_post_ready) {
                        for (int c = 0; c < latent; ++c) { to[c] += from[c]; }
                    } else {
                        if (!prefill_post_norm.empty()) {
                            apply_post_norm(from, latent, prefill_post_norm, prefill_post_norm_eps);
                        }
                        const float w = job.weights[first_row + r];
                        for (int c = 0; c < latent; ++c) { to[c] += from[c] * w; }
                    }
                }
            }
            add_us = micros(add_start);
        }

        size_t new_shapes = 0;
        const auto shape_bucket = [](size_t nr) -> size_t {
            return nr <= 1 ? 1 : nr <= 32 ? 32 : nr <= 64 ? 64 : 65;
        };
        for (size_t i = 0; i < count; ++i) {
            new_shapes += fmt.warmed.emplace(prefill_activation.kind, shape_bucket(row_counts[i])).second;
        }
        if (!new_shapes) {
            fit.add(double(count), double(batch_rows), comp_us);
            for (size_t i = 0; i < count; ++i) {
                const double r = double(row_counts[i]);
                prefill_job_stats.gpu_fit_experts += 1.0;
                prefill_job_stats.gpu_fit_routes += r;
                prefill_job_stats.gpu_fit_routes_sq += r * r;
            }
        }
        prefill_job_stats.engine_overhead_us += fill_us + add_us;
        ++prefill_batches_total;
        prefill_fill_us_total += fill_us;
        prefill_comp_us_total += comp_us;
        prefill_cpu_add_us_total += add_us;
        {
            std::lock_guard<std::mutex> lock(mutex);
            compute_us += comp_us;
        }
    }

    void run_single_job_chunked(const prefill_expert_job & job, batch_fit & fit,
                                bool gpu_gather_ready, bool gpu_acc_ready,
                                bool gpu_post_ready, int acc_rows) {
        const size_t limit = size_t(prefill_reserved_rows);
        for (size_t offset = 0; offset < job.rows.size(); offset += limit) {
            const size_t nr = std::min(limit, job.rows.size() - offset);
            run_prefill_batch(&job, 1, &offset, &nr, fit, gpu_gather_ready, gpu_acc_ready, gpu_post_ready, acc_rows);
        }
    }

    void start_prefill_stage(int bank, size_t start_index, size_t row_limit,
                             const expert_format * fmt,
                             std::vector<std::vector<int32_t>> * req_rows,
                             std::vector<std::vector<float>> * req_weights) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            prefill_stage = {};
            prefill_stage.active = true;
            prefill_stage.bank = bank;
            prefill_stage.start_index = start_index;
            prefill_stage.row_limit = row_limit;
            prefill_stage.fmt = fmt;
            prefill_stage.req_rows = req_rows;
            prefill_stage.req_weights = req_weights;
        }
        upload_cv.notify_one();
    }

    void wait_prefill_stage(std::vector<prefill_expert_job> & jobs_out, size_t & consumed_out,
                            std::string & err_out, double & read_wait_out) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return !prefill_stage.active || prefill_stage.done || stopping; });
        jobs_out = std::move(prefill_stage.jobs);
        consumed_out = prefill_stage.consumed;
        err_out = std::move(prefill_stage.error);
        read_wait_out = prefill_stage.read_wait_us;
        prefill_job_stats.read_wait_us += prefill_stage.read_wait_us;
        prefill_job_stats.transient_upload_bytes += prefill_stage.upload_bytes;
        prefill_job_stats.transient_upload_us += prefill_stage.upload_us;
        prefill_job_stats.ram_transient_upload_bytes += prefill_stage.ram_upload_bytes;
        prefill_job_stats.ram_transient_upload_us += prefill_stage.ram_upload_us;
        prefill_job_stats.ssd_transient_upload_bytes += prefill_stage.ssd_upload_bytes;
        prefill_job_stats.ssd_transient_upload_us += prefill_stage.ssd_upload_us;
        prefill_stage = {};
    }

    void run_prefill_stage_unlocked(int bank, size_t start_index, size_t row_limit,
                                    const expert_format & fmt,
                                    std::vector<std::vector<int32_t>> & req_rows,
                                    std::vector<std::vector<float>> & req_weights,
                                    std::vector<prefill_expert_job> & jobs_out,
                                    size_t & consumed_out, double & read_wait_us_out,
                                    uint64_t & up_bytes_out, double & up_us_out,
                                    uint64_t & ram_bytes_out, double & ram_us_out,
                                    uint64_t & ssd_bytes_out, double & ssd_us_out,
                                    std::string & err_out) {
        const size_t expert_moved = moved_bytes(fmt);
        const size_t max_t_batch = std::max<size_t>(1, prefill_transient_bank_slots);
        const auto & head = prefill_transient[start_index];
        const auto wait_start = clock_type::now();
        const bool ready = !head.stage || head.stage(head.stage_context, head.request_index, 0);
        read_wait_us_out = micros(wait_start);
        if (!ready) {
            err_out = "a streamed SSD read for Vulkan prefill failed";
            if (head.stage) { head.stage(head.stage_context, head.request_index, 1); }
            consumed_out = 1;
            return;
        }

        size_t count = 1;
        const size_t head_rows = req_rows[size_t(head.request_index)].size();
        size_t total_rows = head_rows;
        if (head_rows <= row_limit) {
            while (start_index + count < prefill_transient.size() && count < max_t_batch) {
                const auto & more = prefill_transient[start_index + count];
                const size_t mr = req_rows[size_t(more.request_index)].size();
                if (mr > row_limit || total_rows + mr > row_limit) { break; }
                if (more.stage && !more.stage(more.stage_context, more.request_index, 2)) { break; }
                total_rows += mr;
                ++count;
            }
        }
        consumed_out = count;
        jobs_out.reserve(count);

        const size_t bank_base_slot = size_t(bank) * prefill_transient_bank_slots;
        for (size_t k = 0; k < count; ++k) {
            const auto & item = prefill_transient[start_index + k];
            const int32_t req = item.request_index;
            if (err_out.empty() && !req_rows[size_t(req)].empty()) {
                try {
                    pending_seed * seed = nullptr;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        seed = sink_seed(req);
                    }
                    const slot_location target = seed
                        ? slot_locations.at(size_t(seed->slot))
                        : slot_location{ prefill_transient_buf, (bank_base_slot + k) * stride };
                    const auto up_start = clock_type::now();
                    upload_roles(target, fmt, item.role);
                    const double up_us = micros(up_start);
                    if (seed) {
                        std::lock_guard<std::mutex> lock(mutex);
                        seed->roles = 7;
                        seed_copies += 3;
                        seed_bytes += expert_moved;
                    }
                    up_bytes_out += expert_moved;
                    up_us_out += up_us;
                    if (item.source == SSD_VRAM_PREFILL_TRANSIENT_RAM) {
                        ram_bytes_out += expert_moved;
                        ram_us_out += up_us;
                    } else {
                        ssd_bytes_out += expert_moved;
                        ssd_us_out += up_us;
                    }
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        pageable_copies.add(double(expert_moved) / 1e6, up_us);
                    }
                    jobs_out.push_back({ req, target, std::move(req_rows[size_t(req)]), std::move(req_weights[size_t(req)]) });
                } catch (const std::exception & e) {
                    if (err_out.empty()) { err_out = e.what(); }
                }
            }
            // Release ring credit immediately after upload so NVMe I/O overlaps GPU compute.
            if (item.stage) { item.stage(item.stage_context, req, 1); }
        }
    }

    void run_prefill_worker() {
        const auto worker_start = clock_type::now();
        ++prefill_layers_total;
        const size_t n_requests = prefill_slots.size();
        const expert_format & fmt = now();

        // Mark which requests execute on the GPU (resident hits or scheduled transients).
        std::vector<uint8_t> is_gpu_req(n_requests, 0);
        for (size_t req = 0; req < n_requests; ++req) {
            if (prefill_slots[req] >= 0) { is_gpu_req[req] = 1; }
        }
        for (const auto & item : prefill_transient) {
            if (item.request_index >= 0 && size_t(item.request_index) < n_requests) {
                is_gpu_req[size_t(item.request_index)] = 1;
            }
        }

        // Build per-request token/weight lists (merging duplicate routes of the same token)
        // and track which tokens receive any GPU contribution.
        std::vector<std::vector<int32_t>> req_rows(n_requests);
        std::vector<std::vector<float>>   req_weights(n_requests);
        size_t n_active = 0;
        for (int tok = 0; tok < prefill_ntokens; ++tok) {
            for (int s = 0; s < prefill_nslots; ++s) {
                const size_t route = size_t(tok) * size_t(prefill_nslots) + size_t(s);
                const int32_t req = prefill_routes[route];
                if (req < 0 || size_t(req) >= n_requests || !is_gpu_req[size_t(req)]) { continue; }
                auto & rr = req_rows[size_t(req)];
                auto & rw = req_weights[size_t(req)];
                if (!rr.empty() && rr.back() == tok) {
                    rw.back() += prefill_weights[route];
                } else {
                    rr.push_back(tok);
                    rw.push_back(prefill_weights[route]);
                }
                if (!prefill_touched[size_t(tok)]) {
                    prefill_touched[size_t(tok)] = 1;
                    ++n_active;
                }
            }
        }

        // Guard ensures upload_thread never outlives req_rows/req_weights and
        // any remaining SSD ring credits are drained on any unexpected throw.
        size_t next = 0;
        struct stage_guard {
            vk_tier * self;
            size_t * next_ptr;
            ~stage_guard() {
                size_t consumed = 0;
                {
                    std::unique_lock<std::mutex> lock(self->mutex);
                    if (self->prefill_stage.active) {
                        self->cv.wait(lock, [&] {
                            return !self->prefill_stage.active || self->prefill_stage.done || self->stopping;
                        });
                        consumed = self->prefill_stage.consumed;
                        self->prefill_stage = {};
                    }
                }
                *next_ptr += consumed;
                for (; *next_ptr < self->prefill_transient.size(); ++(*next_ptr)) {
                    const auto & item = self->prefill_transient[*next_ptr];
                    if (item.stage) {
                        (void) item.stage(item.stage_context, item.request_index, 0);
                        item.stage(item.stage_context, item.request_index, 1);
                    }
                }
            }
        } guard{ this, &next };

        // Compact active GPU tokens when the layer is sparse (<75% active) or when full ntokens
        // exceeds the device accumulator capacity while active tokens still fit.
        const bool acc_buffers_ok = prefill_acc_buf != nullptr && prefill_idx_buf != nullptr &&
                                    prefill_w_buf != nullptr && (prefill_post_norm.empty() || prefill_norm_buf != nullptr);
        const bool can_acc_full = acc_buffers_ok && prefill_ntokens <= prefill_acc_rows;
        const bool can_acc_compact = acc_buffers_ok && int(n_active) <= prefill_acc_rows;
        const bool compact = n_active > 0 && can_acc_compact &&
                             (!can_acc_full || n_active * 4 < size_t(prefill_ntokens) * 3);

        prefill_active_tokens.clear();
        prefill_used_gpu_acc = false;
        prefill_acc_compact = false;
        int acc_rows = prefill_ntokens;
        uint8_t * in_buf_ptr = prefill_input_in_pinned && prefill_pinned_buf
            ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(prefill_pinned_buf))
            : prefill_input.data();

        if (compact) {
            const auto compact_start = clock_type::now();
            prefill_active_tokens.reserve(n_active);
            std::vector<int32_t> tok_to_dense(size_t(prefill_ntokens), -1);
            for (int tok = 0; tok < prefill_ntokens; ++tok) {
                if (!prefill_touched[size_t(tok)]) { continue; }
                tok_to_dense[size_t(tok)] = int32_t(prefill_active_tokens.size());
                prefill_active_tokens.push_back(tok);
            }
            for (size_t req = 0; req < n_requests; ++req) {
                if (!is_gpu_req[req]) { continue; }
                for (int32_t & tok : req_rows[req]) { tok = tok_to_dense[size_t(tok)]; }
            }
            // In-place forward pack: active[i] >= i for every i, so source and destination never alias unread rows.
            const size_t row_bytes = size_t(latent) * sizeof(float);
            for (size_t i = 0; i < prefill_active_tokens.size(); ++i) {
                const size_t src_tok = size_t(prefill_active_tokens[i]);
                if (src_tok != i) {
                    std::memcpy(in_buf_ptr + i * row_bytes, in_buf_ptr + src_tok * prefill_input_stride, row_bytes);
                }
            }
            acc_rows = int(prefill_active_tokens.size());
            const double compact_us = micros(compact_start);
            prefill_job_stats.engine_overhead_us += compact_us;
            prefill_x_up_us_total += compact_us;
        }

        const bool gpu_acc_ready = n_active > 0 && acc_buffers_ok && acc_rows <= prefill_acc_rows;
        const bool gpu_gather_ready = n_active > 0 && gpu_prefill_gather_ok && prefill_x_buf &&
                                      prefill_idx_buf && acc_rows <= prefill_x_rows;
        const bool gpu_post_ready = gpu_prefill_post_ok && prefill_w_buf &&
                                    (prefill_post_norm.empty() || prefill_norm_buf);

        if (!gpu_acc_ready && n_active > 0) {
            prefill_accumulator.assign(size_t(prefill_ntokens) * size_t(latent), 0.0f);
        }

        batch_fit fit;
        const size_t row_limit = size_t(prefill_reserved_rows);

        // Extract resident jobs before launching Bank 0 staging so upload_thread & worker touch disjoint entries.
        std::vector<prefill_expert_job> residents;
        for (size_t req = 0; req < n_requests; ++req) {
            if (prefill_slots[req] < 0 || req_rows[req].empty()) { continue; }
            residents.push_back({
                int32_t(req), slot_locations.at(size_t(prefill_slots[req])),
                std::move(req_rows[req]), std::move(req_weights[req])
            });
        }

        // Kick off Bank 0 transient upload on upload_thread right away so H2D staging overlaps setup & residents.
        bool staged_in_flight = false;
        int cur_bank = 0;
        if (!prefill_transient.empty() && prefill_transient_banks >= 2 && prefill_transient_bank_slots >= 1) {
            start_prefill_stage(0, 0, row_limit, &fmt, &req_rows, &req_weights);
            staged_in_flight = true;
        }

        std::string local_failure;
        // One-time per-layer GPU setup: upload X_all, optional post_norm, and asynchronously zero device accumulator.
        if (n_active > 0) {
            try {
                if (gpu_gather_ready) {
                    const auto x_up_start = clock_type::now();
                    const size_t x_bytes = size_t(acc_rows) * size_t(latent) * sizeof(float);
                    if (prefill_input_in_pinned && prefill_pinned_buf) {
                        ggml_tensor x_blob = {};
                        x_blob.type = GGML_TYPE_I8;
                        x_blob.ne[0] = int64_t(x_bytes); x_blob.ne[1] = 1; x_blob.ne[2] = 1; x_blob.ne[3] = 1;
                        x_blob.nb[0] = 1; x_blob.nb[1] = x_bytes; x_blob.nb[2] = x_bytes; x_blob.nb[3] = x_bytes;
                        char * x_base = static_cast<char *>(ggml_backend_buffer_get_base(prefill_x_buf));
                        if (ggml_backend_tensor_alloc(prefill_x_buf, &x_blob, x_base) != GGML_STATUS_SUCCESS) {
                            throw std::runtime_error("Vulkan VRAM tier cannot bind prefill X upload tensor");
                        }
                        ggml_backend_tensor_set_async(backend, &x_blob, in_buf_ptr, 0, x_bytes);
                    } else {
                        write_buffer(prefill_x_buf, 0, in_buf_ptr, x_bytes);
                    }
                    const double x_up_us = micros(x_up_start);
                    prefill_job_stats.engine_overhead_us += x_up_us;
                    prefill_x_up_us_total += x_up_us;
                }
                if ((gpu_acc_ready || gpu_post_ready) && !prefill_post_norm.empty()) {
                    const auto n_up_start = clock_type::now();
                    write_buffer(prefill_norm_buf, 0, prefill_post_norm.data(),
                        size_t(latent) * sizeof(float));
                    const double n_up_us = micros(n_up_start);
                    prefill_job_stats.engine_overhead_us += n_up_us;
                    prefill_x_up_us_total += n_up_us;
                }
                if (gpu_acc_ready) {
                    const size_t acc_bytes = size_t(acc_rows) * size_t(latent) * sizeof(float);
                    if (!vk_prefill_zero_async(backend, prefill_acc_buf, 0, acc_bytes)) {
                        throw std::runtime_error("Vulkan VRAM tier cannot zero prefill GPU accumulator");
                    }
                }
            } catch (const std::exception & e) {
                local_failure = e.what();
            }
        }

        // 1. Resident VRAM hits (already in VRAM, zero upload, batched for low submit overhead).
        for (size_t i = 0; i < residents.size() && local_failure.empty();) {
            try {
                if (residents[i].rows.size() > row_limit) {
                    run_single_job_chunked(residents[i], fit, gpu_gather_ready, gpu_acc_ready, gpu_post_ready, acc_rows);
                    ++i;
                    continue;
                }
                size_t count = 1, total_rows = residents[i].rows.size();
                while (i + count < residents.size() && count < prefill_resident_batch_experts) {
                    if (total_rows + residents[i + count].rows.size() > row_limit) { break; }
                    total_rows += residents[i + count].rows.size();
                    ++count;
                }
                std::vector<size_t> starts(count, 0), counts(count);
                for (size_t k = 0; k < count; ++k) { counts[k] = residents[i + k].rows.size(); }
                run_prefill_batch(&residents[i], count, starts.data(), counts.data(), fit,
                    gpu_gather_ready, gpu_acc_ready, gpu_post_ready, acc_rows);
                i += count;
            } catch (const std::exception & e) {
                local_failure = e.what();
            }
        }

        // 2. Transient experts: ping-pong Bank 0 / Bank 1 between upload_thread and worker.
        while (staged_in_flight) {
            std::vector<prefill_expert_job> tjobs;
            size_t consumed = 0;
            std::string stage_err;
            double stage_read_wait_us = 0.0;
            const auto wait_start = clock_type::now();
            wait_prefill_stage(tjobs, consumed, stage_err, stage_read_wait_us);
            const double wait_wall_us = micros(wait_start);
            prefill_job_stats.transient_wait_us += std::max(0.0, wait_wall_us - stage_read_wait_us);
            staged_in_flight = false;
            if (!stage_err.empty() && local_failure.empty()) { local_failure = std::move(stage_err); }
            next += consumed;

            // Immediately start uploading the next batch into the alternate bank while worker computes cur_bank.
            if (local_failure.empty() && next < prefill_transient.size()) {
                start_prefill_stage(cur_bank ^ 1, next, row_limit, &fmt, &req_rows, &req_weights);
                staged_in_flight = true;
            }

            if (local_failure.empty() && !tjobs.empty()) {
                try {
                    if (tjobs.size() == 1 && tjobs[0].rows.size() > row_limit) {
                        run_single_job_chunked(tjobs[0], fit, gpu_gather_ready, gpu_acc_ready, gpu_post_ready, acc_rows);
                    } else {
                        std::vector<size_t> starts(tjobs.size(), 0), counts(tjobs.size());
                        for (size_t k = 0; k < tjobs.size(); ++k) { counts[k] = tjobs[k].rows.size(); }
                        run_prefill_batch(tjobs.data(), tjobs.size(), starts.data(), counts.data(), fit,
                            gpu_gather_ready, gpu_acc_ready, gpu_post_ready, acc_rows);
                    }
                } catch (const std::exception & e) {
                    if (local_failure.empty()) { local_failure = e.what(); }
                }
            }
            cur_bank ^= 1;
        }

        // Drain any remaining SSD ring credits on failure so streaming reader never stalls.
        for (; next < prefill_transient.size(); ++next) {
            const auto & item = prefill_transient[next];
            if (item.stage) {
                (void) item.stage(item.stage_context, item.request_index, 0);
                item.stage(item.stage_context, item.request_index, 1);
            }
        }

        // Single per-layer D2H readback of the accumulated [latent, acc_rows] GPU buffer.
        // read_buffer() with a pinned host destination uses zero-copy DMA on the Vulkan
        // transfer queue (faster than compute-queue get_tensor_async on discrete GPUs).
        if (gpu_acc_ready && local_failure.empty() && n_active > 0) {
            try {
                const auto d2h_start = clock_type::now();
                const size_t acc_bytes = size_t(acc_rows) * size_t(latent) * sizeof(float);
                float * host_acc = prefill_acc_host_ptr(acc_bytes);
                ggml_backend_synchronize(backend);
                read_buffer(prefill_acc_buf, 0, host_acc, acc_bytes);
                const double d2h_us = micros(d2h_start);
                prefill_job_stats.engine_overhead_us += d2h_us;
                prefill_d2h_us_total += d2h_us;
                prefill_used_gpu_acc = true;
                prefill_acc_compact = compact;
            } catch (const std::exception & e) {
                local_failure = e.what();
            }
        } else if (!local_failure.empty() && backend) {
            ggml_backend_synchronize(backend);
        }

        double fixed = 0.0, route_slope = 0.0;
        fit.line(fixed, route_slope);
        if (prefill_job_stats.gpu_fit_experts > 0.0) {
            prefill_job_stats.gpu_fit_us = fixed * prefill_job_stats.gpu_fit_experts +
                                           route_slope * prefill_job_stats.gpu_fit_routes;
            prefill_job_stats.gpu_fit_route_us = fixed * prefill_job_stats.gpu_fit_routes +
                                                 route_slope * prefill_job_stats.gpu_fit_routes_sq;
        }
        prefill_job_stats.total_worker_us = micros(worker_start);
        if (!local_failure.empty()) { throw std::runtime_error(local_failure); }
    }

    // ---- Background Threads ----

    void copy_upload_job(const upload_job & job) {
        const auto start = clock_type::now();
        upload_roles(job.loc, *job.fmt, job.data);
        const double us = micros(start);
        const size_t bytes = moved_bytes(*job.fmt);
        std::lock_guard<std::mutex> lock(mutex);
        ++uploads;
        upload_bytes += bytes;
        if (job.borrow) { ++borrowed_uploads; }
        upload_us += us;
        upload_us_per_expert = upload_us_per_expert > 0.0 ? 0.9 * upload_us_per_expert + 0.1 * us : us;
        pageable_copies.add(double(bytes) / 1e6, us);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock, [&] {
                return decode_queued || prefill_queued || !upload_jobs.empty() || stopping;
            });
            if (stopping) { return; }
            const bool run_dec = decode_queued;
            const bool run_pre = !run_dec && prefill_queued;
            upload_job up = {};
            const bool run_up = !run_dec && !run_pre && !upload_jobs.empty();
            if (run_dec) { decode_queued = false; }
            else if (run_pre) { prefill_queued = false; }
            else if (run_up) { up = upload_jobs.front(); upload_jobs.pop_front(); }
            lock.unlock();

            std::string err;
            try {
                if (run_dec) { run_decode_worker(); }
                else if (run_pre) { run_prefill_worker(); }
                else if (run_up) { copy_upload_job(up); }
            } catch (const std::exception & e) {
                err = e.what();
            }

            lock.lock();
            if (!err.empty() && failure.empty()) { failure = std::move(err); }
            if (!decode_queued && !prefill_queued && upload_jobs.empty()) {
                done = true;
                cv.notify_all();
            }
        }
    }

    void upload_loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            auto next_deferred = std::find_if(deferred.begin(), deferred.end(),
                [](const deferred_job & d) { return !d.started && !d.aborted; });
            upload_cv.wait(lock, [&] {
                next_deferred = std::find_if(deferred.begin(), deferred.end(),
                    [](const deferred_job & d) { return !d.started && !d.aborted; });
                const bool stage_ready = prefill_stage.active && !prefill_stage.claimed;
                return stopping || stage_ready || next_deferred != deferred.end();
            });
            if (stopping) { return; }

            const bool stage_ready = prefill_stage.active && !prefill_stage.claimed;
            if (stage_ready) {
                prefill_stage.claimed = true;
                const int bank = prefill_stage.bank;
                const size_t start_index = prefill_stage.start_index;
                const size_t row_limit = prefill_stage.row_limit;
                const expert_format & fmt = *prefill_stage.fmt;
                auto & req_rows = *prefill_stage.req_rows;
                auto & req_weights = *prefill_stage.req_weights;
                lock.unlock();

                std::vector<prefill_expert_job> jobs_out;
                size_t consumed = 0;
                double read_wait = 0.0, up_us = 0.0, ram_us_v = 0.0, ssd_us_v = 0.0;
                uint64_t up_bytes = 0, ram_bytes = 0, ssd_bytes = 0;
                std::string err;
                try {
                    run_prefill_stage_unlocked(bank, start_index, row_limit, fmt,
                        req_rows, req_weights, jobs_out, consumed, read_wait,
                        up_bytes, up_us, ram_bytes, ram_us_v, ssd_bytes, ssd_us_v, err);
                } catch (const std::exception & e) {
                    if (err.empty()) { err = e.what(); }
                }

                lock.lock();
                prefill_stage.jobs = std::move(jobs_out);
                prefill_stage.consumed = consumed;
                prefill_stage.read_wait_us = read_wait;
                prefill_stage.upload_bytes = up_bytes;
                prefill_stage.upload_us = up_us;
                prefill_stage.ram_upload_bytes = ram_bytes;
                prefill_stage.ram_upload_us = ram_us_v;
                prefill_stage.ssd_upload_bytes = ssd_bytes;
                prefill_stage.ssd_upload_us = ssd_us_v;
                prefill_stage.error = std::move(err);
                prefill_stage.done = true;
                cv.notify_all();
                continue;
            }

            if (next_deferred != deferred.end()) {
                next_deferred->started = true;
                const uint64_t id = next_deferred->id;
                const slot_location loc = next_deferred->loc;
                const void * data[3] = { next_deferred->data[0], next_deferred->data[1], next_deferred->data[2] };
                const expert_format * fmt = next_deferred->fmt;
                lock.unlock();

                std::string err;
                double us = 0.0;
                const size_t bytes = moved_bytes(*fmt);
                try {
                    const auto start = clock_type::now();
                    upload_roles(loc, *fmt, data);
                    us = micros(start);
                } catch (const std::exception & e) {
                    err = e.what();
                }

                lock.lock();
                if (!err.empty() && failure.empty()) { failure = std::move(err); }
                if (err.empty()) {
                    ++uploads;
                    ++borrowed_uploads;
                    upload_bytes += bytes;
                    upload_us += us;
                    upload_us_per_expert = upload_us_per_expert > 0.0
                        ? 0.9 * upload_us_per_expert + 0.1 * us
                        : us;
                    pageable_copies.add(double(bytes) / 1e6, us);
                }
                for (auto & d : deferred) {
                    if (d.id == id) { d.completed = true; break; }
                }
                cv.notify_all();
            }
        }
    }

    // Dedicated host-seed uploader: never calls item.stage(..., 0) or waits on
    // worker/upload_thread, guaranteeing bounded progress for CPU seed_wait().
    void seed_loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            seed_cv.wait(lock, [&] { return stopping || !seed_jobs.empty(); });
            if (stopping) { return; }
            seed_job sj = seed_jobs.front();
            seed_jobs.pop_front();
            seed_running = true;
            lock.unlock();

            std::string err;
            try {
                upload_roles(sj.loc, *sj.fmt, sj.data);
            } catch (const std::exception & e) {
                err = e.what();
            }

            lock.lock();
            if (!err.empty() && failure.empty()) { failure = std::move(err); }
            if (sj.request >= 0 && size_t(sj.request) < sink_seed_pending.size()) {
                sink_seed_pending[size_t(sj.request)] = 0;
            }
            seed_running = false;
            cv.notify_all();
        }
    }

    // ---- Adaptive Admission Pricing ----

    void update_admission() {
        if (!table || !adaptive_admission) { return; }
        double r_us = 0, d_us = 0, res_us = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            r_us = ram_us; d_us = drive_us; res_us = resident_us_per_expert;
        }
        if (!(res_us > 0.0) || (!(r_us > 0.0) && !(d_us > 0.0))) { return; }
        if (r_us > 0.0 && d_us > 0.0 && r_us > d_us) { r_us = d_us; }
        const double ram_save = r_us > 0.0 ? std::max(0.0, r_us - res_us) : 0.0;
        const double drv_save = d_us > 0.0 ? std::max(0.0, d_us - res_us) : ram_save;
        table->ram_saving = ram_save;
        table->drive_saving = drv_save;
        table->candidate_saving = r_us > 0.0 ? ram_save : drv_save;
        ++admission_updates;
    }

    // ---- Prefill Seeding ----

    void demote_victim(int slot, const ssd_vram_request & victim, const ssd_vram_request * promoted) {
        if (!ram_demote || poisoned || slot < 0 || !table) { return; }
        if (size_t(slot) >= slot_locations.size() || size_t(slot) >= table->slots.size()) { return; }
        if (ram_holds && ram_holds(ram_holds_arg, victim.layer, victim.expert)) { return; }
        const expert_format * vf = format_of(victim.layer);
        if (!vf) { return; }
        for (int role = 0; role < 3; ++role) {
            if (victim.role[role].bytes != vf->payload[role]) { return; }
        }
        struct copy_ctx {
            vk_tier * self;
            size_t slot;
            const expert_format * fmt;
        } ctx{ this, size_t(slot), vf };
        auto copy_d2h = [](void * arg, void * up, void * gate, void * down) -> int {
            auto * c = static_cast<copy_ctx *>(arg);
            if (!up || !gate || !down) { return 0; }
            void * dst[3] = { up, gate, down };
            try {
                if (c->slot >= c->self->slot_locations.size()) { return 0; }
                const slot_location & loc = c->self->slot_locations[c->slot];
                if (!loc.buffer) { return 0; }
                for (int r = 0; r < 3; ++r) {
                    read_buffer(loc.buffer, loc.offset + c->fmt->role_offset[r], dst[r], c->fmt->payload[r]);
                }
                return 1;
            } catch (...) { return 0; }
        };
        ++demotions_attempted;
        if (ram_demote(ram_demote_arg, &victim, promoted, copy_d2h, &ctx)) { ++demotions_saved; }
    }

    void plan_sink_seeds(const ssd_vram_request * r, int count, const std::vector<int32_t> & routes) {
        sink_seed_slot.assign(size_t(count), -1);
        sink_seed_pending.assign(size_t(count), 0);
        if (!count || routes.size() != size_t(count) || !table) { return; }
        struct seed_demotion { int slot; ssd_vram_request victim; };
        std::vector<seed_demotion> demotions;
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            const int layer = r[0].layer;
            if (poisoned || !has_storage() || is_homed(layer) ||
                    std::find(table->pool_layers.begin(), table->pool_layers.end(), layer) == table->pool_layers.end()) {
                return;
            }
            if (seed_plan_generation != prompt_count) {
                seed_plan_generation = prompt_count;
                seed_planned.clear();
                seed_swap_bytes_used = 0;
            }
            if (!seed_planned.insert(layer).second) { return; }
            size_t left = 0, total_class = 0;
            const uint8_t cls = table->class_of(layer);
            for (int id : table->pool_layers) {
                if (is_homed(id) || table->class_of(id) != cls) { continue; }
                ++total_class;
                left += (id == layer || !seed_planned.count(id));
            }
            const expert_format * lf = format_of(layer);
            const uint64_t xfer_bytes = lf ? uint64_t(moved_bytes(*lf)) : uint64_t(class_bytes[cls]);
            const auto planned = table->plan_layer_seeds(
                r, routes.data(), size_t(count), left, total_class, prompt_count > 1, xfer_bytes, seed_swap_bytes_used);
            for (const auto & p : planned) {
                seeds.push_back({ p.slot, r[size_t(p.request_index)], 0 });
                sink_seed_slot[size_t(p.request_index)] = p.slot;
                if (p.swapped) { ++seeds_swapped; }
                if (p.has_evicted) { demotions.push_back({ p.slot, p.evicted }); }
            }
            seeds_planned += planned.size();
        }
        for (const auto & d : demotions) { demote_victim(d.slot, d.victim, nullptr); }
    }

    pending_seed * sink_seed(int32_t request) {
        if (request < 0 || size_t(request) >= sink_seed_slot.size() || sink_seed_slot[size_t(request)] < 0) {
            return nullptr;
        }
        for (auto it = seeds.rbegin(); it != seeds.rend(); ++it) {
            if (it->slot == sink_seed_slot[size_t(request)]) {
                return it->roles == 7 ? nullptr : &*it;
            }
        }
        return nullptr;
    }

    void seed_from_host(int32_t request, const void * const * data) {
        for (int r = 0; r < 3; ++r) {
            if (!data[r]) { throw std::runtime_error("null Vulkan VRAM seed payload"); }
        }
        const expert_format & fmt = now();
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending_seed * s = sink_seed(request);
            if (!s) { return; }
            if (!failure.empty()) { throw std::runtime_error(failure); }
            sink_seed_pending[size_t(request)] = 1;
            seed_jobs.push_back({ request, slot_locations.at(size_t(s->slot)), { data[0], data[1], data[2] }, &fmt });
            s->roles = 7;
            seed_copies += 3;
            seed_bytes += moved_bytes(fmt);
        }
        seed_cv.notify_one();
    }

    void wait_host_seed(int32_t request) {
        if (request < 0 || size_t(request) >= sink_seed_pending.size()) { return; }
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return !sink_seed_pending[size_t(request)] || stopping; });
        if (!failure.empty()) { throw std::runtime_error(failure); }
    }

    // ---- Public Tier Lifecycle & ABI Methods ----

    void reserve() {
        if (table || has_storage() || active_priority.empty()) { return; }
        if (!(budget == automatic_budget && elastic_requested && configuration.global && keep_across_requests)) {
            return;
        }
        growth_deferred = true;
        initialize_format(active_priority.front(), true);
        if (!table || !elastic_active) { growth_deferred = false; }
    }

    size_t preload_slots() {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (!table || !has_storage() || poisoned || active || prefill_live) { return 0; }
        if (elastic_active && growth_deferred && settled) { grow_decode_locked(); }
        return table->empty_slots();
    }

    bool preload(const ssd_vram_request & r, const void * const * data) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        if (!table || !has_storage() || poisoned || active || prefill_live ||
                is_homed(r.layer) || size_t(r.layer) >= table->layers.size()) {
            return false;
        }
        const expert_format * x = format_of(r.layer);
        if (!x) { return false; }
        static const char * const refused = "preloaded expert has another layout than its layer's format";
        for (int role = 0; role < 3; ++role) {
            if (!data[role]) { throw std::runtime_error(refused); }
        }
        check_roles(size_t(x - formats.data()), r.role, refused);
        const int slot = table->reserve_preload(r);
        if (slot < 0) { return false; }
        try {
            upload_roles(slot_locations.at(size_t(slot)), *x, data);
        } catch (...) {
            table->cancel_upload(size_t(slot), r);
            throw;
        }
        table->publish_cold_prefill(size_t(slot), r);
        return true;
    }

    void reserve_prefill_engine(int ntokens) {
        if (ntokens < 1) { throw std::runtime_error("invalid Vulkan grouped prefill engine reserve"); }
        prefill_wanted_rows = ntokens;
        if (backend_ready) { reserve_prefill_buffers(ntokens); }
    }

    void reserve_prefill_pass(int ntokens) {
        if (ntokens < 0) { throw std::runtime_error("invalid Vulkan grouped prefill pass reserve"); }
        if (ntokens == 0) {
            prefill_wanted_rows = 0;
            drain();
            free_prefill_buffers();
            return;
        }
        if (prefill_reserved_rows > std::min(ntokens, prefill_max_chunk_rows) ||
                prefill_x_rows > std::min(ntokens, prefill_x_max_rows) ||
                prefill_acc_rows > std::min(ntokens, prefill_acc_max_rows)) {
            drain();
            free_prefill_buffers();
        }
        prefill_wanted_rows = ntokens;
        if (!formats.empty()) {
            if (!backend_ready) {
                initialize_format(active_priority.empty() ? priority.front() : active_priority.front(), false);
            }
            reserve_prefill_buffers(ntokens);
        }
    }

    void phase_complete(bool decode) {
        if (decode) {
            prefill_transient_phase = false;
            prompt_open = false;
            drain();
            free_prefill_buffers();
        }
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        reclaimer_armed = false;
        init_deferred = false;
        if (decode && table) { publish_seeds(); }
        if (!elastic_active) { return; }
        if (decode && adopt_next_decode && !have_token) { decode_growth_done = false; }
        if (decode && !decode_growth_done) {
            grow_decode_locked();
        } else {
            size_t free_bytes = 0, total = 0;
            mem_info(&free_bytes, &total);
            GGML_LOG_INFO("[ssd_vram_elastic] event=prefill_disarmed generation=%llu policy=%s "
                "free_before=%zu free_after=%zu slots_before=%zu slots_after=%zu "
                "actual_reactive_blocks=%llu base_blocks_reclaimed=%llu allocation_retries=%llu blocks=%zu\n",
                (unsigned long long) phase_generation, elastic_demand_reclaim ? "demand" : "base",
                phase_free_before, free_bytes, phase_slots_before, slot_locations.size(),
                (unsigned long long) (reactive_blocks - phase_reactive_start),
                (unsigned long long) (base_blocks_reclaimed - phase_base_reclaimed_start),
                (unsigned long long) phase_reclaim_requests, blocks.size());
        }
    }

    void release() {
        drain();
        drain_deferred();
        drain_seeds();
        free_prefill_buffers();
        {
            std::lock_guard<std::mutex> lock(mutex);
            deferred.clear();
            seed_jobs.clear();
            prefill_launched = false;
            decode_launched = false;
        }
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            reclaimer_armed = false;
            cancel_seeds();
            seed_planned.clear();
            seed_plan_generation = UINT64_MAX;
            if (table) { table->abort(); }
            if (!blocks.empty()) { free_last_blocks(blocks.size(), "release", false); }
            table.reset();
            elastic_active = false;
            decode_growth_done = false;
            base_slots = max_slots = 0;
            slot_locations.clear();
            saved_heat.clear();
            saved_heat_step = 0;
            if (homed_dirty) {
                rebuild_active_priority();
                homed_dirty = false;
            }
            growth_deferred = settled = false;
            settle_free = SIZE_MAX;
            init_deferred = false;
        }
        capacity_bytes = 0;
        have_token = false;
        failure.clear();
        active = false;
        pending_uploads.clear();
        adopt_next_decode = false;
        prefill_live = false;
        prefill_input_in_pinned = false;
        prefill_used_gpu_acc = false;
        prefill_acc_compact = false;
        prefill_generation = 0;
        prefill_slots.clear();
        prefill_input.clear();
        prefill_routes.clear();
        prefill_weights.clear();
        prefill_transient.clear();
        prefill_active_tokens.clear();
        prefill_accumulator.clear();
        prefill_touched.clear();
        prefill_job_stats = {};
        decode_input_rows.clear();
        decode_groups.clear();
    }

    void begin(uint64_t e, uint64_t t, bool decode) {
        prefill_transient_phase = !decode;
        if (!decode) { init_deferred = false; }
        const bool new_prompt = !decode && !prompt_open;
        prompt_count += new_prompt;
        prompt_open = !decode;
        if (homed_dirty && table) {
            drain();
            drain_deferred();
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if (homed_dirty && quiescent() && deferred_empty()) { release_table_locked(); }
        }
        if (!decode && keep_across_requests && has_storage()) {
            drain();
            drain_deferred();
            if (failure.empty()) {
                have_token = false;
                active = false;
                if (table) {
                    std::lock_guard<std::mutex> lock(lifecycle_mutex);
                    publish_seeds();
                    if (new_prompt) { seeds_released += table->release_unused_seeds(); }
                }
                if (elastic_active && growth_deferred && settled) {
                    std::lock_guard<std::mutex> lock(lifecycle_mutex);
                    grow_decode_locked();
                }
                settle_free = SIZE_MAX;
                if (elastic_active) { prepare_prefill_reclaim(); }
                return;
            }
            report("phase_release");
            release();
        }
        if (decode && adopt_next_decode && has_storage() && !have_token) {
            arena_epoch = e;
        }
        if (!decode || (have_token && epoch != e) || (decode && has_storage() && arena_epoch != e)) {
            if (has_storage()) { report("phase_release"); }
            release();
        }
        if (decode && table && !seeds.empty()) {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            publish_seeds();
        }
        const bool next_token = decode && (!have_token || epoch != e || token != t);
        if (next_token) {
            if (table) { table->next_token(); }
            have_token = true;
        }
        epoch = e;
        token = t;
        active = decode;
        if (next_token) {
            watermark_tick();
            update_admission();
        }
        if (decode) { adopt_next_decode = false; }
    }

    // ---- Decode Format API ----

    void prepare_format(const ssd_vram_request * r, int count, int * slots, int counted = -1) {
        if (count < 0 || count > (counted < 0 ? 16 : 256) || counted > count || (count && (!r || !slots))) {
            throw std::runtime_error("Vulkan VRAM request count");
        }
        if (count) { std::fill(slots, slots + count, -1); }
        if (!active || !count) { return; }
        if (is_homed(r[0].layer)) { cpu_requests += size_t(count); return; }
        if (homed_dirty && table) {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if (homed_dirty && quiescent() && deferred_empty()) { release_table_locked(); }
        }
        initialize_format(r[0].layer, true);
        if (!table || size_t(r[0].layer) >= table->layers.size()) { cpu_requests += size_t(count); return; }
        for (int j = 0; j < count; ++j) {
            if (!std::isfinite(r[j].weight) || r[j].weight < 0.0f) {
                throw std::runtime_error("Vulkan VRAM routing weight");
            }
            if (r[j].layer != r[0].layer) {
                throw std::runtime_error("Vulkan VRAM requests span more than one layer");
            }
            check_roles(cur, r[j].role, "Vulkan VRAM role bytes are not the layout's");
        }
        table->prepare(r, size_t(count), UINT32_MAX, counted < 0 ? SIZE_MAX : size_t(counted));
        std::copy(table->hits.begin(), table->hits.end(), slots);
        if (ram_demote) {
            for (size_t j = 0; j < table->admissions.size(); ++j) {
                if (table->admissions[j] >= 0 && j < table->has_evicted.size() && table->has_evicted[j]) {
                    demote_victim(table->admissions[j], table->evicted[j], &r[j]);
                }
            }
        }
        for (int slot : table->hits) {
            gpu_hits += slot >= 0;
            cpu_requests += slot < 0;
        }
    }

    void launch_activation(const void * q, size_t bytes, const ssd_vram_activation * a) {
        if (!active || !table || !table->in_flight) { return; }
        if (!backend_ready || !q || !a) { throw std::runtime_error("Vulkan VRAM launch without format"); }
        if (bytes != size_t(latent) * sizeof(float)) { throw std::runtime_error("Vulkan VRAM input bytes"); }
        if (a->kind != SSD_VRAM_ACTIVATION_SITU && a->kind != SSD_VRAM_ACTIVATION_SWIGLU_CLAMP &&
                a->kind != SSD_VRAM_ACTIVATION_SWIGLU) {
            throw std::runtime_error("Vulkan VRAM activation kind");
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!done || decode_launched) { throw std::runtime_error("Vulkan GPU decode job already outstanding"); }
            failure.clear();
        }
        decode_groups.clear();
        decode_input_rows.assign(static_cast<const float *>(q), static_cast<const float *>(q) + latent);
        decode_activation = *a;

        for (size_t j = 0; j < table->hits.size(); ++j) {
            const int slot = table->hits[j];
            if (slot < 0) { continue; }
            decode_groups.push_back({ slot, { 0 }, { j }, { table->requests[j].weight } });
        }
        if (decode_groups.empty()) { return; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            decode_launched = true;
            decode_queued = true;
            done = false;
        }
        cv.notify_all();
    }

    void launch_rows(const void * q, size_t stride_bytes, const int32_t * request, const int32_t * row,
                     const float * weight, int routes, const ssd_vram_activation * a) {
        if (!active || !table || !table->in_flight) { return; }
        if (!backend_ready || !q || !a || routes < 0 || (routes && (!request || !row || !weight))) {
            throw std::runtime_error("Vulkan VRAM row launch without format");
        }
        if (stride_bytes < size_t(latent) * sizeof(float)) {
            throw std::runtime_error("Vulkan VRAM input stride");
        }
        if (a->kind != SSD_VRAM_ACTIVATION_SITU && a->kind != SSD_VRAM_ACTIVATION_SWIGLU_CLAMP &&
                a->kind != SSD_VRAM_ACTIVATION_SWIGLU) {
            throw std::runtime_error("Vulkan VRAM activation kind");
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!done || decode_launched) { throw std::runtime_error("Vulkan GPU decode job already outstanding"); }
            failure.clear();
        }
        decode_groups.clear();
        decode_input_rows.clear();
        decode_activation = *a;

        // Compact unique input rows and group resident routes by VRAM slot.
        std::vector<int32_t> unique_rows;
        std::vector<int>     group_of_slot;
        size_t resident_count = 0;
        for (int k = 0; k < routes; ++k) {
            if (request[k] < 0 || size_t(request[k]) >= table->hits.size() || row[k] < 0 ||
                    (k && row[k] < row[k - 1]) || !std::isfinite(weight[k]) || weight[k] < 0.0f) {
                throw std::runtime_error("invalid Vulkan VRAM decode route");
            }
            const int slot = table->hits[size_t(request[k])];
            if (slot < 0) { continue; }
            ++resident_count;
            if (resident_count > decode_resident_batch_max) {
                throw std::runtime_error("Vulkan VRAM decode step route count exceeds 256");
            }
            if (unique_rows.empty() || unique_rows.back() != row[k]) {
                unique_rows.push_back(row[k]);
                const float * src = reinterpret_cast<const float *>(
                    static_cast<const uint8_t *>(q) + size_t(row[k]) * stride_bytes);
                decode_input_rows.insert(decode_input_rows.end(), src, src + latent);
            }
            const int32_t compact_row = int32_t(unique_rows.size() - 1);
            if (size_t(slot) >= group_of_slot.size()) { group_of_slot.resize(size_t(slot) + 1, -1); }
            int & gidx = group_of_slot[size_t(slot)];
            if (gidx < 0) {
                gidx = int(decode_groups.size());
                decode_groups.push_back({ slot, {}, {}, {} });
            }
            auto & g = decode_groups[size_t(gidx)];
            g.input_rows.push_back(compact_row);
            g.out_rows.push_back(size_t(k));
            g.weights.push_back(weight[k]);
        }
        if (decode_groups.empty()) { return; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            decode_launched = true;
            decode_queued = true;
            done = false;
        }
        cv.notify_all();
    }

    void admit(const ssd_vram_request & r, const void * const * data, bool borrow) {
        if (!active || !table || !table->in_flight) { return; }
        for (size_t j = 0; j < table->admissions.size(); ++j) {
            const int slot = table->admissions[j];
            if (slot < 0 || table->slots[size_t(slot)].valid || table->slots[size_t(slot)].uploading ||
                    std::find(pending_uploads.begin(), pending_uploads.end(), j) != pending_uploads.end() ||
                    !vram_slot_table::same(r, table->requests[j])) {
                continue;
            }
            for (int i = 0; i < 3; ++i) {
                if (!data[i]) { throw std::runtime_error("null Vulkan VRAM admission source"); }
            }
            upload_job job{ j, slot, slot_locations.at(size_t(slot)), { data[0], data[1], data[2] }, borrow, &now() };
            if (async_upload) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!failure.empty()) { throw std::runtime_error(failure); }
                    upload_jobs.push_back(job);
                    pending_uploads.push_back(j);
                    done = false;
                }
                cv.notify_all();
                if (!borrow) {
                    drain();
                    if (!failure.empty()) { throw std::runtime_error(failure); }
                }
            } else {
                copy_upload_job(job);
                if (borrow) { pending_uploads.push_back(j); }
                else { table->publish(j); }
            }
            break;
        }
    }

    void finish(float * output, size_t row_stride) {
        if (!active || !table || !table->in_flight) { return; }
        drain();
        if (!failure.empty()) { throw std::runtime_error(failure); }
        for (size_t j : pending_uploads) { table->publish(j); }
        pending_uploads.clear();
        if (decode_launched && !decode_groups.empty()) {
            if (!output || row_stride < size_t(latent)) {
                throw std::runtime_error("Vulkan VRAM output geometry");
            }
            const uint8_t * host_out = decode_out_host_ptr(0);
            for (size_t i = 0; i < decode_groups.size(); ++i) {
                const auto & g = decode_groups[i];
                const float * rows = reinterpret_cast<const float *>(
                    host_out + decode_group_out_offsets[i]);
                for (size_t r = 0; r < g.out_rows.size(); ++r) {
                    const size_t out_row = g.out_rows[r];
                    const float weight = g.weights[r];
                    const float * src = rows + r * size_t(latent);
                    float * dst = output + out_row * row_stride;
                    for (int c = 0; c < latent; ++c) {
                        dst[c] = src[c] * weight;
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            decode_launched = false;
        }
        decode_groups.clear();
        table->finish();
    }

    // ---- Grouped Prefill API ----

    void prepare_prefill(const ssd_vram_request * r, int count, int * slots) {
        if (count < 0 || (count && (!r || !slots)) || count > n_experts) {
            throw std::runtime_error("invalid Vulkan grouped-prefill request union");
        }
        if (count) { std::fill(slots, slots + count, -1); }
        std::vector<int32_t> seed_routes;
        seed_routes.swap(sink_seed_routes);
        sink_seed_slot.clear();
        sink_seed_pending.clear();
        if (prefill_live || prefill_queued || active || have_token) {
            throw std::runtime_error("Vulkan grouped prefill outside a retained prefill phase");
        }
        if (!keep_across_requests || !count) { return; }
        if (growth_deferred) { observe_settle(); }
        if (!has_storage() || !table || !backend_ready) {
            initialize_format(r[0].layer, false);
        } else {
            select(r[0].layer);
        }
        for (int j = 0; j < count; ++j) {
            if (r[j].layer != r[0].layer || r[j].expert < 0 || r[j].expert >= n_experts) {
                throw std::runtime_error("invalid Vulkan grouped-prefill expert key");
            }
            check_roles(cur, r[j].role, "Vulkan grouped-prefill role bytes are not the layout's");
        }
        if (prefill_wanted_rows > 0 &&
                (prefill_reserved_rows < std::min(prefill_wanted_rows, prefill_max_chunk_rows) ||
                 (gpu_prefill_gather_ok && prefill_x_buf && prefill_x_rows < std::min(prefill_wanted_rows, prefill_x_max_rows)) ||
                 (prefill_acc_buf && prefill_acc_rows < std::min(prefill_wanted_rows, prefill_acc_max_rows)))) {
            reserve_prefill_buffers(prefill_wanted_rows);
        }
        prefill_slots.resize(size_t(count));
        if (!table || is_homed(r[0].layer) || size_t(r[0].layer) >= table->layers.size()) {
            std::fill(prefill_slots.begin(), prefill_slots.end(), -1);
            cpu_requests += size_t(count);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            table->adopt_preloaded(r, size_t(count));
        }
        plan_sink_seeds(r, count, seed_routes);
        prefill_generation = table->acquire_slots(r, size_t(count), prefill_slots.data());
        std::copy(prefill_slots.begin(), prefill_slots.end(), slots);
        const size_t hits = size_t(std::count_if(prefill_slots.begin(), prefill_slots.end(),
            [](int s) { return s >= 0; }));
        gpu_hits += hits;
        cpu_requests += size_t(count) - hits;
        if (!hits) {
            table->release_ready(prefill_generation);
            prefill_generation = 0;
            return;
        }
        prefill_live = true;
    }

    int transient_prefill_available() const {
        return backend_ready && (prefill_in_buf || (gpu_prefill_gather_ok && prefill_x_buf)) &&
               prefill_work_buf && prefill_out_buf &&
               prefill_transient_buf && prefill_transient_slots >= 2 &&
               prefill_transient_banks >= 2 && prefill_transient_bank_slots >= 1;
    }

    void lane(ssd_vram_prefill_lane & l) const {
        l = {};
        if (!backend_ready || formats.empty() || !formats.at(cur).usable) { return; }
        l.engine = SSD_VRAM_PREFILL_ENGINE_BATCHED;
        l.in_place = 0;
        l.post_norm = 1;
        l.vector_tokens = vector_tokens;
        l.route_bytes = sizeof(int32_t) + sizeof(float);
        l.token_bytes = uint64_t(latent) * sizeof(float);
        l.output_bytes = uint64_t(latent) * sizeof(float);
        l.fixed_bytes = prefill_transient_bytes;
        l.bytes_per_token = uint64_t(2 * latent) * sizeof(float);
    }

    void launch_prefill(const void * q, size_t input_stride, const int32_t * routes, const float * weights,
                        int nslots, int ntokens, const ssd_vram_prefill_transient * transient,
                        int transient_count, const ssd_vram_prefill_launch * options) {
        if (transient_count < 0 || (transient_count && !transient)) {
            throw std::runtime_error("invalid Vulkan grouped-prefill transient list");
        }
        if (!prefill_live && !transient_count) { return; }
        if (!q || !routes || !weights || !options || nslots < 0 || nslots > 16 || ntokens < 1 ||
                (nslots && ntokens > std::numeric_limits<int>::max() / nslots)) {
            throw std::runtime_error("invalid Vulkan grouped-prefill launch");
        }
        const ssd_vram_activation * a = &options->activation;
        if (options->post_norm && (!std::isfinite(options->post_norm_eps) || options->post_norm_eps <= 0.0f)) {
            throw std::runtime_error("invalid Vulkan grouped-prefill post norm");
        }
        if (input_stride != size_t(latent) * sizeof(float) ||
                (a->kind != SSD_VRAM_ACTIVATION_SITU && a->kind != SSD_VRAM_ACTIVATION_SWIGLU_CLAMP &&
                 a->kind != SSD_VRAM_ACTIVATION_SWIGLU)) {
            throw std::runtime_error("invalid Vulkan grouped-prefill input or activation format");
        }
        const size_t route_count = size_t(nslots) * size_t(ntokens);
        for (size_t i = 0; i < route_count; ++i) {
            if (routes[i] < -1 || (routes[i] >= 0 && size_t(routes[i]) >= prefill_slots.size()) ||
                    !std::isfinite(weights[i]) || weights[i] < 0.0f) {
                throw std::runtime_error("invalid Vulkan grouped-prefill route");
            }
        }
        if (transient_count) {
            if (!transient_prefill_available()) {
                throw std::runtime_error("Vulkan grouped-prefill transient scratch is unavailable");
            }
            for (int i = 0; i < transient_count; ++i) {
                const int req = transient[i].request_index;
                if (req < 0 || size_t(req) >= prefill_slots.size() || prefill_slots[size_t(req)] >= 0) {
                    throw std::runtime_error("invalid Vulkan grouped-prefill transient request");
                }
                if (transient[i].source != SSD_VRAM_PREFILL_TRANSIENT_RAM &&
                        transient[i].source != SSD_VRAM_PREFILL_TRANSIENT_SSD) {
                    throw std::runtime_error("invalid Vulkan grouped-prefill transient source");
                }
                for (int r = 0; r < 3; ++r) {
                    if (!transient[i].role[r]) { throw std::runtime_error("null Vulkan transient payload"); }
                }
                for (int j = 0; j < i; ++j) {
                    if (transient[j].request_index == req) {
                        throw std::runtime_error("duplicate Vulkan grouped-prefill transient request");
                    }
                }
            }
        }
        if ((!(prefill_in_buf || (gpu_prefill_gather_ok && prefill_x_buf))) ||
                !prefill_work_buf || !prefill_out_buf ||
                prefill_reserved_rows < std::min(ntokens, prefill_max_chunk_rows) ||
                (gpu_prefill_gather_ok && prefill_x_buf && prefill_x_rows < std::min(ntokens, prefill_x_max_rows)) ||
                (prefill_acc_buf && prefill_acc_rows < std::min(ntokens, prefill_acc_max_rows))) {
            reserve_prefill_buffers(ntokens);
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!done || prefill_launched) { throw std::runtime_error("Vulkan GPU prefill job already outstanding"); }
            failure.clear();
        }
        const size_t x_bytes = size_t(ntokens) * input_stride;
        if (prefill_pinned_buf && prefill_pinned_bytes >= x_bytes) {
            std::memcpy(ggml_backend_buffer_get_base(prefill_pinned_buf), q, x_bytes);
            prefill_input_in_pinned = true;
            prefill_input.clear();
        } else {
            prefill_input.assign(static_cast<const uint8_t *>(q),
                static_cast<const uint8_t *>(q) + x_bytes);
            prefill_input_in_pinned = false;
        }
        prefill_routes.assign(routes, routes + route_count);
        prefill_weights.assign(weights, weights + route_count);
        prefill_transient.clear();
        if (transient_count) { prefill_transient.assign(transient, transient + transient_count); }
        prefill_input_stride = input_stride;
        prefill_nslots = nslots;
        prefill_ntokens = ntokens;
        prefill_activation = *a;
        if (options->post_norm) {
            prefill_post_norm.assign(options->post_norm, options->post_norm + latent);
            prefill_post_norm_eps = options->post_norm_eps;
        } else {
            prefill_post_norm.clear();
        }
        prefill_used_gpu_acc = false;
        prefill_acc_compact = false;
        prefill_active_tokens.clear();
        prefill_touched.assign(size_t(ntokens), 0);

        prefill_job_stats = {};
        prefill_job_stats.resident_experts = uint64_t(std::count_if(prefill_slots.begin(), prefill_slots.end(),
            [](int s) { return s >= 0; }));
        prefill_job_stats.transient_experts = uint64_t(transient_count);
        std::vector<int8_t> transient_source(prefill_slots.size(), -1);
        for (const auto & item : prefill_transient) {
            transient_source[size_t(item.request_index)] = int8_t(item.source);
            if (item.source == SSD_VRAM_PREFILL_TRANSIENT_RAM) { ++prefill_job_stats.ram_transient_experts; }
            else { ++prefill_job_stats.ssd_transient_experts; }
        }
        for (size_t route = 0; route < route_count; ++route) {
            const int req = prefill_routes[route];
            if (req < 0) { continue; }
            if (prefill_slots[size_t(req)] >= 0) { ++prefill_job_stats.resident_routes; }
            else if (transient_source[size_t(req)] >= 0) {
                ++prefill_job_stats.transient_routes;
                if (transient_source[size_t(req)] == SSD_VRAM_PREFILL_TRANSIENT_RAM) {
                    ++prefill_job_stats.ram_transient_routes;
                } else {
                    ++prefill_job_stats.ssd_transient_routes;
                }
            }
        }
        prefill_live = true;
        {
            std::lock_guard<std::mutex> lock(mutex);
            prefill_launched = true;
            prefill_queued = true;
            done = false;
        }
        cv.notify_all();
    }

    void finish_prefill(float * output, size_t output_stride, ssd_vram_prefill_stats * stats) {
        if (!prefill_live) { return; }
        drain();
        if (!failure.empty()) { throw std::runtime_error(failure); }
        if (!output || output_stride < size_t(latent)) {
            throw std::runtime_error("Vulkan grouped-prefill output geometry");
        }
        const auto add_start = clock_type::now();
        auto run_parallel_add = [&](size_t total_items, auto && fn) {
            constexpr size_t min_parallel_items = 256;
            const size_t n_threads = total_items >= min_parallel_items ? 4 : 1;
            if (n_threads <= 1) {
                fn(0, total_items);
                return;
            }
            const size_t chunk = (total_items + n_threads - 1) / n_threads;
            std::vector<std::thread> helpers;
            helpers.reserve(n_threads - 1);
            for (size_t t = 1; t < n_threads; ++t) {
                const size_t begin = t * chunk;
                if (begin >= total_items) { break; }
                const size_t end = std::min(total_items, begin + chunk);
                helpers.emplace_back([&, begin, end] { fn(begin, end); });
            }
            fn(0, std::min(total_items, chunk));
            for (auto & th : helpers) { th.join(); }
        };
        if (prefill_used_gpu_acc) {
            const float * src_base = prefill_acc_host_ptr(0);
            if (prefill_acc_compact) {
                run_parallel_add(prefill_active_tokens.size(), [&](size_t begin, size_t end) {
                    for (size_t i = begin; i < end; ++i) {
                        const size_t tok = size_t(prefill_active_tokens[i]);
                        float * SSD_VK_RESTRICT dst = output + tok * output_stride;
                        const float * SSD_VK_RESTRICT src = src_base + i * size_t(latent);
                        for (int c = 0; c < latent; ++c) { dst[c] += src[c]; }
                    }
                });
            } else {
                run_parallel_add(size_t(prefill_ntokens), [&](size_t begin, size_t end) {
                    for (size_t tok = begin; tok < end; ++tok) {
                        if (!prefill_touched[tok]) { continue; }
                        float * SSD_VK_RESTRICT dst = output + tok * output_stride;
                        const float * SSD_VK_RESTRICT src = src_base + tok * size_t(latent);
                        for (int c = 0; c < latent; ++c) { dst[c] += src[c]; }
                    }
                });
            }
        } else if (!prefill_accumulator.empty()) {
            run_parallel_add(size_t(prefill_ntokens), [&](size_t begin, size_t end) {
                for (size_t tok = begin; tok < end; ++tok) {
                    if (!prefill_touched[tok]) { continue; }
                    float * SSD_VK_RESTRICT dst = output + tok * output_stride;
                    const float * SSD_VK_RESTRICT src = prefill_accumulator.data() + tok * size_t(latent);
                    for (int c = 0; c < latent; ++c) { dst[c] += src[c]; }
                }
            });
        }
        prefill_job_stats.output_add_us = micros(add_start);
        prefill_out_add_us_total += prefill_job_stats.output_add_us;
        if (prefill_generation) { table->release_ready(prefill_generation); }
        if (stats) { *stats = prefill_job_stats; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            prefill_launched = false;
        }
        drain_seeds();
        prefill_live = false;
        prefill_input_in_pinned = false;
        prefill_used_gpu_acc = false;
        prefill_acc_compact = false;
        prefill_generation = 0;
        prefill_slots.clear();
        prefill_input.clear();
        prefill_routes.clear();
        prefill_weights.clear();
        prefill_transient.clear();
        prefill_active_tokens.clear();
        sink_seed_slot.clear();
        sink_seed_pending.clear();
    }

    void cancel_prefill() {
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            cancel_seeds();
        }
        if (!prefill_live) {
            sink_seed_slot.clear();
            sink_seed_pending.clear();
            return;
        }
        drain();
        {
            std::lock_guard<std::mutex> lock(mutex);
            prefill_launched = false;
        }
        if (table && prefill_generation) { table->release_ready(prefill_generation); }
        prefill_live = false;
        prefill_input_in_pinned = false;
        prefill_used_gpu_acc = false;
        prefill_acc_compact = false;
        prefill_generation = 0;
        prefill_slots.clear();
        prefill_input.clear();
        prefill_routes.clear();
        prefill_weights.clear();
        prefill_transient.clear();
        prefill_active_tokens.clear();
        sink_seed_slot.clear();
        sink_seed_pending.clear();
    }

    // ---- Deferred Upload API ----

    void admit_deferred(const ssd_vram_request & r, const void * const * data, int * queued) {
        if (!queued) { throw std::runtime_error("null deferred Vulkan VRAM admission result"); }
        *queued = 0;
        if (!deferred_upload) { throw std::runtime_error("deferred Vulkan VRAM upload is off"); }
        if (!active || !table || !table->in_flight) { return; }
        for (size_t j = 0; j < table->admissions.size(); ++j) {
            const int slot = table->admissions[j];
            if (slot < 0 || table->slots[size_t(slot)].valid || table->slots[size_t(slot)].uploading ||
                    std::find(pending_uploads.begin(), pending_uploads.end(), j) != pending_uploads.end() ||
                    !vram_slot_table::same(r, table->requests[j])) {
                continue;
            }
            for (int i = 0; i < 3; ++i) {
                if (!data[i]) { throw std::runtime_error("null deferred Vulkan VRAM admission source"); }
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!failure.empty()) { throw std::runtime_error(failure); }
                const auto copying = [&] {
                    return size_t(std::count_if(deferred.begin(), deferred.end(),
                        [](const deferred_job & d) { return !d.completed; }));
                };
                if (copying() >= deferred_capacity) {
                    ++deferred_capacity_waits;
                    const auto wait_start = clock_type::now();
                    cv.wait(lock, [&] { return !failure.empty() || copying() < deferred_capacity; });
                    deferred_wait_us += micros(wait_start);
                    if (!failure.empty()) { throw std::runtime_error(failure); }
                }
                table->reserve_upload(j);
                deferred.push_back({
                    ++deferred_sequence, slot, slot_locations.at(size_t(slot)), table->requests[j],
                    { data[0], data[1], data[2] }, false, false, false, &now()
                });
                ++deferred_uploads;
                deferred_peak = std::max(deferred_peak, deferred.size());
            }
            upload_cv.notify_one();
            *queued = 1;
            break;
        }
    }

    void collect(int32_t wait_layer, ssd_vram_request * out, int32_t * aborted, int capacity, int * count) {
        if (!count || capacity < 0 || (capacity && (!out || !aborted)) ||
                wait_layer < SSD_VRAM_COLLECT_IF_IDLE) {
            throw std::runtime_error("invalid deferred Vulkan VRAM collect");
        }
        *count = 0;
        if (!deferred_upload) { throw std::runtime_error("deferred Vulkan VRAM upload is off"); }
        if (table && (table->in_flight || table->lease_generation)) {
            if (wait_layer == SSD_VRAM_COLLECT_IF_IDLE) { return; }
            throw std::runtime_error("deferred Vulkan VRAM collect inside a layer or residency lease");
        }
        std::unique_lock<std::mutex> lock(mutex);
        const auto copying = [&] {
            return std::any_of(deferred.begin(), deferred.end(), [&](const deferred_job & d) {
                return !d.completed && (wait_layer == SSD_VRAM_COLLECT_ALL || d.key.layer == wait_layer);
            });
        };
        if ((wait_layer >= 0 || wait_layer == SSD_VRAM_COLLECT_ALL) && copying()) {
            ++deferred_layer_waits;
            const auto wait_start = clock_type::now();
            cv.wait(lock, [&] { return !copying(); });
            deferred_wait_us += micros(wait_start);
        }
        if (!failure.empty()) { throw std::runtime_error(failure); }
        for (auto it = deferred.begin(); it != deferred.end() && *count < capacity;) {
            if (!it->completed) { ++it; continue; }
            if (!it->aborted) {
                if (!table) { throw std::runtime_error("deferred Vulkan VRAM upload without a slot table"); }
                table->publish_upload(size_t(it->slot), it->key);
                ++deferred_published;
            }
            aborted[*count] = it->aborted ? 1 : 0;
            out[(*count)++] = it->key;
            it = deferred.erase(it);
        }
    }

    void wait_deferred() {
        drain_deferred();
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure.empty()) { throw std::runtime_error(failure); }
    }

    void held(int32_t layer, const int32_t * experts_list, int count, uint8_t * out) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        for (int i = 0; i < count; ++i) {
            out[i] = table && table->holds(layer, experts_list[i]) ? 1 : 0;
        }
    }

    // Anchor the resident decode line to Vulkan's fixed per-call overhead (~120 us for graph build,
    // submit, readback, and sync) rather than a fixed per-expert slope, so low-variance high-residency
    // decode calls on slower or larger expert formats do not inflate resident_call_us into a phantom intercept.
    void costs2(ssd_vram_host_costs & c) {
        c = {};
        ssd_prefill_fit r;
        for (const auto & x : resident_calls.s) { r.add(x.first, x.second); }
        double a = 0.0, b = 0.0;
        if (r.n >= 1.0) {
            const double mean_x = r.x / r.n;
            const double mean_y = std::max(0.0, r.t / r.n);
            const double call_prior = std::min(120.0, 0.5 * mean_y);
            const double slope_prior = mean_x > 0.0 ? std::max(0.0, mean_y - call_prior) / mean_x : 20.0;
            ssd_prefill_fit_line(r, call_prior, slope_prior, a, b);
        }
        c.resident_call_us = a;
        c.resident_expert_us = b;
        double pmb = 0.0, pus = 0.0;
        for (const auto & x : pageable_copies.s) { pmb += x.first; pus += x.second; }
        c.pageable_us_per_mb = pmb > 0.0 ? pus / pmb : 0.0;
        c.vector_tokens = vector_tokens;
        size_t copying = 0;
        for (const auto & d : deferred) { if (!d.completed) { copying += moved_bytes(*d.fmt); } }
        c.link_busy_us = double(copying) / 1e6 * (c.pageable_us_per_mb > 0.0 ? c.pageable_us_per_mb : 0.0);
        c.in_place = 0;
        c.in_place_only = 0;
    }
};

// ---- C ABI Thunks ----

int fail_tier(vk_tier * t, char * error, size_t size, const std::exception & e) {
    set_error(error, size, e.what());
    try {
        t->release();
    } catch (const std::exception & drain_error) {
        GGML_LOG_ERROR("[ssd_vk_vram] cannot drain after %s: %s\n", e.what(), drain_error.what());
        std::abort();
    }
    return 1;
}

void * api_create(uint64_t, char * error, size_t size) noexcept {
    set_error(error, size, "Vulkan GPU tier creation requires typed settings or fixture policy");
    return nullptr;
}
void api_destroy(void * p) { delete static_cast<vk_tier *>(p); }
int api_declare(void * p, const ssd_expert_layout * layout, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->declare(ssd::store::checked_layout(layout)); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int api_begin(void * p, uint64_t epoch, uint64_t token, int decode, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->begin(epoch, token, decode != 0); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int api_admit(void * p, const ssd_vram_request * r, const void * up, const void * gate, const void * down,
              int borrow, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { const void * data[3] = { up, gate, down }; t->admit(*r, data, borrow != 0); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int api_finish(void * p, float * output, size_t stride, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->finish(output, stride); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int api_cancel(void * p, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->release(); return 0; }
    catch (const std::exception & x) { set_error(e, n, x.what()); return 1; }
}

void residency_held(void * p, int32_t layer, const int32_t * experts, int count, uint8_t * out) {
    if (!out || count <= 0) { return; }
    std::fill(out, out + count, uint8_t(0));
    if (p && experts) { static_cast<vk_tier *>(p)->held(layer, experts, count, out); }
}

int format_prepare(void * p, const ssd_vram_request * r, int count, int * slots, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->prepare_format(r, count, slots); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int format_launch(void * p, const void * q, size_t bytes, const ssd_vram_activation * a, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->launch_activation(q, bytes, a); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int format_prepare_rows(void * p, const ssd_vram_request * r, int count, int counted, int * slots,
                        char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        if (counted < 0) { throw std::runtime_error("Vulkan VRAM request count"); }
        t->prepare_format(r, count, slots, counted);
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int format_launch_rows(void * p, const void * q, size_t stride, const int32_t * request, const int32_t * row,
                       const float * weight, int routes, const ssd_vram_activation * a, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->launch_rows(q, stride, request, row, weight, routes, a); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}

int prefill_prepare(void * p, const ssd_vram_request * r, int count, int * slots, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->prepare_prefill(r, count, slots); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_transient_available(void * p) {
    return p ? static_cast<vk_tier *>(p)->transient_prefill_available() : 0;
}
int prefill_launch(void * p, const void * q, size_t stride, const int32_t * routes, const float * weights,
                   int nslots, int ntokens, const ssd_vram_prefill_transient * transient, int transient_count,
                   const ssd_vram_prefill_launch * options, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        t->launch_prefill(q, stride, routes, weights, nslots, ntokens, transient, transient_count, options);
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_finish(void * p, float * output, size_t stride, ssd_vram_prefill_stats * stats, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { if (stats) { *stats = {}; } t->finish_prefill(output, stride, stats); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_cancel(void * p, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->cancel_prefill(); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_cold_active(void *) { return 0; }
int prefill_admit_cold(void * p, const ssd_vram_request *, const void *, const void *, const void *,
                       int * admitted, char * e, size_t n) {
    if (admitted) { *admitted = 0; }
    set_error(e, n, "Q2 cold admission retired");
    if (p) { static_cast<vk_tier *>(p)->release(); }
    return 1;
}
void prefill_lane(void * p, ssd_vram_prefill_lane * out) {
    if (!out) { return; }
    *out = {};
    if (p) { static_cast<vk_tier *>(p)->lane(*out); }
}
int prefill_seed_routes(void * p, const int32_t * routes, int count, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        if (count < 0 || (count && !routes)) { throw std::runtime_error("invalid prefill seed routes"); }
        t->sink_seed_routes.assign(routes, routes + count);
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_seed_host(void * p, int32_t request, const void * up, const void * gate, const void * down,
                      char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { const void * data[3] = { up, gate, down }; t->seed_from_host(request, data); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int prefill_seed_wait(void * p, int32_t request, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->wait_host_seed(request); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}

int elastic_phase_complete(void * p, int decode, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->phase_complete(decode != 0); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int elastic_reserve_accumulate(void * p, int tokens, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->reserve_prefill_engine(tokens); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int elastic_reserve(void * p, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->reserve(); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int elastic_preload_slots(void * p, int * slots, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        if (!slots) { throw std::runtime_error("null Vulkan VRAM preload count"); }
        *slots = int(std::min<size_t>(t->preload_slots(), size_t(INT32_MAX)));
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int elastic_preload(void * p, const ssd_vram_request * r, const void * up, const void * gate, const void * down,
                    int * copied, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        if (!r || !copied) { throw std::runtime_error("null Vulkan VRAM preload"); }
        const void * data[3] = { up, gate, down };
        *copied = t->preload(*r, data) ? 1 : 0;
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int elastic_reserve_pass(void * p, int tokens, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->reserve_prefill_pass(tokens); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}

int deferred_admit(void * p, const ssd_vram_request * r, const void * up, const void * gate, const void * down,
                   int * queued, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try {
        if (!r) { throw std::runtime_error("null deferred Vulkan VRAM admission"); }
        const void * data[3] = { up, gate, down };
        t->admit_deferred(*r, data, queued);
        return 0;
    } catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int deferred_collect(void * p, int32_t wait_layer, ssd_vram_request * out, int32_t * aborted,
                     int capacity, int * count, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->collect(wait_layer, out, aborted, capacity, count); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}
int deferred_wait(void * p, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    try { t->wait_deferred(); return 0; }
    catch (const std::exception & x) { return fail_tier(t, e, n, x); }
}

// Host API: reports measured compute & pageable upload lines via costs2; decode host-job offload is off.
int host_available(void *) { return 0; }
int host_launch(void *, const ssd_vram_host_job *, int, int * accepted, char *, size_t) {
    if (accepted) { *accepted = 0; }
    return 0;
}
void host_costs(void * p, double * resident_us, double * host_us) {
    auto * t = static_cast<vk_tier *>(p);
    std::lock_guard<std::mutex> lock(t->mutex);
    if (resident_us) { *resident_us = t->resident_us_per_expert; }
    if (host_us) { *host_us = 0.0; }
}
int host_register(void *, const void *, size_t, char * e, size_t n) {
    set_error(e, n, "host memory page-locking is unused by Vulkan discrete VRAM tier");
    return 1;
}
int host_unregister(void *, const void *, char *, size_t) { return 0; }
void host_costs2(void * p, ssd_vram_host_costs * c) {
    if (!c) { return; }
    *c = {};
    if (!p) { return; }
    auto * t = static_cast<vk_tier *>(p);
    std::lock_guard<std::mutex> lock(t->mutex);
    t->costs2(*c);
}

void policy_set_miss_cost(void * p, double ram_us, double drive_us) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return; }
    std::lock_guard<std::mutex> lock(t->mutex);
    if (std::isfinite(ram_us) && ram_us > 0.0) { t->ram_us = t->ram_cost.observe(ram_us); }
    if (std::isfinite(drive_us) && drive_us > 0.0) { t->drive_us = t->drive_cost.observe(drive_us); }
}
void policy_set_host_demand(void *, uint64_t) {}
void policy_set_host_floor(void *, uint64_t) {}
int  policy_reclaim_host(void *, uint64_t) { return 1; }
uint64_t policy_host_bytes(void *) { return 0; }
int policy_set_thread_cpus(void * p, const int * cpus, int count, char * e, size_t n) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t || !cpus || count < 1) { set_error(e, n, "invalid Vulkan GPU tier thread CPUs"); return 1; }
    try {
        t->thread_cpus.assign(cpus, cpus + count);
        t->place_threads();
        return 0;
    } catch (const std::exception & x) { set_error(e, n, x.what()); return 1; }
}
void policy_set_ram_holds(void * p, int (*holds)(void *, int32_t, int32_t), void * arg) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return; }
    t->ram_holds = holds;
    t->ram_holds_arg = arg;
    if (t->table) { t->table->ram_holds = holds; t->table->ram_holds_arg = arg; }
}
void policy_set_ram_demote(void * p, ssd_vram_ram_demote_fn demote, void * arg) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return; }
    t->ram_demote = demote;
    t->ram_demote_arg = arg;
}
void policy_set_homed_layers(void * p, const int32_t * layers, int count) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return; }
    try {
        t->set_homed_layers(layers, count);
    } catch (const std::exception & x) {
        GGML_LOG_INFO("[ssd_vk_vram] event=set_homed_layers status=fail error=%s\n", x.what());
    }
}
uint64_t policy_device_bytes(void * p) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return 0; }
    std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
    return t->poisoned ? 0 : t->capacity_bytes;
}
int policy_release_storage(void * p) {
    auto * t = static_cast<vk_tier *>(p);
    if (!t) { return 0; }
    try {
        std::lock_guard<std::mutex> lock(t->lifecycle_mutex);
        if (!t->table && !t->has_storage()) { return 0; }
        if (t->poisoned || !t->quiescent() || !t->deferred_empty()) { return 1; }
        t->release_table_locked();
        return 0;
    } catch (const std::exception & x) {
        GGML_LOG_INFO("[ssd_vk_vram] event=release_storage status=fail error=%s\n", x.what());
        return 1;
    }
}

void * create_configured_tier(const ssd::settings::snapshot * input, const ssd::runtime_services * services,
                              char * error, size_t size) noexcept {
    try {
        if (!input) { throw std::runtime_error("missing typed Vulkan GPU tier settings"); }
        if (!services || services->gpu_device < 0) {
            throw std::runtime_error("invalid configured Vulkan device");
        }
        const auto * budget  = input->vram_budget();
        const auto * reserve = input->integer("vram.reserve_mib");
        const auto * slots   = input->integer("vram.max_slots");
        if (!budget || !reserve || !slots || *reserve > 8192) {
            throw std::runtime_error("invalid typed Vulkan GPU tier budget or reserve");
        }
        const uint64_t bytes = budget->automatic ? vk_tier::automatic_budget : budget->bytes;
        if (!bytes || (bytes != vk_tier::automatic_budget && bytes > (64ull << 30))) {
            throw std::runtime_error("Vulkan GPU tier requires a nonzero typed vram.budget");
        }
        tier_options options;
        options.fixture = false;
        const size_t margin = size_t(*reserve) + vk_tier::driver_margin_mib;
        options.safety_mib = options.margin_mib = margin;
        options.low_mib = size_t(*reserve) + 256;
        options.high_mib = margin + 128;
        options.max_slots = size_t(*slots);
        options.async_upload = options.keep_across_requests = options.elastic = options.demand_reclaim = true;
        options.deferred_upload = options.global = options.count_policy = options.adaptive_admission = true;
        options.min_count = 2.5;
        options.half_life = 64.0;
        if (services->debug) {
            options.memory_trace = services->debug->ledger;
            options.timing = services->debug->profile;
        }
        return new vk_tier(bytes, options, services->gpu_device);
    } catch (const std::exception & e) {
        set_error(error, size, e.what());
        return nullptr;
    }
}

void * create_test_tier(uint64_t bytes, const tier_options * options, char * error, size_t size) noexcept {
    try {
        if (!options) { throw std::runtime_error("missing explicit Vulkan fixture policy"); }
        int dev_idx = -1;
        for (int i = 0; i < 32; ++i) {
            ggml_backend_dev_t d = vk_device_from_index(i);
            if (!d) { break; }
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { dev_idx = i; break; }
        }
        if (dev_idx < 0) { throw std::runtime_error("no discrete Vulkan GPU found for fixture"); }
        return new vk_tier(bytes, *options, dev_idx);
    } catch (const std::exception & e) {
        set_error(error, size, e.what());
        return nullptr;
    }
}

bool vk_device_is_unified(int index) {
    ggml_backend_dev_t dev = vk_device_from_index(index);
    return dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
}
bool vk_attach_services(ggml_backend_t, const runtime_services *, char *, size_t) noexcept { return true; }
void * vk_no_stream(ggml_backend_t) { return nullptr; }

const ssd_vram_tier_api tier_table = {
    3, sizeof(ssd_vram_tier_api),
    api_create, api_destroy, api_declare, api_begin, api_admit, api_finish, api_cancel,
};
const ssd_vram_residency_api residency_table = {
    3, sizeof(ssd_vram_residency_api),
    residency_held,
};
const ssd_vram_format_api format_table = {
    5, sizeof(ssd_vram_format_api),
    format_prepare, format_launch, format_prepare_rows, format_launch_rows,
};
const ssd_vram_prefill_api prefill_table = {
    12, sizeof(ssd_vram_prefill_api),
    prefill_prepare, prefill_transient_available, prefill_launch, prefill_finish, prefill_cancel,
    prefill_cold_active, prefill_admit_cold, prefill_lane,
    prefill_seed_routes, prefill_seed_host, prefill_seed_wait,
};
const ssd_vram_elastic_api elastic_table = {
    8, sizeof(ssd_vram_elastic_api),
    elastic_phase_complete, elastic_reserve_accumulate, elastic_reserve,
    elastic_preload_slots, elastic_preload, elastic_reserve_pass,
};
const ssd_vram_deferred_api deferred_table = {
    3, sizeof(ssd_vram_deferred_api),
    deferred_admit, deferred_collect, deferred_wait,
};
const ssd_vram_host_api host_table = {
    3, sizeof(ssd_vram_host_api),
    host_available, host_launch, host_costs, host_register, host_unregister, host_costs2,
};
const ssd_vram_policy_api policy_table = {
    8, sizeof(ssd_vram_policy_api),
    policy_set_miss_cost, policy_set_host_demand, policy_set_host_floor,
    policy_reclaim_host, policy_host_bytes, policy_set_thread_cpus, policy_set_ram_holds,
    policy_set_homed_layers, policy_device_bytes, policy_release_storage, policy_set_ram_demote,
};
const settings_api settings_table = {
    2, sizeof(settings_api), sizeof(runtime_services), create_configured_tier,
};
const testing::api testing_table = {
    3, sizeof(testing::api), create_test_tier,
};

} // namespace

const provider_v1 * vulkan_vram_tier_provider() {
    static const provider_v1 provider = {
        2, sizeof(provider_v1),
        &tier_table, &residency_table, &format_table, &prefill_table,
        &elastic_table, &deferred_table, &host_table, &policy_table,
        &settings_table, &testing_table, nullptr,
        vk_device_is_unified, vk_backend_device_index, vk_attach_services, vk_no_stream,
    };
    return &provider;
}

}} // namespace ssd::gpu
