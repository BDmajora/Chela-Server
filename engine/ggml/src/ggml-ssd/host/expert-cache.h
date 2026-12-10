// SPDX-License-Identifier: Apache-2.0
#pragma once
// RAM expert-cache owner. Payload arena, budget admission, first touch,
// retention, reclaim and leases live here; executors borrow ranges for compute.
#include "arbiter.h"
#include "cache-stats.h"
#include "expert-request.h"
#include "../gpu/vram-tier-api.h"
#include "../platform/file.h"
#include "../platform/memory.h"
#include "ggml.h"
#include "../../ggml-impl.h"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace host {
struct expert_cache_options {
    context_client * host = nullptr;
    client_config budget;
    bool require_shared = true;
    // A GPU tier keeps experts in this DRAM (a unified-memory GPU with a nonzero vram.budget and a tier that keeps
    // experts across layers): an automatic RAM cache then keeps only the slots the next-layer prefetch lands in.
    bool gpu_tier = false;
    std::string cache_policy = "window", cache_allocation = "priority";
    bool cache_keep = false, cache_prefill_read = false, cache_elastic = false, cache_partial_reclaim = false;
    size_t cache_prefill_slots = 0;
    std::map<int32_t, size_t> cache_layer_quotas;
};
namespace detail {
using cache_clock = std::chrono::steady_clock;
inline double cache_elapsed_us(cache_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(cache_clock::now() - start).count();
}
inline std::runtime_error cache_sys_error(const char * operation) {
    return std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}
template<class T> inline T cache_host_value(ssd::result<T> result) {
    if (!result) { throw std::runtime_error(result.error); }
    return std::move(result.value);
}
inline void cache_host_value(ssd::result<void> result) {
    if (!result) { throw std::runtime_error(result.error); }
}
} // namespace detail
inline const char * binding_term(const ssd::host::room & r) {
    return r.cgroup_shortage && r.system_shortage ? "both" : r.cgroup_shortage ? "cgroup" : r.system_shortage ? "system" : "none";
}
inline void touch_pages(void * address, size_t bytes, size_t page) {
    if (!bytes) { return; }
    auto * data = static_cast<volatile unsigned char *>(address);
    for (size_t at = 0; at < bytes;) {
        data[at] = 0;
        if (bytes - at <= page) { break; }
        at += page;
    }
    data[bytes - 1] = 0;
}
struct cache_client_view {
    std::shared_ptr<ssd::host::process_arbiter> test_owner;
    std::unique_ptr<ssd::host::context_client> test_client;
    ssd::host::context_client * client = nullptr;
    explicit cache_client_view(context_client * borrowed, const client_config & config, bool require_shared) : client(borrowed) {
        if (!client) {
            if (require_shared) { throw std::runtime_error("missing process host budget client"); }
            test_owner = std::make_shared<ssd::host::process_arbiter>();
            test_client = detail::cache_host_value(test_owner->make_client()); client = test_client.get();
        }
        detail::cache_host_value(client->configure(config));
    }
    ssd::host::snapshot state() const { return detail::cache_host_value(client->state()); }
    ssd::host::room measure(uint64_t extra, bool full = false) const { return detail::cache_host_value(client->measure(extra, full)); }
    ssd::host::room project_decode_capacity(uint64_t extra, bool full = false) const {
        return detail::cache_host_value(client->project_decode_capacity(extra, full));
    }
    uint64_t floor() const { return state().floor; }
    uint64_t dram_bytes(uint64_t host, uint64_t device) const { return detail::cache_host_value(client->dram_bytes(host, device)); }
    void set_prefill_pages(uint64_t pages) { detail::cache_host_value(client->set_prefill_pages(pages)); }
    bool update_file_reserve() { return detail::cache_host_value(client->update_file_reserve()); }
    void begin_interval(uint64_t held) { detail::cache_host_value(client->begin_interval(held)); }
    bool end_interval(bool consecutive, uint64_t held, uint64_t & unknown) {
        return detail::cache_host_value(client->end_interval(consecutive, held, unknown));
    }
    ssd::host::room make_room(uint64_t extra) { return detail::cache_host_value(client->make_room(extra)); }
    bool memory_available_at_full_boost(uint64_t & available, uint64_t & headroom) const {
        const auto r = measure(0, true); available = r.available; headroom = r.boost_headroom; return r.system;
    }
};
struct expert_cache {
    struct source_key {
        uint64_t device, inode, size, offset, bytes;
        int64_t mtime_s, mtime_ns, ctime_s, ctime_ns;
        uint64_t inode_hi;
        bool operator==(const source_key & o) const {
            return device == o.device && inode == o.inode && inode_hi == o.inode_hi && size == o.size &&
                offset == o.offset && bytes == o.bytes && mtime_s == o.mtime_s && mtime_ns == o.mtime_ns &&
                ctime_s == o.ctime_s && ctime_ns == o.ctime_ns;
        }
    };
    struct entry {
        source_key source[3] = {};
        int32_t id = -1;
        size_t layer_index = 0;
        uint64_t last_touch = 0;
        bool valid = false, reserved = false, resident = false, enabled = false, was_released = false, protected_now = false;
        bool prefetched = false; // read ahead by the next-layer prefetch and not requested yet
        bool inflight = false;   // a prefetch read writes into the slot; nothing else may take it
        bool lent = false;       // a prefill read-ahead borrowed it for another layer (prefetch_borrow)
        uint32_t leases = 0;
        uint64_t generation = 0; // cache generation at a prefetch reservation
    };
    struct layer {
        int32_t id;
        size_t begin = 0, count = 0;
        // each role's largest read of the layer's experts (configure), and the slot that holds one of them: the roles
        // one after the other (geometry), what its first touch costs (its pages and their page tables) and those page
        // tables (layout_slots)
        uint64_t read[3] = {};
        size_t stride = 0, role_bytes[3] = {};
        uint64_t slot_touch = 0, slot_tables = 0;
        uint64_t token = 0;
        bool seen = false;
        bool homed = false; // natively held in GPU memory (llama_expert_homes): excluded from RAM cache
        std::map<int32_t, uint64_t> frequency;
        std::map<int32_t, double> count_frequency;
        uint64_t count_step = 0;
    };
    std::vector<layer> layers;
    std::vector<entry> entries;
    ssd_cpu_sink_cache_stats stats = {};
    char * arena = nullptr;
    // A slot holds an expert of its layer, whose experts a quantization's mix may make larger or smaller than another
    // layer's: each layer's slots are its own size (layer::stride), and they lie one layer after the other in the
    // arena, entry i's at [offsets[i], offsets[i + 1]). A global allocation, whose slots any layer takes, gives every
    // slot the largest layer's size. stride: that largest slot, 0 while the cache has no geometry.
    size_t stride = 0;
    std::vector<uint64_t> offsets;
    // the page tables of every slot paged in (layout_slots)
    uint64_t max_page_tables = 0;
    int32_t layer_experts = 0;
    int quota = 8;
    uint64_t epoch = 0, token = 0;
    bool active = false, has_token = false, paused = false, elastic_prefill = false;
    enum policy_type { window, lru, lfu, decay, count_decay2 } policy = window;
    static constexpr double count_decay_half_life = 16.0;
    // Room for the cache comes from the host-memory ledger, which every other host allocation asks too. Its cgroup
    // reserve is CACHE_RESERVE_BYTES; opt-in CACHE_RECLAIMABLE_FILE counts file-backed pages as cgroup headroom.
    cache_client_view ledger;
    // The GPU tier keeps the cached experts in this DRAM (expert_cache_options::gpu_tier on unified memory).
    const bool tier_caches;
    // The last answer check_room got and the rejections per short term, for the receipts: on a discrete GPU the
    // cgroup term is meant to bind, so a system-term rejection there points at memory the cgroup does not see.
    mutable ssd::host::room last_room;
    uint64_t cgroup_rejections = 0, system_rejections = 0;
    void count_rejection() {
        cgroup_rejections += last_room.cgroup_shortage != 0;
        system_rejections += last_room.system_shortage != 0;
    }
    using room_state = ssd::host::room_state;
    static constexpr room_state room_ok = ssd::host::room_ok, room_pressure = ssd::host::room_pressure,
        room_unreadable = ssd::host::room_unreadable;
    bool decode_projection = false;
    bool keep_across_requests = false;
    // Suppresses uncommitted (!arena) staging demand after a prefill_headroom drop until decode or a new arena.
    bool demand_suppressed = false;
    // The arena was made outside a decode token (at load, reserve_at_load, or by a grouped prefill's read-ahead,
    // take_fresh): the first decode keeps it, whatever its epoch.
    bool adopt = false;
    // An automatic budget's prices off unified memory (geometry): the largest slot, and the metadata room kept beside
    // the slots.
    uint64_t slot_cost_bytes = 0, metadata_bytes = 0;
    bool prefill_read = false;
    bool elastic = false;
    bool partial_reclaim = false;
    size_t prefill_slots = 0;
    enum allocation_type { priority_order, uniform, global } allocation = priority_order;
    uint64_t clock = 0, age_steps = 0;
    uint64_t prefetch_hits = 0, prefetch_unused = 0;
    // CACHE_BYTES unset: the cache is sized from this machine when the first decode token learns the slot size.
    static constexpr uint64_t auto_budget = UINT64_MAX;
    int staging_per_layer = 1; // slots per layer the next-layer prefetch lands in
    // The slots a prefill read-ahead borrowed (prefetch_borrow), lent out by their own layers until return_borrowed.
    std::vector<size_t> lent;
    // Changes whenever release() drops every entry. A hook lets deferred GPU uploads that borrow entries finish first.
    uint64_t generation = 0;
    void (*before_release)(void *) = nullptr;
    void * before_release_arg = nullptr;
    void (*before_unmap)(void *) = nullptr; // waits for prefetch reads into the arena
    void * before_unmap_arg = nullptr;
    // The GPU tier, through the sink: which of a layer's experts it holds (none without a tier). A RAM copy of an
    // expert the tier holds is a backup: the tier serves the expert's uses, and the copy serves them only after the
    // tier gives the expert up. Nothing drops the copy when the tier takes the expert: where the cache has room, both
    // copies stay, and an expert the tier gives up is still a RAM hit; where it has none, a backup is the first entry
    // an allocation takes after an empty slot (decode's admission, a prefetch, a read-ahead, a borrow), whatever its
    // count, so the cache then holds each expert once. A model whose experts the cache holds, and one whose experts
    // exceed it, take the same rule.
    void (*tier_held)(void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) = nullptr;
    void * tier_held_arg = nullptr;
    // backup_slots[k]: slot l.begin + k of the layer find_backups last looked at holds a backup.
    std::vector<uint8_t> backup_slots, backup_held;
    std::vector<int32_t> backup_ids;
    std::vector<size_t> backup_at;
    void find_backups(const layer & l, size_t layer_index) {
        backup_slots.assign(l.count, 0);
        if (!tier_held) { return; }
        backup_ids.clear(); backup_at.clear();
        for (size_t i = l.begin; i < l.begin + l.count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && e.valid && e.id >= 0 && e.layer_index == layer_index) {
                backup_ids.push_back(e.id); backup_at.push_back(i - l.begin);
            }
        }
        if (backup_ids.empty()) { return; }
        backup_held.assign(backup_ids.size(), 0);
        tier_held(tier_held_arg, l.id, backup_ids.data(), int(backup_ids.size()), backup_held.data());
        for (size_t k = 0; k < backup_ids.size(); ++k) { backup_slots[backup_at[k]] = backup_held[k] != 0; }
    }
    // Before slots' pages are discarded or the arena released: entries [first, first + count). The decode
    // registrar's page-locks must go first, or the device would keep the old pages.
    void (*before_discard)(void *, size_t first, size_t count) = nullptr;
    void * before_discard_arg = nullptr;
    // Optional fixed geometry learned from earlier requests. This only assigns
    // physical RAM slots; source identity, admission and leases stay unchanged.
    std::map<int32_t, size_t> layer_quotas;
    // Sorted unique layer IDs natively homed on GPU (excluded from RAM cache slot assignment).
    std::vector<int32_t> homed_ids;
    const uint64_t page_size = uint64_t(ssd::platform::page_size());

    static uint64_t add(uint64_t a, uint64_t b) {
        if (b > UINT64_MAX - a) { throw std::runtime_error("CPU sink cache size addition overflow"); }
        return a + b;
    }
    static uint64_t multiply(uint64_t a, uint64_t b) {
        if (a && b > UINT64_MAX / a) { throw std::runtime_error("CPU sink cache size multiplication overflow"); }
        return a * b;
    }
    static uint64_t ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }
    uint64_t page_tables(uint64_t bytes) const {
        if (!bytes) { return 0; }
        // Contiguous virtual range page-table estimate across 4 levels (leaf PTEs + PMD/PUD/PGD).
        // Each table holds (page_size / 8) entries (512 on 4 KiB pages, 2048 on 16 KiB pages),
        // with one boundary-straddling table allowed at the leaf level and whenever upper levels span > 1 table.
        const uint64_t ptes_per_page = page_size / sizeof(uint64_t);
        uint64_t span = ceil_div(bytes, page_size);
        uint64_t tables = 0;
        for (int level = 0; level < 4; ++level) {
            span = ceil_div(span, ptes_per_page);
            tables = add(tables, span);
            if (span > 1 || level == 0) {
                tables = add(tables, 1);
            }
        }
        return multiply(tables, page_size);
    }
    // Amortized page-table bytes for one slot of `payload` bytes inside the shared contiguous arena:
    // leaf PTEs (sizeof(uint64_t) per payload page) plus the geometric upper-level share 1/(ptes_per_page - 1).
    // Summing across the arena matches page_tables(total_bytes) instead of charging all upper levels per slot.
    uint64_t slot_page_tables(uint64_t payload) const {
        if (!payload) { return 0; }
        const uint64_t ptes_per_page = page_size / sizeof(uint64_t);
        const uint64_t leaf = multiply(ceil_div(payload, page_size), sizeof(uint64_t));
        return add(leaf, ceil_div(leaf, ptes_per_page - 1));
    }
    uint64_t allocation_cost(uint64_t bytes) const {
        if (!bytes) { return 0; }
        // std::vector/map storage belongs to libc. Allow allocator headers,
        // unaligned ends and the heap's largest page (Linux THP) at both boundaries. Payload
        // itself has no huge pages (arena_no_hugepage) and uses the much smaller ordinary-page bound.
        const uint64_t huge = uint64_t(ssd::platform::heap_page_size());
        const uint64_t resident = add(multiply(ceil_div(add(bytes, 64), huge), huge), huge);
        return add(add(resident, page_tables(resident)), 64 * 1024);
    }
    bool guard(uint64_t extra) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        return check_room(extra, nullptr) == room_ok;
    }
    // The cache's own growth: the context's reclaimer gives back colder slots for it (requester::ram_cache).
    ssd::result<ssd::host::allocation_ticket> take_guard(uint64_t extra) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        auto ticket = ledger.client->take(extra, 0, ssd::host::requester::ram_cache, true, ssd::host::allocation_class::tracked);
        last_room = ticket.value.observation();
        return ticket;
    }
    // term: the ledger term that was short when the pause is a rejection for room ("none" otherwise).
    void pause(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current, const char * reason,
               const char * term = "none") {
        // No I/O job or read_target has been published yet. In particular,
        // hits planned before the pressure check must become ring misses.
        for (auto & r : requests) { r.cache_hit = r.cache_admit = -1; }
        current.cache_hits = current.cache_new_slot_bytes = 0;
        release();
        std::vector<entry>().swap(entries);
        drop_geometry();
        stats.capacity_bytes = stats.enabled_bytes = 0;
        paused = true; ++stats.pressure_stops;
        GGML_LOG_INFO("[ssd_cpu_sink_cache] paused=1 reason=%s term=%s reserve_bytes=%llu extra_bytes=%llu\n",
                reason, term, (unsigned long long) ledger.state().reserve,
                (unsigned long long) stats.last_guard_extra_bytes);
    }

    const char * policy_name() const {
        switch (policy) {
            case window: return "window";
            case lru:    return "lru";
            case lfu:    return "lfu";
            case decay:  return "decay";
            case count_decay2: return "count_decay2";
        }
        return "unknown";
    }
    const char * allocation_name() const {
        switch (allocation) {
            case priority_order: return "priority";
            case uniform:        return "uniform";
            case global:         return "global";
        }
        return "unknown";
    }

    explicit expert_cache(const expert_cache_options & configuration) : ledger(configuration.host, configuration.budget, configuration.require_shared), tier_caches(configuration.budget.unified && configuration.gpu_tier) {
        if (page_size < 4096 || page_size > 65536 || (page_size & (page_size - 1))) {
            throw std::runtime_error("CPU sink cache requires a supported system page size");
        }
        const auto & p = configuration;
        if (p.cache_policy == "window") { policy = window; }
        else if (p.cache_policy == "lru") { policy = lru; }
        else if (p.cache_policy == "lfu") { policy = lfu; }
        else if (p.cache_policy == "decay") { policy = decay; }
        else if (p.cache_policy == "count_decay2") { policy = count_decay2; }
        else { throw std::runtime_error("invalid explicit test cache policy"); }
        if (p.cache_allocation == "priority") { allocation = priority_order; }
        else if (p.cache_allocation == "uniform") { allocation = uniform; }
        else if (p.cache_allocation == "global") { allocation = global; }
        else { throw std::runtime_error("invalid explicit test cache allocation"); }
        keep_across_requests = p.cache_keep;
        prefill_read = p.cache_prefill_read;
        elastic = p.cache_elastic;
        partial_reclaim = p.cache_partial_reclaim;
        prefill_slots = p.cache_prefill_slots;
        layer_quotas = p.cache_layer_quotas;
        if (keep_across_requests && policy == window) {
            throw std::runtime_error("cache retention requires a persistent policy");
        }
        if (prefill_read && !keep_across_requests) {
            throw std::runtime_error("read-only prefill cache requires retention");
        }
        if (policy == window && allocation == global) {
            throw std::runtime_error("window cache cannot use global allocation");
        }
        if ((elastic || partial_reclaim) && (!keep_across_requests || policy == window || allocation != uniform)) {
            throw std::runtime_error("cache reclaim requires retention, a persistent policy, and uniform allocation");
        }
        if ((elastic || partial_reclaim) && !layer_quotas.empty()) {
            throw std::runtime_error("cache reclaim cannot use explicit layer quotas");
        }
        GGML_LOG_INFO("[ssd_host_ledger] unified=%d reserve=%llu margin=%llu explicit_reserve=%llu reclaimable_file=%d cgroup=%s\n",
                int(ledger.state().unified), (unsigned long long) ledger.state().reserve, (unsigned long long) ledger.state().margin,
                (unsigned long long) ledger.state().explicit_reserve, int(ledger.state().reclaimable_file),
                ledger.state().cgroup.empty() ? "-" : ledger.state().cgroup.c_str());
    }
    ~expert_cache() { release(); }
    void release() {
        if (arena && before_release) { before_release(before_release_arg); }
        if (arena && before_unmap) { before_unmap(before_unmap_arg); }
        if (arena && before_discard) { before_discard(before_discard_arg, 0, entries.size()); }
        ++generation;
        if (arena) {
            ssd::platform::arena_release(arena, stats.mapped_bytes);
            arena = nullptr;
            ++stats.clears;
        }
        stats.mapped_bytes = stats.committed_bytes = stats.enabled_bytes = stats.valid_bytes = stats.page_table_bytes = 0;
        elastic_prefill = adopt = false;
        // A room-sized cache comes back at the size it last had (capacity_bytes); every other cache at all its slots.
        const bool sized = room_sized();
        for (auto & e : entries) { e = {}; e.enabled = !sized; }
        lent.clear();
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            auto & l = layers[layer_index];
            l.seen = false; l.frequency.clear(); l.count_frequency.clear(); l.count_step = 0;
            if (allocation != global) {
                for (size_t index = l.begin; index < l.begin + l.count && index < entries.size(); ++index) {
                    entries[index].layer_index = layer_index;
                }
            }
        }
        if (!entries.empty() && !sized) { stats.enabled_bytes = stats.capacity_bytes; }
        if (!entries.empty() && sized && stride) { enable_to(enabled_within(stats.capacity_bytes)); }
        clock = age_steps = 0;
    }
    // layers: the routed layers in priority order; read: each role's largest read, three a layer in the same order
    // (layer_reads) or three for every layer; experts: each layer's.
    void configure(uint64_t budget, const int32_t * priority, int n, int per_layer, const uint64_t * read,
                   int32_t experts, bool layer_reads = false) {
        const size_t n_read = layer_reads ? size_t(std::max(n, 0)) * 3 : 3;
        if (budget > std::numeric_limits<size_t>::max() ||
            n < 0 || n > 256 || (n && !priority) ||
            (budget && !n) || per_layer < 1 || per_layer > 896 || !read || experts <= 0) {
            throw std::runtime_error("invalid CPU sink cache budget, layers, quota or slot geometry");
        }
        for (size_t i = 0; i < n_read; ++i) {
            // An ungated expert has no middle projection in the up/gate/down slot.
            if ((!read[i] && i % 3 != 1) || read[i] > std::numeric_limits<size_t>::max() / 4) {
                throw std::runtime_error("invalid CPU sink expert role size");
            }
        }
        std::vector<layer> next;
        next.reserve(size_t(n)); // at most 256 small configuration records
        for (int i = 0; i < n; ++i) {
            if (priority[i] < 0 || priority[i] > 1023 || std::any_of(next.begin(), next.end(),
                    [&](const layer & l) { return l.id == priority[i]; })) {
                throw std::runtime_error("CPU sink cache layers must be distinct integers in [0,1023]");
            }
            layer item; item.id = priority[i];
            item.homed = std::binary_search(homed_ids.begin(), homed_ids.end(), item.id);
            std::copy(read + (layer_reads ? size_t(i) * 3 : 0), read + (layer_reads ? size_t(i) * 3 : 0) + 3, item.read);
            next.push_back(item);
        }
        if (!layer_quotas.empty()) {
            if (layer_quotas.size() != next.size()) {
                throw std::runtime_error("CACHE_LAYER_QUOTAS must name every configured layer exactly once");
            }
            for (const auto & l : next) {
                const auto item = layer_quotas.find(l.id);
                if (item == layer_quotas.end() || item->second > size_t(per_layer)) {
                    throw std::runtime_error("CACHE_LAYER_QUOTAS contains an unknown layer or exceeds CACHE_MAX_PER_LAYER");
                }
            }
        }
        release();
        layers = std::move(next);
        std::vector<entry>().swap(entries);
        stats = {}; stats.budget_bytes = budget;
        drop_geometry(); layer_experts = experts;
        quota = per_layer; active = has_token = paused = elastic_prefill = demand_suppressed = false;
        if (ledger.state().reclaimable_file) {
            GGML_LOG_INFO("[ssd_cpu_sink_cache] reclaimable_file=1 active_file_counts_as_headroom=1 inactive_file_counts_as_headroom=1\n");
        }
        if (!layer_quotas.empty() || ledger.state().reserve != 2ull * 1024 * 1024 * 1024) {
            GGML_LOG_INFO("[ssd_cpu_sink_cache] fixed_layer_quotas=%zu reserve_bytes=%llu\n",
                    layer_quotas.size(), (unsigned long long) ledger.state().reserve);
        }
        if (elastic) {
            GGML_LOG_INFO(
                    "[ssd_cpu_sink_cache] elastic=1 prefill_slots=%zu reserve_bytes=%llu mapping=retained\n",
                    prefill_slots, (unsigned long long) ledger.state().reserve);
        }
        if (partial_reclaim) {
            GGML_LOG_INFO(
                    "[ssd_cpu_sink_cache] partial_reclaim=1 reserve_bytes=%llu mapping=retained_on_known_pressure\n",
                    (unsigned long long) ledger.state().reserve);
        }
    }
    void begin(uint64_t next_epoch, uint64_t next_token, bool decode) {
        if (!decode) {
            // No run can be in flight under run_mutex. The optional read-only
            // prefill path may lease retained valid entries, but never trains,
            // admits or evicts here. Recheck headroom before each grouped
            // workspace/stream; an error or explicit configure still unmaps.
            if (elastic && arena) {
                shrink_to(prefill_slots, false, "prefill_phase", true);
                elastic_prefill = true;
                const bool room = partial_reclaim
                        ? reclaim_for_guard(0, "prefill_headroom", true) : guard(0);
                if (room) {
                    GGML_LOG_INFO(
                            "[ssd_cpu_sink_cache] retained_prefill=1 elastic=1 enabled_bytes=%llu resident_bytes=%llu valid_bytes=%llu\n",
                            (unsigned long long) stats.enabled_bytes,
                            (unsigned long long) stats.committed_bytes,
                            (unsigned long long) stats.valid_bytes);
                    for (auto & l : layers) { l.seen = false; }
                } else {
                    ++stats.pressure_stops; count_rejection();
                    GGML_LOG_INFO("[ssd_cpu_sink_cache] paused=1 reason=prefill_headroom term=%s reserve_bytes=%llu\n",
                            binding_term(last_room), (unsigned long long) ledger.state().reserve);
                    release();
                    demand_suppressed = true;
                    if (stats.budget_bytes == auto_budget && !room_sized()) {
                        std::vector<entry>().swap(entries);
                        drop_geometry();
                        stats.capacity_bytes = stats.enabled_bytes = 0;
                    }
                }
            } else if (keep_across_requests && arena &&
                    (partial_reclaim ? reclaim_for_guard(0, "prefill_headroom", true) : guard(0))) {
                if (active) {
                    GGML_LOG_INFO("[ssd_cpu_sink_cache] retained_prefill=1 valid_bytes=%llu\n",
                            (unsigned long long) stats.valid_bytes);
                }
                for (auto & l : layers) { l.seen = false; }
            } else {
                const bool pressure_drop = keep_across_requests && arena;
                if (pressure_drop) {
                    ++stats.pressure_stops; count_rejection();
                    GGML_LOG_INFO("[ssd_cpu_sink_cache] paused=1 reason=prefill_headroom term=%s reserve_bytes=%llu\n",
                            binding_term(last_room), (unsigned long long) ledger.state().reserve);
                }
                release();
                if (pressure_drop) {
                    demand_suppressed = true;
                    if (stats.budget_bytes == auto_budget && !room_sized()) {
                        std::vector<entry>().swap(entries);
                        drop_geometry();
                        stats.capacity_bytes = stats.enabled_bytes = 0;
                    }
                }
            }
            active = has_token = paused = false;
            return;
        }
        demand_suppressed = false;
        return_borrowed(-1); // decode's layers keep their own slots
        // A retained mapping is bound to the model/context epoch even after
        // prefill cleared has_token. Per-entry file identity keys also reject fd reuse.
        if (keep_across_requests && arena && next_epoch != epoch && !adopt) { release(); }
        // The first decode token after a prefill: the ledger no longer holds the prefill's pages, and the slots the
        // prefill gave back come back as far as the room allows now.
        if (!has_token) {
            ledger.set_prefill_pages(0);
            regrow(adopt ? "load" : "prefill");
        } else if (room_sized()) {
            // A later token: the room can grow at times nothing here can know (a GPU driver frees a prompt's buffers
            // after the GPU's next work, another process exits), while the admission's reclaim gives slots back at
            // once when it is short. The cache follows it both ways at the token boundary.
            regrow("decode", true);
        }
        adopt = false;
        // A decode step may move past several positions (a verified draft's rows) or back to an earlier one (the rows
        // it rejected): the experts held do not depend on the position, so only another epoch releases them.
        if (has_token && next_epoch != epoch) { release(); }
        if (elastic) { grow_decode(); }
        epoch = next_epoch; token = next_token; active = has_token = true;
        if (policy == decay || policy == count_decay2) { ++age_steps; }
        if (policy == decay && age_steps % 32 == 0) {
            for (auto & l : layers) {
                for (auto & item : l.frequency) { item.second >>= 1; }
            }
        }
    }
    // Room for the cache's own admission: both terms (room.h), and only under a readable finite envelope. full_boost:
    // the system term at the kernel's full watermark boost, as the arbiter's take and make_room measure it.
    room_state check_room(uint64_t extra, uint64_t * shortage, uint64_t * surplus = nullptr, bool full_boost = false) const {
        if (shortage) { *shortage = 0; }
        if (surplus) { *surplus = 0; }
        const auto r = decode_projection ? ledger.project_decode_capacity(extra, full_boost) : ledger.measure(extra, full_boost);
        last_room = r;
        if (r.cgroup == room_unreadable) { return room_unreadable; }
        if (shortage) { *shortage = r.shortage(); }
        if (surplus) { *surplus = r.surplus(); }
        return r.fits() ? room_ok : room_pressure;
    }
    std::pair<uint64_t, double> score(size_t layer_id, int32_t expert) const {
        if (policy == count_decay2) {
            const auto & item = layers.at(layer_id);
            const auto found = item.count_frequency.find(expert);
            const double value = found == item.count_frequency.end() ? 0.0 : found->second;
            return { 0, value * std::exp2(-double(age_steps - item.count_step) / count_decay_half_life) };
        }
        const auto & counts = layers.at(layer_id).frequency;
        const auto found = counts.find(expert);
        return { found == counts.end() ? uint64_t(0) : found->second, 0.0 };
    }
    bool colder(size_t left, size_t right) const {
        const entry & a = entries[left];
        const entry & b = entries[right];
        if (a.valid != b.valid) { return !a.valid; }
        const auto a_score = score(a.layer_index, a.id);
        const auto b_score = score(b.layer_index, b.id);
        if (policy != lru && a_score != b_score) { return a_score < b_score; }
        if (a.last_touch != b.last_touch) { return a.last_touch < b.last_touch; }
        return left < right;
    }
    size_t enabled_slots() const {
        return size_t(std::count_if(entries.begin(), entries.end(), [](const entry & e) { return e.enabled; }));
    }
    size_t shrink_to(size_t target, bool guard_reclaim, const char * reason, bool strict) {
        if ((!elastic && !partial_reclaim) || target > entries.size() || !stride || !page_slots()) {
            throw std::runtime_error("invalid CPU sink cache shrink");
        }
        const size_t before = enabled_slots();
        if (target >= before) { return before; }
        const uint64_t started = ggml_time_us();
        const uint64_t released_before = stats.released_bytes;
        const auto idle = [](const entry & e) { return e.enabled && !e.leases && !e.reserved && !e.protected_now && !e.inflight; };
        const auto give_back = [&](size_t index) {
            entry & e = entries[index];
            const uint64_t bytes = slot_bytes(index);
            if (e.resident) {
                if (arena && before_discard) { before_discard(before_discard_arg, index, 1); }
                if (!arena || !ssd::platform::arena_discard(arena + offsets[index], size_t(bytes))) {
                    const auto error = detail::cache_sys_error("CPU sink cache slot discard");
                    release();
                    throw error;
                }
                e.resident = false;
                e.was_released = true;
                stats.committed_bytes -= bytes;
                stats.released_bytes = add(stats.released_bytes, bytes);
            }
            if (e.valid) {
                e.valid = false;
                stats.valid_bytes -= bytes;
                ++stats.evictions;
            }
            e.enabled = false;
            stats.enabled_bytes -= bytes;
        };
        size_t left = before;
        // For non-strict guard reclaims with a VRAM tier, shed idle redundant VRAM backup copies
        // (and empty resident slots) cross-layer before uniform per-layer shrinking so layers with
        // high VRAM residency yield duplicate backups instead of forcing low-VRAM layers to drop
        // unique RAM-only experts.
        if (tier_held && guard_reclaim && !strict && left > target) {
            std::vector<std::pair<int, size_t>> redundant;
            for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
                const auto & item = layers[layer_index];
                find_backups(item, layer_index);
                for (size_t index = item.begin; index < item.begin + item.count; ++index) {
                    const entry & e = entries[index];
                    if (!idle(e)) { continue; }
                    if (!e.valid && e.resident) { redundant.emplace_back(0, index); }
                    else if (e.valid && backup_slots[index - item.begin]) { redundant.emplace_back(1, index); }
                }
            }
            std::sort(redundant.begin(), redundant.end(), [&](const auto & a, const auto & b) {
                if (a.first != b.first) { return a.first < b.first; }
                return colder(a.second, b.second);
            });
            for (size_t k = 0; k < redundant.size() && left > target; ++k, --left) {
                give_back(redundant[k].second);
            }
        }
        if (left > target) {
            const auto wanted_per_layer = uniform_wanted(target, true);
            for (size_t layer_index = 0; layer_index < layers.size() && left > target; ++layer_index) {
                const auto & item = layers[layer_index];
                const size_t wanted = wanted_per_layer[layer_index];
                if (wanted > item.count) { throw std::runtime_error("cache shrink target exceeds a layer's maximum quota"); }
                size_t have = 0;
                std::vector<size_t> candidates;
                candidates.reserve(item.count);
                for (size_t index = item.begin; index < item.begin + item.count; ++index) {
                    if (!entries[index].enabled) { continue; }
                    ++have;
                    if (idle(entries[index])) { candidates.push_back(index); }
                }
                if (have <= wanted) { continue; }
                find_backups(item, layer_index);
                const auto rank = [&](size_t idx) -> int {
                    if (!entries[idx].valid) { return 0; }
                    return backup_slots[idx - item.begin] ? 1 : 2;
                };
                std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
                    const int ra = rank(a), rb = rank(b);
                    if (ra != rb) { return ra < rb; }
                    return colder(a, b);
                });
                const size_t count = std::min(std::min(have - wanted, candidates.size()), left - target);
                for (size_t offset = 0; offset < count; ++offset) { give_back(candidates[offset]); }
                left -= count;
            }
        }
        // For room (a guard's reclaim): what a layer could not give, its slots past its share busy (a run's leases, a
        // read-ahead's reads into the slots other layers lent it), the coldest idle slots of the others give, so that
        // the shrink stops short only where every slot is busy. A request's prefill takes room as it goes, and a
        // shrink that stopped short would leave its guard to drop the whole cache. enable_to evens the layers again.
        left = enabled_slots();
        if (guard_reclaim && left > target) {
            std::vector<uint8_t> is_backup(entries.size(), 0);
            if (tier_held) {
                for (size_t li = 0; li < layers.size(); ++li) {
                    const auto & item = layers[li];
                    find_backups(item, li);
                    for (size_t k = 0; k < item.count && item.begin + k < entries.size(); ++k) {
                        if (backup_slots[k]) { is_backup[item.begin + k] = 1; }
                    }
                }
            }
            std::vector<size_t> others;
            for (size_t index = 0; index < entries.size(); ++index) { if (idle(entries[index])) { others.push_back(index); } }
            const auto rank = [&](size_t idx) -> int {
                if (!entries[idx].valid) { return 0; }
                return is_backup[idx] ? 1 : 2;
            };
            std::sort(others.begin(), others.end(), [&](size_t a, size_t b) {
                const int ra = rank(a), rb = rank(b);
                if (ra != rb) { return ra < rb; }
                return colder(a, b);
            });
            for (size_t k = 0; k < others.size() && left > target; ++k, --left) { give_back(others[k]); }
        }
        const size_t after = enabled_slots();
        if (strict && after != target) {
            throw std::runtime_error("elastic CPU sink cache shrink found a busy slot at a phase boundary");
        }
        if (after < before) {
            ++stats.shrink_ops;
            if (guard_reclaim) { ++stats.guard_reclaims; }
            stats.shrink_us = add(stats.shrink_us, ggml_time_us() - started);
            GGML_LOG_INFO(
                    "[ssd_cpu_sink_cache] cache_shrink=1 reason=%s target_slots=%zu before_slots=%zu after_slots=%zu released_bytes=%llu valid_bytes=%llu\n",
                    reason, target, before, after,
                    (unsigned long long) (stats.released_bytes - released_before),
                    (unsigned long long) stats.valid_bytes);
        }
        return after;
    }
    void grow_decode() {
        if (!elastic || !elastic_prefill || entries.empty()) { elastic_prefill = false; return; }
        const size_t before = enabled_slots();
        for (auto & e : entries) { e.enabled = true; }
        stats.enabled_bytes = offsets.back();
        elastic_prefill = false;
        if (before != entries.size()) {
            ++stats.phase_grows;
            GGML_LOG_INFO(
                    "[ssd_cpu_sink_cache] elastic_grow=1 before_slots=%zu after_slots=%zu resident_bytes=%llu\n",
                    before, entries.size(), (unsigned long long) stats.committed_bytes);
        }
    }
    // Slots given back until the room for `extra` fits; full_boost for the host arbiter's admissions (the context's
    // reclaimer), which measure at the full watermark boost: stopping at MemAvailable as it is would leave them short by
    // the boost's headroom.
    bool reclaim_for_guard(uint64_t extra, const char * reason, bool full_boost = false) {
        stats.last_guard_extra_bytes = extra;
        stats.peak_guard_extra_bytes = std::max(stats.peak_guard_extra_bytes, extra);
        uint64_t shortage = 0;
        room_state state = check_room(extra, &shortage, nullptr, full_boost);
        if (state == room_ok) { return true; }
        if (state == room_unreadable || !partial_reclaim || !arena || !stride) { return false; }
        size_t before = enabled_slots();
        while (state == room_pressure && before) {
            // at least the shortage in the largest slots: the loop measures again after each shrink
            const size_t slots = size_t(std::min<uint64_t>(before, ceil_div(shortage, stride)));
            const size_t after = shrink_to(before - std::max<size_t>(slots, 1), true, reason, false);
            if (after >= before) { break; }
            before = after;
            state = check_room(extra, &shortage, nullptr, full_boost);
        }
        return state == room_ok;
    }
    // A decode run of several rows whose later row the cache refused (a pause, a rejected admission): its earlier rows'
    // hits lost their protection or their slots, so the run reads every expert. Their admissions go back unreserved,
    // as a rejected admission's do.
    void drop_run(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current) {
        for (auto & r : requests) {
            if (r.cache_admit >= 0 && size_t(r.cache_admit) < entries.size()) { entries[size_t(r.cache_admit)].reserved = false; }
            r.cache_hit = r.cache_admit = -1;
        }
        for (auto & e : entries) { e.protected_now = false; }
        current.cache_hits = current.cache_hit_bytes = current.cache_new_slot_bytes = 0;
    }
    void reject_admission(std::vector<expert_request> & requests, ssd_cpu_sink_stats & current, const char * reason) {
        count_rejection();
        if (!partial_reclaim) { pause(requests, current, reason, binding_term(last_room)); return; }
        for (auto & r : requests) {
            if (r.cache_admit >= 0) { entries[size_t(r.cache_admit)].reserved = false; }
            r.cache_hit = r.cache_admit = -1;
        }
        for (auto & e : entries) { e.protected_now = false; }
        current.cache_hits = current.cache_new_slot_bytes = 0;
        ++stats.pressure_stops;
        GGML_LOG_INFO(
                "[ssd_cpu_sink_cache] admission_rejected=1 reason=%s term=%s mapping_retained=1 reserve_bytes=%llu extra_bytes=%llu enabled_slots=%zu\n",
                reason, binding_term(last_room), (unsigned long long) ledger.state().reserve,
                (unsigned long long) stats.last_guard_extra_bytes, enabled_slots());
    }
    // A role by its file, its first byte and its bytes (the expert layout's), whatever its read.
    static source_key key(const ssd_cpu_sink_source & s) {
        const auto v = ssd_vram_source_identity(s.file, s.offset + s.data_offset, s.payload_nbytes);
        return { v.device, v.inode, v.size, v.offset, v.bytes, v.mtime_s, v.mtime_ns, v.ctime_s, v.ctime_ns, v.inode_hi };
    }
    static bool matches(const entry & e, const expert_request & r) {
        for (int role = 0; role < 3; ++role) { if (!(e.source[role] == key(r.role[role]))) { return false; } }
        return true;
    }
    // The cache without a geometry: no slot has a size or a place.
    void drop_geometry() {
        stride = 0; offsets.clear(); max_page_tables = 0;
        for (auto & l : layers) { l.stride = 0; std::fill(l.role_bytes, l.role_bytes + 3, 0); l.slot_touch = l.slot_tables = 0; }
    }
    // The bytes of slot `index` (an entry of the arena).
    uint64_t slot_bytes(size_t index) const { return offsets[index + 1] - offsets[index]; }
    // Whether every slot starts and ends on a page, which a slot that gives its own pages back does.
    bool page_slots() const {
        if (stride % page_size) { return false; }
        for (const auto & l : layers) { if (l.stride % page_size) { return false; } }
        return true;
    }
    // Each entry's place in the arena: the layers' slots one layer after the other, each its layer's size (a global
    // allocation's, any layer's, the largest).
    void layout_slots() {
        offsets.assign(entries.size() + 1, 0);
        std::vector<size_t> size(entries.size(), stride);
        if (allocation != global) {
            for (const auto & l : layers) {
                for (size_t i = l.begin; i < l.begin + l.count && i < entries.size(); ++i) { size[i] = l.stride; }
            }
        }
        for (size_t i = 0; i < entries.size(); ++i) { offsets[i + 1] = add(offsets[i], size[i]); }
        max_page_tables = 0;
        for (auto & l : layers) {
            const uint64_t bytes = allocation == global ? stride : l.stride;
            l.slot_touch = slot_cost(bytes);
            l.slot_tables = slot_page_tables(slot_payload_bytes(bytes));
            if (allocation != global) { max_page_tables = add(max_page_tables, multiply(l.count, l.slot_tables)); }
        }
        if (allocation == global) {
            max_page_tables = multiply(entries.size(), slot_page_tables(slot_payload_bytes(stride)));
        }
    }
    size_t active_layers() const {
        size_t count = 0;
        for (const auto & l : layers) { count += !l.homed; }
        return count;
    }
    size_t active_slot_limit() const {
        if (allocation == global) {
            return active_layers() ? (entries.empty() ? static_cast<size_t>(multiply(layers.size(), uint64_t(quota))) : entries.size()) : 0;
        }
        size_t total = 0;
        for (const auto & l : layers) {
            if (!l.homed) { total = size_t(add(total, entries.empty() ? uint64_t(quota) : uint64_t(l.count))); }
        }
        return total;
    }
    // Distribute `target` slots evenly across non-homed layers (respecting each layer's cap).
    // Homed layers always receive wanted = 0.
    std::vector<size_t> uniform_wanted(size_t target, bool use_entry_counts) const {
        std::vector<size_t> wanted(layers.size(), 0);
        if (!target) { return wanted; }
        std::vector<size_t> active;
        active.reserve(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].homed) { active.push_back(i); }
        }
        if (active.empty()) { return wanted; }
        size_t assigned = 0;
        for (size_t k = 0; k < active.size(); ++k) {
            const size_t i = active[k];
            const size_t cap = use_entry_counts ? layers[i].count : size_t(quota);
            const size_t share = target / active.size() + (k < target % active.size());
            wanted[i] = std::min(cap, share);
            assigned += wanted[i];
        }
        while (assigned < target) {
            bool progressed = false;
            for (size_t i : active) {
                const size_t cap = use_entry_counts ? layers[i].count : size_t(quota);
                if (wanted[i] < cap && assigned < target) {
                    ++wanted[i];
                    ++assigned;
                    progressed = true;
                }
            }
            if (!progressed) { break; }
        }
        return wanted;
    }
    // Exclude layers natively homed in GPU memory from RAM cache capacity so 100% of remaining
    // cache budget concentrates on unheld layers; re-enables layers automatically on eviction.
    void set_homed_layers(const int32_t * ids, size_t n) {
        std::vector<int32_t> next;
        if (ids && n) {
            next.assign(ids, ids + n);
            std::sort(next.begin(), next.end());
            next.erase(std::unique(next.begin(), next.end()), next.end());
        }
        if (next == homed_ids) { return; }
        homed_ids = std::move(next);
        bool changed = false;
        bool any_newly_homed = false;
        bool any_newly_unhomed = false;
        for (auto & l : layers) {
            const bool now_homed = std::binary_search(homed_ids.begin(), homed_ids.end(), l.id);
            if (now_homed != l.homed) {
                l.homed = now_homed;
                changed = true;
                if (now_homed) { any_newly_homed = true; } else { any_newly_unhomed = true; }
            }
        }
        if (!changed || !stride || entries.empty()) { return; }
        if (!room_sized()) {
            release();
            std::vector<entry>().swap(entries);
            drop_geometry();
            stats.capacity_bytes = stats.enabled_bytes = 0;
            return;
        }
        const auto idle = [](const entry & e) {
            return e.enabled && !e.leases && !e.reserved && !e.protected_now && !e.inflight;
        };
        const auto give_back = [&](size_t index) {
            entry & e = entries[index];
            const uint64_t bytes = slot_bytes(index);
            if (e.resident) {
                if (arena && before_discard) { before_discard(before_discard_arg, index, 1); }
                if (!arena || !ssd::platform::arena_discard(arena + offsets[index], size_t(bytes))) {
                    const auto error = detail::cache_sys_error("CPU sink cache homed-layer discard");
                    release();
                    throw error;
                }
                e.resident = false;
                e.was_released = true;
                stats.committed_bytes -= bytes;
                stats.released_bytes = add(stats.released_bytes, bytes);
            }
            if (e.valid) {
                e.valid = false;
                stats.valid_bytes -= bytes;
                ++stats.evictions;
            }
            e.enabled = false;
            stats.enabled_bytes -= bytes;
        };
        const bool can_discard = !arena || (gives_room_back() && page_slots());
        if (any_newly_homed && can_discard) {
            for (const auto & l : layers) {
                if (!l.homed) { continue; }
                for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                    if (idle(entries[i])) { give_back(i); }
                }
            }
        }
        if (any_newly_unhomed && active_layers() > 0) {
            const size_t current_enabled = enabled_slots();
            const size_t target = std::min(current_enabled, active_slot_limit());
            if (target > 0 && can_discard) {
                const auto wanted = uniform_wanted(target, true);
                for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
                    const auto & l = layers[layer_index];
                    if (l.homed) { continue; }
                    size_t have = 0;
                    std::vector<size_t> candidates;
                    for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                        if (!entries[i].enabled) { continue; }
                        ++have;
                        if (idle(entries[i])) { candidates.push_back(i); }
                    }
                    if (have <= wanted[layer_index]) { continue; }
                    std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) { return colder(a, b); });
                    const size_t drop = std::min(have - wanted[layer_index], candidates.size());
                    for (size_t k = 0; k < drop; ++k) { give_back(candidates[k]); }
                }
                enable_to(target);
            }
        }
        stats.capacity_bytes = stats.enabled_bytes;
    }
    // How many of `n` slots the allocation gives each layer (global: all of them to every layer; explicit quotas: each
    // layer its quota, whatever n). Homed layers always receive 0 slots.
    std::vector<size_t> assign(size_t n) const {
        if (!layer_quotas.empty()) {
            std::vector<size_t> counts(layers.size(), 0);
            for (size_t i = 0; i < layers.size(); ++i) {
                counts[i] = layers[i].homed ? 0 : layer_quotas.at(layers[i].id);
            }
            return counts;
        }
        if (allocation == global) {
            return std::vector<size_t>(layers.size(), active_layers() ? n : 0);
        }
        if (allocation == uniform) {
            return uniform_wanted(n, false);
        }
        std::vector<size_t> counts(layers.size(), 0);
        size_t assigned = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].homed) { continue; }
            counts[i] = std::min(size_t(quota), n - assigned);
            assigned += counts[i];
        }
        return counts;
    }
    // What `n` slots take as the allocation gives them out, a slot of a layer whose slots are `strides[i]` bytes taking
    // size(strides[i]): its bytes, or what its first touch costs.
    template<class F> uint64_t slots_cost(size_t n, const std::vector<size_t> & strides, F size) const {
        if (allocation == global) { return n ? multiply(n, size(strides.empty() ? 0 : strides[0])) : 0; }
        const auto counts = assign(n);
        uint64_t total = 0;
        for (size_t i = 0; i < counts.size(); ++i) { if (counts[i]) { total = add(total, multiply(counts[i], size(strides[i]))); } }
        return total;
    }
    // The metadata of `slots` slots: their entries and their places in the arena (offsets).
    uint64_t metadata_cost(size_t slots) const {
        if (!slots) { return 0; }
        return add(allocation_cost(multiply(slots, sizeof(entry))), allocation_cost(multiply(add(slots, 1), sizeof(uint64_t))));
    }
    // The pages a slot of `bytes` commits at its first touch: the arena is page aligned, and a slot that is not a
    // whole number of pages can straddle one more.
    uint64_t slot_payload_bytes(uint64_t bytes) const {
        return multiply(add(ceil_div(bytes, page_size), bytes % page_size != 0), page_size);
    }
    // A slot's first touch: its pages and amortized shared-arena page tables.
    uint64_t slot_cost(uint64_t bytes) const {
        const uint64_t payload = slot_payload_bytes(bytes);
        return add(payload, slot_page_tables(payload));
    }
    // Each layer's slot: its roles' reads one after the other (a global allocation's slots: the largest layer's). A
    // slot that gives its own pages back starts on a page. Roles pad to 4 KiB, which is less than the 16 KiB pages of
    // Apple silicon.
    std::vector<size_t> layer_strides(size_t & largest, size_t & smallest) const {
        std::vector<size_t> strides(layers.size());
        largest = 0; smallest = SIZE_MAX;
        for (size_t i = 0; i < layers.size(); ++i) {
            const uint64_t * bytes = layers[i].read;
            uint64_t sum = add(add(bytes[0], bytes[1]), bytes[2]);
            if (gives_room_back() && sum) { sum = multiply(ceil_div(sum, page_size), page_size); }
            if (!sum || sum > std::numeric_limits<size_t>::max()) { throw std::runtime_error("invalid CPU sink cache stride"); }
            strides[i] = size_t(sum);
            largest = std::max(largest, strides[i]);
            smallest = std::min(smallest, strides[i]);
        }
        if (allocation == global) { std::fill(strides.begin(), strides.end(), largest); smallest = largest; }
        return strides;
    }
    // The most slots, up to every active (non-homed) layer's quota, that `room` holds as the allocation gives them out,
    // a slot taking size(its layer's stride).
    template<class F> size_t most_slots(uint64_t room, const std::vector<size_t> & strides, F size) const {
        const size_t active = allocation == global ? (active_layers() ? layers.size() : 0) : active_layers();
        size_t low = 0, high = static_cast<size_t>(multiply(active, uint64_t(quota)));
        while (low < high) {
            const size_t middle = low + (high - low + 1) / 2;
            if (slots_cost(middle, strides, size) <= room) { low = middle; }
            else { high = middle - 1; }
        }
        return low;
    }
    // What the slots enable_to(target) enables take, each active (non-homed) layer its share of slots of its own size
    // (uniform allocation, as a cache that enables slots has): their bytes, or (touch) what their first touches cost.
    uint64_t enabled_cost(size_t target, bool touch) const {
        const auto wanted = uniform_wanted(target, true);
        uint64_t total = 0;
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            const auto & item = layers[layer_index];
            total = add(total, multiply(wanted[layer_index], touch ? item.slot_touch : uint64_t(item.stride)));
        }
        return total;
    }
    // The most slots enable_to may enable within `bytes`.
    size_t enabled_within(uint64_t bytes) const {
        size_t low = 0, high = active_slot_limit();
        while (low < high) {
            const size_t middle = low + (high - low + 1) / 2;
            if (enabled_cost(middle, false) <= bytes) { low = middle; }
            else { high = middle - 1; }
        }
        return low;
    }
    // Sizes the cache once (each layer's slots hold any expert of that layer); a cache with a geometry keeps it.
    bool geometry(size_t max_requests) {
        if (stride) { return true; }
        if (layers.empty()) { return false; }
        size_t largest = 0, smallest = 0;
        const std::vector<size_t> strides = layer_strides(largest, smallest);
        const auto bytes_of = [](size_t s) { return uint64_t(s); };
        uint64_t budget = stats.budget_bytes;
        if (budget == auto_budget) {
            // With a GPU tier on a unified-memory GPU the tier keeps the same experts in the same DRAM and
            // computes them faster, so the RAM cache keeps only the slots the next-layer prefetch lands in.
            // Otherwise, a unified GPU without a tier included, it takes what the guard would admit now: the room at
            // the full watermark boost, as the take that admits its slots measures it (budget-linux.h).
            // The receipt names both terms: on a discrete GPU the cgroup term should be the smaller one.
            uint64_t surplus = 0;
            const room_state state = check_room(0, nullptr, &surplus, true);
            uint64_t staging = 0;
            for (size_t i = 0; i < strides.size(); ++i) {
                if (!layers[i].homed) { staging = add(staging, strides[i]); }
            }
            const uint64_t staging_budget = multiply(uint64_t(std::max(1, staging_per_layer)), staging);
            budget = state == room_ok ? (tier_caches ? std::min(staging_budget, surplus) : surplus) : 0;
            const auto & r = last_room;
            // binding: the term that sizes the cache, or the short one when the room is already taken
            GGML_LOG_INFO("[ssd_cpu_sink_cache] auto_budget=%llu unified=%d tier=%d slot_bytes=%zu smallest_slot_bytes=%zu cgroup_surplus=%llu system_surplus=%llu available=%llu floor=%llu binding=%s\n",
                    (unsigned long long) budget, int(ledger.state().unified), int(tier_caches), largest, smallest,
                    (unsigned long long) (r.cgroup == room_unreadable ? 0 : r.cgroup_surplus), (unsigned long long) r.system_surplus,
                    (unsigned long long) r.available, (unsigned long long) r.floor,
                    state == room_unreadable ? "unreadable" : state == room_pressure ? binding_term(r) :
                    !r.system || r.cgroup_surplus <= r.system_surplus ? "cgroup" : "system");
        }
        // The slots the cache may ever hold: every expert of every layer up to the per-layer quota. A cache sized
        // from the room (room_sized) keeps that many slots' metadata and address space, holds `fits` of them now and
        // grows into the rest as the room allows at later requests (regrow); every other cache holds all of its slots.
        const size_t limit = static_cast<size_t>(multiply(layers.size(), uint64_t(quota)));
        const bool sized = room_sized();
        size_t count = layer_quotas.empty() ? most_slots(budget, strides, bytes_of) : 0, fits = count;
        if (!layer_quotas.empty()) {
            // the quotas' slots fill the budget: it holds them, and no slot more unless they are every slot there is
            size_t total = 0;
            for (const auto & item : layer_quotas) { total = size_t(add(total, item.second)); }
            const uint64_t used = slots_cost(total, strides, bytes_of);
            if (used > budget || (budget - used >= smallest && total < limit)) {
                throw std::runtime_error("CACHE_LAYER_QUOTAS sum must equal the cache budget's physical slot count");
            }
            count = fits = total;
        }
        if (stats.budget_bytes == auto_budget && !tier_caches && layer_quotas.empty()) {
            // Price the same page rounding/tables and allocation guards used
            // by admission. Payload-only division can spend their headroom,
            // making an automatically chosen arena pause before it fills.
            const auto first_touch = [&](size_t s) { return slot_cost(s); };
            const bool frequencies = policy == count_decay2 || policy == lfu || policy == decay;
            const uint64_t node = sizeof(std::pair<const int32_t, uint64_t>) + 4 * sizeof(void *);
            const uint64_t node_storage = frequencies
                    ? allocation_cost(multiply(multiply(layers.size(), uint64_t(layer_experts)), node)) : 0;
            const uint64_t node_guard = frequencies ? multiply(max_requests, allocation_cost(node)) : 0;
            // a room-sized cache's metadata covers every slot it may hold, whatever it holds now
            const auto cost = [&](size_t slots) {
                if (!slots) { return uint64_t(0); }
                return add(add(slots_cost(slots, strides, first_touch), metadata_cost(sized ? limit : slots)),
                           add(add(node_storage, node_guard), 64 * 1024));
            };
            size_t low = 0, high = count;
            while (low < high) {
                const size_t middle = low + (high - low + 1) / 2;
                if (cost(middle) <= budget) { low = middle; }
                else { high = middle - 1; }
            }
            fits = count = low;
            if (sized) { count = limit; }
            slot_cost_bytes = slot_cost(largest);
            metadata_bytes = add(add(node_storage, node_guard), 64 * 1024);
            GGML_LOG_INFO(
                    "[ssd_cpu_sink_cache] auto_capacity_bytes=%llu capacity_cost_bytes=%llu surplus_bytes=%llu slot_cost_bytes=%llu metadata_node_storage_bytes=%llu metadata_guard_bytes=%llu limit_slots=%zu\n",
                    (unsigned long long) slots_cost(fits, strides, bytes_of), (unsigned long long) cost(fits),
                    (unsigned long long) budget, (unsigned long long) slot_cost_bytes,
                    (unsigned long long) node_storage, (unsigned long long) node_guard, sized ? limit : fits);
        }
        const uint64_t capacity = slots_cost(fits, strides, bytes_of);
        if (elastic && prefill_slots > count) {
            throw std::runtime_error("CACHE_PREFILL_SLOTS exceeds the decode cache slot count");
        }
        uint64_t arena_addressable = slots_cost(count, strides, bytes_of);
        if (sized) {
            arena_addressable = 0;
            for (const size_t s : strides) { arena_addressable = add(arena_addressable, multiply(uint64_t(quota), s)); }
        }
        if (count > size_t(INT_MAX) || count > entries.max_size() ||
                arena_addressable > uint64_t(std::numeric_limits<ptrdiff_t>::max())) {
            throw std::runtime_error("CPU sink cache geometry exceeds addressable storage");
        }
        const auto sized_layers = [&]() {
            for (size_t i = 0; i < layers.size(); ++i) {
                auto & l = layers[i];
                l.stride = strides[i];
                std::copy(l.read, l.read + 3, l.role_bytes);
            }
            stride = largest;
        };
        // Check before vector value-initialization can touch metadata pages.
        // Existing allocations are already included in memory.current.
        auto metadata_ticket = take_guard(metadata_cost(count));
        if (!metadata_ticket && sized) {
            // The room holds not even the metadata now: no cache until a later request finds room (regrow).
            release();
            std::vector<entry>().swap(entries);
            for (auto & l : layers) { l.begin = l.count = 0; }
            sized_layers();
            layout_slots();
            stats.capacity_bytes = stats.enabled_bytes = 0;
            return true;
        }
        if (!metadata_ticket) { return false; }
        std::vector<entry> next(count);
        metadata_ticket.value.commit();
        release();
        // Geometry is first learned during the first decode token's prepare.
        age_steps = active ? 1 : 0;
        sized_layers();
        entries = std::move(next);
        // For a room-sized cache, every layer keeps `quota` virtual slots in the arena so a
        // homed layer evicted back to the SSD sink later can seamlessly enable slots without
        // remapping the arena; enable_to() enables slots only on non-homed layers.
        const auto counts = sized ? std::vector<size_t>(layers.size(), size_t(quota)) : assign(count);
        size_t assigned = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto & l = layers[i];
            l.begin = assigned;
            l.count = counts[i];
            if (allocation == global) { l.begin = 0; l.count = count; }
            if (allocation == global) { continue; }
            for (size_t index = l.begin; index < l.begin + l.count; ++index) {
                entries[index].layer_index = i;
            }
            assigned += l.count;
        }
        layout_slots();
        stats.capacity_bytes = capacity;
        if (sized) {
            for (auto & e : entries) { e.enabled = false; }
            stats.enabled_bytes = 0;
            enable_to(fits);
        } else {
            for (auto & e : entries) { e.enabled = true; }
            stats.enabled_bytes = capacity;
        }
        return true;
    }
    // A cache sized from the room (an automatic budget for the RAM cache itself: no unified GPU tier, uniform
    // allocation, partial reclaim or none): its arena may hold every slot, and how many it holds follows the room.
    bool room_sized() const {
        return stats.budget_bytes == auto_budget && !tier_caches && allocation == uniform && layer_quotas.empty() &&
            !elastic;
    }
    // Enables slots evenly across active (non-homed) layers until `target` are enabled; disables none.
    void enable_to(size_t target) {
        if (layers.empty()) { return; }
        const auto wanted = uniform_wanted(target, true);
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            const auto & item = layers[layer_index];
            size_t have = 0;
            for (size_t i = item.begin; i < item.begin + item.count; ++i) { have += entries[i].enabled; }
            for (size_t i = item.begin; i < item.begin + item.count && have < wanted[layer_index]; ++i) {
                if (entries[i].enabled) { continue; }
                entries[i].enabled = true; ++have;
                stats.enabled_bytes = add(stats.enabled_bytes, slot_bytes(i));
            }
        }
    }
    // later: a later row of a decode run of several rows (the sink's prepare_rows_cache), which computes its rows after
    // all of their lookups. What its earlier rows hit stays protected and what they admitted stays reserved, and a
    // reserved entry is a hit, as the rows' own runs found it once the earlier row had admitted it.
    void prepare(std::vector<expert_request> & requests, int32_t id, ssd_cpu_sink_stats & current, bool later = false) {
        if (!active || paused || !stats.budget_bytes) { return; }
        auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == id; });
        if (found == layers.end()) { return; }
        try {
            if (!requests.empty() && !geometry(requests.size())) { reject_admission(requests, current, "cgroup_metadata_headroom"); return; }
        } catch (const std::bad_alloc &) { pause(requests, current, "metadata_allocation_failed"); return; }
        layer & l = *found;
        const size_t layer_index = size_t(found - layers.begin());
        if (!l.count) { return; }
        // A later row of a decode ubatch (a draft's rows) runs the layer again within the token: it takes its hits and
        // admissions as the first row did, but the token is counted, and the window kept, once.
        const bool repeat = l.seen && l.token == token;
        // Entries from a skipped token are not a previous-token window.
        const bool previous = l.seen && l.token != UINT64_MAX && l.token + 1 == token;
        for (size_t i = l.begin; i < l.begin + l.count; ++i) {
            auto & e = entries[i];
            if (e.leases) { throw std::runtime_error("CPU sink prepare with an outstanding cache lease"); }
            if (later && (e.protected_now || e.reserved)) { continue; }
            e.protected_now = false;
            if (!e.enabled) { e.reserved = false; continue; }
            if (!e.valid) { e.reserved = false; continue; }
            if (e.layer_index != layer_index) { continue; }
            auto r = std::find_if(requests.begin(), requests.end(), [&](const expert_request & request) { return request.id == e.id; });
            if ((policy == window && !repeat && (!previous || r == requests.end())) ||
                    (r != requests.end() && !matches(e, *r))) {
                e.valid = e.reserved = false; ++stats.evictions; stats.valid_bytes -= slot_bytes(i);
            }
        }
        l.seen = true; l.token = token;
        if (!repeat && policy == count_decay2) {
            size_t nodes = 0;
            for (const auto & r : requests) { nodes += l.count_frequency.find(r.id) == l.count_frequency.end(); }
            auto frequency_ticket = take_guard(multiply(nodes, allocation_cost(sizeof(std::pair<const int32_t, double>) + 4 * sizeof(void *))));
            if (!frequency_ticket) {
                reject_admission(requests, current, "cgroup_count_frequency_headroom"); return;
            }
            const double factor = std::exp2(-double(age_steps - l.count_step) / count_decay_half_life);
            for (auto & item : l.count_frequency) { item.second *= factor; }
            l.count_step = age_steps;
            try {
                // Selection frequency, independent of routing weight. Count a
                // duplicated ID once per layer/token, as the offline set did.
                for (size_t j = 0; j < requests.size(); ++j) {
                    const auto duplicate = std::find_if(requests.begin(), requests.begin() + j,
                        [&](const expert_request & r) { return r.id == requests[j].id; });
                    if (duplicate == requests.begin() + j) { l.count_frequency[requests[j].id] += 1.0; }
                }
            } catch (const std::bad_alloc &) { pause(requests, current, "count_frequency_allocation_failed"); return; }
            frequency_ticket.value.commit();
        }
        if (!repeat && (policy == lfu || policy == decay)) {
            size_t nodes = 0;
            for (const auto & r : requests) { nodes += l.frequency.find(r.id) == l.frequency.end(); }
            // Each map node may fault a different allocator page/THP. Duplicate
            // IDs deliberately overcount; no allocation occurs before this guard.
            auto frequency_ticket = take_guard(multiply(nodes, allocation_cost(sizeof(std::pair<const int32_t, uint64_t>) + 4 * sizeof(void *))));
            if (!frequency_ticket) {
                reject_admission(requests, current, "cgroup_frequency_headroom"); return;
            }
            try {
                for (const auto & r : requests) {
                    auto & frequency = l.frequency[r.id];
                    if (frequency != UINT64_MAX) { ++frequency; }
                }
            } catch (const std::bad_alloc &) { pause(requests, current, "frequency_allocation_failed"); return; }
            frequency_ticket.value.commit();
        }
        // Protect every resident hit before reserving any direct-read target.
        // A miss at the front of the batch must never overwrite a later hit.
        for (auto & r : requests) {
            for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                if (entries[i].enabled && (entries[i].valid || (later && entries[i].reserved)) &&
                        entries[i].layer_index == layer_index && entries[i].id == r.id && matches(entries[i], r)) {
                    r.cache_hit = int(i);
                    entries[i].protected_now = true;
                    if (entries[i].prefetched) { entries[i].prefetched = false; ++prefetch_hits; }
                    entries[i].last_touch = ++clock;
                    break;
                }
            }
            if (r.cache_hit >= 0) {
                ++current.cache_hits;
                current.cache_hit_bytes = add(current.cache_hit_bytes, slot_bytes(size_t(r.cache_hit)));
            }
        }
        find_backups(l, layer_index);
        for (auto & r : requests) {
            if (r.cache_hit >= 0) { continue; }
            const bool already_reserved = std::any_of(entries.begin() + l.begin, entries.begin() + l.begin + l.count,
                [&](const entry & e) { return e.enabled && e.reserved && e.layer_index == layer_index && e.id == r.id; });
            if (already_reserved) { ++stats.admission_skips; continue; }
            auto free = std::find_if(entries.begin() + l.begin, entries.begin() + l.begin + l.count,
                [](const entry & e) { return e.enabled && !e.valid && !e.reserved && !e.inflight; });
            if (free == entries.begin() + l.begin + l.count && policy != window) {
                auto frequency = [&](const entry & e) { return score(e.layer_index, e.id); };
                bool backup = false; // a backup goes before any other entry, whatever the counts
                for (auto candidate = entries.begin() + l.begin; candidate != entries.begin() + l.begin + l.count; ++candidate) {
                    if (!candidate->enabled || candidate->protected_now || candidate->reserved || candidate->inflight) { continue; }
                    const bool b = backup_slots[size_t(candidate - (entries.begin() + l.begin))] != 0;
                    if (free == entries.begin() + l.begin + l.count || (b && !backup) || (b == backup &&
                            ((policy != lru && frequency(*candidate) < frequency(*free)) ||
                            ((policy == lru || frequency(*candidate) == frequency(*free)) && candidate->last_touch < free->last_touch)))) {
                        free = candidate; backup = b;
                    }
                }
                if (free != entries.begin() + l.begin + l.count && !backup && policy != lru && score(layer_index, r.id) < frequency(*free)) {
                    free = entries.begin() + l.begin + l.count;
                }
                if (free != entries.begin() + l.begin + l.count) {
                    free->valid = false;
                    ++stats.evictions; stats.valid_bytes -= slot_bytes(size_t(free - entries.begin()));
                    if (free->prefetched) { free->prefetched = false; ++prefetch_unused; }
                }
            }
            if (free == entries.begin() + l.begin + l.count) { ++stats.admission_skips; continue; }
            free->id = r.id; free->layer_index = layer_index; free->reserved = true; free->last_touch = ++clock;
            for (int role = 0; role < 3; ++role) { free->source[role] = key(r.role[role]); }
            r.cache_admit = int(free - entries.begin());
        }
        uint64_t new_touch = 0, new_tables = 0;
        for (const auto & r : requests) {
            if (r.cache_admit >= 0 && !entries[r.cache_admit].resident) {
                new_touch = add(new_touch, l.slot_touch);
                new_tables = add(new_tables, l.slot_tables);
            }
        }
        // No unused slot or whole-layer quota is charged here.
        auto slot_ticket = take_guard(add(new_touch, arena ? 0 : 64 * 1024));
        if (!slot_ticket) {
            reject_admission(requests, current, "cgroup_headroom"); return;
        }
        if (!arena && stats.capacity_bytes && !requests.empty()) {
            if (const char * failed = map_arena()) { pause(requests, current, failed); return; }
        }
        count_page_tables(new_tables);
        for (const auto & r : requests) {
            if (r.cache_admit < 0 || entries[r.cache_admit].resident) { continue; }
            const uint64_t bytes = slot_bytes(size_t(r.cache_admit));
            if (entries[r.cache_admit].was_released) {
                stats.refaulted_bytes = add(stats.refaulted_bytes, bytes);
                entries[r.cache_admit].was_released = false;
            }
            // Finish the admitted first touch before publishing resident slots
            // or asynchronous read targets. Only this new slot is written.
            if (!page_in(size_t(r.cache_admit))) { pause(requests, current, "commit_failed"); return; }
            entries[r.cache_admit].resident = true;
            stats.committed_bytes = add(stats.committed_bytes, bytes);
            current.cache_new_slot_bytes = add(current.cache_new_slot_bytes, bytes);
        }
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
        slot_ticket.value.commit();
    }
    // The arena, address space only: the guard admits each resident slot against the cgroup, so the kernel's
    // overcommit heuristic must not refuse a mapping larger than RAM plus swap. Ordinary pages: partial reclaim gives
    // single slots back (arena_discard). Every slot's address space: a room-sized cache grows into the slots it does
    // not hold yet. nullptr, or why it failed.
    const char * map_arena() {
        const uint64_t bytes = offsets.back();
        void * memory = ssd::platform::arena_reserve(size_t(bytes), offsets.data(), gives_room_back() ? entries.size() : 0);
        if (!memory) { return "mmap_failed"; }
        arena = static_cast<char *>(memory); stats.mapped_bytes = bytes;
        if (!ssd::platform::arena_no_hugepage(arena, stats.mapped_bytes)) { return "nohugepage_failed"; }
        demand_suppressed = false;
        return nullptr;
    }
    // Commits the pages of slots [first, first + count) before their first touch, and again after a discard: Windows
    // charges commit here; Linux and macOS charge at the touch. Pages a neighbouring slot shares stay as they are.
    bool commit_slots(size_t first, size_t count) const {
        const uint64_t begin = offsets[first] / page_size * page_size;
        const uint64_t end = ceil_div(offsets[first + count], page_size) * page_size;
        return ssd::platform::arena_commit(arena + begin, size_t(end - begin));
    }
    // A slot's first touch: its pages committed and paged in. It writes only that slot's bytes and reads only the
    // arena's geometry, which no one changes while a read into the arena is in flight (before_unmap), so the I/O thread
    // pages in a read-ahead's fresh slot with it.
    bool page_in(size_t index) const {
        if (!commit_slots(index, 1)) { return false; }
        touch_pages(arena + offsets[index], size_t(slot_bytes(index)), size_t(page_size));
        return true;
    }
    // The amortized page tables slot `index` takes once paged in.
    uint64_t slot_tables(size_t index) const { return slot_page_tables(slot_payload_bytes(slot_bytes(index))); }
    // The room `slots` first touches of the largest slots take: their pages and page tables.
    uint64_t first_touch_bytes(uint64_t slots) const { return multiply(slots, slot_cost(stride)); }
    // The page tables `tables` paged in slots take. A discard may retain upper-level page tables. Keep a lifetime
    // upper bound, while capping refaults so repeated phase churn cannot make the diagnostic grow beyond one per
    // mapped slot.
    void count_page_tables(uint64_t tables) {
        stats.page_table_bytes = std::min(stats.page_table_bytes, max_page_tables);
        stats.page_table_bytes += std::min(tables, max_page_tables - stats.page_table_bytes);
    }
    // A cache that can give room back to the ledger: partial reclaim, or elastic (its prefill shrinks to its prefill
    // slots).
    bool gives_room_back() const { return partial_reclaim || elastic; }
    // At load (the sink's load hook, off unified memory): the geometry from the expert tensors' strides (bytes: each
    // role as a decode request reserves it; max_requests: the model's experts a token, as the first decode layer's
    // requests price the frequency nodes its admissions add), the arena, and the slots the guard admits now (all of
    // them when the cache was sized from this room) committed and paged in from `threads` threads, so that no decode
    // token pays their first touch (13.8 ms a token over decode tokens 1-128 on an RTX 5090, 1.77 s a cold start).
    // Only a cache kept across requests keeps them through the first prefill, which may give slots back through the
    // ledger as every later request's prefill does; the first decode adopts the arena whatever its epoch, and takes
    // back what the room allows then (regrow). So only a cache that can give room back takes its storage here
    // (partial reclaim, or elastic): an arena that cannot would refuse the first prefill's ledger requests, where a
    // cache sized at the first decode token comes after them. The slots enabled are the ones the first decode token
    // would size, when no prefill holds room; the slots committed leave the room the ledger holds for the first prefill's
    // pages (prefill_pages: the load-time graph's, the largest prefill's), which the first decode token takes back.
    // Returns the slots committed.
    size_t reserve_at_load(size_t max_requests, int threads, double & us) {
        us = 0;
        if (!keep_across_requests || !gives_room_back() || paused || !stats.budget_bytes || arena || layers.empty()) {
            return 0;
        }
        std::vector<std::thread> pool;
        pool.reserve(size_t(std::max(1, threads))); // before anything changes: a failure here leaves the cache as it was
        struct decode_view {
            bool & projection;
            explicit decode_view(bool & p) : projection(p) { projection = true; }
            ~decode_view() { projection = false; }
        };
        {
            decode_view view(decode_projection);
            if (!geometry(std::max<size_t>(1, max_requests)) || !stats.capacity_bytes) { return 0; }
        }
        // The room as the one take below for all of these slots measures it, at the full watermark boost: sized from
        // MemAvailable as it is, they would ask for the boost's headroom too, and the take would refuse them all.
        uint64_t surplus = 0;
        if (check_room(0, nullptr, &surplus, true) == room_unreadable) { return 0; }
        uint64_t free_room = surplus > 64 * 1024 ? surplus - 64 * 1024 : 0, touch = 0, tables = 0;
        // The slots committed, as runs [first, first + count): the first that fit the room, or for a room-sized cache
        // the first of each layer's enabled slots that do, a layer after the other.
        std::vector<std::pair<size_t, size_t>> runs;
        size_t n = 0;
        const auto take = [&](size_t i) {
            const uint64_t c = slot_cost(slot_bytes(i));
            if (c > free_room) { return false; }
            free_room -= c; touch = add(touch, c); tables = add(tables, slot_tables(i));
            return true;
        };
        if (room_sized()) {
            for (const auto & l : layers) {
                size_t k = 0;
                while (k < l.count && entries[l.begin + k].enabled && take(l.begin + k)) { ++k; }
                n += k;
                if (k) { runs.emplace_back(l.begin, k); }
                if (k < l.count && entries[l.begin + k].enabled) { break; }
            }
        } else {
            while (n < entries.size() && take(n)) { ++n; }
            if (n) { runs.emplace_back(0, n); }
        }
        if (!n) { return 0; }
        auto cost = [&](size_t) { return add(touch, 64 * 1024); };
        // A step that does not load says why: the cache then starts empty at the first decode token, and every
        // expert it holds is read from the drive first.
        const auto skipped = [&](const char * why, const room & r) {
            GGML_LOG_INFO("[ssd_cpu_sink_cache] reason=load_skipped why=%s slots=%zu bytes=%llu available=%llu"
                    " boost_headroom=%llu floor=%llu system_shortage=%llu cgroup_shortage=%llu\n",
                    why, n, (unsigned long long) cost(n), (unsigned long long) r.available,
                    (unsigned long long) r.boost_headroom, (unsigned long long) r.floor,
                    (unsigned long long) r.system_shortage, (unsigned long long) r.cgroup_shortage);
            return size_t(0);
        };
        auto load_ticket = take_guard(cost(n));
        if (!load_ticket) { return skipped(load_ticket.error.c_str(), load_ticket.value.observation()); }
        if (const char * failed = map_arena()) { release(); return skipped(failed, last_room); }
        for (const auto & run : runs) {
            if (!commit_slots(run.first, run.second)) { release(); return skipped("commit_failed", last_room); }
        }
        const auto start = detail::cache_clock::now();
        const size_t workers = size_t(std::max(1, std::min(threads, int(n))));
        std::atomic<bool> touched{false};
        // each worker pages in its share of every run
        auto populate = [&](size_t w) {
            for (const auto & run : runs) {
                char * begin = arena + offsets[run.first + run.second * w / workers];
                char * end = arena + offsets[run.first + run.second * (w + 1) / workers];
                if (end > begin && !ssd::platform::arena_populate(begin, size_t(end - begin))) { touched = true; }
            }
        };
        // this thread takes part 0 and whatever no started thread took (the pool's storage is reserved, so only a
        // thread's creation can fail, and then nothing was added)
        size_t started = 1;
        try {
            for (; started < workers; ++started) { pool.emplace_back(populate, started); }
        } catch (...) {}
        for (size_t w = started; w < workers; ++w) { populate(w); }
        populate(0);
        for (auto & t : pool) { t.join(); }
        // Page-aligned production strides are fully populated by the workers;
        // also touch the tail for a valid nonaligned legacy/test geometry.
        for (const auto & run : runs) { touch_pages(arena + offsets[run.first + run.second] - 1, 1, size_t(page_size)); }
        load_ticket.value.commit();
        us = detail::cache_elapsed_us(start);
        for (const auto & run : runs) {
            for (size_t i = run.first; i < run.first + run.second; ++i) { entries[i].resident = true; }
        }
        stats.committed_bytes = 0;
        for (const auto & run : runs) { stats.committed_bytes = add(stats.committed_bytes, offsets[run.first + run.second] - offsets[run.first]); }
        stats.page_table_bytes = tables;
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
        adopt = true;
        GGML_LOG_INFO("[ssd_cpu_sink_cache] reason=load slots=%zu of=%zu slot_bytes=%zu committed_bytes=%llu us=%.0f threads=%zu pages=%s\n",
                n, entries.size(), stride, (unsigned long long) stats.committed_bytes, us, workers,
                touched ? "touched" : "populated");
        return n;
    }
    // The first decode token after a prefill (partial reclaim, not elastic): the slots the prefill gave back (the room
    // it held for its pages and its buffers, given back at its start) come back as far as the room allows now (an
    // automatic budget: geometry's price of a slot past the metadata room; a fixed one: all of them), so the cache
    // holds what one sized at this token would, within the arena's slots. They are paged in at their admission, as
    // every slot was without the load step. So are the enabled slots the load step did not commit (the room it saw
    // was smaller than the one geometry sized from, or it left the first prefill's pages): with an automatic budget
    // they take their room first (owed). `after`: "load" for the first decode token of an arena made outside one
    // (adopt: at load, or by the request's prefill read-ahead), "prefill".
    // A room-sized cache grows here past the size it had, up to every slot of its arena, so a cache that started
    // short of memory takes the room that frees up later; one that had no room for its metadata learns its geometry
    // again at this request. A grow leaves one slot of room unused: the cache changes by whole slots, and a slot
    // enabled into the last of the room would be taken back by the next dip smaller than a slot, when it is filled.
    // `after` "decode": a later decode token of a room-sized cache; quiet: no line unless it grew.
    void regrow(const char * after, bool quiet = false) {
        if (!partial_reclaim || elastic || !stride || paused) { return; }
        const bool sized = room_sized();
        if (stats.budget_bytes == auto_budget && entries.empty()) { drop_geometry(); return; }
        if (!arena && !sized) { return; }
        const size_t before = enabled_slots();
        const size_t cap = active_slot_limit();
        if (before >= cap) { return; }
        uint64_t more = cap - before, surplus = 0, owed = 0, owed_bytes = 0;
        if (!more) { return; }
        if (stats.budget_bytes == auto_budget) {
            // at the full watermark boost, as the slots' admissions take their room
            if (check_room(0, nullptr, &surplus, true) == room_unreadable || !slot_cost_bytes) { return; }
            std::vector<size_t> have(layers.size(), 0);
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto & l = layers[li];
                for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                    if (entries[i].enabled) {
                        ++have[li];
                        if (!entries[i].resident) { ++owed; owed_bytes = add(owed_bytes, l.slot_touch); }
                    }
                }
            }
            // the room past the metadata, the slots owed and one largest slot
            const uint64_t room = surplus > metadata_bytes ? surplus - metadata_bytes : 0;
            const uint64_t spare = room > add(owed_bytes, slot_cost_bytes) ? room - owed_bytes - slot_cost_bytes : 0;
            const auto added_touch = [&](size_t target) {
                const auto wanted = uniform_wanted(target, true);
                uint64_t total = 0;
                for (size_t li = 0; li < layers.size(); ++li) {
                    if (wanted[li] > have[li]) {
                        total = add(total, multiply(wanted[li] - have[li], layers[li].slot_touch));
                    }
                }
                return total;
            };
            size_t low = before, high = cap;
            while (low < high) {
                const size_t middle = low + (high - low + 1) / 2;
                if (added_touch(middle) <= spare) { low = middle; }
                else { high = middle - 1; }
            }
            more = low - before;
        }
        enable_to(before + size_t(more));
        if (quiet && enabled_slots() == before) { return; }
        if (sized) { stats.capacity_bytes = std::max(stats.capacity_bytes, stats.enabled_bytes); }
        GGML_LOG_INFO("[ssd_cpu_sink_cache] %s_regrow=1 before_slots=%zu after_slots=%zu of=%zu owed_slots=%llu surplus_bytes=%llu committed_bytes=%llu\n",
                after, before, enabled_slots(), cap, (unsigned long long) owed, (unsigned long long) surplus,
                (unsigned long long) stats.committed_bytes);
    }
    // Host memory the cache may still commit before a reset: its enabled but not yet resident slots (an elastic
    // cache enables all of them again at the next decode phase), or before the first decode token maps the arena,
    // what geometry() will size it to for this slot size. Without a unified GPU tier the automatic size depends on
    // the cgroup at that time, and only the GPU tier of a unified device asks.
    uint64_t pending_bytes() const {
        if (!stats.budget_bytes || paused) { return 0; }
        if (arena) {
            const uint64_t usable = elastic ? stats.capacity_bytes : stats.enabled_bytes;
            return usable > stats.committed_bytes ? usable - stats.committed_bytes : 0;
        }
        if (demand_suppressed || layers.empty()) { return 0; }
        size_t largest = 0, smallest = 0;
        const auto strides = layer_strides(largest, smallest);
        const auto bytes_of = [](size_t b) { return uint64_t(b); };
        uint64_t budget = stats.budget_bytes;
        if (budget == auto_budget) {
            if (!tier_caches) { return 0; }
            uint64_t staging = 0;
            for (size_t i = 0; i < strides.size(); ++i) {
                if (!layers[i].homed) { staging = add(staging, strides[i]); }
            }
            budget = multiply(uint64_t(std::max(1, staging_per_layer)), staging);
        }
        return slots_cost(most_slots(budget, strides, bytes_of), strides, bytes_of);
    }
    // Role `role` of the expert slot `index` holds, laid out as its layer's slots lay their roles.
    char * data(int index, int role) const {
        uint64_t offset = offsets[size_t(index)];
        const auto & bytes = layers[entries[size_t(index)].layer_index].role_bytes;
        for (int r = 0; r < role; ++r) { offset += bytes[r]; }
        return arena + offset;
    }
    static source_key key_from_vram(const ssd_vram_source & v) {
        return { v.device, v.inode, v.size, v.offset, v.bytes, v.mtime_s, v.mtime_ns, v.ctime_s, v.ctime_ns, v.inode_hi };
    }
    static bool vram_role_offsets(const ssd_vram_request & req, const layer & l, bool payload_align_zero, size_t out_off[3]) {
        for (int r = 0; r < 3; ++r) {
            const uint64_t n = req.role[r].bytes;
            if (n == 0 || n > l.role_bytes[r]) { return false; }
            const ssd_expert_read rd = ssd_expert_read_of(req.role[r].offset, n);
            const uint64_t off = payload_align_zero ? uint64_t(0) : rd.data_offset;
            if (off > l.role_bytes[r] - n) { return false; }
            out_off[r] = size_t(off);
        }
        return true;
    }
    // Like holds(), but also sees retained valid entries during a prefill phase (when active == false and
    // keep_across_requests == true) so VRAM compaction, topic-shift re-seeding, and demotion see true RAM residency.
    bool holds_retained(int32_t layer_id, int32_t expert) const {
        if ((!active && !keep_across_requests) || paused || !arena) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        if (!active && prefill_read) {
            for (const size_t i : lent) {
                if (i >= entries.size()) { continue; }
                const auto & e = entries[i];
                if (e.valid && e.resident && e.layer_index == layer_index && e.id == expert) { return true; }
            }
        }
        const size_t end = std::min(found->begin + found->count, entries.size());
        for (size_t i = found->begin; i < end; ++i) {
            const auto & e = entries[i];
            if (e.enabled && (e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id == expert) {
                return true;
            }
        }
        return false;
    }
    // Rescues an evicted VRAM-only victim directly into an already-resident, idle empty or redundant VRAM-backup slot
    // of victim.layer (never evicting a unique RAM-only expert). copy_d2h(up, gate, down) must synchronously complete
    // the D2H transfer and return true before this method publishes the RAM entry; on failure the slot is left empty
    // so partially overwritten payload bytes are never served.
    template <class CopyFn>
    bool demote_from_tier(const ssd_vram_request & victim, bool payload_align_zero, CopyFn && copy_d2h,
            int32_t exclude_layer = -1, const int32_t * exclude_experts = nullptr, size_t exclude_count = 0) {
        if ((!active && !keep_across_requests) || paused || !arena || !stride) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == victim.layer; });
        if (found == layers.end() || !found->count || found->homed) { return false; }
        if (victim.expert < 0 || holds_retained(victim.layer, victim.expert)) { return false; }
        size_t data_off[3] = {};
        if (!vram_role_offsets(victim, *found, payload_align_zero, data_off)) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        find_backups(*found, layer_index);
        const auto excluded = [&](int32_t id) {
            if (victim.layer != exclude_layer || !exclude_experts) { return false; }
            for (size_t k = 0; k < exclude_count; ++k) { if (exclude_experts[k] == id) { return true; } }
            return false;
        };
        int dst = -1, dst_rank = 2;
        const size_t end = std::min(found->begin + found->count, entries.size());
        for (size_t i = found->begin; i < end; ++i) {
            const auto & e = entries[i];
            if (!e.enabled || !e.resident || e.reserved || e.inflight || e.leases || e.protected_now || e.lent) { continue; }
            if (!e.valid) { dst = int(i); dst_rank = 0; break; }
            if (e.layer_index != layer_index || !backup_slots[i - found->begin] || excluded(e.id)) { continue; }
            if (dst < 0 || dst_rank > 1 || colder(i, size_t(dst))) { dst = int(i); dst_rank = 1; }
        }
        if (dst < 0) { return false; }
        const uint64_t reserved_gen = generation;
        prefetch_prior prior;
        take_victim(size_t(dst), &prior);
        auto & e = entries[size_t(dst)];
        e.id = victim.expert; e.layer_index = layer_index; e.inflight = true; e.prefetched = false;
        e.generation = reserved_gen; e.last_touch = ++clock;
        for (int r = 0; r < 3; ++r) { e.source[r] = key_from_vram(victim.role[r]); }
        void * dst_roles[3] = {
            data(dst, 0) + data_off[0],
            data(dst, 1) + data_off[1],
            data(dst, 2) + data_off[2],
        };
        bool ok = false;
        try {
            ok = copy_d2h(dst_roles[0], dst_roles[1], dst_roles[2]);
        } catch (...) {
            prefetch_issued(prior);
            prefetch_done(dst, reserved_gen, false, false);
            return false;
        }
        prefetch_issued(prior);
        prefetch_done(dst, reserved_gen, ok, false);
        return ok;
    }
    // Completes a staged swap-on-promote by replacing the now-idle RAM backup slot of `expected_id` (already published
    // in VRAM) with the demoted `victim` payload stored in `src[0..2]`.
    bool replace_idle_slot(int slot, int32_t expected_id, const ssd_vram_request & victim,
            bool payload_align_zero, const void * const src[3]) {
        if ((!active && !keep_across_requests) || paused || !arena || !stride) { return false; }
        if (slot < 0 || size_t(slot) >= entries.size() || !src || !src[0] || !src[1] || !src[2]) { return false; }
        entry & e = entries[size_t(slot)];
        if (!e.enabled || !e.resident || !e.valid || e.reserved || e.inflight || e.leases || e.protected_now || e.lent) {
            return false;
        }
        if (e.layer_index >= layers.size() || layers[e.layer_index].id != victim.layer || e.id != expected_id) {
            return false;
        }
        if (victim.expert < 0 || holds_retained(victim.layer, victim.expert)) { return false; }
        size_t data_off[3] = {};
        if (!vram_role_offsets(victim, layers[e.layer_index], payload_align_zero, data_off)) { return false; }
        for (int r = 0; r < 3; ++r) {
            std::memcpy(data(slot, r) + data_off[r], src[r], size_t(victim.role[r].bytes));
            e.source[r] = key_from_vram(victim.role[r]);
        }
        evicted(e.prefetched);
        e.id = victim.expert;
        e.prefetched = false;
        e.last_touch = ++clock;
        return true;
    }
    // A request's predicted selections per decode token (ssd::place::expert_predictor): count_decay2 starts the layer
    // from the counts those rates would have left, for the experts predicted above the layer's mean, instead of the
    // previous request's heat, which the prediction already weighs. It orders only evictions, and its half-life of two
    // tokens hands over to the request's own selections within a few tokens. Skipped when the ledger has no room for
    // the map's nodes. Between layers, as a layer's prepare updates the same counts.
    void set_prior(int32_t layer_id, const float * rates, size_t n) {
        if (policy != count_decay2 || !rates || !n) { return; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return; }
        double total = 0;
        for (size_t e = 0; e < n; ++e) { total += rates[e]; }
        const double mean = total / double(n), memory = 1.0 / (1.0 - std::exp2(-0.5));
        size_t nodes = 0;
        for (size_t e = 0; e < n; ++e) { nodes += rates[e] > mean; }
        auto ticket = take_guard(multiply(nodes, allocation_cost(sizeof(std::pair<const int32_t, double>) + 4 * sizeof(void *))));
        if (!ticket) { return; }
        try {
            found->count_frequency.clear();
            for (size_t e = 0; e < n; ++e) {
                if (rates[e] > mean) { found->count_frequency[int32_t(e)] = double(rates[e]) * memory; }
            }
        } catch (const std::bad_alloc &) { found->count_frequency.clear(); return; }
        found->count_step = age_steps;
        ticket.value.commit();
    }
    // The slot that holds the expert's whole payload now, or -1: nothing still being read, and no other source.
    int find_valid(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles) const {
        if (!active || !arena) { return -1; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return -1; }
        const size_t layer_index = size_t(found - layers.begin());
        source_key keys[3];
        for (int role = 0; role < 3; ++role) { keys[role] = key(roles[role]); }
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && e.valid && !e.inflight && !e.reserved && e.resident && e.layer_index == layer_index && e.id == expert &&
                    e.source[0] == keys[0] && e.source[1] == keys[1] && e.source[2] == keys[2]) { return int(i); }
        }
        return -1;
    }
    // Whether the layer's slots hold the expert or a read of it is on its way. Changes nothing: the next-layer
    // prefetch's statistics ask it for every rank of a hint, read or not.
    bool holds(int32_t layer_id, int32_t expert) const {
        if (!active || !arena) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && (e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        return false;
    }
    // Whether a grouped prefill's read of the layer's retained entries (prepare_prefill_read) could serve the expert, its
    // sources aside. holds() answers for decode: a prefill phase leaves the cache inactive, its retained entries readable.
    bool prefill_holds(int32_t layer_id, int32_t expert) const {
        if (!prefill_read || !arena || !stride || !stats.valid_bytes) { return false; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return false; }
        const size_t layer_index = size_t(found - layers.begin());
        for (const size_t i : lent) {
            const auto & e = entries[i];
            if (e.valid && e.resident && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (e.enabled && e.valid && e.resident && e.layer_index == layer_index && e.id == expert) { return true; }
        }
        return false;
    }
    // What a slot held when a grouped prefill's read-ahead took it, before its read was issued: a read never issued
    // gives the slot back as it was (prefetch_restore), and only an issued one evicts the entry (prefetch_issued).
    struct prefetch_prior {
        bool valid = false, prefetched = false;
        int32_t id = -1;
        size_t layer_index = 0;
        uint64_t last_touch = 0;
        source_key source[3] = {};
    };
    // Next-layer prefetch, of a decode run or of a grouped prefill (its read-ahead, where the prefill reads the retained
    // entries): take a resident, idle slot of the layer (a free one first, else the coldest) for an expert that is not
    // cached. The slot is inflight, invisible to lookups and allocation, until prefetch_done publishes it (or
    // prefetch_activate publishes it early as a hit that its run waits for). keep: per expert of the layer, 1 for one
    // whose entry the caller's pass is about to use, which is no victim (null: none). prior: where the slot's entry is
    // kept, not evicted, until its read is issued (null: evicted now). fresh (the read-ahead's): once the layer has no
    // resident slot left to take, an enabled one whose pages no admission has committed yet (all of them before the
    // arena is mapped), whose read waits for take_fresh's room and for page_in.
    // Returns -2 when the expert is already cached or on its way, -1 when there is no slot.
    int prefetch_reserve(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            const std::vector<uint8_t> * keep = nullptr, prefetch_prior * prior = nullptr, bool fresh = false) {
        if (!(active || prefill_read) || paused || !stats.budget_bytes || !(arena || fresh) || !stride) { return -1; }
        return reserve_slot(layer_id, expert, roles, keep, false, prior, fresh);
    }
    // A grouped prefill's read-ahead into a cache no decode token has sized: on unified memory beside a GPU tier that
    // keeps experts, the load step leaves the RAM cache to the first decode token, so the first prompt finds it without
    // slots. Its geometry, as the first decode admission learns it (max_requests: the experts a token, which price the
    // frequency nodes), so that the read-ahead can take its fresh slots; take_fresh maps the arena. An elastic cache,
    // which holds only the slots decode left it in a prefill, gets its slots from decode. False when it has no slots;
    // a cache that cannot size itself now (no room, a configuration decode refuses) is left as it was.
    bool readahead_geometry(size_t max_requests) {
        if (!prefill_read || paused || !stats.budget_bytes || elastic) { return false; }
        try { return geometry(max_requests) && !entries.empty(); }
        catch (const std::exception &) { return false; }
    }
    // The room for a grouped prefill's read-ahead to page in `slots` fresh slots (prefetch_reserve), priced as a decode
    // admission prices its first touches (prepare), and the arena when the cache has none yet. Free room only: a take
    // that is short runs the reclaimer, which would give back slots the pass is about to read, so a shortage refuses
    // it (an empty ticket) and changes nothing. The ticket stays open until the slots are paged in and counted
    // (paged_in), as an admission's stays open over its first touches.
    allocation_ticket take_fresh(uint64_t slots) {
        if (!slots || !stride || entries.empty()) { return {}; }
        const uint64_t extra = add(first_touch_bytes(slots), arena ? 0 : 64 * 1024);
        if (check_room(extra, nullptr, nullptr, true) != room_ok) { return {}; }
        auto ticket = take_guard(extra);
        if (!ticket) { return {}; }
        if (!arena) {
            if (map_arena()) { release(); return {}; }
            adopt = true;
        }
        return std::move(ticket.value);
    }
    // A read-ahead's fresh slot that the I/O thread paged in before its read (page_in): resident from here, counted as
    // an admission counts the slots it touches (prepare). Before prefetch_done, which publishes only resident slots.
    void paged_in(int index, uint64_t reserved_generation) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.resident || e.generation != reserved_generation) { return; }
        count_page_tables(slot_tables(size_t(index)));
        if (e.was_released) {
            stats.refaulted_bytes = add(stats.refaulted_bytes, slot_bytes(size_t(index)));
            e.was_released = false;
        }
        e.resident = true;
        stats.committed_bytes = add(stats.committed_bytes, slot_bytes(size_t(index)));
        stats.peak_bytes = std::max(stats.peak_bytes, stats.committed_bytes);
    }
    // At load (the sink's preload), before any request: an empty slot of the layer for an expert no request has named,
    // its read to follow as a prefetch's (prefetch_done publishes it). -1 when the layer has no empty slot.
    int preload_reserve(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles) {
        if (active || paused || !stats.budget_bytes || !arena || !stride) { return -1; }
        return reserve_slot(layer_id, expert, roles, nullptr, true);
    }
    int reserve_slot(int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            const std::vector<uint8_t> * keep, bool empty_only, prefetch_prior * prior = nullptr, bool fresh = false) {
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !found->count) { return -1; }
        const size_t layer_index = size_t(found - layers.begin());
        source_key keys[3];
        for (int role = 0; role < 3; ++role) { keys[role] = key(roles[role]); }
        // an empty slot, else a backup (even of an expert `keep` names: the tier serves that one), else the coldest,
        // else (fresh) one without pages: a resident slot costs no memory and no page-in inside the read-ahead's window
        if (empty_only) { backup_slots.assign(found->count, 0); } else { find_backups(*found, layer_index); }
        int victim = -1, victim_rank = 4;
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (!e.enabled) { continue; }
            if ((e.valid || e.reserved || e.inflight) && e.layer_index == layer_index && e.id == expert &&
                    e.source[0] == keys[0] && e.source[1] == keys[1] && e.source[2] == keys[2]) { return -2; }
            if ((!e.resident && !fresh) || e.reserved || e.inflight || e.leases || e.protected_now || e.lent) { continue; }
            const bool backup = backup_slots[i - found->begin] != 0;
            if (e.valid && !backup && (empty_only || (keep && e.id >= 0 && size_t(e.id) < keep->size() && (*keep)[size_t(e.id)]))) {
                continue;
            }
            const int rank = !e.resident ? 3 : !e.valid ? 0 : backup ? 1 : 2;
            if (victim < 0 || rank < victim_rank ||
                    (rank == victim_rank && (rank == 1 || rank == 2) && colder(i, size_t(victim)))) {
                victim = int(i); victim_rank = rank;
            }
        }
        for (const size_t i : lent) {
            const auto & e = entries[i];
            if ((e.valid || e.inflight) && e.layer_index == layer_index && e.id == expert &&
                    e.source[0] == keys[0] && e.source[1] == keys[1] && e.source[2] == keys[2]) { return -2; }
        }
        if (victim < 0) { return -1; }
        auto & e = entries[size_t(victim)];
        take_victim(size_t(victim), prior);
        e.id = expert; e.layer_index = layer_index; e.inflight = true; e.prefetched = false;
        e.generation = generation; e.last_touch = ++clock;
        for (int role = 0; role < 3; ++role) { e.source[role] = keys[role]; }
        return victim;
    }
    // A prefetch's victim: its entry is evicted now, or, with prior, kept there for the read's issue to evict.
    void take_victim(size_t index, prefetch_prior * prior) {
        entry & e = entries[index];
        if (prior) {
            prior->valid = e.valid; prior->prefetched = e.prefetched; prior->id = e.id;
            prior->layer_index = e.layer_index; prior->last_touch = e.last_touch;
            for (int role = 0; role < 3; ++role) { prior->source[role] = e.source[role]; }
        }
        if (e.valid) {
            e.valid = false; stats.valid_bytes -= slot_bytes(index);
            if (!prior) { evicted(e.prefetched); }
        }
    }
    void evicted(bool prefetched) {
        ++stats.evictions;
        if (prefetched) { ++prefetch_unused; }
    }
    // A read-ahead's read into the slot was issued: the entry the slot held is gone.
    void prefetch_issued(const prefetch_prior & prior) {
        if (prior.valid) { evicted(prior.prefetched); }
    }
    // A read-ahead's slot whose read was never issued: the slot holds what it held before the reservation, its bytes
    // untouched, and leaves the layer it was lent to.
    void prefetch_restore(int index, uint64_t reserved_generation, const prefetch_prior & prior) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.generation != reserved_generation) { return; }
        e.inflight = false;
        if (e.lent) {
            e.lent = false;
            lent.erase(std::remove(lent.begin(), lent.end(), size_t(index)), lent.end());
        }
        e.id = prior.id; e.layer_index = prior.layer_index; e.last_touch = prior.last_touch; e.prefetched = prior.prefetched;
        for (int role = 0; role < 3; ++role) { e.source[role] = prior.source[role]; }
        if (prior.valid && e.enabled && e.resident) { e.valid = true; stats.valid_bytes += slot_bytes(size_t(index)); }
        else if (prior.valid) { evicted(prior.prefetched); e.id = -1; e.prefetched = false; }
    }
    static bool lendable_now(const entry & e) {
        return e.enabled && e.resident && !e.reserved && !e.inflight && !e.leases && !e.protected_now && !e.lent;
    }
    // The slots a prefill read-ahead for `layer_id`, planned in the call for `calling`, may borrow once the layer has
    // no slot of its own left (prefetch_reserve), in the order its plan takes them (prefetch_borrow): idle slots of any
    // layer but these two, the calling one's entries being what its call is about to read. A borrowed slot serves the
    // borrower's prefill read once, then comes back empty (return_borrowed) for the next plan to borrow again, so that
    // a pass's read-ahead cycles one pool of slots, as large at the pass's first layers as at its last. The order costs
    // the pass the least first: empty slots, then backups, then the coldest entries of the layers this pass finished
    // (ones a later pass or decode may read), then the coldest of the layers it has yet to reach (ones this pass may
    // read). The first `costless` hold nothing the pass reads again; the rest may each cost the pass a hit. Ranked once
    // a plan: while a plan is made nothing else takes a slot, and its own layer's are not here.
    struct lendable_slots {
        std::vector<size_t> order;
        size_t costless = 0;
    };
    lendable_slots lendable(int32_t layer_id, int32_t calling) {
        lendable_slots slots;
        if (!prefill_read || paused || !stats.budget_bytes || !arena || !stride) { return slots; }
        struct candidate {
            int rank;
            std::pair<uint64_t, double> score; // as colder() compares two entries
            uint64_t touch;
            size_t index;
        };
        std::vector<candidate> candidates;
        const auto borrower = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (borrower == layers.end()) { return slots; }
        for (const auto & l : layers) {
            // a slot of another layer holds the borrower's expert only when it is as large as the borrower's own
            if (l.id == calling || l.id == layer_id || (allocation != global && l.stride < borrower->stride)) { continue; }
            find_backups(l, size_t(&l - layers.data()));
            for (size_t i = l.begin; i < l.begin + l.count; ++i) {
                const auto & e = entries[i];
                if (!lendable_now(e)) { continue; }
                const int rank = !e.valid ? 0 : backup_slots[i - l.begin] ? 1 : l.id < calling ? 2 : 3;
                const auto cold = rank && policy != lru ? score(e.layer_index, e.id) : std::pair<uint64_t, double>{};
                candidates.push_back({ rank, cold, rank ? e.last_touch : 0, i });
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
            return std::tie(a.rank, a.score, a.touch, a.index) < std::tie(b.rank, b.score, b.touch, b.index);
        });
        slots.order.reserve(candidates.size());
        for (const auto & c : candidates) {
            slots.order.push_back(c.index);
            slots.costless += c.rank < 3;
        }
        return slots;
    }
    // A grouped prefill's call for `layer_id`, its requests known: of the layer's entries its prefill read could serve
    // (prefill_holds), leaving out `landed` (what the read-ahead read for it), how many there are and how many hold an
    // expert `requested` names (indexed by expert id).
    std::pair<uint64_t, uint64_t> retained_use(int32_t layer_id, const std::vector<uint8_t> & requested,
            const std::vector<int> & landed) const {
        std::pair<uint64_t, uint64_t> use{ 0, 0 };
        if (!prefill_read || !arena || !stride) { return use; }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end()) { return use; }
        const size_t layer_index = size_t(found - layers.begin());
        for (size_t i = found->begin; i < found->begin + found->count; ++i) {
            const auto & e = entries[i];
            if (!e.enabled || !e.valid || !e.resident || e.layer_index != layer_index || e.id < 0) { continue; }
            if (std::find(landed.begin(), landed.end(), int(i)) != landed.end()) { continue; }
            ++use.first;
            use.second += size_t(e.id) < requested.size() && requested[size_t(e.id)];
        }
        return use;
    }
    // Slot `index`, one lendable named, lent to a prefill read-ahead for `layer_id`; -1 when it is not idle any more.
    int prefetch_borrow(size_t index, int32_t layer_id, int32_t expert, const ssd_cpu_sink_source * roles,
            prefetch_prior * prior = nullptr) {
        if (!prefill_read || paused || !stats.budget_bytes || !arena || !stride || index >= entries.size()) {
            return -1;
        }
        const auto found = std::find_if(layers.begin(), layers.end(), [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !lendable_now(entries[index]) || slot_bytes(index) < found->stride) { return -1; }
        const int victim = int(index);
        auto & e = entries[index];
        take_victim(index, prior);
        e.id = expert; e.layer_index = size_t(found - layers.begin()); e.inflight = true; e.prefetched = false;
        e.lent = true; e.generation = generation; e.last_touch = ++clock;
        for (int role = 0; role < 3; ++role) { e.source[role] = key(roles[role]); }
        lent.push_back(size_t(victim));
        return victim;
    }
    // The borrowed slots back to their own layers, empty: all of them but those lent to `keep_layer`, whose call has
    // not read them yet (-1: all). A slot still read into or leased stays lent until a later call.
    void return_borrowed(int32_t keep_layer) {
        for (size_t k = 0; k < lent.size();) {
            const size_t index = lent[k];
            auto & e = entries[index];
            if ((keep_layer >= 0 && layers[e.layer_index].id == keep_layer) || e.inflight || e.leases) { ++k; continue; }
            if (e.valid) { e.valid = false; stats.valid_bytes -= slot_bytes(index); }
            e.id = -1; e.prefetched = false; e.lent = false;
            for (size_t l = 0; l < layers.size(); ++l) {
                if (index >= layers[l].begin && index < layers[l].begin + layers[l].count) { e.layer_index = l; break; }
            }
            lent.erase(lent.begin() + std::ptrdiff_t(k));
        }
    }
    // prefetched: a decode prefetch's entry, which its statistics follow until a run takes it (a grouped prefill's
    // read-ahead publishes an ordinary entry).
    void prefetch_done(int index, uint64_t reserved_generation, bool ok, bool prefetched = true) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.generation != reserved_generation) { return; }
        e.inflight = false;
        if (e.valid) { // published early as a hit
            if (!ok) { e.valid = false; e.prefetched = false; e.id = -1; stats.valid_bytes -= slot_bytes(size_t(index)); }
            return;
        }
        if (ok && e.enabled && e.resident) {
            e.valid = true; e.prefetched = prefetched; e.last_touch = ++clock;
            stats.valid_bytes += slot_bytes(size_t(index));
        } else {
            e.id = -1;
        }
    }
    bool prefetch_activate(int index, uint64_t reserved_generation) {
        if (index < 0 || size_t(index) >= entries.size() || reserved_generation != generation) { return false; }
        auto & e = entries[size_t(index)];
        if (!e.inflight || e.valid || e.generation != reserved_generation || !e.enabled || !e.resident) { return false; }
        e.valid = true; e.prefetched = true; e.last_touch = ++clock;
        stats.valid_bytes += slot_bytes(size_t(index));
        return true;
    }
    void prepare_prefill_read(std::vector<expert_request> & requests, int32_t layer_id, ssd_cpu_sink_stats & current) {
        if (!prefill_read || !arena || !stride || !stats.valid_bytes || requests.empty()) { return; }
        const auto found = std::find_if(layers.begin(), layers.end(),
            [&](const layer & l) { return l.id == layer_id; });
        if (found == layers.end() || !found->count) { return; }
        const size_t layer_index = size_t(found - layers.begin());

        // the layer's own slots, then the ones a read-ahead borrowed for it
        std::vector<size_t> slots(found->count);
        std::iota(slots.begin(), slots.end(), found->begin);
        slots.insert(slots.end(), lent.begin(), lent.end());
        for (auto & request : requests) {
            if (request.vram_slot >= 0 || request.cache_hit >= 0) { continue; }
            for (const size_t index : slots) {
                auto & e = entries[index];
                if (!e.enabled || !e.valid || !e.resident || e.layer_index != layer_index ||
                        e.id != request.id || !matches(e, request)) { continue; }
                acquire_lease(int(index), request);
                request.cache_hit = int(index);
                request.cache_lease = true;
                e.protected_now = true;
                ++current.cache_hits;
                current.cache_hit_bytes = add(current.cache_hit_bytes, slot_bytes(index));
                ++stats.prefill_hits;
                stats.prefill_hit_bytes = add(stats.prefill_hit_bytes, slot_bytes(index));
                ++stats.prefill_leases;
                break;
            }
        }
    }
    void release_prefill_leases(std::vector<expert_request> & requests) {
        for (auto & request : requests) {
            if (!request.cache_lease) { continue; }
            release_lease(request.cache_hit);
            request.cache_lease = false;
        }
    }
    void admit(const expert_request & request, ssd_cpu_sink_stats & current) {
        if (request.cache_admit < 0) { return; }
        auto & e = entries[request.cache_admit];
        if (!e.enabled || !e.resident) { throw std::runtime_error("CPU sink cache admitted a disabled slot"); }
        // All three reads completed and no compute worker retains this slot.
        // Publication changes metadata only; the expert payload never moves.
        const uint64_t bytes = slot_bytes(size_t(request.cache_admit));
        e.valid = true; e.reserved = false;
        stats.valid_bytes += bytes;
        stats.admitted_bytes += bytes;
        ++current.cache_admitted; current.cache_admitted_bytes += bytes;
    }
    void acquire_lease(int index, const expert_request & request) {
        auto & e = entries.at(size_t(index));
        if (!e.enabled || (!e.valid && !e.reserved) || e.id != request.id ||
                !matches(e, request) || e.leases == UINT32_MAX) {
            throw std::runtime_error("CPU sink cache lease identity mismatch");
        }
        ++e.leases;
    }
    void release_lease(int index) {
        auto & e = entries.at(size_t(index));
        if (!e.leases || e.reserved) { throw std::runtime_error("CPU sink cache lease released before completion"); }
        if (!--e.leases) { e.protected_now = false; }
    }
};

}} // namespace ssd::host
