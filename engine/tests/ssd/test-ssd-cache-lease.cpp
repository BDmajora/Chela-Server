// Inspect private metadata without creating workers, a GPU context or a payload
// arena. Real file identities exercise version rejection and RAM lease vetoes.
#include "ggml-ssd/host/expert-cache.h"
#include "test-resources.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
using sink_cache = ssd::host::expert_cache;
using sink_request = ssd::host::expert_request;
// A hand-made cache's slots: every layer's `stride` bytes, each role `role` bytes, the entries laid out as geometry does.
static void lay_out(sink_cache & c, size_t stride, size_t role) {
    c.stride = stride;
    for (auto & l : c.layers) { l.stride = stride; std::fill(l.role_bytes, l.role_bytes + 3, role); }
    c.layout_slots();
}
int main() {
    // As llama_backend_init does: on Windows ggml_time_us divides by the timer frequency this records.
    ggml_time_init();
    try {
    int checks = 0;
    auto require = [&](bool ok) {
        ++checks;
        if (!ok) { throw std::runtime_error("cache lease assertion #" + std::to_string(checks)); }
    };
    const std::string path = test_resources::temp_file("ssd-cache-lease");
    const int fd = ssd::platform::open_buffered(path.c_str()); require(fd >= 0);
    ssd::host::expert_cache_options configuration;
    configuration.require_shared = false; configuration.cache_policy = "lru";
    sink_cache cache(configuration); sink_cache::layer layer; layer.id = 1; layer.count = 1;
    cache.layers.push_back(layer); cache.entries.resize(1); lay_out(cache, 12288, 4096);
    sink_request r; r.id = 5;
    auto & e = cache.entries[0]; e.id = 5; e.valid = e.resident = e.enabled = true;
    for (int role = 0; role < 3; ++role) {
        r.role[role] = {fd,uint64_t(role)*4096,4096}; e.source[role] = sink_cache::key(r.role[role]);
    }
    cache.stats.valid_bytes = cache.stats.committed_bytes = cache.stride;
    cache.acquire_lease(0,r); require(e.leases == 1);
    e.protected_now = true; cache.release_lease(0); require(!e.protected_now && !e.leases && e.valid);
    {
        // A read-ahead slot comes from an entry its pass is not likely to use (keep), the older one first otherwise;
        // a load-time preload takes only an empty slot, and none while decode runs.
        sink_cache c(configuration); sink_cache::layer l; l.id = 1; l.count = 2;
        c.layers.push_back(l); c.entries.resize(2); lay_out(c, 12288, 4096); c.stats.budget_bytes = 1; c.prefill_read = true;
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        for (int i = 0; i < 2; ++i) {
            auto & x = c.entries[size_t(i)]; x.id = 5 + i; x.valid = x.resident = x.enabled = true; x.last_touch = uint64_t(i + 1);
        }
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(8 + role)*4096,4096}; }
        std::vector<uint8_t> keep(16, 0); keep[5] = 1;
        require(c.prefetch_reserve(1, 9, n.role) == 0);
        c.prefetch_done(0, c.generation, false);
        c.entries[0].id = 5; c.entries[0].valid = true; c.stats.valid_bytes += c.stride;
        require(c.prefetch_reserve(1, 9, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, true, false);
        require(c.entries[1].valid && c.entries[1].id == 9 && !c.entries[1].prefetched);
        require(c.preload_reserve(1, 11, n.role) == -1);
        c.entries[0].valid = false; c.stats.valid_bytes -= c.stride;
        c.active = true; require(c.preload_reserve(1, 11, n.role) == -1); c.active = false;
        require(c.preload_reserve(1, 11, n.role) == 0 && c.entries[0].inflight);
        c.prefetch_done(0, c.generation, false);
        // A copy of an expert the GPU tier holds (tier_held) is a backup: a read-ahead takes its slot before any other
        // entry's, even one older, and even where the pass is likely to use the expert (the tier serves it).
        c.entries[0].id = 5; c.entries[0].valid = true; c.entries[0].last_touch = 1; c.stats.valid_bytes += c.stride;
        c.entries[1].last_touch = 2;
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 9; } };
        keep[9] = 1;
        require(c.prefetch_reserve(1, 12, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, false);
        // A prefill read-ahead's slot keeps its entry until a read into it is issued: one never issued comes back as it
        // was, with its bytes counted again and no eviction; an issued one evicts it once.
        c.tier_held = nullptr;
        c.entries[1].id = 6; c.entries[1].valid = true; c.entries[1].last_touch = 3; c.stats.valid_bytes += c.stride;
        const auto before = c.stats.valid_bytes, evictions = c.stats.evictions;
        sink_cache::prefetch_prior prior;
        const int slot = c.prefetch_reserve(1, 13, n.role, nullptr, &prior);
        require(slot >= 0 && prior.valid && c.entries[size_t(slot)].inflight && !c.entries[size_t(slot)].valid &&
                c.stats.evictions == evictions);
        const int32_t held = prior.id;
        c.prefetch_restore(slot, c.generation, prior);
        require(!c.entries[size_t(slot)].inflight && c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == held &&
                c.stats.valid_bytes == before && c.stats.evictions == evictions);
        require(c.prefetch_reserve(1, 13, n.role, nullptr, &prior) == slot);
        c.prefetch_issued(prior);
        c.prefetch_done(slot, c.generation, true, false);
        require(c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == 13 && c.stats.evictions == evictions + 1 &&
                c.stats.valid_bytes == before);
        c.arena = nullptr; // the test's own buffer
    }
    {
        // A slot lent to a later layer (prefetch_borrow) and never read into goes back to its own layer as it was.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 2; ++id) { sink_cache::layer l; l.id = id; l.begin = size_t(id - 1); l.count = 1; c.layers.push_back(l); }
        c.entries.resize(2); lay_out(c, 12288, 4096);
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        auto & own = c.entries[0]; own.id = 4; own.layer_index = 0; own.valid = own.resident = own.enabled = true;
        c.entries[1].layer_index = 1; c.entries[1].resident = c.entries[1].enabled = true;
        c.entries[1].id = 7; c.entries[1].valid = true;
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(20 + role)*4096,4096}; }
        sink_cache::prefetch_prior prior;
        require(c.lendable(2, 2).order == std::vector<size_t>({ 0 }) && c.lendable(2, 2).costless == 1);
        require(c.prefetch_borrow(0, 2, 9, n.role, &prior) == 0 && own.lent && own.layer_index == 1 && c.lent.size() == 1);
        c.prefetch_restore(0, c.generation, prior);
        require(!own.lent && c.lent.empty() && own.layer_index == 0 && own.id == 4 && own.valid &&
                c.stats.valid_bytes == 2 * c.stride && !c.stats.evictions);
        c.arena = nullptr;
    }
    {
        // Four layers of two slots, the call for layer 2 planning layer 3's read-ahead: it may borrow no slot of either
        // layer, an empty slot first (layer 4's), then the coldest entry of the finished layer 1, then layer 4's, which
        // the pass has yet to reach, however old, the one slot whose entry the pass may still read. A lent slot is
        // lendable no more. Of layer 1's entries a call names one: what its read-ahead read for it aside, it used one.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 4; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(2 * (id - 1)); l.count = 2; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 12288, 4096);
        std::vector<char> arena(8 * c.stride); c.arena = arena.data();
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 2; x.id = int32_t(20 + i); x.valid = x.resident = x.enabled = true;
            x.last_touch = 100 - i; // a later layer's entries are older
        }
        c.entries[7].valid = false; c.entries[7].id = -1;
        c.stats.valid_bytes = 7 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(40 + role)*4096,4096}; }
        std::vector<uint8_t> requested(64, 0); requested[20] = 1;
        require(c.retained_use(1, requested, {}) == std::pair<uint64_t, uint64_t>(2, 1));
        require(c.retained_use(1, requested, { 0 }) == std::pair<uint64_t, uint64_t>(1, 0));
        const auto lent = c.lendable(3, 2);
        const auto & order = lent.order;
        require(order == std::vector<size_t>({ 7, 1, 0, 6 }) && lent.costless == 3);
        for (size_t k = 0; k < order.size(); ++k) {
            sink_cache::prefetch_prior prior;
            require(c.prefetch_borrow(order[k], 3, int32_t(30 + k), n.role, &prior) == int(order[k]));
            require(c.prefetch_borrow(order[k], 3, int32_t(40 + k), n.role, &prior) == -1);
        }
        require(c.lent.size() == 4 && c.lendable(3, 2).order.empty());
        for (size_t i = 2; i < 6; ++i) { require(!c.entries[i].lent && !c.entries[i].inflight && c.entries[i].valid); }
        c.arena = nullptr;
    }
    {
        // A guard's shrink for room: a layer whose slots past its share are busy leaves the rest to the others' coldest
        // idle slots, and every busy slot stays.
        sink_cache c(configuration); c.partial_reclaim = true;
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 3 * c.page_size, c.page_size);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i]; x.enabled = true; x.layer_index = i / 4; x.id = int32_t(i % 4); x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = 8 * c.stride;
        for (size_t i = 1; i < 4; ++i) { c.entries[i].leases = 1; } // layer 1: one idle slot of four
        require(c.shrink_to(4, true, "test", false) == 4);
        require(c.entries[1].enabled && c.entries[2].enabled && c.entries[3].enabled && !c.entries[0].enabled);
        size_t second = 0;
        for (size_t i = 4; i < 8; ++i) { second += c.entries[i].enabled; }
        require(second == 1 && c.entries[7].enabled); // the coldest of layer 2 went, its warmest stayed
        // a strict shrink (a phase boundary) keeps each layer to its share and refuses a busy one
        c.enable_to(8);
        c.entries[0].leases = 1;
        bool refused = false;
        try { c.shrink_to(4, false, "test", true); } catch (const std::runtime_error &) { refused = true; }
        require(refused);
    }
    {
        // Layers whose experts differ in size (a quantization's mix) each get slots of their own size: a budget of two
        // slots a layer holds two of each, laid out one layer after the other, each slot's roles where its layer puts
        // them, and the bytes held count each slot's own size. A read-ahead borrows another layer's slot only when it
        // holds the borrower's expert.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        sink_cache c(uniform); c.prefill_read = true;
        const int32_t ids[] = { 1, 2 };
        const uint64_t reads[] = { 4096, 4096, 4096, 8192, 8192, 8192 };
        c.configure(2 * 12288 + 2 * 24576, ids, 2, 4, reads, 16, true);
        require(c.geometry(1) && c.entries.size() == 4 && c.stride == 24576);
        require(c.layers[0].stride == 12288 && c.layers[1].stride == 24576 && c.layers[1].begin == 2 && c.layers[1].count == 2);
        require(c.offsets == std::vector<uint64_t>({ 0, 12288, 24576, 49152, 73728 }) && c.stats.capacity_bytes == 73728);
        std::vector<char> arena(size_t(c.offsets.back())); c.arena = arena.data();
        c.entries[2].layer_index = 1;
        require(c.data(2, 2) == arena.data() + 24576 + 2 * 8192 && c.data(1, 1) == arena.data() + 12288 + 4096);
        for (size_t i = 0; i < 4; ++i) {
            auto & x = c.entries[i]; x.layer_index = i / 2; x.id = int32_t(i); x.valid = x.resident = x.enabled = true;
        }
        c.stats.valid_bytes = 73728;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(60 + role)*4096,4096}; }
        require(c.lendable(1, 1).order.empty() == false && c.lendable(2, 2).order.empty());
        require(c.prefetch_borrow(0, 2, 9, n.role) == -1);
        sink_cache::prefetch_prior prior;
        require(c.prefetch_borrow(3, 1, 9, n.role, &prior) == 3 && c.entries[3].layer_index == 0 &&
                c.stats.valid_bytes == 73728 - 24576);
        require(c.data(3, 1) == arena.data() + 49152 + 4096);
        c.prefetch_restore(3, c.generation, prior);
        require(c.entries[3].layer_index == 1 && c.stats.valid_bytes == 73728);
        c.arena = nullptr;
        // one slot of each more does not fit: the budget's slots are four
        sink_cache d(uniform);
        d.configure(2 * 12288 + 2 * 24576 + 24575, ids, 2, 4, reads, 16, true);
        require(d.geometry(1) && d.entries.size() == 5 && d.layers[0].count == 3 && d.layers[1].count == 2 &&
                d.stats.capacity_bytes == 3 * 12288 + 2 * 24576);
    }
    {
        // Shared-arena page_tables() and slot_page_tables() accuracy:
        // a 32 GiB contiguous arena must estimate ~64 MiB on 4 KiB pages (~16 MiB on 16 KiB pages),
        // never charging all upper page-table levels per individual slot (~1.46 GiB overcount).
        sink_cache c(configuration);
        const uint64_t arena_bytes = 32ull * 1024 * 1024 * 1024;
        const uint64_t ptes_per_page = c.page_size / sizeof(uint64_t);
        const uint64_t expected_leaf = sink_cache::ceil_div(arena_bytes, c.page_size * ptes_per_page) * c.page_size;
        const uint64_t pt = c.page_tables(arena_bytes);
        require(pt >= expected_leaf && pt <= expected_leaf + (expected_leaf / 64) + 16 * c.page_size);
        const uint64_t slot_sz = 3355443ull; // ~3.2 MiB expert slot
        const uint64_t per_slot = c.slot_page_tables(c.slot_payload_bytes(slot_sz));
        const uint64_t sum_10k = 10000ull * per_slot;
        require(per_slot > 0 && sum_10k < pt * 2 && c.slot_cost(slot_sz) < c.slot_payload_bytes(slot_sz) + (slot_sz / 100));
    }
    {
        // Homed-layer exclusion: when layers 0..39 are natively homed on GPU, 100% of cache
        // capacity concentrates on unheld layer 40; evicting layer 39 automatically re-enables
        // layer 39 and rebalances enabled slots without dropping the arena.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        uniform.cache_partial_reclaim = true;
        sink_cache c(uniform);
        const int n_layers = 41;
        std::vector<int32_t> layer_ids(n_layers);
        std::vector<uint64_t> layer_reads(size_t(n_layers) * 3, c.page_size);
        for (int i = 0; i < n_layers; ++i) { layer_ids[size_t(i)] = i; }
        c.configure(sink_cache::auto_budget, layer_ids.data(), n_layers, 16, layer_reads.data(), 64, true);
        std::vector<int32_t> homed40(40);
        for (int i = 0; i < 40; ++i) { homed40[size_t(i)] = i; }
        c.set_homed_layers(homed40.data(), homed40.size());
        require(c.active_layers() == 1 && c.active_slot_limit() == 16);
        const auto assigned = c.assign(12);
        for (int i = 0; i < 40; ++i) { require(assigned[size_t(i)] == 0); }
        require(assigned[40] == 12);

        // Manually build a room-sized layout (16 virtual slots per layer) and test enable_to / shrink_to / rebalance.
        c.entries.resize(size_t(n_layers) * 16);
        for (int i = 0; i < n_layers; ++i) {
            c.layers[size_t(i)].begin = size_t(i) * 16;
            c.layers[size_t(i)].count = 16;
            for (size_t k = 0; k < 16; ++k) {
                c.entries[size_t(i) * 16 + k].layer_index = size_t(i);
            }
        }
        lay_out(c, 3 * c.page_size, c.page_size);
        c.enable_to(12);
        require(c.enabled_slots() == 12);
        for (int i = 0; i < 40; ++i) {
            for (size_t k = 0; k < 16; ++k) { require(!c.entries[size_t(i) * 16 + k].enabled); }
        }
        size_t l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) { l40_enabled += c.entries[40 * 16 + k].enabled; }
        require(l40_enabled == 12);

        // Evict layer 39 from homes -> layers 39 & 40 both active, 12 enabled slots rebalance to 6 + 6.
        std::vector<int32_t> homed39(39);
        for (int i = 0; i < 39; ++i) { homed39[size_t(i)] = i; }
        c.set_homed_layers(homed39.data(), homed39.size());
        require(c.active_layers() == 2 && c.enabled_slots() == 12);
        size_t l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 6 && l40_enabled == 6);

        // Shrink to 8 -> 4 + 4 across active layers 39 & 40, still 0 on homed 0..38.
        require(c.shrink_to(8, true, "test_homed", false) == 8);
        l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 4 && l40_enabled == 4);

        // Re-home layer 39 -> layer 39 slots disabled cleanly, layer 40 untouched.
        c.set_homed_layers(homed40.data(), homed40.size());
        l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 0 && l40_enabled == 4 && c.enabled_slots() == 4);

        // Home all 41 layers -> 0 active layers, 0 enabled slots.
        c.set_homed_layers(layer_ids.data(), layer_ids.size());
        require(c.active_layers() == 0 && c.active_slot_limit() == 0 && c.enabled_slots() == 0);
    }
    {
        // Backup-first shrink_to():
        // (a) Strict per-layer shrink evicts redundant VRAM backups ahead of colder unique RAM-only entries.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        uniform.cache_partial_reclaim = true;
        sink_cache c(uniform);
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 3 * c.page_size, c.page_size);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.valid = true; x.resident = false;
            x.layer_index = i / 4; x.id = int32_t(10 + i);
            x.last_touch = i + 1; // higher index = warmer
        }
        c.stats.enabled_bytes = c.stats.valid_bytes = 8 * c.stride;
        // Mark the warmest slots of layer 1 (id 12, 13 -> slots 2, 3) and layer 2 (id 17 -> slot 7) as VRAM backups.
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = (layer == 1 && (experts[k] == 12 || experts[k] == 13)) || (layer == 2 && experts[k] == 17);
            }
        };
        require(c.shrink_to(4, false, "test_backup_strict", true) == 4);
        // Layer 1 dropped its 2 backups (slots 2, 3), preserving colder unique slots 0, 1.
        require(c.entries[0].enabled && c.entries[1].enabled && !c.entries[2].enabled && !c.entries[3].enabled);
        // Layer 2 dropped its 1 backup (slot 7) plus its coldest unique slot (slot 4), preserving slots 5, 6.
        require(!c.entries[4].enabled && c.entries[5].enabled && c.entries[6].enabled && !c.entries[7].enabled);

        // (b) Non-strict guard_reclaim sheds redundant VRAM backups cross-layer before touching ANY unique slot.
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.valid = true; x.resident = false;
            x.layer_index = i / 4; x.id = int32_t(10 + i);
            x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = c.stats.valid_bytes = 8 * c.stride;
        // Layer 1 has 3 backups (ids 11, 12, 13); layer 2 has 0 backups (all 4 unique!).
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = layer == 1 && experts[k] >= 11 && experts[k] <= 13;
            }
        };
        require(c.shrink_to(5, true, "test_backup_cross_layer", false) == 5);
        require(c.entries[0].enabled && !c.entries[1].enabled && !c.entries[2].enabled && !c.entries[3].enabled);
        for (size_t i = 4; i < 8; ++i) { require(c.entries[i].enabled && c.entries[i].valid); }
        c.tier_held = nullptr;
    }
    {
        // holds_retained(), demote_from_tier() with non-4KiB GGUF data_offset alignment, failure cleanup,
        // and replace_idle_slot() swap-on-promote.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        sink_cache c(uniform);
        sink_cache::layer l; l.id = 3; l.begin = 0; l.count = 2;
        c.layers.push_back(l);
        c.entries.resize(2);
        const size_t role_sz = 2 * c.page_size; // 8 KiB per role so unaligned offset + payload fits
        lay_out(c, 3 * role_sz, role_sz);
        std::vector<char> arena(2 * c.stride, 0);
        c.arena = arena.data();
        c.stats.budget_bytes = c.stride * 2;
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stride * 2;
        for (size_t i = 0; i < 2; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.resident = true; x.valid = true; x.layer_index = 0;
            x.id = int32_t(i); x.last_touch = i + 1;
        }
        c.stats.valid_bytes = 2 * c.stride;
        // Inactive prefill phase: holds() is false, holds_retained() sees kept valid entries!
        c.active = false;
        require(!c.holds(3, 0) && c.holds_retained(3, 0) && !c.holds_retained(3, 9));
        c.keep_across_requests = false;
        require(!c.holds_retained(3, 0));
        c.keep_across_requests = true;

        ssd_vram_request victim = {};
        victim.layer = 3; victim.expert = 9;
        // Unaligned logical offset (mod 4096 = 128) tests exact ssd_expert_read_of data_offset placement!
        const size_t payload_n = 512;
        const size_t unaligned_off = 128;
        for (int r = 0; r < 3; ++r) {
            victim.role[r] = { 1, 7, 1000000, uint64_t(4096 * (r + 1) + unaligned_off), payload_n, 1, 2, 3, 4, 0 };
        }
        // Without any backup or empty slot, demote_from_tier must refuse to touch unique RAM-only slots.
        bool copied = false;
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }));
        require(!copied && c.holds_retained(3, 0) && c.holds_retained(3, 1));

        // Mark expert 1 (slot 1) as a redundant VRAM backup, but exclude expert 1 -> still refused.
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) { held[k] = layer == 3 && experts[k] == 1; }
        };
        const int32_t excl[1] = { 1 };
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }, 3, excl, 1));
        require(!copied);

        // Failed D2H into backup slot 1 must leave slot 1 cleanly empty (never restoring potentially corrupted bytes).
        require(!c.demote_from_tier(victim, false, [&](void * u, void *, void *) {
            std::memset(u, 0xee, payload_n); return false;
        }));
        require(!c.entries[1].valid && !c.entries[1].inflight && c.entries[0].valid && c.stats.valid_bytes == c.stride);

        // Succeeding D2H lands into now-empty resident slot 1 at exact data_offset = 128 for each role.
        require(c.demote_from_tier(victim, false, [&](void * u, void * g, void * d) {
            std::memset(u, 0x11, payload_n);
            std::memset(g, 0x22, payload_n);
            std::memset(d, 0x33, payload_n);
            return true;
        }));
        require(c.entries[1].valid && c.entries[1].id == 9 && c.holds_retained(3, 9) && c.stats.valid_bytes == 2 * c.stride);
        require(static_cast<unsigned char>(c.data(1, 0)[unaligned_off]) == 0x11 &&
                static_cast<unsigned char>(c.data(1, 0)[0]) == 0x00 &&
                static_cast<unsigned char>(c.data(1, 1)[unaligned_off]) == 0x22 &&
                static_cast<unsigned char>(c.data(1, 2)[unaligned_off]) == 0x33);

        // Already in RAM -> skip redundant demotion.
        copied = false;
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }));
        require(!copied);

        // replace_idle_slot() swap-on-promote: rejects while leased/protected, succeeds once idle (payload_align_zero=true).
        ssd_vram_request victim2 = victim;
        victim2.expert = 14;
        std::vector<char> s0(payload_n, 0x44), s1(payload_n, 0x55), s2(payload_n, 0x66);
        const void * src[3] = { s0.data(), s1.data(), s2.data() };
        c.entries[0].leases = 1;
        require(!c.replace_idle_slot(0, 0, victim2, true, src));
        c.entries[0].leases = 0;
        c.entries[0].protected_now = true;
        require(!c.replace_idle_slot(0, 0, victim2, true, src));
        c.entries[0].protected_now = false;
        require(c.replace_idle_slot(0, 0, victim2, true, src));
        require(c.entries[0].valid && c.entries[0].id == 14 && c.stats.valid_bytes == 2 * c.stride &&
                static_cast<unsigned char>(c.data(0, 0)[0]) == 0x44 &&
                static_cast<unsigned char>(c.data(0, 1)[0]) == 0x55 &&
                static_cast<unsigned char>(c.data(0, 2)[0]) == 0x66);
        c.tier_held = nullptr;
        c.arena = nullptr;
    }
    {
        // count_decay2 half-life = 16.0: decays to 0.5 after 16 steps (preserving multi-token heat),
        // and still decays 2 consecutive hits below 1.0 after 30 skipped steps (policy_decay_forgets_old_heat).
        ssd::host::expert_cache_options dec = configuration;
        dec.cache_policy = "count_decay2";
        sink_cache c(dec);
        sink_cache::layer l; l.id = 1; l.count = 1;
        l.count_frequency[7] = 1.0; l.count_step = 1;
        c.layers.push_back(l);
        c.age_steps = 17; // +16 tokens -> exact 0.5
        const double at16 = c.score(0, 7).second;
        require(std::fabs(at16 - 0.5) < 1e-9);
        c.layers[0].count_frequency[7] = 1.0 + std::exp2(-1.0 / sink_cache::count_decay_half_life);
        c.layers[0].count_step = 2;
        c.age_steps = 32; // +30 tokens -> < 1.0
        require(c.score(0, 7).second < 1.0);
    }
    ssd::platform::close_fd(fd); test_resources::remove_file(path); std::printf("CACHE_LEASE_PASS assertions=%d payload_allocated=0\n",checks); return 0;
} catch (const std::exception & e) { std::fprintf(stderr,"CACHE_LEASE_FAIL: %s\n",e.what()); return 1; } }
