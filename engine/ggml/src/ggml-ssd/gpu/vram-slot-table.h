// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vram-tier-api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Deterministic cache decisions, independent of I/O completion order. The
// transport owns bytes; this table publishes a slot only after copy completion.
class vram_slot_table {
public:
    struct entry {
        ssd_vram_request key = {};
        uint64_t touched = 0;
        uint32_t native_refs = 0;
        // uploading: reserved by a deferred upload that outlives its layer; never a victim until published
        bool valid = false, locked = false, uploading = false;
        // seed: put into an empty slot by a prefill (reserve_cold_prefill), not admitted by decode. Its selection
        // count is zero until decode requests it; the first decode request makes it an ordinary entry.
        bool seed = false;
        // keyed: the key names an expert (an admission or a seed set it, and no reset since); see find
        bool keyed = false;
        // preloaded: holds an expert no request claims, not used since: filled at load (reserve_preload) with one no
        // request had named, or a seed of a prompt that is over which its decode never selected (release_unused_seeds).
        // A lookup finds it like any entry; every allocation takes it as if it were empty (available), except a
        // prefill's for a layer its pass has not reached. Its first use makes it what that use makes of an empty
        // slot: a prefill's, a seed of its prompt (adopt_preloaded); decode's, an entry admitted at that request.
        bool preloaded = false;
        // lookahead: admitted ahead of its selection (reserve_lookahead), until a decode selects it or it is evicted
        bool lookahead = false;
    };
    struct layer {
        size_t begin = 0, count = 0;
        uint64_t observed = 0;
        std::vector<double> counts; // one entry per routed expert of the layer
        std::vector<uint16_t> held; // per routed expert: the slots that hold it (see holds)
        std::vector<std::vector<uint32_t>> keyed; // per routed expert: the keyed slots with its key, ascending
        mutable uint64_t score_step = 0;
        mutable double score_factor = 1;
    };
    std::vector<entry> slots;
    std::vector<layer> layers;
    std::vector<int> pool_layers;
    std::vector<int> hits, admissions;
    std::vector<ssd_vram_request> requests;
    // Aligned with admissions: evicted valid entry displaced by prepare() before its bytes are overwritten.
    std::vector<ssd_vram_request> evicted;
    std::vector<uint8_t> has_evicted;
    bool count_decay = true;
    double minimum_count = 0;
    bool global_pool = false;
    double half_life = 2;
    // Kimi-K3 defaults: layers 1..92 with 896 experts. The explicit-format tier
    // passes the model's layer range and expert count.
    int first_layer = 1, last_layer = 92, experts = 896;
    bool in_flight = false;
    uint64_t step = 0, clock = 0, evictions = 0, admitted = 0;
    // What a use of an expert saves when the tier serves it, in microseconds, against one from the RAM cache
    // (ram_saving) and one from the drive (drive_saving); the tier measures both. They price decode's replacements.
    // A candidate is an expert in use: its uses outside the tier come from the RAM cache where the sink has one, and
    // each of them the tier serves saves candidate_saving (below 0 until measured, when the fixed minimum_count rule
    // applies). Replacing an entry gives up what its uses save: against the RAM cache where it keeps a copy of the
    // expert (ram_copy: the RAM cache does not drop its copy of an expert the tier takes, and drops such a copy first
    // when it needs the slot), else against the drive. A miss replaces its victim when its count x candidate_saving
    // exceeds the victim's count x that saving. Both counts cover the same memory, so the rule needs no horizon. A
    // free slot takes any expert the tier saves time on: a deferred upload is off the decode's critical path.
    double candidate_saving = -1, ram_saving = -1, drive_saving = -1;
    static constexpr double admission_margin = 1.10;
    static constexpr double warm_seed_hysteresis = 1.5;
    static constexpr double warm_seed_min_rel = 1.25;
    static constexpr double max_prefill_seed_heat = 4.0;
    static constexpr double max_prefill_unseeded_heat = 2.5;
    static constexpr uint64_t min_prefill_heat_routes = 32;
    static constexpr uint64_t min_prefill_warm_decay_routes = 128;
    bool priced() const { return count_decay && candidate_saving >= 0; }
    double ram_saving_clamped() const { return ram_saving > 0.0 ? ram_saving : 0.0; }
    double drive_saving_clamped() const { return drive_saving > 0.0 ? drive_saving : 0.0; }
    bool prefer_evict_ram_on_tie() const { return !priced() || ram_saving_clamped() <= drive_saving_clamped(); }
    double effective_value(const entry & e, bool has_ram) const {
        const double s = score(e);
        return priced() ? s * (has_ram ? ram_saving_clamped() : drive_saving_clamped()) : s;
    }
    double effective_value(const entry & e) const { return effective_value(e, ram_copy(e.key)); }
    // Require at least a 2nd recent hit before evicting an occupied slot under priced admission
    // (1-hit misses still fill empty and preloaded slots immediately when candidate_saving > 0).
    double min_occupied_count(bool victim_ram) const {
        return (!victim_ram && half_life >= 4.0) ? 1.75 : 1.5;
    }
    // The sink's RAM cache: whether it keeps a copy of an expert (none without one).
    int (*ram_holds)(void *, int32_t layer, int32_t expert) = nullptr;
    void * ram_holds_arg = nullptr;
    bool ram_copy(const ssd_vram_request & key) const { return ram_holds && ram_holds(ram_holds_arg, key.layer, key.expert); }
    uint64_t lease_generation = 0, next_generation = 0;
    // Slots by size (set_classes): a quantization's mix gives layers experts of different sizes, and a slot holds
    // experts of one size, its class's. A layer's experts take slots of its class only, and each class has the slots
    // of as many layers as it has, so that every layer has as many slots as the others. In a global pool slot i's
    // class is classes[i], a sequence any prefix of which divides its slots between the classes as their layers do;
    // in layer ranges, a layer's range is its class's. Without classes every layer and slot is class 0.
    std::vector<uint8_t> layer_class, classes;
    uint8_t class_of(int layer) const {
        return layer >= 0 && size_t(layer) < layer_class.size() ? layer_class[size_t(layer)] : 0;
    }
    uint8_t slot_class(size_t slot) const { return slot < classes.size() ? classes[slot] : 0; }
    bool fits(size_t slot, int layer) const { return slot_class(slot) == class_of(layer); }
    // per_layer: a class for every layer id the pool has (pool_layers). The global pool's sequence covers every slot
    // it may hold (its layers' experts); layer ranges cover the slots they have.
    void set_classes(const std::vector<uint8_t> & per_layer) {
        if (in_flight || lease_generation || native_pinned()) { throw std::runtime_error("VRAM slot classes set with live slots"); }
        layer_class.assign(layers.size(), 0);
        for (int id : pool_layers) {
            if (size_t(id) >= per_layer.size()) { throw std::runtime_error("VRAM slot class of a pool layer missing"); }
            layer_class[size_t(id)] = per_layer[size_t(id)];
        }
        if (std::any_of(slots.begin(), slots.end(), [](const entry & e) { return e.valid || e.uploading || e.locked; })) {
            throw std::runtime_error("VRAM slot classes set over held slots");
        }
        if (!global_pool) {
            classes.assign(slots.size(), 0);
            for (int id : pool_layers) {
                const auto & l = layers[size_t(id)];
                std::fill(classes.begin() + std::ptrdiff_t(l.begin), classes.begin() + std::ptrdiff_t(l.begin + l.count), layer_class[size_t(id)]);
            }
            return;
        }
        classes = sequence(layer_class, pool_layers, pool_layers.size() * size_t(experts));
    }
    // The global pool's classes of its first n slots: slot i goes to the class furthest behind its share, its layers'
    // part of the pool's, (i + 1) * its layers - its slots so far * the pool's layers. Any prefix is within a slot of
    // each class's share, and n of every layer's experts is exactly its layers' experts.
    static std::vector<uint8_t> sequence(const std::vector<uint8_t> & per_layer, const std::vector<int> & pool, size_t n) {
        uint8_t n_classes = 1;
        for (int id : pool) { n_classes = std::max<uint8_t>(n_classes, uint8_t(per_layer.at(size_t(id)) + 1)); }
        std::vector<uint64_t> weight(n_classes, 0), count(n_classes, 0);
        for (int id : pool) { ++weight[per_layer[size_t(id)]]; }
        const uint64_t total = uint64_t(pool.size());
        std::vector<uint8_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t best = 0;
            int64_t behind = INT64_MIN;
            for (uint8_t c = 0; c < n_classes; ++c) {
                if (!weight[c]) { continue; }
                const int64_t b = int64_t((uint64_t(i) + 1) * weight[c]) - int64_t(count[c] * total);
                if (b > behind) { behind = b; best = c; }
            }
            out[i] = best;
            ++count[best];
        }
        return out;
    }

    explicit vram_slot_table(size_t capacity, const std::vector<int> & priority, bool decay, double minimum=0,
            bool global=false, double half=2, int first=1, int last=92, int experts_per_layer=896) :
            count_decay(decay), minimum_count(minimum), global_pool(global), half_life(half),
            first_layer(first), last_layer(last), experts(experts_per_layer) {
        if (!std::isfinite(minimum) || minimum < 0 || minimum > 4 || (!decay && minimum != 0)) { throw std::runtime_error("VRAM minimum selection count"); }
        if (!std::isfinite(half) || half < 1 || half > 64 || (!decay && half != 2)) { throw std::runtime_error("VRAM decay half-life"); }
        if (first < 0 || last < first || last >= SSD_VRAM_MAX_LAYERS || experts_per_layer < 1 || experts_per_layer > 65536) { throw std::runtime_error("VRAM layer/expert geometry"); }
        if (priority.empty() || capacity > priority.size()*size_t(experts)) { throw std::runtime_error("VRAM cache capacity"); }
        pool_layers = priority;
        for(int id:priority)if(id<first_layer || id>last_layer)throw std::runtime_error("VRAM layer priority range");
        layers.resize(*std::max_element(priority.begin(),priority.end())+1);
        for(auto & l:layers){
            l.counts.assign(size_t(experts),0.0);l.held.assign(size_t(experts),0);l.keyed.assign(size_t(experts),{});
        }
        std::vector<bool> seen(layers.size());
        size_t assigned=0;
        for(size_t i=0;i<priority.size();++i) {
            int id=priority[i];
            if(id<first_layer || seen[id]) { throw std::runtime_error("VRAM cache layer priority"); }
            seen[id]=true;auto & l=layers[id];l.begin=assigned;
            l.count=capacity/priority.size()+(i<capacity%priority.size());assigned+=l.count;
        }
        slots.resize(capacity);
        // One payload arena, shared by all layers. Source keys retain the
        // layer identity; live compute/readiness leases still protect slots.
        if (global_pool) for (int id : priority) { layers[id].begin=0;layers[id].count=capacity; }
    }
    // Elastic storage is deliberately limited to the global pool. Its logical
    // slot IDs remain stable while tail blocks are added or removed; per-layer
    // heat survives a resize even when every payload slot is reclaimed.
    void reserve_global(size_t capacity) {
        if (!global_pool || capacity > pool_layers.size()*size_t(experts)) {
            throw std::runtime_error("invalid VRAM global reserve");
        }
        slots.reserve(capacity);
    }
    void resize_global(size_t capacity) {
        if (!global_pool || capacity > pool_layers.size()*size_t(experts) ||
                in_flight || lease_generation || native_pinned()) {
            throw std::runtime_error("invalid VRAM global resize phase");
        }
        if (capacity < slots.size() && std::any_of(
                slots.begin() + capacity, slots.end(), [](const entry & e) { return e.uploading || e.locked || e.native_refs; })) {
            throw std::runtime_error("VRAM global shrink with a live tail slot");
        }
        for (size_t i = capacity; i < slots.size(); ++i) change(slots[i], [](entry & x) { x = {}; });
        slots.resize(capacity);
        for (int id : pool_layers) {
            layers[id].begin = 0;
            layers[id].count = capacity;
        }
    }
    // A shrink to `keep` slots gives up the least valuable entries, not whatever the slots past `keep` hold: the moves
    // (a slot past keep, a slot below it) that bring the most valuable of those entries into empty slots first, then
    // into the slots of entries worth less. Value is cost-weighted effective_value when priced(), breaking ties toward
    // evicting redundant RAM-backed entries before unique VRAM-only ones, then lower raw score, then older touch.
    // Live slots (locked, uploading, natively referenced) neither move nor take a move.
    std::vector<std::pair<size_t,size_t>> compaction(size_t keep) const {
        std::vector<std::pair<size_t,size_t>> moves;
        if (keep >= slots.size()) return moves;
        const auto live = [](const entry & e) { return e.locked || e.uploading || e.native_refs; };
        struct compact_item {
            bool valid = false;
            double value = -1.0;
            bool ram = false;
            double raw = 0.0;
            uint64_t touched = 0;
            size_t slot = 0;
        };
        const bool evict_ram_tie = prefer_evict_ram_on_tie();
        const auto colder_value = [&](const compact_item & a, const compact_item & b) {
            if (a.valid != b.valid) return !a.valid;
            if (a.value != b.value) return a.value < b.value;
            if (a.ram != b.ram) return evict_ram_tie ? a.ram : !a.ram;
            return a.raw < b.raw;
        };
        const auto make_item = [&](size_t i) {
            const entry & e = slots[i];
            if (!e.valid) return compact_item{false, -1.0, false, 0.0, 0, i};
            const bool has_ram = ram_copy(e.key);
            const double raw = score(e);
            const double val = priced() ? raw * (has_ram ? ram_saving_clamped() : drive_saving_clamped()) : raw;
            return compact_item{true, val, has_ram, raw, e.touched, i};
        };
        // an entry moves into a slot of its own class only: a slot holds experts of one size
        uint8_t n_classes = 1;
        for (size_t i = 0; i < slots.size(); ++i) n_classes = std::max<uint8_t>(n_classes, uint8_t(slot_class(i) + 1));
        for (uint8_t c = 0; c < n_classes; ++c) {
            std::vector<compact_item> from, to;
            for (size_t i = keep; i < slots.size(); ++i) {
                if (slot_class(i) == c && slots[i].valid && !live(slots[i])) from.push_back(make_item(i));
            }
            for (size_t i = 0; i < keep; ++i) {
                if (slot_class(i) == c && !live(slots[i])) to.push_back(make_item(i));
            }
            std::sort(from.begin(), from.end(), [&](const compact_item & a, const compact_item & b) {
                if (colder_value(b, a)) return true;
                if (colder_value(a, b)) return false;
                return a.touched > b.touched;
            });
            std::sort(to.begin(), to.end(), [&](const compact_item & a, const compact_item & b) {
                if (colder_value(a, b)) return true;
                if (colder_value(b, a)) return false;
                return a.touched < b.touched;
            });
            for (size_t k = 0; k < from.size() && k < to.size() && colder_value(to[k], from[k]); ++k) {
                moves.push_back({from[k].slot, to[k].slot});
            }
        }
        return moves;
    }
    // A move compaction planned, its bytes copied: slot `to` holds what `from` held (the entry it replaces is
    // evicted), and `from` is empty.
    void move_entry(size_t from, size_t to) {
        if (from >= slots.size() || to >= slots.size() || from == to || in_flight || lease_generation) {
            throw std::runtime_error("invalid VRAM slot move");
        }
        const entry moved = slots[from];
        if (!moved.valid || moved.locked || moved.uploading || moved.native_refs ||
                slots[to].locked || slots[to].uploading || slots[to].native_refs) {
            throw std::runtime_error("VRAM slot move of a live slot");
        }
        if (slot_class(from) != slot_class(to)) { throw std::runtime_error("VRAM slot move into a slot of another size"); }
        change(slots[to], [&](entry & x) { evictions += x.valid; x = moved; });
        change(slots[from], [](entry & x) { x = {}; });
    }
    static bool same_source(const ssd_vram_source & a,const ssd_vram_source & b) {
        return a.device==b.device && a.inode==b.inode && a.inode_hi==b.inode_hi && a.size==b.size && a.offset==b.offset &&
            a.bytes==b.bytes && a.mtime_s==b.mtime_s && a.mtime_ns==b.mtime_ns &&
            a.ctime_s==b.ctime_s && a.ctime_ns==b.ctime_ns;
    }
    static bool same(const ssd_vram_request & a,const ssd_vram_request & b) {
        if(a.layer!=b.layer || a.expert!=b.expert)return false;
        for(int r=0;r<3;++r)if(!same_source(a.role[r],b.role[r]))return false;
        return true; // Routing weight is not part of immutable payload identity.
    }
    bool native_pinned() const {
        return std::any_of(slots.begin(),slots.end(),[](const entry & e){return e.native_refs!=0;});
    }
    // Whether the tier holds an expert now: a slot is valid with it, or reserved for a deferred upload of it that has
    // not completed (the layer's next prepare collects it first). A seed (reserve_cold_prefill) counts from its
    // publication (publish_cold_prefill), which no prepare does: a pass's planned seeds are published when the pass is
    // over (the prompt's next pass begins, or the decode phase completes the prefill), Q2's cold-prefill admission
    // right after its own copy. The
    // next-layer prefetch asks before it reads an expert into RAM. (layer, expert) stands for the key: one model's
    // experts have one source each. Every change of a slot's key, valid, uploading or seed goes through change(),
    // which keeps the count and the index of keyed slots (find).
    bool holds(int layer,int expert) const {
        return layer>=0 && size_t(layer)<layers.size() && expert>=0 && size_t(expert)<layers[layer].held.size() &&
            layers[layer].held[size_t(expert)]>0;
    }
    static bool held_by(const entry & e) { return e.valid || (e.uploading && !e.seed); }
    template<class F> void change(entry & e,F && update) {
        const uint32_t slot=uint32_t(&e-slots.data());
        const bool was=e.keyed;const int32_t layer=e.key.layer,expert=e.key.expert;
        if(held_by(e))--layers[e.key.layer].held[size_t(e.key.expert)];
        update(e);
        if(held_by(e))++layers[e.key.layer].held[size_t(e.key.expert)];
        const bool same_expert=layer==e.key.layer && expert==e.key.expert;
        if(was==e.keyed && (!was || same_expert))return; // the index has the slot where it was
        if(was){
            auto & v=layers[size_t(layer)].keyed[size_t(expert)];const auto it=std::find(v.begin(),v.end(),slot);
            if(it==v.end())throw std::runtime_error("VRAM slot index lost a slot");
            v.erase(it);
        }
        if(e.keyed){
            auto & v=layers[size_t(e.key.layer)].keyed[size_t(e.key.expert)];
            v.insert(std::upper_bound(v.begin(),v.end(),slot),slot);
        }
    }
    // The first slot of the request's layer range whose key is the request's and for which take(slot) holds, or -1;
    // the slots it looks at are the keyed ones with the request's expert, in slot order. A slot without a key keeps
    // the default one, which no request's sources match.
    template<class P> int find(const ssd_vram_request & request,P && take) const {
        const auto & l=layers[size_t(request.layer)];
        for(const uint32_t i:l.keyed[size_t(request.expert)]){
            const auto & e=slots[i];
            if(i>=l.begin && i<l.begin+l.count && take(e) && same(e.key,request))return int(i);
        }
        return -1;
    }
    // The native consumer cancelled: no payload is valid any more; heat stays.
    void invalidate() {
        for(auto & e:slots)change(e,[](entry & x){x.valid=false;x.locked=false;});
    }
    void clear() {
        if(in_flight || lease_generation || native_pinned()) { throw std::runtime_error("clear with live VRAM slots"); }
        for(auto & e:slots)e={};
        for(auto & l:layers){
            std::fill(l.counts.begin(),l.counts.end(),0.0);std::fill(l.held.begin(),l.held.end(),0);
            for(auto & v:l.keyed)v.clear();
            l.observed=l.score_step=0;l.score_factor=1;
        }
        hits.clear();admissions.clear();requests.clear();evicted.clear();has_evicted.clear();step=clock=0;
    }
    void next_token() { if(in_flight || lease_generation || native_pinned())throw std::runtime_error("token with live VRAM slots");++step; }
    double score(const entry & e) const {
        if (!count_decay) return 0;
        const auto & l=layers[e.key.layer];
        if (!global_pool) return l.counts[e.key.expert];
        // Layers not yet visited in the current token (observed == step - 1) belong to the same active step;
        // only decay across genuinely skipped tokens (lag > 1) so early layers do not steal slots from deeper ones.
        if (l.score_step!=step) {
            const uint64_t lag=step>l.observed?step-l.observed:0;
            const uint64_t age=lag>1?lag-1:0;
            l.score_factor=age?std::exp2(-double(age)/half_life):1.0;
            l.score_step=step;
        }
        return l.counts[e.key.expert]*l.score_factor;
    }
    // A request's predicted selections per decode token (ssd::place::expert_predictor) as the counts they would have
    // left: an expert selected at rate r every token has the decayed count r / (1 - 2^(-1/half_life)). The prior
    // replaces the layer's counts, the previous request's heat, which the prediction already weighs (its last source),
    // and decays from here like any count, so the request's own selections take over within a few half-lives. Only
    // between layers, with no lease.
    uint64_t priors = 0, lookaheads = 0, lookahead_used = 0, lookahead_unused = 0;
    void set_prior(int id, const float * rates, size_t n) {
        if(!count_decay)return;
        if(in_flight || lease_generation || !rates)throw std::runtime_error("invalid VRAM prior phase");
        if(id<first_layer || size_t(id)>=layers.size() || n!=size_t(experts))throw std::runtime_error("VRAM prior layer or expert count");
        auto & l=layers[size_t(id)];
        for(size_t e=0;e<n;++e)if(!std::isfinite(rates[e]) || rates[e]<0)throw std::runtime_error("VRAM prior rate");
        const double memory=1.0/(1.0-std::exp2(-1.0/half_life));
        for(size_t e=0;e<n;++e)l.counts[e]=rates[e]*memory;
        // the history up to the token before this one: the layer's prepare at this token decays it by one token and
        // adds this token's selections, as for any count
        l.observed=step?step-1:0;l.score_step=step;l.score_factor=1;
        ++priors;
    }
    // An expert of a later layer that the router lookahead predicts, admitted ahead of its selection on prepare's terms:
    // its count with that selection, weighed by the probability that the selection comes, against the victim's. Only an
    // empty slot or one whose expert the RAM cache keeps a copy of, as a prediction is not worth a drive read. The
    // selection itself is not counted: prepare counts what decode selects. Returns the slot, reserved for a deferred
    // upload (publish_upload or cancel_upload), or -1 (held, no victim, not worth it). Any phase but a lease: a live
    // layer's slots are locked, and nothing locked is a victim.
    int reserve_lookahead(const ssd_vram_request & request,double probability) {
        if(lease_generation || request.layer<first_layer || size_t(request.layer)>=layers.size() ||
                request.expert<0 || request.expert>=experts || !(probability>=0 && probability<=1)) {
            throw std::runtime_error("invalid VRAM lookahead reservation");
        }
        if(!priced() || !(candidate_saving>0) || holds(request.layer,request.expert))return -1;
        if(find(request,[](const entry & e){return e.valid || e.locked || e.native_refs || e.uploading;})>=0)return -1;
        const auto & l=layers[size_t(request.layer)];
        const double decayed=l.counts[size_t(request.expert)]*std::exp2(-double(step>l.observed?step-l.observed:0)/half_life);
        const double count=decayed+1;
        int victim=-1;double best=0.0;bool empty=false;
        for(size_t i=l.begin;i<l.begin+l.count;++i) {
            const auto & e=slots[i];
            if(e.locked || e.native_refs || e.uploading || !fits(i,request.layer))continue;
            if(!e.valid){victim=int(i);empty=true;break;}
            const double value=e.preloaded?-1.0:effective_value(e,true);
            if(victim>=0 && value>=best)continue;
            if(!e.preloaded && !ram_copy(e.key))continue;
            victim=int(i);best=value;
        }
        if(victim<0)return -1;
        if(!empty && best>=0.0 && (count<min_occupied_count(true) || probability*count*candidate_saving<=best*admission_margin))return -1;
        change(slots[size_t(victim)],[&](entry & x){
            evictions+=x.valid;lookahead_unused+=x.lookahead;x={};x.key=request;x.keyed=true;x.touched=++clock;x.uploading=true;x.lookahead=true;
        });
        ++lookaheads;
        return victim;
    }
    // n requests of one layer: a one-row decode layer's (at most 16), or a decode step of several rows' union of its
    // rows' experts (at most 256). demand_mask names which of the first 32 are demand (the later ones always are);
    // the heat counts the demand among the first `counted`, a step's first row, as a step counts a layer once.
    void prepare(const ssd_vram_request * input,size_t n,uint32_t demand_mask=UINT32_MAX,size_t counted=SIZE_MAX) {
        if(in_flight || lease_generation || !step || n>256)throw std::runtime_error("invalid VRAM prepare phase");
        const auto demand=[&](size_t j){return j>=32 || (demand_mask>>j&1u);};
        if(n)requests.assign(input,input+n);else requests.clear();
        hits.assign(n,-1);admissions.assign(n,-1);evicted.assign(n,{});has_evicted.assign(n,0);
        if(n==0){in_flight=true;return;}
        const int id=requests[0].layer;
        if(id<first_layer || size_t(id)>=layers.size())throw std::runtime_error("VRAM layer out of range");
        auto & l=layers[id];
        for(const auto & r:requests)if(r.layer!=id || r.expert<0 || r.expert>=experts)throw std::runtime_error("VRAM expert out of range");
        if(l.observed!=step) {
            const double factor=std::exp2(-double(step-l.observed)/half_life);
            for(auto & value:l.counts)value*=factor;
            std::vector<bool> seen(static_cast<size_t>(experts), false);
            for(size_t j=0;j<n && j<counted;++j){const auto & r=requests[j];if(demand(j)&&!seen[r.expert]){l.counts[r.expert]+=1;seen[r.expert]=true;}}
            l.observed=step;
            l.score_step=step;l.score_factor=1;
        }
        // Pin all selected hits before choosing any victim, including a hit
        // that appears after a miss in the original router order. A seed's
        // or a preloaded entry's first hit makes it an ordinary entry.
        for(size_t j=0;j<n;++j) {
            if(!demand(j))continue;
            const int i=find(requests[j],[](const entry & e){return e.valid;});
            if(i<0)continue;
            auto & e=slots[size_t(i)];
            e.locked=true;e.touched=++clock;hits[j]=i;
            e.seed=e.preloaded=false;
            if(e.lookahead){e.lookahead=false;++lookahead_used;}
        }
        std::vector<size_t> order;
        for(size_t i=0;i<n;++i)if(demand(i)&&hits[i]<0)order.push_back(i);
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){
            return count_decay && l.counts[requests[a].expert]>l.counts[requests[b].expert];
        });
        const bool is_priced=priced();
        const double ram_s=is_priced?ram_saving_clamped():1.0;
        const double drv_s=is_priced?drive_saving_clamped():1.0;
        const double min_s=std::min(ram_s,drv_s);
        const bool evict_ram_tie=prefer_evict_ram_on_tie();
        std::vector<int8_t> ram_cache;
        auto query_ram=[&](size_t slot,const ssd_vram_request & key) -> bool {
            if(!ram_holds)return false;
            if(ram_cache.empty())ram_cache.assign(slots.size(),int8_t(-1));
            int8_t & cached=ram_cache[slot];
            if(cached<0)cached=ram_copy(key)?int8_t(1):int8_t(0);
            return cached!=0;
        };
        for(size_t j:order) {
            const double count=l.counts[requests[j].expert];
            if(count_decay && (is_priced?!(candidate_saving>0):count<minimum_count))continue;
            if(find(requests[j],[](const entry & e){return e.locked || e.native_refs || e.uploading;})>=0)continue;
            int empty_victim=-1,preloaded_victim=-1,occupied_victim=-1;
            double best_val=0.0,best_raw=0.0;
            bool best_ram=false;
            uint64_t best_touched=0;
            for(size_t i=l.begin;i<l.begin+l.count;++i) {
                const auto & e=slots[i];if(e.locked || e.native_refs || e.uploading || !fits(i,id))continue;
                if(!e.valid){empty_victim=int(i);break;}
                if(e.preloaded){
                    if(preloaded_victim<0)preloaded_victim=int(i);
                    continue;
                }
                if(preloaded_victim>=0)continue;
                const double s=score(e);
                if(occupied_victim>=0 && is_priced){
                    const double lb=s*min_s;
                    if(lb>best_val)continue;
                    if(lb==best_val && best_val==0.0 && best_ram==evict_ram_tie && best_raw==0.0 &&
                            s==0.0 && e.touched>=best_touched)continue;
                }
                const bool has_ram=is_priced?query_ram(i,e.key):false;
                const double val=is_priced?s*(has_ram?ram_s:drv_s):s;
                bool better=occupied_victim<0;
                if(!better){
                    if(val!=best_val)better=val<best_val;
                    else if(has_ram!=best_ram)better=evict_ram_tie?has_ram:!has_ram;
                    else if(s!=best_raw)better=s<best_raw;
                    else better=e.touched<best_touched;
                }
                if(better){
                    occupied_victim=int(i);best_val=val;best_ram=has_ram;best_raw=s;best_touched=e.touched;
                }
            }
            const int victim=empty_victim>=0?empty_victim:(preloaded_victim>=0?preloaded_victim:occupied_victim);
            if(victim<0)continue;
            auto & e=slots[size_t(victim)];
            const bool occupied=e.valid && !e.preloaded;
            if(occupied && count_decay){
                if(is_priced){
                    if(count<min_occupied_count(best_ram))continue;
                    if(count*candidate_saving<=best_val*admission_margin)continue;
                }else if(count<best_raw){
                    continue;
                }
            }
            if(e.valid){evicted[j]=e.key;has_evicted[j]=1;}
            lookahead_unused+=e.lookahead;
            change(e,[&](entry & x){evictions+=x.valid;x.valid=false;x.seed=x.preloaded=x.lookahead=false;x.locked=true;x.key=requests[j];x.keyed=true;x.touched=++clock;});
            admissions[j]=victim;
        }
        in_flight=true;
    }
    void publish(size_t request_index) {
        if(!in_flight || request_index>=admissions.size() || admissions[request_index]<0)throw std::runtime_error("VRAM publication without reservation");
        auto & e=slots[admissions[request_index]];
        if(!e.locked || e.valid || e.uploading)throw std::runtime_error("duplicate VRAM publication");
        change(e,[](entry & x){x.valid=true;});++admitted;
    }
    // A deferred upload keeps its reservation after finish() unlocks the layer, until publish_upload.
    void reserve_upload(size_t request_index) {
        if(!in_flight || request_index>=admissions.size() || admissions[request_index]<0)throw std::runtime_error("deferred VRAM upload without reservation");
        auto & e=slots[admissions[request_index]];
        if(!e.locked || e.valid || e.uploading)throw std::runtime_error("duplicate deferred VRAM upload");
        change(e,[](entry & x){x.uploading=true;});
    }
    void publish_upload(size_t slot,const ssd_vram_request & key) {
        if(in_flight || lease_generation || slot>=slots.size())throw std::runtime_error("invalid deferred VRAM publication phase");
        auto & e=slots[slot];
        if(!e.uploading || e.valid || !same(e.key,key))throw std::runtime_error("deferred VRAM publication lost its reservation");
        change(e,[](entry & x){x.uploading=false;x.valid=true;});++admitted;
    }
    // A slot an allocation for `layer` may take: an empty one, or one preloaded with an expert no request has used,
    // of a layer up to `layer`. A prefill reaches the layers in order, and a pass has used what it will of a layer it
    // has reached (adopt_preloaded), so this leaves the experts of the layers ahead of it in their slots.
    static bool available(const entry & e,int layer) {
        return !e.locked && !e.native_refs && !e.uploading && (!e.valid || (e.preloaded && e.key.layer<=layer));
    }
    // A prefill's use of the preloaded entries of the experts its pass routes in a layer (the next prepare's union,
    // before its seeds are planned): each becomes a seed of its prompt, as if the prefill had copied it into an empty
    // slot. The others of the layer stay preloaded, and so available to its seeds.
    void adopt_preloaded(const ssd_vram_request * input,size_t n) {
        for(size_t j=0;j<n;++j) {
            const int i=find(input[j],[](const entry & e){return e.valid && e.preloaded;});
            if(i>=0)change(slots[size_t(i)],[](entry & x){x.preloaded=false;x.seed=true;});
        }
    }
    // Cold prefill fills only available slots. It deliberately does not call
    // prepare(), increment counts, or evict an existing decode entry.
    // A seeded entry therefore has score zero until decode actually requests
    // it (unless the caller explicitly seeds prompt heat via seed_prefill_heat).
    int reserve_cold_prefill(const ssd_vram_request & request,
            ssd_vram_request * evicted_out = nullptr, bool * has_evicted_out = nullptr) {
        return reserve_unrequested(request,request.layer,true,evicted_out,has_evicted_out);
    }
    // At load: an empty slot for an expert no request has named yet, its copy to follow (publish_cold_prefill).
    int reserve_preload(const ssd_vram_request & request) {
        return reserve_unrequested(request,first_layer-1,false);
    }
    // Splits free_slots(id) into un-adopted preloaded slots belonging specifically to layer `id` (which belong to
    // this layer directly rather than being divided across all remaining layers) and shared empty/earlier-layer slots.
    void free_slot_counts(int id, size_t & own_preloaded, size_t & shared_free) const {
        own_preloaded=shared_free=0;
        if(id<first_layer || size_t(id)>=layers.size())return;
        const auto & l=layers[size_t(id)];
        for(size_t i=l.begin;i<l.begin+l.count;++i){
            const auto & e=slots[i];
            if(!available(e,id) || !fits(i,id))continue;
            if(e.valid && e.preloaded && e.key.layer==id)++own_preloaded;
            else ++shared_free;
        }
    }
    size_t class_slot_count(int id) const {
        if(id<first_layer || size_t(id)>=layers.size())return 0;
        const auto & l=layers[size_t(id)];
        size_t n=0;
        for(size_t i=l.begin;i<l.begin+l.count;++i)n+=fits(i,id);
        return n;
    }
    static double prefill_route_rel(int32_t route_count, uint64_t total_routes, int n_experts) {
        if(route_count<=0 || total_routes==0 || n_experts<=0)return 0.0;
        return double(route_count)*double(n_experts)/double(total_routes);
    }
    static double prefill_route_heat(int32_t route_count, uint64_t total_routes, int n_experts) {
        const double rel=prefill_route_rel(route_count,total_routes,n_experts);
        return rel>0.0?std::min(max_prefill_seed_heat,0.5+rel):0.0;
    }
    // Brings layer `id`'s counts up to `step`, gently eases stale previous-prompt heat on warm multi-token prompts,
    // and seeds bounded prompt heat onto already-resident prompt experts before warm topic-shift swap selection.
    void prepare_prefill_heat(int id, const ssd_vram_request * input, const int32_t * routes, size_t n,
            uint64_t total_routes, int32_t max_route, bool warm_prompt) {
        if(!count_decay || !n || !input || !routes || id<first_layer || size_t(id)>=layers.size())return;
        if(total_routes<min_prefill_heat_routes || max_route<2)return;
        auto & l=layers[size_t(id)];
        if(step>l.observed){
            const double factor=std::exp2(-double(step-l.observed)/half_life);
            for(auto & v:l.counts)v*=factor;
            l.observed=step;l.score_step=step;l.score_factor=1.0;
        }
        if(warm_prompt && total_routes>=min_prefill_warm_decay_routes){
            const double ease=std::exp2(-0.5);
            for(auto & v:l.counts)v*=ease;
        }
        for(size_t j=0;j<n;++j){
            if(routes[j]<=0 || input[j].layer!=id || input[j].expert<0 || input[j].expert>=experts)continue;
            if(find(input[j],[](const entry & e){return e.valid;})<0)continue;
            const double heat=prefill_route_heat(routes[j],total_routes,experts);
            auto & c=l.counts[size_t(input[j].expert)];
            if(heat>c)c=heat;
        }
    }
    // Records bounded prompt heat after prefill seed planning: newly seeded experts get full bounded heat so 1-hit
    // decode churn cannot evict them immediately; un-seeded above-average prompt experts get a smaller boost.
    void finish_prefill_heat(int id, const ssd_vram_request * input, const int32_t * routes,
            const int * seed_slots, size_t n, uint64_t total_routes, int32_t max_route) {
        if(!count_decay || !n || !input || !routes || id<first_layer || size_t(id)>=layers.size())return;
        if(total_routes<min_prefill_heat_routes || max_route<2)return;
        auto & l=layers[size_t(id)];
        for(size_t j=0;j<n;++j){
            if(routes[j]<=0 || input[j].layer!=id || input[j].expert<0 || input[j].expert>=experts)continue;
            auto & c=l.counts[size_t(input[j].expert)];
            if(seed_slots && seed_slots[j]>=0){
                const double heat=prefill_route_heat(routes[j],total_routes,experts);
                if(heat>c)c=heat;
            }else if(find(input[j],[](const entry & e){return e.valid;})<0){
                const double rel=prefill_route_rel(routes[j],total_routes,experts);
                if(rel>=1.0){
                    const double heat=std::min(max_prefill_unseeded_heat,0.5*rel);
                    if(heat>c)c=heat;
                }
            }
        }
    }
    // Warm-prompt topic-shift re-seeding: swaps a hot non-VRAM prompt expert into the coldest redundant RAM-backed
    // (ram_copy == true) non-seed slot when cand_heat strictly exceeds score(victim) * hysteresis (zero SSD loss).
    int reserve_warm_prefill(const ssd_vram_request & request, double cand_heat,
            double hysteresis = warm_seed_hysteresis) {
        if(in_flight || lease_generation || native_pinned() || request.layer<first_layer ||
                size_t(request.layer)>=layers.size() || request.expert<0 || request.expert>=experts) {
            throw std::runtime_error("invalid warm-prefill VRAM reservation phase");
        }
        if(!count_decay || !ram_holds || !(cand_heat>0.0) || !(hysteresis>=1.0))return -1;
        if(find(request,[](const entry & e){return e.valid || e.uploading;})>=0)return -1;
        const auto & l=layers[size_t(request.layer)];
        int victim=-1;
        double best_score=0.0;
        uint64_t best_touched=0;
        for(size_t i=l.begin;i<l.begin+l.count;++i){
            const auto & e=slots[i];
            if(e.locked || e.native_refs || e.uploading || !e.valid || e.preloaded || e.seed || !fits(i,request.layer))continue;
            const double s=score(e);
            if(cand_heat<=s*hysteresis)continue;
            if(victim>=0 && (s>best_score || (s==best_score && e.touched>=best_touched)))continue;
            if(!ram_copy(e.key))continue;
            victim=int(i);best_score=s;best_touched=e.touched;
        }
        if(victim<0)return -1;
        change(slots[size_t(victim)],[&](entry & x){
            evictions+=x.valid;x={};x.key=request;x.keyed=true;x.touched=++clock;x.uploading=true;x.seed=true;x.preloaded=false;
        });
        return victim;
    }
    struct seed_reservation {
        int request_index = -1;
        int slot = -1;
        bool swapped = false;
        bool has_evicted = false;
        ssd_vram_request evicted = {};
    };
    static constexpr uint64_t default_seed_swap_budget_bytes = uint64_t(1280) << 20; // 1.25 GiB per prompt
    // Shared prefill seed planner (CUDA/ROCm/Vulkan):
    // 1. Updates bounded prompt heat for already-resident experts (easing stale heat on warm multi-token prompts).
    // 2. Allocates free quota = layer's own un-adopted preloaded slots + shared empty/earlier-layer slots / remaining_class_layers.
    // 3. On multi-token prompts with a RAM cache, swaps a bounded H2D budget of hot non-VRAM experts into cold
    //    redundant RAM-backed (ram_copy == true) non-seed VRAM entries (zero SSD loss).
    // 4. Seeds bounded prompt heat on newly reserved seeds and hot un-seeded prompt experts.
    std::vector<seed_reservation> plan_layer_seeds(
            const ssd_vram_request * input, const int32_t * routes, size_t n,
            size_t remaining_class_layers, size_t total_class_layers,
            bool warm_prompt, uint64_t slot_transfer_bytes,
            uint64_t & swap_bytes_used, uint64_t swap_budget_bytes = default_seed_swap_budget_bytes) {
        std::vector<seed_reservation> out;
        if(!n || !input || !routes)return out;
        const int layer_id=input[0].layer;
        if(layer_id<first_layer || size_t(layer_id)>=layers.size())return out;
        uint64_t total_routes=0;
        int32_t max_route=0;
        std::vector<int> order;
        order.reserve(n);
        for(size_t j=0;j<n;++j){
            if(routes[j]>0){
                total_routes+=uint64_t(routes[j]);
                if(routes[j]>max_route)max_route=routes[j];
                order.push_back(int(j));
            }
        }
        prepare_prefill_heat(layer_id,input,routes,n,total_routes,max_route,warm_prompt);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return routes[size_t(a)]>routes[size_t(b)];});
        const size_t left=std::max<size_t>(remaining_class_layers,1);
        size_t own_preloaded=0,shared_free=0;
        free_slot_counts(layer_id,own_preloaded,shared_free);
        const size_t free_quota=own_preloaded+shared_free/left;
        std::vector<int> assigned(n,-1);
        size_t cold_taken=0;
        for(int j:order){
            if(cold_taken==free_quota)break;
            if(find(input[j],[](const entry & e){return e.valid || e.uploading;})>=0)continue;
            ssd_vram_request evicted_key={};
            bool was_valid=false;
            const int slot=reserve_cold_prefill(input[j],&evicted_key,&was_valid);
            if(slot<0)break;
            assigned[size_t(j)]=slot;
            out.push_back({j,slot,false,was_valid,evicted_key});
            ++cold_taken;
        }
        if(count_decay && ram_holds && total_routes>=min_prefill_heat_routes && max_route>=2 &&
                slot_transfer_bytes>0 && swap_bytes_used<swap_budget_bytes){
            const uint64_t rem_bytes=swap_budget_bytes-swap_bytes_used;
            const size_t rem_slots=size_t(rem_bytes/slot_transfer_bytes);
            if(rem_slots>0){
                const size_t layer_share=class_slot_count(layer_id)/std::max<size_t>(total_class_layers,1);
                const size_t layer_cap=std::max<size_t>(4,layer_share/8);
                const size_t budget_share=std::max<size_t>(1,rem_slots/left);
                const size_t swap_quota=std::min(layer_cap,budget_share);
                size_t swapped=0;
                for(int j:order){
                    if(swapped==swap_quota)break;
                    if(assigned[size_t(j)]>=0)continue;
                    const double rel=prefill_route_rel(routes[size_t(j)],total_routes,experts);
                    if(rel<warm_seed_min_rel)break;
                    if(find(input[j],[](const entry & e){return e.valid || e.uploading;})>=0)continue;
                    const double cand_heat=prefill_route_heat(routes[size_t(j)],total_routes,experts);
                    const int slot=reserve_warm_prefill(input[j],cand_heat);
                    if(slot<0)break;
                    assigned[size_t(j)]=slot;
                    out.push_back({j,slot,true,false,{}});
                    ++swapped;
                    swap_bytes_used+=slot_transfer_bytes;
                }
            }
        }
        finish_prefill_heat(layer_id,input,routes,assigned.data(),n,total_routes,max_route);
        return out;
    }
    // Slots no entry holds (all of them in a global pool's layer ranges): what a preload may fill.
    size_t empty_slots() const {
        return size_t(std::count_if(slots.begin(),slots.end(),[](const entry & e){
            return !e.valid && !e.locked && !e.native_refs && !e.uploading;}));
    }
    // Slots a prefill may seed in layer `id` (all of them in a global pool).
    size_t free_slots(int id) const {
        if(id<first_layer || size_t(id)>=layers.size())return 0;
        const auto & l=layers[id];
        size_t n=0;
        for(size_t i=l.begin;i<l.begin+l.count;++i)n+=available(slots[i],id) && fits(i,id);
        return n;
    }
    // Seeds the decode after their prompt never selected: prompt heat of a request that is over. Before the next
    // prompt's seeds each becomes what a preload is: it keeps its expert, held and found by a lookup, and the next
    // prompt's seeds and decode's misses take its slot as if it were empty (available, prepare). So the next prompt
    // plans with these slots, and their experts stay until something needs the slot. Returns how many.
    size_t release_unused_seeds() {
        if(in_flight || lease_generation || native_pinned())throw std::runtime_error("release seeds with live VRAM slots");
        size_t n=0;
        for(auto & e:slots)if(e.valid && e.seed && !e.locked){change(e,[](entry & x){x.seed=false;x.preloaded=true;});++n;}
        return n;
    }
    void publish_cold_prefill(size_t slot,const ssd_vram_request & request) {
        if(in_flight || lease_generation || slot>=slots.size())
            throw std::runtime_error("invalid cold-prefill VRAM publication phase");
        auto & e=slots[slot];
        if(!e.uploading || e.valid || !same(e.key,request))
            throw std::runtime_error("cold-prefill VRAM publication lost its reservation");
        change(e,[](entry & x){x.uploading=false;x.valid=true;});++admitted;
    }
    // A reservation of a slot no request asked for: a seed (seed) or a preload. `layer`: the latest layer whose
    // preloaded entries it may take (available); below first_layer, only an empty slot.
    // Prefers truly empty slots first, then redundant RAM-backed preloaded slots, then this layer's own preloaded
    // slots, then leftover earlier-layer preloaded slots.
    int reserve_unrequested(const ssd_vram_request & request,int layer,bool seed,
            ssd_vram_request * evicted_out = nullptr, bool * has_evicted_out = nullptr) {
        if(has_evicted_out)*has_evicted_out=false;
        if(in_flight || lease_generation || native_pinned() || request.layer<first_layer ||
                size_t(request.layer)>=layers.size() || request.expert<0 || request.expert>=experts) {
            throw std::runtime_error("invalid unrequested VRAM reservation phase");
        }
        if(find(request,[](const entry & e){return e.valid || e.uploading;})>=0)return -1;
        const auto & l=layers[request.layer];
        int chosen=-1,chosen_rank=4;
        for(size_t i=l.begin;i<l.begin+l.count;++i) {
            const auto & e=slots[i];
            if(!available(e,layer) || !fits(i,request.layer))continue;
            if(!e.valid){chosen=int(i);break;}
            int rank=e.key.layer==request.layer?2:3;
            if(chosen_rank>1 && ram_copy(e.key))rank=1;
            if(chosen<0 || rank<chosen_rank){chosen=int(i);chosen_rank=rank;}
        }
        if(chosen<0)return -1;
        auto & e=slots[size_t(chosen)];
        if(e.valid){
            if(evicted_out)*evicted_out=e.key;
            if(has_evicted_out)*has_evicted_out=true;
        }
        change(e,[&](entry & x){evictions+=x.valid;x={};x.key=request;x.keyed=true;x.touched=++clock;x.uploading=true;x.seed=seed;x.preloaded=!seed;});
        return chosen;
    }
    // Drops a reservation whose copy did not complete: a seed's, or a deferred upload's in a block given back.
    void cancel_upload(size_t slot,const ssd_vram_request & request) {
        if(slot>=slots.size())return;
        auto & e=slots[slot];
        if(e.uploading && !e.valid && same(e.key,request))change(e,[](entry & x){x={};});
    }
    void cancel_cold_prefill(size_t slot,const ssd_vram_request & request) { cancel_upload(slot,request); }
    // Only prepare locks a slot in flight: its hits and its admissions.
    void finish() {
        if(!in_flight)throw std::runtime_error("VRAM finish without prepare");
        for(int s:hits)if(s>=0)slots[size_t(s)].locked=false;
        for(int s:admissions)if(s>=0)slots[size_t(s)].locked=false;
        in_flight=false;
    }
    // Read-only grouped-prefill lease. Unlike prepare(), this accepts the full
    // distinct-expert union, does not update heat/admission state, and returns
    // physical slot IDs so a later worker can reuse each resident triplet.
    uint64_t acquire_slots(const ssd_vram_request * input, size_t n, int * found) {
        if (in_flight || lease_generation || native_pinned() || n > size_t(experts) ||
                (n && (!input || !found)) || next_generation == UINT64_MAX) {
            throw std::runtime_error("invalid VRAM grouped-prefill lease phase");
        }
        for (size_t j = 0; j < n; ++j) {
            if (input[j].layer < first_layer || size_t(input[j].layer) >= layers.size() || input[j].expert < 0 || input[j].expert >= experts)
                throw std::runtime_error("invalid VRAM residency key");
            found[j] = find(input[j], [](const entry & e) { return e.valid; });
            if (found[j] >= 0) { slots[size_t(found[j])].locked = true; }
        }
        return lease_generation = ++next_generation;
    }
    void validate_ready(uint64_t generation) const {
        if (!generation || generation != lease_generation || in_flight)
            throw std::runtime_error("stale VRAM ready lease");
    }
    void release_ready(uint64_t generation) {
        validate_ready(generation);
        for (auto & e : slots) e.locked = false;
        lease_generation = 0;
    }
    void abort() {
        if(native_pinned())throw std::runtime_error("abort with native VRAM leases");
        for(auto & e:slots){if(e.locked && !e.valid)e={};e.locked=false;}
        in_flight=false;lease_generation=0;
        clear(); // Error paths never preserve partially validated payload.
    }
};
