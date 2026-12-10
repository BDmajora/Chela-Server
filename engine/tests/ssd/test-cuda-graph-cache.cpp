// SPDX-License-Identifier: Apache-2.0
// Host unit tests for ggml-cuda phase-managed CUDA graph cache policy (graph-cache.h):
//   1. view_offs topology hash discrimination
//   2. Alternating multi-shape rebuilds with brand-new cgraph->uids (bounded size, direct replay)
//   3. Identical unnamed topology splits with distinct weight pointers (30 & 80 uniform layers),
//      exact match across rebuilds, cross-phase weight-pointer affinity (WEIGHTS and USAGE_ANY),
//      uid == 0 handling, ineligible empty-slot reuse, and max_ordinal LRU collision fallback
//   4. Cross-phase retention across repeated draft cgraph->uid steps (no premature mid-phase sweep)
//   5. Bounded LRU entry cap, executable instance cap, cross-phase pinning (decode vs prefill),
//      reverse uid-map cleanup, hard uid-map cap, and OOM idle-instance eviction

#include "ggml-cuda/graph-cache.h"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "test-cuda-graph-cache FAILED: %s\n", msg);
        std::abort();
    }
}

enum ggml_backend_buffer_usage mock_buffer_usage(ggml_backend_buffer_t buf) {
    return buf ? buf->usage : GGML_BACKEND_BUFFER_USAGE_ANY;
}

struct mock_graph_entry {
    uint64_t uid                   = 0;
    uint64_t compat_uid            = 0;
    bool     compat_result         = false;
    uint64_t use_seq               = 0;
    uint64_t last_phase_generation = 0;
    uint64_t last_cgraph_uid       = 0;
    bool     warmup_complete       = false;
    bool     instance              = false;
    bool     ptr_hashes_valid      = false;
    std::vector<ggml_cuda_graph_node_properties> node_props;
    ggml_cuda_graph_ptr_hashes ptr_hashes;

    bool has_instance() const { return instance; }
};

struct mock_graph_cache {
    using graph_map =
        std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<mock_graph_entry>, ggml_cuda_graph_key_hash>;

    graph_map                    graphs;
    ggml_cuda_graph_ordinals_map ordinals_by_sig;
    ggml_cuda_graph_uid_map      keys_by_uid;

    uint64_t max_ordinal         = GGML_CUDA_GRAPH_CACHE_MAX_ORDINAL;
    size_t   max_phase_entries   = GGML_CUDA_GRAPH_CACHE_MAX_PHASE_ENTRIES;
    size_t   max_phase_instances = GGML_CUDA_GRAPH_CACHE_MAX_PHASE_INSTANCES;
    size_t   max_uid_entries     = GGML_CUDA_GRAPH_CACHE_MAX_UID_MAP_ENTRIES;

    int      phase               = 0;
    uint64_t generation          = 0;
    uint64_t use_seq             = 0;
    bool     phase_seen          = false;

    uint64_t topology_new         = 0;
    uint64_t topology_matched     = 0;
    uint64_t topology_invalidated = 0;
    uint64_t signature_collisions = 0;
    uint64_t sync_calls           = 0;
    uint64_t instances_destroyed  = 0;
    uint64_t captures             = 0;
    uint64_t instantiates         = 0;
    uint64_t exec_updates         = 0;
    uint64_t direct_replays       = 0;

    void begin_phase(int p) {
        phase = p;
        generation++;
        phase_seen = false;
        keys_by_uid.clear();
        topology_new = 0;
        topology_matched = 0;
        topology_invalidated = 0;
        signature_collisions = 0;
    }

    void end_phase(int p, bool retain) {
        for (auto it = graphs.begin(); it != graphs.end(); ) {
            const bool stale = retain && phase_seen &&
                it->first.phase == p &&
                it->second->last_phase_generation != generation;
            if (it->first.phase == p && (!retain || stale)) {
                if (stale) {
                    topology_invalidated++;
                }
                if (it->second->instance) {
                    instances_destroyed++;
                }
                it = ggml_cuda_graph_erase_entry(graphs, ordinals_by_sig, keys_by_uid, it);
            } else {
                ++it;
            }
        }
        keys_by_uid.clear();
        phase = 0;
    }

    struct step_result {
        ggml_cuda_graph_key key;
        bool phase_reentry      = false;
        bool had_instance       = false;
        bool properties_changed = false;
        bool used_graph         = false;
        bool replayed_directly  = false;
    };

    step_result run_step(const ggml_cgraph * cg, bool compatible = true) {
        step_result r;
        if (phase == 0) {
            r.key.first_node_ptr = cg->n_nodes > 0 ? cg->nodes[0] : nullptr;
        } else {
            r.key = ggml_cuda_graph_resolve_phase_key(
                graphs, ordinals_by_sig, keys_by_uid,
                phase, generation, cg, max_ordinal,
                mock_buffer_usage, signature_collisions);
        }

        auto it = graphs.find(r.key);
        if (it == graphs.end()) {
            it = graphs.emplace(r.key, std::make_unique<mock_graph_entry>()).first;
            ggml_cuda_graph_sig_insert_ordinal(ordinals_by_sig, r.key);
        }
        mock_graph_entry & entry = *it->second;
        entry.use_seq = ++use_seq;
        r.had_instance = entry.instance;

        if (r.key.phase != 0) {
            r.phase_reentry = ggml_cuda_graph_begin_phase_entry(
                graphs, ordinals_by_sig, keys_by_uid,
                r.key, entry, cg->uid, generation,
                max_phase_entries, max_uid_entries,
                phase_seen, topology_new, topology_matched, topology_invalidated,
                [this]() { sync_calls++; });
        }

        if (!compatible) {
            return r;
        }

        r.properties_changed = ggml_cuda_graph_update_entry_props(
            entry, cg, r.key.phase != 0, mock_buffer_usage);

        bool update_required = false;
        if (r.phase_reentry && r.had_instance) {
            entry.warmup_complete = true;
            r.used_graph = true;
            update_required = r.properties_changed;
        } else if (!entry.warmup_complete) {
            if (!r.properties_changed) {
                entry.warmup_complete = true;
                r.used_graph = true;
                update_required = true;
            }
        } else if (r.properties_changed) {
            entry.warmup_complete = false;
        } else {
            r.used_graph = true;
            update_required = !entry.instance;
        }

        if (r.used_graph) {
            if (update_required) {
                captures++;
            }
            if (!entry.instance) {
                if (r.key.phase != 0) {
                    ggml_cuda_graph_evict_phase_instances(
                        graphs, keys_by_uid, r.key, generation, max_phase_instances,
                        [this]() { sync_calls++; },
                        [this](mock_graph_entry & e) {
                            e.instance = false;
                            instances_destroyed++;
                        });
                }
                entry.instance = true;
                instantiates++;
            } else if (update_required) {
                exec_updates++;
            } else {
                r.replayed_directly = true;
                direct_replays++;
            }
        }

        return r;
    }

    size_t count_live_instances(int filter_phase = -1) const {
        size_t n = 0;
        for (const auto & item : graphs) {
            if (filter_phase >= 0 && item.first.phase != filter_phase) {
                continue;
            }
            if (item.second && item.second->instance) {
                ++n;
            }
        }
        return n;
    }

    size_t count_entries(int filter_phase) const {
        size_t n = 0;
        for (const auto & item : graphs) {
            if (item.first.phase == filter_phase) {
                ++n;
            }
        }
        return n;
    }

    void assert_invariants() const {
        // Every ordinal bucket entry must exist in graphs, sorted strictly ascending.
        size_t indexed = 0;
        for (const auto & [sig, bucket] : ordinals_by_sig) {
            require(!bucket.empty(), "empty ordinal bucket retained");
            for (size_t i = 0; i < bucket.size(); ++i) {
                if (i > 0) {
                    require(bucket[i - 1] < bucket[i], "ordinal bucket not strictly sorted");
                }
                const ggml_cuda_graph_key k = ggml_cuda_graph_make_key(sig, bucket[i]);
                require(graphs.find(k) != graphs.end(), "dangling ordinal in ordinals_by_sig");
                ++indexed;
            }
        }
        size_t phase_entries = 0;
        for (const auto & item : graphs) {
            if (item.first.phase != 0) {
                ++phase_entries;
            }
        }
        require(indexed == phase_entries, "ordinals_by_sig count != phase entry count");
        require(keys_by_uid.size() <= max_uid_entries, "keys_by_uid exceeded hard cap");
        for (const auto & [uid, key] : keys_by_uid) {
            auto git = graphs.find(key);
            require(git != graphs.end(), "dangling key in keys_by_uid");
            require(git->second->last_cgraph_uid == uid, "keys_by_uid owner mismatch");
        }
    }
};

struct mock_split {
    ggml_tensor weight{};
    ggml_tensor kv{};
    ggml_tensor input{};
    ggml_tensor out{};
    ggml_tensor * nodes[1]{};
    ggml_tensor * leafs[3]{};
    ggml_cgraph cg{};

    void init(const char * node_name, int64_t n_tokens,
              ggml_backend_buffer_t w_buf, void * w_ptr,
              ggml_backend_buffer_t kv_buf, void * kv_ptr,
              ggml_backend_buffer_t c_buf, void * in_ptr, void * out_ptr,
              uint64_t uid, size_t view_offs = 0) {
        std::memset(&weight, 0, sizeof(weight));
        std::memset(&kv,     0, sizeof(kv));
        std::memset(&input,  0, sizeof(input));
        std::memset(&out,    0, sizeof(out));
        std::memset(&cg,     0, sizeof(cg));

        weight.type   = GGML_TYPE_F16;
        weight.op     = GGML_OP_NONE;
        weight.ne[0]  = 64;
        weight.ne[1]  = 64;
        weight.nb[0]  = 2;
        weight.nb[1]  = 128;
        weight.buffer = w_buf;
        weight.data   = w_ptr;

        kv.type   = GGML_TYPE_F16;
        kv.op     = GGML_OP_NONE;
        kv.ne[0]  = 64;
        kv.ne[1]  = 32;
        kv.nb[0]  = 2;
        kv.nb[1]  = 128;
        kv.buffer = kv_buf;
        kv.data   = kv_ptr;

        input.type   = GGML_TYPE_F32;
        input.op     = GGML_OP_NONE;
        input.flags  = GGML_TENSOR_FLAG_INPUT;
        input.ne[0]  = 64;
        input.ne[1]  = n_tokens;
        input.nb[0]  = 4;
        input.nb[1]  = 256;
        input.buffer = c_buf;
        input.data   = in_ptr;
        input.view_offs = view_offs;

        out.type   = GGML_TYPE_F32;
        out.op     = GGML_OP_MUL_MAT;
        out.ne[0]  = 64;
        out.ne[1]  = n_tokens;
        out.nb[0]  = 4;
        out.nb[1]  = 256;
        out.src[0] = &weight;
        out.src[1] = &input;
        out.src[2] = kv_ptr ? &kv : nullptr;
        out.buffer = c_buf;
        out.data   = out_ptr;
        if (node_name && node_name[0] != '\0') {
            std::strncpy(out.name, node_name, sizeof(out.name) - 1);
        }

        nodes[0] = &out;
        leafs[0] = &weight;
        leafs[1] = &input;
        leafs[2] = &kv;
        cg.nodes   = nodes;
        cg.n_nodes = 1;
        cg.leafs   = leafs;
        cg.n_leafs = kv_ptr ? 3 : 2;
        cg.uid     = uid;
    }
};

void * fake_ptr(uintptr_t addr) {
    return reinterpret_cast<void *>(addr);
}

void test_view_offs_in_topology_hash() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_split a, b;
    a.init("node-0", 4, &w_buf, fake_ptr(0x10000), nullptr, nullptr, &c_buf, fake_ptr(0x20000), fake_ptr(0x30000), 1, 0);
    b.init("node-0", 4, &w_buf, fake_ptr(0x10000), nullptr, nullptr, &c_buf, fake_ptr(0x20000), fake_ptr(0x30000), 2, 256);

    const ggml_cuda_graph_sig sig_a = ggml_cuda_graph_make_topology_sig(2, &a.cg);
    const ggml_cuda_graph_sig sig_b = ggml_cuda_graph_make_topology_sig(2, &b.cg);
    require(!(sig_a == sig_b), "view_offs difference must change topology signature");

    // Same view_offs produces identical signature.
    b.input.view_offs = 0;
    const ggml_cuda_graph_sig sig_b2 = ggml_cuda_graph_make_topology_sig(2, &b.cg);
    require(sig_a == sig_b2, "equal view_offs must produce identical topology signature");
}

void test_alternating_multi_shape_rebuilds() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_graph_cache cache;
    cache.begin_phase(2);

    uint64_t next_uid = 1;
    // 50 steps of (2 draft splits + 41 verify splits alternating between shape n=4 and n=2),
    // every single invocation receiving a brand-new cgraph->uid (simulating uncached rebuilds).
    for (int step = 0; step < 50; ++step) {
        for (int d = 0; d < 2; ++d) {
            char name[32];
            std::snprintf(name, sizeof(name), "draft-%d", d);
            mock_split s;
            s.init(name, 1, &w_buf, fake_ptr(0x100000 + (uintptr_t) d * 0x1000),
                   nullptr, nullptr, &c_buf,
                   fake_ptr(0x200000 + (uintptr_t) d * 0x100),
                   fake_ptr(0x210000 + (uintptr_t) d * 0x100),
                   next_uid++);
            const auto res = cache.run_step(&s.cg);
            if (step >= 2) {
                require(res.replayed_directly, "draft split should replay directly after warmup");
            }
        }

        const int64_t verify_tokens = (step % 2 == 0) ? 4 : 2;
        const uintptr_t shape_base = (step % 2 == 0) ? 0x300000 : 0x400000;
        for (int v = 0; v < 41; ++v) {
            char name[32];
            std::snprintf(name, sizeof(name), "verify-%d", v);
            mock_split s;
            s.init(name, verify_tokens, &w_buf, fake_ptr(0x500000 + (uintptr_t) v * 0x1000),
                   nullptr, nullptr, &c_buf,
                   fake_ptr(shape_base + (uintptr_t) v * 0x100),
                   fake_ptr(shape_base + 0x10000 + (uintptr_t) v * 0x100),
                   next_uid++);
            const auto res = cache.run_step(&s.cg);
            // Each verify shape is visited at steps 0,2,4,... (or 1,3,5,...).
            if (step >= 4) {
                require(res.replayed_directly, "verify split should replay directly after warmup");
            }
        }
        cache.assert_invariants();
    }

    require(cache.graphs.size() == 2 + 41 + 41, "alternating rebuilds must stabilize at 84 entries");
    require(cache.keys_by_uid.size() == 84, "keys_by_uid must stay 1-to-1 with live entries");
    require(cache.signature_collisions == 0, "unexpected signature collisions");
    require(cache.instantiates == 84, "each split should instantiate exactly once");
    require(cache.exec_updates == 0, "fresh instantiates must not trigger redundant exec_update");
    require(cache.direct_replays == (50 - 2) * 2 + (25 - 2) * 41 * 2, "unexpected direct replay count");
}

void test_identical_unnamed_layers_and_affinity() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer kv_buf{};
    kv_buf.usage = GGML_BACKEND_BUFFER_USAGE_ANY;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    // Test 30 identical unnamed DeltaNet-like splits sharing the exact same topology hash.
    constexpr int n_layers = 30;
    mock_graph_cache cache;
    cache.begin_phase(2);

    uint64_t next_uid = 100;
    std::vector<uint64_t> assigned_ord(n_layers, 0);

    // Step 1: initial discovery.
    for (int il = 0; il < n_layers; ++il) {
        mock_split s;
        s.init("", 1,
               &w_buf, fake_ptr(0x1000000 + (uintptr_t) il * 0x1000),
               &kv_buf, fake_ptr(0x2000000 + (uintptr_t) il * 0x1000),
               &c_buf, fake_ptr(0x3000000), fake_ptr(0x3001000),
               next_uid++);
        const auto res = cache.run_step(&s.cg);
        assigned_ord[il] = res.key.topology_ordinal;
        require(assigned_ord[il] == (uint64_t) il, "layer should claim sequential ordinal");
    }
    require(cache.ordinals_by_sig.size() == 1, "all 30 unnamed layers must share one signature bucket");
    require(cache.signature_collisions == 0, "30 layers must not collide");

    // Step 2: brand-new uids in reverse order -> every layer must exact-match its own ordinal and instantiate.
    for (int il = n_layers - 1; il >= 0; --il) {
        mock_split s;
        s.init("", 1,
               &w_buf, fake_ptr(0x1000000 + (uintptr_t) il * 0x1000),
               &kv_buf, fake_ptr(0x2000000 + (uintptr_t) il * 0x1000),
               &c_buf, fake_ptr(0x3000000), fake_ptr(0x3001000),
               next_uid++);
        const auto res = cache.run_step(&s.cg);
        require(res.key.topology_ordinal == assigned_ord[il], "reverse-order rebuild must match exact layer slot");
        require(!res.properties_changed, "exact layer match must have properties_changed == false");
        require(res.used_graph, "second identical call should complete warmup and capture");
    }
    require(cache.instantiates == n_layers, "all 30 layers should instantiate");

    // Step 3: uid == 0 must also exact-match its own ordinal and replay directly without collision.
    for (int il = 0; il < n_layers; ++il) {
        mock_split s;
        s.init("", 1,
               &w_buf, fake_ptr(0x1000000 + (uintptr_t) il * 0x1000),
               &kv_buf, fake_ptr(0x2000000 + (uintptr_t) il * 0x1000),
               &c_buf, fake_ptr(0x3000000), fake_ptr(0x3001000),
               0);
        const auto res = cache.run_step(&s.cg);
        require(res.key.topology_ordinal == assigned_ord[il], "uid==0 must exact-match its own layer slot");
        require(res.replayed_directly, "uid==0 exact match must replay directly");
    }
    require(cache.signature_collisions == 0, "uid==0 must not increment signature_collisions");

    // Cross-phase transition: both compute buffer AND KV buffer move, while USAGE_WEIGHTS stays fixed.
    cache.end_phase(2, true);
    cache.begin_phase(2);
    for (int il = n_layers - 1; il >= 0; --il) {
        mock_split s;
        s.init("", 1,
               &w_buf, fake_ptr(0x1000000 + (uintptr_t) il * 0x1000),
               &kv_buf, fake_ptr(0x9200000 + (uintptr_t) il * 0x1000),
               &c_buf, fake_ptr(0x9300000), fake_ptr(0x9301000),
               next_uid++);
        const auto res = cache.run_step(&s.cg);
        require(res.key.topology_ordinal == assigned_ord[il],
                "cross-phase weight affinity must match exact layer slot even when KV & compute move");
        require(res.phase_reentry && res.had_instance && res.properties_changed,
                "cross-phase moved buffers should trigger phase_reentry exec_update");
    }
    require(cache.topology_matched == n_layers, "all 30 layers should count as topology_matched");
    require(cache.exec_updates == n_layers, "all 30 layers should reuse executable via exec_update");
    cache.assert_invariants();

    // Persistent-leaf fallback when weights have USAGE_ANY (no explicit USAGE_WEIGHTS).
    ggml_backend_buffer any_buf{};
    any_buf.usage = GGML_BACKEND_BUFFER_USAGE_ANY;
    mock_graph_cache any_cache;
    any_cache.begin_phase(2);
    for (int il = 0; il < 80; ++il) {
        mock_split s;
        s.init("", 1, &any_buf, fake_ptr(0x4000000 + (uintptr_t) il * 0x1000),
               nullptr, nullptr, &c_buf, fake_ptr(0x5000000), fake_ptr(0x5001000),
               (uint64_t) (il + 1));
        const auto res = any_cache.run_step(&s.cg);
        require(res.key.topology_ordinal == (uint64_t) il, "80 uniform layers must each get a distinct slot");
    }
    any_cache.end_phase(2, true);
    any_cache.begin_phase(2);
    for (int il = 79; il >= 0; --il) {
        mock_split s;
        s.init("", 1, &any_buf, fake_ptr(0x4000000 + (uintptr_t) il * 0x1000),
               nullptr, nullptr, &c_buf, fake_ptr(0x6000000), fake_ptr(0x6001000),
               (uint64_t) (200 + il));
        const auto res = any_cache.run_step(&s.cg);
        require(res.key.topology_ordinal == (uint64_t) il,
                "USAGE_ANY persistent leaf hash must match all 80 layers across phase");
    }
    any_cache.assert_invariants();

    // Ineligible (compatible == false) splits with changing uids reuse a single empty slot.
    mock_graph_cache inelig_cache;
    inelig_cache.begin_phase(2);
    for (int i = 0; i < 20; ++i) {
        mock_split s;
        s.init("inelig", 1, &w_buf, fake_ptr(0x7000000 + (uintptr_t) i * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0x7100000), fake_ptr(0x7200000),
               (uint64_t) (i + 1));
        inelig_cache.run_step(&s.cg, /*compatible=*/false);
    }
    require(inelig_cache.graphs.size() == 1, "ineligible splits must reuse single empty slot");
    inelig_cache.assert_invariants();

    // Overflow past max_ordinal reuses LRU slot and records collision.
    mock_graph_cache small_ord;
    small_ord.max_ordinal = 4;
    small_ord.begin_phase(2);
    for (int i = 0; i < 6; ++i) {
        mock_split s;
        s.init("", 1, &w_buf, fake_ptr(0x8000000 + (uintptr_t) i * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0x8100000), fake_ptr(0x8200000),
               (uint64_t) (i + 1));
        const auto res = small_ord.run_step(&s.cg);
        if (i >= 4) {
            require(res.key.topology_ordinal == (uint64_t) (i - 4), "overflow must reuse LRU ordinal");
        }
    }
    require(small_ord.graphs.size() == 4, "overflow must stay capped at max_ordinal");
    require(small_ord.signature_collisions == 2, "expected 2 signature collisions past max_ordinal");
    require(small_ord.keys_by_uid.find(1) == small_ord.keys_by_uid.end(), "overwritten uid 1 must be erased");
    require(small_ord.keys_by_uid.find(2) == small_ord.keys_by_uid.end(), "overwritten uid 2 must be erased");
    small_ord.assert_invariants();
}

void test_cross_phase_retention_no_premature_sweep() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_graph_cache cache;
    cache.begin_phase(2);

    // Warm up & instantiate 2 draft splits + 41 verify splits in generation 1.
    for (int pass = 0; pass < 2; ++pass) {
        for (int d = 0; d < 2; ++d) {
            char name[32];
            std::snprintf(name, sizeof(name), "draft-%d", d);
            mock_split s;
            s.init(name, 1, &w_buf, fake_ptr(0x10000 + (uintptr_t) d * 0x100),
                   nullptr, nullptr, &c_buf, fake_ptr(0x20000), fake_ptr(0x21000),
                   (uint64_t) (10 + d));
            cache.run_step(&s.cg);
        }
        for (int v = 0; v < 41; ++v) {
            char name[32];
            std::snprintf(name, sizeof(name), "verify-%d", v);
            mock_split s;
            s.init(name, 5, &w_buf, fake_ptr(0x30000 + (uintptr_t) v * 0x100),
                   nullptr, nullptr, &c_buf, fake_ptr(0x40000), fake_ptr(0x41000),
                   (uint64_t) (100 + v));
            cache.run_step(&s.cg);
        }
    }
    require(cache.count_live_instances(2) == 43, "all 43 entries must have live instances");

    cache.end_phase(2, true);
    cache.begin_phase(2);

    // Repeat draft splits 4 times with the SAME cgraph->uid before verify ever runs (MTP scenario).
    for (int step = 0; step < 4; ++step) {
        for (int d = 0; d < 2; ++d) {
            char name[32];
            std::snprintf(name, sizeof(name), "draft-%d", d);
            mock_split s;
            s.init(name, 1, &w_buf, fake_ptr(0x10000 + (uintptr_t) d * 0x100),
                   nullptr, nullptr, &c_buf, fake_ptr(0x20000), fake_ptr(0x21000),
                   (uint64_t) (10 + d));
            const auto res = cache.run_step(&s.cg);
            require(res.replayed_directly, "retained draft split should replay directly");
        }
    }
    require(cache.graphs.size() == 43, "repeated draft uid must NOT wipe retained verify graphs mid-phase");
    require(cache.topology_invalidated == 0, "no mid-phase invalidation expected");

    // Now execute 39 of the 41 verify splits; all 39 must reuse their retained gen-1 instances.
    for (int v = 0; v < 39; ++v) {
        char name[32];
        std::snprintf(name, sizeof(name), "verify-%d", v);
        mock_split s;
        s.init(name, 5, &w_buf, fake_ptr(0x30000 + (uintptr_t) v * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0x40000), fake_ptr(0x41000),
               (uint64_t) (500 + v));
        const auto res = cache.run_step(&s.cg);
        require(res.phase_reentry && res.had_instance && res.replayed_directly,
                "retained verify split must survive draft steps and replay directly");
    }
    require(cache.topology_matched == 2 + 39, "expected 41 cross-phase topology matches");

    // End phase with retain=true: only the 2 unseen verify splits should be retired.
    cache.end_phase(2, true);
    require(cache.topology_invalidated == 2, "end_phase should retire exactly the 2 unseen verify splits");
    require(cache.graphs.size() == 41, "41 seen splits should remain retained");
    cache.assert_invariants();
}

void test_lru_entry_instance_caps_and_oom() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_graph_cache cache;
    cache.max_phase_entries   = 10;
    cache.max_phase_instances = 5;
    cache.max_uid_entries     = 8;

    // Populate 4 decode (phase=2) graphs with live instances and retain them.
    cache.begin_phase(2);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < 4; ++i) {
            char name[32];
            std::snprintf(name, sizeof(name), "dec-%d", i);
            mock_split s;
            s.init(name, 1, &w_buf, fake_ptr(0x1000 + (uintptr_t) i * 0x100),
                   nullptr, nullptr, &c_buf, fake_ptr(0x9000), fake_ptr(0xa000),
                   (uint64_t) (1 + i));
            cache.run_step(&s.cg);
        }
    }
    require(cache.count_entries(2) == 4 && cache.count_live_instances(2) == 4, "4 decode instances expected");
    cache.end_phase(2, true);

    // Enter prefill (phase=1) and create 12 distinct prefill graphs.
    // Total phase entries must stay <= 10, AND all 4 retained decode entries must stay pinned
    // (same-phase prefill LRU entries must be evicted before other-phase decode entries!).
    cache.begin_phase(1);
    for (int i = 0; i < 12; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "pre-%d", i);
        mock_split s;
        s.init(name, 16 + i, &w_buf, fake_ptr(0x2000 + (uintptr_t) i * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0xb000), fake_ptr(0xc000),
               (uint64_t) (100 + i));
        cache.run_step(&s.cg);
        require(cache.graphs.size() <= cache.max_phase_entries, "phase entry cap exceeded");
        require(cache.count_entries(2) == 4, "decode entries must stay pinned during prefill LRU eviction");
        cache.assert_invariants();
    }
    cache.end_phase(1, false);
    require(cache.count_entries(1) == 0 && cache.count_entries(2) == 4, "prefill clear must keep decode");

    // Re-enter decode (phase=2): warm up 8 new decode graphs -> instance cap (5) must evict stale
    // decode instances first, then current-phase LRU decode instances, never exceeding 5 live instances!
    cache.begin_phase(2);
    for (int i = 0; i < 8; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "dec-new-%d", i);
        mock_split s;
        s.init(name, 2 + i, &w_buf, fake_ptr(0x5000 + (uintptr_t) i * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0xd000), fake_ptr(0xe000),
               (uint64_t) (200 + i));
        cache.run_step(&s.cg);
        cache.run_step(&s.cg);
        require(cache.count_live_instances(2) <= cache.max_phase_instances, "phase instance cap exceeded");
        require(cache.graphs.size() <= cache.max_phase_entries, "phase entry cap exceeded");
        cache.assert_invariants();
    }
    require(cache.count_live_instances(2) == 5, "expected exact cap of 5 live instances");
    require(cache.sync_calls > 0, "stream sync must run before destroying live instances");

    // Also add one stale decode entry (simulated by end_phase + begin_phase touching only 1 entry)
    // and verify OOM eviction drops stale entries first, never touching active_key!
    cache.end_phase(2, true);
    cache.begin_phase(2);
    mock_split active;
    active.init("dec-new-7", 9, &w_buf, fake_ptr(0x5700),
                nullptr, nullptr, &c_buf, fake_ptr(0xd000), fake_ptr(0xe000), 999);
    const auto ares = cache.run_step(&active.cg);
    require(ares.had_instance && ares.replayed_directly, "most recent decode entry must still hold instance");

    const uint64_t sync_before = cache.sync_calls;
    const size_t freed_stale = ggml_cuda_graph_evict_idle_instances_oom(
        cache.graphs, cache.keys_by_uid, ares.key, cache.phase, cache.generation,
        /*evict_all=*/false,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(freed_stale == 4, "OOM partial eviction should drop all 4 stale instances first");
    require(cache.sync_calls == sync_before + 1, "OOM batch eviction must sync stream exactly once");
    require(cache.graphs[ares.key]->instance, "OOM eviction must never evict active_key");
    cache.assert_invariants();

    // Repopulate 4 current-phase instances and test half-eviction then evict_all.
    for (int i = 0; i < 4; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "oom-%d", i);
        mock_split s;
        s.init(name, 30 + i, &w_buf, fake_ptr(0x90000 + (uintptr_t) i * 0x100),
               nullptr, nullptr, &c_buf, fake_ptr(0xa0000), fake_ptr(0xb0000),
               (uint64_t) (500 + i));
        cache.run_step(&s.cg);
        cache.run_step(&s.cg);
    }
    require(cache.count_live_instances(2) == 5, "expected 5 current-phase instances");
    const size_t freed_half = ggml_cuda_graph_evict_idle_instances_oom(
        cache.graphs, cache.keys_by_uid, ares.key, cache.phase, cache.generation,
        /*evict_all=*/false,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(freed_half == 2, "OOM partial eviction without stale should free half of 4 idle instances");
    require(cache.graphs[ares.key]->instance, "active_key must remain intact after half eviction");

    const size_t freed_rest = ggml_cuda_graph_evict_idle_instances_oom(
        cache.graphs, cache.keys_by_uid, ares.key, cache.phase, cache.generation,
        /*evict_all=*/true,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(freed_rest == 2, "OOM evict_all should free remaining 2 idle instances");
    require(cache.count_live_instances(2) == 1 && cache.graphs[ares.key]->instance,
            "only active_key instance may remain after evict_all");
    cache.assert_invariants();
}

void test_compat_check_caching() {
    ggml_backend_buffer w_buf{};
    w_buf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer c_buf{};
    c_buf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_graph_cache cache;
    cache.begin_phase(2);

    uint64_t scans = 0;
    auto check_with = [&](mock_graph_entry & entry, const ggml_cgraph * cg, bool result) {
        return ggml_cuda_graph_check_compat_cached(entry, cg, [&](const ggml_cgraph *) {
            ++scans;
            return result;
        });
    };

    mock_split s1;
    s1.init("dec-compat", 1, &w_buf, fake_ptr(0x1000),
            nullptr, nullptr, &c_buf, fake_ptr(0x2000), fake_ptr(0x3000), 101);

    const auto key1 = ggml_cuda_graph_resolve_phase_key(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        cache.phase, cache.generation, &s1.cg, cache.max_ordinal,
        mock_buffer_usage, cache.signature_collisions);
    auto & entry1 = *cache.graphs.emplace(key1, std::make_unique<mock_graph_entry>()).first->second;
    ggml_cuda_graph_sig_insert_ordinal(cache.ordinals_by_sig, key1);

    ggml_cuda_graph_begin_phase_entry(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        key1, entry1, s1.cg.uid, cache.generation,
        cache.max_phase_entries, cache.max_uid_entries,
        cache.phase_seen, cache.topology_new, cache.topology_matched, cache.topology_invalidated,
        [&]() { cache.sync_calls++; });

    // First call scans; repeated call with same uid reuses cached true result.
    require(check_with(entry1, &s1.cg, true), "first compat check should return true");
    require(scans == 1, "first compat check must invoke scanner once");
    require(check_with(entry1, &s1.cg, false), "uid hit must reuse cached compat_result");
    require(scans == 1, "uid hit must skip rescanning graph nodes");

    // Re-entering the same phase entry with a new uid invalidates compat cache.
    s1.cg.uid = 102;
    ggml_cuda_graph_begin_phase_entry(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        key1, entry1, s1.cg.uid, cache.generation,
        cache.max_phase_entries, cache.max_uid_entries,
        cache.phase_seen, cache.topology_new, cache.topology_matched, cache.topology_invalidated,
        [&]() { cache.sync_calls++; });
    require(entry1.compat_uid == 0, "new cgraph uid must reset compat_uid");
    require(!check_with(entry1, &s1.cg, false), "changed uid must re-run compat check");
    require(scans == 2, "changed uid must invoke scanner");
    require(!check_with(entry1, &s1.cg, true), "cached false compat_result must be reused for same uid");
    require(scans == 2, "ineligible uid hit must skip rescanning");

    // Phase re-entry invalidates compat cache even when cgraph->uid is unchanged.
    cache.end_phase(2, /*retain=*/true);
    cache.begin_phase(2);
    const bool reentry = ggml_cuda_graph_begin_phase_entry(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        key1, entry1, s1.cg.uid, cache.generation,
        cache.max_phase_entries, cache.max_uid_entries,
        cache.phase_seen, cache.topology_new, cache.topology_matched, cache.topology_invalidated,
        [&]() { cache.sync_calls++; });
    require(reentry, "expected phase_reentry on retained entry");
    require(entry1.compat_uid == 0, "phase_reentry must reset compat_uid");
    require(check_with(entry1, &s1.cg, true), "phase_reentry must re-run compat check");
    require(scans == 3, "phase_reentry must invoke scanner");

    // uid == 0 must never be cached.
    s1.cg.uid = 0;
    require(check_with(entry1, &s1.cg, true), "uid==0 first check");
    require(!check_with(entry1, &s1.cg, false), "uid==0 second check must not reuse cache");
    require(scans == 5, "uid==0 must always invoke scanner");

    cache.assert_invariants();
}

void test_trim_all_instances_preserves_metadata() {
    mock_graph_cache cache;
    ggml_backend_buffer wbuf {};
    wbuf.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    ggml_backend_buffer cbuf {};
    cbuf.usage = GGML_BACKEND_BUFFER_USAGE_COMPUTE;

    mock_split s1, s2, s3;
    s1.init("dec-trim-1", 1, &wbuf, fake_ptr(0x1000), nullptr, nullptr, &cbuf, fake_ptr(0x2000), fake_ptr(0x3000), 11);
    s2.init("dec-trim-2", 2, &wbuf, fake_ptr(0x4000), nullptr, nullptr, &cbuf, fake_ptr(0x5000), fake_ptr(0x6000), 22);
    s3.init("dec-trim-3", 3, &wbuf, fake_ptr(0x7000), nullptr, nullptr, &cbuf, fake_ptr(0x8000), fake_ptr(0x9000), 33);

    // No instances -> trim is a no-op without calling sync.
    const uint64_t sync0 = cache.sync_calls;
    const size_t none_trimmed = ggml_cuda_graph_trim_all_instances(
        cache.graphs, cache.keys_by_uid,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(none_trimmed == 0 && cache.sync_calls == sync0, "empty trim must not sync or destroy");

    // Populate two phase-2 (retained decode) instances and one phase-0 entry (only 2 with live instances).
    cache.begin_phase(2);
    auto k1 = ggml_cuda_graph_resolve_phase_key(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        2, cache.generation, &s1.cg, cache.max_ordinal, mock_buffer_usage, cache.signature_collisions);
    auto & e1 = *cache.graphs.emplace(k1, std::make_unique<mock_graph_entry>()).first->second;
    ggml_cuda_graph_sig_insert_ordinal(cache.ordinals_by_sig, k1);
    ggml_cuda_graph_begin_phase_entry(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        k1, e1, s1.cg.uid, cache.generation, cache.max_phase_entries, cache.max_uid_entries,
        cache.phase_seen, cache.topology_new, cache.topology_matched, cache.topology_invalidated,
        [&]() { cache.sync_calls++; });
    e1.warmup_complete = true;
    e1.instance = true;

    auto k2 = ggml_cuda_graph_resolve_phase_key(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        2, cache.generation, &s2.cg, cache.max_ordinal, mock_buffer_usage, cache.signature_collisions);
    auto & e2 = *cache.graphs.emplace(k2, std::make_unique<mock_graph_entry>()).first->second;
    ggml_cuda_graph_sig_insert_ordinal(cache.ordinals_by_sig, k2);
    ggml_cuda_graph_begin_phase_entry(
        cache.graphs, cache.ordinals_by_sig, cache.keys_by_uid,
        k2, e2, s2.cg.uid, cache.generation, cache.max_phase_entries, cache.max_uid_entries,
        cache.phase_seen, cache.topology_new, cache.topology_matched, cache.topology_invalidated,
        [&]() { cache.sync_calls++; });
    e2.warmup_complete = true;
    e2.instance = false; // metadata only

    ggml_cuda_graph_key k0 {};
    k0.first_node_ptr = &s3.cg.nodes[0];
    k0.phase = 0;
    auto & e0 = *cache.graphs.emplace(k0, std::make_unique<mock_graph_entry>()).first->second;
    e0.warmup_complete = true;
    e0.instance = true;

    const uint64_t sync_before = cache.sync_calls;
    const size_t trimmed = ggml_cuda_graph_trim_all_instances(
        cache.graphs, cache.keys_by_uid,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(trimmed == 2, "expected 2 live executable instances trimmed");
    require(cache.sync_calls == sync_before + 1, "trim must synchronize once before destroying instances");
    require(cache.graphs.size() == 3, "trim must keep entry metadata intact");
    require(!e1.has_instance() && e1.warmup_complete, "e1 instance cleared with warmup_complete preserved");
    require(!e2.has_instance() && e2.warmup_complete, "e2 metadata untouched");
    require(!e0.has_instance() && e0.warmup_complete, "e0 instance cleared with warmup_complete preserved");
    require(cache.keys_by_uid.find(s1.cg.uid) == cache.keys_by_uid.end(),
            "trimmed entry uid binding cleared");

    // Second trim is now a no-op with zero sync.
    const size_t second = ggml_cuda_graph_trim_all_instances(
        cache.graphs, cache.keys_by_uid,
        [&]() { cache.sync_calls++; },
        [&](mock_graph_entry & e) { e.instance = false; cache.instances_destroyed++; });
    require(second == 0 && cache.sync_calls == sync_before + 1, "repeat trim is a no-op");
    cache.assert_invariants();
}

} // namespace

int main() {
    test_view_offs_in_topology_hash();
    test_alternating_multi_shape_rebuilds();
    test_identical_unnamed_layers_and_affinity();
    test_cross_phase_retention_no_premature_sweep();
    test_lru_entry_instance_caps_and_oom();
    test_compat_check_caching();
    test_trim_all_instances_preserves_metadata();
    std::fprintf(stderr, "test-cuda-graph-cache: ALL PASSED\n");
    return 0;
}
