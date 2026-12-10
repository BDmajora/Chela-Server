// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

static constexpr uint64_t GGML_CUDA_GRAPH_CACHE_MAX_ORDINAL         = 128;
static constexpr size_t   GGML_CUDA_GRAPH_CACHE_MAX_PHASE_ENTRIES   = 512;
static constexpr size_t   GGML_CUDA_GRAPH_CACHE_MAX_PHASE_INSTANCES = 256;
static constexpr size_t   GGML_CUDA_GRAPH_CACHE_MAX_UID_MAP_ENTRIES = 4096;

struct ggml_cuda_graph_key {
    const void * first_node_ptr = nullptr;
    uint64_t topology_hash_lo = 0;
    uint64_t topology_hash_hi = 0;
    uint64_t topology_ordinal = 0;
    int phase = 0;

    bool operator==(const ggml_cuda_graph_key & other) const {
        return first_node_ptr == other.first_node_ptr &&
            topology_hash_lo == other.topology_hash_lo &&
            topology_hash_hi == other.topology_hash_hi &&
            topology_ordinal == other.topology_ordinal &&
            phase == other.phase;
    }

    bool operator!=(const ggml_cuda_graph_key & other) const {
        return !(*this == other);
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & key) const {
        size_t hash = (size_t) key.first_node_ptr;
        hash ^= (size_t) key.topology_hash_lo + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= (size_t) key.topology_hash_hi + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= (size_t) key.topology_ordinal + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= (size_t) key.phase + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        return hash;
    }
};

struct ggml_cuda_graph_sig {
    uint64_t topology_hash_lo = 0;
    uint64_t topology_hash_hi = 0;
    int phase = 0;

    bool operator==(const ggml_cuda_graph_sig & other) const {
        return topology_hash_lo == other.topology_hash_lo &&
            topology_hash_hi == other.topology_hash_hi &&
            phase == other.phase;
    }
};

struct ggml_cuda_graph_sig_hash {
    size_t operator()(const ggml_cuda_graph_sig & sig) const {
        size_t hash = (size_t) sig.topology_hash_lo;
        hash ^= (size_t) sig.topology_hash_hi + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= (size_t) sig.phase + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        return hash;
    }
};

using ggml_cuda_graph_ordinals_map =
    std::unordered_map<ggml_cuda_graph_sig, std::vector<uint64_t>, ggml_cuda_graph_sig_hash>;
using ggml_cuda_graph_uid_map =
    std::unordered_map<uint64_t, ggml_cuda_graph_key>;

struct ggml_cuda_graph_node_properties {
    ggml_tensor node;
    void *   node_src_data_ptrs[GGML_MAX_SRC];
    int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
    size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
};

struct ggml_cuda_graph_ptr_hashes {
    uint64_t all_ptr_hash          = 0;
    uint64_t weight_ptr_hash       = 0;
    uint64_t persistent_ptr_hash   = 0;
    bool     has_explicit_weights  = false;
    bool     has_persistent_leaves = false;
};

inline ggml_cuda_graph_sig ggml_cuda_graph_key_sig(const ggml_cuda_graph_key & key) {
    return { key.topology_hash_lo, key.topology_hash_hi, key.phase };
}

inline ggml_cuda_graph_key ggml_cuda_graph_make_key(const ggml_cuda_graph_sig & sig, uint64_t ordinal) {
    ggml_cuda_graph_key key;
    key.first_node_ptr   = nullptr;
    key.topology_hash_lo = sig.topology_hash_lo;
    key.topology_hash_hi = sig.topology_hash_hi;
    key.topology_ordinal = ordinal;
    key.phase            = sig.phase;
    return key;
}

inline size_t ggml_cuda_graph_name_len(const char * name, size_t max_len) {
    size_t len = 0;
    while (len < max_len && name[len] != '\0') {
        ++len;
    }
    return len;
}

inline void ggml_cuda_graph_hash_bytes(
        uint64_t & hash_lo, uint64_t & hash_hi, const void * data, size_t size) {
    const uint8_t * bytes = (const uint8_t *) data;
    for (size_t i = 0; i < size; ++i) {
        hash_lo ^= bytes[i];
        hash_lo *= 1099511628211ULL;
        hash_hi += bytes[i] + 0x9d;
        hash_hi *= 14029467366897019727ULL;
        hash_hi ^= hash_hi >> 29;
    }
}

inline uint64_t ggml_cuda_graph_mix_u64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline void ggml_cuda_graph_hash_tensor_topology(
        uint64_t & hash_lo, uint64_t & hash_hi, const ggml_tensor * tensor) {
    const bool present = tensor != nullptr;
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, &present, sizeof(present));
    if (!present) {
        return;
    }

    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, &tensor->type, sizeof(tensor->type));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, tensor->ne, sizeof(tensor->ne));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, tensor->nb, sizeof(tensor->nb));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, &tensor->op, sizeof(tensor->op));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, tensor->op_params, sizeof(tensor->op_params));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, &tensor->flags, sizeof(tensor->flags));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, &tensor->view_offs, sizeof(tensor->view_offs));
    const size_t name_size = ggml_cuda_graph_name_len(tensor->name, sizeof(tensor->name));
    ggml_cuda_graph_hash_bytes(hash_lo, hash_hi, tensor->name, name_size + 1);
}

inline ggml_cuda_graph_sig ggml_cuda_graph_make_topology_sig(
        int phase, const ggml_cgraph * cgraph) {
    ggml_cuda_graph_sig sig;
    sig.phase = phase;
    sig.topology_hash_lo = 14695981039346656037ULL;
    sig.topology_hash_hi = 7809847782465536322ULL;

    ggml_cuda_graph_hash_bytes(
        sig.topology_hash_lo, sig.topology_hash_hi, &cgraph->n_nodes, sizeof(cgraph->n_nodes));
    ggml_cuda_graph_hash_bytes(
        sig.topology_hash_lo, sig.topology_hash_hi, &cgraph->n_leafs, sizeof(cgraph->n_leafs));
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        ggml_cuda_graph_hash_tensor_topology(sig.topology_hash_lo, sig.topology_hash_hi, node);
        if (node != nullptr) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                ggml_cuda_graph_hash_tensor_topology(
                    sig.topology_hash_lo, sig.topology_hash_hi, node->src[j]);
            }
        }
    }
    for (int i = 0; i < cgraph->n_leafs; ++i) {
        ggml_cuda_graph_hash_tensor_topology(
            sig.topology_hash_lo, sig.topology_hash_hi, cgraph->leafs[i]);
    }
    return sig;
}

template <typename BufferUsageFn>
inline ggml_cuda_graph_ptr_hashes ggml_cuda_graph_compute_ptr_hashes(
        const ggml_cgraph * cgraph, BufferUsageFn && get_usage) {
    ggml_cuda_graph_ptr_hashes out;
    uint64_t all_h        = 14695981039346656037ULL;
    uint64_t weight_h     = 14695981039346656037ULL;
    uint64_t persistent_h = 14695981039346656037ULL;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        all_h = ggml_cuda_graph_mix_u64(all_h, (uint64_t) (uintptr_t) (node ? node->data : nullptr));
        if (!node) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            all_h = ggml_cuda_graph_mix_u64(all_h, (uint64_t) (uintptr_t) (src ? src->data : nullptr));
            if (!src) {
                continue;
            }
            const ggml_tensor * base = src;
            while (base->view_src != nullptr) {
                base = base->view_src;
            }
            const int usage = base->buffer != nullptr
                ? (int) get_usage(base->buffer)
                : (int) GGML_BACKEND_BUFFER_USAGE_ANY;
            const uint64_t pos_tag = ((uint64_t) (uint32_t) i << 4) | (uint64_t) (uint32_t) j;
            if (usage == (int) GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                out.has_explicit_weights = true;
                weight_h = ggml_cuda_graph_mix_u64(weight_h, pos_tag);
                weight_h = ggml_cuda_graph_mix_u64(weight_h, (uint64_t) (uintptr_t) src->data);
            }
            if (base->op == GGML_OP_NONE &&
                    (base->flags & GGML_TENSOR_FLAG_INPUT) == 0 &&
                    usage != (int) GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                out.has_persistent_leaves = true;
                persistent_h = ggml_cuda_graph_mix_u64(persistent_h, pos_tag);
                persistent_h = ggml_cuda_graph_mix_u64(persistent_h, (uint64_t) (uintptr_t) src->data);
            }
        }
    }

    out.all_ptr_hash        = all_h;
    out.weight_ptr_hash     = weight_h;
    out.persistent_ptr_hash = persistent_h;
    return out;
}

inline void ggml_cuda_graph_fill_node_prop(
        const ggml_tensor * node,
        bool phase_managed,
        ggml_cuda_graph_node_properties & prop) {
    std::memset(&prop, 0, sizeof(prop));
    std::memcpy(&prop.node, node, sizeof(ggml_tensor));

    if (phase_managed) {
        // Scheduler reconstruction changes metadata object addresses.
        // Captured kernels observe the resolved data addresses retained
        // below, not these ownership pointers.
        prop.node.buffer = nullptr;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            prop.node.src[j] = nullptr;
        }
        prop.node.view_src = nullptr;
        prop.node.extra = nullptr;
        std::memset(prop.node.padding, 0, sizeof(prop.node.padding));
    }

    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (node->src[j]) {
            prop.node_src_data_ptrs[j] = node->src[j]->data;
            std::memcpy(prop.node_src_ne[j], node->src[j]->ne, sizeof(prop.node_src_ne[j]));
            std::memcpy(prop.node_src_nb[j], node->src[j]->nb, sizeof(prop.node_src_nb[j]));
        }
    }
}

inline bool ggml_cuda_graph_node_props_match(
        const ggml_cgraph * cgraph,
        const std::vector<ggml_cuda_graph_node_properties> & stored,
        bool phase_managed) {
    if ((int) stored.size() != cgraph->n_nodes) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || stored[(size_t) i].node.data != node->data) {
            return false;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const void * src_data = node->src[j] ? node->src[j]->data : nullptr;
            if (stored[(size_t) i].node_src_data_ptrs[j] != src_data) {
                return false;
            }
        }
        ggml_cuda_graph_node_properties prop;
        ggml_cuda_graph_fill_node_prop(node, phase_managed, prop);
        if (std::memcmp(&stored[(size_t) i], &prop, sizeof(prop)) != 0) {
            return false;
        }
    }
    return true;
}

template <typename Entry, typename CheckFn>
inline bool ggml_cuda_graph_check_compat_cached(
        Entry & entry,
        const ggml_cgraph * cgraph,
        CheckFn && check_fn) {
    if (cgraph->uid != 0 && entry.compat_uid == cgraph->uid) {
        return entry.compat_result;
    }
    const bool ok = check_fn(cgraph);
    entry.compat_uid    = cgraph->uid;
    entry.compat_result = ok;
    return ok;
}

template <typename Entry, typename BufferUsageFn>
inline bool ggml_cuda_graph_update_entry_props(
        Entry & entry,
        const ggml_cgraph * cgraph,
        bool phase_managed,
        BufferUsageFn && get_usage) {
    bool res = false;

    if (cgraph->uid != 0 && cgraph->uid == entry.uid) {
        return false;
    }

    entry.uid = cgraph->uid;

    const size_t n_nodes = cgraph->n_nodes > 0 ? (size_t) cgraph->n_nodes : 0;
    if (entry.node_props.size() != n_nodes) {
        res = true;
        entry.node_props.resize(n_nodes);
    }

    for (size_t i = 0; i < n_nodes; ++i) {
        ggml_cuda_graph_node_properties prop;
        ggml_cuda_graph_fill_node_prop(cgraph->nodes[i], phase_managed, prop);

        if (res || std::memcmp(&entry.node_props[i], &prop, sizeof(prop)) != 0) {
            entry.node_props[i] = prop;
            res = true;
        }
    }

    if (phase_managed && (res || !entry.ptr_hashes_valid)) {
        entry.ptr_hashes = ggml_cuda_graph_compute_ptr_hashes(cgraph, get_usage);
        entry.ptr_hashes_valid = true;
    }

    return res;
}

inline void ggml_cuda_graph_sig_insert_ordinal(
        ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        const ggml_cuda_graph_key & key) {
    if (key.phase == 0) {
        return;
    }
    auto & bucket = ordinals_by_sig[ggml_cuda_graph_key_sig(key)];
    auto pos = std::lower_bound(bucket.begin(), bucket.end(), key.topology_ordinal);
    if (pos == bucket.end() || *pos != key.topology_ordinal) {
        bucket.insert(pos, key.topology_ordinal);
    }
}

inline void ggml_cuda_graph_sig_remove_ordinal(
        ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        const ggml_cuda_graph_key & key) {
    if (key.phase == 0) {
        return;
    }
    auto bit = ordinals_by_sig.find(ggml_cuda_graph_key_sig(key));
    if (bit == ordinals_by_sig.end()) {
        return;
    }
    auto & bucket = bit->second;
    auto pos = std::lower_bound(bucket.begin(), bucket.end(), key.topology_ordinal);
    if (pos != bucket.end() && *pos == key.topology_ordinal) {
        bucket.erase(pos);
    }
    if (bucket.empty()) {
        ordinals_by_sig.erase(bit);
    }
}

inline void ggml_cuda_graph_uid_erase_for_key(
        ggml_cuda_graph_uid_map & keys_by_uid,
        uint64_t uid,
        const ggml_cuda_graph_key & key) {
    if (uid == 0) {
        return;
    }
    auto it = keys_by_uid.find(uid);
    if (it != keys_by_uid.end() && it->second == key) {
        keys_by_uid.erase(it);
    }
}

inline void ggml_cuda_graph_uid_bind(
        ggml_cuda_graph_uid_map & keys_by_uid,
        uint64_t uid,
        const ggml_cuda_graph_key & key,
        size_t max_entries) {
    if (uid == 0 || max_entries == 0) {
        return;
    }
    auto it = keys_by_uid.find(uid);
    if (it != keys_by_uid.end()) {
        it->second = key;
        return;
    }
    if (keys_by_uid.size() >= max_entries) {
        keys_by_uid.clear();
    }
    keys_by_uid.emplace(uid, key);
}

template <typename GraphMap>
inline typename GraphMap::iterator ggml_cuda_graph_erase_entry(
        GraphMap & graphs,
        ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        ggml_cuda_graph_uid_map & keys_by_uid,
        typename GraphMap::iterator it) {
    ggml_cuda_graph_uid_erase_for_key(keys_by_uid, it->second->last_cgraph_uid, it->first);
    ggml_cuda_graph_sig_remove_ordinal(ordinals_by_sig, it->first);
    return graphs.erase(it);
}

// Resolve a phase-managed topology key with bounded per-signature slot probing:
//   0. Fast-path O(1) hit in keys_by_uid when the entry is still present and owned by uid.
//   1. Exact match on stored node_props (including all node and src data pointers).
//   2. Best stale cross-phase entry (preferring matching weight pointers, then persistent leaves,
//      then entries holding a live executable instance for cudaGraphExecUpdate).
//   3. Empty current-phase slot (prevents ineligible/disabled graphs from filling all ordinals).
//   4. Smallest unused ordinal in [0, max_ordinal).
//   5. LRU current-phase slot sharing the signature (records a signature collision).
template <typename GraphMap, typename BufferUsageFn>
inline ggml_cuda_graph_key ggml_cuda_graph_resolve_phase_key(
        const GraphMap & graphs,
        const ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        ggml_cuda_graph_uid_map & keys_by_uid,
        int phase,
        uint64_t generation,
        const ggml_cgraph * cgraph,
        uint64_t max_ordinal,
        BufferUsageFn && get_usage,
        uint64_t & signature_collisions) {
    if (cgraph->uid != 0) {
        auto cached = keys_by_uid.find(cgraph->uid);
        if (cached != keys_by_uid.end()) {
            auto git = graphs.find(cached->second);
            if (git != graphs.end() &&
                    git->first.phase == phase &&
                    git->second->last_cgraph_uid == cgraph->uid) {
                return cached->second;
            }
            keys_by_uid.erase(cached);
        }
    }

    const ggml_cuda_graph_sig sig = ggml_cuda_graph_make_topology_sig(phase, cgraph);
    const ggml_cuda_graph_ptr_hashes ptr_hashes =
        ggml_cuda_graph_compute_ptr_hashes(cgraph, get_usage);

    uint64_t next_free       = 0;
    int      best_stale_rank = 0;
    bool     best_stale_inst = false;
    uint64_t best_stale_ord  = 0;
    bool     has_empty       = false;
    uint64_t empty_ord       = 0;
    bool     has_lru         = false;
    uint64_t lru_seq         = 0;
    uint64_t lru_ord         = 0;

    auto bit = ordinals_by_sig.find(sig);
    if (bit != ordinals_by_sig.end()) {
        for (uint64_t ord : bit->second) {
            if (ord == next_free) {
                ++next_free;
            }
            const ggml_cuda_graph_key cand_key = ggml_cuda_graph_make_key(sig, ord);
            auto git = graphs.find(cand_key);
            if (git == graphs.end() || !git->second) {
                continue;
            }
            const auto & entry = *git->second;

            if (!entry.node_props.empty() &&
                    entry.ptr_hashes_valid &&
                    entry.ptr_hashes.all_ptr_hash == ptr_hashes.all_ptr_hash &&
                    ggml_cuda_graph_node_props_match(cgraph, entry.node_props, /*phase_managed=*/true)) {
                return cand_key;
            }

            if (entry.last_phase_generation != generation) {
                const bool inst = entry.has_instance();
                int rank = inst ? 2 : 1;
                if (entry.ptr_hashes_valid &&
                        ptr_hashes.has_explicit_weights &&
                        entry.ptr_hashes.has_explicit_weights &&
                        entry.ptr_hashes.weight_ptr_hash == ptr_hashes.weight_ptr_hash) {
                    rank = 4;
                } else if (entry.ptr_hashes_valid &&
                        ptr_hashes.has_persistent_leaves &&
                        entry.ptr_hashes.has_persistent_leaves &&
                        entry.ptr_hashes.persistent_ptr_hash == ptr_hashes.persistent_ptr_hash) {
                    rank = 3;
                }
                if (rank > best_stale_rank || (rank == best_stale_rank && inst && !best_stale_inst)) {
                    best_stale_rank = rank;
                    best_stale_inst = inst;
                    best_stale_ord  = ord;
                }
                continue;
            }

            if (!has_empty && entry.node_props.empty() && !entry.has_instance()) {
                has_empty = true;
                empty_ord = ord;
            }

            if (!has_lru || entry.use_seq < lru_seq) {
                has_lru = true;
                lru_seq = entry.use_seq;
                lru_ord = ord;
            }
        }
    }

    if (best_stale_rank > 0) {
        return ggml_cuda_graph_make_key(sig, best_stale_ord);
    }
    if (has_empty) {
        return ggml_cuda_graph_make_key(sig, empty_ord);
    }
    if (next_free < max_ordinal) {
        return ggml_cuda_graph_make_key(sig, next_free);
    }
    if (has_lru) {
        signature_collisions++;
        return ggml_cuda_graph_make_key(sig, lru_ord);
    }
    return ggml_cuda_graph_make_key(sig, 0);
}

struct ggml_cuda_graph_victim {
    int                 prio;
    uint64_t            use_seq;
    bool                has_instance;
    ggml_cuda_graph_key key;
};

inline bool ggml_cuda_graph_victim_less(
        const ggml_cuda_graph_victim & a, const ggml_cuda_graph_victim & b) {
    if (a.prio != b.prio) {
        return a.prio < b.prio;
    }
    return a.use_seq < b.use_seq;
}

template <typename GraphMap, typename BeforeDestroyFn>
inline size_t ggml_cuda_graph_evict_phase_entries(
        GraphMap & graphs,
        ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        ggml_cuda_graph_uid_map & keys_by_uid,
        const ggml_cuda_graph_key & active_key,
        uint64_t generation,
        size_t max_phase_entries,
        BeforeDestroyFn && before_destroy_instance,
        uint64_t & topology_invalidated) {
    if (graphs.size() <= max_phase_entries) {
        return 0;
    }

    size_t phase_count = 0;
    for (const auto & item : graphs) {
        if (item.first.phase != 0) {
            ++phase_count;
        }
    }
    if (phase_count <= max_phase_entries) {
        return 0;
    }

    std::vector<ggml_cuda_graph_victim> candidates;
    candidates.reserve(phase_count);
    for (const auto & item : graphs) {
        if (item.first.phase == 0 || item.first == active_key || !item.second) {
            continue;
        }
        int prio = 2; // other-phase entries stay pinned unless no same-phase victim remains
        if (item.first.phase == active_key.phase) {
            prio = (item.second->last_phase_generation != generation) ? 0 : 1;
        }
        candidates.push_back({ prio, item.second->use_seq, item.second->has_instance(), item.first });
    }

    const size_t need = phase_count - max_phase_entries;
    const size_t to_evict = need < candidates.size() ? need : candidates.size();
    if (to_evict == 0) {
        return 0;
    }

    std::sort(candidates.begin(), candidates.end(), ggml_cuda_graph_victim_less);

    bool needs_sync = false;
    for (size_t i = 0; i < to_evict; ++i) {
        if (candidates[i].has_instance) {
            needs_sync = true;
            break;
        }
    }
    if (needs_sync) {
        before_destroy_instance();
    }

    size_t evicted = 0;
    for (size_t i = 0; i < to_evict; ++i) {
        auto it = graphs.find(candidates[i].key);
        if (it == graphs.end()) {
            continue;
        }
        if (candidates[i].prio == 0) {
            topology_invalidated++;
        }
        ggml_cuda_graph_erase_entry(graphs, ordinals_by_sig, keys_by_uid, it);
        ++evicted;
    }
    return evicted;
}

// Bound live phase-managed executable instances before instantiating one for active_key.
// Keeps the entry metadata alive (so warmup_complete can trigger an immediate recapture if hit
// again) while clearing its uid mapping and destroying the executable handle.
template <typename GraphMap, typename BeforeDestroyFn, typename DestroyInstanceFn>
inline size_t ggml_cuda_graph_evict_phase_instances(
        GraphMap & graphs,
        ggml_cuda_graph_uid_map & keys_by_uid,
        const ggml_cuda_graph_key & active_key,
        uint64_t generation,
        size_t max_phase_instances,
        BeforeDestroyFn && before_destroy_instance,
        DestroyInstanceFn && destroy_instance) {
    const size_t target_other = max_phase_instances > 0 ? max_phase_instances - 1 : 0;
    if (graphs.size() <= target_other) {
        return 0;
    }

    std::vector<ggml_cuda_graph_victim> candidates;
    for (const auto & item : graphs) {
        if (item.first.phase == 0 || item.first == active_key || !item.second || !item.second->has_instance()) {
            continue;
        }
        int prio = 2; // preserve other-phase retained instances (e.g. decode during prefill)
        if (item.first.phase == active_key.phase) {
            prio = (item.second->last_phase_generation != generation) ? 0 : 1;
        }
        candidates.push_back({ prio, item.second->use_seq, true, item.first });
    }

    if (candidates.size() <= target_other) {
        return 0;
    }

    const size_t to_evict = candidates.size() - target_other;
    std::sort(candidates.begin(), candidates.end(), ggml_cuda_graph_victim_less);

    before_destroy_instance();

    size_t evicted = 0;
    for (size_t i = 0; i < to_evict; ++i) {
        auto it = graphs.find(candidates[i].key);
        if (it == graphs.end() || !it->second || !it->second->has_instance()) {
            continue;
        }
        ggml_cuda_graph_uid_erase_for_key(keys_by_uid, it->second->last_cgraph_uid, it->first);
        destroy_instance(*it->second);
        ++evicted;
    }
    return evicted;
}

template <typename GraphMap, typename BeforeDestroyFn, typename DestroyInstanceFn>
inline size_t ggml_cuda_graph_evict_idle_instances_oom(
        GraphMap & graphs,
        ggml_cuda_graph_uid_map & keys_by_uid,
        const ggml_cuda_graph_key & active_key,
        int active_phase,
        uint64_t generation,
        bool evict_all,
        BeforeDestroyFn && before_destroy_instance,
        DestroyInstanceFn && destroy_instance) {
    std::vector<ggml_cuda_graph_victim> candidates;
    size_t stale_count = 0;
    for (const auto & item : graphs) {
        if (item.first == active_key || !item.second || !item.second->has_instance()) {
            continue;
        }
        int prio = 3;
        if (active_phase != 0 && item.first.phase == active_phase &&
                item.second->last_phase_generation != generation) {
            prio = 0;
            ++stale_count;
        } else if (item.first.phase == 0) {
            prio = 1;
        } else if (active_phase != 0 && item.first.phase == active_phase) {
            prio = 2;
        }
        candidates.push_back({ prio, item.second->use_seq, true, item.first });
    }

    if (candidates.empty()) {
        return 0;
    }

    std::sort(candidates.begin(), candidates.end(), ggml_cuda_graph_victim_less);

    size_t to_evict = candidates.size();
    if (!evict_all) {
        to_evict = stale_count > 0 ? stale_count : (candidates.size() + 1) / 2;
    }

    before_destroy_instance();

    size_t evicted = 0;
    for (size_t i = 0; i < to_evict; ++i) {
        auto it = graphs.find(candidates[i].key);
        if (it == graphs.end() || !it->second || !it->second->has_instance()) {
            continue;
        }
        ggml_cuda_graph_uid_erase_for_key(keys_by_uid, it->second->last_cgraph_uid, it->first);
        destroy_instance(*it->second);
        ++evicted;
    }
    return evicted;
}

// Destroy all idle retained executable instances while preserving entry metadata
// (including warmup_complete) so the next matching execution recaptures cleanly
// without waiting for an extra eager step.
template <typename GraphMap, typename BeforeDestroyFn, typename DestroyInstanceFn>
inline size_t ggml_cuda_graph_trim_all_instances(
        GraphMap & graphs,
        ggml_cuda_graph_uid_map & keys_by_uid,
        BeforeDestroyFn && before_destroy_instance,
        DestroyInstanceFn && destroy_instance) {
    bool any = false;
    for (const auto & item : graphs) {
        if (item.second && item.second->has_instance()) {
            any = true;
            break;
        }
    }
    if (!any) {
        return 0;
    }

    before_destroy_instance();

    size_t evicted = 0;
    for (auto & item : graphs) {
        if (!item.second || !item.second->has_instance()) {
            continue;
        }
        ggml_cuda_graph_uid_erase_for_key(keys_by_uid, item.second->last_cgraph_uid, item.first);
        destroy_instance(*item.second);
        ++evicted;
    }
    return evicted;
}

template <typename GraphMap, typename Entry, typename BeforeDestroyFn>
inline bool ggml_cuda_graph_begin_phase_entry(
        GraphMap & graphs,
        ggml_cuda_graph_ordinals_map & ordinals_by_sig,
        ggml_cuda_graph_uid_map & keys_by_uid,
        const ggml_cuda_graph_key & key,
        Entry & entry,
        uint64_t cgraph_uid,
        uint64_t generation,
        size_t max_phase_entries,
        size_t max_uid_entries,
        bool & phase_seen,
        uint64_t & topology_new,
        uint64_t & topology_matched,
        uint64_t & topology_invalidated,
        BeforeDestroyFn && before_destroy_instance) {
    bool phase_reentry = false;
    phase_seen = true;

    if (entry.last_phase_generation == 0) {
        topology_new++;
    } else if (entry.last_phase_generation != generation) {
        topology_matched++;
        phase_reentry = true;
    }

    if (phase_reentry) {
        entry.uid = 0;
        entry.compat_uid = 0;
    }
    if (entry.last_cgraph_uid != cgraph_uid) {
        ggml_cuda_graph_uid_erase_for_key(keys_by_uid, entry.last_cgraph_uid, key);
        entry.uid = 0;
        entry.compat_uid = 0;
    }
    entry.last_phase_generation = generation;
    entry.last_cgraph_uid = cgraph_uid;
    if (cgraph_uid != 0) {
        ggml_cuda_graph_uid_bind(keys_by_uid, cgraph_uid, key, max_uid_entries);
    }

    ggml_cuda_graph_evict_phase_entries(
        graphs, ordinals_by_sig, keys_by_uid, key, generation,
        max_phase_entries, before_destroy_instance, topology_invalidated);

    return phase_reentry;
}
