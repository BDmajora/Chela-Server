#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <unordered_map>

static bool llama_kv_type_is_turbo(ggml_type type) {
    return type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0;
}

static uint32_t llama_kv_turbo_padded_head(uint32_t head_dim) {
    return (head_dim + 127u) / 128u * 128u;
}

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

struct pending_kv_prefetch {
    std::shared_ptr<ssd::kv_backing> backing;
    uint64_t inner_token = 0;
};

std::mutex g_spill_registry_mutex;
std::unordered_map<const llama_kv_spill_budget *, std::vector<llama_kv_cache *>> g_spill_registry;
std::atomic<uint64_t> g_next_kv_prefetch_token{1};
std::unordered_map<uint64_t, pending_kv_prefetch> g_pending_kv_prefetches;

void register_spill_cache(const llama_kv_spill_budget * budget, llama_kv_cache * cache) noexcept {
    if (!budget || !cache) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
    auto & vec = g_spill_registry[budget];
    if (std::find(vec.begin(), vec.end(), cache) == vec.end()) {
        vec.push_back(cache);
    }
}

void unregister_spill_cache(const llama_kv_spill_budget * budget, llama_kv_cache * cache) noexcept {
    if (!budget || !cache) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
    auto it = g_spill_registry.find(budget);
    if (it == g_spill_registry.end()) {
        return;
    }
    auto & vec = it->second;
    vec.erase(std::remove(vec.begin(), vec.end(), cache), vec.end());
    if (vec.empty()) {
        g_spill_registry.erase(it);
    }
}

size_t gcd_size(size_t a, size_t b) noexcept {
    while (b != 0) {
        const size_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Compute a chunk row count targeting `target_bytes` whose byte span is a multiple of `align`
// whenever possible, so chunked GPU <-> SSD transfers hit the zero-RMW O_DIRECT fast path.
uint32_t aligned_chunk_rows(uint32_t total_rows, size_t row_bytes, size_t align, size_t target_bytes) noexcept {
    if (total_rows == 0 || row_bytes == 0) {
        return 0;
    }
    const size_t max_rows = std::max<size_t>(1, target_bytes / row_bytes);
    if (align > 1) {
        const size_t step = align / gcd_size(row_bytes, align);
        if (step <= max_rows) {
            const size_t aligned = (max_rows / step) * step;
            return uint32_t(std::min<size_t>(total_rows, aligned));
        }
    }
    return uint32_t(std::min<size_t>(total_rows, max_rows));
}

struct aligned_host_buf {
    void * ptr = nullptr;
    size_t cap = 0;

    aligned_host_buf() = default;
    aligned_host_buf(const aligned_host_buf &) = delete;
    aligned_host_buf & operator=(const aligned_host_buf &) = delete;
    ~aligned_host_buf() { reset(); }

    void reset() noexcept {
        if (!ptr) {
            return;
        }
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }

    bool allocate(size_t bytes, size_t align) noexcept {
        reset();
        if (bytes == 0) {
            return true;
        }
        const size_t a = std::max<size_t>(align, 4096);
        const size_t padded = (bytes + a - 1) & ~(a - 1);
#ifdef _WIN32
        ptr = _aligned_malloc(padded, a);
        if (!ptr) {
            return false;
        }
#else
        if (posix_memalign(&ptr, a, padded) != 0 || !ptr) {
            ptr = nullptr;
            return false;
        }
#endif
        cap = padded;
        return true;
    }
};

} // namespace

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

// In-place orthonormal Sylvester Walsh-Hadamard transform of length n (power of 2).
// Produces the exact same transformation as ggml_gen_hadamard(n) * x in O(n log n) time.
static void fwht_orthonormal(float * x, int64_t n) {
    assert(n > 0 && ggml_is_power_of_2(int(n)));

    for (int64_t len = 1; len < n; len <<= 1) {
        const int64_t step = len << 1;
        for (int64_t i = 0; i < n; i += step) {
            for (int64_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }

    const float scale = 1.0f / std::sqrt(float(n));
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

// Converts n_rows contiguous F16 rows of width n_embd -> orthonormal Hadamard (block size nrot) -> Q8_0.
static void convert_f16_to_hadamard_q8(
        const ggml_fp16_t * src, void * dst, int64_t n_rows, int64_t n_embd, int64_t nrot) {
    if (n_rows <= 0 || n_embd <= 0) {
        return;
    }
    GGML_ASSERT(nrot > 0 && ggml_is_power_of_2(int(nrot)) && n_embd % nrot == 0);
    GGML_ASSERT(n_embd % ggml_blck_size(GGML_TYPE_Q8_0) == 0);

    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t dst_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n_embd);

    auto worker = [&](int64_t r0, int64_t r1) {
        std::vector<float> row_f32(static_cast<size_t>(n_embd));
        for (int64_t r = r0; r < r1; ++r) {
            ggml_fp16_to_fp32_row(src + size_t(r) * size_t(n_embd), row_f32.data(), n_embd);
            for (int64_t off = 0; off < n_embd; off += nrot) {
                fwht_orthonormal(row_f32.data() + off, nrot);
            }
            ggml_quantize_chunk(GGML_TYPE_Q8_0, row_f32.data(),
                    static_cast<char *>(dst) + size_t(r) * dst_row_bytes, 0, 1, n_embd, nullptr);
        }
    };

    const unsigned int hw = std::thread::hardware_concurrency();
    const size_t n_threads = (n_rows * n_embd >= 65536 && hw > 1)
        ? std::min<size_t>(std::min<size_t>(size_t(hw), size_t(8)), size_t(n_rows))
        : size_t(1);
    if (n_threads <= 1) {
        worker(0, n_rows);
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1);
    for (size_t t = 1; t < n_threads; ++t) {
        const int64_t r0 = (n_rows * int64_t(t)) / int64_t(n_threads);
        const int64_t r1 = (n_rows * int64_t(t + 1)) / int64_t(n_threads);
        threads.emplace_back(worker, r0, r1);
    }
    worker(0, n_rows / int64_t(n_threads));
    for (auto & th : threads) {
        th.join();
    }
}

// Converts n_rows contiguous Hadamard-rotated Q8_0 rows of width n_embd -> inverse Hadamard -> F16.
static void convert_hadamard_q8_to_f16(
        const void * src, ggml_fp16_t * dst, int64_t n_rows, int64_t n_embd, int64_t nrot) {
    if (n_rows <= 0 || n_embd <= 0) {
        return;
    }
    GGML_ASSERT(nrot > 0 && ggml_is_power_of_2(int(nrot)) && n_embd % nrot == 0);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    GGML_ASSERT(traits && traits->to_float);
    const size_t src_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n_embd);

    auto worker = [&](int64_t r0, int64_t r1) {
        std::vector<float> row_f32(static_cast<size_t>(n_embd));
        for (int64_t r = r0; r < r1; ++r) {
            traits->to_float(static_cast<const char *>(src) + size_t(r) * src_row_bytes, row_f32.data(), n_embd);
            for (int64_t off = 0; off < n_embd; off += nrot) {
                fwht_orthonormal(row_f32.data() + off, nrot);
            }
            ggml_fp32_to_fp16_row(row_f32.data(), dst + size_t(r) * size_t(n_embd), n_embd);
        }
    };

    const unsigned int hw = std::thread::hardware_concurrency();
    const size_t n_threads = (n_rows * n_embd >= 65536 && hw > 1)
        ? std::min<size_t>(std::min<size_t>(size_t(hw), size_t(8)), size_t(n_rows))
        : size_t(1);
    if (n_threads <= 1) {
        worker(0, n_rows);
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1);
    for (size_t t = 1; t < n_threads; ++t) {
        const int64_t r0 = (n_rows * int64_t(t)) / int64_t(n_threads);
        const int64_t r1 = (n_rows * int64_t(t + 1)) / int64_t(n_threads);
        threads.emplace_back(worker, r0, r1);
    }
    worker(0, n_rows / int64_t(n_threads));
    for (auto & th : threads) {
        th.join();
    }
}

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat   (ctx, rot, res);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// A device's buffer type whose buffers map memory for a prefix of their addresses and grow it in place (CUDA with
// VMM), or null.
ggml_backend_buffer_type_t llama_kv_growable_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * growable = reg ? (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_growable") : nullptr;
    return growable ? growable(dev) : nullptr;
}

static ggml_backend_reg_t llama_kv_buffer_reg(ggml_backend_buffer_t buf) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    return dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
}

// a growable buffer maps memory for its first `bytes`, or no more than those; false when the device has no room
static bool llama_kv_set_committed(ggml_backend_buffer_t buf, size_t bytes) {
    ggml_backend_reg_t reg = llama_kv_buffer_reg(buf);
    auto * set = reg ? (bool (*)(ggml_backend_buffer_t, size_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_set_committed") : nullptr;
    GGML_ASSERT(set && "a growable buffer's device sets what it maps");
    return set(buf, bytes);
}

// the memory a growable buffer maps
static size_t llama_kv_committed(ggml_backend_buffer_t buf) {
    ggml_backend_reg_t reg = llama_kv_buffer_reg(buf);
    auto * get = reg ? (size_t (*)(ggml_backend_buffer_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_get_committed") : nullptr;
    return get ? get(buf) : ggml_backend_buffer_get_size(buf);
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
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
              const char * name_tag,
                 uint32_t   n_grow,
       ggml_backend_dev_t   dev_override) :
    llama_kv_cache(model, model.hparams, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max, n_pad,
            n_swa, swa_type, filter, reuse, name_tag, n_grow, dev_override) {
}

llama_kv_cache::llama_kv_cache(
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
              const char * name_tag,
                 uint32_t   n_grow,
       ggml_backend_dev_t   dev_override,
                 uint32_t   cell_ratio) :
    model(model), hparams(hparams), orig_type_k(type_k), orig_type_v(type_v), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_pad(n_pad), n_swa(n_swa), swa_type(swa_type),
    size_max(kv_size), cell_ratio(std::max<uint32_t>(1u, cell_ratio)) {

    GGML_ASSERT(kv_size % n_pad == 0);

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    // The cells are allocated n_grow at a time as they are used, in place (grow_cells): each tensor holds every cell,
    // and its buffer holds memory for a prefix of them, which grows at its end. That takes one stream (a stream of a
    // tensor of several would not be a prefix), V not transposed (a transposed V's cells are not either), and a device
    // whose buffers can do it for every layer (ggml_backend_dev_buffer_type_growable); without, the cache allocates
    // every cell at once. A model that only sizes its memory (no_alloc) gets all of them, the size of the full cache.
    bool grows = n_grow > 0 && kv_size > n_grow && n_grow % n_pad == 0 &&
        n_stream == 1 && (!v_trans || hparams.is_mla());

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // each layer's buffer type for a cache that grows (null where its device has none)
    std::vector<ggml_backend_buffer_type_t> growable;

    // the MTP head's block (n_layer_all) has an attention cache like the model's layers
    for (uint32_t il = 0; il < hparams.n_layer_all(); il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (n_embd_head_v_all == 0) {
            n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
        } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
            n_embd_head_v_all = -1;
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();
        const uint32_t n_head_kv = hparams.n_head_kv(il);
        const uint32_t head_k = hparams.n_embd_head_k(il);
        const uint32_t head_v = hparams.n_embd_head_v(il);
        // a TurboQuant cache pads each head to a multiple of 128
        const uint32_t n_embd_k_gqa_eff = llama_kv_type_is_turbo(type_k) ?
            n_head_kv * llama_kv_turbo_padded_head(head_k) : n_embd_k_gqa;
        const uint32_t n_embd_v_gqa_eff = llama_kv_type_is_turbo(type_v) && !is_mla ?
            n_head_kv * llama_kv_turbo_padded_head(head_v) : n_embd_v_gqa;

        if (v_trans && llama_kv_type_is_turbo(type_v) && hparams.is_n_embd_v_gqa_variable()) {
            throw std::runtime_error("TurboQuant V cache requires a fixed V head dimension");
        }

        auto * dev = dev_override ? dev_override :
            (offload ? model.dev_layer(il) : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));

        ggml_backend_buffer_type_t buft = (dev_override || offload) ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, (dev_override || offload) ? ggml_backend_dev_name(dev) : "CPU");

        kv_layer layer = {};
        layer.il = il;

        layer.k_store.buft = buft;
        layer.k_store.type = type_k;
        layer.k_store.ne0  = n_embd_k_gqa_eff;
        layer.k_store.name = format("cache_%sk_l%d", name_tag, il);

        if (!is_mla) {
            layer.v_store.buft = buft;
            layer.v_store.type = type_v;
            layer.v_store.ne0  = n_embd_v_gqa_eff;
            layer.v_store.name = format("cache_%sv_l%d", name_tag, il);
        }

        growable.push_back(grows ? llama_kv_growable_buft(dev) : nullptr);
        grows = grows && growable.back();
        layer_rot_buft.push_back(buft);

        map_layer_ids[il] = layers.size();

        layers.push_back(std::move(layer));
    }

    // a cache no larger than one step has nothing to grow
    can_grow = grows || (n_grow > 0 && kv_size <= n_grow);
    grows = grows && !hparams.sizes_only();
    this->n_grow = grows ? n_grow : 0;
    const uint32_t n_cells = grows ? n_grow : kv_size;

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(n_cells);
    }

    for (size_t i = 0; i < layers.size(); ++i) {
        kv_layer & layer = layers[i];
        for (kv_store * store : { &layer.k_store, &layer.v_store }) {
            if (store->name.empty()) {
                continue; // a layer without V
            }
            if (grows) {
                store->buft = growable[i];
            }
            if (!alloc_tensor(*store) || (grows && !commit_cells(*store, 0, n_cells))) {
                throw std::runtime_error("failed to allocate buffer for kv cache");
            }
            if (!grows && !hparams.sizes_only()) {
                // zeroed, which avoids NaNs in the cells graphs read before they are written
                ggml_backend_buffer_clear(store->buf.get(), 0);
            }
        }
        layer.k        = layer.k_store.t;
        layer.k_stream = layer.k_store.streams;
        layer.v        = layer.v_store.t;
        layer.v_stream = layer.v_store.t ? layer.v_store.streams : std::vector<ggml_tensor *>(n_stream, nullptr);
        layer.tier         = kv_tier::RESIDENT;
        layer.n_committed  = n_cells;
        layer.home_dev     = ggml_backend_buft_get_device(layer.k_store.buft);
        layer.home_is_host = ggml_backend_buft_is_host(layer.k_store.buft);
        layer.row_bytes    = ggml_row_size(layer.k_store.type, layer.k_store.ne0) +
            (layer.v_store.t ? ggml_row_size(layer.v_store.type, layer.v_store.ne0) : 0);
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < hparams.n_layer_all(); il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            // A layer the filter rejected has no storage of its own, but it may still read another
            // layer's storage (DeepSeek-V4.1 compressed/indexer readers alias onto their source layer).
            // fork: upstream replaced the filter check with `!hparams.has_kv(il)`. This fork's other reuse
            // users (Gemma3n/4 through iSWA) rely on filtered layers being skipped when their source lives
            // in the other sub-cache, so only a filtered layer whose source is in this cache is aliased.
            if (filter && !filter(il) && map_layer_ids.find(il_reuse) == map_layer_ids.end()) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];
            ++layers[map_layer_ids[il_reuse]].reuse_count;

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (llama_memory_probe::depth() == 0) { // a cache built only to be sized is not one the context has
        for (const auto & [buft, size] : memory_breakdown()) {
            LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buft_name(buft), size/1024.0/1024.0);
        }

        {
            const size_t memory_size_k = size_k_bytes();
            const size_t memory_size_v = size_v_bytes();

            LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                    (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), n_cells, (int) layers.size(), n_seq_max, n_stream,
                    ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                    ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
            if (grows) {
                LLAMA_LOG_INFO("%s: cells allocated as used, %u at a time, up to %u\n", __func__, n_grow, kv_size);
            }
        }
    }

    const char * LLAMA_ATTN_ROT_DISABLE = getenv("LLAMA_ATTN_ROT_DISABLE");
    const bool attn_rot_disable = LLAMA_ATTN_ROT_DISABLE ? atoi(LLAMA_ATTN_ROT_DISABLE) : false;
    if (attn_rot_disable) {
        LLAMA_LOG_WARN("%s: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\n", __func__);
    }

    attn_rot_k =
        !attn_rot_disable &&
        !llama_kv_type_is_turbo(type_k) &&
        n_embd_head_k_all > 0 &&
        ggml_is_quantized(type_k) &&
        hparams.n_embd_head_k() % 64 == 0;

    // always create Hadamard rotation tensors for DeepSeek-style lightning indexers
    if (!llama_kv_type_is_turbo(type_k) && (model.arch == LLM_ARCH_DEEPSEEK4 || model.arch == LLM_ARCH_DEEPSEEK41 ||
            model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_MISTRAL_LARGE4) &&
            hparams.n_embd_head_k_full == hparams.indexer_head_size) {
        attn_rot_k = true;
    }

    attn_rot_v =
        !attn_rot_disable &&
        !llama_kv_type_is_turbo(type_v) &&
        n_embd_head_v_all > 0 &&
        ggml_is_quantized(type_v) &&
        hparams.n_embd_head_v() % 64 == 0;

    LLAMA_LOG_INFO("%s: attn_rot_k = %d, n_embd_head_k_all = %d\n", __func__, attn_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: attn_rot_v = %d, n_embd_head_v_all = %d\n", __func__, attn_rot_v, n_embd_head_v_all);

    const char * LLAMA_KV_DYNAMIC_Q8 = std::getenv("LLAMA_KV_DYNAMIC_Q8");
    const bool dynamic_q8_disable = LLAMA_KV_DYNAMIC_Q8 && LLAMA_KV_DYNAMIC_Q8[0] != '\0' && std::atoi(LLAMA_KV_DYNAMIC_Q8) == 0;
    if (dynamic_q8_disable) {
        LLAMA_LOG_INFO("%s: dynamic KV Q8_0 compression disabled (LLAMA_KV_DYNAMIC_Q8=0)\n", __func__);
    }

    const bool all_layers_have_v = !layers.empty() && std::all_of(layers.begin(), layers.end(),
            [](const kv_layer & l) { return l.v_store.t != nullptr; });
    const bool head_dims_dynamic_q8_ok =
            n_embd_head_k_all > 0 && n_embd_head_v_all > 0 &&
            n_embd_head_k_all == n_embd_head_v_all &&
            (n_embd_head_k_all == 64 || n_embd_head_k_all == 128 || n_embd_head_k_all == 256);

    dynamic_q8_eligible =
            !dynamic_q8_disable &&
            !attn_rot_disable &&
            orig_type_k == GGML_TYPE_F16 &&
            orig_type_v == GGML_TYPE_F16 &&
            !v_trans &&
            !is_mla &&
            n_stream == 1 &&
            all_layers_have_v &&
            head_dims_dynamic_q8_ok &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            hparams.n_rel_attn_bkts == 0 &&
            model.arch != LLM_ARCH_GROK;

    if (attn_rot_k || attn_rot_v) {
        ensure_attn_rot(attn_rot_k, attn_rot_v);
    }

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

int64_t llama_kv_cache::dynamic_nrot_k() const {
    if (n_embd_head_k_all <= 0) {
        return 0;
    }
    int64_t nrot_k = 64;
    // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
    // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
    do {
        nrot_k *= 2;
    } while (n_embd_head_k_all % nrot_k == 0);
    return nrot_k / 2;
}

int64_t llama_kv_cache::dynamic_nrot_v() const {
    if (n_embd_head_v_all <= 0) {
        return 0;
    }
    // using smaller rotation matrices for V seems beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
    return 64;
}

void llama_kv_cache::ensure_attn_rot(bool want_k, bool want_v) {
    const int64_t nrot_k = want_k ? dynamic_nrot_k() : 0;
    const int64_t nrot_v = want_v ? dynamic_nrot_v() : 0;
    if (nrot_k == 0 && nrot_v == 0) {
        return;
    }
    if ((!want_k || attn_rot.k != nullptr) && (!want_v || attn_rot.v != nullptr)) {
        return;
    }

    release_attn_rot();

    auto make_hadamard_data = [](int64_t n) {
        std::vector<float> data(size_t(n) * size_t(n));

        ggml_init_params params = {
            /* .mem_size   = */ 1 * ggml_tensor_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };

        ggml_context_ptr ctx { ggml_init(params) };
        ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
        tmp->data = data.data();
        ggml_gen_hadamard(tmp);

        return data;
    };

    const auto k_data = nrot_k > 0 ? make_hadamard_data(nrot_k) : std::vector<float>{};
    const auto v_data = (nrot_v > 0 && nrot_v != nrot_k) ? make_hadamard_data(nrot_v) : std::vector<float>{};

    auto alloc_rot_store = [&](ggml_backend_buffer_type_t target_buft) -> rot_store {
        rot_store store;
        const bool same_rot = nrot_k > 0 && nrot_v > 0 && nrot_k == nrot_v;
        const size_t n_tensors = (nrot_k > 0 ? 1u : 0u) + (nrot_v > 0 && !same_rot ? 1u : 0u);

        ggml_init_params params = {
            /* .mem_size   = */ n_tensors * ggml_tensor_overhead(),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };

        store.ctx.reset(ggml_init(params));
        if (!store.ctx) {
            throw std::runtime_error("failed to create ggml context for attention rotation");
        }

        if (nrot_k > 0) {
            store.k = ggml_new_tensor_2d(store.ctx.get(), GGML_TYPE_F32, nrot_k, nrot_k);
            ggml_set_name(store.k, "attn_inp_k_rot");
        }
        if (nrot_v > 0) {
            if (same_rot) {
                store.v = store.k;
            } else {
                store.v = ggml_new_tensor_2d(store.ctx.get(), GGML_TYPE_F32, nrot_v, nrot_v);
                ggml_set_name(store.v, "attn_inp_v_rot");
            }
        }

        ggml_backend_buffer_t buf = nullptr;
        if (hparams.sizes_only()) {
            buf = ggml_backend_buft_alloc_buffer(target_buft, /*size =*/ 0);
            if (buf) {
                if (store.k) {
                    store.k->buffer = buf;
                }
                if (store.v) {
                    store.v->buffer = buf;
                }
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(store.ctx.get(), target_buft);
        }
        if (!buf) {
            return {};
        }

        store.buf.reset(buf);
        if (!hparams.sizes_only()) {
            if (store.k) {
                ggml_backend_tensor_set(store.k, k_data.data(), 0, ggml_nbytes(store.k));
            }
            if (store.v && store.v != store.k) {
                ggml_backend_tensor_set(store.v, v_data.data(), 0, ggml_nbytes(store.v));
            }
        }

        return store;
    };

    std::vector<ggml_backend_buffer_type_t> unique_bufts;
    for (ggml_backend_buffer_type_t buft : layer_rot_buft) {
        if (buft && std::find(unique_bufts.begin(), unique_bufts.end(), buft) == unique_bufts.end()) {
            unique_bufts.push_back(buft);
        }
    }

    if (unique_bufts.size() == 1) {
        attn_rot = alloc_rot_store(unique_bufts[0]);
        if (!attn_rot.buf && unique_bufts[0] != ggml_backend_cpu_buffer_type()) {
            LLAMA_LOG_WARN("%s: failed to allocate attention rotation on %s, falling back to CPU\n",
                    __func__, ggml_backend_buft_name(unique_bufts[0]));
            attn_rot = alloc_rot_store(ggml_backend_cpu_buffer_type());
        }
        if (!attn_rot.buf) {
            throw std::runtime_error("failed to allocate buffer for attention rotation");
        }
    } else {
        attn_rot = alloc_rot_store(ggml_backend_cpu_buffer_type());
        if (!attn_rot.buf) {
            throw std::runtime_error("failed to allocate buffer for attention rotation");
        }
        for (ggml_backend_buffer_type_t buft : unique_bufts) {
            if (buft == ggml_backend_cpu_buffer_type()) {
                continue;
            }
            auto per_dev = alloc_rot_store(buft);
            if (per_dev.buf) {
                attn_rot_by_buft.emplace(buft, std::move(per_dev));
            }
        }
    }
}

void llama_kv_cache::release_attn_rot() {
    attn_rot_by_buft.clear();
    attn_rot.buf.reset();
    attn_rot.ctx.reset();
    attn_rot.k = nullptr;
    attn_rot.v = nullptr;
}

llama_kv_cache::~llama_kv_cache() {
    std::shared_ptr<ssd::kv_backing> old_spill;
    if (spill_budget) {
        {
            std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
            auto it = g_spill_registry.find(spill_budget.get());
            if (it != g_spill_registry.end()) {
                auto & vec = it->second;
                vec.erase(std::remove(vec.begin(), vec.end(), this), vec.end());
                if (vec.empty()) {
                    g_spill_registry.erase(it);
                }
            }
            old_spill = std::move(spill);
        }
        for (const auto & layer : layers) {
            budget_account(layer, layer.tier, layer.n_committed, kv_tier::RESIDENT, 0);
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (get_n_layers_quantized() > 0 || get_n_layers_in_tier(kv_tier::SSD) > 0) {
        cells_emptied = true;
        if (get_n_layers_quantized() > 0) {
            restore_dynamic_q8_layers(data);
        }
        if (get_n_layers_quantized() == 0 && get_n_layers_in_tier(kv_tier::SSD) == 0) {
            cells_emptied = false;
        }
    }

    if (data) {
        for (auto & layer : layers) {
            if (layer.tier == kv_tier::SSD && spill) {
                if (layer.k_store.buf && layer.ssd_k_slot_bytes > 0) {
                    const size_t bytes = n_grow > 0
                        ? ggml_row_size(layer.k_store.type, layer.k_store.ne0) * get_size()
                        : layer.ssd_k_size;
                    zero_ssd_range(layer.ssd_k_offset, bytes, layer.ssd_k_slot_bytes);
                }
                if (layer.v_store.buf && layer.ssd_v_slot_bytes > 0) {
                    const size_t bytes = n_grow > 0
                        ? ggml_row_size(layer.v_store.type, layer.v_store.ne0) * get_size()
                        : layer.ssd_v_size;
                    zero_ssd_range(layer.ssd_v_offset, bytes, layer.ssd_v_slot_bytes);
                }
                continue;
            }
            for (kv_store * store : { &layer.k_store, &layer.v_store }) {
                if (store->buf && n_grow > 0) {
                    // the cells allocated, the only ones that hold memory
                    ggml_backend_tensor_memset(store->t, 0, 0, ggml_row_size(store->type, store->ne0)*get_size());
                } else if (store->buf) {
                    ggml_backend_buffer_clear(store->buf.get(), 0);
                }
            }
        }
    } else if (spill) {
        for (const auto & layer : layers) {
            if (layer.tier != kv_tier::SSD) {
                continue;
            }
            if (layer.ssd_k_slot_bytes > 0) {
                spill->evict_pages(layer.ssd_k_offset, layer.ssd_k_slot_bytes, /*dirty=*/false);
            }
            if (layer.ssd_v_slot_bytes > 0) {
                spill->evict_pages(layer.ssd_v_offset, layer.ssd_v_slot_bytes, /*dirty=*/false);
            }
        }
    }
}

bool llama_kv_cache::commit_cells(kv_store & store, uint32_t n_old, uint32_t n, bool is_ssd) const {
    // a cache that grows has one stream: its first n cells are the tensor's first bytes
    const size_t row = ggml_row_size(store.type, store.ne0);
    ggml_backend_dev_t pin_dev = (!is_ssd && store.pin.target_dev) ? store.pin.target_dev : nullptr;
    if (pin_dev) {
        store.pin.unpin_keep_target();
    }
    if (!is_ssd && !llama_kv_set_committed(store.buf.get(), row*n)) {
        if (pin_dev && store.buf) {
            store.pin.pin(pin_dev, ggml_backend_buffer_get_base(store.buf.get()), llama_kv_committed(store.buf.get()));
        }
        return false;
    }
    // zeroed, which avoids NaNs in the cells graphs read before they are written. An SSD-backed layer's file is
    // created zero, and its cells past those written hold zeros or the values written before a trim: writing zeros
    // there would only dirty the mapping's pages, which count as the process's memory until they are written back.
    if (n > n_old && !is_ssd) {
        ggml_backend_tensor_memset(store.t, 0, row*n_old, row*(n - n_old));
    }
    if (pin_dev && store.buf && n > 0) {
        store.pin.pin(pin_dev, ggml_backend_buffer_get_base(store.buf.get()), llama_kv_committed(store.buf.get()));
    }
    return true;
}

size_t llama_kv_cache::store_bytes(const kv_layer & layer, const kv_store & store) const {
    if (!store.buf || layer.tier == kv_tier::SSD) {
        return 0;
    }
    if (hparams.sizes_only()) {
        return ggml_nbytes(store.t);
    }
    if (store.driver_pinned) {
        return ggml_backend_buffer_get_size(store.buf.get());
    }
    return n_grow > 0 ? llama_kv_committed(store.buf.get()) : ggml_backend_buffer_get_size(store.buf.get());
}

ggml_backend_buffer_type_t llama_kv_cache::driver_pinned_host_buft(const kv_layer & layer) const noexcept {
    if (!layer_is_discrete(layer) || hparams.sizes_only()) {
        return nullptr;
    }
    if (const char * env = std::getenv("GGML_SCHED_KV_STREAM_SLOTS")) {
        if (std::atoi(env) == 0) {
            return nullptr;
        }
    }
    if (spill_budget && spill_budget->driver_host_buft) {
        return spill_budget->driver_host_buft;
    }
    return llama_kv_driver_pinned_host_buft(layer.home_dev);
}

bool llama_kv_cache::alloc_host_store(
        kv_store & dst, const kv_layer & layer, ggml_backend_buffer_type_t home_buft,
        ggml_type type, int64_t ne0, const std::string & name, uint32_t cells,
        bool zero_init, bool defer_pin, bool allow_growable_fallback) const {
    auto init_meta = [&]() {
        dst = {};
        dst.buft = home_buft;
        dst.type = type;
        dst.ne0  = ne0;
        dst.name = name;
    };
    init_meta();

    ggml_backend_buffer_type_t pinned_buft = driver_pinned_host_buft(layer);
    if (pinned_buft != nullptr) {
        const uint32_t n_alloc     = std::max<uint32_t>(cells, 1u);
        const size_t   alloc_bytes = ggml_row_size(type, ne0) * size_t(n_alloc) * size_t(n_stream);
        const size_t   max_bytes   = ggml_backend_buft_get_max_size(pinned_buft);
        // Reserve 32 bytes for backend host buffer wrappers that append CPU-style padding (e.g. Vulkan_Host).
        bool can_try_pinned = max_bytes > 32 ? alloc_bytes <= max_bytes - 32 : alloc_bytes <= max_bytes;
        if (can_try_pinned && !hparams.sizes_only() && spill_budget && spill_budget->driver_host_headroom) {
            uint64_t nl_avail   = UINT64_MAX;
            uint64_t nl_reserve = 0;
            if (!spill_budget->driver_host_headroom(nl_avail, nl_reserve)) {
                can_try_pinned = false;
                LLAMA_LOG_INFO("[ssd_kv_host] %s: non-local shared GPU budget unreadable; using unpinned host buffer\n",
                        name.c_str());
            } else if (nl_avail != UINT64_MAX) {
                // Shrink replacements (!allow_growable_fallback, i.e. trim_cells) release a larger pinned
                // buffer immediately after swap, so only the temporary replacement itself must fit.
                const uint64_t guard = allow_growable_fallback ? nl_reserve : 0;
                if (nl_avail < guard || uint64_t(alloc_bytes) > nl_avail - guard) {
                    can_try_pinned = false;
                    LLAMA_LOG_INFO("[ssd_kv_host] %s: need_mib=%.1f exceeds non_local_avail_mib=%.1f - reserve_mib=%.1f; using unpinned host buffer\n",
                            name.c_str(),
                            alloc_bytes / 1048576.0,
                            nl_avail / 1048576.0,
                            guard / 1048576.0);
                }
            }
        }
        if (can_try_pinned && alloc_tensor(dst, pinned_buft, n_alloc)) {
            if (ggml_backend_buffer_get_type(dst.buf.get()) == pinned_buft) {
                dst.driver_pinned = true;
                dst.alloc_cells   = n_alloc;
                ggml_backend_buffer_set_usage(dst.buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                if (cells == 0) {
                    ggml_backend_tensor_memset(dst.t, 0, 0, ggml_nbytes(dst.t));
                } else if (zero_init) {
                    ggml_backend_tensor_memset(dst.t, 0, 0, alloc_bytes);
                }
                return true;
            }
            // Driver host buffer types silently fall back to the generic pageable CPU buffer type on OOM
            // or GGML_CUDA_NO_PINNED; discard it so we route through the growable host fallback instead.
            init_meta();
        }
        if (!allow_growable_fallback) {
            return false;
        }
    }

    if (!spill_budget || !spill_budget->host_buft) {
        dst = {};
        return false;
    }
    const size_t bytes = ggml_row_size(type, ne0) * size_t(cells);
    if (!alloc_tensor(dst, spill_budget->host_buft) || !llama_kv_set_committed(dst.buf.get(), bytes)) {
        dst = {};
        return false;
    }
    if (zero_init && bytes > 0) {
        ggml_backend_tensor_memset(dst.t, 0, 0, bytes);
    }
    ggml_backend_buffer_set_usage(dst.buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    if (!defer_pin && pinned_buft == nullptr && layer_is_discrete(layer) && cells > 0) {
        dst.pin.pin(layer.home_dev, ggml_backend_buffer_get_base(dst.buf.get()),
                    llama_kv_committed(dst.buf.get()));
    }
    return true;
}

bool llama_kv_cache::build_resized_driver_host_store(
        const kv_store & src, const kv_layer & layer, uint32_t n,
        uint32_t copy_rows, bool allow_growable_fallback, kv_store & dst) const {
    if (!alloc_host_store(dst, layer, src.buft, src.type, src.ne0, src.name, n,
                          /*zero_init=*/false, /*defer_pin=*/false, allow_growable_fallback)) {
        return false;
    }
    const size_t   row  = ggml_row_size(src.type, src.ne0);
    const uint32_t keep = std::min(copy_rows, std::min(src.alloc_cells, n));
    if (keep > 0) {
        std::memcpy(dst.t->data, src.t->data, row * size_t(keep));
    }
    if (n > keep) {
        ggml_backend_tensor_memset(dst.t, 0, row * size_t(keep), row * size_t(n - keep));
    }
    return true;
}

bool llama_kv_cache::alloc_tensor(kv_store & store, ggml_backend_buffer_type_t alloc_buft, uint32_t tensor_cells) const {
    ggml_backend_buffer_type_t target_buft = alloc_buft ? alloc_buft : store.buft;
    const uint32_t n_alloc = tensor_cells > 0 ? tensor_cells : size_max;
    ggml_init_params params = {
        /*.mem_size   =*/ size_t(1 + n_stream)*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for kv cache");
    }

    ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), store.type, store.ne0, n_alloc, n_stream);
    ggml_set_name(t, store.name.c_str());

    std::vector<ggml_tensor *> streams;
    for (uint32_t s = 0; s < n_stream; ++s) {
        streams.push_back(ggml_view_2d(ctx.get(), t, store.ne0, n_alloc, t->nb[1], s*t->nb[2]));
    }

    ggml_backend_buffer_t buf;
    if (hparams.sizes_only()) {
        buf = ggml_backend_buft_alloc_buffer(target_buft, /*size =*/ 0); // dummy buffer
        for (ggml_tensor * x = ggml_get_first_tensor(ctx.get()); x != nullptr; x = ggml_get_next_tensor(ctx.get(), x)) {
            x->buffer = buf; // set dummy buffer for KV cache so that the backend scheduler won't try to allocate it
        }
    } else {
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), target_buft); // real buffer
    }
    if (!buf) {
        return false;
    }

    store.ctx           = std::move(ctx);
    store.buf           = ggml_backend_buffer_ptr(buf);
    store.driver_pinned = false;
    store.alloc_cells   = n_alloc;
    store.t             = t;
    store.streams       = std::move(streams);

    return true;
}

void llama_kv_cache::set_commit(const commit_cb & cb) {
    commit = cb;
}

bool llama_kv_cache::layer_is_shared(const kv_layer & layer) const {
    if (layer.home_is_host || !layer.home_dev || !spill_budget) {
        return false;
    }
    const auto it = spill_budget->device_shared.find(layer.home_dev);
    return it != spill_budget->device_shared.end() && it->second;
}

bool llama_kv_cache::layer_is_discrete(const kv_layer & layer) const {
    return !layer.home_is_host && layer.home_dev != nullptr && !layer_is_shared(layer);
}

bool llama_kv_cache::layer_can_host_spill(const kv_layer & layer) const {
    return spill_budget && spill_budget->host_spill && spill_budget->host_buft != nullptr && layer_is_discrete(layer);
}

bool llama_kv_cache::can_ssd_spill() const {
    return spill_budget && !spill_budget->spill_directory.empty();
}

bool llama_kv_cache::can_dynamic_q8() const {
    return dynamic_q8_eligible && spill_budget && spill_budget->dynamic_q8 && n_grow > 0 && !hparams.sizes_only();
}

size_t llama_kv_cache::layer_q8_row_bytes(const kv_layer & layer) const {
    return ggml_row_size(GGML_TYPE_Q8_0, layer.k_store.ne0) +
           (layer.v_store.t ? ggml_row_size(GGML_TYPE_Q8_0, layer.v_store.ne0) : 0);
}

size_t llama_kv_cache::layer_f16_row_bytes(const kv_layer & layer) const {
    return ggml_row_size(orig_type_k, layer.k_store.ne0) +
           (layer.v_store.t ? ggml_row_size(orig_type_v, layer.v_store.ne0) : 0);
}

size_t llama_kv_cache::layer_device_bytes(const kv_layer & layer, kv_tier tier, uint32_t cells) const {
    if (tier != kv_tier::RESIDENT || layer.home_is_host || !layer.home_dev) {
        return 0;
    }
    return layer.row_bytes * cells;
}

size_t llama_kv_cache::layer_host_bytes(const kv_layer & layer, kv_tier tier, uint32_t cells) const {
    if (tier == kv_tier::SSD) {
        return 0;
    }
    if (tier == kv_tier::HOST || layer.home_is_host || layer_is_shared(layer)) {
        return layer.row_bytes * cells;
    }
    return 0;
}

size_t llama_kv_cache::device_stage_reserve(ggml_backend_dev_t dev, uint32_t n) const {
    if (!spill_budget || !dev) {
        return 0;
    }
    const auto it = spill_budget->stage_row_bytes.find(dev);
    const size_t row = it != spill_budget->stage_row_bytes.end() ? it->second : 0;
    const size_t logical_n = size_t(n) * size_t(cell_ratio);
    return row * logical_n + sizeof(float) * logical_n;
}

size_t llama_kv_cache::host_stage_reserve(uint32_t n, ggml_backend_dev_t extra_spilled_dev) const {
    if (!spill_budget) {
        return 0;
    }
    if (spill_budget->total_spilled_layers == 0 && extra_spilled_dev == nullptr) {
        return 0;
    }
    const size_t logical_n = size_t(n) * size_t(cell_ratio);
    size_t bytes = sizeof(float) * logical_n;
    for (const auto & [dev, shared] : spill_budget->device_shared) {
        if (!shared) {
            continue;
        }
        const auto it = spill_budget->device_spilled_layers.find(dev);
        const uint32_t spilled = it != spill_budget->device_spilled_layers.end() ? it->second : 0;
        if (spilled > 0 || dev == extra_spilled_dev) {
            bytes += device_stage_reserve(dev, n);
        }
    }
    return bytes;
}

void llama_kv_cache::budget_account_row_bytes(const kv_layer & layer,
                                              kv_tier old_tier, uint32_t old_cells, size_t old_row_bytes,
                                              kv_tier new_tier, uint32_t new_cells, size_t new_row_bytes) {
    if (!spill_budget) {
        return;
    }
    const size_t old_dev  = (old_tier == kv_tier::RESIDENT && !layer.home_is_host && layer.home_dev) ? old_row_bytes * old_cells : 0;
    const size_t new_dev  = (new_tier == kv_tier::RESIDENT && !layer.home_is_host && layer.home_dev) ? new_row_bytes * new_cells : 0;
    const size_t old_host = (old_tier != kv_tier::SSD && (old_tier == kv_tier::HOST || layer.home_is_host || layer_is_shared(layer)))
        ? old_row_bytes * old_cells : 0;
    const size_t new_host = (new_tier != kv_tier::SSD && (new_tier == kv_tier::HOST || layer.home_is_host || layer_is_shared(layer)))
        ? new_row_bytes * new_cells : 0;
    if (layer.home_dev && !layer.home_is_host) {
        auto & used = spill_budget->device_used[layer.home_dev];
        GGML_ASSERT(used >= old_dev);
        used = used - old_dev + new_dev;
    }
    GGML_ASSERT(spill_budget->host_used >= old_host);
    spill_budget->host_used = spill_budget->host_used - old_host + new_host;

    const bool was_spilled = old_tier != kv_tier::RESIDENT;
    const bool now_spilled = new_tier != kv_tier::RESIDENT;
    if (!was_spilled && now_spilled) {
        if (layer.home_dev) { ++spill_budget->device_spilled_layers[layer.home_dev]; }
        ++spill_budget->total_spilled_layers;
    } else if (was_spilled && !now_spilled) {
        if (layer.home_dev) {
            auto & cnt = spill_budget->device_spilled_layers[layer.home_dev];
            GGML_ASSERT(cnt > 0);
            --cnt;
        }
        GGML_ASSERT(spill_budget->total_spilled_layers > 0);
        --spill_budget->total_spilled_layers;
    }
}

void llama_kv_cache::budget_account(const kv_layer & layer, kv_tier old_tier, uint32_t old_cells,
                                    kv_tier new_tier, uint32_t new_cells) {
    budget_account_row_bytes(layer, old_tier, old_cells, layer.row_bytes, new_tier, new_cells, layer.row_bytes);
}

void llama_kv_cache::rebind_layer_views(kv_layer & layer) {
    layer.k        = layer.k_store.t;
    layer.v        = layer.v_store.t;
    layer.k_stream = layer.k_store.streams;
    if (layer.v_store.t) {
        layer.v_stream = layer.v_store.streams;
    }
}

void llama_kv_cache::rebuild_store_ssd(kv_store & store, ggml_type new_type, void * addr, ggml_backend_buffer_ptr & ssd_buf) const {
    ggml_init_params params = {
        /*.mem_size   =*/ size_t(1 + n_stream) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context for ssd kv store");
    }

    ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), new_type, store.ne0, size_max, n_stream);
    ggml_set_name(t, store.name.c_str());
    GGML_ASSERT(ggml_backend_tensor_alloc(ssd_buf.get(), t, addr) == GGML_STATUS_SUCCESS);

    std::vector<ggml_tensor *> streams;
    streams.reserve(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        ggml_tensor * view = ggml_view_2d(ctx.get(), t, store.ne0, size_max, t->nb[1], s * t->nb[2]);
        GGML_ASSERT(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
        streams.push_back(view);
    }

    store.pin.clear();
    store.driver_pinned = false;
    store.alloc_cells   = size_max;
    store.type          = new_type;
    store.buf           = std::move(ssd_buf);
    store.ctx           = std::move(ctx);
    store.t             = t;
    store.streams       = std::move(streams);
}

bool llama_kv_cache::ensure_ssd_backing(size_t initial_active_bytes) {
    if (spill) {
        return true;
    }
    if (!can_ssd_spill() || ssd_total_bytes == 0) {
        return false;
    }
    bool start_cached = spill_budget && spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire);
    if (!start_cached && initial_active_bytes > 0 && spill_budget && spill_budget->should_enable_ssd_page_cache) {
        start_cached = spill_budget->should_enable_ssd_page_cache(uint64_t(initial_active_bytes));
    }
    std::shared_ptr<ssd::kv_backing> created;
    try {
        created = std::make_shared<ssd::kv_backing>(std::filesystem::u8path(spill_budget->spill_directory), ssd_total_bytes);
        // Require one initial flush_all_dirty() per backing lifetime before the first scheduler
        // pass with already_flushed=true (covers any pre-scheduler raw mmap writes) without
        // forcing full-backing flushes whenever sched_reserve rebuilds the scheduler.
        created->mark_mmap_dirty();
        if (start_cached) {
            spill_budget->ssd_page_cache_allowed.store(true, std::memory_order_release);
            (void) created->set_page_cache_allowed(true);
        }
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, error.what());
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
        spill = std::move(created);
    }
    LLAMA_LOG_INFO("[ssd_kv_backing] backing_bytes=%zu direct_io=%d nocache=%d align=%zu\n",
            ssd_total_bytes,
            spill->is_direct_io() ? 1 : 0,
            spill->is_nocache() ? 1 : 0,
            spill->page_alignment());
    return true;
}

void llama_kv_cache::maybe_release_ssd_backing() {
    if (spill && get_n_layers_in_tier(kv_tier::SSD) == 0) {
        std::shared_ptr<ssd::kv_backing> old_spill;
        {
            std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
            old_spill = std::move(spill);
        }
        old_spill.reset();
        reset_ssd_prefaulted();
        LLAMA_LOG_INFO("[ssd_kv_backing] released\n");
    }
}

void llama_kv_cache::reset_ssd_prefaulted() const noexcept {
    for (const auto & layer : layers) {
        layer.ssd_k_prefaulted = 0;
        layer.ssd_v_prefaulted = 0;
    }
}

void llama_kv_cache::prefault_ssd_active_pages() const noexcept {
    if (!spill || !spill->is_page_cache_allowed()) {
        return;
    }
    const uint32_t active_cells = (n_grow == 0) ? size_max : get_size();
    if (active_cells == 0) {
        return;
    }
    const size_t align = spill->page_alignment();
    const size_t backing_sz = spill->size();
    const uint32_t streams = std::max<uint32_t>(1u, n_stream);
    const bool all_empty = cells_ever_applied && (max_stream_used() == 0);
    try {
        std::vector<ssd::kv_backing::byte_range> read_ranges;
        std::vector<ssd::kv_backing::byte_range> write_ranges;
        std::vector<std::pair<size_t *, size_t>> updates;
        read_ranges.reserve(layers.size() * 2);
        write_ranges.reserve(layers.size() * 2);
        updates.reserve(layers.size() * 2);

        auto queue_store = [&](const kv_store & store, size_t offset, size_t slot_bytes, size_t & prefaulted) {
            if (!store.buf || slot_bytes == 0 || offset >= backing_sz) {
                return;
            }
            const size_t clamped_slot = std::min(slot_bytes, backing_sz - offset);
            const size_t row = ggml_row_size(store.type, store.ne0);
            const size_t stream_stride = row * size_t(size_max);
            const size_t stream_active = std::min(clamped_slot, GGML_PAD(row * size_t(active_cells), align));
            if (stream_active <= prefaulted) {
                return;
            }
            size_t reached = prefaulted;
            for (uint32_t s = 0; s < streams; ++s) {
                const size_t s_rel = size_t(s) * stream_stride;
                if (s_rel >= clamped_slot) {
                    break;
                }
                const size_t s_end = std::min(clamped_slot - s_rel, stream_active);
                if (s_end <= prefaulted) {
                    continue;
                }
                if (!cells_ever_applied) {
                    read_ranges.push_back({ offset + s_rel + prefaulted, s_end - prefaulted });
                    reached = std::max(reached, s_end);
                } else if (all_empty) {
                    write_ranges.push_back({ offset + s_rel + prefaulted, s_end - prefaulted });
                    reached = std::max(reached, s_end);
                } else {
                    const uint32_t used_end_cells = s < v_cells.size()
                        ? std::min(active_cells, v_cells[s].used_max_p1())
                        : active_cells;
                    const size_t used_end = std::min(s_end, GGML_PAD(row * size_t(used_end_cells), align));
                    if (used_end > prefaulted) {
                        read_ranges.push_back({ offset + s_rel + prefaulted, used_end - prefaulted });
                        reached = std::max(reached, used_end);
                    }
                }
            }
            if (reached > prefaulted) {
                updates.emplace_back(&prefaulted, reached);
            }
        };

        for (const auto & layer : layers) {
            if (layer.tier != kv_tier::SSD) {
                continue;
            }
            queue_store(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, layer.ssd_k_prefaulted);
            queue_store(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, layer.ssd_v_prefaulted);
        }
        if (!read_ranges.empty()) {
            spill->prefault_ranges(read_ranges.data(), read_ranges.size(), /*writable=*/false);
        }
        if (!write_ranges.empty()) {
            spill->prefault_ranges(write_ranges.data(), write_ranges.size(), /*writable=*/true);
        }
        if (spill->is_page_cache_allowed()) {
            for (const auto & [dst, val] : updates) {
                *dst = val;
            }
        }
    } catch (...) {
        // Best-effort prefault only.
    }
}

void llama_kv_cache::zero_ssd_range(size_t offset, size_t bytes, size_t slot_bytes) const noexcept {
    if (!spill) {
        return;
    }
    if (bytes > 0) {
        if (!spill->zero_direct(offset, bytes)) {
            std::memset(static_cast<char *>(spill->data()) + offset, 0, bytes);
            spill->evict_pages(offset, slot_bytes, /*dirty=*/true);
            return;
        }
    }
    if (slot_bytes > bytes) {
        spill->evict_pages(offset + bytes, slot_bytes - bytes, /*dirty=*/false);
    }
}

void llama_kv_cache::write_store_to_ssd(
        const kv_store & store, size_t ssd_offset, size_t ssd_slot_bytes,
        uint32_t copy_cells, bool quantize, int64_t nrot) const {
    if (!store.buf || !spill) {
        return;
    }
    auto * base = static_cast<char *>(spill->data());
    const size_t align = spill->page_alignment();
    constexpr size_t k_chunk_target = size_t(4) << 20;

    if (copy_cells > 0) {
        if (spill->is_page_cache_allowed()) {
            if (quantize) {
                const size_t f16_row = ggml_row_size(store.type, store.ne0);
                const size_t q8_row  = ggml_row_size(GGML_TYPE_Q8_0, store.ne0);
                const uint32_t max_rows = aligned_chunk_rows(copy_cells, q8_row, align, k_chunk_target);
                std::vector<ggml_fp16_t> tmp_f16(size_t(max_rows) * size_t(store.ne0));
                uint32_t done_rows = 0;
                while (done_rows < copy_cells) {
                    const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                    ggml_backend_tensor_get(store.t, tmp_f16.data(), size_t(done_rows) * f16_row, size_t(rows_now) * f16_row);
                    convert_f16_to_hadamard_q8(tmp_f16.data(), base + ssd_offset + size_t(done_rows) * q8_row, rows_now, store.ne0, nrot);
                    done_rows += rows_now;
                }
            } else {
                const size_t row = ggml_row_size(store.type, store.ne0);
                ggml_backend_tensor_get(store.t, base + ssd_offset, 0, row * copy_cells);
            }
            spill->mark_mmap_dirty();
            return;
        }
        if (quantize) {
            const size_t f16_row = ggml_row_size(store.type, store.ne0);
            const size_t q8_row  = ggml_row_size(GGML_TYPE_Q8_0, store.ne0);
            const bool src_is_same_ssd = store.t && store.t->data != nullptr &&
                                         spill->contains(store.t->data, 1);
            uint32_t max_rows = aligned_chunk_rows(copy_cells, q8_row, align, k_chunk_target);
            if (src_is_same_ssd && max_rows < copy_cells) {
                // Ensure chunk k's Q8_0 write never touches an OS/direct-I/O page still needed by chunk k+1's F16 read.
                const size_t q8_end_pad     = GGML_PAD(size_t(max_rows) * q8_row, align);
                const size_t f16_next_floor = (size_t(max_rows) * f16_row) & ~(align - 1);
                if (q8_end_pad > f16_next_floor) {
                    max_rows = copy_cells;
                }
            }
            aligned_host_buf q8_buf;
            const bool have_q8 = q8_buf.allocate(size_t(max_rows) * q8_row, align);
            std::vector<ggml_fp16_t> tmp_f16(size_t(max_rows) * size_t(store.ne0));
            if (have_q8 || src_is_same_ssd) {
                // Flush & evict the OS-page-aligned SSD slot once instead of repeating msync per 4 MiB chunk.
                spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                if (src_is_same_ssd) {
                    spill->finalize_dirty_evict();
                }
            }
            uint32_t done_rows = 0;
            while (done_rows < copy_cells) {
                const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                const size_t f16_bytes = size_t(rows_now) * f16_row;
                const size_t q8_bytes  = size_t(rows_now) * q8_row;
                const size_t src_off   = ssd_offset + size_t(done_rows) * f16_row;
                const size_t dst_off   = ssd_offset + size_t(done_rows) * q8_row;
                if (!(src_is_same_ssd && spill->read_direct(src_off, tmp_f16.data(), f16_bytes, /*already_flushed=*/true))) {
                    ggml_backend_tensor_get(store.t, tmp_f16.data(), size_t(done_rows) * f16_row, f16_bytes);
                }
                if (have_q8) {
                    convert_f16_to_hadamard_q8(tmp_f16.data(), q8_buf.ptr, rows_now, store.ne0, nrot);
                    if (!spill->write_direct(dst_off, q8_buf.ptr, q8_bytes, /*already_flushed=*/true)) {
                        std::memcpy(base + dst_off, q8_buf.ptr, q8_bytes);
                        spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                    }
                } else {
                    convert_f16_to_hadamard_q8(tmp_f16.data(), base + dst_off, rows_now, store.ne0, nrot);
                    spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                }
                done_rows += rows_now;
            }
            if (src_is_same_ssd) {
                spill->finalize_dirty_evict();
            }
        } else {
            const size_t row = ggml_row_size(store.type, store.ne0);
            const size_t total_bytes = row * copy_cells;
            const bool src_is_host = ggml_backend_buft_is_host(ggml_backend_buffer_get_type(store.buf.get())) &&
                                     store.t && store.t->data != nullptr;
            if (src_is_host) {
                if (!spill->write_direct(ssd_offset, store.t->data, total_bytes)) {
                    std::memcpy(base + ssd_offset, store.t->data, total_bytes);
                    spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                }
            } else {
                const uint32_t max_rows = aligned_chunk_rows(copy_cells, row, align, k_chunk_target);
                aligned_host_buf chunk;
                if (chunk.allocate(size_t(max_rows) * row, align)) {
                    spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                    uint32_t done_rows = 0;
                    while (done_rows < copy_cells) {
                        const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                        const size_t byte_off = size_t(done_rows) * row;
                        const size_t nbytes   = size_t(rows_now) * row;
                        ggml_backend_tensor_get(store.t, chunk.ptr, byte_off, nbytes);
                        if (!spill->write_direct(ssd_offset + byte_off, chunk.ptr, nbytes, /*already_flushed=*/true)) {
                            std::memcpy(base + ssd_offset + byte_off, chunk.ptr, nbytes);
                            spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                        }
                        done_rows += rows_now;
                    }
                } else {
                    ggml_backend_tensor_get(store.t, base + ssd_offset, 0, total_bytes);
                    spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/true);
                }
            }
        }
    }
    if (!spill->is_page_cache_allowed()) {
        spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/false);
    }
}

void llama_kv_cache::read_ssd_to_store(
        const kv_store & ssd_store, size_t ssd_offset, size_t ssd_slot_bytes,
        kv_store & dst_store, uint32_t copy_cells, bool quantize, int64_t nrot) const {
    if (!ssd_store.buf || !dst_store.buf || !spill) {
        return;
    }
    const size_t align = spill->page_alignment();
    constexpr size_t k_chunk_target = size_t(4) << 20;

    if (copy_cells > 0) {
        const size_t src_row = ggml_row_size(ssd_store.type, ssd_store.ne0);
        const size_t total_bytes = src_row * copy_cells;
        const bool dst_is_host = ggml_backend_buft_is_host(ggml_backend_buffer_get_type(dst_store.buf.get())) &&
                                 dst_store.t && dst_store.t->data != nullptr;
        if (spill->is_page_cache_allowed() && ssd_store.t && ssd_store.t->data != nullptr) {
            // In adaptive CACHED mode the coherent mapped view holds the latest rows in OS RAM;
            // copy directly without forcing FlushFileBuffers/msync or NVMe direct reads.
            const auto * src_ptr = static_cast<const char *>(ssd_store.t->data);
            if (quantize) {
                const size_t dst_row = ggml_row_size(dst_store.type, dst_store.ne0);
                if (dst_is_host) {
                    convert_f16_to_hadamard_q8(reinterpret_cast<const ggml_fp16_t *>(src_ptr),
                            dst_store.t->data, copy_cells, ssd_store.ne0, nrot);
                } else {
                    const uint32_t max_rows = aligned_chunk_rows(copy_cells, dst_row, align, k_chunk_target);
                    std::vector<uint8_t> tmp_q8(size_t(max_rows) * dst_row);
                    uint32_t done_rows = 0;
                    while (done_rows < copy_cells) {
                        const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                        convert_f16_to_hadamard_q8(
                                reinterpret_cast<const ggml_fp16_t *>(src_ptr + size_t(done_rows) * src_row),
                                tmp_q8.data(), rows_now, ssd_store.ne0, nrot);
                        ggml_backend_tensor_set(dst_store.t, tmp_q8.data(),
                                size_t(done_rows) * dst_row, size_t(rows_now) * dst_row);
                        done_rows += rows_now;
                    }
                }
            } else if (dst_is_host) {
                std::memcpy(dst_store.t->data, src_ptr, total_bytes);
            } else {
                ggml_backend_tensor_set(dst_store.t, src_ptr, 0, total_bytes);
            }
            spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/false);
            return;
        }
        // Flush once per layer store so multi-chunk reads avoid repeated Windows FlushFileBuffers / msync.
        const bool flushed = spill->flush_for_direct_read(ssd_offset, total_bytes);
        if (quantize) {
            const size_t dst_row = ggml_row_size(dst_store.type, dst_store.ne0);
            const uint32_t max_rows = aligned_chunk_rows(copy_cells, src_row, align, k_chunk_target);
            aligned_host_buf f16_buf;
            std::vector<ggml_fp16_t> fallback_f16;
            const bool have_aligned = f16_buf.allocate(size_t(max_rows) * src_row, align);
            if (!have_aligned) {
                fallback_f16.resize(size_t(max_rows) * size_t(ssd_store.ne0));
            }
            std::vector<uint8_t> tmp_q8;
            if (!dst_is_host) {
                tmp_q8.resize(size_t(max_rows) * dst_row);
            }
            uint32_t done_rows = 0;
            while (done_rows < copy_cells) {
                const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                const size_t f16_off   = size_t(done_rows) * src_row;
                const size_t f16_bytes = size_t(rows_now) * src_row;
                void * f16_ptr = have_aligned ? f16_buf.ptr : static_cast<void *>(fallback_f16.data());
                if (!spill->read_direct(ssd_offset + f16_off, f16_ptr, f16_bytes, flushed)) {
                    ggml_backend_tensor_get(ssd_store.t, f16_ptr, f16_off, f16_bytes);
                }
                const size_t q8_off   = size_t(done_rows) * dst_row;
                const size_t q8_bytes = size_t(rows_now) * dst_row;
                if (dst_is_host) {
                    convert_f16_to_hadamard_q8(static_cast<const ggml_fp16_t *>(f16_ptr),
                            static_cast<char *>(dst_store.t->data) + q8_off, rows_now, ssd_store.ne0, nrot);
                } else {
                    convert_f16_to_hadamard_q8(static_cast<const ggml_fp16_t *>(f16_ptr),
                            tmp_q8.data(), rows_now, ssd_store.ne0, nrot);
                    ggml_backend_tensor_set(dst_store.t, tmp_q8.data(), q8_off, q8_bytes);
                }
                done_rows += rows_now;
            }
        } else {
            if (dst_is_host) {
                if (!spill->read_direct(ssd_offset, dst_store.t->data, total_bytes, flushed)) {
                    ggml_backend_tensor_get(ssd_store.t, dst_store.t->data, 0, total_bytes);
                }
            } else {
                const uint32_t max_rows = aligned_chunk_rows(copy_cells, src_row, align, k_chunk_target);
                aligned_host_buf chunk;
                if (chunk.allocate(size_t(max_rows) * src_row, align)) {
                    uint32_t done_rows = 0;
                    while (done_rows < copy_cells) {
                        const uint32_t rows_now = std::min(max_rows, copy_cells - done_rows);
                        const size_t byte_off = size_t(done_rows) * src_row;
                        const size_t nbytes   = size_t(rows_now) * src_row;
                        if (!spill->read_direct(ssd_offset + byte_off, chunk.ptr, nbytes, flushed)) {
                            ggml_backend_tensor_get(ssd_store.t, chunk.ptr, byte_off, nbytes);
                        }
                        ggml_backend_tensor_set(dst_store.t, chunk.ptr, byte_off, nbytes);
                        done_rows += rows_now;
                    }
                } else {
                    ggml_backend_tensor_set(dst_store.t, ssd_store.t->data, 0, total_bytes);
                }
            }
        }
    }
    spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/false);
}

llama_kv_cache::kv_tier llama_kv_cache::get_layer_tier(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    return layers[ikv].tier;
}

uint32_t llama_kv_cache::get_n_layers_in_tier(kv_tier tier) const {
    uint32_t count = 0;
    for (const auto & layer : layers) {
        if (layer.tier == tier) {
            ++count;
        }
    }
    return count;
}

bool llama_kv_cache::is_tensor_host_pinned(const ggml_tensor * t) const noexcept {
    if (!t) {
        return false;
    }
    const ggml_tensor * base = t;
    while (base->view_src != nullptr) {
        base = base->view_src;
    }
    auto store_matches_pinned = [&](const kv_store & store) noexcept -> bool {
        if (!store.buf) {
            return false;
        }
        const bool pinned = store.driver_pinned ||
            (store.pin.pinned_ptr && store.pin.pinned_ptr == ggml_backend_buffer_get_base(store.buf.get()));
        if (!pinned) {
            return false;
        }
        return (store.t && store.t == base) || base->buffer == store.buf.get();
    };
    for (const auto & layer : layers) {
        if (layer.tier != kv_tier::HOST) {
            continue;
        }
        if (store_matches_pinned(layer.k_store) || store_matches_pinned(layer.v_store)) {
            return true;
        }
    }
    return false;
}

bool llama_kv_cache::has_ssd_backing() const {
    return spill != nullptr;
}

bool llama_kv_cache::ssd_backing_direct_io() const {
    return spill && spill->is_direct_io();
}

bool llama_kv_cache::ssd_backing_nocache() const {
    return spill && spill->is_nocache();
}

size_t llama_kv_cache::ssd_backing_alignment() const {
    return spill ? spill->page_alignment() : ssd::kv_backing::alignment();
}

ssd::kv_backing::io_stats llama_kv_cache::ssd_backing_stats() const noexcept {
    return spill ? spill->stats() : ssd::kv_backing::io_stats{};
}

bool llama_kv_cache::ssd_backing_page_cache_allowed() const {
    return spill != nullptr && spill->is_page_cache_allowed();
}

void llama_kv_cache::set_ssd_page_cache_allowed(bool allow, bool evict_on_disable) noexcept {
    if (spill_budget) {
        spill_budget->ssd_page_cache_allowed.store(allow, std::memory_order_release);
    }
    if (!spill) {
        return;
    }
    const bool changed = spill->set_page_cache_allowed(allow);
    if (!allow) {
        reset_ssd_prefaulted();
        if (evict_on_disable && (changed || !spill->is_clean_for_direct_read())) {
            evict_ssd_pages(/*flush_dirty=*/true);
        }
    } else if (changed) {
        prefault_ssd_active_pages();
    }
}

size_t llama_kv_cache::ssd_active_bytes() const noexcept {
    if (!spill) {
        return 0;
    }
    const uint32_t active_cells = get_size();
    const size_t align = spill->page_alignment();
    const size_t backing_sz = spill->size();
    auto store_active = [&](const kv_store & store, size_t offset, size_t slot_bytes) -> size_t {
        if (!store.buf || slot_bytes == 0 || offset >= backing_sz) {
            return 0;
        }
        const size_t clamped = std::min(slot_bytes, backing_sz - offset);
        if (n_grow == 0) {
            return clamped;
        }
        const size_t active = ggml_row_size(store.type, store.ne0) * size_t(active_cells) * size_t(std::max<uint32_t>(1, n_stream));
        return std::min(clamped, GGML_PAD(active, align));
    };
    size_t total = 0;
    for (const auto & layer : layers) {
        if (layer.tier != kv_tier::SSD) {
            continue;
        }
        total += store_active(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes);
        total += store_active(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes);
    }
    return total;
}

void llama_kv_cache::evict_ssd_pages(bool flush_dirty) const noexcept {
    if (!spill) {
        return;
    }
    const uint32_t active_cells = get_size();
    const size_t align = spill->page_alignment();
    const size_t backing_sz = spill->size();
    auto layer_active_bytes = [&](const kv_store & store, size_t offset, size_t slot_bytes) -> size_t {
        if (!store.buf || slot_bytes == 0 || offset >= backing_sz) {
            return 0;
        }
        const size_t clamped_slot = std::min(slot_bytes, backing_sz - offset);
        if (n_grow == 0) {
            return clamped_slot;
        }
        const size_t active = ggml_row_size(store.type, store.ne0) * size_t(active_cells) * size_t(std::max<uint32_t>(1, n_stream));
        return std::min(clamped_slot, GGML_PAD(active, align));
    };

    if (flush_dirty) {
        try {
            std::vector<ssd::kv_backing::byte_range> ranges;
            ranges.reserve(layers.size() * 2);
            for (const auto & layer : layers) {
                if (layer.tier != kv_tier::SSD) {
                    continue;
                }
                const size_t kb = layer_active_bytes(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes);
                if (kb > 0) {
                    ranges.push_back({ layer.ssd_k_offset, kb });
                }
                const size_t vb = layer_active_bytes(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes);
                if (vb > 0) {
                    ranges.push_back({ layer.ssd_v_offset, vb });
                }
            }
            (void) spill->flush_ranges(ranges.data(), ranges.size(), /*evict=*/true, /*mark_clean=*/true);
            reset_ssd_prefaulted();
            return;
        } catch (...) {
            // Fall back to direct per-layer eviction + single finalize_dirty_evict().
        }
    }

    for (const auto & layer : layers) {
        if (layer.tier != kv_tier::SSD) {
            continue;
        }
        const size_t kb = layer_active_bytes(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes);
        if (kb > 0) {
            spill->evict_pages(layer.ssd_k_offset, kb, flush_dirty);
        }
        const size_t vb = layer_active_bytes(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes);
        if (vb > 0) {
            spill->evict_pages(layer.ssd_v_offset, vb, flush_dirty);
        }
    }
    if (flush_dirty) {
        (void) spill->finalize_dirty_evict();
    }
    reset_ssd_prefaulted();
}

bool llama_kv_cache::has_ssd_backing_for_budget(const llama_kv_spill_budget * budget) noexcept {
    if (!budget) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
    auto it = g_spill_registry.find(budget);
    if (it == g_spill_registry.end()) {
        return false;
    }
    for (const llama_kv_cache * kv : it->second) {
        if (kv && kv->has_ssd_backing()) {
            return true;
        }
    }
    return false;
}

size_t llama_kv_cache::ssd_active_bytes_for_budget(const llama_kv_spill_budget * budget) noexcept {
    if (!budget) {
        return 0;
    }
    std::vector<llama_kv_cache *> caches;
    {
        std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
        auto it = g_spill_registry.find(budget);
        if (it == g_spill_registry.end()) {
            return 0;
        }
        caches = it->second;
    }
    size_t total = 0;
    for (const llama_kv_cache * kv : caches) {
        if (kv && kv->has_ssd_backing()) {
            total += kv->ssd_active_bytes();
        }
    }
    return total;
}

bool llama_kv_cache::set_ssd_page_cache_allowed_for_budget(
        llama_kv_spill_budget * budget, bool allow, bool evict_on_disable) noexcept {
    if (!budget) {
        return false;
    }
    const bool prev_budget = budget->ssd_page_cache_allowed.exchange(allow, std::memory_order_acq_rel);
    bool any_changed = (prev_budget != allow);
    std::vector<llama_kv_cache *> caches;
    {
        std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
        auto it = g_spill_registry.find(budget);
        if (it != g_spill_registry.end()) {
            caches = it->second;
        }
    }
    for (const llama_kv_cache * kv : caches) {
        if (!kv || !kv->spill) {
            continue;
        }
        const bool ch = kv->spill->set_page_cache_allowed(allow);
        any_changed = any_changed || ch;
        if (!allow) {
            kv->reset_ssd_prefaulted();
            if (evict_on_disable && (ch || !kv->spill->is_clean_for_direct_read())) {
                kv->evict_ssd_pages(/*flush_dirty=*/true);
            }
        } else if (ch) {
            kv->prefault_ssd_active_pages();
        }
    }
    return any_changed;
}

void llama_kv_cache::evict_ssd_clean_pages_threadsafe_for_budget(const llama_kv_spill_budget * budget) noexcept {
    if (!budget) {
        return;
    }
    std::vector<std::shared_ptr<ssd::kv_backing>> backings;
    try {
        std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
        auto it = g_spill_registry.find(budget);
        if (it == g_spill_registry.end()) {
            return;
        }
        backings.reserve(it->second.size());
        for (const llama_kv_cache * kv : it->second) {
            if (kv && kv->spill) {
                backings.push_back(kv->spill);
            }
        }
    } catch (...) {
        return;
    }
    for (const auto & backing : backings) {
        backing->evict_pages(0, backing->size(), /*dirty=*/false);
    }
}

void llama_kv_cache::evict_ssd_pages_for_budget(const llama_kv_spill_budget * budget, bool flush_dirty) noexcept {
    if (!budget) {
        return;
    }
    std::vector<llama_kv_cache *> caches;
    {
        std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
        auto it = g_spill_registry.find(budget);
        if (it == g_spill_registry.end()) {
            return;
        }
        caches = it->second;
    }
    for (const llama_kv_cache * kv : caches) {
        if (kv && kv->has_ssd_backing()) {
            kv->evict_ssd_pages(flush_dirty);
        }
    }
}

std::shared_ptr<ssd::kv_backing> llama_kv_cache::find_ssd_backing_for_budget(
        const llama_kv_spill_budget * budget, const void * ptr, size_t nbytes, size_t * out_offset) noexcept {
    if (!budget || !ptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
    auto it = g_spill_registry.find(budget);
    if (it == g_spill_registry.end()) {
        return nullptr;
    }
    for (const llama_kv_cache * kv : it->second) {
        if (kv && kv->spill && kv->spill->contains(ptr, nbytes, out_offset)) {
            return kv->spill;
        }
    }
    return nullptr;
}

ggml_backend_kv_direct_reader llama_kv_cache::make_kv_direct_reader(const llama_kv_spill_budget * budget) noexcept {
    ggml_backend_kv_direct_reader reader{};
    if (!budget) {
        return reader;
    }
    reader.ctx = const_cast<llama_kv_spill_budget *>(budget);
    reader.owns_range = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        return find_ssd_backing_for_budget(b, ptr, nbytes, nullptr) != nullptr;
    };
    reader.is_direct_io = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        auto backing = find_ssd_backing_for_budget(b, ptr, nbytes, nullptr);
        return backing != nullptr && backing->is_direct_io();
    };
    reader.is_page_cache_allowed = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        if (!b || !b->ssd_page_cache_allowed.load(std::memory_order_acquire)) {
            return false;
        }
        auto backing = find_ssd_backing_for_budget(b, ptr, nbytes, nullptr);
        return backing != nullptr && backing->is_page_cache_allowed();
    };
    reader.read_range = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        size_t offset = 0;
        auto backing = find_ssd_backing_for_budget(b, src, nbytes, &offset);
        if (!backing) {
            return false;
        }
        return backing->read_direct(offset, dst, nbytes, already_flushed);
    };
    reader.begin_prefetch = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> uint64_t {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        size_t offset = 0;
        auto backing = find_ssd_backing_for_budget(b, src, nbytes, &offset);
        if (!backing) {
            return 0;
        }
        const uint64_t inner = backing->begin_read_direct(offset, dst, nbytes, already_flushed);
        if (inner == 0) {
            return 0;
        }
        uint64_t ext = g_next_kv_prefetch_token.fetch_add(1, std::memory_order_relaxed);
        if (ext == 0) {
            ext = g_next_kv_prefetch_token.fetch_add(1, std::memory_order_relaxed);
        }
        try {
            std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
            while (ext == 0 || g_pending_kv_prefetches.find(ext) != g_pending_kv_prefetches.end()) {
                ext = g_next_kv_prefetch_token.fetch_add(1, std::memory_order_relaxed);
            }
            g_pending_kv_prefetches.emplace(ext, pending_kv_prefetch{backing, inner});
            return ext;
        } catch (...) {
            (void) backing->wait_read_direct(inner);
            return 0;
        }
    };
    reader.wait_prefetch = [](void * ctx, uint64_t token) -> bool {
        (void) ctx;
        if (token == 0) {
            return false;
        }
        pending_kv_prefetch entry;
        {
            std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
            auto it = g_pending_kv_prefetches.find(token);
            if (it == g_pending_kv_prefetches.end()) {
                return false;
            }
            entry = std::move(it->second);
            g_pending_kv_prefetches.erase(it);
        }
        return entry.backing && entry.backing->wait_read_direct(entry.inner_token);
    };
    reader.flush_ranges = [](void * ctx, const void * const * ptrs, const size_t * sizes, size_t count, bool evict) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        if (!b || count == 0) {
            return true;
        }
        if (!ptrs || !sizes) {
            return false;
        }
        try {
            struct backing_batch {
                std::shared_ptr<ssd::kv_backing> backing;
                std::vector<ssd::kv_backing::byte_range> ranges;
            };
            std::vector<backing_batch> batches;
            {
                std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
                auto it = g_spill_registry.find(b);
                if (it == g_spill_registry.end()) {
                    return false;
                }
                for (size_t i = 0; i < count; ++i) {
                    if (sizes[i] == 0) {
                        continue;
                    }
                    if (!ptrs[i]) {
                        return false;
                    }
                    std::shared_ptr<ssd::kv_backing> found;
                    size_t off = 0;
                    for (const llama_kv_cache * kv : it->second) {
                        if (kv && kv->spill && kv->spill->contains(ptrs[i], sizes[i], &off)) {
                            found = kv->spill;
                            break;
                        }
                    }
                    if (!found) {
                        return false;
                    }
                    backing_batch * target = nullptr;
                    for (auto & batch : batches) {
                        if (batch.backing.get() == found.get()) {
                            target = &batch;
                            break;
                        }
                    }
                    if (!target) {
                        batches.push_back(backing_batch{ std::move(found), {} });
                        target = &batches.back();
                    }
                    target->ranges.push_back({ off, sizes[i] });
                }
            }
            bool all_ok = true;
            for (auto & batch : batches) {
                if (batch.backing->is_page_cache_allowed()) {
                    batch.backing->mark_mmap_dirty();
                    continue;
                }
                // Keep mark_clean = false so partial range flushes never clear an external dirty flag;
                // flush_all_dirty() / evict_ssd_pages(true) transition clean_for_direct_read false -> true.
                if (!batch.backing->flush_ranges(batch.ranges.data(), batch.ranges.size(), evict, /*mark_clean=*/false)) {
                    all_ok = false;
                }
            }
            return all_ok;
        } catch (...) {
            return false;
        }
    };
    reader.flush_all_dirty = [](void * ctx, bool force) -> bool {
        auto * b = static_cast<const llama_kv_spill_budget *>(ctx);
        if (!b) {
            return true;
        }
        try {
            std::vector<llama_kv_cache *> caches;
            {
                std::lock_guard<std::mutex> lock(g_spill_registry_mutex);
                auto it = g_spill_registry.find(b);
                if (it == g_spill_registry.end()) {
                    return true;
                }
                caches = it->second;
            }
            bool all_ok = true;
            for (const llama_kv_cache * kv : caches) {
                if (!kv || !kv->spill) {
                    continue;
                }
                if (kv->spill->is_page_cache_allowed()) {
                    kv->spill->mark_mmap_dirty();
                    // Return false when force == false so pass_pre_flushed stays false (ensuring
                    // any subsequent direct read flushes first) without tripping pass_flush_failed.
                    if (!force) {
                        all_ok = false;
                    }
                    continue;
                }
                if (!force && kv->spill->is_clean_for_direct_read()) {
                    continue;
                }
                kv->evict_ssd_pages(/*flush_dirty=*/true);
                if (!kv->spill->is_clean_for_direct_read()) {
                    all_ok = false;
                }
            }
            return all_ok;
        } catch (...) {
            return false;
        }
    };
    return reader;
}

bool llama_kv_cache::is_layer_quantized(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    return layers[ikv].quantized;
}

uint32_t llama_kv_cache::get_n_layers_quantized() const {
    uint32_t count = 0;
    for (const auto & layer : layers) {
        if (layer.quantized) {
            ++count;
        }
    }
    return count;
}

bool llama_kv_cache::get_can_dynamic_q8() const {
    return can_dynamic_q8();
}

ggml_type llama_kv_cache::get_layer_type_k(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    return layers[ikv].k->type;
}

ggml_type llama_kv_cache::get_layer_type_v(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    return layers[ikv].v ? layers[ikv].v->type : GGML_TYPE_COUNT;
}

bool llama_kv_cache::set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) {
    if (!budget || layers.empty()) {
        return true;
    }
    if (n_grow == 0) {
        // A fixed-size sub-cache (e.g. a small SWA window no larger than one growth step) stays resident.
        return size_max <= n_grow_default;
    }
    const uint64_t logical_size_max = uint64_t(size_max) * uint64_t(cell_ratio);
    const uint64_t logical_size     = uint64_t(get_size()) * uint64_t(cell_ratio);
    if (budget->resident_cells > 0 && budget->resident_cells >= logical_size_max) {
        return true;
    }
    if (cell_ratio == 1 && budget->resident_cells > 0 && budget->resident_cells < logical_size) {
        return false;
    }
    if (budget->host_spill && !budget->host_buft) {
        budget->host_buft = llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        if (!budget->host_buft) {
            budget->host_spill = false;
        }
    }
    if (!budget->host_spill && budget->spill_directory.empty() && !budget->dynamic_q8) {
        return false;
    }

    const size_t alignment = std::max(
        ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()),
        ssd::kv_backing::alignment());
    size_t total = 0;
    for (auto & layer : layers) {
        if (layer.k_store.buf) {
            const size_t bytes = ggml_nbytes(layer.k_store.t);
            if (bytes > SIZE_MAX - alignment - total) {
                return false;
            }
            const size_t slot = GGML_PAD(bytes, alignment);
            layer.ssd_k_offset     = total;
            layer.ssd_k_size       = bytes;
            layer.ssd_k_slot_bytes = slot;
            total += slot;
        }
        if (layer.v_store.buf) {
            const size_t bytes = ggml_nbytes(layer.v_store.t);
            if (bytes > SIZE_MAX - alignment - total) {
                return false;
            }
            const size_t slot = GGML_PAD(bytes, alignment);
            layer.ssd_v_offset     = total;
            layer.ssd_v_size       = bytes;
            layer.ssd_v_slot_bytes = slot;
            total += slot;
        }
    }
    ssd_total_bytes = total;
    if (spill_budget) {
        unregister_spill_cache(spill_budget.get(), this);
    }
    spill_budget = std::move(budget);
    register_spill_cache(spill_budget.get(), this);

    for (const auto & layer : layers) {
        if (layer.home_dev && !layer.home_is_host) {
            auto & stage = spill_budget->stage_row_bytes[layer.home_dev];
            const size_t logical_row = (layer.row_bytes + size_t(cell_ratio) - 1) / size_t(cell_ratio);
            stage = std::max(stage, logical_row);
        }
        budget_account(layer, kv_tier::RESIDENT, 0, layer.tier, layer.n_committed);
    }
    const uint32_t logical_active = uint32_t(std::min<uint64_t>(UINT32_MAX, logical_size));
    spill_budget->active_cells = std::max(spill_budget->active_cells, logical_active);
    return true;
}

std::map<ggml_backend_dev_t, size_t> llama_kv_cache::kv_stage_bytes() const {
    std::map<ggml_backend_dev_t, size_t> result;
    for (const auto & layer : layers) {
        const auto * k = layer.k_store.t;
        const auto * v = layer.v_store.t;
        auto * dev = ggml_backend_buft_get_device(layer.k_store.buft);
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            const size_t bytes = ggml_nbytes(k) + (v ? ggml_nbytes(v) : 0);
            result[dev] = std::max(result[dev], bytes);
        }
    }
    return result;
}

uint32_t llama_kv_cache::max_context_cells() const {
    uint32_t limit = UINT32_MAX;
    for (const auto & layer : layers) {
        for (const kv_store * store : { &layer.k_store, &layer.v_store }) {
            if (store->name.empty() || !store->t) {
                continue;
            }
            auto * dev = ggml_backend_buft_get_device(store->buft);
            const size_t max_bytes = ggml_backend_dev_shader_tensor_limit(dev);
            if (max_bytes == SIZE_MAX) {
                continue;
            }
            // SET_ROWS and attention kernels bind a layer's full K or V tensor (ne0 x size_max x n_stream).
            const size_t bytes_per_cell = ggml_row_size(store->type, store->ne0) * size_t(n_stream);
            if (bytes_per_cell == 0) {
                continue;
            }
            const uint64_t cells = max_bytes / bytes_per_cell;
            limit = std::min<uint32_t>(limit, cells > UINT32_MAX ? UINT32_MAX : uint32_t(cells));
        }
    }
    return limit;
}

bool llama_kv_cache::compress_layers_to_q8(const std::vector<size_t> & idxs, bool restoring) {
    if (!spill_budget || !can_dynamic_q8() || idxs.empty()) {
        return false;
    }

    std::vector<size_t> valid;
    valid.reserve(idxs.size());
    for (size_t idx : idxs) {
        if (idx >= layers.size()) {
            continue;
        }
        const kv_layer & layer = layers[idx];
        if (layer.tier == kv_tier::RESIDENT && !layer.quantized && layer.k_store.buf && layer.v_store.buf) {
            valid.push_back(idx);
        }
    }
    if (valid.empty()) {
        return false;
    }

    if (spill_budget->synchronize) {
        spill_budget->synchronize(0);
    }

    const int64_t nrot_k = dynamic_nrot_k();
    const int64_t nrot_v = dynamic_nrot_v();
    int32_t fallback_spilled_delta = 0;
    size_t n_converted = 0;
    uint32_t log_cells = get_size();

    for (size_t idx : valid) {
        kv_layer & layer = layers[idx];
        const uint32_t layer_cells   = layer.n_committed;
        const size_t   old_row_bytes = layer.row_bytes;
        const size_t   new_row_bytes = layer_q8_row_bytes(layer);
        const int64_t  k_ne0         = layer.k_store.ne0;
        const int64_t  v_ne0         = layer.v_store.ne0;
        const size_t   k_row_q8      = ggml_row_size(GGML_TYPE_Q8_0, k_ne0);
        const size_t   v_row_q8      = ggml_row_size(GGML_TYPE_Q8_0, v_ne0);
        log_cells = std::max(log_cells, layer_cells);

        std::vector<uint8_t> host_k_q8(k_row_q8 * layer_cells);
        if (layer_cells > 0) {
            std::vector<ggml_fp16_t> tmp_f16(size_t(k_ne0) * layer_cells);
            ggml_backend_tensor_get(layer.k_store.t, tmp_f16.data(), 0, tmp_f16.size() * sizeof(ggml_fp16_t));
            convert_f16_to_hadamard_q8(tmp_f16.data(), host_k_q8.data(), layer_cells, k_ne0, nrot_k);
        }

        std::vector<uint8_t> host_v_q8(v_row_q8 * layer_cells);
        if (layer_cells > 0) {
            std::vector<ggml_fp16_t> tmp_f16(size_t(v_ne0) * layer_cells);
            ggml_backend_tensor_get(layer.v_store.t, tmp_f16.data(), 0, tmp_f16.size() * sizeof(ggml_fp16_t));
            convert_f16_to_hadamard_q8(tmp_f16.data(), host_v_q8.data(), layer_cells, v_ne0, nrot_v);
        }

        const ggml_backend_buffer_type_t k_home_buft = layer.k_store.buft;
        const ggml_backend_buffer_type_t v_home_buft = layer.v_store.buft;
        const std::string k_name = layer.k_store.name;
        const std::string v_name = layer.v_store.name;

        // Free the old F16 device buffers BEFORE allocating the ~47% smaller Q8_0 device buffers
        // so dynamic compression under tight VRAM never spikes peak device memory.
        layer.k_store.pin.clear();
        layer.k_store.buf.reset();
        layer.k_store.ctx.reset();
        layer.k_store.t = nullptr;
        layer.k_store.streams.clear();

        layer.v_store.pin.clear();
        layer.v_store.buf.reset();
        layer.v_store.ctx.reset();
        layer.v_store.t = nullptr;
        layer.v_store.streams.clear();

        auto make_q8_store = [&](kv_store & dst, ggml_backend_buffer_type_t home_buft,
                                 ggml_backend_buffer_type_t alloc_buft,
                                 int64_t ne0, const std::string & name,
                                 size_t row_q8, bool is_host_tier) -> bool {
            if (is_host_tier) {
                return alloc_host_store(dst, layer, home_buft, GGML_TYPE_Q8_0, ne0, name,
                                        layer_cells, /*zero_init=*/false);
            }
            dst = {};
            dst.buft = home_buft;
            dst.type = GGML_TYPE_Q8_0;
            dst.ne0  = ne0;
            dst.name = name;
            if (!alloc_tensor(dst, alloc_buft) || !llama_kv_set_committed(dst.buf.get(), row_q8 * layer_cells)) {
                dst = {};
                return false;
            }
            return true;
        };

        kv_store next_k;
        kv_store next_v;
        if (make_q8_store(next_k, k_home_buft, nullptr, k_ne0, k_name, k_row_q8, false) &&
            make_q8_store(next_v, v_home_buft, nullptr, v_ne0, v_name, v_row_q8, false)) {
            if (layer_cells > 0) {
                ggml_backend_tensor_set(next_k.t, host_k_q8.data(), 0, host_k_q8.size());
                ggml_backend_tensor_set(next_v.t, host_v_q8.data(), 0, host_v_q8.size());
            }
            layer.k_store = std::move(next_k);
            layer.v_store = std::move(next_v);
            rebind_layer_views(layer);
            budget_account_row_bytes(layer, kv_tier::RESIDENT, layer_cells, old_row_bytes,
                                     kv_tier::RESIDENT, layer_cells, new_row_bytes);
            layer.quantized = true;
            layer.row_bytes = new_row_bytes;
            ++n_converted;
            continue;
        }
        next_k = {};
        next_v = {};

        // Rare fallback if device reallocation failed under extreme fragmentation: preserve the
        // already-quantized host data in HOST RAM or SSD so no KV state is ever lost.
        bool placed_fallback = false;
        if (layer_can_host_spill(layer) && spill_budget->host_buft) {
            const size_t host_req = new_row_bytes * layer_cells;
            const auto alloc_host = [&] {
                if (!make_q8_store(next_k, k_home_buft, spill_budget->host_buft, k_ne0, k_name, k_row_q8, true) ||
                    !make_q8_store(next_v, v_home_buft, spill_budget->host_buft, v_ne0, v_name, v_row_q8, true)) {
                    next_k = {};
                    next_v = {};
                    return false;
                }
                return true;
            };
            if (commit ? commit(host_req, 0, restoring, alloc_host) : alloc_host()) {
                if (layer_cells > 0) {
                    std::memcpy(next_k.t->data, host_k_q8.data(), host_k_q8.size());
                    std::memcpy(next_v.t->data, host_v_q8.data(), host_v_q8.size());
                }
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, kv_tier::RESIDENT, layer_cells, old_row_bytes,
                                         kv_tier::HOST, layer_cells, new_row_bytes);
                layer.tier      = kv_tier::HOST;
                layer.quantized = true;
                layer.row_bytes = new_row_bytes;
                ++fallback_spilled_delta;
                ++n_converted;
                placed_fallback = true;
            }
        }
        if (!placed_fallback && can_ssd_spill() && ensure_ssd_backing()) {
            auto * base = static_cast<char *>(spill->data());
            const size_t k_ssd_bytes = k_row_q8 * size_t(size_max) * size_t(n_stream);
            const size_t v_ssd_bytes = v_row_q8 * size_t(size_max) * size_t(n_stream);
            GGML_ASSERT(k_ssd_bytes <= layer.ssd_k_size && v_ssd_bytes <= layer.ssd_v_size);
            ggml_backend_buffer_ptr ssd_k_buf(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_k_offset, k_ssd_bytes));
            ggml_backend_buffer_ptr ssd_v_buf(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_v_offset, v_ssd_bytes));
            if (ssd_k_buf && ssd_v_buf) {
                ggml_backend_buffer_set_usage(ssd_k_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                ggml_backend_buffer_set_usage(ssd_v_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                if (layer_cells > 0) {
                    if (!spill->write_direct(layer.ssd_k_offset, host_k_q8.data(), host_k_q8.size())) {
                        std::memcpy(base + layer.ssd_k_offset, host_k_q8.data(), host_k_q8.size());
                        spill->evict_pages(layer.ssd_k_offset, layer.ssd_k_slot_bytes, /*dirty=*/true);
                    }
                    if (!spill->write_direct(layer.ssd_v_offset, host_v_q8.data(), host_v_q8.size())) {
                        std::memcpy(base + layer.ssd_v_offset, host_v_q8.data(), host_v_q8.size());
                        spill->evict_pages(layer.ssd_v_offset, layer.ssd_v_slot_bytes, /*dirty=*/true);
                    }
                }
                spill->evict_pages(layer.ssd_k_offset, layer.ssd_k_slot_bytes, /*dirty=*/false);
                spill->evict_pages(layer.ssd_v_offset, layer.ssd_v_slot_bytes, /*dirty=*/false);
                layer.k_store.buft = k_home_buft;
                layer.k_store.ne0  = k_ne0;
                layer.k_store.name = k_name;
                layer.v_store.buft = v_home_buft;
                layer.v_store.ne0  = v_ne0;
                layer.v_store.name = v_name;
                rebuild_store_ssd(layer.k_store, GGML_TYPE_Q8_0, base + layer.ssd_k_offset, ssd_k_buf);
                rebuild_store_ssd(layer.v_store, GGML_TYPE_Q8_0, base + layer.ssd_v_offset, ssd_v_buf);
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, kv_tier::RESIDENT, layer_cells, old_row_bytes,
                                         kv_tier::SSD, 0, new_row_bytes);
                layer.tier        = kv_tier::SSD;
                layer.n_committed = 0;
                layer.quantized   = true;
                layer.row_bytes   = new_row_bytes;
                ++fallback_spilled_delta;
                ++n_converted;
                placed_fallback = true;
            }
        }
        if (!placed_fallback) {
            throw std::runtime_error("failed to reallocate kv layer after dynamic Q8_0 compression");
        }
    }

    if (fallback_spilled_delta != 0 && spill_budget->synchronize) {
        spill_budget->synchronize(fallback_spilled_delta);
    }
    ensure_attn_rot(/*want_k=*/true, /*want_v=*/true);
    ++generation;
    LLAMA_LOG_INFO("[ssd_kv_tier] cells=%u resident=%u host=%u ssd=%u q8=%u\n",
            log_cells,
            get_n_layers_in_tier(kv_tier::RESIDENT),
            get_n_layers_in_tier(kv_tier::HOST),
            get_n_layers_in_tier(kv_tier::SSD),
            get_n_layers_quantized());
    return n_converted > 0;
}

void llama_kv_cache::restore_dynamic_q8_layers(bool zero_data) {
    (void) zero_data; // commit_cells() zeroes newly allocated RESIDENT/HOST stores; clear(true) zeroes SSD stores.
    std::vector<size_t> q8_idxs;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].quantized) {
            q8_idxs.push_back(i);
        }
    }
    if (q8_idxs.empty()) {
        return;
    }

    // Restore in tier + promotion order (RESIDENT before HOST before SSD, shared layers first,
    // lower index first) so hotter layers take priority for lossless F16 and monotonicity holds.
    auto tier_rank = [](kv_tier t) -> int {
        switch (t) {
            case kv_tier::RESIDENT: return 0;
            case kv_tier::HOST:     return 1;
            case kv_tier::SSD:      return 2;
        }
        return 3;
    };
    std::sort(q8_idxs.begin(), q8_idxs.end(), [&](size_t a, size_t b) {
        const int ra = tier_rank(layers[a].tier);
        const int rb = tier_rank(layers[b].tier);
        if (ra != rb) {
            return ra < rb;
        }
        if (layers[a].reuse_count != layers[b].reuse_count) {
            return layers[a].reuse_count > layers[b].reuse_count;
        }
        return a < b;
    });

    if (spill_budget && spill_budget->synchronize) {
        spill_budget->synchronize(0);
    }

    const uint32_t cur_n = get_size();
    bool any_restored = false;
    bool any_resident_kept_q8 = false;
    bool host_f16_failed = false;
    int32_t spilled_delta = 0;
    std::vector<ggml_backend_dev_t> dev_f16_failed;
    auto is_dev_f16_failed = [&](ggml_backend_dev_t dev) {
        return std::find(dev_f16_failed.begin(), dev_f16_failed.end(), dev) != dev_f16_failed.end();
    };

    auto make_store_cells = [&](kv_store & dst, ggml_backend_buffer_type_t home_buft,
                                ggml_backend_buffer_type_t alloc_buft,
                                ggml_type type, int64_t ne0, const std::string & name,
                                const kv_layer & layer, uint32_t cells, bool is_host_tier) -> bool {
        if (is_host_tier) {
            return alloc_host_store(dst, layer, home_buft, type, ne0, name,
                                    cells, /*zero_init=*/true);
        }
        dst = {};
        dst.buft = home_buft;
        dst.type = type;
        dst.ne0  = ne0;
        dst.name = name;
        if (!alloc_tensor(dst, alloc_buft) || !commit_cells(dst, 0, cells, false)) {
            dst = {};
            return false;
        }
        return true;
    };
    auto make_f16_store = [&](kv_store & dst, ggml_backend_buffer_type_t home_buft,
                              ggml_backend_buffer_type_t alloc_buft,
                              ggml_type type, int64_t ne0, const std::string & name,
                              const kv_layer & layer, bool is_host_tier) -> bool {
        return make_store_cells(dst, home_buft, alloc_buft, type, ne0, name, layer, cur_n, is_host_tier);
    };

    for (size_t idx : q8_idxs) {
        kv_layer & layer = layers[idx];
        const kv_tier  old_tier = layer.tier;
        const uint32_t old_c    = layer.n_committed;
        const size_t   old_row  = layer.row_bytes;
        const size_t   new_row  = layer_f16_row_bytes(layer);
        const int64_t  k_ne0    = layer.k_store.ne0;
        const int64_t  v_ne0    = layer.v_store.ne0;
        const ggml_backend_buffer_type_t k_home_buft = layer.k_store.buft;
        const ggml_backend_buffer_type_t v_home_buft = layer.v_store.buft;
        const std::string k_name = layer.k_store.name;
        const std::string v_name = layer.v_store.name;

        auto fits_resident_f16 = [&]() -> bool {
            if (!spill_budget) {
                return true;
            }
            if (!layer.home_is_host && layer.home_dev) {
                const auto lim_it = spill_budget->device_limit.find(layer.home_dev);
                if (lim_it != spill_budget->device_limit.end() && lim_it->second != SIZE_MAX) {
                    const uint32_t dev_sp = spill_budget->device_spilled_layers.count(layer.home_dev)
                        ? spill_budget->device_spilled_layers.at(layer.home_dev) : 0;
                    const uint32_t new_dev_sp = (old_tier != kv_tier::RESIDENT && dev_sp > 0) ? (dev_sp - 1) : dev_sp;
                    const size_t used = spill_budget->device_used.count(layer.home_dev)
                        ? spill_budget->device_used.at(layer.home_dev) : 0;
                    const auto q8_it = spill_budget->device_q8_limit.find(layer.home_dev);
                    const size_t full_cap = (q8_it != spill_budget->device_q8_limit.end())
                        ? std::min(lim_it->second, q8_it->second)
                        : lim_it->second;
                    bool clears_all_dev_spills = (new_dev_sp == 0);
                    if (!clears_all_dev_spills) {
                        // Mirror promote_layers(): if restoring every remaining spilled/Q8 layer on
                        // this device fits in full_cap with no staging reserve, allow the batch through.
                        uint32_t local_sp = 0;
                        size_t delta_all = 0;
                        for (const auto & other : layers) {
                            if (other.home_is_host || other.home_dev != layer.home_dev) {
                                continue;
                            }
                            if (other.tier != kv_tier::RESIDENT) {
                                ++local_sp;
                                delta_all += (other.quantized ? layer_f16_row_bytes(other) : other.row_bytes) * cur_n;
                            } else if (other.quantized) {
                                const size_t f16_b = layer_f16_row_bytes(other) * cur_n;
                                const size_t cur_b = other.row_bytes * other.n_committed;
                                if (f16_b > cur_b) {
                                    delta_all += f16_b - cur_b;
                                }
                            }
                        }
                        if (local_sp == dev_sp && used + delta_all <= full_cap) {
                            clears_all_dev_spills = true;
                        }
                    }
                    const size_t stage_res = clears_all_dev_spills ? 0 : device_stage_reserve(layer.home_dev, cur_n);
                    size_t cap = lim_it->second > stage_res ? lim_it->second - stage_res : 0;
                    if (q8_it != spill_budget->device_q8_limit.end()) {
                        cap = std::min(cap, q8_it->second);
                    }
                    const size_t old_dev = (old_tier == kv_tier::RESIDENT) ? old_row * old_c : 0;
                    if (used - old_dev + new_row * cur_n > cap) {
                        return false;
                    }
                }
            }
            if (layer.home_is_host || layer_is_shared(layer)) {
                const uint32_t new_total_sp = (old_tier != kv_tier::RESIDENT && spill_budget->total_spilled_layers > 0)
                    ? (spill_budget->total_spilled_layers - 1) : spill_budget->total_spilled_layers;
                const size_t full_host_cap = std::min(spill_budget->host_limit, spill_budget->host_q8_limit);
                bool clears_all_host_spills = (new_total_sp == 0);
                if (!clears_all_host_spills) {
                    uint32_t local_sp = 0;
                    size_t delta_all = 0;
                    for (const auto & other : layers) {
                        if (other.tier != kv_tier::RESIDENT) {
                            ++local_sp;
                        }
                        if (!other.home_is_host && !layer_is_shared(other)) {
                            continue;
                        }
                        if (other.tier == kv_tier::SSD) {
                            delta_all += (other.quantized ? layer_f16_row_bytes(other) : other.row_bytes) * cur_n;
                        } else if (other.quantized) {
                            const size_t f16_b = layer_f16_row_bytes(other) * cur_n;
                            const size_t cur_b = other.row_bytes * other.n_committed;
                            if (f16_b > cur_b) {
                                delta_all += f16_b - cur_b;
                            }
                        }
                    }
                    if (local_sp == spill_budget->total_spilled_layers &&
                            spill_budget->host_used + delta_all <= full_host_cap) {
                        clears_all_host_spills = true;
                    }
                }
                const size_t host_oh = clears_all_host_spills ? 0 : host_stage_reserve(cur_n);
                size_t host_cap = spill_budget->host_limit > host_oh ? spill_budget->host_limit - host_oh : 0;
                host_cap = std::min(host_cap, spill_budget->host_q8_limit);
                const size_t old_host = (old_tier == kv_tier::RESIDENT || old_tier == kv_tier::HOST) ? old_row * old_c : 0;
                if (spill_budget->host_used - old_host + new_row * cur_n > host_cap) {
                    return false;
                }
            }
            return true;
        };

        auto fits_host_f16 = [&]() -> bool {
            if (!layer_can_host_spill(layer) || !spill_budget || !spill_budget->host_buft) {
                return false;
            }
            const size_t host_oh = spill_budget->total_spilled_layers > 0
                ? host_stage_reserve(cur_n)
                : sizeof(float) * size_t(cur_n) * size_t(cell_ratio);
            const size_t host_cap = spill_budget->host_limit > host_oh ? spill_budget->host_limit - host_oh : 0;
            const size_t old_host = (old_tier == kv_tier::HOST) ? old_row * old_c : 0;
            return spill_budget->host_used - old_host + new_row * cur_n <= host_cap;
        };

        auto has_live_device_room = [&]() -> bool {
            if (layer.home_is_host || !layer.home_dev || layer_is_shared(layer)) {
                return true;
            }
            size_t dev_free  = 0;
            size_t dev_total = 0;
            ggml_backend_dev_memory(layer.home_dev, &dev_free, &dev_total);
            if (dev_total == 0) {
                return true;
            }
            const size_t old_dev = (old_tier == kv_tier::RESIDENT) ? old_row * old_c : 0;
            const size_t need    = new_row * cur_n;
            return dev_free >= need || old_dev >= need - dev_free;
        };

        // Restore Q8_0 in-place if F16 reallocation failed; when live VRAM/host budget tightened
        // right after releasing the old buffers (e.g. Vulkan WDDM VK_EXT_memory_budget dip), spill
        // the cleared empty layer down to HOST Q8_0 or SSD Q8_0 rather than aborting.
        auto fallback_keep_or_demote_q8 = [&]() -> void {
            kv_store next_k;
            kv_store next_v;
            const bool orig_is_host = (old_tier == kv_tier::HOST);
            ggml_backend_buffer_type_t orig_alloc_buft = orig_is_host ? spill_budget->host_buft : nullptr;
            if (make_store_cells(next_k, k_home_buft, orig_alloc_buft, GGML_TYPE_Q8_0, k_ne0, k_name, layer, old_c, orig_is_host) &&
                make_store_cells(next_v, v_home_buft, orig_alloc_buft, GGML_TYPE_Q8_0, v_ne0, v_name, layer, old_c, orig_is_host)) {
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                rebind_layer_views(layer);
                return;
            }
            next_k = {};
            next_v = {};

            auto try_host_q8 = [&]() -> bool {
                if (old_tier != kv_tier::RESIDENT || !layer_can_host_spill(layer) || !spill_budget || !spill_budget->host_buft) {
                    return false;
                }
                if (!make_store_cells(next_k, k_home_buft, spill_budget->host_buft, GGML_TYPE_Q8_0, k_ne0, k_name, layer, cur_n, true) ||
                    !make_store_cells(next_v, v_home_buft, spill_budget->host_buft, GGML_TYPE_Q8_0, v_ne0, v_name, layer, cur_n, true)) {
                    next_k = {};
                    next_v = {};
                    return false;
                }
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, old_tier, old_c, old_row,
                                         kv_tier::HOST, cur_n, old_row);
                layer.tier        = kv_tier::HOST;
                layer.n_committed = cur_n;
                layer.quantized   = true;
                layer.row_bytes   = old_row;
                ++spilled_delta;
                any_restored = true;
                return true;
            };

            auto fits_host_q8 = [&]() -> bool {
                if (!spill_budget) {
                    return true;
                }
                const size_t host_oh  = host_stage_reserve(cur_n);
                const size_t host_cap = spill_budget->host_limit > host_oh ? spill_budget->host_limit - host_oh : 0;
                return spill_budget->host_used + old_row * cur_n <= host_cap;
            };

            if (fits_host_q8() && try_host_q8()) {
                return;
            }

            if (can_ssd_spill() && ensure_ssd_backing()) {
                auto * base = static_cast<char *>(spill->data());
                const size_t k_row_q8    = ggml_row_size(GGML_TYPE_Q8_0, k_ne0);
                const size_t v_row_q8    = ggml_row_size(GGML_TYPE_Q8_0, v_ne0);
                const size_t k_ssd_bytes = k_row_q8 * size_t(size_max) * size_t(n_stream);
                const size_t v_ssd_bytes = v_row_q8 * size_t(size_max) * size_t(n_stream);
                GGML_ASSERT(k_ssd_bytes <= layer.ssd_k_size && v_ssd_bytes <= layer.ssd_v_size);
                ggml_backend_buffer_ptr ssd_k_buf(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_k_offset, k_ssd_bytes));
                ggml_backend_buffer_ptr ssd_v_buf(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_v_offset, v_ssd_bytes));
                if (ssd_k_buf && ssd_v_buf) {
                    ggml_backend_buffer_set_usage(ssd_k_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                    ggml_backend_buffer_set_usage(ssd_v_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                    if (zero_data && cur_n > 0) {
                        zero_ssd_range(layer.ssd_k_offset, k_row_q8 * size_t(cur_n) * size_t(n_stream), layer.ssd_k_slot_bytes);
                        zero_ssd_range(layer.ssd_v_offset, v_row_q8 * size_t(cur_n) * size_t(n_stream), layer.ssd_v_slot_bytes);
                    } else {
                        spill->evict_pages(layer.ssd_k_offset, layer.ssd_k_slot_bytes, /*dirty=*/false);
                        spill->evict_pages(layer.ssd_v_offset, layer.ssd_v_slot_bytes, /*dirty=*/false);
                    }
                    layer.k_store.buft = k_home_buft;
                    layer.k_store.ne0  = k_ne0;
                    layer.k_store.name = k_name;
                    layer.v_store.buft = v_home_buft;
                    layer.v_store.ne0  = v_ne0;
                    layer.v_store.name = v_name;
                    rebuild_store_ssd(layer.k_store, GGML_TYPE_Q8_0, base + layer.ssd_k_offset, ssd_k_buf);
                    rebuild_store_ssd(layer.v_store, GGML_TYPE_Q8_0, base + layer.ssd_v_offset, ssd_v_buf);
                    rebind_layer_views(layer);
                    budget_account_row_bytes(layer, old_tier, old_c, old_row,
                                             kv_tier::SSD, 0, old_row);
                    layer.tier        = kv_tier::SSD;
                    layer.n_committed = 0;
                    layer.quantized   = true;
                    layer.row_bytes   = old_row;
                    if (old_tier == kv_tier::RESIDENT) {
                        ++spilled_delta;
                    }
                    any_restored = true;
                    return;
                }
            }

            if (try_host_q8()) {
                return;
            }

            throw std::runtime_error("failed to reallocate kv layer during dynamic Q8_0 restore");
        };

        if (old_tier == kv_tier::RESIDENT) {
            if (is_dev_f16_failed(layer.home_dev) || !fits_resident_f16() || !has_live_device_room()) {
                // Keep RESIDENT Q8_0 until trim_cells shrinks cur_n rather than demoting off GPU.
                any_resident_kept_q8 = true;
                continue;
            }
            // Release Q8_0 device buffers first so we don't transiently hold Q8_0 + F16 simultaneously.
            layer.k_store.pin.clear();
            layer.k_store.buf.reset();
            layer.k_store.ctx.reset();
            layer.k_store.t = nullptr;
            layer.k_store.streams.clear();
            layer.v_store.pin.clear();
            layer.v_store.buf.reset();
            layer.v_store.ctx.reset();
            layer.v_store.t = nullptr;
            layer.v_store.streams.clear();

            kv_store next_k;
            kv_store next_v;
            if (make_f16_store(next_k, k_home_buft, nullptr, orig_type_k, k_ne0, k_name, layer, false) &&
                make_f16_store(next_v, v_home_buft, nullptr, orig_type_v, v_ne0, v_name, layer, false)) {
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, kv_tier::RESIDENT, old_c, old_row,
                                         kv_tier::RESIDENT, cur_n, new_row);
                layer.n_committed = cur_n;
                layer.quantized   = false;
                layer.row_bytes   = new_row;
                any_restored = true;
                continue;
            }
            next_k = {};
            next_v = {};
            dev_f16_failed.push_back(layer.home_dev);
            any_resident_kept_q8 = true;
            fallback_keep_or_demote_q8();
            continue;
        }

        // old_tier == kv_tier::HOST or kv_tier::SSD: try direct promotion to RESIDENT F16 first.
        // Never decompress an SSD layer to F16 in place while it stays on SSD — doing so doubles
        // NVMe bandwidth and GPU kv_stream staging VRAM (and breaks Q8_0 tier monotonicity).
        if (!is_dev_f16_failed(layer.home_dev) && fits_resident_f16() && has_live_device_room()) {
            kv_store next_k;
            kv_store next_v;
            if (make_f16_store(next_k, k_home_buft, nullptr, orig_type_k, k_ne0, k_name, layer, false) &&
                make_f16_store(next_v, v_home_buft, nullptr, orig_type_v, v_ne0, v_name, layer, false)) {
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                if (old_tier == kv_tier::SSD && spill) {
                    if (layer.ssd_k_slot_bytes > 0) {
                        spill->evict_pages(layer.ssd_k_offset, layer.ssd_k_slot_bytes, /*dirty=*/false);
                    }
                    if (layer.ssd_v_slot_bytes > 0) {
                        spill->evict_pages(layer.ssd_v_offset, layer.ssd_v_slot_bytes, /*dirty=*/false);
                    }
                }
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, old_tier, old_c, old_row,
                                         kv_tier::RESIDENT, cur_n, new_row);
                layer.tier        = kv_tier::RESIDENT;
                layer.n_committed = cur_n;
                layer.quantized   = false;
                layer.row_bytes   = new_row;
                --spilled_delta;
                any_restored = true;
                continue;
            }
            dev_f16_failed.push_back(layer.home_dev);
        }

        // Only expand HOST Q8_0 -> HOST F16 when no hotter RESIDENT layer stayed quantized and no
        // colder SSD layer remains spilled (preserving monotonic Q8_0 tiering and staging size).
        if (old_tier == kv_tier::HOST && !host_f16_failed && !any_resident_kept_q8 &&
                get_n_layers_in_tier(kv_tier::SSD) == 0 && fits_host_f16()) {
            layer.k_store.pin.clear();
            layer.k_store.buf.reset();
            layer.k_store.ctx.reset();
            layer.k_store.t = nullptr;
            layer.k_store.streams.clear();
            layer.v_store.pin.clear();
            layer.v_store.buf.reset();
            layer.v_store.ctx.reset();
            layer.v_store.t = nullptr;
            layer.v_store.streams.clear();

            kv_store next_k;
            kv_store next_v;
            if (make_f16_store(next_k, k_home_buft, spill_budget->host_buft, orig_type_k, k_ne0, k_name, layer, true) &&
                make_f16_store(next_v, v_home_buft, spill_budget->host_buft, orig_type_v, v_ne0, v_name, layer, true)) {
                layer.k_store = std::move(next_k);
                layer.v_store = std::move(next_v);
                rebind_layer_views(layer);
                budget_account_row_bytes(layer, kv_tier::HOST, old_c, old_row,
                                         kv_tier::HOST, cur_n, new_row);
                layer.n_committed = cur_n;
                layer.quantized   = false;
                layer.row_bytes   = new_row;
                any_restored = true;
                continue;
            }
            next_k = {};
            next_v = {};
            host_f16_failed = true;
            fallback_keep_or_demote_q8();
        }
        // Not enough room at cur_n to expand back to F16 yet; keep HOST Q8_0 until trim_cells shrinks cur_n.
    }

    if (spilled_delta != 0 && spill_budget && spill_budget->synchronize) {
        spill_budget->synchronize(spilled_delta);
    }
    if (!attn_rot_k && !attn_rot_v && get_n_layers_quantized() == 0) {
        release_attn_rot();
    }
    if (any_restored) {
        ++generation;
        maybe_release_ssd_backing();
        LLAMA_LOG_INFO("[ssd_kv_tier] cells=%u resident=%u host=%u ssd=%u q8=%u\n",
                cur_n,
                get_n_layers_in_tier(kv_tier::RESIDENT),
                get_n_layers_in_tier(kv_tier::HOST),
                get_n_layers_in_tier(kv_tier::SSD),
                get_n_layers_quantized());
    }
}

bool llama_kv_cache::apply_layer_moves(const std::vector<layer_move> & moves, uint32_t n_old, uint32_t n_target,
                                       bool restoring, bool allow_ssd_fallback) {
    if (!spill_budget || moves.empty()) {
        return true;
    }

    struct prepared_move {
        size_t idx = 0;
        kv_tier target = kv_tier::RESIDENT;
        bool quantize = false;
        kv_store next_k;
        kv_store next_v;
        ggml_backend_buffer_ptr ssd_k_buf;
        ggml_backend_buffer_ptr ssd_v_buf;
    };

    const uint32_t copy_cells = std::min(n_old, n_target);
    const size_t   plan_align = ssd::kv_backing::alignment();
    const uint32_t plan_cells = (n_grow == 0) ? size_max : n_target;
    const size_t   plan_streams = size_t(std::max<uint32_t>(1u, n_stream));
    auto layer_planned_ssd_bytes = [&](const kv_layer & layer, ggml_type tk, ggml_type tv) -> size_t {
        size_t bytes = 0;
        if (layer.k_store.buf && layer.ssd_k_slot_bytes > 0) {
            const size_t kb = ggml_row_size(tk, layer.k_store.ne0) * size_t(plan_cells) * plan_streams;
            bytes += std::min(layer.ssd_k_slot_bytes, GGML_PAD(kb, plan_align));
        }
        if (layer.v_store.buf && layer.ssd_v_slot_bytes > 0) {
            const size_t vb = ggml_row_size(tv, layer.v_store.ne0) * size_t(plan_cells) * plan_streams;
            bytes += std::min(layer.ssd_v_slot_bytes, GGML_PAD(vb, plan_align));
        }
        return bytes;
    };
    size_t planned_ssd_active_bytes = 0;
    if (!spill && can_ssd_spill() && spill_budget->should_enable_ssd_page_cache &&
            !spill_budget->ssd_page_cache_allowed.load(std::memory_order_acquire)) {
        planned_ssd_active_bytes = ssd_active_bytes_for_budget(spill_budget.get());
        for (const auto & req : moves) {
            if (req.target != kv_tier::SSD) {
                continue;
            }
            const kv_layer & layer = layers[req.idx];
            const bool do_quant = req.quantize && !layer.quantized;
            const ggml_type tk = do_quant ? GGML_TYPE_Q8_0 : layer.k_store.type;
            const ggml_type tv = do_quant ? GGML_TYPE_Q8_0 : layer.v_store.type;
            planned_ssd_active_bytes += layer_planned_ssd_bytes(layer, tk, tv);
        }
    }
    std::vector<prepared_move> prepared;
    prepared.reserve(moves.size());
    bool all_ok = true;

    for (const auto & req : moves) {
        kv_layer & layer = layers[req.idx];
        const bool do_quant = req.quantize && !layer.quantized;
        if (layer.tier == req.target && !do_quant) {
            continue;
        }
        GGML_ASSERT(!(layer.tier == kv_tier::RESIDENT && req.target == kv_tier::RESIDENT && do_quant) &&
                    "in-place RESIDENT F16 -> RESIDENT Q8_0 uses compress_layers_to_q8");

        const ggml_type dst_type_k = do_quant ? GGML_TYPE_Q8_0 : layer.k_store.type;
        const ggml_type dst_type_v = do_quant ? GGML_TYPE_Q8_0 : layer.v_store.type;
        const size_t dst_row_bytes = ggml_row_size(dst_type_k, layer.k_store.ne0) +
            (layer.v_store.t ? ggml_row_size(dst_type_v, layer.v_store.ne0) : 0);

        kv_tier target = req.target;
        prepared_move entry;
        entry.idx      = req.idx;
        entry.quantize = do_quant;
        bool ready = false;

        if (target == kv_tier::HOST || target == kv_tier::RESIDENT) {
            const bool to_host = (target == kv_tier::HOST);
            ggml_backend_buffer_type_t alloc_buft = to_host ? spill_budget->host_buft : nullptr;
            if (!to_host || alloc_buft != nullptr) {
                const size_t host_req = (target == kv_tier::HOST || layer.home_is_host || layer_is_shared(layer))
                    ? dst_row_bytes * n_target : 0;
                const size_t dev_req  = (target == kv_tier::RESIDENT && !layer.home_is_host && layer.home_dev)
                    ? dst_row_bytes * n_target : 0;

                auto make_store = [&](const kv_store & src, kv_store & dst, ggml_type dst_type) {
                    if (!src.buf) {
                        return true;
                    }
                    if (to_host) {
                        // Defer host_pin registration until after spill_budget->synchronize() below.
                        return alloc_host_store(dst, layer, src.buft, dst_type, src.ne0, src.name,
                                                n_target, /*zero_init=*/false, /*defer_pin=*/true);
                    }
                    dst = {};
                    dst.buft = src.buft; // always preserve home growable buft
                    dst.type = dst_type;
                    dst.ne0  = src.ne0;
                    dst.name = src.name;
                    const size_t bytes = ggml_row_size(dst.type, dst.ne0) * n_target;
                    if (!alloc_tensor(dst, alloc_buft) || !llama_kv_set_committed(dst.buf.get(), bytes)) {
                        return false;
                    }
                    return true;
                };

                const auto allocate = [&] {
                    if (!make_store(layer.k_store, entry.next_k, dst_type_k) ||
                        !make_store(layer.v_store, entry.next_v, dst_type_v)) {
                        entry.next_k = {};
                        entry.next_v = {};
                        return false;
                    }
                    return true;
                };

                if (commit ? commit(host_req, dev_req, restoring && to_host, allocate) : allocate()) {
                    entry.target = target;
                    ready = true;
                } else if (to_host && allow_ssd_fallback && can_ssd_spill()) {
                    target = kv_tier::SSD;
                }
            } else if (allow_ssd_fallback && can_ssd_spill()) {
                target = kv_tier::SSD;
            }
        }

        if (!ready && target == kv_tier::SSD) {
            if (!spill && req.target != kv_tier::SSD) {
                if (planned_ssd_active_bytes == 0) {
                    planned_ssd_active_bytes = ssd_active_bytes_for_budget(spill_budget.get());
                }
                planned_ssd_active_bytes += layer_planned_ssd_bytes(layer, dst_type_k, dst_type_v);
            }
            if (ensure_ssd_backing(planned_ssd_active_bytes)) {
                auto * base = static_cast<char *>(spill->data());
                bool ok = true;
                if (layer.k_store.buf) {
                    const size_t k_ssd_bytes = ggml_row_size(dst_type_k, layer.k_store.ne0) * size_t(size_max) * size_t(n_stream);
                    GGML_ASSERT(k_ssd_bytes <= layer.ssd_k_size);
                    entry.ssd_k_buf.reset(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_k_offset, k_ssd_bytes));
                    ok = ok && entry.ssd_k_buf != nullptr;
                    if (ok) {
                        ggml_backend_buffer_set_usage(entry.ssd_k_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                    }
                }
                if (ok && layer.v_store.buf) {
                    const size_t v_ssd_bytes = ggml_row_size(dst_type_v, layer.v_store.ne0) * size_t(size_max) * size_t(n_stream);
                    GGML_ASSERT(v_ssd_bytes <= layer.ssd_v_size);
                    entry.ssd_v_buf.reset(ggml_backend_cpu_buffer_from_ptr(base + layer.ssd_v_offset, v_ssd_bytes));
                    ok = ok && entry.ssd_v_buf != nullptr;
                    if (ok) {
                        ggml_backend_buffer_set_usage(entry.ssd_v_buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
                    }
                }
                if (ok) {
                    entry.target = kv_tier::SSD;
                    ready = true;
                }
            }
        }

        if (ready) {
            prepared.push_back(std::move(entry));
        } else {
            all_ok = false;
        }
    }

    if (prepared.empty()) {
        return false;
    }

    int32_t spilled_delta = 0;
    for (const auto & entry : prepared) {
        const bool was_spilled = layers[entry.idx].tier != kv_tier::RESIDENT;
        const bool now_spilled = entry.target != kv_tier::RESIDENT;
        if (!was_spilled && now_spilled) {
            ++spilled_delta;
        } else if (was_spilled && !now_spilled) {
            --spilled_delta;
        }
    }
    if (spill_budget->synchronize) {
        spill_budget->synchronize(spilled_delta);
    }

    const int64_t nrot_k = dynamic_nrot_k();
    const int64_t nrot_v = dynamic_nrot_v();
    bool any_quantized = false;
    std::vector<ssd::kv_backing::byte_range> prefault_write;
    std::vector<std::pair<size_t *, size_t>> prefault_updates;

    for (auto & entry : prepared) {
        kv_layer & layer = layers[entry.idx];
        const kv_tier  old_tier      = layer.tier;
        const uint32_t old_committed = layer.n_committed;
        const size_t   old_row_bytes = layer.row_bytes;
        const size_t   new_row_bytes = entry.quantize ? layer_q8_row_bytes(layer) : old_row_bytes;

        if (entry.target == kv_tier::SSD) {
            auto * base = static_cast<char *>(spill->data());
            bool rebuilt_ssd = false;
            auto rebind_ssd = [&](kv_store & store, size_t offset, size_t slot_bytes,
                                  ggml_backend_buffer_ptr & ssd_buf, int64_t nrot) {
                if (!store.buf) {
                    return;
                }
                if (entry.quantize) {
                    if (old_tier == kv_tier::SSD && max_stream_used() == 0) {
                        zero_ssd_range(offset, ggml_row_size(GGML_TYPE_Q8_0, store.ne0) * copy_cells, slot_bytes);
                    } else {
                        write_store_to_ssd(store, offset, slot_bytes, copy_cells, /*quantize=*/true, nrot);
                    }
                    rebuild_store_ssd(store, GGML_TYPE_Q8_0, base + offset, ssd_buf);
                    return;
                }
                write_store_to_ssd(store, offset, slot_bytes, copy_cells, /*quantize=*/false, 0);
                if (store.driver_pinned || store.t->ne[1] != size_max) {
                    rebuild_store_ssd(store, store.type, base + offset, ssd_buf);
                    rebuilt_ssd = true;
                    return;
                }
                store.t->buffer = nullptr;
                store.t->data   = nullptr;
                store.t->extra  = nullptr;
                GGML_ASSERT(ggml_backend_tensor_alloc(ssd_buf.get(), store.t, base + offset) == GGML_STATUS_SUCCESS);
                for (auto * view : store.streams) {
                    view->buffer = nullptr;
                    view->extra  = nullptr;
                    GGML_ASSERT(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);
                }
                store.pin.clear();
                store.buf = std::move(ssd_buf);
            };
            auto queue_tail_prefault = [&](const kv_store & store, size_t offset, size_t slot_bytes,
                                           size_t & prefaulted, bool reset_prev) {
                if (!store.buf || !spill || !spill->is_page_cache_allowed()) {
                    prefaulted = 0;
                    return;
                }
                if (old_tier != kv_tier::SSD || reset_prev) {
                    prefaulted = 0;
                }
                if (n_stream > 1 && copy_cells > 0) {
                    return;
                }
                const size_t backing_sz = spill->size();
                if (slot_bytes == 0 || offset >= backing_sz) {
                    return;
                }
                const size_t align = spill->page_alignment();
                const size_t clamped_slot = std::min(slot_bytes, backing_sz - offset);
                const size_t row = ggml_row_size(store.type, store.ne0);
                const size_t stream_stride = row * size_t(size_max);
                const uint32_t pf_cells = std::min(plan_cells, ssd_prefault_cell_cap);
                const size_t stream_active = std::min(clamped_slot, GGML_PAD(row * size_t(pf_cells), align));
                if (stream_active <= prefaulted) {
                    return;
                }
                const size_t copy_bytes = std::min(stream_active, row * size_t(copy_cells));
                const size_t w_start = std::max(prefaulted, copy_bytes);
                const uint32_t streams = std::max<uint32_t>(1u, n_stream);
                for (uint32_t s = 0; s < streams; ++s) {
                    const size_t s_rel = size_t(s) * stream_stride;
                    if (s_rel >= clamped_slot) {
                        break;
                    }
                    const size_t s_end = std::min(clamped_slot - s_rel, stream_active);
                    if (s_end > w_start) {
                        prefault_write.push_back({ offset + s_rel + w_start, s_end - w_start });
                    }
                }
                prefault_updates.emplace_back(&prefaulted, stream_active);
            };
            const bool zeroed_in_place = entry.quantize && old_tier == kv_tier::SSD && max_stream_used() == 0;
            rebind_ssd(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, entry.ssd_k_buf, nrot_k);
            rebind_ssd(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, entry.ssd_v_buf, nrot_v);
            queue_tail_prefault(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, layer.ssd_k_prefaulted, zeroed_in_place);
            queue_tail_prefault(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, layer.ssd_v_prefaulted, zeroed_in_place);
            if (entry.quantize || rebuilt_ssd) {
                rebind_layer_views(layer);
            }
            if (entry.quantize) {
                layer.quantized = true;
                layer.row_bytes = new_row_bytes;
                any_quantized = true;
            }
            budget_account_row_bytes(layer, old_tier, old_committed, old_row_bytes,
                                     kv_tier::SSD, 0, new_row_bytes);
            layer.tier = kv_tier::SSD;
            layer.n_committed = 0;
        } else if (entry.target == kv_tier::HOST) {
            auto move_to_host = [&](kv_store & store, size_t ssd_offset, size_t ssd_slot_bytes,
                                    kv_store & next, int64_t nrot) {
                if (!store.buf) {
                    return;
                }
                const size_t dst_row = ggml_row_size(next.type, next.ne0);
                uint32_t copied = copy_cells;
                if (old_tier == kv_tier::SSD && spill) {
                    if (!restoring && cells_emptied && max_stream_used() == 0) {
                        copied = 0;
                        spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/false);
                    } else {
                        read_ssd_to_store(store, ssd_offset, ssd_slot_bytes, next, copy_cells, entry.quantize, nrot);
                    }
                } else if (entry.quantize) {
                    if (copy_cells > 0) {
                        std::vector<ggml_fp16_t> tmp_f16(size_t(store.ne0) * copy_cells);
                        ggml_backend_tensor_get(store.t, tmp_f16.data(), 0, tmp_f16.size() * sizeof(ggml_fp16_t));
                        convert_f16_to_hadamard_q8(tmp_f16.data(), next.t->data, copy_cells, store.ne0, nrot);
                    }
                } else {
                    const size_t row = ggml_row_size(store.type, store.ne0);
                    ggml_backend_tensor_get(store.t, next.t->data, 0, row * copy_cells);
                }
                if (n_target > copied) {
                    ggml_backend_tensor_memset(next.t, 0, dst_row * copied, dst_row * (n_target - copied));
                }
                if (!next.driver_pinned && driver_pinned_host_buft(layer) == nullptr &&
                        layer_is_discrete(layer) && n_target > 0) {
                    next.pin.pin(layer.home_dev, ggml_backend_buffer_get_base(next.buf.get()),
                                 llama_kv_committed(next.buf.get()));
                }
                store = std::move(next);
            };
            move_to_host(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, entry.next_k, nrot_k);
            move_to_host(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, entry.next_v, nrot_v);
            rebind_layer_views(layer);
            if (entry.quantize) {
                layer.quantized = true;
                layer.row_bytes = new_row_bytes;
                any_quantized = true;
            }
            budget_account_row_bytes(layer, old_tier, old_committed, old_row_bytes,
                                     kv_tier::HOST, n_target, new_row_bytes);
            layer.tier = kv_tier::HOST;
            layer.n_committed = n_target;
            layer.ssd_k_prefaulted = 0;
            layer.ssd_v_prefaulted = 0;
        } else {
            auto move_to_resident = [&](kv_store & store, size_t ssd_offset, size_t ssd_slot_bytes, kv_store & next) {
                if (!store.buf) {
                    return;
                }
                const size_t row = ggml_row_size(store.type, store.ne0);
                uint32_t copied = copy_cells;
                if (old_tier == kv_tier::SSD && spill) {
                    if (!restoring && cells_emptied && max_stream_used() == 0) {
                        copied = 0;
                        spill->evict_pages(ssd_offset, ssd_slot_bytes, /*dirty=*/false);
                    } else {
                        read_ssd_to_store(store, ssd_offset, ssd_slot_bytes, next, copy_cells, /*quantize=*/false, 0);
                    }
                } else {
                    ggml_backend_tensor_set(next.t, store.t->data, 0, row * copy_cells);
                }
                if (n_target > copied) {
                    ggml_backend_tensor_memset(next.t, 0, row * copied, row * (n_target - copied));
                }
                store = std::move(next);
            };
            move_to_resident(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, entry.next_k);
            move_to_resident(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, entry.next_v);
            rebind_layer_views(layer);
            budget_account_row_bytes(layer, old_tier, old_committed, old_row_bytes,
                                     kv_tier::RESIDENT, n_target, new_row_bytes);
            layer.tier = kv_tier::RESIDENT;
            layer.n_committed = n_target;
            layer.ssd_k_prefaulted = 0;
            layer.ssd_v_prefaulted = 0;
        }
    }

    if (spill && spill->is_page_cache_allowed()) {
        if (!prefault_write.empty()) {
            spill->prefault_ranges(prefault_write.data(), prefault_write.size(), /*writable=*/true);
        }
        if (spill->is_page_cache_allowed()) {
            for (const auto & [dst, val] : prefault_updates) {
                *dst = val;
            }
        }
    }
    if (any_quantized) {
        ensure_attn_rot(/*want_k=*/true, /*want_v=*/true);
    }
    ++generation;
    maybe_release_ssd_backing();
    LLAMA_LOG_INFO("[ssd_kv_tier] cells=%u resident=%u host=%u ssd=%u q8=%u\n",
            n_target,
            get_n_layers_in_tier(kv_tier::RESIDENT),
            get_n_layers_in_tier(kv_tier::HOST),
            get_n_layers_in_tier(kv_tier::SSD),
            get_n_layers_quantized());
    return all_ok;
}

void llama_kv_cache::plan_and_apply_spills(uint32_t n_old, uint32_t n, bool restoring) {
    if (!spill_budget || layers.empty()) {
        return;
    }

    // Eviction order within a tier: non-shared layers first (reuse_count == 1), then highest index first
    // so lower layers stay contiguously resident (and lossless F16 longest).
    auto eviction_order = [&](const std::vector<size_t> & indices) {
        std::vector<size_t> sorted = indices;
        std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
            if (layers[a].reuse_count != layers[b].reuse_count) {
                return layers[a].reuse_count < layers[b].reuse_count;
            }
            return a > b;
        });
        return sorted;
    };

    // Track projected memory usage at `n` cells across devices and host while planning moves.
    size_t proj_host = spill_budget->host_used;
    std::map<ggml_backend_dev_t, size_t> proj_dev = spill_budget->device_used;
    std::map<ggml_backend_dev_t, uint32_t> proj_dev_spilled = spill_budget->device_spilled_layers;
    uint32_t proj_total_spilled = spill_budget->total_spilled_layers;

    for (const auto & layer : layers) {
        if (layer.tier == kv_tier::SSD || n <= layer.n_committed) {
            continue;
        }
        const uint32_t delta = n - layer.n_committed;
        proj_host += layer_host_bytes(layer, layer.tier, delta);
        if (layer.home_dev && !layer.home_is_host) {
            proj_dev[layer.home_dev] += layer_device_bytes(layer, layer.tier, delta);
        }
    }

    auto current_host_overhead = [&](ggml_backend_dev_t extra_shared_dev = nullptr) -> size_t {
        if (proj_total_spilled == 0 && extra_shared_dev == nullptr) {
            return 0;
        }
        size_t bytes = sizeof(float) * size_t(n) * size_t(cell_ratio);
        for (const auto & [dev, shared] : spill_budget->device_shared) {
            if (!shared) {
                continue;
            }
            const uint32_t sp = proj_dev_spilled.count(dev) ? proj_dev_spilled.at(dev) : 0;
            if (sp > 0 || dev == extra_shared_dev) {
                bytes += device_stage_reserve(dev, n);
            }
        }
        return bytes;
    };

    std::vector<kv_tier> planned_tier(layers.size());
    std::vector<bool>    planned_q8(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        planned_tier[i] = layers[i].tier;
        planned_q8[i]   = layers[i].quantized;
    }

    auto planned_row_bytes = [&](size_t idx) -> size_t {
        return (planned_q8[idx] && !layers[idx].quantized) ? layer_q8_row_bytes(layers[idx]) : layers[idx].row_bytes;
    };

    const bool dyn_q8 = can_dynamic_q8();

    // Phase 1: Per-device VRAM limits for non-host GPU devices.
    //   Phase 1a: Compress RESIDENT F16 -> RESIDENT Q8_0 (+Hadamard) first (keeps layers on GPU, no staging reserve).
    //   Phase 1b: Spill remaining VRAM overflow to HOST / SSD only if still over budget.
    std::vector<ggml_backend_dev_t> gpu_devs;
    for (const auto & layer : layers) {
        if (!layer.home_is_host && layer.home_dev &&
                std::find(gpu_devs.begin(), gpu_devs.end(), layer.home_dev) == gpu_devs.end()) {
            gpu_devs.push_back(layer.home_dev);
        }
    }

    for (ggml_backend_dev_t dev : gpu_devs) {
        const auto lim_it = spill_budget->device_limit.find(dev);
        if (lim_it == spill_budget->device_limit.end() || lim_it->second == SIZE_MAX) {
            continue;
        }
        const size_t limit_dev = lim_it->second;
        const uint32_t dev_sp = proj_dev_spilled.count(dev) ? proj_dev_spilled.at(dev) : 0;
        const size_t stage_res = device_stage_reserve(dev, n);

        // Phase 1a: Dynamic VRAM F16 -> VRAM Q8_0 (when dev_sp == 0, full limit_dev is available without staging;
        // if device_q8_limit sets a tighter soft ceiling to protect hot expert/dense caches, compress proactively
        // while leaving hard Host/SSD spill in Phase 1b governed by the full limit_dev).
        const size_t base_compress_cap = (dev_sp == 0)
            ? limit_dev
            : (limit_dev > stage_res ? limit_dev - stage_res : 0);
        const auto q8_it = spill_budget->device_q8_limit.find(dev);
        const size_t compress_cap = (q8_it != spill_budget->device_q8_limit.end())
            ? std::min(base_compress_cap, q8_it->second)
            : base_compress_cap;
        if (dyn_q8 && proj_dev[dev] > compress_cap) {
            std::vector<size_t> f16_candidates;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (planned_tier[i] == kv_tier::RESIDENT && !planned_q8[i] && layers[i].home_dev == dev) {
                    f16_candidates.push_back(i);
                }
            }
            for (size_t idx : eviction_order(f16_candidates)) {
                if (proj_dev[dev] <= compress_cap) {
                    break;
                }
                const kv_layer & layer = layers[idx];
                const size_t old_bytes = layer.row_bytes * n;
                const size_t new_bytes = layer_q8_row_bytes(layer) * n;
                const size_t saved = old_bytes - new_bytes;
                planned_q8[idx] = true;
                GGML_ASSERT(proj_dev[dev] >= saved);
                proj_dev[dev] -= saved;
                if (layer_is_shared(layer)) {
                    GGML_ASSERT(proj_host >= saved);
                    proj_host -= saved;
                }
            }
        }

        // Phase 1b: Spill overflow layers to HOST / SSD only if VRAM still exceeds budget.
        const size_t cap_dev = (dev_sp == 0 && proj_dev[dev] <= limit_dev)
            ? limit_dev
            : (limit_dev > stage_res ? limit_dev - stage_res : 0);
        if (proj_dev[dev] <= cap_dev) {
            continue;
        }

        std::vector<size_t> candidates;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (planned_tier[i] == kv_tier::RESIDENT && layers[i].home_dev == dev) {
                candidates.push_back(i);
            }
        }
        for (size_t idx : eviction_order(candidates)) {
            if (proj_dev[dev] <= cap_dev) {
                break;
            }
            const kv_layer & layer = layers[idx];
            const size_t bytes_at_n = planned_row_bytes(idx) * n;
            kv_tier target = kv_tier::RESIDENT;
            if (layer_can_host_spill(layer)) {
                // Tentatively place VRAM overflow in Host RAM; Phase 2 then evicts the highest-index
                // HOST layers to SSD so tier residency stays monotonic (RESIDENT < HOST < SSD).
                target = kv_tier::HOST;
            } else if (can_ssd_spill()) {
                target = kv_tier::SSD;
            }
            if (target == kv_tier::RESIDENT) {
                break;
            }

            planned_tier[idx] = target;
            GGML_ASSERT(proj_dev[dev] >= bytes_at_n);
            proj_dev[dev] -= bytes_at_n;
            if (layer_is_shared(layer)) {
                // Moving a shared-memory GPU layer to SSD also frees its host memory.
                GGML_ASSERT(proj_host >= bytes_at_n);
                proj_host -= bytes_at_n;
            } else if (target == kv_tier::HOST) {
                proj_host += bytes_at_n;
            }
            ++proj_dev_spilled[dev];
            ++proj_total_spilled;
        }
    }

    // Phase 2: Host RAM limit (Unified Memory / CPU / Host-spilled discrete layers).
    //   Phase 2a: Compress CPU / shared-GPU RESIDENT F16 -> RESIDENT Q8_0 before spilling to SSD.
    //   Phase 2b: Evict HOST layers first, then CPU / shared-GPU RESIDENT layers to SSD.
    {
        const size_t limit_host = spill_budget->host_limit;
        auto host_cap_for = [&](bool will_spill, ggml_backend_dev_t extra_shared_dev = nullptr) -> size_t {
            if (!will_spill && proj_total_spilled == 0) {
                return limit_host;
            }
            const size_t overhead = proj_total_spilled > 0
                ? current_host_overhead(extra_shared_dev)
                : (sizeof(float) * size_t(n) * size_t(cell_ratio) +
                   (extra_shared_dev ? device_stage_reserve(extra_shared_dev, n) : 0));
            return limit_host > overhead ? limit_host - overhead : 0;
        };

        // Phase 2a: Compress resident host-backed / unified-memory layers from F16 -> Q8_0 first
        // (respecting host_q8_limit when MoE expert caches compete for unified/host memory).
        const size_t host_compress_cap = std::min(host_cap_for(false), spill_budget->host_q8_limit);
        if (dyn_q8 && proj_host > host_compress_cap) {
            std::vector<size_t> f16_host_candidates;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (planned_tier[i] == kv_tier::RESIDENT && !planned_q8[i] &&
                        (layers[i].home_is_host || layer_is_shared(layers[i]))) {
                    f16_host_candidates.push_back(i);
                }
            }
            for (size_t idx : eviction_order(f16_host_candidates)) {
                if (proj_host <= host_compress_cap) {
                    break;
                }
                const kv_layer & layer = layers[idx];
                const size_t old_bytes = layer.row_bytes * n;
                const size_t new_bytes = layer_q8_row_bytes(layer) * n;
                const size_t saved = old_bytes - new_bytes;
                planned_q8[idx] = true;
                GGML_ASSERT(proj_host >= saved);
                proj_host -= saved;
                if (layer.home_dev && !layer.home_is_host) {
                    GGML_ASSERT(proj_dev[layer.home_dev] >= saved);
                    proj_dev[layer.home_dev] -= saved;
                }
            }
        }

        // Phase 2b: SSD spill only if Host RAM is still over budget.
        if (can_ssd_spill() && proj_host > host_cap_for(false)) {
            std::vector<size_t> host_candidates;
            std::vector<size_t> resident_candidates;
            for (size_t i = 0; i < layers.size(); ++i) {
                if (planned_tier[i] == kv_tier::HOST) {
                    host_candidates.push_back(i);
                } else if (planned_tier[i] == kv_tier::RESIDENT && (layers[i].home_is_host || layer_is_shared(layers[i]))) {
                    resident_candidates.push_back(i);
                }
            }

            // First evict HOST-tier layers (already off GPU; moving HOST -> SSD adds no GPU staging splits).
            for (size_t idx : eviction_order(host_candidates)) {
                if (proj_host <= host_cap_for(true)) {
                    break;
                }
                const size_t bytes_at_n = planned_row_bytes(idx) * n;
                planned_tier[idx] = kv_tier::SSD;
                if (dyn_q8) {
                    planned_q8[idx] = true;
                }
                GGML_ASSERT(proj_host >= bytes_at_n);
                proj_host -= bytes_at_n;
            }

            // Next evict CPU / shared-memory RESIDENT layers if Host RAM is still over budget.
            for (size_t idx : eviction_order(resident_candidates)) {
                const kv_layer & layer = layers[idx];
                ggml_backend_dev_t extra_shared = layer_is_shared(layer) ? layer.home_dev : nullptr;
                if (proj_host <= host_cap_for(true, extra_shared)) {
                    break;
                }
                const size_t bytes_at_n = planned_row_bytes(idx) * n;
                planned_tier[idx] = kv_tier::SSD;
                if (dyn_q8) {
                    planned_q8[idx] = true;
                }
                GGML_ASSERT(proj_host >= bytes_at_n);
                proj_host -= bytes_at_n;
                if (layer.home_dev && !layer.home_is_host) {
                    GGML_ASSERT(proj_dev[layer.home_dev] >= bytes_at_n);
                    proj_dev[layer.home_dev] -= bytes_at_n;
                    ++proj_dev_spilled[layer.home_dev];
                }
                ++proj_total_spilled;
            }
        }
    }

    // Preserve dynamic Q8_0 tier monotonicity (RESIDENT F16 > RESIDENT Q8_0 > HOST Q8_0 > SSD Q8_0):
    // once any layer is quantized or on SSD, compress any pre-existing F16 spilled layers in place so
    // stale F16 layers on SSD/HOST cannot double NVMe traffic or GPU kv_stream staging VRAM.
    if (dyn_q8) {
        bool any_q8_or_ssd = false;
        bool any_res_q8    = false;
        bool any_ssd       = false;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (planned_q8[i]) {
                any_q8_or_ssd = true;
                if (planned_tier[i] == kv_tier::RESIDENT) {
                    any_res_q8 = true;
                }
            }
            if (planned_tier[i] == kv_tier::SSD) {
                any_q8_or_ssd = true;
                any_ssd = true;
            }
        }
        if (any_q8_or_ssd) {
            for (size_t i = 0; i < layers.size(); ++i) {
                if (planned_q8[i]) {
                    continue;
                }
                if (planned_tier[i] == kv_tier::SSD ||
                        (planned_tier[i] == kv_tier::HOST && (any_res_q8 || any_ssd))) {
                    planned_q8[i] = true;
                }
            }
        }
    }

    // Execution order:
    //   1. SSD moves first (frees Host RAM / VRAM immediately, converting directly F16 -> SSD Q8_0 if needed).
    //   2. In-place RESIDENT F16 -> RESIDENT Q8_0 (frees ~47% VRAM / UMA RAM immediately).
    //   3. HOST moves last (takes only half as much Host RAM when quantizing F16 -> HOST Q8_0).
    std::vector<layer_move> ssd_moves;
    std::vector<size_t>     q8_resident_idxs;
    std::vector<layer_move> host_moves;
    for (size_t i = 0; i < layers.size(); ++i) {
        const bool need_q8 = planned_q8[i] && !layers[i].quantized;
        if (planned_tier[i] == layers[i].tier) {
            if (need_q8) {
                if (layers[i].tier == kv_tier::RESIDENT) {
                    q8_resident_idxs.push_back(i);
                } else if (layers[i].tier == kv_tier::SSD) {
                    ssd_moves.push_back({i, kv_tier::SSD, true});
                } else {
                    host_moves.push_back({i, kv_tier::HOST, true});
                }
            }
            continue;
        }
        if (planned_tier[i] == kv_tier::SSD) {
            ssd_moves.push_back({i, kv_tier::SSD, need_q8});
        } else {
            host_moves.push_back({i, planned_tier[i], need_q8});
        }
    }
    if (!ssd_moves.empty()) {
        (void) apply_layer_moves(ssd_moves, n_old, n, restoring, /*allow_ssd_fallback=*/true);
    }
    if (!q8_resident_idxs.empty()) {
        (void) compress_layers_to_q8(q8_resident_idxs, restoring);
    }
    if (!host_moves.empty()) {
        (void) apply_layer_moves(host_moves, n_old, n, restoring, /*allow_ssd_fallback=*/true);
    }
}

bool llama_kv_cache::spill_one_reactive(uint32_t n_old, uint32_t n, bool restoring, bool prefer_device, bool allow_host_to_ssd) {
    if (!spill_budget) {
        return false;
    }

    auto pick_victim = [&](const std::function<bool(const kv_layer &)> & pred) -> size_t {
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!pred(layers[i])) {
                continue;
            }
            if (best == SIZE_MAX ||
                layers[i].reuse_count < layers[best].reuse_count ||
                (layers[i].reuse_count == layers[best].reuse_count && i > best)) {
                best = i;
            }
        }
        return best;
    };

    // Tier 1 -> Tier 2 first: compress one eligible RESIDENT F16 layer in-place to RESIDENT Q8_0
    // before spilling any layer off GPU / RAM.
    if (can_dynamic_q8()) {
        const size_t idx = prefer_device
            ? pick_victim([](const kv_layer & l) {
                return l.tier == kv_tier::RESIDENT && !l.quantized && !l.home_is_host;
            })
            : pick_victim([&](const kv_layer & l) {
                return l.tier == kv_tier::RESIDENT && !l.quantized && (l.home_is_host || layer_is_shared(l));
            });
        if (idx != SIZE_MAX && compress_layers_to_q8({idx}, restoring)) {
            return true;
        }
    }

    if (prefer_device) {
        const size_t idx = pick_victim([&](const kv_layer & l) {
            return l.tier == kv_tier::RESIDENT && (layer_can_host_spill(l) || (can_ssd_spill() && !l.home_is_host));
        });
        if (idx != SIZE_MAX) {
            const kv_tier target = layer_can_host_spill(layers[idx]) ? kv_tier::HOST : kv_tier::SSD;
            const bool need_q8 = can_dynamic_q8() && !layers[idx].quantized;
            if (apply_layer_moves({{idx, target, need_q8}}, n_old, n, restoring, /*allow_ssd_fallback=*/true)) {
                return true;
            }
        }
    }

    if (can_ssd_spill()) {
        size_t idx = allow_host_to_ssd
            ? pick_victim([](const kv_layer & l) { return l.tier == kv_tier::HOST; })
            : SIZE_MAX;
        if (idx == SIZE_MAX) {
            idx = pick_victim([](const kv_layer & l) { return l.tier == kv_tier::RESIDENT; });
        }
        if (idx != SIZE_MAX) {
            const bool need_q8 = can_dynamic_q8() && !layers[idx].quantized;
            return apply_layer_moves({{idx, kv_tier::SSD, need_q8}}, n_old, n, restoring, /*allow_ssd_fallback=*/false);
        }
    }
    return false;
}

bool llama_kv_cache::has_compressible_device_f16_layers() const {
    if (!can_dynamic_q8()) {
        return false;
    }
    for (const auto & layer : layers) {
        if (layer.tier == kv_tier::RESIDENT && !layer.quantized && !layer.home_is_host &&
                layer.k_store.buf && layer.v_store.buf) {
            return true;
        }
    }
    return false;
}

bool llama_kv_cache::compress_one_device_f16_layer() {
    if (!can_dynamic_q8() || layers.empty()) {
        return false;
    }
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < layers.size(); ++i) {
        const kv_layer & l = layers[i];
        if (l.tier != kv_tier::RESIDENT || l.quantized || l.home_is_host || !l.k_store.buf || !l.v_store.buf) {
            continue;
        }
        if (best == SIZE_MAX ||
            l.reuse_count < layers[best].reuse_count ||
            (l.reuse_count == layers[best].reuse_count && i > best)) {
            best = i;
        }
    }
    if (best != SIZE_MAX) {
        return compress_layers_to_q8({best}, /*restoring=*/false);
    }
    // If all resident device layers are already Q8_0 (or none remain resident), compress any
    // spilled F16 layer (SSD first, then HOST) to shrink GPU kv_stream staging slot_stride.
    for (kv_tier tier : { kv_tier::SSD, kv_tier::HOST }) {
        for (size_t i = 0; i < layers.size(); ++i) {
            const kv_layer & l = layers[i];
            if (l.tier != tier || l.quantized || l.home_is_host || !l.k_store.buf || !l.v_store.buf) {
                continue;
            }
            if (best == SIZE_MAX ||
                l.reuse_count < layers[best].reuse_count ||
                (l.reuse_count == layers[best].reuse_count && i > best)) {
                best = i;
            }
        }
        if (best != SIZE_MAX) {
            const uint32_t cur = get_size();
            return apply_layer_moves({{best, tier, /*quantize=*/true}}, cur, cur, /*restoring=*/false,
                                     /*allow_ssd_fallback=*/true);
        }
    }
    return false;
}

bool llama_kv_cache::spill_one_device_layer() {
    if (!spill_budget || layers.empty()) {
        return false;
    }
    const uint32_t cur = get_size();
    return spill_one_reactive(cur, cur, /*restoring=*/false, /*prefer_device=*/true, /*allow_host_to_ssd=*/false);
}

void llama_kv_cache::promote_layers(uint32_t cur_n) {
    if (!spill_budget || layers.empty()) {
        return;
    }
    if (get_n_layers_in_tier(kv_tier::RESIDENT) == layers.size()) {
        maybe_release_ssd_backing();
        return;
    }

    // Promotion order is exact reverse of eviction order: higher reuse_count first, then lower index first.
    auto promotion_order = [&](const std::vector<size_t> & indices) {
        std::vector<size_t> sorted = indices;
        std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
            if (layers[a].reuse_count != layers[b].reuse_count) {
                return layers[a].reuse_count > layers[b].reuse_count;
            }
            return a < b;
        });
        return sorted;
    };

    // Pass 1: Promote spilled (HOST or SSD) layers back to RESIDENT on their home device.
    // Group by home device (nullptr represents CPU host-home layers).
    std::vector<ggml_backend_dev_t> home_devs;
    for (const auto & layer : layers) {
        if (layer.tier == kv_tier::RESIDENT) {
            continue;
        }
        ggml_backend_dev_t key = layer.home_is_host ? nullptr : layer.home_dev;
        if (std::find(home_devs.begin(), home_devs.end(), key) == home_devs.end()) {
            home_devs.push_back(key);
        }
    }

    for (ggml_backend_dev_t dev : home_devs) {
        std::vector<size_t> spilled;
        for (size_t i = 0; i < layers.size(); ++i) {
            ggml_backend_dev_t key = layers[i].home_is_host ? nullptr : layers[i].home_dev;
            if (layers[i].tier != kv_tier::RESIDENT && key == dev) {
                spilled.push_back(i);
            }
        }
        spilled = promotion_order(spilled);
        if (spilled.empty()) {
            continue;
        }

        const bool is_host_home = (dev == nullptr);
        const bool is_shared = !is_host_home &&
            spill_budget->device_shared.count(dev) && spill_budget->device_shared.at(dev);
        const size_t limit_dev = (!is_host_home && spill_budget->device_limit.count(dev))
            ? spill_budget->device_limit.at(dev) : SIZE_MAX;
        const size_t used_dev = (!is_host_home && spill_budget->device_used.count(dev))
            ? spill_budget->device_used.at(dev) : 0;
        const uint32_t dev_spilled_total = (!is_host_home && spill_budget->device_spilled_layers.count(dev))
            ? spill_budget->device_spilled_layers.at(dev) : 0;

        // Check if ALL spilled layers on this device (across all caches) can return to RESIDENT,
        // eliminating staging overhead on this device completely.
        size_t sum_add_dev = 0;
        int64_t sum_delta_host = 0;
        for (size_t idx : spilled) {
            const kv_layer & l = layers[idx];
            const size_t bytes = l.row_bytes * cur_n;
            sum_add_dev += is_host_home ? 0 : bytes;
            const size_t old_h = layer_host_bytes(l, l.tier, l.n_committed);
            const size_t new_h = layer_host_bytes(l, kv_tier::RESIDENT, cur_n);
            sum_delta_host += int64_t(new_h) - int64_t(old_h);
        }

        const bool clears_dev_spill = is_host_home || (spilled.size() == dev_spilled_total);
        const bool clears_all_spill = (spilled.size() == spill_budget->total_spilled_layers);
        const size_t host_after_all = sum_delta_host >= 0
            ? spill_budget->host_used + size_t(sum_delta_host)
            : (spill_budget->host_used > size_t(-sum_delta_host) ? spill_budget->host_used - size_t(-sum_delta_host) : 0);
        const size_t host_oh_all = clears_all_spill ? 0
            : (host_stage_reserve(cur_n) - (is_shared && clears_dev_spill ? device_stage_reserve(dev, cur_n) : 0));
        const bool all_fit_dev  = is_host_home || (limit_dev == SIZE_MAX) || (used_dev + sum_add_dev <= limit_dev);
        const bool all_fit_host = (host_after_all + host_oh_all <= spill_budget->host_limit);

        std::vector<layer_move> to_resident;
        if (clears_dev_spill && all_fit_dev && all_fit_host) {
            for (size_t idx : spilled) {
                to_resident.push_back({idx, kv_tier::RESIDENT});
            }
        } else {
            // Partial promotion: keep staging reserve on this device while at least one layer stays spilled.
            const size_t stage_res = is_host_home ? 0 : device_stage_reserve(dev, cur_n);
            const size_t cap_dev = (is_host_home || limit_dev == SIZE_MAX)
                ? SIZE_MAX
                : (limit_dev > stage_res ? limit_dev - stage_res : 0);
            const size_t host_oh = host_stage_reserve(cur_n);
            const size_t cap_host = spill_budget->host_limit > host_oh ? spill_budget->host_limit - host_oh : 0;

            size_t proj_d = used_dev;
            size_t proj_h = spill_budget->host_used;
            for (size_t idx : spilled) {
                const kv_layer & l = layers[idx];
                const size_t bytes = l.row_bytes * cur_n;
                const size_t next_d = is_host_home ? 0 : proj_d + bytes;
                const size_t old_h = layer_host_bytes(l, l.tier, l.n_committed);
                const size_t new_h = layer_host_bytes(l, kv_tier::RESIDENT, cur_n);
                const size_t next_h = proj_h - old_h + new_h;
                if ((cap_dev != SIZE_MAX && next_d > cap_dev) || (new_h > old_h && next_h > cap_host)) {
                    break;
                }
                to_resident.push_back({idx, kv_tier::RESIDENT});
                proj_d = next_d;
                proj_h = next_h;
            }
        }

        if (!to_resident.empty()) {
            (void) apply_layer_moves(to_resident, cur_n, cur_n, /*restoring=*/false, /*allow_ssd_fallback=*/false);
        }
    }

    // Pass 2: Promote remaining SSD layers back to HOST RAM on discrete GPUs if Host RAM has room.
    if (spill_budget->host_spill && spill_budget->host_buft) {
        std::vector<size_t> ssd_discrete;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].tier == kv_tier::SSD && layer_can_host_spill(layers[i])) {
                ssd_discrete.push_back(i);
            }
        }
        ssd_discrete = promotion_order(ssd_discrete);
        if (!ssd_discrete.empty()) {
            const size_t host_oh = host_stage_reserve(cur_n);
            const size_t cap_host = spill_budget->host_limit > host_oh ? spill_budget->host_limit - host_oh : 0;
            size_t proj_h = spill_budget->host_used;
            std::vector<layer_move> to_host;
            for (size_t idx : ssd_discrete) {
                const size_t bytes = layers[idx].row_bytes * cur_n;
                if (proj_h + bytes > cap_host) {
                    break;
                }
                to_host.push_back({idx, kv_tier::HOST});
                proj_h += bytes;
            }
            if (!to_host.empty()) {
                (void) apply_layer_moves(to_host, cur_n, cur_n, /*restoring=*/false, /*allow_ssd_fallback=*/false);
            }
        }
    }

    maybe_release_ssd_backing();
}

bool llama_kv_cache::get_can_grow() const {
    return can_grow;
}

bool llama_kv_cache::needs_cells(uint32_t n) const {
    return n_grow > 0 && n > get_size() && get_size() < size_max;
}

bool llama_kv_cache::grow_cells(uint32_t n, bool restoring) {
    if (!needs_cells(n)) {
        return true;
    }

    // Prefault only through the caller's requested cell count rather than n_grow bucket slack so
    // adaptive CACHED mode does not inflate working set or trigger premature pressure exits.
    const uint32_t n_req = std::min<uint32_t>(size_max, n);
    struct prefault_cap_guard {
        uint32_t & cap;
        uint32_t prev;
        prefault_cap_guard(uint32_t & c, uint32_t v) noexcept : cap(c), prev(c) { cap = v; }
        ~prefault_cap_guard() { cap = prev; }
    } pf_cap_guard(ssd_prefault_cell_cap, n_req);

    n = std::min<uint32_t>(size_max, GGML_PAD(n, n_grow));

    const uint32_t n_old = get_size();
    if (spill_budget) {
        const uint32_t logical_n = uint32_t(std::min<uint64_t>(UINT32_MAX, uint64_t(n) * uint64_t(cell_ratio)));
        spill_budget->active_cells = std::max(spill_budget->active_cells, logical_n);
        plan_and_apply_spills(n_old, n, restoring);
    }

    size_t final_host   = 0;
    size_t final_device = 0;
    for (;;) {
        size_t host   = 0;
        size_t device = 0;
        for (const auto & layer : layers) {
            if (layer.tier == kv_tier::SSD || layer.n_committed >= n) {
                continue;
            }
            const uint32_t delta = n - layer.n_committed;
            host   += layer_host_bytes(layer, layer.tier, delta);
            device += layer_device_bytes(layer, layer.tier, delta);
        }
        final_host   = host;
        final_device = device;

        if (host == 0 && device == 0) {
            break;
        }

        bool has_driver_host_grow = false;
        for (const auto & layer : layers) {
            if (layer.tier == kv_tier::HOST && layer.n_committed < n &&
                    ((layer.k_store.buf && layer.k_store.driver_pinned) ||
                     (layer.v_store.buf && layer.v_store.driver_pinned))) {
                has_driver_host_grow = true;
                break;
            }
        }
        if (has_driver_host_grow && spill_budget && spill_budget->synchronize) {
            spill_budget->synchronize(0);
        }

        // Track layers grown during this allocate() attempt so a mid-loop failure cleanly
        // rolls back to each layer's prior committed size before canceling the commit ticket.
        std::vector<std::pair<size_t, uint32_t>> grown;
        size_t failed_idx = SIZE_MAX;
        const auto allocate = [&] {
            grown.clear();
            failed_idx = SIZE_MAX;
            for (size_t i = 0; i < layers.size(); ++i) {
                kv_layer & layer = layers[i];
                if (layer.tier == kv_tier::SSD || layer.n_committed >= n) {
                    continue;
                }
                const uint32_t old_c     = layer.n_committed;
                const uint32_t copy_rows = (cells_emptied && max_stream_used() == 0) ? 0 : old_c;
                const bool k_drv = layer.k_store.buf && layer.k_store.driver_pinned;
                const bool v_drv = layer.v_store.buf && layer.v_store.driver_pinned;
                bool ok = true;
                if (k_drv || v_drv) {
                    kv_store next_k;
                    kv_store next_v;
                    bool replace_k = false;
                    bool replace_v = false;
                    if (layer.k_store.buf) {
                        if (k_drv) {
                            if (n > layer.k_store.alloc_cells) {
                                ok = build_resized_driver_host_store(
                                    layer.k_store, layer, n, copy_rows, /*allow_growable_fallback=*/true, next_k);
                                replace_k = ok;
                            }
                        } else {
                            ok = commit_cells(layer.k_store, old_c, n, false);
                        }
                    }
                    if (ok && layer.v_store.buf) {
                        if (v_drv) {
                            if (n > layer.v_store.alloc_cells) {
                                ok = build_resized_driver_host_store(
                                    layer.v_store, layer, n, copy_rows, /*allow_growable_fallback=*/true, next_v);
                                replace_v = ok;
                            }
                        } else {
                            ok = commit_cells(layer.v_store, old_c, n, false);
                        }
                        if (!ok && layer.k_store.buf && !k_drv) {
                            (void) commit_cells(layer.k_store, old_c, old_c, false);
                        }
                    }
                    if (ok) {
                        if (replace_k) {
                            layer.k_store = std::move(next_k);
                        } else if (k_drv && n > old_c) {
                            const size_t row = ggml_row_size(layer.k_store.type, layer.k_store.ne0);
                            ggml_backend_tensor_memset(layer.k_store.t, 0, row * size_t(old_c), row * size_t(n - old_c));
                        }
                        if (replace_v) {
                            layer.v_store = std::move(next_v);
                        } else if (v_drv && n > old_c) {
                            const size_t row = ggml_row_size(layer.v_store.type, layer.v_store.ne0);
                            ggml_backend_tensor_memset(layer.v_store.t, 0, row * size_t(old_c), row * size_t(n - old_c));
                        }
                        if (replace_k || replace_v) {
                            rebind_layer_views(layer);
                        }
                    }
                } else {
                    if (layer.k_store.buf && !commit_cells(layer.k_store, old_c, n, false)) {
                        ok = false;
                    }
                    if (ok && layer.v_store.buf && !commit_cells(layer.v_store, old_c, n, false)) {
                        (void) commit_cells(layer.k_store, old_c, old_c, false);
                        ok = false;
                    }
                }
                if (!ok) {
                    failed_idx = i;
                    for (const auto & [gi, prev_c] : grown) {
                        kv_layer & gl = layers[gi];
                        const bool gk_drv = gl.k_store.buf && gl.k_store.driver_pinned;
                        const bool gv_drv = gl.v_store.buf && gl.v_store.driver_pinned;
                        bool reverted = true;
                        if (gk_drv || gv_drv) {
                            kv_store rev_k;
                            kv_store rev_v;
                            const bool need_k = gk_drv && std::max<uint32_t>(prev_c, 1u) < gl.k_store.alloc_cells;
                            const bool need_v = gv_drv && std::max<uint32_t>(prev_c, 1u) < gl.v_store.alloc_cells;
                            if (need_k) {
                                reverted = build_resized_driver_host_store(
                                    gl.k_store, gl, prev_c, prev_c, /*allow_growable_fallback=*/true, rev_k);
                            }
                            if (reverted && need_v) {
                                reverted = build_resized_driver_host_store(
                                    gl.v_store, gl, prev_c, prev_c, /*allow_growable_fallback=*/true, rev_v);
                            }
                            if (reverted) {
                                if (need_k) {
                                    gl.k_store = std::move(rev_k);
                                } else if (gl.k_store.buf && !gk_drv) {
                                    reverted = commit_cells(gl.k_store, prev_c, prev_c, false) && reverted;
                                }
                                if (need_v) {
                                    gl.v_store = std::move(rev_v);
                                } else if (gl.v_store.buf && !gv_drv) {
                                    reverted = commit_cells(gl.v_store, prev_c, prev_c, false) && reverted;
                                }
                                if (need_k || need_v) {
                                    rebind_layer_views(gl);
                                }
                            }
                        } else {
                            if (gl.k_store.buf) { (void) commit_cells(gl.k_store, prev_c, prev_c, false); }
                            if (gl.v_store.buf) { (void) commit_cells(gl.v_store, prev_c, prev_c, false); }
                        }
                        if (reverted) {
                            budget_account(gl, gl.tier, gl.n_committed, gl.tier, prev_c);
                            gl.n_committed = prev_c;
                        }
                    }
                    grown.clear();
                    return false;
                }
                budget_account(layer, layer.tier, old_c, layer.tier, n);
                layer.n_committed = n;
                grown.emplace_back(i, old_c);
            }
            return true;
        };

        bool committed = false;
        if (commit) {
            struct defer_homes_guard {
                llama_kv_spill_budget * budget = nullptr;
                bool prev = false;
                ~defer_homes_guard() {
                    if (budget) {
                        budget->defer_homes_evict = prev;
                    }
                }
            } guard;
            if (spill_budget && has_compressible_device_f16_layers()) {
                guard.budget = spill_budget.get();
                guard.prev   = spill_budget->defer_homes_evict;
                spill_budget->defer_homes_evict = true;
            }
            committed = commit(host, device, restoring, allocate);
        } else {
            committed = allocate();
        }
        if (committed) {
            break;
        }

        const bool prefer_device = device > 0 &&
            (failed_idx == SIZE_MAX || (layers[failed_idx].tier == kv_tier::RESIDENT && !layers[failed_idx].home_is_host));
        if (spill_budget && spill_one_reactive(n_old, n, restoring, prefer_device)) {
            continue;
        }

        LLAMA_LOG_ERROR("%s: no memory for %u cells of %u (%.1f MiB host, %.1f MiB device more)\n", __func__,
                n, size_max, host/1024.0/1024.0, device/1024.0/1024.0);
        return false;
    }

    if (!layers.empty()) {
        LLAMA_LOG_INFO("%s: %u -> %u cells of %u (%.1f MiB host, %.1f MiB device more)\n", __func__,
                n_old, n, size_max, final_host/1024.0/1024.0, final_device/1024.0/1024.0);
    }

    for (auto & cells : v_cells) {
        cells.grow(n);
    }
    if (spill && spill->is_page_cache_allowed()) {
        const size_t align = spill->page_alignment();
        const size_t backing_sz = spill->size();
        const uint32_t eff_cells = (n_grow == 0) ? size_max : n;
        const uint32_t streams = std::max<uint32_t>(1u, n_stream);
        const uint32_t min_safe_cells = (!restoring && cells_emptied && max_stream_used() == 0) ? 0u : n_old;
        std::vector<ssd::kv_backing::byte_range> write_ranges;
        std::vector<std::pair<size_t *, size_t>> updates;
        auto queue_grown = [&](const kv_store & store, size_t offset, size_t slot_bytes, size_t & prefaulted) {
            if (!store.buf || slot_bytes == 0 || offset >= backing_sz) {
                return;
            }
            const size_t clamped_slot = std::min(slot_bytes, backing_sz - offset);
            const size_t row = ggml_row_size(store.type, store.ne0);
            const size_t stream_stride = row * size_t(size_max);
            const uint32_t pf_cells = std::min(eff_cells, ssd_prefault_cell_cap);
            const size_t stream_active = std::min(clamped_slot, GGML_PAD(row * size_t(pf_cells), align));
            if (stream_active <= prefaulted) {
                return;
            }
            const size_t safe_bytes = std::min(stream_active, row * size_t(min_safe_cells));
            const size_t w_start = std::max(prefaulted, safe_bytes);
            for (uint32_t s = 0; s < streams; ++s) {
                const size_t s_rel = size_t(s) * stream_stride;
                if (s_rel >= clamped_slot) {
                    break;
                }
                const size_t s_end = std::min(clamped_slot - s_rel, stream_active);
                if (s_end > w_start) {
                    write_ranges.push_back({ offset + s_rel + w_start, s_end - w_start });
                }
            }
            updates.emplace_back(&prefaulted, stream_active);
        };
        for (const auto & layer : layers) {
            if (layer.tier != kv_tier::SSD) {
                continue;
            }
            queue_grown(layer.k_store, layer.ssd_k_offset, layer.ssd_k_slot_bytes, layer.ssd_k_prefaulted);
            queue_grown(layer.v_store, layer.ssd_v_offset, layer.ssd_v_slot_bytes, layer.ssd_v_prefaulted);
        }
        if (!write_ranges.empty()) {
            spill->prefault_ranges(write_ranges.data(), write_ranges.size(), /*writable=*/true);
        }
        if (spill->is_page_cache_allowed()) {
            for (const auto & [dst, val] : updates) {
                *dst = val;
            }
        }
    }
    ++generation;

    return true;
}

uint32_t llama_kv_cache::max_stream_used() const {
    uint32_t used = 0;
    for (const auto & cells : v_cells) {
        used = std::max(used, cells.get_used());
    }
    return used;
}

bool llama_kv_cache::cells_short(uint32_t n_tokens) const {
    return needs_cells(max_stream_used() + n_tokens);
}

bool llama_kv_cache::reserve_cells(uint32_t n_tokens) {
    return grow_cells(max_stream_used() + n_tokens);
}

bool llama_kv_cache::fit_cells(uint32_t n_tokens) {
    const uint32_t needed = max_stream_used() + n_tokens;
    trim_cells(needed);
    return grow_cells(needed);
}

void llama_kv_cache::trim_cells(uint32_t n) {
    if (n_grow == 0) {
        return;
    }

    for (const auto & cells : v_cells) {
        n = std::max(n, cells.used_max_p1());
    }
    n = std::min<uint32_t>(size_max, GGML_PAD(std::max(n, 1u), n_grow));

    const uint32_t n_old = get_size();
    if (n >= n_old) {
        if (cells_emptied && max_stream_used() == 0 && get_n_layers_quantized() > 0) {
            restore_dynamic_q8_layers(/*zero_data=*/true);
        }
        if (spill_budget) {
            promote_layers(n_old);
        }
        if (cells_emptied && max_stream_used() == 0 &&
                get_n_layers_quantized() == 0 && get_n_layers_in_tier(kv_tier::SSD) == 0) {
            cells_emptied = false;
        }
        return;
    }

    // the cells first, so that every tensor still holds at least the cells the streams have if one cannot shrink
    for (auto & cells : v_cells) {
        cells.shrink(n);
    }
    for (auto & head : v_heads) {
        head = head < n ? head : 0;
    }
    ++generation;

    size_t host   = 0;
    size_t device = 0;
    bool synced_driver_host = false;
    const uint32_t trim_copy_rows = (cells_emptied && max_stream_used() == 0) ? 0 : n;
    for (auto & layer : layers) {
        if (layer.tier == kv_tier::SSD) {
            if (spill) {
                const size_t align = spill->page_alignment();
                if (layer.k_store.buf && layer.ssd_k_slot_bytes > 0) {
                    const size_t keep = GGML_PAD(ggml_row_size(layer.k_store.type, layer.k_store.ne0) * n, align);
                    if (keep < layer.ssd_k_slot_bytes) {
                        spill->evict_pages(layer.ssd_k_offset + keep, layer.ssd_k_slot_bytes - keep, /*dirty=*/false);
                    }
                }
                if (layer.v_store.buf && layer.ssd_v_slot_bytes > 0) {
                    const size_t keep = GGML_PAD(ggml_row_size(layer.v_store.type, layer.v_store.ne0) * n, align);
                    if (keep < layer.ssd_v_slot_bytes) {
                        spill->evict_pages(layer.ssd_v_offset + keep, layer.ssd_v_slot_bytes - keep, /*dirty=*/false);
                    }
                }
            }
            continue;
        }
        bool shrunk = true;
        const bool k_drv = layer.k_store.buf && layer.k_store.driver_pinned;
        const bool v_drv = layer.v_store.buf && layer.v_store.driver_pinned;
        if (k_drv || v_drv) {
            const uint32_t want_alloc = std::max<uint32_t>(n, 1u);
            const bool need_k = k_drv && want_alloc < layer.k_store.alloc_cells;
            const bool need_v = v_drv && want_alloc < layer.v_store.alloc_cells;
            if ((need_k || need_v) && !synced_driver_host && spill_budget && spill_budget->synchronize) {
                spill_budget->synchronize(0);
                synced_driver_host = true;
            }
            kv_store next_k;
            kv_store next_v;
            // Keep existing pinned buffers intact if shrinking a driver-pinned allocation fails.
            if (need_k) {
                shrunk = build_resized_driver_host_store(
                    layer.k_store, layer, n, trim_copy_rows, /*allow_growable_fallback=*/false, next_k);
            }
            if (shrunk && need_v) {
                shrunk = build_resized_driver_host_store(
                    layer.v_store, layer, n, trim_copy_rows, /*allow_growable_fallback=*/false, next_v);
            }
            if (shrunk) {
                if (need_k) {
                    const size_t before = store_bytes(layer, layer.k_store);
                    layer.k_store = std::move(next_k);
                    const size_t after = store_bytes(layer, layer.k_store);
                    host += before > after ? (before - after) : 0;
                } else if (layer.k_store.buf && !k_drv) {
                    const size_t before = store_bytes(layer, layer.k_store);
                    if (commit_cells(layer.k_store, n, n, false)) {
                        const size_t after = store_bytes(layer, layer.k_store);
                        host += before > after ? (before - after) : 0;
                    } else {
                        shrunk = false;
                    }
                }
                if (need_v) {
                    const size_t before = store_bytes(layer, layer.v_store);
                    layer.v_store = std::move(next_v);
                    const size_t after = store_bytes(layer, layer.v_store);
                    host += before > after ? (before - after) : 0;
                } else if (layer.v_store.buf && !v_drv) {
                    const size_t before = store_bytes(layer, layer.v_store);
                    if (commit_cells(layer.v_store, n, n, false)) {
                        const size_t after = store_bytes(layer, layer.v_store);
                        host += before > after ? (before - after) : 0;
                    } else {
                        shrunk = false;
                    }
                }
                if (need_k || need_v) {
                    rebind_layer_views(layer);
                }
            }
        } else {
            for (kv_store * store : { &layer.k_store, &layer.v_store }) {
                if (!store->buf) {
                    continue;
                }
                const size_t before = store_bytes(layer, *store);
                if (commit_cells(*store, n, n, false)) {
                    const size_t freed = before - store_bytes(layer, *store);
                    (ggml_backend_buft_is_host(ggml_backend_buffer_get_type(store->buf.get())) ? host : device) += freed;
                } else {
                    shrunk = false;
                }
            }
        }
        if (shrunk && layer.n_committed > n) {
            budget_account(layer, layer.tier, layer.n_committed, layer.tier, n);
            layer.n_committed = n;
        }
    }

    if (!layers.empty()) {
        LLAMA_LOG_INFO("%s: %u -> %u cells of %u (%.1f MiB host, %.1f MiB device less)\n", __func__,
                n_old, n, size_max, host/1024.0/1024.0, device/1024.0/1024.0);
    }

    if (cells_emptied && max_stream_used() == 0 && get_n_layers_quantized() > 0) {
        restore_dynamic_q8_layers(/*zero_data=*/true);
    }

    if (spill_budget) {
        const uint32_t logical_n = uint32_t(std::min<uint64_t>(UINT32_MAX, uint64_t(n) * uint64_t(cell_ratio)));
        spill_budget->active_cells = logical_n;
        promote_layers(n);
    }
    if (cells_emptied && max_stream_used() == 0 &&
            get_n_layers_quantized() == 0 && get_n_layers_in_tier(kv_tier::SSD) == 0) {
        cells_emptied = false;
    }
}

uint32_t llama_kv_cache::get_generation() const {
    return generation;
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    if (cells_ever_applied && max_stream_used() == 0) {
        cells_emptied = true;
    }
    if (spill && max_stream_used() == 0) {
        evict_ssd_pages(/*flush_dirty=*/false);
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    if (cells_ever_applied && max_stream_used() == 0) {
        cells_emptied = true;
    }
    if (spill && max_stream_used() == 0) {
        evict_ssd_pages(/*flush_dirty=*/false);
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & layer : layers) {
        for (const kv_store * store : { &layer.k_store, &layer.v_store }) {
            if (!store->buf) {
                continue;
            }

            if (hparams.sizes_only()) {
                GGML_ASSERT(ggml_backend_buffer_get_base(store->buf.get()) == nullptr);
                ret[store->buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(store->ctx.get(), store->buft);
            } else {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(store->buf.get())] += store_bytes(layer, *store);
            }
        }
    }

    return ret;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown_dynamic_q8() const {
    if (!dynamic_q8_eligible) {
        return {};
    }
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    const uint32_t cells = hparams.sizes_only() ? size_max : get_size();
    for (const auto & layer : layers) {
        for (const kv_store * store : { &layer.k_store, &layer.v_store }) {
            if (!store->buf) {
                continue;
            }
            ggml_backend_buffer_type_t buft = hparams.sizes_only()
                ? store->buft
                : ggml_backend_buffer_get_type(store->buf.get());
            const size_t align = ggml_backend_buft_get_alignment(buft);
            const size_t bytes = ggml_row_size(GGML_TYPE_Q8_0, store->ne0) * size_t(cells) * size_t(n_stream);
            ret[buft] += GGML_PAD(bytes, align);
        }
    }
    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    GGML_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

std::unique_ptr<llama_kv_cache::metadata_undo> llama_kv_cache::save_ubatch_metadata(const slot_info & sinfo) const {
    auto saved = std::make_unique<metadata_undo>();
    saved->heads = v_heads;
    saved->cells_ever_applied = cells_ever_applied;
    saved->cells_emptied      = cells_emptied;
    std::vector<std::vector<uint32_t>> indices(n_stream);
    llama_pos purged_max[LLAMA_MAX_SEQ];
    std::fill(std::begin(purged_max), std::end(purged_max), -1);
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto stream = sinfo.strm[s];
        auto & selected = indices[stream];
        const auto & cells = v_cells[stream];
        selected.insert(selected.end(), sinfo.idxs[s].begin(), sinfo.idxs[s].end());
        for (const auto index : sinfo.idxs[s]) {
            if (!cells.is_empty(index)) {
                const auto seq_id = cells.seq_get(index);
                purged_max[seq_id] = std::max(purged_max[seq_id], cells.pos_get(index));
            }
        }
    }
    for (llama_seq_id seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
        if (purged_max[seq] >= 0) {
            const auto stream = seq_to_stream[seq];
            v_cells[stream].append_sequence_indices(seq, purged_max[seq], indices[stream]);
        }
    }
    saved->streams.reserve(n_stream);
    for (uint32_t stream = 0; stream < n_stream; ++stream) {
        if (!indices[stream].empty()) {
            saved->streams.emplace_back(stream, v_cells[stream].save_metadata(std::move(indices[stream])));
        }
    }
    return saved;
}

bool llama_kv_cache::restore_ubatch_metadata(metadata_undo & saved) noexcept {
    if (saved.heads.size() != v_heads.size()) { return false; }
    for (const auto & stream : saved.streams) {
        if (stream.first >= v_cells.size()) { return false; }
    }
    bool restored = true;
    for (auto & stream : saved.streams) {
        restored = v_cells[stream.first].restore_metadata(stream.second) && restored;
    }
    std::copy(saved.heads.begin(), saved.heads.end(), v_heads.begin());
    cells_ever_applied = saved.cells_ever_applied;
    cells_emptied      = saved.cells_emptied;
    return restored;
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    slot_info_vec_t res;
    std::vector<std::unique_ptr<metadata_undo>> states;
    states.reserve(ubatches.size());
    res.reserve(ubatches.size());
    const auto restore = [&]() noexcept {
        bool restored = true;
        for (auto it = states.rbegin(); it != states.rend(); ++it) {
            restored = restore_ubatch_metadata(**it) && restored;
        }
        GGML_ASSERT(restored && "KV metadata planning rollback failed");
    };
    bool success = true;
    try {
        for (const auto & ubatch : ubatches) {
            const auto sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) { success = false; break; }
            res.push_back(sinfo);
            states.push_back(save_ubatch_metadata(sinfo));
            apply_ubatch(sinfo, ubatch);
        }
    } catch (...) {
        restore();
        throw;
    }
    GGML_ASSERT(!states.empty() || !success);
    restore();
    return success ? std::move(res) : slot_info_vec_t{};
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
        if (spill) {
            spill->mark_mmap_dirty();
            evict_ssd_pages(/*flush_dirty=*/true);
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            ggml_backend_sched_synchronize(sched);
            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont, llama_seq_id replacing) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx) ||
                               (replacing >= 0 && cells.seq_count(idx) == 1 && cells.seq_has(idx, replacing));

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                // the token id is kept for n-gram input embeddings (see get_prev_tokens())
                if (ubatch.token) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // an embd ubatch (multimodal input) has no token ids: with PLE n-gram embeddings its cells hold
                    // the image token (EOS if the file names none), the id llm_graph_input_ple hashes for the image's
                    // own rows, so the n-grams that reach back into an image run on through it (llama.cpp
                    // 6c84c7d5d8); other embd ubatches keep LLAMA_TOKEN_NULL
                    ext.tok = hparams.ple_image_token_id != 0
                        ? (llama_token) hparams.ple_image_token_id
                        : (llama_token) hparams.ple_eos_token_id;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }

    if (ubatch.n_tokens > 0) {
        cells_ever_applied = true;
        cells_emptied      = false;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // TurboQuant keys are rotated across the whole padded head, so RoPE cannot be reapplied to them
    for (const auto & layer : layers) {
        if (layer.k && llama_kv_type_is_turbo(layer.k->type)) {
            return false;
        }
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_size_max() const {
    return size_max;
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

ggml_tensor * llama_kv_cache::get_v_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad_cur = std::max(n_pad, 256u);

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(cells.used_max_p1(), n_pad_cur))), result);
    }

    return result;
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    // the tensor's cells: at least the stream's, more while a growth is incomplete (grow_cells)
    const uint64_t kv_size      = k->ne[1];
    const uint64_t n_embd_k_gqa = k->ne[0];

    const bool k_is_turbo = llama_kv_type_is_turbo(k->type);
    const uint32_t head_k = hparams.n_embd_head_k(il);
    const uint32_t head_k_eff = k_is_turbo ? llama_kv_turbo_padded_head(head_k) : head_k;
    assert(k_is_turbo ? n_embd_k_gqa >= hparams.n_embd_k_gqa(il) : n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            head_k_eff, hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, head_k_eff),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    // the tensor's cells: at least the stream's, more while a growth is incomplete (grow_cells)
    const uint64_t kv_size      = v->ne[1];
    const uint64_t n_embd_v_gqa = v->ne[0];
    const bool v_is_turbo = llama_kv_type_is_turbo(v->type);
    const uint32_t head_v = hparams.n_embd_head_v(il);
    const uint32_t head_v_eff = v_is_turbo ? llama_kv_turbo_padded_head(head_v) : head_v;

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                head_v_eff, hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, head_v_eff),                         // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), head_v_eff, ns,
            ggml_row_size(v->type, kv_size*head_v_eff),                   // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];
    const bool k_is_turbo = llama_kv_type_is_turbo(k->type);

    if (k_is_turbo && k_cur->type != GGML_TYPE_F32) {
        k_cur = ggml_cast(ctx, k_cur, GGML_TYPE_F32);
    }
    if (k_is_turbo && n_embd_head % 128 != 0) {
        k_cur = ggml_pad(ctx, k_cur, llama_kv_turbo_padded_head(n_embd_head) - n_embd_head, 0, 0, 0);
        n_embd_head = k_cur->ne[0];
    }

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    ggml_tensor * result = ggml_set_rows(ctx, k, k_cur, k_idxs);
    if (k_is_turbo) {
        const int32_t wht_group = 128;
        memcpy(result->op_params, &wht_group, sizeof(wht_group));
    }
    return result;
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];
    const bool v_is_turbo = llama_kv_type_is_turbo(v->type);

    if (v_is_turbo && v_cur->type != GGML_TYPE_F32) {
        v_cur = ggml_cast(ctx, v_cur, GGML_TYPE_F32);
    }
    if (v_is_turbo && n_embd_head % 128 != 0) {
        v_cur = ggml_pad(ctx, v_cur, llama_kv_turbo_padded_head(n_embd_head) - n_embd_head, 0, 0, 0);
        n_embd_head = v_cur->ne[0];
    }

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        ggml_tensor * result = ggml_set_rows(ctx, v, v_cur, v_idxs);
        if (v_is_turbo) {
            const int32_t wht_group = 128;
            memcpy(result->op_params, &wht_group, sizeof(wht_group));
        }
        return result;
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    ggml_tensor * result = ggml_set_rows(ctx, v_view, v_cur, v_idxs);
    if (v_is_turbo) {
        const int32_t wht_group = 128;
        memcpy(result->op_params, &wht_group, sizeof(wht_group));
    }
    return result;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);

    return v_idxs;
}

ggml_tensor * llama_kv_cache::build_input_k_rot(ggml_context * ctx) const {
    GGML_UNUSED(ctx);
    return attn_rot.k;
}

ggml_tensor * llama_kv_cache::build_input_v_rot(ggml_context * ctx) const {
    GGML_UNUSED(ctx);
    return attn_rot.v;
}

ggml_tensor * llama_kv_cache::get_k_rot(int32_t il) const {
    if (!attn_rot.k) {
        return nullptr;
    }
    const auto it_layer = map_layer_ids.find(il);
    if (it_layer != map_layer_ids.end()) {
        if (!attn_rot_k && !layers[it_layer->second].quantized) {
            return nullptr;
        }
        if (!attn_rot_by_buft.empty()) {
            const auto it_rot = attn_rot_by_buft.find(layer_rot_buft[it_layer->second]);
            if (it_rot != attn_rot_by_buft.end() && it_rot->second.k) {
                return it_rot->second.k;
            }
        }
    } else if (!attn_rot_k) {
        return nullptr;
    }
    return attn_rot.k;
}

ggml_tensor * llama_kv_cache::get_v_rot(int32_t il) const {
    if (!attn_rot.v) {
        return nullptr;
    }
    const auto it_layer = map_layer_ids.find(il);
    if (it_layer != map_layer_ids.end()) {
        if (!attn_rot_v && !layers[it_layer->second].quantized) {
            return nullptr;
        }
        if (!attn_rot_by_buft.empty()) {
            const auto it_rot = attn_rot_by_buft.find(layer_rot_buft[it_layer->second]);
            if (it_rot != attn_rot_by_buft.end() && it_rot->second.v) {
                return it_rot->second.v;
            }
        }
    } else if (!attn_rot_v) {
        return nullptr;
    }
    return attn_rot.v;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_kq_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + j] = mask_keep;
                }

                continue;
skip:
                data[idst + j] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_kq_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_kq_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_kq_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_kq_mask_impl(const args_set_input_kq_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_kq_mask_impl<T, true> (args, data);
    } else {
        set_input_kq_mask_impl<T, false>(args, data);
    }
}

static void set_input_kq_mask_range(const args_set_input_kq_mask & args, int32_t * data, bool causal_attn) {
    const auto & ubatch        = args.ubatch;
    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;
    const int64_t        n_kv     = args.n_kv;
    const int64_t        n_stream = args.n_stream;
    const int64_t        n_tps    = args.n_tps;
    const bool           is_2d    = ubatch->is_pos_2d();

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = (uint32_t) (s * n_tps + ii);
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto & cells = v_cells.at(seq_to_stream[seq_id]);
            const auto & rng = cells.seq_range_get(seq_id);
            GGML_ASSERT(rng.contiguous && (!is_2d || rng.mono_2d));

            int32_t lo = 0;
            int32_t hi = 0;

            if (!rng.empty) {
                const uint32_t c_lo = rng.c_lo;
                const uint32_t c_hi = std::min<uint32_t>(rng.c_hi, (uint32_t) n_kv);
                if (c_lo < c_hi) {
                    const llama_pos p1   = ubatch->pos[i];
                    const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
                    const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;
                    int64_t p_lo = INT64_MIN;
                    int64_t p_hi = causal_attn ? (int64_t) p1 : INT64_MAX;

                    switch (swa_type) {
                        case LLAMA_SWA_TYPE_NONE:
                            break;
                        case LLAMA_SWA_TYPE_STANDARD:
                            p_lo = (int64_t) p1 - (int64_t) n_swa + 1;
                            break;
                        case LLAMA_SWA_TYPE_CHUNKED:
                            GGML_ASSERT(p1 >= 0 && n_swa > 0);
                            p_lo = (int64_t) (((uint32_t) p1 / n_swa) * n_swa);
                            break;
                        case LLAMA_SWA_TYPE_SYMMETRIC: {
                            const int64_t half = (int64_t) ((int32_t) n_swa / 2);
                            p_lo = (int64_t) p1 - half;
                            p_hi = std::min(p_hi, (int64_t) p1 + half);
                        } break;
                    }

                    if (p_lo <= p_hi) {
                        uint32_t j_lo = c_lo;
                        uint32_t j_hi = c_hi;
                        if (rng.unit_step) {
                            const int64_t p0_base = (int64_t) rng.pos_lo;
                            if (p_lo > p0_base) {
                                const int64_t off = p_lo - p0_base;
                                j_lo = off >= (int64_t) (c_hi - c_lo) ? c_hi : (c_lo + (uint32_t) off);
                            }
                            if (p_hi < p0_base) {
                                j_hi = c_lo;
                            } else if (p_hi < p0_base + (int64_t) (c_hi - c_lo)) {
                                j_hi = c_lo + (uint32_t) (p_hi - p0_base + 1);
                            }
                            if (causal_attn && is_2d && j_hi > j_lo &&
                                (int64_t) cells.pos_get(j_hi - 1) == (int64_t) p1 &&
                                cells.ext_get(j_hi - 1).is_2d_gt(p1_x, p1_y)) {
                                --j_hi;
                            }
                        } else {
                            uint32_t l = c_lo, r = c_hi;
                            while (l < r) {
                                const uint32_t m = l + (r - l) / 2;
                                if ((int64_t) cells.pos_get(m) < p_lo) {
                                    l = m + 1;
                                } else {
                                    r = m;
                                }
                            }
                            j_lo = l;

                            l = j_lo;
                            r = c_hi;
                            while (l < r) {
                                const uint32_t m = l + (r - l) / 2;
                                const int64_t pm = (int64_t) cells.pos_get(m);
                                const bool keep = (pm < p_hi) ||
                                    (pm == p_hi && (!(causal_attn && is_2d && p_hi == (int64_t) p1) ||
                                                    !cells.ext_get(m).is_2d_gt(p1_x, p1_y)));
                                if (keep) {
                                    l = m + 1;
                                } else {
                                    r = m;
                                }
                            }
                            j_hi = l;
                        }
                        if (j_lo < j_hi) {
                            lo = (int32_t) j_lo;
                            hi = (int32_t) j_hi;
                        }
                    }
                }
            }

            data[2 * i + 0] = lo;
            data[2 * i + 1] = hi;
        }
    }
}

bool llama_kv_cache::can_use_range_kq_mask(const llama_ubatch & ubatch, uint32_t n_kv, bool is_full, const llama_cparams & cparams) const {
    if (hparams.use_alibi || hparams.f_max_alibi_bias != 0.0f) {
        return false;
    }

    if (is_full) {
        const uint32_t max_seq_len = cparams.kv_unified ? cparams.n_ctx : (cparams.n_ctx / std::max<uint32_t>(1, cparams.n_seq_max));
        return (!cparams.kv_unified || ubatch.n_seqs_unq == 1) &&
               (swa_type == LLAMA_SWA_TYPE_NONE || get_size() >= max_seq_len);
    }

    const bool need_2d = ubatch.is_pos_2d();
    auto seq_ok = [&](llama_seq_id seq_id) -> bool {
        if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
            return false;
        }
        const auto & cells = v_cells.at(seq_to_stream[seq_id]);
        const auto & rng = cells.seq_range_get(seq_id);
        return rng.contiguous && (!need_2d || rng.mono_2d) && (rng.empty || rng.c_hi <= n_kv);
    };

    if (ubatch.seq_id_unq != nullptr && ubatch.n_seqs_unq > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            if (!seq_ok(ubatch.seq_id_unq[s])) {
                return false;
            }
        }
        return true;
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (!seq_ok(ubatch.seq_id[i][0])) {
            return false;
        }
    }

    return true;
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv_override) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));

    const bool    is_range = dst->type == GGML_TYPE_I32;
    const int64_t n_kv     = is_range ? n_kv_override : dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(!is_range || (dst->ne[0] == 2 && n_kv >= 0));
    GGML_ASSERT(n_tokens%n_stream == 0);

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    //const int64_t t_start = ggml_time_us();

    const args_set_input_kq_mask args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.swa_type         =*/ swa_type,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
    };

    if (is_range) {
        set_input_kq_mask_range(args, (int32_t *) dst->data, causal_attn);
    } else if (dst->type == GGML_TYPE_F16) {
        set_input_kq_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
    } else {
        set_input_kq_mask_impl<float>(args, (float *) dst->data, causal_attn);
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

void llama_kv_cache::set_input_kq_mask_sparse_idx(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, int64_t n_kv) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(n_kv >= 0);

    const int64_t n_idx_max = dst->ne[0];
    const int64_t n_stream  = dst->ne[3];
    GGML_ASSERT(n_idx_max > 0);
    GGML_ASSERT(n_tokens % n_stream == 0);

    const int64_t n_tps = n_tokens / n_stream;
    const int64_t n_row = dst->ne[1];
    GGML_ASSERT(n_row >= n_tps);
    const bool    is_2d = ubatch->is_pos_2d();
    const bool    swa   = swa_type != LLAMA_SWA_TYPE_NONE;

    int32_t * data = (int32_t *) dst->data;

    // cache candidate cells per (stream, seq_id) when non-contiguous (e.g. wrapped SWA ring buffer)
    std::vector<int32_t> seq_pos_min(LLAMA_MAX_SEQ, INT32_MAX);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
    }

    std::vector<std::vector<int32_t>> seq_cands(LLAMA_MAX_SEQ);
    std::vector<uint8_t>              seq_cands_ready(LLAMA_MAX_SEQ, 0);

    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t     i      = (uint32_t) (s * n_tps + ii);
            const llama_seq_id seq_id = ubatch->seq_id[i][0];
            const auto &       cells  = v_cells.at(seq_to_stream[seq_id]);
            const auto &       rng    = cells.seq_range_get(seq_id);

            int32_t * row = data + (s * n_row + ii) * n_idx_max;
            int64_t   cnt = 0;

            if (rng.contiguous && (!is_2d || rng.mono_2d)) {
                int32_t lo = 0;
                int32_t hi = 0;
                if (!rng.empty) {
                    const uint32_t c_lo = rng.c_lo;
                    const uint32_t c_hi = std::min<uint32_t>(rng.c_hi, (uint32_t) n_kv);
                    if (c_lo < c_hi) {
                        const llama_pos p1   = ubatch->pos[i];
                        const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
                        const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;
                        int64_t p_lo = INT64_MIN;
                        int64_t p_hi = causal_attn ? (int64_t) p1 : INT64_MAX;

                        switch (swa_type) {
                            case LLAMA_SWA_TYPE_NONE:
                                break;
                            case LLAMA_SWA_TYPE_STANDARD:
                                p_lo = (int64_t) p1 - (int64_t) n_swa + 1;
                                break;
                            case LLAMA_SWA_TYPE_CHUNKED:
                                GGML_ASSERT(p1 >= 0 && n_swa > 0);
                                p_lo = (int64_t) (((uint32_t) p1 / n_swa) * n_swa);
                                break;
                            case LLAMA_SWA_TYPE_SYMMETRIC: {
                                const int64_t half = (int64_t) ((int32_t) n_swa / 2);
                                p_lo = (int64_t) p1 - half;
                                p_hi = std::min(p_hi, (int64_t) p1 + half);
                            } break;
                        }

                        if (p_lo <= p_hi) {
                            uint32_t j_lo = c_lo;
                            uint32_t j_hi = c_hi;
                            if (rng.unit_step) {
                                const int64_t p0_base = (int64_t) rng.pos_lo;
                                if (p_lo > p0_base) {
                                    const int64_t off = p_lo - p0_base;
                                    j_lo = off >= (int64_t) (c_hi - c_lo) ? c_hi : (c_lo + (uint32_t) off);
                                }
                                if (p_hi < p0_base) {
                                    j_hi = c_lo;
                                } else if (p_hi < p0_base + (int64_t) (c_hi - c_lo)) {
                                    j_hi = c_lo + (uint32_t) (p_hi - p0_base + 1);
                                }
                                if (causal_attn && is_2d && j_hi > j_lo &&
                                    (int64_t) cells.pos_get(j_hi - 1) == (int64_t) p1 &&
                                    cells.ext_get(j_hi - 1).is_2d_gt(p1_x, p1_y)) {
                                    --j_hi;
                                }
                            } else {
                                uint32_t l = c_lo, r = c_hi;
                                while (l < r) {
                                    const uint32_t m = l + (r - l) / 2;
                                    if ((int64_t) cells.pos_get(m) < p_lo) {
                                        l = m + 1;
                                    } else {
                                        r = m;
                                    }
                                }
                                j_lo = l;

                                l = j_lo;
                                r = c_hi;
                                while (l < r) {
                                    const uint32_t m = l + (r - l) / 2;
                                    const int64_t pm = (int64_t) cells.pos_get(m);
                                    const bool keep = (pm < p_hi) ||
                                        (pm == p_hi && (!(causal_attn && is_2d && p_hi == (int64_t) p1) ||
                                                        !cells.ext_get(m).is_2d_gt(p1_x, p1_y)));
                                    if (keep) {
                                        l = m + 1;
                                    } else {
                                        r = m;
                                    }
                                }
                                j_hi = l;
                            }
                            if (j_lo < j_hi) {
                                lo = (int32_t) j_lo;
                                hi = (int32_t) j_hi;
                            }
                        }
                    }
                }
                GGML_ASSERT((int64_t) (hi - lo) <= n_idx_max);
                for (int32_t c = lo; c < hi; ++c) {
                    row[cnt++] = c;
                }
            } else {
                auto & cands = seq_cands[seq_id];
                if (!seq_cands_ready[seq_id]) {
                    const uint32_t j_end = std::min<uint32_t>(cells.size(), (uint32_t) n_kv);
                    for (uint32_t j = 0; j < j_end; ++j) {
                        if (!cells.seq_has(j, seq_id)) {
                            continue;
                        }
                        const llama_pos p0 = cells.pos_get(j);
                        if (!swa || p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            cands.push_back((int32_t) j);
                        }
                    }
                    seq_cands_ready[seq_id] = 1;
                }

                const llama_pos p1   = ubatch->pos[i];
                const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
                const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

                for (const int32_t j : cands) {
                    const llama_pos p0 = cells.pos_get(j);
                    if (causal_attn) {
                        if (p0 > p1) {
                            continue;
                        }
                        if (is_2d && p0 == p1 && cells.ext_get(j).is_2d_gt(p1_x, p1_y)) {
                            continue;
                        }
                    }
                    if (swa && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        continue;
                    }
                    GGML_ASSERT(cnt < n_idx_max);
                    row[cnt++] = j;
                }
            }

            std::fill(row + cnt, row + n_idx_max, -1);
        }
        for (int64_t ii = n_tps; ii < n_row; ++ii) {
            int32_t * row = data + (s * n_row + ii) * n_idx_max;
            std::fill(row, row + n_idx_max, -1);
        }
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_k_rot(ggml_tensor * dst) const {
    if (dst == nullptr || dst == attn_rot.k || (attn_rot.buf && dst->buffer == attn_rot.buf.get())) {
        return;
    }
    for (const auto & [buft, store] : attn_rot_by_buft) {
        GGML_UNUSED(buft);
        if (dst == store.k || (store.buf && dst->buffer == store.buf.get())) {
            return;
        }
    }
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    ggml_gen_hadamard(dst);
}

void llama_kv_cache::set_input_v_rot(ggml_tensor * dst) const {
    if (dst == nullptr || dst == attn_rot.v || (attn_rot.buf && dst->buffer == attn_rot.buf.get())) {
        return;
    }
    for (const auto & [buft, store] : attn_rot_by_buft) {
        GGML_UNUSED(buft);
        if (dst == store.v || (store.buf && dst->buffer == store.buf.get())) {
            return;
        }
    }
    GGML_ASSERT(ggml_backend_buffer_is_host_accessible(dst->buffer));
    ggml_gen_hadamard(dst);
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the engram n-gram hash needs the token id
    return hparams.n_pos_per_embd() > 1 || hparams.engram_n_head > 0 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (!ubatch.token) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (!ubatch.token) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & layer : layers) {
        for (const kv_store * store : { &layer.k_store, &layer.v_store }) {
            size += store_bytes(layer, *store);
        }
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += store_bytes(layer, layer.k_store);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += store_bytes(layer, layer.v_store);
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * cur,
                ggml_tensor * shift,
                ggml_tensor * rot,
                ggml_tensor * factors,
                      float   freq_base,
                      float   freq_scale,
                   uint32_t   il) const {
    const auto & n_ctx_orig = cparams.n_ctx_orig_yarn;

    const auto & yarn_ext_factor  = cparams.yarn_ext_factor;
    const auto & yarn_beta_fast   = cparams.yarn_beta_fast;
    const auto & yarn_beta_slow   = cparams.yarn_beta_slow;
    const auto & yarn_attn_factor = cparams.yarn_attn_factor;

    const auto & n_rot     = hparams.n_rot(il);
    const auto & rope_type = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : hparams.rope_type;
    ggml_tensor * tmp;

    if (ggml_is_quantized(cur->type)) {
        // dequantize to f32 -> RoPE -> quantize back
        tmp = ggml_cast(ctx, cur, GGML_TYPE_F32);

        // rotate back
        if (rot) {
            tmp = ggml_mul_mat_aux(ctx, tmp, rot);
        }

        tmp = ggml_rope_ext(ctx, tmp,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);

        // rotate fwd
        if (rot) {
            tmp = ggml_mul_mat_aux(ctx, tmp, rot);
        }

        tmp = ggml_cpy(ctx, tmp, cur);
    } else {
        // we rotate only the first n_rot dimensions
        tmp = ggml_rope_ext_inplace(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);
    }

    return tmp;
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    // note: assumes k_rot^2 == I
    ggml_tensor * k_rot = nullptr;

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift) {
        kv_self->set_input_k_shift(k_shift);
    }

    if (k_rot) {
        kv_self->set_input_k_rot(k_rot);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    inp->k_rot = build_input_k_rot(ctx);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const int64_t n_head_kv    = hparams.n_head_kv(il);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        const int64_t shift_ne0 = (ggml_is_quantized(layer.k->type) && n_embd_nope == 0) ? n_embd_head_k : n_rot;

        ggml_tensor * k =
            ggml_view_3d(ctx, layer.k,
                shift_ne0, n_head_kv, get_size()*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_k_gqa),
                ggml_row_size(layer.k->type, n_embd_nope));

        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, get_k_rot(il), rope_factors, freq_base_l, freq_scale_l, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::reserve_state_cells(llama_seq_id dest, uint32_t count) {
    const auto & cells = v_cells[seq_to_stream.at(dest)];
    uint32_t retained = cells.get_used();
    for (const auto & position : cells.seq_pos_get(dest)) {
        if (cells.seq_count(position.second) == 1) {
            --retained;
        }
    }
    const uint64_t needed = uint64_t(retained) + count;
    if (!grow_cells(std::min<uint64_t>(size_max, needed), true)) {
        throw llama_state_capacity_error("cannot commit KV rows for the saved sequence");
    }
    if (needed <= cells.size()) {
        return;
    }
    // find_slot can also reuse single-owner rows outside another sequence's attention window.
    uint64_t reusable = cells.size() - retained;
    for (uint32_t i = 0; i < cells.size() && reusable < count; ++i) {
        if (!cells.is_empty(i) && cells.seq_count(i) == 1 && !cells.seq_has(i, dest) &&
            llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(cells.seq_get(i)) + 1)) {
            ++reusable;
        }
    }
    if (reusable < count) {
        throw llama_state_capacity_error("not enough free KV cells for the saved sequence");
    }
}

void llama_kv_cache::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    const auto it = rows.find(this);
    if (it == rows.end()) {
        return;
    }
    reserve_state_cells(dest, it->second);
}

bool llama_kv_cache::can_skip_mtp_layer() const {
    return model.arch == LLM_ARCH_QWEN4EXP && hparams.n_mtp == 0 && !layers.empty() && layers.back().v != nullptr;
}

void llama_kv_cache::state_check_data(llama_state_format_reader & io, uint32_t strm, uint32_t cell_count) const {
    const uint32_t v_trans_expected = this->v_trans ? 1 : 0;
    io.write(&v_trans_expected, sizeof(v_trans_expected));

    const uint32_t saved_n_layer = io.next_u32();
    const bool skip_mtp = can_skip_mtp_layer() && saved_n_layer == layers.size() + 1;
    if (saved_n_layer != layers.size() && !skip_mtp) {
        throw std::runtime_error("mismatched layer count");
    }

    auto check_k_layer = [&](const kv_layer & layer) {
        const auto * k = layer.k_stream[strm];
        const uint32_t n_embd_k_gqa = (uint32_t) k->ne[0];
        ggml_type saved_type = k->type;
        if (dynamic_q8_eligible) {
            const int32_t k_type_i = (int32_t) io.next_u32();
            if (k_type_i != (int32_t) GGML_TYPE_F16 && k_type_i != (int32_t) GGML_TYPE_Q8_0) {
                throw std::runtime_error("incompatible key type for dynamic Q8 KV cache");
            }
            saved_type = (ggml_type) k_type_i;
        } else {
            const int32_t k_type_i = (int32_t) k->type;
            io.write(&k_type_i, sizeof(k_type_i));
        }
        const uint64_t k_size_row = ggml_row_size(saved_type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));
        io.write_tensor(nullptr, 0, size_t(cell_count) * k_size_row);
    };
    for (const auto & layer : layers) {
        check_k_layer(layer);
    }
    if (skip_mtp) {
        // The MTP head appends one trailing full-attention layer with the last attention layer's geometry.
        check_k_layer(layers.back());
    }

    if (!this->v_trans) {
        auto check_v_layer = [&](const kv_layer & layer) {
            const auto * v = layer.v_stream[strm];
            if (!v) {
                return;
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];
            ggml_type saved_type = v->type;
            if (dynamic_q8_eligible) {
                const int32_t v_type_i = (int32_t) io.next_u32();
                if (v_type_i != (int32_t) GGML_TYPE_F16 && v_type_i != (int32_t) GGML_TYPE_Q8_0) {
                    throw std::runtime_error("incompatible value type for dynamic Q8 KV cache");
                }
                saved_type = (ggml_type) v_type_i;
            } else {
                const int32_t v_type_i = (int32_t) v->type;
                io.write(&v_type_i, sizeof(v_type_i));
            }
            const uint64_t v_size_row = ggml_row_size(saved_type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));
            io.write_tensor(nullptr, 0, size_t(cell_count) * v_size_row);
        };
        for (const auto & layer : layers) {
            check_v_layer(layer);
        }
        if (skip_mtp) {
            check_v_layer(layers.back());
        }
    } else {
        auto check_v_layer = [&](const kv_layer & layer) {
            const auto * v = layer.v_stream[strm];
            if (!v) {
                return;
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];
            const int32_t v_type_i = (int32_t) v->type;
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_type_i, sizeof(v_type_i));
            io.write(&v_size_el, sizeof(v_size_el));
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));
            io.write_tensor(nullptr, 0, size_t(n_embd_v_gqa) * cell_count * v_size_el);
        };
        for (const auto & layer : layers) {
            check_v_layer(layer);
        }
        if (skip_mtp) {
            check_v_layer(layers.back());
        }
    }
}

void llama_kv_cache::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);
    io.write(&n_stream, sizeof(n_stream));
    bool has_cells = false;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t cells = io.next_u32();
        if (cells == 0) {
            continue;
        }
        if (has_cells) {
            throw std::runtime_error("multiple non-empty streams in sequence state");
        }
        has_cells = true;
        if (cells > get_size_max()) {
            throw std::runtime_error("too many cells in sequence state");
        }
        io.note_rows(this, cells);
        io.cells(cells, 1, has_cell_ext() ? sizeof(llama_kv_cell_ext) : 0);
        state_check_data(io, s, cells);
    }
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), std::numeric_limits<llama_pos>::max());
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    GGML_UNUSED(flags);

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read_to(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read_to(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        bool capacity_error = false;
        std::string err_msg;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (const llama_state_capacity_error & err) {
            capacity_error = true;
            err_msg = err.what();
            res = false;
        } catch (const std::bad_alloc & err) {
            capacity_error = true;
            err_msg = err.what();
            res = false;
        } catch (const std::exception & err) {
            err_msg = err.what();
            capacity_error =
                std::strstr(err_msg.c_str(), "ErrorOutOfDeviceMemory") != nullptr ||
                std::strstr(err_msg.c_str(), "ErrorOutOfHostMemory") != nullptr ||
                std::strstr(err_msg.c_str(), "OutOfMemory") != nullptr ||
                std::strstr(err_msg.c_str(), "out of memory") != nullptr;
            res = false;
        } catch (...) {
            res = false;
        }

        if (!res) {
            if (!err_msg.empty()) {
                LLAMA_LOG_ERROR("%s: failed to restore kv cache: %s\n", __func__, err_msg.c_str());
            }
            if (seq_id == -1) {
                clear(true);
            } else {
                seq_rm(seq_id, -1, -1);
            }
            if (capacity_error) {
                throw llama_state_capacity_error(err_msg.empty() ? "failed to restore kv cache: out of memory" : err_msg);
            }
            throw std::runtime_error(err_msg.empty() ? "failed to restore kv cache" : "failed to restore kv cache: " + err_msg);
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        auto * k = layer.k_stream[cr.strm];
        const uint32_t n_embd_k_gqa = (uint32_t) k->ne[0];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue; // a K-only cache (MLA, indexer) keeps no V tensors
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue; // a K-only cache (MLA, indexer) keeps no V tensors
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }

    if (spill) {
        evict_ssd_pages(/*flush_dirty=*/false);
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // Plan the replacement while the old sequence still owns its rows.

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        std::vector<llama_kv_cell_ext> exts(has_cell_ext() ? cell_count : 0);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read_to(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;
                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read_to(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // The destination can give up only its exclusively owned rows.
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || (!cells.is_empty(idx) && !(cells.seq_count(idx) == 1 && cells.seq_has(idx, dest_seq_id)))) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            // the cells the sequence takes, where the cache allocates them as they are used
            reserve_state_cells(dest_seq_id, cell_count);
            sinfo = find_slot(ubatch, false, dest_seq_id);
            if (sinfo.empty()) {
                throw llama_state_capacity_error("not enough free KV cells for the saved sequence");
            }
        }

        seq_rm(dest_seq_id, -1, -1);
        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);
        // Preserve every fork-specific ext field through single-sequence restoration.
        for (uint32_t i = 0; i < exts.size(); ++i) cells.ext_set(sinfo.idxs[0][i], exts[i]);

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (!grow_cells(cell_count, true)) {
            LLAMA_LOG_ERROR("%s: no memory for %d cells in kv cache\n", __func__, cell_count);
            return false;
        }

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read_to(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read_to(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    if (cell_count > 0) {
        cells_ever_applied = true;
        cells_emptied      = false;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    if (spill && cell_count > 0) {
        spill->mark_mmap_dirty();
    }
    auto & cells = v_cells[strm];

    uint32_t v_trans;
    uint32_t n_layer;

    io.read_to(&v_trans, sizeof(v_trans));
    io.read_to(&n_layer, sizeof(n_layer));

    const bool skip_mtp = can_skip_mtp_layer() && n_layer == layers.size() + 1;
    if (n_layer != layers.size() && !skip_mtp) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    const int64_t nrot_k = dynamic_nrot_k();
    const int64_t nrot_v = dynamic_nrot_v();

    auto can_convert_dynamic = [&](ggml_type saved_type, ggml_type live_type) -> bool {
        if (!dynamic_q8_eligible) {
            return false;
        }
        return (saved_type == GGML_TYPE_F16 && live_type == GGML_TYPE_Q8_0) ||
               (saved_type == GGML_TYPE_Q8_0 && live_type == GGML_TYPE_F16);
    };

    // Cap each backend upload at 4 MiB so non-host-visible backends (e.g. Vulkan sync_staging)
    // do not request huge transient staging buffers under tight VRAM while keeping transfers bulk.
    constexpr size_t max_upload_bytes = 4 * 1024 * 1024;
    auto set_chunked = [&](ggml_tensor * dst, const void * data, size_t dst_offset, size_t count, size_t elem_size) {
        const auto * bytes = static_cast<const char *>(data);
        const size_t max_elems = elem_size > 0 ? std::max<size_t>(1, max_upload_bytes / elem_size) : count;
        size_t done = 0;
        while (done < count) {
            const size_t chunk = std::min(count - done, max_elems);
            const size_t chunk_bytes = chunk * elem_size;
            ggml_backend_tensor_set(dst, bytes + done * elem_size, dst_offset + done * elem_size, chunk_bytes);
            done += chunk;
        }
    };

    auto set_rows = [&](ggml_tensor * dst, const void * data, size_t dst_row) {
        const auto * bytes = static_cast<const char *>(data);
        if (sinfo.is_contiguous()) {
            set_chunked(dst, bytes, size_t(sinfo.head()) * dst_row, size_t(cell_count), dst_row);
            return;
        }
        // Coalesce contiguous runs (such as ring-buffer wraparound) to avoid per-cell backend syncs.
        const auto & idxs = sinfo.idxs[0];
        uint32_t i = 0;
        while (i < cell_count) {
            const uint32_t start = idxs[i];
            uint32_t run = 1;
            while (i + run < cell_count && idxs[i + run] == start + run) {
                ++run;
            }
            set_chunked(dst, bytes + size_t(i) * dst_row, size_t(start) * dst_row, size_t(run), dst_row);
            i += run;
        }
    };

    auto write_rows_converted = [&](ggml_tensor * dst, const void * src, ggml_type saved_type,
                                    uint32_t n_embd, int64_t nrot) {
        const size_t dst_row = ggml_row_size(dst->type, n_embd);
        if (saved_type == dst->type) {
            set_rows(dst, src, dst_row);
            return;
        }
        std::vector<uint8_t> converted(size_t(cell_count) * dst_row);
        if (saved_type == GGML_TYPE_F16 && dst->type == GGML_TYPE_Q8_0) {
            convert_f16_to_hadamard_q8(static_cast<const ggml_fp16_t *>(src), converted.data(),
                    cell_count, n_embd, nrot);
        } else {
            GGML_ASSERT(saved_type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_F16);
            convert_hadamard_q8_to_f16(src, reinterpret_cast<ggml_fp16_t *>(converted.data()),
                    cell_count, n_embd, nrot);
        }
        set_rows(dst, converted.data(), dst_row);
    };

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;
        auto * k = layer.k_stream[strm];
        const uint32_t n_embd_k_gqa = (uint32_t) k->ne[0];

        // Read type of key
        int32_t k_type_i_ref;
        io.read_to(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        const ggml_type saved_type = (ggml_type) k_type_i_ref;
        if (k_type_i != k_type_i_ref && !can_convert_dynamic(saved_type, k->type)) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read_to(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t saved_row = ggml_row_size(saved_type, n_embd_k_gqa);
        if (saved_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, saved_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            const void * src = io.read(size_t(cell_count) * saved_row);
            write_rows_converted(k, src, saved_type, n_embd_k_gqa, nrot_k);
        }
    }

    if (skip_mtp) {
        const auto & ref = layers.back();
        const auto * k = ref.k_stream[strm];
        int32_t k_type_i_ref;
        io.read_to(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        const ggml_type saved_type = (ggml_type) k_type_i_ref;
        if (k_type_i != k_type_i_ref && !can_convert_dynamic(saved_type, k->type)) {
            LLAMA_LOG_ERROR("%s: mismatched trailing MTP key type (%d != %d)\n", __func__, k_type_i, k_type_i_ref);
            return false;
        }
        uint64_t k_size_row_ref;
        io.read_to(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t saved_row = ggml_row_size(saved_type, k->ne[0]);
        if (saved_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched trailing MTP key row size (%zu != %zu)\n", __func__, saved_row, (size_t) k_size_row_ref);
            return false;
        }
        if (cell_count) {
            io.skip(size_t(cell_count) * saved_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;
            auto * v = layer.v_stream[strm];
            if (!v) {
                continue; // a K-only cache (MLA, indexer) keeps no V tensors
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Read type of value
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            const ggml_type saved_type = (ggml_type) v_type_i_ref;
            if (v_type_i != v_type_i_ref && !can_convert_dynamic(saved_type, v->type)) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read_to(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t saved_row = ggml_row_size(saved_type, n_embd_v_gqa);
            if (saved_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, saved_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                const void * src = io.read(size_t(cell_count) * saved_row);
                write_rows_converted(v, src, saved_type, n_embd_v_gqa, nrot_v);
            }
        }
        if (skip_mtp) {
            const auto & ref = layers.back();
            const auto * v = ref.v_stream[strm];
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            const ggml_type saved_type = (ggml_type) v_type_i_ref;
            if (v_type_i != v_type_i_ref && !can_convert_dynamic(saved_type, v->type)) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP value type (%d != %d)\n", __func__, v_type_i, v_type_i_ref);
                return false;
            }
            uint64_t v_size_row_ref;
            io.read_to(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t saved_row = ggml_row_size(saved_type, v->ne[0]);
            if (saved_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP value row size (%zu != %zu)\n", __func__, saved_row, (size_t) v_size_row_ref);
                return false;
            }
            if (cell_count) {
                io.skip(size_t(cell_count) * saved_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;
            auto * v = layer.v_stream[strm];
            if (!v) {
                continue; // a K-only cache (MLA, indexer) keeps no V tensors
            }
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];

            // Read type of value
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read_to(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read_to(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells
                    const uint32_t h = sinfo.head();
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (h + size_t(j) * cells.size()) * v_size_el;
                        set_chunked(v, io.read(size_t(cell_count) * v_size_el), dst_offset, size_t(cell_count), v_size_el);
                    }
                } else {
                    // Coalesce contiguous runs (such as ring-buffer wraparound) to avoid per-cell backend syncs.
                    const auto & idxs = sinfo.idxs[0];
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const uint8_t * src = io.read(size_t(cell_count) * v_size_el);
                        const size_t row_base = size_t(j) * cells.size();
                        uint32_t i = 0;
                        while (i < cell_count) {
                            const uint32_t start = idxs[i];
                            uint32_t run = 1;
                            while (i + run < cell_count && idxs[i + run] == start + run) {
                                ++run;
                            }
                            const size_t dst_offset = (row_base + start) * v_size_el;
                            set_chunked(v, src + size_t(i) * v_size_el, dst_offset, size_t(run), v_size_el);
                            i += run;
                        }
                    }
                }
            }
        }
        if (skip_mtp) {
            const auto & ref = layers.back();
            const auto * v = ref.v_stream[strm];
            const uint32_t n_embd_v_gqa = (uint32_t) v->ne[0];
            int32_t v_type_i_ref;
            io.read_to(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP value type (%d != %d)\n", __func__, v_type_i, v_type_i_ref);
                return false;
            }
            uint32_t v_size_el_ref;
            io.read_to(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP value element size (%zu != %zu)\n", __func__, v_size_el, (size_t) v_size_el_ref);
                return false;
            }
            uint32_t n_embd_v_gqa_ref;
            io.read_to(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP GQA embedding size (%u != %u)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref);
                return false;
            }
            if (cell_count) {
                io.skip(size_t(n_embd_v_gqa) * cell_count * v_size_el);
            }
        }
    }

    if (spill) {
        evict_ssd_pages(/*flush_dirty=*/true);
    }

    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::save_precompute() {
    if (ubatches.empty()) { return false; }
    precompute_undo = kv->save_ubatch_metadata(sinfos[i_cur]);
    return true;
}

bool llama_kv_cache_context::restore_precompute() noexcept {
    if (!precompute_undo) { return true; }
    const bool restored = kv->restore_ubatch_metadata(*precompute_undo);
    precompute_undo.reset();
    return restored;
}

void llama_kv_cache_context::discard_precompute() noexcept { precompute_undo.reset(); }

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv = kv->get_n_kv(sinfos[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

bool llama_kv_cache_context::is_kv_tensor_host_pinned(const ggml_tensor * t) const {
    return kv != nullptr && kv->is_tensor_host_pinned(t);
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_generation() const {
    return kv->get_generation();
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_k_rot(ggml_context * ctx) const {
    return kv->build_input_k_rot(ctx);
}

ggml_tensor * llama_kv_cache_context::build_input_v_rot(ggml_context * ctx) const {
    return kv->build_input_v_rot(ctx);
}

ggml_tensor * llama_kv_cache_context::get_k_rot(int32_t il) const {
    return kv->get_k_rot(il);
}

ggml_tensor * llama_kv_cache_context::get_v_rot(int32_t il) const {
    return kv->get_v_rot(il);
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

bool llama_kv_cache_context::can_use_range_kq_mask(const llama_ubatch & ubatch, const llama_cparams & cparams) const {
    return kv->can_use_range_kq_mask(ubatch, n_kv, ubatches.empty(), cparams);
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn, n_kv);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_k_rot(ggml_tensor * dst) const {
    kv->set_input_k_rot(dst);
}

void llama_kv_cache_context::set_input_v_rot(ggml_tensor * dst) const {
    kv->set_input_v_rot(dst);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const { return v_cells.at(seq_to_stream.at(seq_id)); }
