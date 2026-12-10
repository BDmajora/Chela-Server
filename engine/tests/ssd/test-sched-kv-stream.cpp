// SPDX-License-Identifier: Apache-2.0
// Cross-backend async layer-ahead spilled KV cache streaming tests.
// Exercises both discrete async-DMA and UMA host-direct kv_stream_v1 backends
// deterministically on CPU-only CI, plus real CUDA/Metal GPU hardware when present.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct mock_kv_stream_stats {
    std::atomic<int> create_calls{0};
    std::atomic<int> destroy_calls{0};
    std::atomic<int> record_release_calls{0};
    std::atomic<int> wait_release_calls{0};
    std::atomic<int> copy_h2d_calls{0};
    std::atomic<int> record_ready_calls{0};
    std::atomic<int> wait_ready_calls{0};
    std::atomic<int> wait_host_read_calls{0};
    std::atomic<int> patch_h2d_calls{0};
    std::atomic<int> synchronize_calls{0};
    std::atomic<size_t> copy_h2d_bytes{0};
    std::atomic<size_t> patch_h2d_bytes{0};
};

struct mock_gpu_state {
    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend             backend{};
    ggml_backend_buffer_type buft{};
    ggml_backend_t           cpu = nullptr;
    bool                     host_direct = false;
    bool                     add_copy_delay = false;
    mock_kv_stream_stats     stats{};
};

struct mock_kv_stream_ctx {
    mock_gpu_state * st = nullptr;
    std::atomic<uint64_t> next_rel{1};
    std::atomic<uint64_t> next_rdy{1};
};

static void * mock_kv_create(ggml_backend_t compute_backend, ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(compute_backend->context);
    if (!st || buft != &st->buft) {
        return nullptr;
    }
    st->stats.create_calls.fetch_add(1, std::memory_order_relaxed);
    auto * ctx = new mock_kv_stream_ctx();
    ctx->st = st;
    return ctx;
}

static void mock_kv_destroy(void * stream_ctx) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (!ctx) {
        return;
    }
    ctx->st->stats.destroy_calls.fetch_add(1, std::memory_order_relaxed);
    delete ctx;
}

static uint64_t mock_kv_record_release(void * stream_ctx, ggml_backend_t) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    ctx->st->stats.record_release_calls.fetch_add(1, std::memory_order_relaxed);
    return ctx->next_rel.fetch_add(1, std::memory_order_relaxed);
}

static bool mock_kv_wait_release(void * stream_ctx, uint64_t release_token) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (release_token != 0) {
        ctx->st->stats.wait_release_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

static bool mock_kv_copy_h2d(void * stream_ctx, struct ggml_tensor * dst, size_t dst_off,
        const void * src, size_t nbytes) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (!dst || !dst->data || (!src && nbytes > 0)) {
        return false;
    }
    if (ctx->st->add_copy_delay) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (nbytes > 0) {
        std::memcpy(static_cast<char *>(dst->data) + dst_off, src, nbytes);
    }
    ctx->st->stats.copy_h2d_calls.fetch_add(1, std::memory_order_relaxed);
    ctx->st->stats.copy_h2d_bytes.fetch_add(nbytes, std::memory_order_relaxed);
    return true;
}

static uint64_t mock_kv_record_ready(void * stream_ctx) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    ctx->st->stats.record_ready_calls.fetch_add(1, std::memory_order_relaxed);
    return ctx->next_rdy.fetch_add(1, std::memory_order_relaxed);
}

static bool mock_kv_wait_ready(void * stream_ctx, ggml_backend_t, uint64_t ready_token) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (ready_token != 0) {
        ctx->st->stats.wait_ready_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

static bool mock_kv_wait_host_read(void * stream_ctx, uint64_t ready_token) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (ready_token != 0) {
        ctx->st->stats.wait_host_read_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

static bool mock_kv_patch_h2d(void * stream_ctx, ggml_backend_t,
        struct ggml_tensor * dst, size_t dst_off, const void * src, size_t nbytes) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    if (!dst || !dst->data || (!src && nbytes > 0)) {
        return false;
    }
    if (nbytes > 0) {
        std::memcpy(static_cast<char *>(dst->data) + dst_off, src, nbytes);
    }
    ctx->st->stats.patch_h2d_calls.fetch_add(1, std::memory_order_relaxed);
    ctx->st->stats.patch_h2d_bytes.fetch_add(nbytes, std::memory_order_relaxed);
    return true;
}

static void mock_kv_synchronize(void * stream_ctx) {
    auto * ctx = static_cast<mock_kv_stream_ctx *>(stream_ctx);
    ctx->st->stats.synchronize_calls.fetch_add(1, std::memory_order_relaxed);
}

static const struct ggml_backend_kv_stream_i * mock_kv_api_discrete(void) {
    static const struct ggml_backend_kv_stream_i api = {
        GGML_BACKEND_KV_STREAM_VERSION,
        sizeof(struct ggml_backend_kv_stream_i),
        0,
        mock_kv_create,
        mock_kv_destroy,
        mock_kv_record_release,
        mock_kv_wait_release,
        mock_kv_copy_h2d,
        mock_kv_record_ready,
        mock_kv_wait_ready,
        mock_kv_wait_host_read,
        mock_kv_patch_h2d,
        mock_kv_synchronize,
    };
    return &api;
}

static const struct ggml_backend_kv_stream_i * mock_kv_api_host_direct(void) {
    static const struct ggml_backend_kv_stream_i api = {
        GGML_BACKEND_KV_STREAM_VERSION,
        sizeof(struct ggml_backend_kv_stream_i),
        GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT,
        mock_kv_create,
        mock_kv_destroy,
        mock_kv_record_release,
        mock_kv_wait_release,
        mock_kv_copy_h2d,
        mock_kv_record_ready,
        mock_kv_wait_ready,
        nullptr,
        mock_kv_patch_h2d,
        mock_kv_synchronize,
    };
    return &api;
}

const char * mock_reg_name(ggml_backend_reg_t) { return "mock_kv_reg"; }
size_t mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t mock_reg_dev_get(ggml_backend_reg_t reg, size_t) {
    return &static_cast<mock_gpu_state *>(reg->context)->device;
}

bool mock_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    if (!buft || !buft->device) {
        return false;
    }
    auto * st = static_cast<mock_gpu_state *>(buft->device->context);
    return st && st->host_direct && buft == &st->buft;
}

void * mock_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    if (std::strcmp(name, GGML_BACKEND_KV_STREAM_PROC_NAME) == 0) {
        return st->host_direct ? (void *) mock_kv_api_host_direct : (void *) mock_kv_api_discrete;
    }
    if (st->host_direct && std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return (void *) mock_buft_is_host_accessible;
    }
    return nullptr;
}

const char * mock_buft_name(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->device->context);
    return st->host_direct ? "MockUMA_KV" : "MockGPU_KV";
}
bool mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }
size_t mock_buft_alignment(ggml_backend_buffer_type_t) { return 32; }

void mock_buf_free(ggml_backend_buffer_t buffer) {
#ifdef _WIN32
    _aligned_free(buffer->context);
#else
    std::free(buffer->context);
#endif
}
void * mock_buf_get_base(ggml_backend_buffer_t buffer) { return buffer->context; }
void mock_buf_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t offs, size_t size) {
    std::memset(static_cast<char *>(t->data) + offs, v, size);
}
void mock_buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offs, size_t size) {
    std::memcpy(static_cast<char *>(t->data) + offs, data, size);
}
void mock_buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offs, size_t size) {
    std::memcpy(data, static_cast<const char *>(t->data) + offs, size);
}
bool mock_buf_cpy(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t v) {
    std::memset(buffer->context, v, buffer->size);
}

ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t alloc_size = (std::max<size_t>(size, 4096) + 4095) & ~size_t(4095);
    void * data = nullptr;
#ifdef _WIN32
    data = _aligned_malloc(alloc_size, 4096);
#else
    if (posix_memalign(&data, 4096, alloc_size) != 0) {
        data = nullptr;
    }
#endif
    if (!data) {
        return nullptr;
    }
    static const ggml_backend_buffer_i iface = {
        mock_buf_free,
        mock_buf_get_base,
        nullptr,
        mock_buf_memset,
        mock_buf_set,
        mock_buf_get,
        nullptr,
        nullptr,
        mock_buf_cpy,
        mock_buf_clear,
        nullptr,
        nullptr,
    };
    return ggml_backend_buffer_init(buft, iface, data, alloc_size);
}

const char * mock_dev_name(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->host_direct ? "MockUMA0" : "MockGPU0";
}
const char * mock_dev_desc(ggml_backend_dev_t dev) { return mock_dev_name(dev); }
void mock_dev_memory(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
    *free_mem  = size_t(4) << 30;
    *total_mem = size_t(8) << 30;
}
enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->host_direct ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}
void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->type = mock_dev_type(dev);
    props->memory_free = size_t(4) << 30;
    props->memory_total = size_t(8) << 30;
}
ggml_backend_t mock_dev_init(ggml_backend_dev_t dev, const char *) {
    return &static_cast<mock_gpu_state *>(dev->context)->backend;
}
ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t dev) {
    return &static_cast<mock_gpu_state *>(dev->context)->buft;
}
bool mock_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return ggml_backend_supports_op(st->cpu, op);
}
bool mock_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return buft == &st->buft;
}

const char * mock_be_name(ggml_backend_t be) { return mock_dev_name(be->device); }
void mock_be_free(ggml_backend_t) {}
enum ggml_status mock_be_graph_compute(ggml_backend_t be, ggml_cgraph * graph) {
    auto * st = static_cast<mock_gpu_state *>(be->context);
    return ggml_backend_graph_compute(st->cpu, graph);
}

void init_mock_gpu(mock_gpu_state & st, ggml_backend_t cpu, bool host_direct, bool add_delay) {
    st.cpu            = cpu;
    st.host_direct    = host_direct;
    st.add_copy_delay = add_delay;

    static const ggml_backend_reg_i reg_iface = {
        mock_reg_name,
        mock_reg_dev_count,
        mock_reg_dev_get,
        mock_reg_get_proc_address,
    };
    static const ggml_backend_buffer_type_i buft_iface = {
        mock_buft_name,
        mock_buft_alloc,
        mock_buft_alignment,
        nullptr,
        nullptr,
        mock_buft_is_host,
    };
    static const ggml_backend_device_i dev_iface = {
        mock_dev_name,
        mock_dev_desc,
        mock_dev_memory,
        mock_dev_type,
        mock_dev_props,
        mock_dev_init,
        mock_dev_buft,
        nullptr,
        nullptr,
        mock_dev_supports_op,
        mock_dev_supports_buft,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };
    static const ggml_backend_i be_iface = {
        mock_be_name,
        mock_be_free,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        mock_be_graph_compute,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    };

    st.reg.api_version = GGML_BACKEND_API_VERSION;
    st.reg.iface       = reg_iface;
    st.reg.context     = &st;

    st.device.iface   = dev_iface;
    st.device.reg     = &st.reg;
    st.device.context = &st;

    st.buft.iface   = buft_iface;
    st.buft.device  = &st.device;
    st.buft.context = &st;

    st.backend.guid    = nullptr;
    st.backend.iface   = be_iface;
    st.backend.device  = &st.device;
    st.backend.context = &st;
}

float det_val(size_t idx, float scale) {
    const uint32_t h = static_cast<uint32_t>((idx * 2654435761u) ^ (idx >> 3));
    return (static_cast<float>(h % 2001u) - 1000.0f) * scale;
}

void fill_f32_tensor(ggml_tensor * t, float scale, size_t seed) {
    const size_t n = ggml_nelements(t);
    std::vector<float> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = det_val(i + seed, scale);
    }
    ggml_backend_tensor_set(t, vals.data(), 0, n * sizeof(float));
}

void fill_kv_tensor(ggml_tensor * t, size_t seed) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::vector<float> row_f32(static_cast<size_t>(ne0));
    std::vector<uint8_t> row_raw(ggml_row_size(t->type, ne0));
    const auto * traits = ggml_get_type_traits_cpu(t->type);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            row_f32[static_cast<size_t>(c)] = det_val(seed + static_cast<size_t>(r * ne0 + c), 0.001f);
        }
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(row_raw.data(), row_f32.data(), row_raw.size());
        } else {
            traits->from_float(row_f32.data(), row_raw.data(), ne0);
        }
        ggml_backend_tensor_set(t, row_raw.data(), static_cast<size_t>(r) * t->nb[1], row_raw.size());
    }
}

bool check_bitwise_equal(const std::vector<float> & a, const std::vector<float> & b, const char * label) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        return false;
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a[i], sizeof(ba));
            std::memcpy(&bb, &b[i], sizeof(bb));
            if (ba != bb) {
                std::fprintf(stderr, "FAIL [%s]: mismatch at %zu: %.8g (0x%08x) vs %.8g (0x%08x)\n",
                    label, i, a[i], ba, b[i], bb);
                return false;
            }
        }
    }
    return true;
}

// Test 1: Multi-layer SSD_KV with SET_ROWS (I64 single-row, I32 fragmented multi-row, contiguous
// multi-row), permuted 4D views, shared-KV zero-copy slot residency reuse, and multi-pass graph reuse.
bool test_multi_layer_set_rows_and_reuse(bool host_direct, int slots_setting, ggml_type kv_type) {
    char env_buf[16];
    std::snprintf(env_buf, sizeof(env_buf), "%d", slots_setting);
    set_env_var("GGML_SCHED_KV_STREAM_SLOTS", env_buf);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);

    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, host_direct, /*add_delay=*/true);

    const int64_t head_dim = 32;
    const int64_t n_head   = 2;
    const int64_t d_kv     = head_dim * n_head;
    const int64_t n_cells  = 64;
    const int64_t n_kv     = 48;

    auto run_config = [&](bool use_gpu, std::vector<std::vector<float>> & pass_outputs, mock_kv_stream_stats * out_stats) -> bool {
        ggml_init_params p_kv = { 64 * 1024, nullptr, true };
        ggml_context * ctx_kv = ggml_init(p_kv);
        ggml_tensor * k0 = ggml_new_tensor_2d(ctx_kv, kv_type, d_kv, n_cells);
        ggml_tensor * k1 = ggml_new_tensor_2d(ctx_kv, kv_type, d_kv, n_cells);
        ggml_tensor * k2 = ggml_new_tensor_2d(ctx_kv, kv_type, d_kv, n_cells);
        ggml_set_name(k0, "kv_k0");
        ggml_set_name(k1, "kv_k1");
        ggml_set_name(k2, "kv_k2");

        ggml_backend_buffer_t buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv, ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(buf_kv, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        fill_kv_tensor(k0, 100);
        fill_kv_tensor(k1, 20000);
        fill_kv_tensor(k2, 40000);

        ggml_init_params p_w = { 64 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p_w);
        ggml_tensor * w_proj = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, d_kv, d_kv);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(
            ctx_w, use_gpu ? &gpu.buft : ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill_f32_tensor(w_proj, 0.002f, 777);

        ggml_init_params p_g = { 256 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);

        ggml_tensor * x0    = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d_kv, 1);
        ggml_tensor * x1    = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d_kv, 6);
        ggml_tensor * x2    = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d_kv, 3);
        ggml_tensor * q_vec = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, head_dim, 1, n_head);
        ggml_tensor * idx0  = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I64, 1);
        ggml_tensor * idx1  = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, 6);
        ggml_tensor * idx2  = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I64, 3);
        ggml_set_input(x0);
        ggml_set_input(x1);
        ggml_set_input(x2);
        ggml_set_input(q_vec);
        ggml_set_input(idx0);
        ggml_set_input(idx1);
        ggml_set_input(idx2);

        // Layer 0: GPU proj -> CPU SET_ROWS (I64, 1 row) -> GPU permuted 3D read
        ggml_tensor * p0  = ggml_mul_mat(ctx_g, w_proj, x0);
        ggml_tensor * sr0 = ggml_set_rows(ctx_g, k0, p0, idx0);
        ggml_tensor * v0  = ggml_view_3d(ctx_g, k0, head_dim, n_head, n_kv,
            ggml_row_size(kv_type, head_dim), ggml_row_size(kv_type, d_kv), 0);
        ggml_tensor * vp0 = ggml_permute(ctx_g, v0, 0, 2, 1, 3); // (head_dim, n_kv, n_head)
        ggml_tensor * o0  = ggml_mul_mat(ctx_g, vp0, q_vec);

        // Layer 1: GPU proj -> CPU SET_ROWS (I32, 6 rows including out-of-view rows >= n_kv) -> GPU read
        ggml_tensor * p1  = ggml_mul_mat(ctx_g, w_proj, x1);
        ggml_tensor * sr1 = ggml_set_rows(ctx_g, k1, p1, idx1);
        ggml_tensor * v1  = ggml_view_3d(ctx_g, k1, head_dim, n_head, n_kv,
            ggml_row_size(kv_type, head_dim), ggml_row_size(kv_type, d_kv), 0);
        ggml_tensor * vp1 = ggml_permute(ctx_g, v1, 0, 2, 1, 3);
        ggml_tensor * o1  = ggml_mul_mat(ctx_g, vp1, q_vec);

        // Layer 2: GPU proj -> CPU SET_ROWS (I64, 3 contiguous rows) -> GPU read
        ggml_tensor * p2  = ggml_mul_mat(ctx_g, w_proj, x2);
        ggml_tensor * sr2 = ggml_set_rows(ctx_g, k2, p2, idx2);
        ggml_tensor * v2  = ggml_view_3d(ctx_g, k2, head_dim, n_head, n_kv,
            ggml_row_size(kv_type, head_dim), ggml_row_size(kv_type, d_kv), 0);
        ggml_tensor * vp2 = ggml_permute(ctx_g, v2, 0, 2, 1, 3);
        ggml_tensor * o2  = ggml_mul_mat(ctx_g, vp2, q_vec);

        // Layer 3: shared-KV reuse of k2 with no new writer (Gemma 4 pattern)
        ggml_tensor * v3  = ggml_view_3d(ctx_g, k2, head_dim, n_head, n_kv,
            ggml_row_size(kv_type, head_dim), ggml_row_size(kv_type, d_kv), 0);
        ggml_tensor * vp3 = ggml_permute(ctx_g, v3, 0, 2, 1, 3);
        ggml_tensor * o3  = ggml_mul_mat(ctx_g, vp3, q_vec);

        ggml_tensor * sum = ggml_add(ctx_g, ggml_add(ctx_g, o0, o1), ggml_add(ctx_g, o2, o3));
        ggml_set_output(sum);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 128, false);
        ggml_build_forward_expand(gf, sr0);
        ggml_build_forward_expand(gf, o0);
        ggml_build_forward_expand(gf, sr1);
        ggml_build_forward_expand(gf, o1);
        ggml_build_forward_expand(gf, sr2);
        ggml_build_forward_expand(gf, o2);
        ggml_build_forward_expand(gf, o3);
        ggml_build_forward_expand(gf, sum);

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = use_gpu
            ? ggml_backend_sched_new(backends, bufts, 2, 512, false, true)
            : ggml_backend_sched_new(&cpu, &bufts[1], 1, 512, false, true);

        if (use_gpu) {
            // Pin the attention-like readers onto the mock GPU just as llama_context::graph_get_cb does.
            ggml_backend_sched_set_tensor_backend(sched, o0, &gpu.backend);
            ggml_backend_sched_set_tensor_backend(sched, o1, &gpu.backend);
            ggml_backend_sched_set_tensor_backend(sched, o2, &gpu.backend);
            ggml_backend_sched_set_tensor_backend(sched, o3, &gpu.backend);
        }

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            std::fprintf(stderr, "FAIL: alloc_graph failed\n");
            ggml_backend_sched_free(sched);
            ggml_free(ctx_g);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_w);
            ggml_backend_buffer_free(buf_kv);
            ggml_free(ctx_kv);
            return false;
        }

        pass_outputs.clear();
        for (int pass = 0; pass < 4; ++pass) {
            fill_f32_tensor(x0, 0.01f, static_cast<size_t>(pass * 1000 + 1));
            fill_f32_tensor(x1, 0.01f, static_cast<size_t>(pass * 1000 + 200));
            fill_f32_tensor(x2, 0.01f, static_cast<size_t>(pass * 1000 + 600));
            fill_f32_tensor(q_vec, 0.02f, static_cast<size_t>(pass * 1000 + 900));

            int64_t i0 = (pass * 5 + 3) % n_kv;
            int32_t i1[6] = {
                (pass * 3 + 1) % (int) n_kv,
                (pass * 3 + 2) % (int) n_kv,
                (pass * 3 + 10) % (int) n_kv,
                (int) n_kv + 2, // outside view [0, n_kv) -> must be clipped cleanly
                (pass * 3 + 30) % (int) n_kv,
                (int) n_cells - 1, // outside view -> clipped
            };
            int64_t i2[3] = {
                (pass * 4 + 2) % (n_kv - 3),
                (pass * 4 + 2) % (n_kv - 3) + 1,
                (pass * 4 + 2) % (n_kv - 3) + 2,
            };
            ggml_backend_tensor_set(idx0, &i0, 0, sizeof(i0));
            ggml_backend_tensor_set(idx1, i1, 0, sizeof(i1));
            ggml_backend_tensor_set(idx2, i2, 0, sizeof(i2));

            if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL: graph_compute failed at pass %d\n", pass);
                ggml_backend_sched_free(sched);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(buf_w);
                ggml_free(ctx_w);
                ggml_backend_buffer_free(buf_kv);
                ggml_free(ctx_kv);
                return false;
            }

            std::vector<float> out(ggml_nelements(sum));
            ggml_backend_tensor_get(sum, out.data(), 0, out.size() * sizeof(float));
            pass_outputs.push_back(std::move(out));
        }

        if (out_stats) {
            out_stats->copy_h2d_calls.store(gpu.stats.copy_h2d_calls.load());
            out_stats->patch_h2d_calls.store(gpu.stats.patch_h2d_calls.load());
            out_stats->record_release_calls.store(gpu.stats.record_release_calls.load());
            out_stats->wait_ready_calls.store(gpu.stats.wait_ready_calls.load());
            out_stats->wait_host_read_calls.store(gpu.stats.wait_host_read_calls.load());
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        ggml_backend_buffer_free(buf_kv);
        ggml_free(ctx_kv);
        return true;
    };

    std::vector<std::vector<float>> ref_outs, gpu_outs;
    mock_kv_stream_stats st_after;
    if (!run_config(false, ref_outs, nullptr) || !run_config(true, gpu_outs, &st_after)) {
        ggml_backend_free(cpu);
        return false;
    }

    char label[128];
    std::snprintf(label, sizeof(label), "multi_layer(uma=%d,slots=%d,type=%s)",
        host_direct ? 1 : 0, slots_setting, ggml_type_name(kv_type));

    for (size_t p = 0; p < ref_outs.size(); ++p) {
        if (!check_bitwise_equal(ref_outs[p], gpu_outs[p], label)) {
            ggml_backend_free(cpu);
            return false;
        }
    }

    // Verify streaming actually happened and Layer 3 hit zero-copy reuse on both 1-slot and 2-slot!
    if (st_after.copy_h2d_calls.load() == 0 || st_after.patch_h2d_calls.load() == 0) {
        std::fprintf(stderr, "FAIL [%s]: expected copy_h2d (%d) and patch_h2d (%d) > 0\n",
            label, st_after.copy_h2d_calls.load(), st_after.patch_h2d_calls.load());
        ggml_backend_free(cpu);
        return false;
    }
    if (st_after.copy_h2d_calls.load() != 3 * 4) {
        std::fprintf(stderr, "FAIL [%s]: expected 12 copy_h2d calls (Layer 3 zero-copy reuse), got %d\n",
            label, st_after.copy_h2d_calls.load());
        ggml_backend_free(cpu);
        return false;
    }
    if (!host_direct && st_after.wait_host_read_calls.load() == 0) {
        std::fprintf(stderr, "FAIL [%s]: expected wait_host_read calls > 0 for discrete SET_ROWS safety\n", label);
        ggml_backend_free(cpu);
        return false;
    }

    ggml_backend_free(cpu);
    return true;
}

// Test 2: Adversarial ordering (SET_ROWS for Group 1 runs BEFORE Group 0's read on a 1-slot ring)
// plus a non-SET_ROWS GGML_OP_CPY writer. Must never deadlock and must be bitwise identical.
bool test_adversarial_and_non_set_rows_writers() {
    set_env_var("GGML_SCHED_KV_STREAM_SLOTS", "1");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);

    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, /*host_direct=*/false, /*add_delay=*/true);

    const int64_t d = 32;
    const int64_t n_rows = 32;

    auto run_config = [&](bool use_gpu, std::vector<float> & out) -> bool {
        ggml_init_params p_kv = { 64 * 1024, nullptr, true };
        ggml_context * ctx_kv = ggml_init(p_kv);
        ggml_tensor * k0 = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, d, n_rows);
        ggml_tensor * k1 = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, d, n_rows);
        ggml_tensor * k2 = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, d, n_rows);
        ggml_backend_buffer_t buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv, ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(buf_kv, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        fill_kv_tensor(k0, 11);
        fill_kv_tensor(k1, 222);
        fill_kv_tensor(k2, 3333);

        ggml_init_params p_g = { 256 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        ggml_tensor * row_in = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d, 2);
        ggml_tensor * idx1   = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I64, 2);
        ggml_tensor * full2  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d, n_rows);
        ggml_tensor * q      = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d, 1);
        ggml_set_input(row_in);
        ggml_set_input(idx1);
        ggml_set_input(full2);
        ggml_set_input(q);

        // Adversarial order: write k1 FIRST (before k0 is read!), then read k0, then read k1,
        // then mutate k2 via non-SET_ROWS GGML_OP_CPY, then read k2!
        ggml_tensor * sr1  = ggml_set_rows(ctx_g, k1, row_in, idx1);
        ggml_tensor * o0   = ggml_mul_mat(ctx_g, k0, q);
        ggml_tensor * o1   = ggml_mul_mat(ctx_g, k1, q);
        ggml_tensor * cpy2 = ggml_cpy(ctx_g, full2, k2);
        ggml_tensor * o2   = ggml_mul_mat(ctx_g, k2, q);
        ggml_tensor * sum  = ggml_add(ctx_g, ggml_add(ctx_g, o0, o1), o2);
        ggml_set_output(sum);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 64, false);
        ggml_build_forward_expand(gf, sr1);
        ggml_build_forward_expand(gf, o0);
        ggml_build_forward_expand(gf, o1);
        ggml_build_forward_expand(gf, cpy2);
        ggml_build_forward_expand(gf, o2);
        ggml_build_forward_expand(gf, sum);

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = use_gpu
            ? ggml_backend_sched_new(backends, bufts, 2, 256, false, true)
            : ggml_backend_sched_new(&cpu, &bufts[1], 1, 256, false, true);

        if (use_gpu) {
            ggml_backend_sched_set_tensor_backend(sched, o0, &gpu.backend);
            ggml_backend_sched_set_tensor_backend(sched, o1, &gpu.backend);
            ggml_backend_sched_set_tensor_backend(sched, o2, &gpu.backend);
        }

        // Exercise prepare_graph -> reserve_prepared -> alloc_prepared accounting!
        size_t req_sizes[2] = { 0, 0 };
        if (!ggml_backend_sched_prepare_graph(sched, gf, req_sizes) ||
            !ggml_backend_sched_reserve_prepared(sched, gf) ||
            !ggml_backend_sched_alloc_prepared(sched, gf)) {
            std::fprintf(stderr, "FAIL: prepare/reserve/alloc_prepared failed\n");
            ggml_backend_sched_free(sched);
            ggml_free(ctx_g);
            ggml_backend_buffer_free(buf_kv);
            ggml_free(ctx_kv);
            return false;
        }
        if (use_gpu) {
            const size_t actual_gpu_bytes = ggml_backend_sched_get_buffer_size(sched, &gpu.backend);
            if (actual_gpu_bytes == 0 || actual_gpu_bytes > req_sizes[0] + 65536) {
                std::fprintf(stderr, "FAIL: unexpected GPU buffer size actual=%zu vs req=%zu\n",
                    actual_gpu_bytes, req_sizes[0]);
                ggml_backend_sched_free(sched);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(buf_kv);
                ggml_free(ctx_kv);
                return false;
            }
        }

        fill_f32_tensor(row_in, 0.05f, 404);
        fill_f32_tensor(full2, 0.03f, 808);
        fill_f32_tensor(q, 0.02f, 909);
        int64_t idxs[2] = { 5, 19 };
        ggml_backend_tensor_set(idx1, idxs, 0, sizeof(idxs));

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: adversarial graph_compute failed\n");
            ggml_backend_sched_free(sched);
            ggml_free(ctx_g);
            ggml_backend_buffer_free(buf_kv);
            ggml_free(ctx_kv);
            return false;
        }

        out.resize(ggml_nelements(sum));
        ggml_backend_tensor_get(sum, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_sched_free(sched);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_kv);
        ggml_free(ctx_kv);
        return true;
    };

    std::vector<float> ref_out, gpu_out;
    if (!run_config(false, ref_out) || !run_config(true, gpu_out)) {
        ggml_backend_free(cpu);
        return false;
    }
    // Test 2b: Registry with flags=0 (like Vulkan) exposing a host-accessible iGPU buft
    // exercises per-device host-direct detection alongside discrete GPUs.
    auto run_mixed_registry_uma = [&]() -> bool {
        mock_gpu_state uma_gpu;
        init_mock_gpu(uma_gpu, cpu, /*host_direct=*/true, /*add_delay=*/false);
        // Override proc_address to return the flags=0 API (like Vulkan's shared registry)
        // while keeping ggml_backend_buft_is_host_accessible returning true for this device.
        uma_gpu.reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, GGML_BACKEND_KV_STREAM_PROC_NAME) == 0) {
                return (void *) mock_kv_api_discrete;
            }
            if (std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
                return (void *) mock_buft_is_host_accessible;
            }
            return nullptr;
        };
        ggml_init_params p_kv = { 64 * 1024, nullptr, true };
        ggml_context * ctx_kv = ggml_init(p_kv);
        ggml_tensor * k0 = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, d, n_rows);
        ggml_backend_buffer_t buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv, ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(buf_kv, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        fill_kv_tensor(k0, 777);

        ggml_init_params p_g = { 128 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);
        ggml_tensor * q = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d, 1);
        ggml_set_input(q);
        ggml_tensor * o0 = ggml_mul_mat(ctx_g, k0, q);
        ggml_set_output(o0);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 32, false);
        ggml_build_forward_expand(gf, o0);

        ggml_backend_t backends[2] = { &uma_gpu.backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = { &uma_gpu.buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);
        ggml_backend_sched_set_tensor_backend(sched, o0, &uma_gpu.backend);
        bool ok_run = ggml_backend_sched_alloc_graph(sched, gf);
        if (ok_run) {
            fill_f32_tensor(q, 0.02f, 123);
            ok_run = (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) &&
                     (uma_gpu.stats.copy_h2d_calls.load() == 1);
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_kv);
        ggml_free(ctx_kv);
        return ok_run;
    };
    const bool ok = check_bitwise_equal(ref_out, gpu_out, "adversarial_and_cpy") && run_mixed_registry_uma();
    ggml_backend_free(cpu);
    return ok;
}

// Test 3: Real GPU/iGPU hardware test (CUDA / ROCm / Apple Silicon Metal / Vulkan) when available.
// Uses real FLASH_ATTN_EXT over permuted 4D SSD_KV views + CPU SET_ROWS (exact llama_kv_cache layout).
bool test_real_gpu_hardware_kv_stream() {
    ggml_backend_load_all();

    std::vector<ggml_backend_dev_t> gpu_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg && ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_KV_STREAM_PROC_NAME) != nullptr) {
            gpu_devs.push_back(dev);
        }
    }
    if (gpu_devs.empty()) {
        return true;
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);
    if (!cpu) {
        return false;
    }

    const int64_t head_dim = 64;
    const int64_t n_head   = 2;
    const int64_t n_kv_h   = 2;
    const int64_t d_kv     = head_dim * n_kv_h;
    const int64_t n_cells  = 128;
    const int64_t n_kv     = 96;

    bool all_ok = true;
    for (ggml_backend_dev_t gpu_dev : gpu_devs) {
        ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!gpu) {
            all_ok = false;
            break;
        }

        ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(gpu_dev);
        auto pin_fn = reinterpret_cast<ggml_backend_kv_pin_host_fn>(
            gpu_reg ? ggml_backend_reg_get_proc_address(gpu_reg, GGML_BACKEND_KV_PIN_HOST_PROC_NAME) : nullptr);
        auto unpin_fn = reinterpret_cast<ggml_backend_kv_unpin_host_fn>(
            gpu_reg ? ggml_backend_reg_get_proc_address(gpu_reg, GGML_BACKEND_KV_UNPIN_HOST_PROC_NAME) : nullptr);

        bool any_pinned = false;
        auto run_hw = [&](int slots_setting, bool pin_host_kv, std::vector<std::vector<float>> & outs) -> bool {
            char env_buf[16];
            std::snprintf(env_buf, sizeof(env_buf), "%d", slots_setting);
            set_env_var("GGML_SCHED_KV_STREAM_SLOTS", env_buf);

            ggml_init_params p_kv = { 64 * 1024, nullptr, true };
            ggml_context * ctx_kv = ggml_init(p_kv);
            ggml_tensor * k_arr[2];
            ggml_tensor * v_arr[2];
            for (int l = 0; l < 2; ++l) {
                k_arr[l] = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F16, d_kv, n_cells);
                v_arr[l] = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F16, d_kv, n_cells);
            }
            void * aligned_kv_mem = nullptr;
            ggml_backend_buffer_t buf_kv = nullptr;
            auto free_kv_mem = [&]() {
                if (buf_kv) {
                    ggml_backend_buffer_free(buf_kv);
                    buf_kv = nullptr;
                }
                if (aligned_kv_mem) {
#ifdef _WIN32
                    _aligned_free(aligned_kv_mem);
#else
                    std::free(aligned_kv_mem);
#endif
                    aligned_kv_mem = nullptr;
                }
            };
            if (pin_host_kv) {
                // Page-aligned host allocation so both CUDA cudaHostRegister and Vulkan
                // VK_EXT_external_memory_host can import [base, base + size) directly.
                const size_t t_bytes = (ggml_nbytes(k_arr[0]) + 63u) & ~size_t(63u);
                const size_t raw_bytes = t_bytes * 4;
                const size_t page_bytes = (raw_bytes + 4095u) & ~size_t(4095u);
#ifdef _WIN32
                aligned_kv_mem = _aligned_malloc(page_bytes, 4096);
#else
                if (posix_memalign(&aligned_kv_mem, 4096, page_bytes) != 0) {
                    aligned_kv_mem = nullptr;
                }
#endif
                if (!aligned_kv_mem) {
                    ggml_free(ctx_kv);
                    return false;
                }
                std::memset(aligned_kv_mem, 0, page_bytes);
                buf_kv = ggml_backend_cpu_buffer_from_ptr(aligned_kv_mem, page_bytes);
                if (!buf_kv) {
                    free_kv_mem();
                    ggml_free(ctx_kv);
                    return false;
                }
                char * base = static_cast<char *>(aligned_kv_mem);
                for (int l = 0; l < 2; ++l) {
                    ggml_backend_tensor_alloc(buf_kv, k_arr[l], base + (2 * l + 0) * t_bytes);
                    ggml_backend_tensor_alloc(buf_kv, v_arr[l], base + (2 * l + 1) * t_bytes);
                }
            } else {
                buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv, ggml_backend_cpu_buffer_type());
            }
            ggml_backend_buffer_set_usage(buf_kv, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
            for (int l = 0; l < 2; ++l) {
                fill_kv_tensor(k_arr[l], static_cast<size_t>(1000 + l * 50000));
                fill_kv_tensor(v_arr[l], static_cast<size_t>(25000 + l * 50000));
            }
            bool pinned = false;
            if (pin_host_kv && pin_fn && unpin_fn) {
                pinned = pin_fn(gpu_dev, ggml_backend_buffer_get_base(buf_kv), ggml_backend_buffer_get_size(buf_kv));
                any_pinned = any_pinned || pinned;
            }

        ggml_init_params p_w = { 64 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(p_w);
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, d_kv, d_kv);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, ggml_backend_get_default_buffer_type(gpu));
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fill_f32_tensor(w, 0.002f, 4242);

        ggml_init_params p_g = { 256 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(p_g);

        ggml_tensor * x_in  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, d_kv, 2);
        ggml_tensor * q_in  = ggml_new_tensor_4d(ctx_g, GGML_TYPE_F32, head_dim, 2, n_head, 1);
        ggml_tensor * mask  = ggml_new_tensor_4d(ctx_g, GGML_TYPE_F16, n_kv, 2, 1, 1);
        ggml_tensor * idxs  = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I64, 2);
        ggml_set_input(x_in);
        ggml_set_input(q_in);
        ggml_set_input(mask);
        ggml_set_input(idxs);

        ggml_tensor * fa_out[3] = {};
        ggml_tensor * sr_nodes[4] = {};
        for (int l = 0; l < 2; ++l) {
            ggml_tensor * cur = ggml_mul_mat(ctx_g, w, x_in);
            sr_nodes[2 * l + 0] = ggml_set_rows(ctx_g, k_arr[l], cur, idxs);
            sr_nodes[2 * l + 1] = ggml_set_rows(ctx_g, v_arr[l], cur, idxs);
            ggml_tensor * kv_k = ggml_permute(ctx_g,
                ggml_view_4d(ctx_g, k_arr[l], head_dim, n_kv_h, n_kv, 1,
                    ggml_row_size(GGML_TYPE_F16, head_dim),
                    ggml_row_size(GGML_TYPE_F16, d_kv),
                    ggml_row_size(GGML_TYPE_F16, d_kv * n_cells), 0),
                0, 2, 1, 3);
            ggml_tensor * kv_v = ggml_permute(ctx_g,
                ggml_view_4d(ctx_g, v_arr[l], head_dim, n_kv_h, n_kv, 1,
                    ggml_row_size(GGML_TYPE_F16, head_dim),
                    ggml_row_size(GGML_TYPE_F16, d_kv),
                    ggml_row_size(GGML_TYPE_F16, d_kv * n_cells), 0),
                0, 2, 1, 3);
            fa_out[l] = ggml_flash_attn_ext(ctx_g, q_in, kv_k, kv_v, mask, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);
        }
        // Layer 2: shared-KV reuse of layer 1's K and V without writes
        ggml_tensor * kv_k_shared = ggml_permute(ctx_g,
            ggml_view_4d(ctx_g, k_arr[1], head_dim, n_kv_h, n_kv, 1,
                ggml_row_size(GGML_TYPE_F16, head_dim),
                ggml_row_size(GGML_TYPE_F16, d_kv),
                ggml_row_size(GGML_TYPE_F16, d_kv * n_cells), 0),
            0, 2, 1, 3);
        ggml_tensor * kv_v_shared = ggml_permute(ctx_g,
            ggml_view_4d(ctx_g, v_arr[1], head_dim, n_kv_h, n_kv, 1,
                ggml_row_size(GGML_TYPE_F16, head_dim),
                ggml_row_size(GGML_TYPE_F16, d_kv),
                ggml_row_size(GGML_TYPE_F16, d_kv * n_cells), 0),
            0, 2, 1, 3);
        fa_out[2] = ggml_flash_attn_ext(ctx_g, q_in, kv_k_shared, kv_v_shared, mask, 1.0f / std::sqrt(float(head_dim)), 0.0f, 0.0f);

        ggml_tensor * total = ggml_add(ctx_g, ggml_add(ctx_g, fa_out[0], fa_out[1]), fa_out[2]);
        ggml_set_output(total);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 128, false);
        for (int i = 0; i < 4; ++i) {
            ggml_build_forward_expand(gf, sr_nodes[i]);
        }
        for (int i = 0; i < 3; ++i) {
            ggml_build_forward_expand(gf, fa_out[i]);
        }
        ggml_build_forward_expand(gf, total);

        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_buffer_type_t bufts[2] = { ggml_backend_get_default_buffer_type(gpu), ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 512, false, true);
        for (int i = 0; i < 3; ++i) {
            if (ggml_backend_supports_op(gpu, fa_out[i])) {
                ggml_backend_sched_set_tensor_backend(sched, fa_out[i], gpu);
            }
        }

        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            std::fprintf(stderr, "FAIL [hw %s slots=%d]: alloc_graph failed\n", ggml_backend_dev_name(gpu_dev), slots_setting);
            ggml_backend_sched_free(sched);
            ggml_free(ctx_g);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_w);
            if (pinned) { unpin_fn(gpu_dev, ggml_backend_buffer_get_base(buf_kv)); }
            free_kv_mem();
            ggml_free(ctx_kv);
            return false;
        }

        outs.clear();
        std::vector<ggml_fp16_t> mask_vals(static_cast<size_t>(n_kv * 2), ggml_fp32_to_fp16(0.0f));
        for (int pass = 0; pass < 3; ++pass) {
            fill_f32_tensor(x_in, 0.01f, static_cast<size_t>(pass * 500 + 10));
            fill_f32_tensor(q_in, 0.02f, static_cast<size_t>(pass * 500 + 300));
            ggml_backend_tensor_set(mask, mask_vals.data(), 0, mask_vals.size() * sizeof(ggml_fp16_t));
            int64_t row_ids[2] = { pass * 7 + 4, pass * 7 + 5 };
            ggml_backend_tensor_set(idxs, row_ids, 0, sizeof(row_ids));

            if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "FAIL [hw %s slots=%d]: graph_compute failed\n", ggml_backend_dev_name(gpu_dev), slots_setting);
                ggml_backend_sched_free(sched);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(buf_w);
                ggml_free(ctx_w);
                if (pinned) { unpin_fn(gpu_dev, ggml_backend_buffer_get_base(buf_kv)); }
                free_kv_mem();
                ggml_free(ctx_kv);
                return false;
            }
            std::vector<float> out(ggml_nelements(total));
            ggml_backend_tensor_get(total, out.data(), 0, out.size() * sizeof(float));
            outs.push_back(std::move(out));
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        if (pinned) { unpin_fn(gpu_dev, ggml_backend_buffer_get_base(buf_kv)); }
        free_kv_mem();
        ggml_free(ctx_kv);
        return true;
    };

        std::vector<std::vector<float>> ref_outs, s1_outs, s2_outs, s1_pin_outs, s2_pin_outs;
        bool ok = run_hw(0, false, ref_outs) &&
                  run_hw(1, false, s1_outs) &&
                  run_hw(2, false, s2_outs) &&
                  run_hw(1, true,  s1_pin_outs) &&
                  run_hw(2, true,  s2_pin_outs);
        if (ok) {
            for (size_t p = 0; p < ref_outs.size(); ++p) {
                if (!check_bitwise_equal(ref_outs[p], s1_outs[p],     "hw_flash_attn_slots1") ||
                    !check_bitwise_equal(ref_outs[p], s2_outs[p],     "hw_flash_attn_slots2") ||
                    !check_bitwise_equal(ref_outs[p], s1_pin_outs[p], "hw_flash_attn_slots1_pinned") ||
                    !check_bitwise_equal(ref_outs[p], s2_pin_outs[p], "hw_flash_attn_slots2_pinned")) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            std::printf("PASS: hardware kv_stream on %s (FLASH_ATTN_EXT 1-slot & 2-slot bounce+%s bitwise identical)\n",
                ggml_backend_dev_name(gpu_dev), any_pinned ? "pinned-zc" : "host-direct");
        }
        ggml_backend_free(gpu);
        if (!ok) {
            all_ok = false;
            break;
        }
    }

    ggml_backend_free(cpu);
    return all_ok;
}

// Verify that ggml_backend_sched_prepare_graph accounts for an unbound 1-slot KV ring
// even when another compute tensor in the graph is larger than the ring slot (so the
// unbound galloc dry-run overlaps input_cpy with the larger peak and would otherwise
// under-report required GPU bytes by a full KV ring slot).
static bool test_prepare_size_includes_unbound_kv_ring() {
    set_env_var("GGML_SCHED_KV_STREAM_SLOTS", "1");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 2);

    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, /*host_direct=*/false, /*add_delay=*/false);

    // 1 MiB KV tensor (256 x 1024 x f32) + 2 MiB unrelated GPU compute tensor.
    const int64_t kv_d = 256;
    const int64_t kv_rows = 1024;
    const int64_t big_n = 512 * 1024; // 2 MiB f32

    ggml_init_params p_kv = { 64 * 1024, nullptr, true };
    ggml_context * ctx_kv = ggml_init(p_kv);
    ggml_tensor * k0 = ggml_new_tensor_2d(ctx_kv, GGML_TYPE_F32, kv_d, kv_rows);
    ggml_backend_buffer_t buf_kv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(buf_kv, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    fill_kv_tensor(k0, 7);

    ggml_init_params p_g = { 256 * 1024, nullptr, true };
    ggml_context * ctx_g = ggml_init(p_g);
    ggml_tensor * q = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, kv_d, 1);
    ggml_tensor * big_a = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, big_n);
    ggml_tensor * big_b = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, big_n);
    ggml_set_input(q);
    ggml_set_input(big_a);
    ggml_set_input(big_b);

    ggml_tensor * kv_out = ggml_mul_mat(ctx_g, k0, q);
    ggml_tensor * big_out = ggml_add(ctx_g, big_a, big_b);
    ggml_set_output(kv_out);
    ggml_set_output(big_out);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 64, false);
    ggml_build_forward_expand(gf, kv_out);
    ggml_build_forward_expand(gf, big_out);

    ggml_backend_t backends[2] = { &gpu.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, true);
    ggml_backend_sched_set_tensor_backend(sched, kv_out, &gpu.backend);
    ggml_backend_sched_set_tensor_backend(sched, big_out, &gpu.backend);

    size_t req_sizes[2] = { 0, 0 };
    bool ok = ggml_backend_sched_prepare_graph(sched, gf, req_sizes) &&
              ggml_backend_sched_reserve_prepared(sched, gf);
    if (!ok) {
        std::fprintf(stderr, "FAIL: prepare/reserve failed in unbound KV ring sizing test\n");
    } else {
        const size_t actual_gpu_bytes = ggml_backend_sched_get_buffer_size(sched, &gpu.backend);
        if (actual_gpu_bytes > req_sizes[0]) {
            std::fprintf(stderr,
                "FAIL: prepare_graph under-reported unbound 1-slot KV ring: req=%zu < actual=%zu\n",
                req_sizes[0], actual_gpu_bytes);
            ok = false;
        } else {
            std::printf("PASS: prepare_graph unbound 1-slot KV ring sizing (req=%zu >= actual=%zu)\n",
                req_sizes[0], actual_gpu_bytes);
        }
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_kv);
    ggml_free(ctx_kv);
    ggml_backend_free(cpu);
    return ok;
}

} // namespace

int main() {
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/false, 1, GGML_TYPE_F16)) { return 1; }
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/false, 2, GGML_TYPE_F16)) { return 1; }
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/true,  1, GGML_TYPE_F16)) { return 1; }
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/true,  2, GGML_TYPE_F16)) { return 1; }
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/false, 1, GGML_TYPE_Q8_0)) { return 1; }
    if (!test_multi_layer_set_rows_and_reuse(/*host_direct=*/true,  1, GGML_TYPE_Q8_0)) { return 1; }
    if (!test_adversarial_and_non_set_rows_writers()) { return 1; }
    if (!test_prepare_size_includes_unbound_kv_ring()) { return 1; }
    if (!test_real_gpu_hardware_kv_stream()) { return 1; }
    set_env_var("GGML_SCHED_KV_STREAM_SLOTS", nullptr);
    std::printf("PASS: test-sched-kv-stream\n");
    return 0;
}
