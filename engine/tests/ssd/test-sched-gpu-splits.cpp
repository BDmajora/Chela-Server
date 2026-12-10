// SPDX-License-Identifier: Apache-2.0
// Deterministic scheduler split-audit unit tests (runs on CPU-only CI):
// Verifies that execution-backend + split-count auditing catches:
// 1. Single-split clean GPU graphs (passes with n_splits == 1).
// 2. Discrete-GPU CPU fallback ops even though ggml_backend_cpu_buffer_type()->device == NULL.
// 3. UMA zero-copy CPU fallback ops where pass 4c places the CPU node's storage buffer on the GPU
//    (buffer device == gpu_dev), yet ggml_backend_sched_get_tensor_backend() reports CPU execution.
// 4. Legitimate host-pinned GET_ROWS lookups (allowed within their expected split budget, rejected
//    when an extra unexpected split exceeds max_splits).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

struct mock_gpu_state {
    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend             backend{};
    ggml_backend_buffer_type buft{};
    ggml_backend_t           cpu = nullptr;
    bool                     uma = false;
    ggml_op                  reject_op = GGML_OP_NONE;
};

const char * mock_reg_name(ggml_backend_reg_t) { return "mock_gpu_reg"; }
size_t mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t mock_reg_dev_get(ggml_backend_reg_t reg, size_t) {
    return &static_cast<mock_gpu_state *>(reg->context)->device;
}

bool mock_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr || buft->device == nullptr) {
        return false;
    }
    auto * st = static_cast<mock_gpu_state *>(buft->device->context);
    return st != nullptr && st->uma && buft == &st->buft;
}

void * mock_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    if (st->uma && std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return (void *) mock_buft_is_host_accessible;
    }
    return nullptr;
}

const char * mock_buft_name(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->device->context);
    return st->uma ? "mock_UMA" : "mock_GPU";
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
    std::memset((char *) t->data + offs, v, size);
}
void mock_buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offs, size_t size) {
    std::memcpy((char *) t->data + offs, data, size);
}
void mock_buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offs, size_t size) {
    std::memcpy(data, (const char *) t->data + offs, size);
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
        /* .free_buffer   = */ mock_buf_free,
        /* .get_base      = */ mock_buf_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ mock_buf_memset,
        /* .set_tensor    = */ mock_buf_set,
        /* .get_tensor    = */ mock_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ mock_buf_cpy,
        /* .clear         = */ mock_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    return ggml_backend_buffer_init(buft, iface, data, alloc_size);
}

const char * mock_dev_name(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->uma ? "MockUMA0" : "MockGPU0";
}
const char * mock_dev_desc(ggml_backend_dev_t dev) { return mock_dev_name(dev); }
void mock_dev_memory(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
    *free_mem = size_t(1) << 30;
    *total_mem = size_t(1) << 30;
}
enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->memory_free = size_t(1) << 30;
    props->memory_total = size_t(1) << 30;
}
ggml_backend_t mock_dev_init(ggml_backend_dev_t dev, const char *) {
    return &static_cast<mock_gpu_state *>(dev->context)->backend;
}
ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t dev) {
    return &static_cast<mock_gpu_state *>(dev->context)->buft;
}
bool mock_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    if (st->reject_op != GGML_OP_NONE && op->op == st->reject_op) {
        return false;
    }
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

void init_mock_gpu(mock_gpu_state & st, ggml_backend_t cpu, bool uma, ggml_op reject_op) {
    st = {};
    st.cpu = cpu;
    st.uma = uma;
    st.reject_op = reject_op;

    static const ggml_backend_reg_i reg_iface = {
        /* .get_name         = */ mock_reg_name,
        /* .get_device_count = */ mock_reg_dev_count,
        /* .get_device       = */ mock_reg_dev_get,
        /* .get_proc_address = */ mock_reg_get_proc_address,
    };
    static const ggml_backend_buffer_type_i buft_iface = {
        /* .get_name       = */ mock_buft_name,
        /* .alloc_buffer   = */ mock_buft_alloc,
        /* .get_alignment  = */ mock_buft_alignment,
        /* .get_max_size   = */ nullptr,
        /* .get_alloc_size = */ nullptr,
        /* .is_host        = */ mock_buft_is_host,
    };
    static const ggml_backend_device_i dev_iface = {
        /* .get_name             = */ mock_dev_name,
        /* .get_description      = */ mock_dev_desc,
        /* .get_memory           = */ mock_dev_memory,
        /* .get_type             = */ mock_dev_type,
        /* .get_props            = */ mock_dev_props,
        /* .init_backend         = */ mock_dev_init,
        /* .get_buffer_type      = */ mock_dev_buft,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ mock_dev_supports_op,
        /* .supports_buft        = */ mock_dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
    };
    static const ggml_backend_i be_iface = {
        /* .get_name                = */ mock_be_name,
        /* .free                    = */ mock_be_free,
        /* .set_tensor_async        = */ nullptr,
        /* .get_tensor_async        = */ nullptr,
        /* .set_tensor_2d_async     = */ nullptr,
        /* .get_tensor_2d_async     = */ nullptr,
        /* .cpy_tensor_async        = */ nullptr,
        /* .synchronize             = */ nullptr,
        /* .graph_plan_create       = */ nullptr,
        /* .graph_plan_free         = */ nullptr,
        /* .graph_plan_update       = */ nullptr,
        /* .graph_plan_compute      = */ nullptr,
        /* .graph_compute           = */ mock_be_graph_compute,
        /* .event_record            = */ nullptr,
        /* .event_wait              = */ nullptr,
        /* .graph_optimize          = */ nullptr,
        /* .graph_reserve           = */ nullptr,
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

bool is_compute_node(const ggml_tensor * t) {
    if (t == nullptr || ggml_is_empty(t)) {
        return false;
    }
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
        case GGML_OP_CUSTOM:
            return false;
        default:
            return true;
    }
}

bool is_expected_cpu_node(const ggml_tensor * t) {
    return t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr &&
           t->src[0]->op == GGML_OP_NONE && t->src[0]->buffer != nullptr &&
           ggml_backend_buffer_is_host(t->src[0]->buffer);
}

struct audit_result {
    int n_splits = 0;
    int n_expected_cpu = 0;
    int n_unsupported = 0;
    int n_unexpected_cpu = 0;
    int n_unexpected_cpu_storage_on_gpu = 0;
};

audit_result run_audit(ggml_backend_sched_t sched, ggml_backend_dev_t gpu_dev, ggml_cgraph * gf) {
    audit_result res;
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        std::fprintf(stderr, "alloc_graph failed\n");
        std::exit(1);
    }
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph_compute failed\n");
        std::exit(1);
    }
    res.n_splits = ggml_backend_sched_get_n_splits(sched);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (!is_compute_node(t)) {
            continue;
        }
        if (is_expected_cpu_node(t)) {
            ++res.n_expected_cpu;
            continue;
        }
        if (!ggml_backend_dev_supports_op(gpu_dev, t)) {
            ++res.n_unsupported;
        }
        ggml_backend_t exec_be = ggml_backend_sched_get_tensor_backend(sched, t);
        ggml_backend_dev_t exec_dev = exec_be ? ggml_backend_get_device(exec_be) : nullptr;
        if (exec_dev != gpu_dev) {
            ++res.n_unexpected_cpu;
            if (t->buffer != nullptr && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == gpu_dev) {
                ++res.n_unexpected_cpu_storage_on_gpu;
            }
        }
    }
    return res;
}

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_clean_single_split(ggml_backend_t cpu, bool uma) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, uma, GGML_OP_NONE);

    ggml_backend_t backends[2] = { &gpu.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);

    ggml_init_params p{ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(&gpu.buft, ggml_nbytes(w));
    ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf));
    std::vector<float> ones(16 * 16, 1.0f);
    ggml_backend_tensor_set(w, ones.data(), 0, ggml_nbytes(w));

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
    ggml_set_input(x);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_tensor * z = ggml_scale(ctx, y, 0.5f);
    ggml_tensor * out = ggml_add(ctx, z, y);
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // Explicitly assign x to GPU so the graph starts on GPU.
    ggml_backend_sched_set_tensor_backend(sched, x, &gpu.backend);
    const audit_result r = run_audit(sched, &gpu.device, gf);
    check(r.n_splits == 1, "clean GPU graph must have n_splits == 1");
    check(r.n_unsupported == 0 && r.n_unexpected_cpu == 0, "clean GPU graph must have 0 CPU ops");

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
}

void test_fallback_caught_discrete_and_uma(ggml_backend_t cpu, bool uma) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, uma, GGML_OP_SCALE);

    ggml_backend_t backends[2] = { &gpu.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);

    ggml_init_params p{ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(&gpu.buft, ggml_nbytes(w));
    ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf));
    std::vector<float> ones(16 * 16, 1.0f);
    ggml_backend_tensor_set(w, ones.data(), 0, ggml_nbytes(w));

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
    ggml_set_input(x);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_tensor * z = ggml_scale(ctx, y, 0.5f); // forced onto CPU
    ggml_tensor * out = ggml_add(ctx, z, y);    // back on GPU
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_sched_set_tensor_backend(sched, x, &gpu.backend);
    const audit_result r = run_audit(sched, &gpu.device, gf);
    check(r.n_splits == 3, "GPU -> CPU -> GPU fallback must produce 3 splits");
    check(r.n_unsupported == 1, "rejected SCALE op must be flagged as unsupported");
    check(r.n_unexpected_cpu == 1, "rejected SCALE op must be caught via execution backend");
    if (uma) {
        // Under UMA zero-copy pass 4c, z's storage buffer lives on MockUMA0 even though CPU executes it.
        // This verifies execution-backend inspection catches CPU splits that buffer-device inspection misses.
        check(r.n_unexpected_cpu_storage_on_gpu == 1,
            "UMA pass 4c should place CPU fallback output in GPU buffer while execution audit still catches it");
    } else {
        // On discrete GPU, CPU buffer type has device == NULL; execution audit must still catch it.
        check(ggml_backend_buft_get_device(ggml_backend_cpu_buffer_type()) == nullptr,
            "CPU buffer type has NULL device");
    }

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
}

void test_expected_cpu_lookup_bounded(ggml_backend_t cpu, bool uma) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, uma, GGML_OP_NONE);

    ggml_backend_t backends[2] = { &gpu.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);

    ggml_init_params p{ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    // Host-pinned weight table (like Engram) -> GET_ROWS legitimately executes on CPU.
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 32);
    ggml_backend_buffer_t t_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(table));
    ggml_backend_buffer_set_usage(t_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_alloc(t_buf, table, ggml_backend_buffer_get_base(t_buf));
    std::memset(table->data, 0, ggml_nbytes(table));

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 16);
    ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(&gpu.buft, ggml_nbytes(w));
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_alloc(w_buf, w, ggml_backend_buffer_get_base(w_buf));
    std::vector<float> ones(16 * 16, 1.0f);
    ggml_backend_tensor_set(w, ones.data(), 0, ggml_nbytes(w));

    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_set_input(idx);
    ggml_tensor * emb = ggml_get_rows(ctx, table, idx); // expected CPU node
    ggml_tensor * out = ggml_mul_mat(ctx, w, emb);      // runs on GPU
    ggml_set_output(out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // Allocate & initialize idx before compute.
    check(ggml_backend_sched_alloc_graph(sched, gf), "alloc_graph for expected CPU lookup");
    std::vector<int32_t> row_ids = { 0, 1, 2, 3 };
    ggml_backend_tensor_set(idx, row_ids.data(), 0, ggml_nbytes(idx));
    check(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "compute expected CPU lookup");

    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    check(n_splits == 2, "CPU GET_ROWS -> GPU MUL_MAT should have exactly 2 splits");
    check(is_expected_cpu_node(emb), "host-pinned GET_ROWS must be recognized as expected CPU node");
    check(ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched, emb)) != &gpu.device,
        "host-pinned GET_ROWS must execute on CPU");
    check(ggml_backend_get_device(ggml_backend_sched_get_tensor_backend(sched, out)) == &gpu.device,
        "downstream MUL_MAT must execute on GPU");

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(t_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
}

// The same GET_ROWS graph feeds a GPU consumer. Only a size-reducing lookup
// in an SSD-backed view should move to the CPU; an explicit placement wins.
void test_spill_gather(ggml_backend_t cpu, ggml_backend_buffer_usage usage, int rows, bool pin_gpu, bool expect_cpu) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, cpu, false, GGML_OP_NONE);
    ggml_backend_t backends[] = { &gpu.backend, cpu };
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, true);
    auto * ctx = ggml_init({ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true});
    auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 64);
    auto * buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(cache));
    ggml_backend_tensor_alloc(buf, cache, ggml_backend_buffer_get_base(buf));
    ggml_backend_buffer_set_usage(buf, usage);
    auto * view = ggml_view_2d(ctx, cache, 16, 32, cache->nb[1], cache->nb[1]);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    auto * gather = ggml_get_rows(ctx, view, ids);
    auto * out = ggml_scale(ctx, gather, 0.5f);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_sched_set_tensor_backend(sched, out, &gpu.backend);
    if (pin_gpu) {
        ggml_backend_sched_set_tensor_backend(sched, gather, &gpu.backend);
    }
    check(ggml_backend_sched_alloc_graph(sched, graph), "allocate spill gather graph");
    check(ggml_backend_sched_get_tensor_backend(sched, gather) == (expect_cpu ? cpu : &gpu.backend),
            "spill gather execution backend");
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void noop_spilled_pack(ggml_tensor * dst, int ith, int nth, void *) {
    if (ith == 0 && nth > 0 && dst && dst->data) {
        std::memset(dst->data, 0, ggml_nbytes(dst));
    }
}

// Regression test for Qwen4 QSA spilled decode (SPLIT #102):
// When both the indexer cache and attention KV cache are spilled (SSD_KV), GET_ROWS(pooled)
// intentionally runs on CPU (1.spill_rows) and spilled_kv_rows is pinned to CPU.
// Without expanding pooled right after scatter_pooled (and sel before spilled_kv_rows),
// LIGHTNING_INDEXER + TOP_K + TOP_K_IDX land between those two CPU nodes and get swept onto CPU.
// Expanding pooled right after scatter_pooled merges them into one CPU split and keeps
// FILL(weights) + LIGHTNING_INDEXER + TOP_K + TOP_K_IDX on GPU.
void test_qsa_spilled_indexer_placement(ggml_backend_t cpu, bool uma) {
    constexpr int64_t idx_dim = 16, n_idx_h = 2, n_cells = 64, kpool = 4, n_pool = 16, n_top = 4, n_tokens = 1;

    for (bool fixed_order : { false, true }) {
        mock_gpu_state gpu;
        init_mock_gpu(gpu, cpu, uma, GGML_OP_NONE);

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, true);

        ggml_init_params p{ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);

        // Spilled indexer cache [2 * idx_dim, n_cells] F16 in SSD_KV host buffer.
        ggml_tensor * idx_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * idx_dim, n_cells);
        ggml_backend_buffer_t idx_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(idx_cache));
        ggml_backend_buffer_set_usage(idx_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        ggml_backend_tensor_alloc(idx_buf, idx_cache, ggml_backend_buffer_get_base(idx_buf));
        std::memset(idx_cache->data, 0, ggml_nbytes(idx_cache));

        // Spilled attention K/V buffers.
        ggml_tensor * attn_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, idx_dim, 1, n_cells);
        ggml_backend_buffer_t ak_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(attn_k));
        ggml_backend_buffer_set_usage(ak_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        ggml_backend_tensor_alloc(ak_buf, attn_k, ggml_backend_buffer_get_base(ak_buf));
        std::memset(attn_k->data, 0, ggml_nbytes(attn_k));

        // GPU weight for index_q_proj.
        ggml_tensor * w_q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_dim, idx_dim * n_idx_h);
        ggml_backend_buffer_t w_buf = ggml_backend_buft_alloc_buffer(&gpu.buft, ggml_nbytes(w_q));
        ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(w_buf, w_q, ggml_backend_buffer_get_base(w_buf));
        std::vector<float> w_ones(size_t(idx_dim * idx_dim * n_idx_h), 0.05f);
        ggml_backend_tensor_set(w_q, w_ones.data(), 0, ggml_nbytes(w_q));

        // Graph inputs.
        ggml_tensor * cur          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_dim, n_tokens);
        ggml_tensor * pooled_new   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, idx_dim, 1);
        ggml_tensor * new_pool_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * pool_cells   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_pool, n_tokens);
        ggml_tensor * pool_idxs    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * tail_idxs    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, n_tokens);
        for (ggml_tensor * inp : { cur, pooled_new, new_pool_rep, pool_cells, pool_mask, pool_idxs, tail_idxs }) {
            ggml_set_input(inp);
        }

        ggml_tensor * pooled_view = ggml_view_2d(ctx, idx_cache, idx_dim, n_cells, idx_cache->nb[1],
                ggml_row_size(GGML_TYPE_F16, idx_dim));
        ggml_tensor * scatter_pooled = ggml_set_rows(ctx, pooled_view, pooled_new, new_pool_rep);
        ggml_tensor * pooled_rows    = ggml_get_rows(ctx, pooled_view, pool_cells);
        ggml_tensor * pooled         = ggml_reshape_3d(ctx, pooled_rows, idx_dim, 1, n_pool);

        ggml_tensor * q       = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_q, cur), idx_dim, n_idx_h, n_tokens);
        ggml_tensor * weights = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx_h, n_tokens), 0.25f);
        ggml_tensor * score   = ggml_lightning_indexer(ctx, q, pooled, weights, pool_mask);
        ggml_tensor * top_k   = ggml_top_k(ctx, score, n_top);
        ggml_tensor * sel     = ggml_top_k_idx(ctx, top_k, nullptr, score, pool_idxs, tail_idxs, int32_t(n_cells), 0);

        ggml_tensor * pack_args[] = { attn_k, sel };
        ggml_tensor * packed = ggml_custom_4d(ctx, GGML_TYPE_F32, 16, 1, 1, 1,
                pack_args, 2, noop_spilled_pack, GGML_N_TASKS_MAX, nullptr);
        ggml_tensor * out = ggml_scale(ctx, packed, 1.0f);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, scatter_pooled);
        if (fixed_order) {
            ggml_build_forward_expand(gf, pooled);
            ggml_build_forward_expand(gf, sel);
        }
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_set_tensor_backend(sched, packed, cpu);
        ggml_backend_sched_set_tensor_backend(sched, out, &gpu.backend);

        check(ggml_backend_sched_alloc_graph(sched, gf), "alloc QSA spilled indexer graph");

        check(ggml_backend_sched_get_tensor_backend(sched, pooled_rows) == cpu,
                "spilled GET_ROWS(pooled) must stay on CPU (1.spill_rows)");
        check(ggml_backend_sched_get_tensor_backend(sched, packed) == cpu,
                "spilled_kv_rows custom op must stay on CPU");

        ggml_backend_t want = fixed_order ? &gpu.backend : cpu;
        check(ggml_backend_sched_get_tensor_backend(sched, score) == want,
                fixed_order ? "fixed order must place LIGHTNING_INDEXER on GPU" : "old order traps LIGHTNING_INDEXER on CPU");
        check(ggml_backend_sched_get_tensor_backend(sched, top_k) == want,
                fixed_order ? "fixed order must place TOP_K on GPU" : "old order traps TOP_K on CPU");
        check(ggml_backend_sched_get_tensor_backend(sched, sel) == want,
                fixed_order ? "fixed order must place TOP_K_IDX on GPU" : "old order traps TOP_K_IDX on CPU");

        // Populate valid inputs and execute end-to-end.
        std::vector<float> cur_d(size_t(idx_dim), 1.0f);
        std::vector<float> pn_d(size_t(idx_dim), 0.5f);
        int64_t rep_d = 0;
        std::vector<int32_t> cells_d(static_cast<size_t>(n_pool));
        for (int64_t i = 0; i < n_pool; ++i) { cells_d[size_t(i)] = int32_t(i); }
        std::vector<ggml_fp16_t> mask_d(static_cast<size_t>(n_pool), ggml_fp32_to_fp16(0.0f));
        std::vector<int32_t> pidxs_d(static_cast<size_t>(kpool * n_pool));
        for (int64_t i = 0; i < kpool * n_pool; ++i) { pidxs_d[size_t(i)] = int32_t(i); }
        std::vector<int32_t> tidxs_d(size_t(kpool - 1), -1);

        ggml_backend_tensor_set(cur,          cur_d.data(),   0, ggml_nbytes(cur));
        ggml_backend_tensor_set(pooled_new,   pn_d.data(),    0, ggml_nbytes(pooled_new));
        ggml_backend_tensor_set(new_pool_rep, &rep_d,         0, ggml_nbytes(new_pool_rep));
        ggml_backend_tensor_set(pool_cells,   cells_d.data(), 0, ggml_nbytes(pool_cells));
        ggml_backend_tensor_set(pool_mask,    mask_d.data(),  0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidxs_d.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidxs_d.data(), 0, ggml_nbytes(tail_idxs));

        check(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                "QSA spilled indexer graph compute");

        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(w_buf);
        ggml_backend_buffer_free(ak_buf);
        ggml_backend_buffer_free(idx_buf);
        ggml_free(ctx);
    }
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    check(cpu != nullptr, "cpu backend init");

    test_clean_single_split(cpu, false);
    test_clean_single_split(cpu, true);
    test_fallback_caught_discrete_and_uma(cpu, false);
    test_fallback_caught_discrete_and_uma(cpu, true);
    test_expected_cpu_lookup_bounded(cpu, false);
    test_expected_cpu_lookup_bounded(cpu, true);

    test_spill_gather(cpu, GGML_BACKEND_BUFFER_USAGE_SSD_KV, 2, false, true);
    test_spill_gather(cpu, GGML_BACKEND_BUFFER_USAGE_SSD_KV, 32, false, false);
    test_spill_gather(cpu, GGML_BACKEND_BUFFER_USAGE_SSD_KV, 2, true, false);
    test_spill_gather(cpu, GGML_BACKEND_BUFFER_USAGE_ANY, 2, false, false);

    test_qsa_spilled_indexer_placement(cpu, false);
    test_qsa_spilled_indexer_placement(cpu, true);

    ggml_backend_free(cpu);
    std::printf("PASS: test-sched-gpu-splits\n");
    return 0;
}
