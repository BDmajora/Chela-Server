// SPDX-License-Identifier: Apache-2.0
// Unified-memory (UMA) cross-split zero-copy tests:
// 1. GPU -> CPU reads directly from host-accessible UMA GPU compute buffers without input_cpy.
// 2. CPU -> GPU allocates cross-split host outputs directly in the UMA GPU compute buffer.
// 3. Views, view-writes (SET_ROWS), multi-consumer lifetimes, gallocr inplace buffer-type guards,
//    and concurrent cpu_gpu_overlap (with 128-byte cache-line isolation and explicit view-write guards).
// 4. Discrete (non-UMA) GPUs retain unchanged copy behavior.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

struct fake_gpu_state {
    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend             backend{};
    ggml_backend_buffer_type buft{};
    bool                     uma = false;

    ggml_backend_t           cpu = nullptr;
    std::vector<std::function<void()>> queued;
    int                      launches   = 0;
    int                      copy_calls = 0;
};

const char * fake_reg_name(ggml_backend_reg_t) { return "fake_gpu_reg"; }
size_t fake_reg_dev_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t fake_reg_dev_get(ggml_backend_reg_t reg, size_t) {
    return &static_cast<fake_gpu_state *>(reg->context)->device;
}

bool fake_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr || buft->device == nullptr) {
        return false;
    }
    auto * st = static_cast<fake_gpu_state *>(buft->device->context);
    return st != nullptr && st->uma && buft == &st->buft;
}

void * fake_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    auto * st = static_cast<fake_gpu_state *>(reg->context);
    if (st->uma && std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return (void *) fake_buft_is_host_accessible;
    }
    return nullptr;
}

const char * fake_buft_name(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<fake_gpu_state *>(buft->device->context);
    return st->uma ? "fake_UMA" : "fake_GPU";
}

bool fake_buft_is_host(ggml_backend_buffer_type_t) { return false; }

// Page-aligned host allocation (matching Metal vm_allocate / Vulkan vkMapMemory) so 128-byte
// cache-line alignment assertions verify gallocr's UMA cache-line stride accurately.
void fake_buf_free(ggml_backend_buffer_t buffer) {
#ifdef _WIN32
    _aligned_free(buffer->context);
#else
    std::free(buffer->context);
#endif
}
void * fake_buf_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}
void fake_buf_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t offs, size_t size) {
    std::memset((char *) t->data + offs, v, size);
}
void fake_buf_set(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * data, size_t offs, size_t size) {
    if (buffer->buft && buffer->buft->device && buffer->buft->device->context) {
        static_cast<fake_gpu_state *>(buffer->buft->device->context)->copy_calls++;
    }
    std::memcpy((char *) t->data + offs, data, size);
}
void fake_buf_get(ggml_backend_buffer_t buffer, const ggml_tensor * t, void * data, size_t offs, size_t size) {
    if (buffer->buft && buffer->buft->device && buffer->buft->device->context) {
        static_cast<fake_gpu_state *>(buffer->buft->device->context)->copy_calls++;
    }
    std::memcpy(data, (const char *) t->data + offs, size);
}
bool fake_buf_cpy(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (buffer->buft && buffer->buft->device && buffer->buft->device->context) {
        static_cast<fake_gpu_state *>(buffer->buft->device->context)->copy_calls++;
    }
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
void fake_buf_clear(ggml_backend_buffer_t buffer, uint8_t v) {
    std::memset(buffer->context, v, buffer->size);
}

ggml_backend_buffer_t fake_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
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
        /* .free_buffer   = */ fake_buf_free,
        /* .get_base      = */ fake_buf_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ fake_buf_memset,
        /* .set_tensor    = */ fake_buf_set,
        /* .get_tensor    = */ fake_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ fake_buf_cpy,
        /* .clear         = */ fake_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    return ggml_backend_buffer_init(buft, iface, data, size);
}

size_t fake_buft_alignment(ggml_backend_buffer_type_t) { return 32; }

ggml_backend_buffer_type_t fake_dev_get_buft(ggml_backend_dev_t dev) {
    return &static_cast<fake_gpu_state *>(dev->context)->buft;
}
bool fake_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op != GGML_OP_CUSTOM;
}
bool fake_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == &static_cast<fake_gpu_state *>(dev->context)->buft;
}
enum ggml_backend_dev_type fake_dev_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}
ggml_backend_event_t fake_dev_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event{ dev, nullptr };
}
void fake_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t ev) {
    delete ev;
}
void fake_synchronize(ggml_backend_t backend) {
    auto * st = static_cast<fake_gpu_state *>(backend->context);
    auto work = std::move(st->queued);
    st->queued.clear();
    for (auto & fn : work) {
        fn();
    }
}
void fake_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t) {
    auto * st = static_cast<fake_gpu_state *>(dev->context);
    fake_synchronize(&st->backend);
}
enum ggml_status fake_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * st = static_cast<fake_gpu_state *>(backend->context);
    st->launches++;
    st->queued.push_back([st, graph] { ggml_backend_graph_compute(st->cpu, graph); });
    return GGML_STATUS_SUCCESS;
}
void fake_event_record(ggml_backend_t, ggml_backend_event_t) {}
void fake_event_wait(ggml_backend_t, ggml_backend_event_t) {}
const char * fake_backend_name(ggml_backend_t backend) {
    auto * st = static_cast<fake_gpu_state *>(backend->context);
    return st->uma ? "fake_UMA" : "fake_GPU";
}

void init_fake_gpu(fake_gpu_state & st, ggml_backend_t cpu, bool uma) {
    st = {};
    st.uma = uma;
    st.cpu = cpu;

    st.reg.api_version            = GGML_BACKEND_API_VERSION;
    st.reg.iface.get_name         = fake_reg_name;
    st.reg.iface.get_device_count = fake_reg_dev_count;
    st.reg.iface.get_device       = fake_reg_dev_get;
    st.reg.iface.get_proc_address = fake_reg_get_proc_address;
    st.reg.context                = &st;

    st.buft.iface.get_name      = fake_buft_name;
    st.buft.iface.alloc_buffer  = fake_buft_alloc;
    st.buft.iface.get_alignment = fake_buft_alignment;
    st.buft.iface.is_host       = fake_buft_is_host;
    st.buft.device              = &st.device;
    st.buft.context             = &st;

    st.device = *ggml_backend_get_device(cpu);
    st.device.reg                    = &st.reg;
    st.device.context                = &st;
    st.device.iface.get_type         = fake_dev_get_type;
    st.device.iface.get_buffer_type  = fake_dev_get_buft;
    st.device.iface.supports_op      = fake_dev_supports_op;
    st.device.iface.supports_buft    = fake_dev_supports_buft;
    st.device.iface.event_new        = fake_dev_event_new;
    st.device.iface.event_free       = fake_dev_event_free;
    st.device.iface.event_synchronize = fake_dev_event_synchronize;

    st.backend = *cpu;
    st.backend.device              = &st.device;
    st.backend.context             = &st;
    st.backend.iface.get_name      = fake_backend_name;
    st.backend.iface.graph_compute = fake_graph_compute;
    st.backend.iface.synchronize   = fake_synchronize;
    st.backend.iface.event_record  = fake_event_record;
    st.backend.iface.event_wait    = fake_event_wait;
}

bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const auto a0 = reinterpret_cast<uintptr_t>(a->data);
    const auto a1 = a0 + ggml_nbytes(a);
    const auto b0 = reinterpret_cast<uintptr_t>(b->data);
    const auto b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

struct sink_probe {
    fake_gpu_state * fake = nullptr;
    int              launches_during_cpu = -1;
    int              queued_during_cpu   = -1;
    bool             inputs_ok           = false;
    ggml_backend_buffer_type_t src0_buft = nullptr;
    ggml_backend_buffer_type_t src1_buft = nullptr;
    ggml_backend_buffer_type_t dst_buft  = nullptr;
    float            expected_src0       = 2.0f;
    float            expected_src1       = 6.0f;
    float            scale               = 5.0f;
};

void cpu_sink_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * p = static_cast<sink_probe *>(userdata);
    if (p->fake) {
        p->launches_during_cpu = p->fake->launches;
        p->queued_during_cpu   = (int) p->fake->queued.size();
    }
    p->src0_buft = dst->src[0] && dst->src[0]->buffer ? dst->src[0]->buffer->buft : nullptr;
    p->src1_buft = dst->src[1] && dst->src[1]->buffer ? dst->src[1]->buffer->buft : nullptr;
    p->dst_buft  = dst->buffer ? dst->buffer->buft : nullptr;

    const float * s0 = static_cast<const float *>(dst->src[0]->data);
    const float * s1 = dst->src[1] ? static_cast<const float *>(dst->src[1]->data) : nullptr;
    float * out = static_cast<float *>(dst->data);
    const int64_t n = ggml_nelements(dst);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) {
        if (s0[i] != p->expected_src0) {
            ok = false;
        }
        if (s1 && s1[i] != p->expected_src1) {
            ok = false;
        }
        out[i] = s0[i] * p->scale;
    }
    p->inputs_ok = ok;
}

bool test_basic_zero_copy(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake, bool expect_uma) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

    const int n = 4096;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);
    ggml_tensor * cur = ggml_scale(ctx, x, 2.0f);   // GPU: 2
    ggml_tensor * aux = ggml_scale(ctx, cur, 3.0f); // GPU: 6

    sink_probe probe;
    probe.fake = fake;
    ggml_tensor * args[2] = { cur, aux };
    ggml_tensor * moe_out = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args, 2, cpu_sink_op, 1, &probe);
    ggml_tensor * out     = ggml_add(ctx, moe_out, cur); // GPU: 10 + 2 = 12
    ggml_set_output(out);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, moe_out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, cur, gpu);
    ggml_backend_sched_set_tensor_backend(sched, aux, gpu);
    ggml_backend_sched_set_tensor_backend(sched, moe_out, cpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "basic(uma=%d): alloc failed\n", (int) expect_uma);
    }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu);

    if (ok && ggml_backend_sched_get_tensor_backend(sched, moe_out) != cpu) {
        std::fprintf(stderr, "basic(uma=%d): moe_out execution backend changed\n", (int) expect_uma);
        ok = false;
    }

    const size_t cpu_buf_size = ggml_backend_sched_get_buffer_size(sched, cpu);
    const size_t x_bytes = n * sizeof(float);
    if (ok && expect_uma) {
        // CPU buffer should hold only graph input `x` (not copies of cur/aux nor moe_out).
        if (cpu_buf_size >= x_bytes * 2) {
            std::fprintf(stderr, "basic(uma=1): CPU compute buffer too large (%zu bytes for %zu byte input)\n",
                cpu_buf_size, x_bytes);
            ok = false;
        }
        if (moe_out->buffer == nullptr || moe_out->buffer->buft != gpu_buft) {
            std::fprintf(stderr, "basic(uma=1): moe_out not allocated in UMA GPU buffer\n");
            ok = false;
        }
    } else if (ok && !expect_uma) {
        if (moe_out->buffer == nullptr || moe_out->buffer->buft != cpu_buft) {
            std::fprintf(stderr, "basic(uma=0): discrete GPU unexpectedly moved moe_out off CPU buffer\n");
            ok = false;
        }
    }

    if (ok) {
        if (fake) {
            fake->launches   = 0;
            fake->copy_calls = 0;
            fake->queued.clear();
        }
        std::vector<float> ones(n, 1.0f), got(n, 0.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, x_bytes);
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;

        if (ok && fake) {
            // Only the graph input `x` should be copied to the UMA GPU; cur, aux, moe_out are zero-copy.
            if (expect_uma && fake->copy_calls != 1) {
                std::fprintf(stderr, "basic(uma=1): expected 1 copy call (input x only), got %d\n", fake->copy_calls);
                ok = false;
            }
            if (!expect_uma && fake->copy_calls < 4) {
                std::fprintf(stderr, "basic(uma=0): expected >= 4 copy calls on discrete GPU, got %d\n", fake->copy_calls);
                ok = false;
            }
        }

        ggml_backend_tensor_get(out, got.data(), 0, x_bytes);

        if (ok && !probe.inputs_ok) {
            std::fprintf(stderr, "basic(uma=%d): CPU sink saw wrong input values\n", (int) expect_uma);
            ok = false;
        }
        if (ok && expect_uma) {
            if (probe.src0_buft != gpu_buft || probe.src1_buft != gpu_buft || probe.dst_buft != gpu_buft) {
                std::fprintf(stderr, "basic(uma=1): CPU sink did not operate directly on UMA GPU buffers\n");
                ok = false;
            }
        }
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != 12.0f) {
                std::fprintf(stderr, "basic(uma=%d): out[%d]=%g expected 12\n", (int) expect_uma, i, got[i]);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_views_and_view_writes(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

    const int n = 64;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n * 2);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
    ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 2);
    ggml_set_input(x);
    ggml_set_input(rows);
    ggml_set_input(idx);

    // GPU -> CPU via a non-zero-offset view
    ggml_tensor * doubled = ggml_scale(ctx, x, 2.0f); // GPU: [2*n], all 2.0f
    ggml_tensor * slice   = ggml_view_1d(ctx, doubled, n, n * sizeof(float));

    sink_probe probe;
    probe.fake = fake;
    probe.expected_src0 = 2.0f;
    probe.scale = 3.0f; // writes 6.0f
    ggml_tensor * args[1] = { slice };
    ggml_tensor * cpu_base = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, n, 1, 1, args, 1, cpu_sink_op, 1, &probe);

    // CPU view-write (SET_ROWS) into cpu_base, then consumed by GPU
    ggml_tensor * scattered = ggml_set_rows(ctx, cpu_base, rows, idx);
    ggml_tensor * out       = ggml_scale(ctx, scattered, 2.0f); // GPU: 12 except rows 1 & 3 -> 14, 16
    ggml_set_output(out);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, doubled, gpu);
    ggml_backend_sched_set_tensor_backend(sched, cpu_base, cpu);
    ggml_backend_sched_set_tensor_backend(sched, scattered, cpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "views: alloc failed\n");
    }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(gpu);
    if (ok && (cpu_base->buffer == nullptr || cpu_base->buffer->buft != gpu_buft)) {
        std::fprintf(stderr, "views: cpu_base written by view-write was not placed in UMA GPU buffer\n");
        ok = false;
    }

    if (ok) {
        if (fake) {
            fake->copy_calls = 0;
            fake->queued.clear();
        }
        std::vector<float> ones(n * 2, 1.0f), got(n, 0.0f);
        const float row_vals[2] = { 7.0f, 8.0f };
        const int64_t row_ids[2] = { 1, 3 };
        ggml_backend_tensor_set(x, ones.data(), 0, ones.size() * sizeof(float));
        ggml_backend_tensor_set(rows, row_vals, 0, sizeof(row_vals));
        ggml_backend_tensor_set(idx, row_ids, 0, sizeof(row_ids));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        if (ok && fake && fake->copy_calls != 1) {
            // Only `x` crosses CPU -> GPU as INPUT; rows & idx stay on CPU, slice & scattered are zero-copy.
            std::fprintf(stderr, "views: expected 1 copy call (input x only), got %d\n", fake->copy_calls);
            ok = false;
        }
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        for (int i = 0; ok && i < n; ++i) {
            const float want = (i == 1) ? 14.0f : (i == 3) ? 16.0f : 12.0f;
            if (got[i] != want) {
                std::fprintf(stderr, "views: out[%d]=%g expected %g\n", i, got[i], want);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_overlap_safety(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake,
                         int n, bool parallel, int iterations) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, parallel, false);

    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);

    // Split 0 (GPU): cur = 2, aux = 6 (aux is ONLY read by Split 1 CPU)
    ggml_tensor * cur = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * aux = ggml_scale(ctx, cur, 3.0f);

    // Split 1 (CPU, overlap_next=true): reads cur & aux zero-copy, writes moe_out = 10 in UMA GPU buffer
    sink_probe probe;
    probe.fake = fake;
    ggml_tensor * args[2] = { cur, aux };
    ggml_tensor * moe_out = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args, 2, cpu_sink_op, 1, &probe);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, moe_out);

    // Split 2 (GPU, overlapped with Split 1 CPU!): allocates same-size intermediates (shexp_a, shexp_b, shexp)
    // which WOULD alias `aux` if gallocr freed `aux` before Split 2!
    ggml_tensor * shexp_a = ggml_scale(ctx, cur, 7.0f);     // 14
    ggml_tensor * shexp_b = ggml_scale(ctx, shexp_a, 2.0f); // 28
    ggml_tensor * shexp   = ggml_add(ctx, shexp_a, shexp_b); // 42
    // Split 3 (GPU): consumes moe_out (zero-copy from CPU) + shexp -> 52
    ggml_tensor * out     = ggml_add(ctx, moe_out, shexp);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, cur, gpu);
    ggml_backend_sched_set_tensor_backend(sched, aux, gpu);
    ggml_backend_sched_set_tensor_backend(sched, moe_out, cpu);
    ggml_backend_sched_set_tensor_backend(sched, shexp_a, gpu);
    ggml_backend_sched_set_tensor_backend(sched, shexp_b, gpu);
    ggml_backend_sched_set_tensor_backend(sched, shexp, gpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "overlap(n=%d, par=%d): alloc failed\n", n, (int) parallel);
    }

    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    if (ok && n_splits != 4) {
        std::fprintf(stderr, "overlap(n=%d, par=%d): expected 4 splits (overlap_next active), got %d\n",
            n, (int) parallel, n_splits);
        ok = false;
    }

    // Verify gallocr kept `aux`, `cur`, and `moe_out` completely disjoint from all Split 2 GPU tensors
    // AND separated by >= 128-byte cache-line granularity!
    const ggml_tensor * cpu_live[3] = { cur, aux, moe_out };
    const ggml_tensor * gpu_conc[3] = { shexp_a, shexp_b, shexp };
    for (int i = 0; ok && i < 3; ++i) {
        for (int j = 0; ok && j < 3; ++j) {
            if (ranges_overlap(cpu_live[i], gpu_conc[j])) {
                std::fprintf(stderr, "overlap(n=%d, par=%d): aliasing between cpu tensor %d and concurrent gpu tensor %d!\n",
                    n, (int) parallel, i, j);
                ok = false;
            }
            const auto a0 = reinterpret_cast<uintptr_t>(cpu_live[i]->data) & ~uintptr_t(127);
            const auto a1 = (reinterpret_cast<uintptr_t>(cpu_live[i]->data) + ggml_nbytes(cpu_live[i]) + 127) & ~uintptr_t(127);
            const auto b0 = reinterpret_cast<uintptr_t>(gpu_conc[j]->data) & ~uintptr_t(127);
            const auto b1 = (reinterpret_cast<uintptr_t>(gpu_conc[j]->data) + ggml_nbytes(gpu_conc[j]) + 127) & ~uintptr_t(127);
            if (a0 < b1 && b0 < a1) {
                std::fprintf(stderr, "overlap(n=%d, par=%d): 128B cache-line overlap between cpu tensor %d and gpu tensor %d!\n",
                    n, (int) parallel, i, j);
                ok = false;
            }
        }
    }

    std::vector<float> in_data(n), got(n);
    for (int iter = 0; ok && iter < iterations; ++iter) {
        const float v = float((iter % 7) + 1);
        std::fill(in_data.begin(), in_data.end(), v);
        probe.expected_src0 = v * 2.0f;
        probe.expected_src1 = v * 6.0f;
        probe.inputs_ok = false;
        if (fake) {
            fake->launches   = 0;
            fake->copy_calls = 0;
            fake->queued.clear();
        }
        ggml_backend_tensor_set(x, in_data.data(), 0, n * sizeof(float));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;

        if (ok && !probe.inputs_ok) {
            std::fprintf(stderr, "overlap(n=%d, par=%d, iter=%d): CPU sink saw corrupted inputs\n",
                n, (int) parallel, iter);
            ok = false;
        }
        if (ok && fake) {
            // Split 0 launched (1) and synced before CPU; Split 2 must already be queued (launches==2, queued==1)
            // when CPU sink executes!
            if (probe.launches_during_cpu != 2 || probe.queued_during_cpu != 1) {
                std::fprintf(stderr, "overlap(n=%d, par=%d, iter=%d): expected concurrent GPU launch (launches=%d queued=%d)\n",
                    n, (int) parallel, iter, probe.launches_during_cpu, probe.queued_during_cpu);
                ok = false;
            }
            if (fake->copy_calls != 1) {
                std::fprintf(stderr, "overlap(n=%d, par=%d, iter=%d): expected 1 copy call, got %d\n",
                    n, (int) parallel, iter, fake->copy_calls);
                ok = false;
            }
        }

        ggml_backend_tensor_get(out, got.data(), 0, n * sizeof(float));
        const float want = v * 52.0f;
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != want) {
                std::fprintf(stderr, "overlap(n=%d, par=%d, iter=%d): out[%d]=%g expected %g\n",
                    n, (int) parallel, iter, i, got[i], want);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_overlap_view_write_conflict(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

    const int n = 256;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);
    ggml_tensor * cur   = ggml_scale(ctx, x, 2.0f);   // GPU: 2
    ggml_tensor * other = ggml_scale(ctx, x, 9.0f);   // GPU: 9

    // Split 1 (CPU): reads `cur` zero-copy -> outputs 10
    sink_probe probe;
    probe.fake = fake;
    probe.expected_src0 = 2.0f;
    probe.scale = 5.0f;
    ggml_tensor * args[1] = { cur };
    ggml_tensor * moe_out = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args, 1, cpu_sink_op, 1, &probe);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, moe_out);

    // Next GPU ops mutate `cur` in-place via ggml_cpy(other, cur) BEFORE reading moe_out!
    // overlap_next MUST detect this view-write conflict and NOT run concurrently with CPU Split 1!
    ggml_tensor * overwritten = ggml_cpy(ctx, other, cur); // GPU: writes 9 into cur!
    ggml_tensor * out = ggml_add(ctx, moe_out, overwritten); // 10 + 9 = 19
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, cur, gpu);
    ggml_backend_sched_set_tensor_backend(sched, other, gpu);
    ggml_backend_sched_set_tensor_backend(sched, moe_out, cpu);
    ggml_backend_sched_set_tensor_backend(sched, overwritten, gpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "conflict: alloc failed\n");
    }

    if (ok) {
        if (fake) {
            fake->launches = 0;
            fake->queued.clear();
        }
        std::vector<float> ones(n, 1.0f), got(n, 0.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, n * sizeof(float));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(out, got.data(), 0, n * sizeof(float));

        if (ok && !probe.inputs_ok) {
            std::fprintf(stderr, "conflict: CPU sink saw overwritten cur!\n");
            ok = false;
        }
        if (ok && fake && (probe.launches_during_cpu != 1 || probe.queued_during_cpu != 0)) {
            std::fprintf(stderr, "conflict: overlap_next was not disabled on view-write conflict (launches=%d queued=%d)\n",
                probe.launches_during_cpu, probe.queued_during_cpu);
            ok = false;
        }
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != 19.0f) {
                std::fprintf(stderr, "conflict: out[%d]=%g expected 19\n", i, got[i]);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_multi_consumer_cpu_gpu_cpu_overlap(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake) {
    // Regression test for a subtle multi-consumer hazard:
    //   Split 0 (CPU): produces T (allocated in UMA GPU buffer because Split 1 GPU reads T)
    //   Split 1 (GPU): reads T -> produces g1, g2
    //   Split 2 (CPU, overlap_next=true): reads T (same exec backend as Split 0, but storage is GPU!) and g1 -> writes c2
    //   Split 3 (GPU, overlapped with Split 2): computes s = scale(g2, 5) — must NOT reuse T's freed GPU memory!
    //   Split 4 (GPU): out = add(c2, s)
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

    const int n = 512;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);

    sink_probe p0;
    p0.fake = fake;
    p0.expected_src0 = 1.0f;
    p0.scale = 2.0f; // T = 2
    ggml_tensor * args0[1] = { x };
    ggml_tensor * T = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args0, 1, cpu_sink_op, 1, &p0);

    ggml_tensor * g1 = ggml_scale(ctx, T, 3.0f);  // GPU: 6
    ggml_tensor * g2 = ggml_scale(ctx, g1, 2.0f); // GPU: 12

    sink_probe p2;
    p2.fake = fake;
    p2.expected_src0 = 2.0f; // T
    p2.expected_src1 = 6.0f; // g1
    p2.scale = 4.0f;         // c2 = 8
    ggml_tensor * args2[2] = { T, g1 };
    ggml_tensor * c2 = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args2, 2, cpu_sink_op, 1, &p2);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, c2);

    ggml_tensor * s1  = ggml_scale(ctx, g2, 5.0f); // GPU overlap: 60
    ggml_tensor * s2  = ggml_scale(ctx, s1, 1.0f); // GPU overlap: 60
    ggml_tensor * out = ggml_add(ctx, c2, s2);     // GPU: 68
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, T, cpu);
    ggml_backend_sched_set_tensor_backend(sched, g1, gpu);
    ggml_backend_sched_set_tensor_backend(sched, g2, gpu);
    ggml_backend_sched_set_tensor_backend(sched, c2, cpu);
    ggml_backend_sched_set_tensor_backend(sched, s1, gpu);
    ggml_backend_sched_set_tensor_backend(sched, s2, gpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "multi_consumer: alloc failed\n");
    }
    if (ok && (ranges_overlap(T, s1) || ranges_overlap(T, s2) || ranges_overlap(g1, s1) || ranges_overlap(g1, s2))) {
        std::fprintf(stderr, "multi_consumer: gallocr aliased T or g1 with concurrent GPU split!\n");
        ok = false;
    }
    if (ok) {
        if (fake) {
            fake->launches = 0;
            fake->queued.clear();
        }
        std::vector<float> ones(n, 1.0f), got(n, 0.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, n * sizeof(float));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(out, got.data(), 0, n * sizeof(float));
        if (ok && (!p0.inputs_ok || !p2.inputs_ok)) {
            std::fprintf(stderr, "multi_consumer: CPU op saw corrupted input\n");
            ok = false;
        }
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != 68.0f) {
                std::fprintf(stderr, "multi_consumer: out[%d]=%g expected 68\n", i, got[i]);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_inplace_cross_buffer_guard(ggml_backend_t gpu, ggml_backend_t cpu) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

    const int n = 256;
    ggml_init_params params{ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);
    ggml_tensor * a = ggml_scale(ctx, x, 2.0f); // GPU
    ggml_tensor * b = ggml_scale(ctx, a, 3.0f); // CPU inplace-eligible op, NOT consumed by GPU
    ggml_set_output(b);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, b);

    ggml_backend_sched_set_tensor_backend(sched, a, gpu);
    ggml_backend_sched_set_tensor_backend(sched, b, cpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "inplace_guard: alloc failed\n");
    }
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu);
    if (ok && (b->buffer == nullptr || b->buffer->buft != cpu_buft)) {
        std::fprintf(stderr, "inplace_guard: CPU inplace op hijacked GPU buffer!\n");
        ok = false;
    }
    if (ok) {
        std::vector<float> ones(n, 1.0f), got(n, 0.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, n * sizeof(float));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(b, got.data(), 0, n * sizeof(float));
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != 6.0f) {
                std::fprintf(stderr, "inplace_guard: b[%d]=%g expected 6\n", i, got[i]);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_uma_input_zero_copy(ggml_backend_t gpu, ggml_backend_t cpu, fake_gpu_state * fake, bool parallel) {
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, parallel, false);
    ggml_backend_sched_set_uma_input_zero_copy(sched, true);

    const int n = 1024;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);

    // Both GPU and CPU splits read graph input `x`
    ggml_tensor * cur = ggml_scale(ctx, x, 2.0f); // GPU: 2*v
    sink_probe probe;
    probe.fake = fake;
    ggml_tensor * args[2] = { cur, x };
    ggml_tensor * moe_out = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args, 2, cpu_sink_op, 1, &probe);
    ggml_tensor * out     = ggml_add(ctx, cur, moe_out); // GPU: 2*v + (2*v * 5) = 12*v
    ggml_set_output(out);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, cur, gpu);
    ggml_backend_sched_set_tensor_backend(sched, moe_out, cpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "uma_input(par=%d): alloc failed\n", (int) parallel);
    }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu);
    const size_t cpu_bytes = ggml_backend_sched_get_buffer_size(sched, cpu);

    if (ok && !parallel) {
        if (x->buffer == nullptr || x->buffer->buft != gpu_buft || !ggml_backend_buffer_is_host_accessible(x->buffer)) {
            std::fprintf(stderr, "uma_input(par=0): graph input x not placed in host-accessible UMA GPU buffer\n");
            ok = false;
        }
        if (cpu_bytes != 0) {
            std::fprintf(stderr, "uma_input(par=0): expected 0-byte CPU compute buffer, got %zu\n", cpu_bytes);
            ok = false;
        }
    } else if (ok && parallel) {
        if (x->buffer == nullptr || x->buffer->buft != cpu_buft) {
            std::fprintf(stderr, "uma_input(par=1): pipelined graph input x must stay on CPU buffer\n");
            ok = false;
        }
    }

    std::vector<float> got(n);
    for (int iter = 0; ok && iter < 3; ++iter) {
        const float v = float(iter + 1);
        probe.expected_src0 = v * 2.0f;
        probe.expected_src1 = v;
        probe.inputs_ok = false;
        if (fake) {
            fake->copy_calls = 0;
            fake->queued.clear();
        }
        // Mirror llama-graph.cpp set_input(): write directly to host-accessible tensor->data
        GGML_ASSERT(ggml_backend_buffer_is_host_accessible(x->buffer));
        float * x_ptr = static_cast<float *>(x->data);
        for (int i = 0; i < n; ++i) {
            x_ptr[i] = v;
        }
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        if (ok && fake) {
            const int want_copies = parallel ? 1 : 0;
            if (fake->copy_calls != want_copies) {
                std::fprintf(stderr, "uma_input(par=%d, iter=%d): expected %d copy calls, got %d\n",
                    (int) parallel, iter, want_copies, fake->copy_calls);
                ok = false;
            }
        }
        ggml_backend_tensor_get(out, got.data(), 0, n * sizeof(float));
        if (ok && !probe.inputs_ok) {
            std::fprintf(stderr, "uma_input(par=%d, iter=%d): CPU sink saw wrong inputs\n", (int) parallel, iter);
            ok = false;
        }
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != v * 12.0f) {
                std::fprintf(stderr, "uma_input(par=%d, iter=%d): out[%d]=%g expected %g\n",
                    (int) parallel, iter, i, got[i], v * 12.0f);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_real_backends(ggml_backend_t cpu) {
    ggml_backend_load_all();
    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_t real_gpu = ggml_backend_dev_init(dev, nullptr);
        if (!real_gpu) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(real_gpu);
        const bool is_uma = !ggml_backend_buft_is_host(buft) && ggml_backend_buft_is_host_accessible(buft);
        std::printf("testing real GPU %s (buft=%s, uma_zero_copy=%d)\n",
            ggml_backend_dev_name(dev), ggml_backend_buft_name(buft), (int) is_uma);

        bool dev_ok = test_basic_zero_copy(real_gpu, cpu, nullptr, is_uma);
        if (is_uma) {
            dev_ok = dev_ok &&
                test_views_and_view_writes(real_gpu, cpu, nullptr) &&
                test_overlap_safety(real_gpu, cpu, nullptr, 7,    false, 20) &&
                test_overlap_safety(real_gpu, cpu, nullptr, 33,   false, 20) &&
                test_overlap_safety(real_gpu, cpu, nullptr, 4096, false, 20) &&
                test_overlap_safety(real_gpu, cpu, nullptr, 1024, true,  10) &&
                test_overlap_view_write_conflict(real_gpu, cpu, nullptr) &&
                test_multi_consumer_cpu_gpu_cpu_overlap(real_gpu, cpu, nullptr) &&
                test_inplace_cross_buffer_guard(real_gpu, cpu) &&
                test_uma_input_zero_copy(real_gpu, cpu, nullptr, false) &&
                test_uma_input_zero_copy(real_gpu, cpu, nullptr, true);
        }
        ggml_backend_free(real_gpu);
        ok = ok && dev_ok;
    }
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();

    fake_gpu_state uma_gpu;
    init_fake_gpu(uma_gpu, cpu, true);

    fake_gpu_state discrete_gpu;
    init_fake_gpu(discrete_gpu, cpu, false);

    bool ok = true;
    ok = ok && test_basic_zero_copy(&uma_gpu.backend, cpu, &uma_gpu, true);
    ok = ok && test_basic_zero_copy(&discrete_gpu.backend, cpu, &discrete_gpu, false);
    ok = ok && test_views_and_view_writes(&uma_gpu.backend, cpu, &uma_gpu);
    ok = ok && test_overlap_safety(&uma_gpu.backend, cpu, &uma_gpu, 7,    false, 3);
    ok = ok && test_overlap_safety(&uma_gpu.backend, cpu, &uma_gpu, 33,   false, 3);
    ok = ok && test_overlap_safety(&uma_gpu.backend, cpu, &uma_gpu, 1024, false, 3);
    ok = ok && test_overlap_safety(&uma_gpu.backend, cpu, &uma_gpu, 1024, true,  4);
    ok = ok && test_overlap_view_write_conflict(&uma_gpu.backend, cpu, &uma_gpu);
    ok = ok && test_multi_consumer_cpu_gpu_cpu_overlap(&uma_gpu.backend, cpu, &uma_gpu);
    ok = ok && test_inplace_cross_buffer_guard(&uma_gpu.backend, cpu);
    ok = ok && test_uma_input_zero_copy(&uma_gpu.backend, cpu, &uma_gpu, false);
    ok = ok && test_uma_input_zero_copy(&uma_gpu.backend, cpu, &uma_gpu, true);
    ok = ok && test_real_backends(cpu);

    ggml_backend_free(cpu);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
