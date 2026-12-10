// SPDX-License-Identifier: Apache-2.0
// An independent GPU compute prefix immediately following a CPU split (e.g., MoE shared experts running
// alongside a CPU MoE sink) is launched asynchronously on the GPU right after the CPU split's inputs
// are copied to host memory and before the CPU split runs, so GPU compute overlaps CPU/SSD work.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace {

ggml_backend_buffer_type gpu_buffer_type;

ggml_backend_buffer_type_t gpu_get_buffer_type(ggml_backend_dev_t) { return &gpu_buffer_type; }
const char * gpu_buffer_type_name(ggml_backend_buffer_type_t) { return "fake GPU"; }
bool gpu_buffer_type_is_host(ggml_backend_buffer_type_t) { return false; }
bool gpu_supports_every_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
bool gpu_supports_own_buffers(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return buft == &gpu_buffer_type; }

ggml_backend_t cpu;
std::vector<std::function<void()>> queued;
int gpu_launches = 0;

void gpu_synchronize(ggml_backend_t) {
    for (auto & work : queued) {
        work();
    }
    queued.clear();
}

enum ggml_status gpu_graph_compute(ggml_backend_t, ggml_cgraph * graph) {
    ++gpu_launches;
    queued.push_back([graph] { ggml_backend_graph_compute(cpu, graph); });
    return GGML_STATUS_SUCCESS;
}

ggml_backend_event_t gpu_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event{ dev, nullptr };
}

void gpu_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete event;
}

void gpu_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t) {
    gpu_synchronize(nullptr);
}

void gpu_event_record(ggml_backend_t, ggml_backend_event_t) {}
void gpu_event_wait(ggml_backend_t, ggml_backend_event_t) {}

struct sink_probe {
    int launches_before_cpu_sink = -1;
    int queued_during_cpu_sink   = -1;
    bool input_matched           = false;
};

void cpu_sink_custom(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * probe = static_cast<sink_probe *>(userdata);
    probe->launches_before_cpu_sink = gpu_launches;
    probe->queued_during_cpu_sink   = (int) queued.size();

    const float * src = static_cast<const float *>(dst->src[0]->data);
    float * out = static_cast<float *>(dst->data);
    const int64_t n = ggml_nelements(dst);
    bool all_ok = true;
    for (int64_t i = 0; i < n; ++i) {
        if (src[i] != 2.0f) {
            all_ok = false;
        }
        out[i] = src[i] * 5.0f; // 10.0f
    }
    probe->input_matched = all_ok;
}

enum class case_kind {
    with_shexp,
    no_shexp,
    view_only,
};

bool test_overlap_case(ggml_backend_t gpu_backend, case_kind kind, bool parallel, bool overlap_enabled = true,
                       bool check_fake_probe = true) {
    ggml_backend_t backends[2] = { gpu_backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, parallel, false);
    if (!overlap_enabled) {
        ggml_backend_sched_set_cpu_gpu_overlap(sched, false);
    }

    const int n = 1024;
    ggml_init_params params{ ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);

    // Split 0 (GPU): pre-MoE activation (x * 2 = 2) and an auxiliary tensor freed after CPU sink copy
    ggml_tensor * cur = ggml_scale(ctx, x, 2.0f);
    ggml_tensor * aux = ggml_scale(ctx, cur, 3.0f); // 6, only used by CPU sink

    // Split 1 (CPU): custom MoE sink reading cur and aux -> outputs 10
    sink_probe probe;
    ggml_tensor * args[2] = { cur, aux };
    ggml_tensor * moe_out = ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, args, 2, cpu_sink_custom, 1, &probe);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, moe_out);

    ggml_tensor * out = nullptr;
    if (kind == case_kind::with_shexp) {
        // Independent GPU prefix after CPU split: shexp = (cur * 7) * 2 = 28
        ggml_tensor * shexp_mid = ggml_scale(ctx, cur, 7.0f);
        ggml_tensor * shexp = ggml_scale(ctx, shexp_mid, 2.0f);
        // Consumer depending on moe_out (CPU) + shexp (GPU) -> 38
        out = ggml_add(ctx, moe_out, shexp);
        ggml_backend_sched_set_tensor_backend(sched, shexp_mid, gpu_backend);
        ggml_backend_sched_set_tensor_backend(sched, shexp, gpu_backend);
    } else if (kind == case_kind::view_only) {
        // View-only GPU node right after CPU split must NOT spawn an empty GPU split
        ggml_tensor * cur_view = ggml_reshape_1d(ctx, cur, n);
        out = ggml_add(ctx, moe_out, cur_view);
        ggml_backend_sched_set_tensor_backend(sched, cur_view, gpu_backend);
    } else {
        // Immediate consumer of moe_out (no independent prefix) -> 10 + 2 = 12
        out = ggml_add(ctx, moe_out, cur);
    }
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_sched_set_tensor_backend(sched, cur, gpu_backend);
    ggml_backend_sched_set_tensor_backend(sched, aux, gpu_backend);
    ggml_backend_sched_set_tensor_backend(sched, moe_out, cpu);
    ggml_backend_sched_set_tensor_backend(sched, out, gpu_backend);

    bool ok = ggml_backend_sched_alloc_graph(sched, graph);
    if (!ok) {
        std::fprintf(stderr, "kind=%d parallel=%d overlap=%d: alloc failed\n",
            (int) kind, (int) parallel, (int) overlap_enabled);
    }

    const bool expect_overlap = overlap_enabled && kind == case_kind::with_shexp;
    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    const int want_splits = expect_overlap ? 4 : 3;
    if (ok && n_splits != want_splits) {
        std::fprintf(stderr, "kind=%d parallel=%d overlap=%d: expected %d splits, got %d\n",
            (int) kind, (int) parallel, (int) overlap_enabled, want_splits, n_splits);
        ok = false;
    }

    const int n_runs = parallel ? 2 : 1;
    for (int run = 0; ok && run < n_runs; ++run) {
        gpu_launches = 0;
        queued.clear();
        probe = {};

        std::vector<float> ones(n, 1.0f), got(n, 0.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, n * sizeof(float));
        ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_tensor_get(out, got.data(), 0, n * sizeof(float));

        if (ok && !probe.input_matched) {
            std::fprintf(stderr, "kind=%d parallel=%d overlap=%d run=%d: CPU sink saw corrupted input\n",
                (int) kind, (int) parallel, (int) overlap_enabled, run);
            ok = false;
        }
        if (ok && check_fake_probe && expect_overlap) {
            // Split 0 launched (1) and synchronized before CPU sink; Split 2 (shexp) must already be queued (2)
            // when CPU sink executes!
            if (probe.launches_before_cpu_sink != 2 || probe.queued_during_cpu_sink != 1) {
                std::fprintf(stderr,
                    "kind=with_shexp parallel=%d run=%d: expected GPU shexp queued during CPU sink (launches=%d queued=%d)\n",
                    (int) parallel, run, probe.launches_before_cpu_sink, probe.queued_during_cpu_sink);
                ok = false;
            }
        }
        if (ok && check_fake_probe && !expect_overlap) {
            if (probe.launches_before_cpu_sink != 1 || probe.queued_during_cpu_sink != 0) {
                std::fprintf(stderr,
                    "kind=%d parallel=%d overlap=%d run=%d: unexpected GPU work queued during CPU sink (launches=%d queued=%d)\n",
                    (int) kind, (int) parallel, (int) overlap_enabled, run,
                    probe.launches_before_cpu_sink, probe.queued_during_cpu_sink);
                ok = false;
            }
        }
        const float expected = (kind == case_kind::with_shexp) ? 38.0f : 12.0f;
        for (int i = 0; ok && i < n; ++i) {
            if (got[i] != expected) {
                std::fprintf(stderr, "kind=%d parallel=%d overlap=%d run=%d: out[%d]=%g, expected %g\n",
                    (int) kind, (int) parallel, (int) overlap_enabled, run, i, got[i], expected);
                ok = false;
            }
        }
    }

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    return ok;
}

bool test_real_gpu_backends() {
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
        std::printf("testing real GPU overlap on %s\n", ggml_backend_dev_name(dev));
        const bool dev_ok =
            test_overlap_case(real_gpu, case_kind::with_shexp, false, true,  false) &&
            test_overlap_case(real_gpu, case_kind::with_shexp, true,  true,  false) &&
            test_overlap_case(real_gpu, case_kind::with_shexp, false, false, false) &&
            test_overlap_case(real_gpu, case_kind::no_shexp,   false, true,  false) &&
            test_overlap_case(real_gpu, case_kind::view_only,  false, true,  false);
        ggml_backend_free(real_gpu);
        ok = ok && dev_ok;
    }
    return ok;
}

} // namespace

int main() {
    cpu = ggml_backend_cpu_init();
    gpu_buffer_type = *ggml_backend_cpu_buffer_type();
    gpu_buffer_type.iface.get_name = gpu_buffer_type_name;
    gpu_buffer_type.iface.is_host = gpu_buffer_type_is_host;
    ggml_backend_device gpu_device = *ggml_backend_get_device(cpu);
    gpu_device.iface.get_buffer_type = gpu_get_buffer_type;
    gpu_device.iface.supports_op = gpu_supports_every_op;
    gpu_device.iface.supports_buft = gpu_supports_own_buffers;
    gpu_device.iface.event_new = gpu_event_new;
    gpu_device.iface.event_free = gpu_event_free;
    gpu_device.iface.event_synchronize = gpu_event_synchronize;
    ggml_backend gpu = *cpu;
    gpu.device = &gpu_device;
    gpu.iface.graph_compute = gpu_graph_compute;
    gpu.iface.synchronize = gpu_synchronize;
    gpu.iface.event_record = gpu_event_record;
    gpu.iface.event_wait = gpu_event_wait;

    const bool ok =
        test_overlap_case(&gpu, case_kind::with_shexp, false, true) &&
        test_overlap_case(&gpu, case_kind::with_shexp, true,  true) &&
        test_overlap_case(&gpu, case_kind::with_shexp, false, false) &&
        test_overlap_case(&gpu, case_kind::no_shexp,   false, true) &&
        test_overlap_case(&gpu, case_kind::view_only,  false, true) &&
        test_real_gpu_backends();
    ggml_backend_free(cpu);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
