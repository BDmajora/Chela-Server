// SPDX-License-Identifier: Apache-2.0
// The GPU lane against the chain computed by hand: weights where the device cannot read them (copied), weights in
// registered host memory (in place), and a failed read, which must end the pass with an error and every other credit back.
// Then layers of different formats in one pass, each declared: a larger one after a smaller one, a supported one after
// one the device cannot run.
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#ifdef SSD_TEST_GRAPH_LANE_DIRECT
#include "gpu/graph-lane.h"
#endif
#include "gpu/provider.h"
#include "host/arbiter.h"
#include "platform/memory.h"
#include "runtime-services.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>
#include "declared-layout.h"

namespace {
constexpr int latent = 320, hidden = 64, experts = 8, tokens = 96, nslots = 3;
constexpr size_t aligned = size_t(1) << 16;

[[noreturn]] void fail(const char * what) {
    std::fprintf(stderr, "test-graph-lane: %s\n", what);
    std::exit(1);
}

struct memory {
    void * data = nullptr;
    size_t bytes = 0;
    explicit memory(size_t n) : bytes((n + aligned - 1) & ~(aligned - 1)) {
        data = ssd::platform::aligned_alloc_bytes(aligned, bytes);
        if (!data) { fail("allocation"); }
    }
    ~memory() { ssd::platform::aligned_free(data); }
    memory(const memory &) = delete;
    memory & operator=(const memory &) = delete;
    char * at(size_t offset) const { return static_cast<char *>(data) + offset; }
};

std::vector<float> normal(size_t n, unsigned seed) {
    std::mt19937 engine(seed);
    std::normal_distribution<float> values(0.0f, 0.5f);
    std::vector<float> out(n);
    for (auto & v : out) { v = values(engine); }
    return out;
}

struct stage_state {
    int failing = -1, released = 0;
    static int call(void * context, int32_t request, int phase) {
        auto & self = *static_cast<stage_state *>(context);
        if (phase == 1) { ++self.released; return 1; }
        return request != self.failing;
    }
};

// Simulates a bounded SSD read ring (capacity `depth` credits): phase 2 (poll) grants a credit only while
// active < depth; phase 0 (blocking wait) fails immediately if active >= depth (would deadlock on real I/O);
// phase 1 releases a credit and records release order.
struct bounded_ring_state {
    int depth = 4;
    int failing = -1;
    int active = 0;
    int max_active = 0;
    int released = 0;
    int blocking_waits = 0;
    int poll_ready_after_launches = 0;
    const int * launches = nullptr;
    std::vector<int32_t> release_order;
    std::vector<uint8_t> acquired;

    explicit bounded_ring_state(int total, int d = 4, int fail_req = -1,
            int ready_after = 0, const int * launch_counter = nullptr)
        : depth(d), failing(fail_req), poll_ready_after_launches(ready_after), launches(launch_counter),
          acquired(size_t(total), 0) {}

    static int call(void * context, int32_t request, int phase) {
        auto & self = *static_cast<bounded_ring_state *>(context);
        if (request < 0 || size_t(request) >= self.acquired.size()) { fail("bounded ring request out of range"); }
        if (phase == 1) {
            if (!self.acquired[size_t(request)]) { fail("bounded ring released an unacquired credit"); }
            self.acquired[size_t(request)] = 0;
            --self.active;
            ++self.released;
            self.release_order.push_back(request);
            return 1;
        }
        if (phase == 0) { ++self.blocking_waits; }
        if (self.acquired[size_t(request)]) { return 1; }
        if (request == self.failing) { return 0; }
        if (phase == 2 && self.launches && *self.launches < self.poll_ready_after_launches) { return 0; }
        if (self.active >= self.depth) {
            if (phase == 0) { fail("blocking wait while bounded ring is full (deadlock hazard)"); }
            return 0;
        }
        self.acquired[size_t(request)] = 1;
        ++self.active;
        self.max_active = std::max(self.max_active, self.active);
        return 1;
    }
};

// ---- Synthetic host-accessible UMA iGPU backend for testing fallback, async ping-pong, and decode cost fit ----
struct fake_uma_device {
    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend_buffer_type buft{};
    enum ggml_backend_dev_type dev_type          = GGML_BACKEND_DEVICE_TYPE_IGPU;
    bool                     allow_no_res_import = false;
    bool                     disable_post_norm   = false;
    bool                     allow_host_ptr      = false;
    bool                     expose_weight_align = false;
    size_t                   alignment           = 32;
    const char *             track_range_lo      = nullptr;
    const char *             track_range_hi      = nullptr;
    int                      extra_row_delay_us  = 0;
    int                      copied_weight_delay_us = 0;
    bool                     quad_row_delay      = false;
    int                      buft_allocs         = 0;
    int                      graph_launches      = 0;
    int                      in_place_weights    = 0;
    size_t                   total_mem           = size_t(4) << 30;
    size_t                   allocated_mem       = 0;
};

struct fake_uma_backend_ctx {
    fake_uma_device * dev = nullptr;
    ggml_backend_t    cpu = nullptr;
    std::vector<std::function<void()>> queued;
};

const char * fake_uma_reg_name(ggml_backend_reg_t) { return "fake_uma_reg"; }
size_t fake_uma_reg_dev_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t fake_uma_reg_dev_get(ggml_backend_reg_t reg, size_t) {
    return &static_cast<fake_uma_device *>(reg->context)->device;
}
bool fake_uma_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    if (!buft || !buft->device) { return false; }
    auto * st = static_cast<fake_uma_device *>(buft->device->context);
    return st && buft == &st->buft;
}
void fake_uma_buf_free_owned(ggml_backend_buffer_t buffer) {
    if (buffer->buft && buffer->buft->context) {
        auto * st = static_cast<fake_uma_device *>(buffer->buft->context);
        st->allocated_mem = st->allocated_mem >= buffer->size ? st->allocated_mem - buffer->size : 0;
    }
    ssd::platform::aligned_free(buffer->context);
}
void fake_uma_buf_free_borrowed(ggml_backend_buffer_t buffer) {
    if (buffer->buft && buffer->buft->context) {
        auto * st = static_cast<fake_uma_device *>(buffer->buft->context);
        st->allocated_mem = st->allocated_mem >= buffer->size ? st->allocated_mem - buffer->size : 0;
    }
}
void * fake_uma_buf_get_base(ggml_backend_buffer_t buffer) { return buffer->context; }
void fake_uma_buf_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t offs, size_t size) {
    std::memset(static_cast<char *>(t->data) + offs, v, size);
}
void fake_uma_buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offs, size_t size) {
    std::memcpy(static_cast<char *>(t->data) + offs, data, size);
}
void fake_uma_buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offs, size_t size) {
    std::memcpy(data, static_cast<const char *>(t->data) + offs, size);
}
void fake_uma_buf_clear(ggml_backend_buffer_t buffer, uint8_t v) {
    std::memset(buffer->context, v, buffer->size);
}
ggml_backend_buffer_t fake_uma_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<fake_uma_device *>(buft->context);
    const size_t alloc_size = (std::max<size_t>(size, 4096) + 4095) & ~size_t(4095);
    void * data = ssd::platform::aligned_alloc_bytes(4096, alloc_size);
    if (!data) { return nullptr; }
    ++st->buft_allocs;
    st->allocated_mem += size;
    static const ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ fake_uma_buf_free_owned,
        /* .get_base      = */ fake_uma_buf_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ fake_uma_buf_memset,
        /* .set_tensor    = */ fake_uma_buf_set,
        /* .get_tensor    = */ fake_uma_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ fake_uma_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    return ggml_backend_buffer_init(buft, iface, data, size);
}
ggml_backend_buffer_t fake_uma_import_no_res(ggml_backend_dev_t dev, void * ptr, size_t size, size_t) {
    auto * st = static_cast<fake_uma_device *>(dev->context);
    st->allocated_mem += size;
    static const ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ fake_uma_buf_free_borrowed,
        /* .get_base      = */ fake_uma_buf_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ fake_uma_buf_memset,
        /* .set_tensor    = */ fake_uma_buf_set,
        /* .get_tensor    = */ fake_uma_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ fake_uma_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    return ggml_backend_buffer_init(&st->buft, iface, ptr, size);
}
size_t fake_uma_weight_align(ggml_backend_dev_t dev, enum ggml_type type) {
    auto * st = static_cast<fake_uma_device *>(dev->context);
    if (type == GGML_TYPE_F32) { return std::min<size_t>(st->alignment, 32); }
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) { return std::min<size_t>(st->alignment, 16); }
    return st->alignment;
}
void * fake_uma_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    auto * st = static_cast<fake_uma_device *>(reg->context);
    if (std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return reinterpret_cast<void *>(fake_uma_buft_is_host_accessible);
    }
    if (st->allow_no_res_import && std::strcmp(name, "ggml_backend_ssd_dev_buffer_from_host_ptr") == 0) {
        return reinterpret_cast<void *>(fake_uma_import_no_res);
    }
    if (st->expose_weight_align && std::strcmp(name, "ggml_backend_ssd_dev_weight_alignment") == 0) {
        return reinterpret_cast<void *>(fake_uma_weight_align);
    }
    return nullptr;
}
const char * fake_uma_buft_name(ggml_backend_buffer_type_t) { return "fake_UMA"; }
size_t fake_uma_buft_alignment(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<fake_uma_device *>(buft->context);
    return st ? st->alignment : 32;
}
bool fake_uma_buft_is_host(ggml_backend_buffer_type_t) { return false; }

const char * fake_uma_dev_name(ggml_backend_dev_t) { return "fake_UMA0"; }
const char * fake_uma_dev_desc(ggml_backend_dev_t) { return "Fake UMA iGPU"; }
void fake_uma_dev_mem(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * st = dev ? static_cast<fake_uma_device *>(dev->context) : nullptr;
    const size_t limit = st ? st->total_mem : (size_t(4) << 30);
    const size_t used  = st ? st->allocated_mem : 0;
    *total = limit;
    *free  = used < limit ? limit - used : 0;
}
enum ggml_backend_dev_type fake_uma_dev_type(ggml_backend_dev_t dev) {
    auto * st = dev ? static_cast<fake_uma_device *>(dev->context) : nullptr;
    return st ? st->dev_type : GGML_BACKEND_DEVICE_TYPE_IGPU;
}
void fake_uma_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * st = static_cast<fake_uma_device *>(dev->context);
    *props = {};
    props->name = fake_uma_dev_name(dev);
    props->description = fake_uma_dev_desc(dev);
    props->type = fake_uma_dev_type(dev);
    fake_uma_dev_mem(dev, &props->memory_free, &props->memory_total);
    props->caps.async = true;
    props->caps.buffer_from_host_ptr = st ? st->allow_host_ptr : false;
}
ggml_backend_buffer_type_t fake_uma_dev_buft(ggml_backend_dev_t dev) {
    return &static_cast<fake_uma_device *>(dev->context)->buft;
}
bool fake_uma_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto * st = static_cast<fake_uma_device *>(dev->context);
    if (st && st->disable_post_norm && op->op == GGML_OP_RMS_NORM) { return false; }
    if (op->op == GGML_OP_MUL_MAT) {
        const ggml_type t = op->src[0]->type;
        if (t == GGML_TYPE_I32 || t == GGML_TYPE_I16 || t == GGML_TYPE_I8 || t == GGML_TYPE_I64 || t == GGML_TYPE_F64) {
            return false;
        }
    }
    return op->op != GGML_OP_CUSTOM;
}
bool fake_uma_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == &static_cast<fake_uma_device *>(dev->context)->buft;
}
const char * fake_uma_backend_name(ggml_backend_t) { return "fake_UMA"; }
void fake_uma_backend_free(ggml_backend_t backend) {
    auto * ctx = static_cast<fake_uma_backend_ctx *>(backend->context);
    if (ctx->cpu) { ggml_backend_free(ctx->cpu); }
    delete ctx;
    delete backend;
}
void fake_uma_backend_sync(ggml_backend_t backend) {
    auto * ctx = static_cast<fake_uma_backend_ctx *>(backend->context);
    auto work = std::move(ctx->queued);
    ctx->queued.clear();
    for (auto & fn : work) { fn(); }
}
enum ggml_status fake_uma_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<fake_uma_backend_ctx *>(backend->context);
    ++ctx->dev->graph_launches;
    const int delay_us = ctx->dev->extra_row_delay_us;
    const int copied_delay_us = ctx->dev->copied_weight_delay_us;
    // Defer graph execution until synchronize() so ping-pong double-buffering truly prepares the next batch
    // in slot 1 while this batch's inputs/weights still reside unread in slot 0.
    ctx->queued.push_back([ctx, graph, delay_us, copied_delay_us] {
        int64_t copied_weights = 0;
        if (ctx->dev->track_range_lo && ctx->dev->track_range_hi) {
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * n = ggml_graph_node(graph, i);
                if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[0]->data) {
                    const char * p = static_cast<const char *>(n->src[0]->data);
                    if (p >= ctx->dev->track_range_lo && p < ctx->dev->track_range_hi) {
                        ++ctx->dev->in_place_weights;
                    } else {
                        ++copied_weights;
                    }
                }
            }
        }
        int64_t total_delay_us = 0;
        if (delay_us > 0) {
            int64_t total_rows = 0;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * n = ggml_graph_node(graph, i);
                if (n->op == GGML_OP_MUL_MAT && n->ne[0] == latent) { total_rows += n->ne[1]; }
            }
            const int64_t mult = ctx->dev->quad_row_delay ? total_rows * total_rows : total_rows;
            total_delay_us += int64_t(delay_us) * mult;
        }
        if (copied_delay_us > 0 && copied_weights > 0) {
            total_delay_us += int64_t(copied_delay_us) * copied_weights;
        }
        if (total_delay_us > 0) {
            // Busy-wait rather than sleep_for so delay resolution is accurate on Windows (15.6 ms default timer tick).
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(total_delay_us);
            while (std::chrono::steady_clock::now() < until) {}
        }
        if (ggml_backend_graph_compute(ctx->cpu, graph) != GGML_STATUS_SUCCESS) {
            fail("fake UMA CPU execution failed");
        }
    });
    return GGML_STATUS_SUCCESS;
}
ggml_backend_t fake_uma_dev_init(ggml_backend_dev_t dev, const char *) {
    auto * st = static_cast<fake_uma_device *>(dev->context);
    auto * ctx = new fake_uma_backend_ctx();
    ctx->dev = st;
    ctx->cpu = ggml_backend_cpu_init();
    if (!ctx->cpu) { fail("cannot create CPU backend for fake UMA device"); }
    ggml_backend_cpu_set_n_threads(ctx->cpu, 1);
    static const ggml_backend_i iface = {
        /* .get_name           = */ fake_uma_backend_name,
        /* .free               = */ fake_uma_backend_free,
        /* .set_tensor_async   = */ nullptr,
        /* .get_tensor_async   = */ nullptr,
        /* .get_tensor_2d_async = */ nullptr,
        /* .set_tensor_2d_async = */ nullptr,
        /* .cpy_tensor_async   = */ nullptr,
        /* .synchronize        = */ fake_uma_backend_sync,
        /* .graph_plan_create  = */ nullptr,
        /* .graph_plan_free    = */ nullptr,
        /* .graph_plan_update  = */ nullptr,
        /* .graph_plan_compute = */ nullptr,
        /* .graph_compute      = */ fake_uma_backend_graph_compute,
        /* .event_record       = */ nullptr,
        /* .event_wait         = */ nullptr,
        /* .graph_optimize     = */ nullptr,
        /* .graph_reserve      = */ nullptr,
    };
    static ggml_guid guid = { 0x47, 0x4c, 0x55, 0x4d, 0x41, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x01 };
    return new ggml_backend{ &guid, iface, dev, ctx };
}
void init_fake_uma_device(fake_uma_device & st, bool allow_no_res, int extra_row_delay_us = 0,
        bool allow_host_ptr = false, size_t alignment = 32, bool expose_weight_align = false,
        enum ggml_backend_dev_type dev_type = GGML_BACKEND_DEVICE_TYPE_IGPU) {
    st = {};
    st.dev_type = dev_type;
    st.allow_no_res_import = allow_no_res;
    st.allow_host_ptr = allow_host_ptr;
    st.expose_weight_align = expose_weight_align;
    st.alignment = alignment;
    st.extra_row_delay_us = extra_row_delay_us;
    st.reg.api_version = GGML_BACKEND_API_VERSION;
    st.reg.iface.get_name = fake_uma_reg_name;
    st.reg.iface.get_device_count = fake_uma_reg_dev_count;
    st.reg.iface.get_device = fake_uma_reg_dev_get;
    st.reg.iface.get_proc_address = fake_uma_reg_get_proc_address;
    st.reg.context = &st;

    st.buft.iface.get_name = fake_uma_buft_name;
    st.buft.iface.alloc_buffer = fake_uma_buft_alloc;
    st.buft.iface.get_alignment = fake_uma_buft_alignment;
    st.buft.iface.is_host = fake_uma_buft_is_host;
    st.buft.device = &st.device;
    st.buft.context = &st;

    st.device.reg = &st.reg;
    st.device.context = &st;
    st.device.iface.get_name = fake_uma_dev_name;
    st.device.iface.get_description = fake_uma_dev_desc;
    st.device.iface.get_memory = fake_uma_dev_mem;
    st.device.iface.get_type = fake_uma_dev_type;
    st.device.iface.get_props = fake_uma_dev_props;
    st.device.iface.init_backend = fake_uma_dev_init;
    st.device.iface.get_buffer_type = fake_uma_dev_buft;
    st.device.iface.buffer_from_host_ptr = allow_host_ptr ? fake_uma_import_no_res : nullptr;
    st.device.iface.supports_op = fake_uma_dev_supports_op;
    st.device.iface.supports_buft = fake_uma_dev_supports_buft;
}

double multiply(ggml_type weight_type, const float * weights, int rows, int columns, const float * x,
        std::vector<float> & out, bool quantize_activations = false) {
    std::vector<float> quantized_x;
    if (quantize_activations && ggml_is_quantized(weight_type)) {
        std::vector<unsigned char> packed(ggml_row_size(GGML_TYPE_Q8_0, columns));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, x, packed.data(), 0, 1, columns, nullptr);
        quantized_x.resize(columns);
        dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(packed.data()), quantized_x.data(), columns);
        x = quantized_x.data();
    }
    out.assign(size_t(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        double sum = 0;
        for (int c = 0; c < columns; ++c) { sum += double(weights[size_t(r) * columns + c]) * x[c]; }
        out[size_t(r)] = float(sum);
    }
    return 0;
}

// A pass's rows by hand, SwiGLU experts of these matrices.
std::vector<float> swiglu_rows(const std::vector<std::vector<float>> & up, const std::vector<std::vector<float>> & gate,
        const std::vector<std::vector<float>> & down, const std::vector<float> & input, const std::vector<int32_t> & routes,
        const std::vector<float> & route_weights, bool quantize_activations = false, ggml_type down_type = GGML_TYPE_Q8_0) {
    std::vector<float> rows(size_t(tokens) * latent, 0.0f), u, g, d, h(hidden);
    for (int token = 0; token < tokens; ++token) {
        const float * x = input.data() + size_t(token) * latent;
        for (int slot = 0; slot < nslots; ++slot) {
            const size_t route = size_t(token) * nslots + slot;
            if (routes[route] < 0) { continue; }
            multiply(GGML_TYPE_Q8_0, up[routes[route]].data(), hidden, latent, x, u, quantize_activations);
            multiply(GGML_TYPE_Q8_0, gate[routes[route]].data(), hidden, latent, x, g, quantize_activations);
            for (int i = 0; i < hidden; ++i) { h[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i]; }
            multiply(down_type, down[routes[route]].data(), latent, hidden, h.data(), d, quantize_activations);
            for (int i = 0; i < latent; ++i) { rows[size_t(token) * latent + i] += d[i] * route_weights[route]; }
        }
    }
    return rows;
}

void compare_outputs(const std::vector<float> & output, const std::vector<float> & wanted,
        const std::vector<float> & wanted_q8, const char * what) {
    const auto relative_to = [&](const std::vector<float> & reference) {
        double difference = 0, norm = 0;
        for (size_t i = 0; i < reference.size(); ++i) {
            const double delta = double(output[i]) - reference[i];
            difference += delta * delta;
            norm += double(reference[i]) * reference[i];
        }
        return std::sqrt(difference / norm);
    };
    const double floating = relative_to(wanted), quantized = relative_to(wanted_q8);
    std::printf("%s: relative L2 floating %.3g, Q8 activations %.3g\n", what, floating, quantized);
    if (!(std::min(floating, quantized) < 5e-3)) { fail("the lane's rows differ from the chain by hand"); }
}

// Exercises graph-lane enhancements on any platform (including Linux CPU) via synthetic UMA iGPU backends:
// 1. Host-accessible UMA buffer fallback when buffer_from_host_ptr is unavailable.
// 2. Async double-buffering (ping-pong slots) + relaxed row_limit over 16 experts (> tokens routes).
// 3. Bounded SSD read ring (depth 4) credit release order & deadlock freedom, mixed RAM+SSD, and mid-pipeline failure.
// 4. GPU-side get_rows (partial + full-pass zero-gather fast path), small-pass fallback, GPU post_norm, and
//    untouched-token sentinel preservation.
// 5. Multi-row decode 3-parameter cost fit (separating per-expert cost from marginal multi-row cost).
void run_synthetic_uma_tests(const ssd::gpu::provider_v1 * provider) {
    if (!provider) { return; }
    constexpr int big_experts = 16;
    const size_t up_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
    const size_t down_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
    const size_t expert_bytes = 2 * up_bytes + down_bytes;
    memory weights(big_experts * expert_bytes);
    std::vector<std::vector<float>> up(big_experts), gate(big_experts), down(big_experts);
    for (int e = 0; e < big_experts; ++e) {
        up[e] = normal(size_t(latent) * hidden, 500 + e);
        gate[e] = normal(size_t(latent) * hidden, 600 + e);
        down[e] = normal(size_t(latent) * hidden, 700 + e);
        char * base = weights.at(size_t(e) * expert_bytes);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, up[e].data(), base, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, gate[e].data(), base + up_bytes, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, down[e].data(), base + 2 * up_bytes, 0, latent, hidden, nullptr);
        const auto decoded = [&](const char * q, std::vector<float> & out, int rows, int columns) {
            for (int row = 0; row < rows; ++row) {
                dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(q + size_t(row) * ggml_row_size(GGML_TYPE_Q8_0, columns)),
                    out.data() + size_t(row) * columns, columns);
            }
        };
        decoded(base, up[e], hidden, latent);
        decoded(base + up_bytes, gate[e], hidden, latent);
        decoded(base + 2 * up_bytes, down[e], latent, hidden);
    }
    const auto input = normal(size_t(tokens) * latent, 19);
    const auto norm_weights = normal(latent, 23);
    const float norm_eps = 1e-5f;

    // 4 routes per token across 16 experts = 384 routes (> 96 tokens), exercising relaxed row_limit & ping-pong.
    constexpr int big_slots = 4;
    std::vector<int32_t> routes(size_t(tokens) * big_slots);
    std::vector<float> rweights(routes.size());
    {
        std::mt19937 engine(29);
        for (size_t i = 0; i < routes.size(); ++i) {
            const unsigned d = engine();
            routes[i] = int32_t(d % big_experts);
            rweights[i] = 0.1f + float(d % 90) / 100.0f;
        }
    }
    const auto ref_pass = [&](const std::vector<int32_t> & rt, const std::vector<float> & rw, int ns,
            bool use_norm, bool quantize_act) {
        std::vector<float> rows(size_t(tokens) * latent, 0.0f), u, g, d, h(hidden);
        for (int token = 0; token < tokens; ++token) {
            const float * x = input.data() + size_t(token) * latent;
            for (int slot = 0; slot < ns; ++slot) {
                const size_t route = size_t(token) * size_t(ns) + size_t(slot);
                if (rt[route] < 0) { continue; }
                const int e = rt[route];
                multiply(GGML_TYPE_Q8_0, up[size_t(e)].data(), hidden, latent, x, u, quantize_act);
                multiply(GGML_TYPE_Q8_0, gate[size_t(e)].data(), hidden, latent, x, g, quantize_act);
                for (int i = 0; i < hidden; ++i) { h[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i]; }
                multiply(GGML_TYPE_Q8_0, down[size_t(e)].data(), latent, hidden, h.data(), d, quantize_act);
                if (use_norm) {
                    double sum = 0.0;
                    for (int i = 0; i < latent; ++i) { d[i] *= norm_weights[size_t(i)]; sum += double(d[i]) * d[i]; }
                    const float scale = 1.0f / std::sqrt(float(sum / latent) + norm_eps);
                    for (int i = 0; i < latent; ++i) { d[i] *= scale; }
                }
                for (int i = 0; i < latent; ++i) { rows[size_t(token) * latent + i] += d[i] * rw[route]; }
            }
        }
        return rows;
    };

    // 1. Host-accessible UMA fallback (buffer_from_host_ptr == nullptr) + async ping-pong + bounded SSD ring.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0) { fail("graph lane must accept host-accessible UMA device without buffer_from_host_ptr"); }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }

        const declared_layout lay(latent, hidden, big_experts, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(big_experts);
        std::vector<int> sl(big_experts, 0);
        if (provider->prefill->prepare(lane, reqs.data(), big_experts, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->elastic->reserve_accumulate(lane, tokens, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->transient_available(lane)) { fail("UMA fallback reserve_accumulate did not ready pass"); }
        if (dev.buft_allocs < 3) { fail("expected ping-pong slots + shared buffer allocated via host-accessible buft"); }

        const auto exp_f32 = ref_pass(routes, rweights, big_slots, false, false);
        const auto exp_q8  = ref_pass(routes, rweights, big_slots, false, true);
        const auto exp_norm_f32 = ref_pass(routes, rweights, big_slots, true, false);
        const auto exp_norm_q8  = ref_pass(routes, rweights, big_slots, true, true);

        auto run_big = [&](const std::vector<int32_t> & rt, const std::vector<float> & rw, int ns,
                const std::vector<ssd_vram_prefill_transient> & tr, const ssd_vram_prefill_launch & opt,
                std::vector<float> & out, ssd_vram_prefill_stats & st, float init_val = 0.0f) {
            out.assign(size_t(tokens) * latent, init_val);
            if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(),
                    ns, tokens, tr.data(), int(tr.size()), &opt, error, sizeof(error))) { fail(error); }
            return provider->prefill->finish(lane, out.data(), latent, &st, error, sizeof(error));
        };

        // 1a. 16-expert RAM pass (exercises async ping-pong + get_rows + tiled accumulation).
        std::vector<ssd_vram_prefill_transient> tr_ram(big_experts);
        for (int e = 0; e < big_experts; ++e) {
            const char * base = weights.at(size_t(e) * expert_bytes);
            tr_ram[size_t(e)] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, { base, base + up_bytes, base + 2 * up_bytes }, nullptr, nullptr };
        }
        ssd_vram_prefill_launch opt = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
        std::vector<float> out;
        ssd_vram_prefill_stats st = {};
        if (run_big(routes, rweights, big_slots, tr_ram, opt, out, st)) { fail(error); }
        compare_outputs(out, exp_f32, exp_q8, "uma-fallback 16-expert async ping-pong");
        if (st.ssd_transient_experts != big_experts) { fail("uma-fallback missed experts"); }

        // 1b. Bounded SSD ring (depth 4) across 16 experts: verifies no deadlock and strict FIFO credit release.
        bounded_ring_state ring(big_experts, 4);
        std::vector<ssd_vram_prefill_transient> tr_ssd(big_experts);
        for (int e = 0; e < big_experts; ++e) {
            const char * base = weights.at(size_t(e) * expert_bytes);
            tr_ssd[size_t(e)] = { e, SSD_VRAM_PREFILL_TRANSIENT_SSD, { base, base + up_bytes, base + 2 * up_bytes },
                bounded_ring_state::call, &ring };
        }
        if (run_big(routes, rweights, big_slots, tr_ssd, opt, out, st)) { fail(error); }
        compare_outputs(out, exp_f32, exp_q8, "uma-fallback bounded-ring-4 16-expert");
        if (ring.released != big_experts || ring.active != 0 || ring.max_active > 4) {
            fail("bounded ring credits violated depth or release count");
        }
        for (int e = 0; e < big_experts; ++e) {
            if (ring.release_order[size_t(e)] != e) { fail("bounded ring credits released out of order"); }
        }

        // 1c. Mixed RAM + delayed SSD ring in one pass: even with expert 0 as an unready SSD read, ready RAM
        //     experts run immediately without blocking on SSD, and SSD credits still drain in strict FIFO order.
        const int launches_before_mix = dev.graph_launches;
        bounded_ring_state mix_ring(big_experts, 3, -1, launches_before_mix + 1, &dev.graph_launches);
        std::vector<ssd_vram_prefill_transient> tr_mix(big_experts);
        for (int e = 0; e < big_experts; ++e) {
            const char * base = weights.at(size_t(e) * expert_bytes);
            const bool is_ssd = (e % 2) == 0;
            tr_mix[size_t(e)] = { e, is_ssd ? SSD_VRAM_PREFILL_TRANSIENT_SSD : SSD_VRAM_PREFILL_TRANSIENT_RAM,
                { base, base + up_bytes, base + 2 * up_bytes },
                is_ssd ? bounded_ring_state::call : nullptr, is_ssd ? &mix_ring : nullptr };
        }
        if (run_big(routes, rweights, big_slots, tr_mix, opt, out, st)) { fail(error); }
        compare_outputs(out, exp_f32, exp_q8, "uma-fallback mixed RAM+SSD ready-first");
        if (mix_ring.released != big_experts / 2 || mix_ring.active != 0) {
            fail("mixed RAM+SSD ring credits mismatch");
        }
        for (size_t i = 0; i < mix_ring.release_order.size(); ++i) {
            if (mix_ring.release_order[i] != int32_t(i * 2)) {
                fail("mixed RAM+SSD released SSD credits out of FIFO order");
            }
        }
        if (mix_ring.blocking_waits > 0) {
            fail("ready-first scheduling should have overlapped RAM work while SSD polled ready");
        }

        // 1d. Mid-pipeline read failure (expert 10 of 16 fails after earlier batches already ran & overlapped).
        bounded_ring_state fail_ring(big_experts, 4, /*fail_req=*/10);
        for (int e = 0; e < big_experts; ++e) { tr_ssd[size_t(e)].stage_context = &fail_ring; }
        if (!run_big(routes, rweights, big_slots, tr_ssd, opt, out, st)) {
            fail("mid-pipeline failed read must fail the pass");
        }
        if (fail_ring.released != big_experts - 1 || fail_ring.active != 0) {
            fail("mid-pipeline failed read leaked a ring credit");
        }

        // 1e. GPU post_norm parity over 16 experts + untouched-token sentinel preservation (odd tokens unrouted).
        {
            std::vector<int32_t> even_routes(size_t(tokens) * big_slots, -1);
            for (int t = 0; t < tokens; t += 2) {
                for (int s = 0; s < big_slots; ++s) {
                    even_routes[size_t(t) * big_slots + s] = routes[size_t(t) * big_slots + s];
                }
            }
            const float sentinel = 13.75f;
            ssd_vram_prefill_launch opt_norm = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, norm_weights.data(), norm_eps, 1 };
            if (run_big(even_routes, rweights, big_slots, tr_ram, opt_norm, out, st, sentinel)) { fail(error); }
            auto even_f32 = ref_pass(even_routes, rweights, big_slots, true, false);
            auto even_q8  = ref_pass(even_routes, rweights, big_slots, true, true);
            for (int t = 0; t < tokens; ++t) {
                if (t % 2 == 1) {
                    for (int c = 0; c < latent; ++c) {
                        if (out[size_t(t) * latent + c] != sentinel) { fail("untouched token overwritten in finish"); }
                    }
                    for (int c = 0; c < latent; ++c) { even_f32[size_t(t) * latent + c] = sentinel; even_q8[size_t(t) * latent + c] = sentinel; }
                } else {
                    for (int c = 0; c < latent; ++c) { even_f32[size_t(t) * latent + c] += sentinel; even_q8[size_t(t) * latent + c] += sentinel; }
                }
            }
            compare_outputs(out, even_f32, even_q8, "uma-fallback 16-expert GPU post_norm + sentinel");
        }

        // 1f. Full-pass zero-gather fast path (expert 0 gets every token; expert 1 gets every token -> 2*tokens routes)
        //     and small-pass direct-copy fallback (total_routes <= tokens).
        {
            std::vector<int32_t> full_rt(size_t(tokens) * 2);
            std::vector<float> full_rw(size_t(tokens) * 2, 0.5f);
            for (int t = 0; t < tokens; ++t) { full_rt[size_t(t) * 2] = 0; full_rt[size_t(t) * 2 + 1] = 1; }
            std::vector<ssd_vram_prefill_transient> tr2(tr_ram.begin(), tr_ram.begin() + 2);
            if (run_big(full_rt, full_rw, 2, tr2, opt, out, st)) { fail(error); }
            compare_outputs(out, ref_pass(full_rt, full_rw, 2, false, false), ref_pass(full_rt, full_rw, 2, false, true),
                "uma-fallback full-tokens zero-gather");

            std::vector<int32_t> tiny_rt(size_t(tokens), -1);
            std::vector<float> tiny_rw(size_t(tokens), 0.75f);
            for (int t = 0; t < 8; ++t) { tiny_rt[size_t(t)] = t % 2; }
            if (run_big(tiny_rt, tiny_rw, 1, tr2, opt, out, st)) { fail(error); }
            compare_outputs(out, ref_pass(tiny_rt, tiny_rw, 1, false, false), ref_pass(tiny_rt, tiny_rw, 1, false, true),
                "uma-fallback small-pass direct-copy");
        }

        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
        provider->api->destroy(lane);
        std::printf("UMA_FALLBACK_PIPELINE_PASS buft_allocs=%d launches=%d\n", dev.buft_allocs, dev.graph_launches);
    }

    // 2. Decode 3-parameter multi-row cost fit (separates per-expert cost from marginal multi-row cost).
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/true, /*extra_row_delay_us=*/400);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0) { fail("synthetic zero-residency UMA device rejected"); }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }
        const declared_layout lay(latent, hidden, 4, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
        if (provider->host->register_host(lane, weights.data, 4 * expert_bytes, error, sizeof(error))) { fail(error); }

        std::vector<ssd_vram_request> reqs(4);
        std::vector<int> sl(4, -1);
        const ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
        std::vector<float> contrib(size_t(16) * latent, 0.0f);

        // Warm shapes (1-row and 4-row), then gather samples across varying counts (1..4) and row counts (1 vs 4).
        for (int iter = 0; iter < 5; ++iter) {
            for (int cnt : { 1, 2, 4 }) {
                if (provider->format->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
                if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
                std::vector<ssd_vram_host_job> jobs;
                for (int e = 0; e < cnt; ++e) {
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    jobs.push_back({ e, 1.0f, { base, base + up_bytes, base + 2 * up_bytes } });
                }
                int acc = 0;
                if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) { fail("1-row synthetic decode launch failed"); }
                if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
            }
            const std::vector<int32_t> m_req = { 0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3 };
            const std::vector<int32_t> m_row = { 0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3 };
            const std::vector<float>   m_w(16, 0.25f);
            for (int cnt : { 1, 2, 4 }) {
                if (provider->format->prepare_rows(lane, reqs.data(), 4, 4, sl.data(), error, sizeof(error))) { fail(error); }
                if (provider->format->launch_rows(lane, input.data(), size_t(latent) * sizeof(float),
                        m_req.data(), m_row.data(), m_w.data(), int(m_req.size()), &act, error, sizeof(error))) { fail(error); }
                std::vector<ssd_vram_host_job> jobs;
                for (int e = 0; e < cnt; ++e) {
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    jobs.push_back({ e, 1.0f, { base, base + up_bytes, base + 2 * up_bytes } });
                }
                int acc = 0;
                if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) { fail("4-row synthetic decode launch failed"); }
                if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
            }
        }
        // Query costs2 inside a live 1-row layer vs a live 4-row layer.
        if (provider->format->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
        ssd_vram_host_costs c1 = {};
        provider->host->costs2(lane, &c1);
        if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }

        const std::vector<int32_t> m_req = { 0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3 };
        const std::vector<int32_t> m_row = { 0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3 };
        const std::vector<float>   m_w(16, 0.25f);
        if (provider->format->prepare_rows(lane, reqs.data(), 4, 4, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->format->launch_rows(lane, input.data(), size_t(latent) * sizeof(float),
                m_req.data(), m_row.data(), m_w.data(), int(m_req.size()), &act, error, sizeof(error))) { fail(error); }
        ssd_vram_host_costs c4 = {};
        provider->host->costs2(lane, &c4);
        if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }

        std::printf("DECODE_COST_FIT_PASS 1row=(call=%.1f,expert=%.1f) 4row=(call=%.1f,expert=%.1f)\n",
            c1.host_call_us, c1.host_expert_us, c4.host_call_us, c4.host_expert_us);
        if (!(c1.host_expert_us > 0.0) || !(c4.host_expert_us > c1.host_expert_us + 200.0)) {
            fail("multi-row decode cost fit must distinguish 4-row cost from 1-row cost");
        }
        // Verify decode_costs_measured: linear per-expert delay with near-zero fixed overhead must never
        // inject the unmeasured 200.0 us fallback prior once fit_decode_costs() has run.
        if (c1.host_call_us == 200.0) {
            fail("measured decode host_call_us fell back to unmeasured 200.0 us prior");
        }
        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
        provider->api->destroy(lane);
    }

    // 2b. Decode 1-row shared-input + cached imported_range lookup + NNLS-clamped call_us==0 check:
    //     exercises 8 experts (mixed in-place + copied, weights == 1.0f and != 1.0f) with a superlinear
    //     per-expert delay so fit_decode_costs deterministically clamps decode_call_us == 0.0, verifying
    //     both output accuracy and that host_costs2() reports 0.0 rather than injecting phantom +200.0 us.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/true, /*extra_row_delay_us=*/800);
        dev.quad_row_delay = true;
        ggml_backend_t b = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(b);
        ggml_backend_free(b);
        if (ord < 0) { fail("fake UMA device_ordinal failed for 1-row decode test"); }

        ssd::runtime_services svc;
        svc.gpu = provider;
        svc.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &svc, error, sizeof(error));
        if (!lane) { fail(error); }
        const declared_layout lay(latent, hidden, 8, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }

        // Before measurement, host_costs2 must report the 200.0 us unmeasured prior.
        ssd_vram_host_costs c_pre = {};
        provider->host->costs2(lane, &c_pre);
        if (c_pre.host_call_us != 200.0) { fail("unmeasured decode lane must report 200.0 us call prior"); }

        // Register only the first 4 experts' weights so experts 0..3 run in-place and 4..7 are copied.
        if (provider->host->register_host(lane, weights.data, 4 * expert_bytes, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(8);
        for (int e = 0; e < 8; ++e) { reqs[size_t(e)].expert = e; }
        std::vector<int> sl(8, -1);
        const ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
        std::vector<float> contrib(8 * size_t(latent), 0.0f);

        // Warm 1-row shape, then measure count=1 and count=4 batches (purely proportional 600 us/expert -> call_us clamps to 0).
        for (int iter = 0; iter < 4; ++iter) {
            for (int cnt : { 1, 4 }) {
                if (provider->format->prepare(lane, reqs.data(), 8, sl.data(), error, sizeof(error))) { fail(error); }
                if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
                std::vector<ssd_vram_host_job> jobs;
                for (int e = 0; e < cnt; ++e) {
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    jobs.push_back({ e, e == 0 ? 1.0f : 0.25f * float(e), { base, base + up_bytes, base + 2 * up_bytes } });
                }
                int acc = 0;
                if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
                    fail("1-row zero-intercept decode launch failed");
                }
                if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
            }
        }
        ssd_vram_host_costs c_post = {};
        provider->host->costs2(lane, &c_post);
        std::printf("DECODE_ZERO_CALL_PASS pre_call=%.1f post_call=%.1f post_expert=%.1f\n",
            c_pre.host_call_us, c_post.host_call_us, c_post.host_expert_us);
        if (c_post.host_call_us != 0.0 || !(c_post.host_expert_us > 100.0)) {
            fail("measured decode_call_us == 0.0 must be preserved without injecting phantom 200.0 us prior");
        }
        dev.extra_row_delay_us = 0;
        dev.quad_row_delay = false;

        // Verify all 8 mixed (4 in-place + 4 copied) experts share the single 1-row input accurately.
        if (provider->format->prepare(lane, reqs.data(), 8, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_host_job> all_jobs;
        std::vector<float> job_w(8);
        for (int e = 0; e < 8; ++e) {
            job_w[size_t(e)] = (e == 0) ? 1.0f : 0.1f * float(e + 1);
            const char * base = weights.at(size_t(e) * expert_bytes);
            all_jobs.push_back({ e, job_w[size_t(e)], { base, base + up_bytes, base + 2 * up_bytes } });
        }
        int acc = 0;
        if (provider->host->launch(lane, all_jobs.data(), 8, &acc, error, sizeof(error)) || !acc) {
            fail("8-expert mixed 1-row decode launch failed");
        }
        contrib.assign(8 * size_t(latent), -99.0f);
        if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
        std::vector<float> ref_f32, ref_q8;
        for (int e = 0; e < 8; ++e) {
            auto run_ref = [&](bool quantize_act) {
                std::vector<float> u, g, d, h(hidden), out(size_t(latent), 0.0f);
                multiply(GGML_TYPE_Q8_0, up[size_t(e)].data(), hidden, latent, input.data(), u, quantize_act);
                multiply(GGML_TYPE_Q8_0, gate[size_t(e)].data(), hidden, latent, input.data(), g, quantize_act);
                for (int i = 0; i < hidden; ++i) { h[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i]; }
                multiply(GGML_TYPE_Q8_0, down[size_t(e)].data(), latent, hidden, h.data(), d, quantize_act);
                for (int i = 0; i < latent; ++i) { out[size_t(i)] = d[size_t(i)] * job_w[size_t(e)]; }
                return out;
            };
            const auto rf = run_ref(false);
            const auto rq = run_ref(true);
            ref_f32.insert(ref_f32.end(), rf.begin(), rf.end());
            ref_q8.insert(ref_q8.end(), rq.begin(), rq.end());
        }
        compare_outputs(contrib, ref_f32, ref_q8, "synthetic 1-row shared-input mixed-inplace");
        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
        provider->api->destroy(lane);
    }

    // 3. Parallel accumulation, input copy, and output finish parity (>512 Ki floats, >=5 128-token chunks):
    //    verifies single-expert (count==1), multi-expert (count==8), chunk-boundary untouched-token sentinels,
    //    strided input copy, CPU post_norm, GPU post_norm, and bit-exact determinism across runs.
    {
        constexpr int p_latent = 1024, p_hidden = 64, p_experts = 8, p_tokens = 640, p_slots = 4;
        const size_t p_up_bytes = ggml_row_size(GGML_TYPE_Q8_0, p_latent) * p_hidden;
        const size_t p_down_bytes = ggml_row_size(GGML_TYPE_Q8_0, p_hidden) * p_latent;
        const size_t p_expert_bytes = 2 * p_up_bytes + p_down_bytes;
        memory p_weights(p_experts * p_expert_bytes);
        std::vector<std::vector<float>> p_up(p_experts), p_gate(p_experts), p_down(p_experts);
        for (int e = 0; e < p_experts; ++e) {
            p_up[e] = normal(size_t(p_latent) * p_hidden, 800 + e);
            p_gate[e] = normal(size_t(p_latent) * p_hidden, 900 + e);
            p_down[e] = normal(size_t(p_latent) * p_hidden, 1000 + e);
            char * base = p_weights.at(size_t(e) * p_expert_bytes);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, p_up[e].data(), base, 0, p_hidden, p_latent, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, p_gate[e].data(), base + p_up_bytes, 0, p_hidden, p_latent, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, p_down[e].data(), base + 2 * p_up_bytes, 0, p_latent, p_hidden, nullptr);
            const auto decoded = [&](const char * q, std::vector<float> & out, int rows, int columns) {
                for (int row = 0; row < rows; ++row) {
                    dequantize_row_q8_0(
                        reinterpret_cast<const block_q8_0 *>(q + size_t(row) * ggml_row_size(GGML_TYPE_Q8_0, columns)),
                        out.data() + size_t(row) * columns, columns);
                }
            };
            decoded(base, p_up[e], p_hidden, p_latent);
            decoded(base + p_up_bytes, p_gate[e], p_hidden, p_latent);
            decoded(base + 2 * p_up_bytes, p_down[e], p_latent, p_hidden);
        }
        // Strided input buffer (stride > latent) to test parallel strided input copy as well as contiguous copy.
        constexpr size_t p_in_stride_floats = p_latent + 32;
        const auto p_input_dense = normal(size_t(p_tokens) * p_latent, 37);
        std::vector<float> p_input_strided(size_t(p_tokens) * p_in_stride_floats, 0.0f);
        for (int t = 0; t < p_tokens; ++t) {
            std::memcpy(p_input_strided.data() + size_t(t) * p_in_stride_floats,
                p_input_dense.data() + size_t(t) * p_latent, size_t(p_latent) * sizeof(float));
        }
        const auto p_norm = normal(p_latent, 41);
        const float p_eps = 1e-5f;

        // Multi-expert routes with untouched chunk-boundary tokens (127, 128, 255, 256, 383, 384, 511, 512)
        // and sparse odd tokens in chunk 2 [256, 384), plus duplicate routes on the same token.
        std::vector<int32_t> p_rt(size_t(p_tokens) * p_slots, -1);
        std::vector<float> p_rw(p_rt.size(), 0.0f);
        std::vector<uint8_t> p_untouched(size_t(p_tokens), 0);
        for (int b : { 127, 128, 255, 256, 383, 384, 511, 512 }) { p_untouched[size_t(b)] = 1; }
        for (int t = 256; t < 384; ++t) { if (t % 2 == 1) { p_untouched[size_t(t)] = 1; } }
        {
            std::mt19937 engine(43);
            for (int t = 0; t < p_tokens; ++t) {
                if (p_untouched[size_t(t)]) { continue; }
                for (int s = 0; s < p_slots; ++s) {
                    const unsigned d = engine();
                    // Skew chunk 0/1 toward low experts and chunk 3/4 toward high experts.
                    const int e = (t < 256) ? int(d % 5) : int(d % p_experts);
                    p_rt[size_t(t) * p_slots + s] = e;
                    p_rw[size_t(t) * p_slots + s] = 0.05f + float(d % 95) / 100.0f;
                }
            }
        }
        const auto p_ref = [&](const std::vector<int32_t> & rt, const std::vector<float> & rw, int ns,
                bool use_norm, bool quantize_act) {
            std::vector<float> rows(size_t(p_tokens) * p_latent, 0.0f), u, g, d, h(p_hidden);
            for (int t = 0; t < p_tokens; ++t) {
                const float * x = p_input_dense.data() + size_t(t) * p_latent;
                for (int s = 0; s < ns; ++s) {
                    const size_t idx = size_t(t) * size_t(ns) + size_t(s);
                    if (rt[idx] < 0) { continue; }
                    const int e = rt[idx];
                    multiply(GGML_TYPE_Q8_0, p_up[size_t(e)].data(), p_hidden, p_latent, x, u, quantize_act);
                    multiply(GGML_TYPE_Q8_0, p_gate[size_t(e)].data(), p_hidden, p_latent, x, g, quantize_act);
                    for (int i = 0; i < p_hidden; ++i) { h[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i]; }
                    multiply(GGML_TYPE_Q8_0, p_down[size_t(e)].data(), p_latent, p_hidden, h.data(), d, quantize_act);
                    if (use_norm) {
                        double sum = 0.0;
                        for (int i = 0; i < p_latent; ++i) { d[i] *= p_norm[size_t(i)]; sum += double(d[i]) * d[i]; }
                        const float scale = 1.0f / std::sqrt(float(sum / p_latent) + p_eps);
                        for (int i = 0; i < p_latent; ++i) { d[i] *= scale; }
                    }
                    for (int i = 0; i < p_latent; ++i) { rows[size_t(t) * p_latent + i] += d[i] * rw[idx]; }
                }
            }
            return rows;
        };

        // Run both GPU-post_norm (disable_post_norm=false) and CPU-post_norm (disable_post_norm=true) modes.
        for (bool cpu_post_norm : { false, true }) {
            fake_uma_device dev;
            init_fake_uma_device(dev, /*allow_no_res=*/true);
            dev.disable_post_norm = cpu_post_norm;
            ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
            const int ord = provider->device_ordinal(probe);
            ggml_backend_free(probe);
            if (ord < 0) { fail("parallel parity fake UMA device rejected"); }

            ssd::runtime_services services;
            services.gpu = provider;
            services.gpu_device = ord;
            char error[512] = {};
            void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
            if (!lane) { fail(error); }
            const declared_layout lay(p_latent, p_hidden, p_experts,
                { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
            if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
            std::vector<ssd_vram_request> reqs(p_experts);
            std::vector<int> sl(p_experts, -1);
            if (provider->prefill->prepare(lane, reqs.data(), p_experts, sl.data(), error, sizeof(error))) { fail(error); }
            if (provider->elastic->reserve_accumulate(lane, p_tokens, error, sizeof(error))) { fail(error); }
            if (!provider->prefill->transient_available(lane)) { fail("parallel parity pass not ready"); }

            std::vector<ssd_vram_prefill_transient> tr_all(p_experts);
            for (int e = 0; e < p_experts; ++e) {
                const char * base = p_weights.at(size_t(e) * p_expert_bytes);
                tr_all[size_t(e)] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM,
                    { base, base + p_up_bytes, base + 2 * p_up_bytes }, nullptr, nullptr };
            }

            // 3a. Single-expert (count==1) parallel path (640 * 1024 = 655,360 >= 512 Ki floats).
            if (!cpu_post_norm) {
                std::vector<int32_t> rt1(size_t(p_tokens), 0);
                std::vector<float> rw1(size_t(p_tokens), 0.0f);
                for (int t = 0; t < p_tokens; ++t) { rw1[size_t(t)] = 0.25f + float(t % 50) / 100.0f; }
                ssd_vram_prefill_launch opt1 = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
                std::vector<float> out1(size_t(p_tokens) * p_latent, 0.0f);
                std::vector<float> out2(size_t(p_tokens) * p_latent, 0.0f);
                ssd_vram_prefill_stats st1 = {};
                if (provider->prefill->launch(lane, p_input_dense.data(), size_t(p_latent) * sizeof(float),
                        rt1.data(), rw1.data(), 1, p_tokens, tr_all.data(), 1, &opt1, error, sizeof(error))) { fail(error); }
                if (provider->prefill->finish(lane, out1.data(), p_latent, &st1, error, sizeof(error))) { fail(error); }
                if (provider->prefill->launch(lane, p_input_dense.data(), size_t(p_latent) * sizeof(float),
                        rt1.data(), rw1.data(), 1, p_tokens, tr_all.data(), 1, &opt1, error, sizeof(error))) { fail(error); }
                if (provider->prefill->finish(lane, out2.data(), p_latent, &st1, error, sizeof(error))) { fail(error); }
                if (out1 != out2) { fail("parallel count==1 accumulation is not bit-exact across runs"); }
                compare_outputs(out1, p_ref(rt1, rw1, 1, false, false), p_ref(rt1, rw1, 1, false, true),
                    "parallel count==1 640-tok");
            }

            // 3b/3c. Multi-expert (count==8) parallel path with chunk-boundary sentinels, strided input, and post_norm.
            const float sentinel = -99.25f;
            const bool use_norm = cpu_post_norm;
            ssd_vram_prefill_launch opt_m = {
                { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f },
                use_norm ? p_norm.data() : nullptr,
                use_norm ? p_eps : 0.0f,
                1,
            };
            const void * in_ptr = cpu_post_norm ? p_input_strided.data() : p_input_dense.data();
            const size_t in_stride = (cpu_post_norm ? p_in_stride_floats : size_t(p_latent)) * sizeof(float);
            std::vector<float> out_a(size_t(p_tokens) * p_latent, sentinel);
            std::vector<float> out_b(size_t(p_tokens) * p_latent, sentinel);
            ssd_vram_prefill_stats stm = {};
            if (provider->prefill->launch(lane, in_ptr, in_stride, p_rt.data(), p_rw.data(), p_slots, p_tokens,
                    tr_all.data(), p_experts, &opt_m, error, sizeof(error))) { fail(error); }
            if (provider->prefill->finish(lane, out_a.data(), p_latent, &stm, error, sizeof(error))) { fail(error); }
            if (provider->prefill->launch(lane, in_ptr, in_stride, p_rt.data(), p_rw.data(), p_slots, p_tokens,
                    tr_all.data(), p_experts, &opt_m, error, sizeof(error))) { fail(error); }
            if (provider->prefill->finish(lane, out_b.data(), p_latent, &stm, error, sizeof(error))) { fail(error); }
            if (out_a != out_b) { fail("parallel multi-expert accumulation is not bit-exact across runs"); }

            auto ref_f32 = p_ref(p_rt, p_rw, p_slots, use_norm, false);
            auto ref_q8  = p_ref(p_rt, p_rw, p_slots, use_norm, true);
            for (int t = 0; t < p_tokens; ++t) {
                const size_t off = size_t(t) * p_latent;
                if (p_untouched[size_t(t)]) {
                    for (int c = 0; c < p_latent; ++c) {
                        if (out_a[off + c] != sentinel) { fail("parallel finish overwrote untouched boundary token"); }
                        ref_f32[off + c] = sentinel;
                        ref_q8[off + c] = sentinel;
                    }
                } else {
                    for (int c = 0; c < p_latent; ++c) {
                        ref_f32[off + c] += sentinel;
                        ref_q8[off + c] += sentinel;
                    }
                }
            }
            compare_outputs(out_a, ref_f32, ref_q8,
                cpu_post_norm ? "parallel 8-expert 640-tok CPU post_norm strided" : "parallel 8-expert 640-tok no-norm");
            if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
            provider->api->destroy(lane);
        }
        // 3d. Prime latent (523 = 32*16 + 11 scalar tail) with F32 weights and k=1..8 experts per token
        //     across 640 tokens (>2 Mi floats), exercising 1/2/3/4-way and chained (4+1..4+4) fused kernels
        //     for both Init=true and Init=false against an exact single-threaded reference.
        {
            constexpr int f_latent = 523, f_hidden = 16, f_experts = 8, f_tokens = 640, f_slots = 8;
            const size_t f_up_bytes = size_t(f_latent) * f_hidden * sizeof(float);
            const size_t f_down_bytes = size_t(f_hidden) * f_latent * sizeof(float);
            const size_t f_expert_bytes = 2 * f_up_bytes + f_down_bytes;
            memory f_weights(f_experts * f_expert_bytes);
            for (int e = 0; e < f_experts; ++e) {
                const auto u = normal(size_t(f_latent) * f_hidden, 1100 + e);
                const auto g = normal(size_t(f_latent) * f_hidden, 1200 + e);
                const auto d = normal(size_t(f_latent) * f_hidden, 1300 + e);
                char * base = f_weights.at(size_t(e) * f_expert_bytes);
                std::memcpy(base, u.data(), f_up_bytes);
                std::memcpy(base + f_up_bytes, g.data(), f_up_bytes);
                std::memcpy(base + 2 * f_up_bytes, d.data(), f_down_bytes);
            }
            const auto f_input = normal(size_t(f_tokens) * f_latent, 59);
            // Token t % 9 selects k = t % 9 experts (0 = untouched, 1..8 = every arity 1..8).
            std::vector<int32_t> f_rt(size_t(f_tokens) * f_slots, -1);
            std::vector<float> f_rw(f_rt.size(), 0.0f);
            {
                std::mt19937 engine(61);
                for (int t = 0; t < f_tokens; ++t) {
                    const int k = t % 9;
                    for (int s = 0; s < k; ++s) {
                        f_rt[size_t(t) * f_slots + s] = s;
                        f_rw[size_t(t) * f_slots + s] = 0.1f + float(engine() % 90) / 100.0f;
                    }
                }
            }

            fake_uma_device dev;
            init_fake_uma_device(dev, /*allow_no_res=*/true);
            ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
            const int ord = provider->device_ordinal(probe);
            ggml_backend_free(probe);
            if (ord < 0) { fail("fused parity fake UMA device rejected"); }

            ssd::runtime_services services;
            services.gpu = provider;
            services.gpu_device = ord;
            char error[512] = {};
            void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
            if (!lane) { fail(error); }
            const declared_layout lay(f_latent, f_hidden, f_experts,
                { { GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32 } });
            if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
            std::vector<ssd_vram_request> reqs(f_experts);
            std::vector<int> sl(f_experts, -1);
            if (provider->prefill->prepare(lane, reqs.data(), f_experts, sl.data(), error, sizeof(error))) { fail(error); }
            if (provider->elastic->reserve_accumulate(lane, f_tokens, error, sizeof(error))) { fail(error); }

            std::vector<ssd_vram_prefill_transient> tr(f_experts);
            for (int e = 0; e < f_experts; ++e) {
                const char * base = f_weights.at(size_t(e) * f_expert_bytes);
                tr[size_t(e)] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM,
                    { base, base + f_up_bytes, base + 2 * f_up_bytes }, nullptr, nullptr };
            }
            ssd_vram_prefill_launch opt = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };

            // Single-threaded exact expert outputs: run each expert alone with weight 1.0 (each <=355*523=186K < 512K floats).
            std::vector<std::vector<float>> solo(f_experts);
            for (int e = 0; e < f_experts; ++e) {
                std::vector<int32_t> srt(size_t(f_tokens), -1);
                std::vector<float> srw(size_t(f_tokens), 1.0f);
                for (int t = 0; t < f_tokens; ++t) {
                    if ((t % 9) > e) { srt[size_t(t)] = e; }
                }
                solo[size_t(e)].assign(size_t(f_tokens) * f_latent, 0.0f);
                ssd_vram_prefill_stats sst = {};
                if (provider->prefill->launch(lane, f_input.data(), size_t(f_latent) * sizeof(float),
                        srt.data(), srw.data(), 1, f_tokens, &tr[size_t(e)], 1, &opt, error, sizeof(error))) { fail(error); }
                if (provider->prefill->finish(lane, solo[size_t(e)].data(), f_latent, &sst, error, sizeof(error))) { fail(error); }
            }
            // Reference accumulation matching exact per-token expert order 0..k-1.
            const float sentinel = 7.5f;
            std::vector<float> expected_exact(size_t(f_tokens) * f_latent, sentinel);
            for (int t = 0; t < f_tokens; ++t) {
                const int k = t % 9;
                if (k == 0) { continue; }
                const size_t off = size_t(t) * f_latent;
                for (int c = 0; c < f_latent; ++c) {
                    float acc = solo[0][off + c] * f_rw[size_t(t) * f_slots + 0];
                    for (int s = 1; s < k; ++s) {
                        const float v = solo[size_t(s)][off + c];
                        const float w = f_rw[size_t(t) * f_slots + s];
#if defined(__aarch64__) && defined(__ARM_NEON)
                        acc = std::fmaf(v, w, acc);
#else
                        acc += v * w;
#endif
                    }
                    expected_exact[off + c] = sentinel + acc;
                }
            }

            std::vector<float> out_p1(size_t(f_tokens) * f_latent, sentinel);
            std::vector<float> out_p2(size_t(f_tokens) * f_latent, sentinel);
            ssd_vram_prefill_stats pst = {};
            if (provider->prefill->launch(lane, f_input.data(), size_t(f_latent) * sizeof(float),
                    f_rt.data(), f_rw.data(), f_slots, f_tokens, tr.data(), f_experts, &opt, error, sizeof(error))) { fail(error); }
            if (provider->prefill->finish(lane, out_p1.data(), f_latent, &pst, error, sizeof(error))) { fail(error); }
            if (provider->prefill->launch(lane, f_input.data(), size_t(f_latent) * sizeof(float),
                    f_rt.data(), f_rw.data(), f_slots, f_tokens, tr.data(), f_experts, &opt, error, sizeof(error))) { fail(error); }
            if (provider->prefill->finish(lane, out_p2.data(), f_latent, &pst, error, sizeof(error))) { fail(error); }
            if (out_p1 != out_p2) { fail("fused parallel k=1..8 prime-latent pass is not deterministic"); }
            // Verify bit-exact parity for every element (including untouched k=0 sentinels and 11-float scalar tail).
            size_t mismatches = 0;
            float max_abs_diff = 0.0f;
            for (size_t i = 0; i < expected_exact.size(); ++i) {
                if (out_p1[i] != expected_exact[i]) {
                    ++mismatches;
                    max_abs_diff = std::max(max_abs_diff, std::fabs(out_p1[i] - expected_exact[i]));
                }
            }
            std::printf("fused parallel k=1..8 latent=523: mismatches=%zu max_abs_diff=%.3g\n", mismatches, double(max_abs_diff));
            if (mismatches != 0) { fail("fused parallel k=1..8 prime-latent output was not bit-exact with single-threaded reference"); }

            if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
            provider->api->destroy(lane);
        }
        std::printf("PARALLEL_ACCUMULATE_PARITY_PASS\n");
    }

    // 4. Sub-aligned weight binding (128-B device alignment, 32-B F32 weight alignment) binds +32/+96/+160
    // offsets in place without copying and produces bitwise-identical output to 4096-aligned weights.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false, /*extra_row_delay_us=*/0,
            /*allow_host_ptr=*/true, /*alignment=*/128, /*expose_weight_align=*/true);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0) { fail("synthetic sub-aligned UMA device rejected"); }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }

        const size_t f32_role = size_t(latent) * size_t(hidden) * sizeof(float);
        const declared_layout lay(latent, hidden, 2, { { GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
        if (provider->elastic->reserve_accumulate(lane, tokens, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(2);
        std::vector<int> sl(2, -1);
        if (provider->prefill->prepare(lane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }

        const size_t pad_bytes = 256;
        memory aligned_buf(2 * (3 * (f32_role + 4096)));
        memory misalign_buf(2 * (3 * (f32_role + pad_bytes) + 4096));
        std::memset(misalign_buf.data, 0x7f, misalign_buf.bytes);
        std::vector<ssd_vram_prefill_transient> tr_aligned(2), tr_misaligned(2);
        const size_t shifts[3] = { 32, 96, 160 };
        for (int e = 0; e < 2; ++e) {
            tr_aligned[e] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, {}, nullptr, nullptr };
            tr_misaligned[e] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, {}, nullptr, nullptr };
            for (int r = 0; r < 3; ++r) {
                const auto w = normal(size_t(latent) * size_t(hidden), 900u + unsigned(e * 3 + r));
                char * dst_a = aligned_buf.at((size_t(e) * 3 + size_t(r)) * (f32_role + 4096));
                char * dst_m = misalign_buf.at((size_t(e) * 3 + size_t(r)) * (f32_role + pad_bytes) + shifts[r]);
                std::memcpy(dst_a, w.data(), f32_role);
                std::memcpy(dst_m, w.data(), f32_role);
                tr_aligned[e].role[r] = dst_a;
                tr_misaligned[e].role[r] = dst_m;
            }
        }
        if (provider->host->register_host(lane, misalign_buf.data, misalign_buf.bytes, error, sizeof(error))) {
            fail(error);
        }
        dev.track_range_lo = misalign_buf.at(0);
        dev.track_range_hi = misalign_buf.at(misalign_buf.bytes);
        std::vector<int32_t> rt(size_t(tokens), -1);
        std::vector<float> rw(size_t(tokens), 0.5f);
        // Expert 0 gets 3 rows (matvec range), expert 1 gets 32 rows (matmul range).
        for (int t = 0; t < 3; ++t) { rt[size_t(t)] = 0; }
        for (int t = 3; t < 35; ++t) { rt[size_t(t)] = 1; }
        ssd_vram_prefill_launch opt = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
        std::vector<float> out_a(size_t(tokens) * latent, 0.0f), out_m(size_t(tokens) * latent, 0.0f);
        ssd_vram_prefill_stats st = {};
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                tr_aligned.data(), 2, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, out_a.data(), latent, &st, error, sizeof(error))) { fail(error); }
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                tr_misaligned.data(), 2, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, out_m.data(), latent, &st, error, sizeof(error))) { fail(error); }
        if (dev.in_place_weights != 6) {
            std::fprintf(stderr, "test-graph-lane: expected 6 sub-aligned weights bound in place, got %d\n", dev.in_place_weights);
            std::exit(1);
        }
        if (out_a != out_m) { fail("synthetic sub-aligned in-place weights diverged from aligned reference"); }
        if (provider->host->unregister_host(lane, misalign_buf.data, error, sizeof(error))) { fail(error); }
        provider->api->destroy(lane);
        std::printf("UMA_SUBALIGN_PASS in_place=%d\n", dev.in_place_weights);
    }

    // 9. Device working-set enforcement (Metal recommendedMaxWorkingSetSize regression):
    //    - elastic_reserve_pass reserves upfront and shrinks on smaller prefill_refit retries;
    //    - elastic_reserve_accumulate after reserve_pass allocates nothing additional;
    //    - tight working set degrades cleanly double-buffered -> single-buffered -> CPU fallback without overflow;
    //    - host_register refuses imports that would exceed the device working set.
    {
        fake_uma_device dev;
        dev.total_mem = size_t(256) << 20;
        init_fake_uma_device(dev, /*allow_no_res=*/true);
        ggml_backend_t backend = fake_uma_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(backend);
        ggml_backend_free(backend);
        if (ord < 0) { fail("working-set fake UMA device_ordinal failed"); }

        ssd::runtime_services services;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }

        const declared_layout lay(latent, hidden, 2, { { GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(2);
        std::vector<int> sl(2, -1);
        if (provider->prefill->prepare(lane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }

        // 9a. Upfront reservation in elastic_reserve_pass + shrink on smaller prefill_refit retry.
        if (provider->elastic->reserve_pass(lane, 2048, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->transient_available(lane)) { fail("reserve_pass did not reserve lane working memory"); }
        const size_t large_alloc = dev.allocated_mem;
        if (large_alloc == 0) { fail("reserve_pass did not allocate device working memory"); }

        if (provider->elastic->reserve_pass(lane, tokens, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->transient_available(lane)) { fail("smaller reserve_pass did not keep lane available"); }
        const size_t small_alloc = dev.allocated_mem;
        if (!(small_alloc > 0 && small_alloc < large_alloc)) {
            fail("smaller reserve_pass did not shrink oversized working slots");
        }
        // Subsequent reserve_accumulate for the same (or smaller) pass must not allocate additional working memory.
        if (provider->elastic->reserve_accumulate(lane, tokens, error, sizeof(error))) { fail(error); }
        if (dev.allocated_mem != small_alloc) {
            fail("reserve_accumulate allocated extra device memory after reserve_pass");
        }
        // reserve_pass(0) explicitly releases all pass working memory (used between prefill_refit probes and on failure).
        if (provider->elastic->reserve_pass(lane, 0, error, sizeof(error))) { fail(error); }
        if (provider->prefill->transient_available(lane)) {
            fail("reserve_pass(0) left lane marked pass_ready");
        }
        if (dev.allocated_mem != 0) { fail("reserve_pass(0) leaked device working memory"); }
        if (provider->elastic->reserve_pass(lane, tokens, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->transient_available(lane) || dev.allocated_mem != small_alloc) {
            fail("reserve_pass did not recover cleanly after reserve_pass(0)");
        }
        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
        if (dev.allocated_mem != 0) { fail("phase_complete(decode=1) leaked device working memory"); }

        // 9b. Tight working set that fits one slot + pass_shared, but NOT the second ping-pong slot:
        //     must stay <= total_mem and still compute exact single-buffered outputs.
        const size_t tight_single = (small_alloc * 2) / 3;
        dev.total_mem = tight_single;
        if (provider->elastic->reserve_pass(lane, tokens, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->transient_available(lane)) { fail("single-slot working set should stay available"); }
        if (dev.allocated_mem == 0 || dev.allocated_mem > dev.total_mem) {
            fail("single-slot degradation exceeded device working set");
        }
        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }

        // 9c. Working set too small for even min_slot: must degrade cleanly to CPU without overflowing or failing.
        dev.total_mem = size_t(64) << 10; // 64 KiB
        if (provider->elastic->reserve_pass(lane, tokens, error, sizeof(error))) { fail(error); }
        if (provider->prefill->transient_available(lane)) { fail("lane should fall back to CPU when working set is full"); }
        if (dev.allocated_mem != 0) { fail("refused reserve_pass left allocated device memory"); }

        // 9d. host_register must refuse imports exceeding the device working set and succeed once room returns.
        const size_t import_bytes = size_t(1) << 20;
        memory import_a(import_bytes), import_b(import_bytes);
        dev.total_mem = import_bytes + (size_t(256) << 10);
        if (provider->host->register_host(lane, import_a.data, import_bytes, error, sizeof(error)) != 0) {
            fail("first host_register within working set failed");
        }
        if (dev.allocated_mem != import_bytes) { fail("first host_register did not account device memory"); }
        if (provider->host->register_host(lane, import_b.data, import_bytes, error, sizeof(error)) == 0) {
            fail("second host_register exceeded device working set instead of refusing");
        }
        if (dev.allocated_mem != import_bytes) { fail("refused host_register altered device memory"); }
        if (provider->host->unregister_host(lane, import_a.data, error, sizeof(error)) != 0) {
            fail("host_unregister failed");
        }
#if defined(__linux__)
        // 9e. Host envelope reserve enforcement (requester::pass) and note_known_memory_change on release:
        //     when envelope surplus below the 512 MiB reserve is 0 (even though raw limit still has room),
        //     reserve_pass degrades cleanly to CPU without allocating working slots.
        {
            constexpr uint64_t MiB = 1ull << 20;
            uint64_t cgroup_limit = 512 * MiB; // 0 bytes above 512 MiB reserve
            auto owner = std::make_shared<ssd::host::process_arbiter>([&](const std::string & path, std::string & out) -> bool {
                if (path == "/proc/self/cgroup") { out = "0::/lane\n"; return true; }
                if (path == "/sys/fs/cgroup/lane/memory.max") { out = std::to_string(cgroup_limit) + "\n"; return true; }
                if (path == "/sys/fs/cgroup/lane/memory.current") { out = "0\n"; return true; }
                if (path == "/sys/fs/cgroup/lane/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
                if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
                if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
                if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
                if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
                return false;
            });
            auto made = owner->make_client();
            if (!made) { fail("host arbiter client creation failed"); }
            auto client = std::move(made.value);
            ssd::host::client_config cfg;
            cfg.unified = true;
            if (!client->configure(cfg)) { fail("host arbiter configure failed"); }

            dev.total_mem = size_t(256) << 20;
            ssd::runtime_services host_services;
            host_services.gpu_device = ord;
            host_services.host = client.get();
            void * hlane = provider->settings->create(nullptr, &host_services, error, sizeof(error));
            if (!hlane) { fail(error); }
            if (provider->api->declare(hlane, &lay.c, error, sizeof(error))) { fail(error); }
            if (provider->prefill->prepare(hlane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }

            // At 512 MiB limit (0 envelope surplus above 512 MiB reserve), requester::pass must refuse.
            if (provider->elastic->reserve_pass(hlane, tokens, error, sizeof(error))) { fail(error); }
            if (provider->prefill->transient_available(hlane) || dev.allocated_mem != 0) {
                fail("reserve_pass ignored host envelope reserve (requester::pass)");
            }
            // Raising limit to 768 MiB (256 MiB envelope surplus) allows reserve_pass; reserve_pass(0) releases
            // working slots and notifies note_known_memory_change (marking an open margin interval as overlapped).
            cgroup_limit = 768 * MiB;
            if (provider->elastic->reserve_pass(hlane, tokens, error, sizeof(error))) { fail(error); }
            if (!provider->prefill->transient_available(hlane) || dev.allocated_mem == 0) {
                fail("reserve_pass failed once host envelope had surplus");
            }
            if (!client->begin_interval(0)) { fail("begin_interval failed"); }
            if (provider->elastic->reserve_pass(hlane, 0, error, sizeof(error))) { fail(error); }
            if (dev.allocated_mem != 0) { fail("reserve_pass(0) leaked device memory with host client"); }
            uint64_t untracked = 0;
            (void) client->end_interval(true, 0, untracked);
            auto snap = client->state();
            if (!snap || snap.value.overlap_skips == 0) {
                fail("reserve_pass(0) did not notify host arbiter of memory release");
            }
            provider->api->destroy(hlane);
        }
#endif
        if (dev.allocated_mem != 0) { fail("host_unregister did not release device memory"); }
        if (provider->host->register_host(lane, import_b.data, import_bytes, error, sizeof(error)) != 0) {
            fail("second host_register failed after room was freed");
        }
        if (provider->host->unregister_host(lane, import_b.data, error, sizeof(error)) != 0) { fail(error); }

        // 9e. Decode work allocation under tiny working set must stay on CPU without failing or overflowing.
        dev.total_mem = size_t(64) << 10;
        if (provider->format->prepare(lane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }
        ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
        if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) {
            fail(error);
        }
        if (provider->host->available(lane) != 0) { fail("decode host lane should stay on CPU when working set is full"); }
        if (dev.allocated_mem != 0) { fail("refused decode work left allocated device memory"); }
        std::vector<float> dec_out(size_t(latent), 0.0f);
        if (provider->api->finish(lane, dec_out.data(), latent, error, sizeof(error))) { fail(error); }

        provider->api->destroy(lane);
        std::printf("UMA_WORKING_SET_PASS large=%zu small=%zu single_cap=%zu\n", large_alloc, small_alloc, tight_single);
    }

    // 10. Prefill calibration & 1-token tail contract on a non-decode-host device (discrete graph lane):
    //     1. prefill_lane_info() and host_costs2() both report vector_tokens == 1.
    //     2. Large row counts (> 16) share shader-dispatch buckets (e.g. 70 and 90 both in bucket 128), so the second
    //        pass calibrates immediately without false cold skips.
    //     3. After batched calibration, host_costs2() keeps host_call_us == 0 and host_expert_us == 1e6 (never leaking
    //        batched marginal cost into 1-token tail placement).
    //     4. A mixed cold+warm pass sets engine_overhead_us explicitly so cold batch compute never leaks into overhead.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false, /*extra_row_delay_us=*/250, /*allow_host_ptr=*/true,
            /*alignment=*/32, /*expose_weight_align=*/false, GGML_BACKEND_DEVICE_TYPE_GPU);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0) { fail("synthetic prefill calibration device rejected"); }
        if (provider->device_is_unified(ord)) { fail("discrete fake device must not report unified"); }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }

        const declared_layout lay(latent, hidden, 2, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }
        if (provider->elastic->reserve_accumulate(lane, tokens, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(2);
        std::vector<int> sl(2, -1);
        if (provider->prefill->prepare(lane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }

        ssd_vram_prefill_lane linfo = {};
        provider->prefill->lane(lane, &linfo);
        ssd_vram_host_costs c0 = {};
        provider->host->costs2(lane, &c0);
        if (linfo.vector_tokens != 1 || c0.vector_tokens != 1 || c0.host_call_us != 0.0 || c0.host_expert_us != 1e6) {
            fail("non-decode-host UMA lane must report vector_tokens=1, host_call_us=0, host_expert_us=1e6");
        }

        ssd_vram_prefill_launch opt = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
        const char * base0 = weights.at(0);
        const char * base1 = weights.at(expert_bytes);
        ssd_vram_prefill_transient tr0 = { 0, SSD_VRAM_PREFILL_TRANSIENT_RAM,
            { base0, base0 + up_bytes, base0 + 2 * up_bytes }, nullptr, nullptr };
        std::vector<float> out(size_t(tokens) * latent, 0.0f);
        std::vector<int32_t> rt(size_t(tokens), -1);
        std::vector<float> rw(size_t(tokens), 1.0f);
        ssd_vram_prefill_stats st = {};

        // Pass 1: 70 rows -> warms bucket 128 (cold).
        for (int t = 0; t < 70; ++t) { rt[size_t(t)] = 0; }
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                &tr0, 1, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, out.data(), latent, &st, error, sizeof(error))) { fail(error); }
        if (st.host_fit_experts != 0) { fail("first pass in bucket 128 should be cold"); }

        // Pass 2: 90 rows (distinct count in the same bucket 128) -> must be immediately warm.
        for (int t = 0; t < 90; ++t) { rt[size_t(t)] = 0; }
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                &tr0, 1, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, out.data(), latent, &st, error, sizeof(error))) { fail(error); }
        if (st.host_fit_experts != 1 || !(st.host_fit_us > 0.0) || st.engine_overhead_us != 0.0) {
            fail("second pass in same large-row bucket must calibrate immediately with zero cold engine_overhead_us");
        }

        // Verify costs2 still refuses 1-token vector offload after batched calibration on non-decode-host UMA.
        ssd_vram_host_costs c1 = {};
        provider->host->costs2(lane, &c1);
        if (c1.vector_tokens != 1 || c1.host_call_us != 0.0 || c1.host_expert_us != 1e6) {
            fail("batched prefill calibration must not lower 1-token host_expert_us when decode host is disabled");
        }

        // Pass 3: mixed cold + warm pass. Expert 0 (RAM, 40 rows -> cold bucket 64, ~10 ms delay) runs in batch 0;
        // expert 1 (SSD, 80 rows -> warm bucket 128, ~20 ms delay, lands after batch 0 launches) runs in batch 1.
        // engine_overhead_us must exclude the ~10 ms cold batch compute instead of dumping it into gpu_overhead_us.
        bounded_ring_state ring(2, 2, /*fail_req=*/-1, /*ready_after=*/dev.graph_launches + 1, &dev.graph_launches);
        ssd_vram_prefill_transient tr_mix[2] = {
            { 0, SSD_VRAM_PREFILL_TRANSIENT_RAM, { base0, base0 + up_bytes, base0 + 2 * up_bytes }, nullptr, nullptr },
            { 1, SSD_VRAM_PREFILL_TRANSIENT_SSD, { base1, base1 + up_bytes, base1 + 2 * up_bytes },
              bounded_ring_state::call, &ring },
        };
        std::vector<int32_t> rt2(size_t(tokens) * 2, -1);
        std::vector<float> rw2(size_t(tokens) * 2, 0.5f);
        for (int t = 0; t < 40; ++t) { rt2[size_t(t) * 2 + 0] = 0; }
        for (int t = 0; t < 80; ++t) { rt2[size_t(t) * 2 + 1] = 1; }
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), rt2.data(), rw2.data(), 2, tokens,
                tr_mix, 2, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, out.data(), latent, &st, error, sizeof(error))) { fail(error); }
        const double leaked_without_fix = st.total_worker_us - st.read_wait_us - st.host_fit_us;
        if (st.host_fit_experts != 1 || st.host_fit_routes != 80 || !(st.engine_overhead_us > 0.0) ||
                !(st.engine_overhead_us < leaked_without_fix * 0.5)) {
            std::fprintf(stderr,
                "test-graph-lane: mixed cold/warm overhead failed fit_exp=%.0f fit_routes=%.0f eng_ovh=%.1f raw=%.1f\n",
                st.host_fit_experts, st.host_fit_routes, st.engine_overhead_us, leaked_without_fix);
            std::exit(1);
        }
        provider->api->destroy(lane);
        std::printf("UMA_PREFILL_CAL_TAIL_PASS eng_ovh_us=%.1f raw_residual_us=%.1f\n",
            st.engine_overhead_us, leaked_without_fix);
    }

    // 11. Non-persistent UMA iGPU decode host execution (Vulkan UMA contract):
    //     1. Reports device_is_unified == true, in_place == 1, in_place_only == SSD_VRAM_IN_PLACE_BOUNDED,
    //        and positive decode priors (host_call_us > 0, host_expert_us < 1e6).
    //     2. Executes 1-row unregistered weights via async worker copy into work_slots[0] (single batched graph)
    //        with exact numerical parity and zero in-place weight hits.
    //     3. Executes 1-row and 4-row registered weights in place without copying, calibrates decode costs, and
    //        releases all device allocations cleanly on unregister + phase_complete.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false, /*extra_row_delay_us=*/100, /*allow_host_ptr=*/true);
        dev.track_range_lo = weights.at(0);
        dev.track_range_hi = weights.at(4 * expert_bytes);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0 || !provider->device_is_unified(ord)) {
            fail("synthetic Vulkan UMA iGPU device must be accepted and report unified");
        }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }
        const declared_layout lay(latent, hidden, 4, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }

        ssd_vram_host_costs c0 = {};
        provider->host->costs2(lane, &c0);
        if (!c0.in_place || c0.in_place_only != SSD_VRAM_IN_PLACE_BOUNDED ||
                !(c0.host_call_us > 0.0) || !(c0.host_expert_us > 0.0 && c0.host_expert_us < 1e6)) {
            fail("Vulkan UMA iGPU lane must report SSD_VRAM_IN_PLACE_BOUNDED with active decode priors");
        }

        std::vector<ssd_vram_request> reqs(4);
        std::vector<int> sl(4, -1);
        const ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };

        // 11a. Unregistered 1-row batch of 4 experts -> async worker copy into work_slots[0] in a single graph.
        const int launches_before = dev.graph_launches;
        if (provider->format->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
        if (!provider->host->available(lane)) { fail("Vulkan UMA decode host lane not available after launch"); }
        std::vector<ssd_vram_host_job> jobs;
        const float w1[4] = { 0.4f, 0.3f, 0.2f, 0.1f };
        for (int e = 0; e < 4; ++e) {
            const char * base = weights.at(size_t(e) * expert_bytes);
            jobs.push_back({ e, w1[e], { base, base + up_bytes, base + 2 * up_bytes } });
        }
        int acc = 0;
        if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
            fail("Vulkan UMA copied 1-row decode launch failed");
        }
        std::vector<float> contrib(size_t(4) * latent, 0.0f);
        if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
        if (dev.graph_launches != launches_before + 1) {
            fail("Vulkan UMA 4-expert copied decode batch should fit in one graph launch");
        }
        if (dev.in_place_weights != 0) {
            fail("unregistered Vulkan UMA decode weights must copy rather than bind in place");
        }
        std::vector<float> got_sum(size_t(latent), 0.0f);
        for (int e = 0; e < 4; ++e) {
            for (int c = 0; c < latent; ++c) { got_sum[size_t(c)] += contrib[size_t(e) * latent + size_t(c)]; }
        }
        std::vector<int32_t> rt1(size_t(tokens) * 4, -1);
        std::vector<float> rw1(size_t(tokens) * 4, 0.0f);
        for (int e = 0; e < 4; ++e) { rt1[size_t(e)] = e; rw1[size_t(e)] = w1[e]; }
        const auto exp1_f32 = ref_pass(rt1, rw1, 4, false, false);
        const auto exp1_q8  = ref_pass(rt1, rw1, 4, false, true);
        compare_outputs(got_sum,
            std::vector<float>(exp1_f32.begin(), exp1_f32.begin() + latent),
            std::vector<float>(exp1_q8.begin(), exp1_q8.begin() + latent),
            "vulkan-uma 1-row copied decode");

        // 11b. Registered in-place 1-row and 4-row decode + rolling cost calibration.
        if (provider->host->register_host(lane, weights.data, 4 * expert_bytes, error, sizeof(error))) { fail(error); }
        for (int iter = 0; iter < 3; ++iter) {
            if (provider->format->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
            if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
            if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
                fail("Vulkan UMA in-place 1-row decode launch failed");
            }
            if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
        }
        if (dev.in_place_weights == 0) {
            fail("registered Vulkan UMA decode weights did not bind in place");
        }
        const std::vector<int32_t> m_req = { 0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3,  0, 1, 2, 3 };
        const std::vector<int32_t> m_row = { 0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3 };
        const std::vector<float>   m_w(16, 0.25f);
        std::vector<float> m_contrib(size_t(16) * latent, 0.0f);
        if (provider->format->prepare_rows(lane, reqs.data(), 4, 4, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->format->launch_rows(lane, input.data(), size_t(latent) * sizeof(float),
                m_req.data(), m_row.data(), m_w.data(), int(m_req.size()), &act, error, sizeof(error))) { fail(error); }
        if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
            fail("Vulkan UMA in-place 4-row decode launch failed");
        }
        if (provider->api->finish(lane, m_contrib.data(), latent, error, sizeof(error))) { fail(error); }
        std::vector<float> got4(size_t(4) * latent, 0.0f);
        for (size_t k = 0; k < m_req.size(); ++k) {
            for (int c = 0; c < latent; ++c) {
                got4[size_t(m_row[k]) * latent + size_t(c)] += m_contrib[k * latent + size_t(c)];
            }
        }
        std::vector<int32_t> rt4(size_t(tokens) * 4, -1);
        std::vector<float> rw4(size_t(tokens) * 4, 0.0f);
        for (int t = 0; t < 4; ++t) {
            for (int e = 0; e < 4; ++e) { rt4[size_t(t) * 4 + size_t(e)] = e; rw4[size_t(t) * 4 + size_t(e)] = 0.25f; }
        }
        const auto exp4_f32 = ref_pass(rt4, rw4, 4, false, false);
        const auto exp4_q8  = ref_pass(rt4, rw4, 4, false, true);
        compare_outputs(got4,
            std::vector<float>(exp4_f32.begin(), exp4_f32.begin() + 4 * latent),
            std::vector<float>(exp4_q8.begin(), exp4_q8.begin() + 4 * latent),
            "vulkan-uma 4-row in-place decode");

        ssd_vram_host_costs c1 = {};
        provider->host->costs2(lane, &c1);
        if (c1.host_call_us < 0.0 || !(c1.host_expert_us > 0.0 && c1.host_expert_us < 1e6)) {
            fail("Vulkan UMA decode calibration did not report valid finite costs");
        }
        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
        if (dev.allocated_mem != 0) { fail("Vulkan UMA decode leaked device working memory"); }
        provider->api->destroy(lane);
        std::printf("UMA_VULKAN_DECODE_HOST_PASS call_us=%.1f expert_us=%.1f in_place=%d\n",
            c1.host_call_us, c1.host_expert_us, dev.in_place_weights);
    }

    // 12. Separate in-place vs copy-backed decode cost calibration (SSD_VRAM_IN_PLACE_BOUNDED / Vulkan UMA):
    //     1. Initial slow copy-backed batches calibrate host_expert_us to copy-backed speed.
    //     2. Once hot windows are registered and 4 fast in-place batches run, host_costs2() converges
    //        promptly to the fast in-place host_expert_us without being dragged up by stale copied samples.
    //     3. An occasional copy-backed batch while in-place mode is active does not pollute in-place cost.
    //     4. Reverting to 8 consecutive copy-backed batches cleanly restores copy-backed cost calibration.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false, /*extra_row_delay_us=*/100, /*allow_host_ptr=*/true);
        dev.copied_weight_delay_us = 500;
        dev.track_range_lo = weights.at(0);
        dev.track_range_hi = weights.at(5 * expert_bytes);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0 || !provider->device_is_unified(ord)) {
            fail("synthetic Vulkan UMA calibration device rejected");
        }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }
        const declared_layout lay(latent, hidden, 5, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }

        std::vector<ssd_vram_request> reqs(5);
        for (int e = 0; e < 5; ++e) { reqs[size_t(e)].expert = e; }
        std::vector<int> sl(5, -1);
        const ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
        std::vector<float> contrib(size_t(5) * latent, 0.0f);

        auto run_one = [&](const std::vector<int> & eids) {
            if (provider->format->prepare(lane, reqs.data(), 5, sl.data(), error, sizeof(error))) { fail(error); }
            if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
            std::vector<ssd_vram_host_job> jobs;
            for (int e : eids) {
                const char * base = weights.at(size_t(e) * expert_bytes);
                jobs.push_back({ e, 1.0f / float(eids.size()), { base, base + up_bytes, base + 2 * up_bytes } });
            }
            int acc = 0;
            if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
                fail("Vulkan UMA calibration decode launch failed");
            }
            if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
        };

        // Warm 1-row shape once (cold sample skipped), then run 8 slow copy-backed batches.
        run_one({ 0 });
        for (int iter = 0; iter < 2; ++iter) {
            run_one({ 0 });
            run_one({ 0, 1 });
            run_one({ 0, 1, 2, 3 });
            run_one({ 0, 1 });
        }
        ssd_vram_host_costs c_copied = {};
        provider->host->costs2(lane, &c_copied);
        if (c_copied.in_place_only != SSD_VRAM_IN_PLACE_BOUNDED || !(c_copied.host_expert_us > 800.0)) {
            fail("copy-backed decode calibration did not reflect slow copied weight cost");
        }

        // Register experts 0..3 and run 4 fast in-place batches: host_expert_us must drop promptly.
        if (provider->host->register_host(lane, weights.data, 4 * expert_bytes, error, sizeof(error))) { fail(error); }
        run_one({ 0 });
        run_one({ 0, 1 });
        run_one({ 0, 1, 2, 3 });
        run_one({ 0, 1 });
        ssd_vram_host_costs c_inplace = {};
        provider->host->costs2(lane, &c_inplace);
        if (dev.in_place_weights == 0 || !(c_inplace.host_expert_us > 0.0) ||
                !(c_inplace.host_expert_us < c_copied.host_expert_us * 0.45)) {
            std::fprintf(stderr, "test-graph-lane: in-place decode calibration lagged (copied=%.1f inplace=%.1f)\n",
                c_copied.host_expert_us, c_inplace.host_expert_us);
            std::exit(1);
        }

        // A single occasional copy-backed batch (unregistered expert 4) must not drag up in-place cost.
        run_one({ 4 });
        ssd_vram_host_costs c_mixed = {};
        provider->host->costs2(lane, &c_mixed);
        if (!(c_mixed.host_expert_us < c_copied.host_expert_us * 0.5)) {
            std::fprintf(stderr, "test-graph-lane: single copied batch polluted in-place calibration (copied=%.1f mixed=%.1f)\n",
                c_copied.host_expert_us, c_mixed.host_expert_us);
            std::exit(1);
        }

        // Unregister and run 8 consecutive copy-backed batches: calibration must cleanly revert to copy-backed speed.
        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
        for (int iter = 0; iter < 2; ++iter) {
            run_one({ 0 });
            run_one({ 0, 1 });
            run_one({ 0, 1, 2, 3 });
            run_one({ 0, 1 });
        }
        ssd_vram_host_costs c_reverted = {};
        provider->host->costs2(lane, &c_reverted);
        if (!(c_reverted.host_expert_us > c_inplace.host_expert_us * 2.0)) {
            std::fprintf(stderr, "test-graph-lane: copy-backed fallback calibration did not revert (inplace=%.1f reverted=%.1f)\n",
                c_inplace.host_expert_us, c_reverted.host_expert_us);
            std::exit(1);
        }

        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
        if (dev.allocated_mem != 0) { fail("Vulkan UMA calibration test leaked device memory"); }
        provider->api->destroy(lane);
        std::printf("UMA_DECODE_INPLACE_CAL_PASS copied=%.1f inplace=%.1f mixed=%.1f reverted=%.1f\n",
            c_copied.host_expert_us, c_inplace.host_expert_us, c_mixed.host_expert_us, c_reverted.host_expert_us);
    }

    // 13. Independent prefill vs decode cold-shape warming (decode_warmed):
    //     Warming (SWIGLU, 1) during grouped prefill must NOT skip cold-filtering on the first decode batch
    //     of (SWIGLU, 1), preventing a cold decode transition stall from poisoning decode_call_us.
    {
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false, /*extra_row_delay_us=*/100, /*allow_host_ptr=*/true);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0 || !provider->device_is_unified(ord)) {
            fail("synthetic Vulkan UMA decode_warmed device rejected");
        }

        ssd::runtime_services services;
        services.gpu = provider;
        services.gpu_device = ord;
        char error[512] = {};
        void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!lane) { fail(error); }
        const declared_layout lay(latent, hidden, 4, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
        if (provider->api->declare(lane, &lay.c, error, sizeof(error))) { fail(error); }

        std::vector<ssd_vram_request> reqs(4);
        for (int e = 0; e < 4; ++e) { reqs[size_t(e)].expert = e; }
        std::vector<int> sl(4, -1);
        const ssd_vram_activation act = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };

        // Step 1: Run a 1-token, 1-expert grouped prefill pass to warm (SWIGLU, 1) in known.warmed.
        if (provider->prefill->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
        if (provider->elastic->reserve_accumulate(lane, 1, error, sizeof(error))) { fail(error); }
        const char * base0 = weights.at(0);
        const ssd_vram_prefill_transient tr0 = {
            0, SSD_VRAM_PREFILL_TRANSIENT_RAM, { base0, base0 + up_bytes, base0 + 2 * up_bytes }, nullptr, nullptr
        };
        const int32_t rt0[1] = { 0 };
        const float rw0[1] = { 1.0f };
        const ssd_vram_prefill_launch opt = { act, nullptr, 0.0f, 1 };
        std::vector<float> pout(size_t(latent), 0.0f);
        ssd_vram_prefill_stats pst = {};
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float),
                rt0, rw0, 1, 1, &tr0, 1, &opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, pout.data(), latent, &pst, error, sizeof(error))) { fail(error); }
        if (dev.graph_launches != 1) { fail("prefill warmup pass did not launch on GPU"); }
        if (provider->elastic->phase_complete(lane, 0, error, sizeof(error))) { fail(error); }

        // Step 2: Register weights and run the FIRST decode batch with a 25 ms simulated cold stall.
        if (provider->host->register_host(lane, weights.data, 4 * expert_bytes, error, sizeof(error))) { fail(error); }
        std::vector<float> contrib(size_t(4) * latent, 0.0f);
        auto run_decode = [&](const std::vector<int> & eids) {
            if (provider->format->prepare(lane, reqs.data(), 4, sl.data(), error, sizeof(error))) { fail(error); }
            if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
            std::vector<ssd_vram_host_job> jobs;
            for (int e : eids) {
                const char * base = weights.at(size_t(e) * expert_bytes);
                jobs.push_back({ e, 1.0f / float(eids.size()), { base, base + up_bytes, base + 2 * up_bytes } });
            }
            int acc = 0;
            if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &acc, error, sizeof(error)) || !acc) {
                fail("decode_warmed isolation launch failed");
            }
            if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
        };

        dev.extra_row_delay_us = 25000;
        run_decode({ 0 });
        ssd_vram_host_costs c_cold = {};
        provider->host->costs2(lane, &c_cold);
        if (c_cold.host_call_us != 200.0) {
            std::fprintf(stderr, "test-graph-lane: prefill warm skipped decode cold filter (call_us=%.1f)\n",
                c_cold.host_call_us);
            std::exit(1);
        }

        // Step 3: Subsequent steady decode batches must calibrate cleanly without the 25 ms stall.
        dev.extra_row_delay_us = 100;
        run_decode({ 0 });
        run_decode({ 0, 1 });
        run_decode({ 0, 1, 2, 3 });
        run_decode({ 0, 1 });
        ssd_vram_host_costs c_steady = {};
        provider->host->costs2(lane, &c_steady);
        if (!(c_steady.host_call_us < 1000.0) || !(c_steady.host_expert_us > 0.0 && c_steady.host_expert_us < 600.0)) {
            std::fprintf(stderr, "test-graph-lane: decode calibration poisoned by first-decode stall (call=%.1f expert=%.1f)\n",
                c_steady.host_call_us, c_steady.host_expert_us);
            std::exit(1);
        }

        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
        if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
        if (dev.allocated_mem != 0) { fail("decode_warmed isolation test leaked device memory"); }
        provider->api->destroy(lane);
        std::printf("UMA_DECODE_WARM_ISOLATION_PASS call_us=%.1f expert_us=%.1f\n",
            c_steady.host_call_us, c_steady.host_expert_us);
    }
}

void ungated_relu_sqr(const ssd::gpu::provider_v1 & provider, const ssd::runtime_services & services,
        bool with_post_norm, const char * label) {
    constexpr int width = 64, expanded = 96, all_experts = 5, rows = 4, slots = 3;
    constexpr size_t elements = size_t(width) * expanded;
    constexpr float eps = 1e-5f;
    constexpr float untouched_sentinel = 7.25f;
    const std::array<int32_t, 2> ids = {4, 2};
    const std::array<std::vector<float>, 2> inputs = {
        normal(size_t(rows) * width, 5621),
        normal(size_t(rows) * width, 6197),
    };
    const auto norm = normal(size_t(all_experts) * width, 5839);
    // Include duplicate expert slots for the same token (exercising extra_weights right after first touch)
    // and leave the final row unrouted in pass 2 to confirm stale pass-1 entries never surface there either.
    const std::array<std::array<int32_t, rows * slots>, 2> routes = {{
        {0, 1, 0,  1, 0, -1,  1, 1, 0,  0, 1, -1},
        {0, 0, 1,  1, 0,  1,  0, -1, 1, -1, -1, -1},
    }};
    const std::array<std::array<float, rows * slots>, 2> weights = {{
        {0.23f, 0.30f, 0.17f,  0.50f, 0.15f, 0.00f,  0.90f, 0.03f, 0.11f,  0.41f, 0.29f, 0.00f},
        {0.35f, 0.19f, 0.27f,  0.42f, 0.13f, 0.08f,  0.64f, 0.00f, 0.22f,  0.00f, 0.00f, 0.00f},
    }};
    std::array<std::vector<float>, 2> up, down;
    std::array<ssd_vram_request, 2> requests = {};
    std::array<ssd_vram_prefill_transient, 2> transients = {};
    for (size_t e = 0; e < requests.size(); ++e) {
        requests[e].expert = ids[e];
        up[e] = normal(elements, 53 + e);
        down[e] = normal(elements, 71 + e);
        transients[e] = {int32_t(e), SSD_VRAM_PREFILL_TRANSIENT_RAM, {up[e].data(), nullptr, down[e].data()}, nullptr, nullptr};
    }

    declared_layout layout(width, expanded, all_experts, {{GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32}});
    layout.formats[0].role[SSD_EXPERT_GATE] = {};
    char error[512] = {};
    auto * lane = provider.settings->create(nullptr, &services, error, sizeof(error));
    if (!lane) { fail(error); }
    if (provider.api->declare(lane, &layout.c, error, sizeof(error)) ||
            provider.elastic->reserve_accumulate(lane, rows, error, sizeof(error))) { fail(error); }
    const ssd_vram_prefill_launch options = {
        {SSD_VRAM_ACTIVATION_RELU_SQR, 0, 0, 0},
        with_post_norm ? norm.data() : nullptr,
        with_post_norm ? eps : 0.0f,
        0,
    };

    for (size_t pass = 0; pass < 2; ++pass) {
        int plan[2] = {};
        std::vector<float> actual(size_t(rows) * width, 0.0f);
        std::vector<float> expected(size_t(rows) * width, 0.0f);
        if (pass == 1) {
            std::fill(actual.begin() + 3 * width, actual.end(), untouched_sentinel);
            std::fill(expected.begin() + 3 * width, expected.end(), untouched_sentinel);
        }
        if (provider.prefill->prepare(lane, requests.data(), int(requests.size()), plan, error, sizeof(error)) ||
                !provider.prefill->transient_available(lane) ||
                provider.prefill->launch(lane, inputs[pass].data(), size_t(width) * sizeof(float),
                    routes[pass].data(), weights[pass].data(), slots, rows,
                    transients.data(), int(transients.size()), &options, error, sizeof(error)) ||
                provider.prefill->finish(lane, actual.data(), width, nullptr, error, sizeof(error))) { fail(error); }
        std::vector<float> u, d;
        for (int row = 0; row < rows; ++row) {
            for (int slot = 0; slot < slots; ++slot) {
                const int r = row * slots + slot;
                const int e = routes[pass][r];
                if (e < 0) { continue; }
                multiply(GGML_TYPE_F32, up[e].data(), expanded, width, inputs[pass].data() + row * width, u);
                for (float & value : u) {
                    const float positive = std::max(0.0f, value);
                    value = positive * positive;
                }
                multiply(GGML_TYPE_F32, down[e].data(), width, expanded, u.data(), d);
                if (with_post_norm) {
                    double squares = 0;
                    for (float value : d) { squares += double(value * value); }
                    const float scale = 1.0f / std::sqrt(float(squares / width) + eps);
                    for (int i = 0; i < width; ++i) {
                        d[i] = (d[i] * scale) * norm[size_t(ids[e]) * width + i];
                    }
                }
                for (int i = 0; i < width; ++i) {
                    expected[size_t(row) * width + i] += d[i] * weights[pass][r];
                }
            }
        }
        if (pass == 1) {
            for (int i = 0; i < width; ++i) {
                if (actual[size_t(3) * width + i] != untouched_sentinel) {
                    fail("ungated ReLU² overwrote untouched token on second prefill pass");
                }
            }
        }
        double squared_error = 0, reference = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            const double difference = double(actual[i]) - expected[i];
            squared_error += difference * difference;
            reference += double(expected[i]) * expected[i];
        }
        const double relative = std::sqrt(squared_error / reference);
        if (!(relative < 2e-5)) {
            std::fprintf(stderr, "test-graph-lane: %s post_norm=%d pass=%zu relative_l2=%.7g\n",
                label, int(with_post_norm), pass + 1, relative);
            fail("ungated ReLU² prefill parity");
        }
        std::printf("GRAPH_LANE_RELU_SQR_PASS label=%s post_norm=%d pass=%zu relative_l2=%.7g\n",
            label, int(with_post_norm), pass + 1, relative);
    }
    provider.api->destroy(lane);
}

void ungated_relu_sqr_suite(const ssd::gpu::provider_v1 & provider, const ssd::runtime_services & services,
        const char * label) {
    ungated_relu_sqr(provider, services, true, label);
    ungated_relu_sqr(provider, services, false, label);
}
} // namespace

int main() {
    ggml_backend_load_all();
    const ssd::gpu::provider_v1 * provider = nullptr;
    const ssd::gpu::provider_v1 * synthetic_provider = nullptr;
    ggml_backend_dev_t device = nullptr;
    int ordinal = -1;
    for (size_t r = 0; r < ggml_backend_reg_count(); ++r) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(r);
        const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1"));
        if (!get || get()->transport) { continue; }  // the CUDA tier has its own tests
        if (!synthetic_provider) { synthetic_provider = get(); }
        if (provider) { continue; }
        for (size_t d = 0; d < ggml_backend_reg_dev_count(reg); ++d) {
            ggml_backend_dev_t candidate = ggml_backend_reg_dev_get(reg, d);
            ggml_backend_t backend = ggml_backend_dev_init(candidate, nullptr);
            if (!backend) { continue; }
            const int number = get()->device_ordinal(backend);
            ggml_backend_free(backend);
            if (number >= 0) { provider = get(); device = candidate; ordinal = number; break; }
        }
    }
#ifdef SSD_TEST_GRAPH_LANE_DIRECT
    if (!synthetic_provider) { synthetic_provider = ssd::gpu::graph_lane_provider(); }
#endif
    if (synthetic_provider) {
        run_synthetic_uma_tests(synthetic_provider);
        fake_uma_device dev;
        init_fake_uma_device(dev, /*allow_no_res=*/false);
        ggml_backend_t probe = ggml_backend_dev_init(&dev.device, nullptr);
        const int ord = synthetic_provider->device_ordinal(probe);
        ggml_backend_free(probe);
        if (ord < 0) { fail("graph lane must accept synthetic UMA device for ungated ReLU² test"); }
        ssd::runtime_services synthetic_services;
        synthetic_services.gpu = synthetic_provider;
        synthetic_services.gpu_device = ord;
        ungated_relu_sqr_suite(*synthetic_provider, synthetic_services, "synthetic");
    }
    if (!provider) {
        std::printf("GRAPH_LANE_SKIP no device the lane serves\n");
        return 0;
    }
    std::printf("device %s\n", ggml_backend_dev_description(device));

    const size_t up_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
    const size_t down_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden) * latent;
    const size_t expert_bytes = 2 * up_bytes + down_bytes;
    memory weights(experts * expert_bytes);
    std::vector<std::vector<float>> up(experts), gate(experts), down(experts);
    for (int e = 0; e < experts; ++e) {
        up[e] = normal(size_t(latent) * hidden, 100 + e);
        gate[e] = normal(size_t(latent) * hidden, 200 + e);
        down[e] = normal(size_t(latent) * hidden, 300 + e);
        char * base = weights.at(size_t(e) * expert_bytes);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, up[e].data(), base, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, gate[e].data(), base + up_bytes, 0, hidden, latent, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, down[e].data(), base + 2 * up_bytes, 0, latent, hidden, nullptr);
        // What the device multiplies: the quantized values.
        const auto decoded = [&](const char * q, std::vector<float> & out, int rows, int columns) {
            for (int row = 0; row < rows; ++row) {
                dequantize_row_q8_0(reinterpret_cast<const block_q8_0 *>(q + size_t(row) * ggml_row_size(GGML_TYPE_Q8_0, columns)),
                    out.data() + size_t(row) * columns, columns);
            }
        };
        decoded(base, up[e], hidden, latent);
        decoded(base + up_bytes, gate[e], hidden, latent);
        decoded(base + 2 * up_bytes, down[e], latent, hidden);
    }
    const auto input = normal(size_t(tokens) * latent, 7);
    std::vector<int32_t> routes(size_t(tokens) * nslots);
    std::vector<float> route_weights(routes.size());
    {
        std::mt19937 engine(11);
        for (size_t i = 0; i < routes.size(); ++i) {
            // Skewed towards the first experts, with a duplicate route of a token now and then and a skipped one.
            const unsigned draw = engine();
            routes[i] = draw % 17 == 0 ? -1 : int32_t(std::min<unsigned>(draw % 12, draw % experts));
            route_weights[i] = float(draw % 100) / 100.0f;
        }
    }
    const float limit = 1.0f, beta = 1.5f, linear_beta = 2.0f;
    const auto norm_weights = normal(latent, 13);
    const float norm_eps = 1e-5f;
    const auto by_hand = [&](int kind, bool norm = false, bool quantize_activations = false) {
        std::vector<float> rows(size_t(tokens) * latent, 0.0f), u, g, d, h(hidden);
        const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
        for (int token = 0; token < tokens; ++token) {
            const float * x = input.data() + size_t(token) * latent;
            for (int slot = 0; slot < nslots; ++slot) {
                const size_t route = size_t(token) * nslots + slot;
                if (routes[route] < 0) { continue; }
                multiply(GGML_TYPE_Q8_0, up[routes[route]].data(), hidden, latent, x, u, quantize_activations);
                multiply(GGML_TYPE_Q8_0, gate[routes[route]].data(), hidden, latent, x, g, quantize_activations);
                for (int i = 0; i < hidden; ++i) {
                    if (kind == SSD_VRAM_ACTIVATION_SWIGLU) { h[i] = silu(g[i]) * u[i]; }
                    else if (kind == SSD_VRAM_ACTIVATION_SWIGLU_CLAMP) { h[i] = silu(std::min(g[i], limit)) * std::clamp(u[i], -limit, limit); }
                    else { h[i] = beta * std::tanh(g[i] / beta) / (1.0f + std::exp(-g[i])) * linear_beta * std::tanh(u[i] / linear_beta); }
                }
                multiply(GGML_TYPE_Q8_0, down[routes[route]].data(), latent, hidden, h.data(), d, quantize_activations);
                if (norm) {
                    double sum = 0;
                    for (int i = 0; i < latent; ++i) { d[i] *= norm_weights[i]; sum += double(d[i]) * d[i]; }
                    const float scale = 1.0f / std::sqrt(float(sum / latent) + norm_eps);
                    for (int i = 0; i < latent; ++i) { d[i] *= scale; }
                }
                for (int i = 0; i < latent; ++i) { rows[size_t(token) * latent + i] += d[i] * route_weights[route]; }
            }
        }
        return rows;
    };
    const auto expected = by_hand(SSD_VRAM_ACTIVATION_SWIGLU);
    const auto expected_q8 = by_hand(SSD_VRAM_ACTIVATION_SWIGLU, false, true);

    ssd::runtime_services services;
    services.gpu = provider;
    services.gpu_device = ordinal;
    char error[512] = {};
    void * lane = provider->settings->create(nullptr, &services, error, sizeof(error));
    if (!lane) { fail(error); }
    ssd_vram_host_costs costs = {};
    provider->host->costs2(lane, &costs);
    if (!costs.in_place || !costs.in_place_only || costs.vector_tokens != 1) {
        fail("the lane must say it reads in place, in_place_only, and vector_tokens=1");
    }

    std::vector<ssd_vram_request> requests(experts); // of layer 0
    std::vector<int> slots(experts, 7);
    const declared_layout one(latent, hidden, experts, { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } });
    if (provider->api->declare(lane, &one.c, error, sizeof(error))) { fail(error); }
    if (provider->prefill->prepare(lane, requests.data(), experts, slots.data(), error, sizeof(error))) { fail(error); }
    for (int slot : slots) { if (slot != -1) { fail("the lane holds nothing across layers"); } }
    ssd_vram_prefill_lane info = {};
    provider->prefill->lane(lane, &info);
    if (info.vector_tokens != 1) { fail("prefill_lane_info must report vector_tokens=1"); }
    if (info.engine != SSD_VRAM_PREFILL_ENGINE_BATCHED) {
        std::printf("GRAPH_LANE_SKIP the device has no such product\n");
        provider->api->destroy(lane);
        return 0;
    }
    if (provider->prefill->transient_available(lane)) { fail("no expert may move before the pass reserved its memory"); }
    // The prompt graph's reserve holds the lane's working memory upfront so unified-memory working-set checks account
    // for it alongside the main compute graph, and a subsequent reserve_accumulate reuses it without reallocating.
    if (provider->elastic->reserve_pass(lane, tokens, error, sizeof(error))) { fail(error); }
    if (!provider->prefill->transient_available(lane)) { fail("reserve_pass did not reserve the lane's working memory"); }
    if (provider->elastic->reserve_accumulate(lane, tokens, error, sizeof(error))) { fail(error); }
    if (!provider->prefill->transient_available(lane)) { fail("the pass's memory did not stay reserved"); }

    ssd_vram_prefill_launch options = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
    const auto run = [&](stage_state * stage, std::vector<float> & output, ssd_vram_prefill_stats & stats, int count = experts) {
        std::vector<ssd_vram_prefill_transient> transient(count);
        for (int e = 0; e < count; ++e) {
            auto & t = transient[e];
            t.request_index = e;
            t.source = stage ? SSD_VRAM_PREFILL_TRANSIENT_SSD : SSD_VRAM_PREFILL_TRANSIENT_RAM;
            const char * base = weights.at(size_t(e) * expert_bytes);
            t.role[0] = base; t.role[1] = base + up_bytes; t.role[2] = base + 2 * up_bytes;
            t.stage = stage ? stage_state::call : nullptr;
            t.stage_context = stage;
        }
        output.assign(size_t(tokens) * latent, 0.0f);
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), routes.data(), route_weights.data(), nslots, tokens,
                transient.data(), count, &options, error, sizeof(error))) { fail(error); }
        return provider->prefill->finish(lane, output.data(), latent, &stats, error, sizeof(error));
    };
    const auto compare_with = [&](const std::vector<float> & output, const std::vector<float> & wanted,
            const std::vector<float> & wanted_q8, const char * what) {
        const auto relative_to = [&](const std::vector<float> & reference) {
            double difference = 0, norm = 0;
            for (size_t i = 0; i < reference.size(); ++i) {
                const double delta = double(output[i]) - reference[i];
                difference += delta * delta;
                norm += double(reference[i]) * reference[i];
            }
            return std::sqrt(difference / norm);
        };
        const double floating = relative_to(wanted), quantized = relative_to(wanted_q8);
        std::printf("%s: relative L2 floating %.3g, Q8 activations %.3g\n", what, floating, quantized);
        // Quantized weight kernels may read floating activations or quantize each input/hidden row for integer dots.
        // Both references use the stored, dequantized weights; unquantized weight formats never quantize activations.
        if (!(std::min(floating, quantized) < 5e-3)) { fail("the lane's rows differ from the chain by hand"); }
    };

    const auto compare = [&](const std::vector<float> & output, const char * what) { compare_with(output, expected, expected_q8, what); };

    std::vector<float> output;
    ssd_vram_prefill_stats stats = {};
    {
        const auto original_routes = routes;
        for (int row_count : {2, 3, 9}) {
            for (int token = 0; token < tokens; ++token) {
                for (int slot = 0; slot < nslots; ++slot) {
                    routes[size_t(token) * nslots + slot] = slot == 0 && token < row_count ? 0 : -1;
                }
            }
            if (row_count == 2) {
                stage_state failing_first;
                failing_first.failing = 0;
                if (!run(&failing_first, output, stats, 1)) { fail("the first failed read must fail the pass"); }
                if (stats.host_fit_experts != 0 || stats.ssd_transient_experts != 0) { fail("failed work entered calibration"); }
            }
            if (run(nullptr, output, stats, 1)) { fail(error); }
            const auto cold_output = output;
            for (float value : output) { if (!std::isfinite(value)) { fail("cold graph output is not finite"); } }
            if (stats.host_fit_experts != 0 || stats.host_fit_us != 0 || stats.ssd_transient_experts != 1 ||
                    stats.ssd_transient_routes != uint64_t(row_count) || !(stats.total_worker_us > 0)) {
                fail("cold work must execute and retain wall time without a fit observation");
            }
            if (run(nullptr, output, stats, 1)) { fail(error); }
            if (output != cold_output) { fail("calibration changed the graph's output"); }
            if (stats.host_fit_experts != 1 || !(stats.host_fit_us > 0) || stats.ssd_transient_routes != uint64_t(row_count)) {
                fail("the next successful graph must enter calibration");
            }
            std::printf("CALIBRATION_SHAPE_PASS rows=%d cold_observations=0 warm_observations=1\n", row_count);
        }
        routes = original_routes;
    }
    if (run(nullptr, output, stats)) { fail(error); }
    compare(output, "copied");
    if (stats.ssd_transient_experts != experts) { fail("an expert was not computed"); }

    options.activation = { SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, 0.0f, 0.0f, limit };
    if (run(nullptr, output, stats)) { fail(error); }
    compare_with(output, by_hand(SSD_VRAM_ACTIVATION_SWIGLU_CLAMP), by_hand(SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, false, true), "bounded");
    options.activation = { SSD_VRAM_ACTIVATION_SITU, beta, linear_beta, 0.0f };
    if (run(nullptr, output, stats)) { fail(error); }
    compare_with(output, by_hand(SSD_VRAM_ACTIVATION_SITU), by_hand(SSD_VRAM_ACTIVATION_SITU, false, true), "situ");
    {
        // Fill one batch with eight copied experts and all token rows. Spare weight slots in a smaller batch
        // would hide an activation that uses more scratch space than the lane reserves per row.
        const auto original_routes = routes;
        std::fill(routes.begin(), routes.end(), -1);
        for (int token = 0; token < tokens; ++token) { routes[size_t(token) * nslots] = token % experts; }
        if (run(nullptr, output, stats)) { fail(error); }
        compare_with(output, by_hand(SSD_VRAM_ACTIVATION_SITU), by_hand(SSD_VRAM_ACTIVATION_SITU, false, true), "full SiTU batch");
        routes = original_routes;
    }
    options.activation = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
    options.post_norm = norm_weights.data();
    options.post_norm_eps = norm_eps;
    if (run(nullptr, output, stats)) { fail(error); }
    compare_with(output, by_hand(SSD_VRAM_ACTIVATION_SWIGLU, true), by_hand(SSD_VRAM_ACTIVATION_SWIGLU, true, true), "post norm");
    options.post_norm = nullptr;

    if (provider->host->register_host(lane, weights.data, weights.bytes, error, sizeof(error))) {
        std::printf("the device refused this memory: %s\n", error);
    } else {
        stage_state stage;
        if (run(&stage, output, stats)) { fail(error); }
        compare(output, "in place");
        if (stage.released != experts) { fail("a ring credit did not come back"); }

        stage_state failing;
        failing.failing = 2;
        if (!run(&failing, output, stats)) { fail("a failed read must fail the pass"); }
        if (failing.released != experts - 1) { fail("a failed read must leave every other credit returned"); }
        if (provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
    }

    // Real-hardware bounded SSD ring (depth 3) + mid-pipeline failure + untouched-token sentinel check.
    {
        bounded_ring_state ring(experts, 3);
        std::vector<ssd_vram_prefill_transient> tr(experts);
        for (int e = 0; e < experts; ++e) {
            const char * base = weights.at(size_t(e) * expert_bytes);
            tr[size_t(e)] = { e, SSD_VRAM_PREFILL_TRANSIENT_SSD, { base, base + up_bytes, base + 2 * up_bytes },
                bounded_ring_state::call, &ring };
        }
        options = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, norm_weights.data(), norm_eps, 1 };
        output.assign(size_t(tokens) * latent, 0.0f);
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), routes.data(), route_weights.data(),
                nslots, tokens, tr.data(), experts, &options, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(lane, output.data(), latent, &stats, error, sizeof(error))) { fail(error); }
        compare_with(output, by_hand(SSD_VRAM_ACTIVATION_SWIGLU, true), by_hand(SSD_VRAM_ACTIVATION_SWIGLU, true, true),
            "hw bounded-ring-3 gpu post_norm");
        if (ring.released != experts || ring.active != 0 || ring.max_active > 3) {
            fail("hw bounded ring violated depth or release count");
        }
        for (int e = 0; e < experts; ++e) {
            if (ring.release_order[size_t(e)] != e) { fail("hw bounded ring credits released out of order"); }
        }
        bounded_ring_state fail_ring(experts, 3, /*fail_req=*/5);
        for (int e = 0; e < experts; ++e) { tr[size_t(e)].stage_context = &fail_ring; }
        output.assign(size_t(tokens) * latent, 0.0f);
        if (provider->prefill->launch(lane, input.data(), size_t(latent) * sizeof(float), routes.data(), route_weights.data(),
                nslots, tokens, tr.data(), experts, &options, error, sizeof(error))) { fail(error); }
        if (!provider->prefill->finish(lane, output.data(), latent, &stats, error, sizeof(error))) {
            fail("hw mid-pipeline failed read must fail the pass");
        }
        if (fail_ring.released != experts - 1 || fail_ring.active != 0) {
            fail("hw mid-pipeline failed read leaked a ring credit");
        }
        options.post_norm = nullptr;
    }

    if (provider->elastic->phase_complete(lane, 1, error, sizeof(error))) { fail(error); }
    if (provider->prefill->transient_available(lane)) { fail("decode gave the memory back: no expert may move"); }

    // Decode host-GPU path (1-row and multi-row speculative decode) after phase_complete(1) released prefill memory.
    {
        if (!provider->format) { fail("the lane must expose format API v5"); }
        const auto single_row_ref = [&](int expert, const float * x, float weight, int kind, bool quantize_activations) {
            std::vector<float> u, g, d, h(hidden), out(size_t(latent), 0.0f);
            const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
            multiply(GGML_TYPE_Q8_0, up[size_t(expert)].data(), hidden, latent, x, u, quantize_activations);
            multiply(GGML_TYPE_Q8_0, gate[size_t(expert)].data(), hidden, latent, x, g, quantize_activations);
            for (int i = 0; i < hidden; ++i) {
                if (kind == SSD_VRAM_ACTIVATION_SWIGLU) { h[i] = silu(g[i]) * u[i]; }
                else if (kind == SSD_VRAM_ACTIVATION_SWIGLU_CLAMP) { h[i] = silu(std::min(g[i], limit)) * std::clamp(u[i], -limit, limit); }
                else { h[i] = beta * std::tanh(g[i] / beta) / (1.0f + std::exp(-g[i])) * linear_beta * std::tanh(u[i] / linear_beta); }
            }
            multiply(GGML_TYPE_Q8_0, down[size_t(expert)].data(), latent, hidden, h.data(), d, quantize_activations);
            for (int i = 0; i < latent; ++i) { out[size_t(i)] = d[size_t(i)] * weight; }
            return out;
        };
        std::vector<int> dec_slots(experts, 7);
        if (provider->format->prepare(lane, requests.data(), experts, dec_slots.data(), error, sizeof(error))) { fail(error); }
        for (int s : dec_slots) { if (s != -1) { fail("decode prepare must return -1 slots on the graph lane"); } }
        const ssd_vram_activation dec_swiglu = { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f };
        if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &dec_swiglu, error, sizeof(error))) { fail(error); }
        if (!provider->host->available(lane)) {
            int accepted = 1;
            const char * base = weights.at(0);
            const ssd_vram_host_job job = { 0, 0.5f, { base, base + up_bytes, base + 2 * up_bytes } };
            if (provider->host->launch(lane, &job, 1, &accepted, error, sizeof(error)) || accepted != 0) {
                fail("unavailable decode host path must refuse jobs");
            }
            std::vector<float> sentinel(size_t(experts) * latent, 42.0f);
            if (provider->api->finish(lane, sentinel.data(), latent, error, sizeof(error))) { fail(error); }
            for (float v : sentinel) { if (v != 42.0f) { fail("refused decode host path modified contributions"); } }
            std::printf("DECODE_HOST_SKIP backend lacks zero-residency persistent host import\n");
        } else {
            // 1-row decode: copied (exercises sub-batching over 8 experts) and in-place, across all activations.
            const auto run_decode_one = [&](const ssd_vram_activation & act, const char * label, bool keep_odd_on_cpu) {
                if (provider->format->prepare(lane, requests.data(), experts, dec_slots.data(), error, sizeof(error))) { fail(error); }
                if (provider->format->launch(lane, input.data(), size_t(latent) * sizeof(float), &act, error, sizeof(error))) { fail(error); }
                std::vector<ssd_vram_host_job> jobs;
                std::vector<float> weights_one(experts);
                for (int e = 0; e < experts; ++e) {
                    weights_one[size_t(e)] = (e == 0) ? 1.0f : 0.15f * float(e + 1);
                    if (keep_odd_on_cpu && (e % 2 == 1)) { continue; }
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    jobs.push_back({ e, weights_one[size_t(e)], { base, base + up_bytes, base + 2 * up_bytes } });
                }
                int accepted = 0;
                if (provider->host->launch(lane, jobs.data(), int(jobs.size()), &accepted, error, sizeof(error)) || !accepted) {
                    fail("1-row decode host launch failed or refused");
                }
                const float sentinel_val = -123.5f;
                std::vector<float> contrib(size_t(experts) * latent, sentinel_val);
                if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
                std::vector<float> gpu_out, ref_f32, ref_q8;
                for (int e = 0; e < experts; ++e) {
                    const float * row = contrib.data() + size_t(e) * latent;
                    if (keep_odd_on_cpu && (e % 2 == 1)) {
                        for (int c = 0; c < latent; ++c) {
                            if (row[c] != sentinel_val) { fail("1-row decode overwrote CPU expert contribution"); }
                        }
                        continue;
                    }
                    gpu_out.insert(gpu_out.end(), row, row + latent);
                    const auto rf = single_row_ref(e, input.data(), weights_one[size_t(e)], act.kind, false);
                    const auto rq = single_row_ref(e, input.data(), weights_one[size_t(e)], act.kind, true);
                    ref_f32.insert(ref_f32.end(), rf.begin(), rf.end());
                    ref_q8.insert(ref_q8.end(), rq.begin(), rq.end());
                }
                compare_with(gpu_out, ref_f32, ref_q8, label);
            };
            // Finish the initial prepared/launched layer cleanly first.
            if (provider->api->finish(lane, nullptr, latent, error, sizeof(error))) { fail(error); }
            run_decode_one(dec_swiglu, "decode 1-row copied swiglu", false);
            const ssd_vram_activation dec_clamp = { SSD_VRAM_ACTIVATION_SWIGLU_CLAMP, 0.0f, 0.0f, limit };
            run_decode_one(dec_clamp, "decode 1-row copied clamp", true);
            const ssd_vram_activation dec_situ = { SSD_VRAM_ACTIVATION_SITU, beta, linear_beta, 0.0f };
            run_decode_one(dec_situ, "decode 1-row copied situ", false);

            // In-place registration (when supported by the driver) + multi-row speculative decode (4 rows, mixed
            // 1..4 routes/expert, duplicate expert on same input row, two separate host_launch batches, CPU-kept preserved).
            const bool registered = provider->host->register_host(lane, weights.data, weights.bytes, error, sizeof(error)) == 0;
            run_decode_one(dec_swiglu, registered ? "decode 1-row in-place swiglu" : "decode 1-row copied swiglu repeat", true);

            const std::vector<int32_t> m_req = { 0, 1, 2, 7,   0, 1, 3, 6,   0, 3, 3, 4,   0, 1, 2, 5 };
            const std::vector<int32_t> m_row = { 0, 0, 0, 0,   1, 1, 1, 1,   2, 2, 2, 2,   3, 3, 3, 3 };
            const std::vector<float>   m_w   = { 0.4f, 0.3f, 0.2f, 0.1f,  0.5f, 0.2f, 0.15f, 0.15f,
                                                 1.0f, 0.25f, 0.35f, 0.4f,  0.3f, 0.3f, 0.2f, 0.2f };
            // Experts 0 (4 rows), 1 (3 rows), 2 (2 rows), 3 (2 rows, 3 routes with duplicate on row 2), 4 (1 row), 5 (1 row)
            // run on GPU across two batches; experts 6 and 7 stay on CPU.
            for (int iter = 0; iter < 2; ++iter) {
                if (provider->format->prepare_rows(lane, requests.data(), experts, 4, dec_slots.data(), error, sizeof(error))) { fail(error); }
                if (provider->format->launch_rows(lane, input.data(), size_t(latent) * sizeof(float),
                        m_req.data(), m_row.data(), m_w.data(), int(m_req.size()), &dec_swiglu, error, sizeof(error))) { fail(error); }
                std::vector<ssd_vram_host_job> b1, b2;
                for (int e : { 0, 1, 2, 3 }) {
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    b1.push_back({ e, 1.0f, { base, base + up_bytes, base + 2 * up_bytes } });
                }
                for (int e : { 4, 5 }) {
                    const char * base = weights.at(size_t(e) * expert_bytes);
                    b2.push_back({ e, 1.0f, { base, base + up_bytes, base + 2 * up_bytes } });
                }
                int accepted = 0;
                if (provider->host->launch(lane, b1.data(), int(b1.size()), &accepted, error, sizeof(error)) || !accepted) {
                    fail("multi-row decode batch 1 launch failed");
                }
                if (provider->host->launch(lane, b2.data(), int(b2.size()), &accepted, error, sizeof(error)) || !accepted) {
                    fail("multi-row decode batch 2 launch failed");
                }
                const float sentinel_val = 77.25f;
                std::vector<float> contrib(m_req.size() * size_t(latent), sentinel_val);
                if (provider->api->finish(lane, contrib.data(), latent, error, sizeof(error))) { fail(error); }
                std::vector<float> gpu_out, ref_f32, ref_q8;
                for (size_t k = 0; k < m_req.size(); ++k) {
                    const int e = m_req[k];
                    const float * row = contrib.data() + k * size_t(latent);
                    if (e == 6 || e == 7) {
                        for (int c = 0; c < latent; ++c) {
                            if (row[c] != sentinel_val) { fail("multi-row decode overwrote CPU route contribution"); }
                        }
                        continue;
                    }
                    gpu_out.insert(gpu_out.end(), row, row + latent);
                    const float * x = input.data() + size_t(m_row[k]) * latent;
                    const auto rf = single_row_ref(e, x, m_w[k], SSD_VRAM_ACTIVATION_SWIGLU, false);
                    const auto rq = single_row_ref(e, x, m_w[k], SSD_VRAM_ACTIVATION_SWIGLU, true);
                    ref_f32.insert(ref_f32.end(), rf.begin(), rf.end());
                    ref_q8.insert(ref_q8.end(), rq.begin(), rq.end());
                }
                if (iter == 1) { compare_with(gpu_out, ref_f32, ref_q8, "decode 4-row in-place multi-batch"); }
            }
            ssd_vram_host_costs dec_costs = {};
            provider->host->costs2(lane, &dec_costs);
            double res_us = -1.0, host_us = -1.0;
            provider->host->costs(lane, &res_us, &host_us);
            if (dec_costs.host_call_us < 0.0 || !(dec_costs.host_expert_us > 0.0) || !(host_us > 0.0)) {
                fail("decode host costs must report positive measured timing");
            }
            if (provider->prefill->transient_available(lane)) {
                fail("decode working memory must not mark prefill pass ready");
            }
            if (registered && provider->host->unregister_host(lane, weights.data, error, sizeof(error))) { fail(error); }
            std::printf("DECODE_HOST_PASS call_us=%.1f expert_us=%.1f in_place=%d\n",
                dec_costs.host_call_us, dec_costs.host_expert_us, int(registered));
        }
    }
    provider->api->destroy(lane);

    // Layers of three formats in a pass, the declared layout's: layer 0 of a type this device
    // does not multiply, layer 1 with a Q4_0 down, layer 2 with the larger Q8_0 one (the experts above). As the sink does,
    // each layer's pass memory is reserved before the layer is prepared, the previous layer's format still the prepared
    // one: a layer the device runs right after one it does not has the lane, and the larger layer after the smaller
    // fits the memory reserved then.
    {
        // a weight type the device refuses to multiply, by its own answer
        ggml_type refused = GGML_TYPE_COUNT;
        for (ggml_type type : { GGML_TYPE_I32, GGML_TYPE_I16, GGML_TYPE_I8, GGML_TYPE_I64, GGML_TYPE_F64 }) {
            ggml_init_params params{ ggml_tensor_overhead() * 4, nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * product = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, type, latent, hidden),
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 2));
            const bool runs = ggml_backend_dev_supports_op(device, product);
            ggml_free(ctx);
            if (!runs) { refused = type; break; }
        }
        if (refused == GGML_TYPE_COUNT) { std::printf("the device multiplies every integer weight type: layer 0 runs too\n"); }
        const ggml_type unrun = refused == GGML_TYPE_COUNT ? GGML_TYPE_Q8_0 : refused;
        const size_t small_down = ggml_row_size(GGML_TYPE_Q4_0, hidden) * latent, small_bytes = 2 * up_bytes + small_down;
        memory small(experts * small_bytes);
        std::vector<std::vector<float>> small_down_rows(experts);
        for (int e = 0; e < experts; ++e) {
            char * base = small.at(size_t(e) * small_bytes);
            std::memcpy(base, weights.at(size_t(e) * expert_bytes), 2 * up_bytes); // the same up and gate
            const auto values = normal(size_t(latent) * hidden, 400 + e);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, values.data(), base + 2 * up_bytes, 0, latent, hidden, nullptr);
            small_down_rows[e].resize(values.size());
            for (int row = 0; row < latent; ++row) {
                dequantize_row_q4_0(reinterpret_cast<const block_q4_0 *>(base + 2 * up_bytes + size_t(row) * ggml_row_size(GGML_TYPE_Q4_0, hidden)),
                    small_down_rows[e].data() + size_t(row) * hidden, hidden);
            }
        }
        const auto small_expected = swiglu_rows(up, gate, small_down_rows, input, routes, route_weights, false, GGML_TYPE_Q4_0);
        const auto small_expected_q8 = swiglu_rows(up, gate, small_down_rows, input, routes, route_weights, true, GGML_TYPE_Q4_0);
        void * mixed = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!mixed) { fail(error); }
        const int32_t up_types[] = { unrun, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };
        const int32_t down_types[] = { unrun, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
        const declared_layout three(latent, hidden, experts, { { up_types[0], up_types[0], down_types[0] },
            { up_types[1], up_types[1], down_types[1] }, { up_types[2], up_types[2], down_types[2] } });
        if (provider->api->declare(mixed, &three.c, error, sizeof(error))) { fail(error); }
        options = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
        // the sink's order for one layer: the pass reserved, the layer prepared, its lane read; true: the lane takes it
        const auto prepare_layer = [&](int layer) {
            for (auto & r : requests) { r.layer = layer; }
            if (provider->elastic->reserve_accumulate(mixed, tokens, error, sizeof(error))) { fail(error); }
            if (provider->prefill->prepare(mixed, requests.data(), experts, slots.data(), error, sizeof(error))) { fail(error); }
            ssd_vram_prefill_lane layer_lane = {};
            provider->prefill->lane(mixed, &layer_lane);
            const bool taken = layer_lane.engine == SSD_VRAM_PREFILL_ENGINE_BATCHED;
            if (taken != (provider->prefill->transient_available(mixed) != 0)) {
                fail("a layer's lane and its pass memory disagree");
            }
            return taken;
        };
        const auto run_layer = [&](const memory & set, size_t set_bytes, std::vector<float> & output) {
            std::vector<ssd_vram_prefill_transient> transient(experts);
            for (int e = 0; e < experts; ++e) {
                const char * base = set.at(size_t(e) * set_bytes);
                transient[e] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, { base, base + up_bytes, base + 2 * up_bytes }, nullptr, nullptr };
            }
            output.assign(size_t(tokens) * latent, 0.0f);
            ssd_vram_prefill_stats layer_stats = {};
            if (provider->prefill->launch(mixed, input.data(), size_t(latent) * sizeof(float), routes.data(), route_weights.data(),
                    nslots, tokens, transient.data(), experts, &options, error, sizeof(error))) { fail(error); }
            if (provider->prefill->finish(mixed, output.data(), latent, &layer_stats, error, sizeof(error))) { fail(error); }
            if (layer_stats.ssd_transient_experts != experts) { fail("an expert of a layer was not computed"); }
        };
        if (prepare_layer(0) != (refused == GGML_TYPE_COUNT)) { fail("the lane took a layer of a type the device refuses"); }
        if (!prepare_layer(1)) { fail("the layer after one the device cannot run did not get the lane"); }
        run_layer(small, small_bytes, output);
        compare_with(output, small_expected, small_expected_q8, "layer of the smaller format");
        if (!prepare_layer(2)) { fail("the layer of the larger format did not get the lane"); }
        run_layer(weights, expert_bytes, output);
        compare_with(output, expected, expected_q8, "layer of the larger format after the smaller");
        if (provider->elastic->phase_complete(mixed, 1, error, sizeof(error))) { fail(error); }
        provider->api->destroy(mixed);
    }
    // Real-device sub-aligned weight binding (BF16, F16, F32 at +32/+96/+160 byte offsets inside a registered host
    // range): verifies both small-row (mul_mat_vec) and large-row (mul_mm) dispatches produce bitwise-identical
    // outputs against 4096-byte-aligned reference weights.
    for (ggml_type wtype : { GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32 }) {
        void * sub_lane = provider->settings->create(nullptr, &services, error, sizeof(error));
        if (!sub_lane) { fail(error); }
        const declared_layout lay(latent, hidden, 2, { { wtype, wtype, wtype } });
        if (provider->api->declare(sub_lane, &lay.c, error, sizeof(error))) { fail(error); }
        std::vector<ssd_vram_request> reqs(2);
        std::vector<int> sl(2, -1);
        if (provider->elastic->reserve_accumulate(sub_lane, tokens, error, sizeof(error))) { fail(error); }
        if (provider->prefill->prepare(sub_lane, reqs.data(), 2, sl.data(), error, sizeof(error))) { fail(error); }
        ssd_vram_prefill_lane sub_info = {};
        provider->prefill->lane(sub_lane, &sub_info);
        if (sub_info.engine != SSD_VRAM_PREFILL_ENGINE_BATCHED || !provider->prefill->transient_available(sub_lane)) {
            provider->api->destroy(sub_lane);
            continue;
        }
        const size_t role_b[3] = {
            ggml_row_size(wtype, latent) * size_t(hidden),
            ggml_row_size(wtype, latent) * size_t(hidden),
            ggml_row_size(wtype, hidden) * size_t(latent),
        };
        const size_t max_role = std::max({ role_b[0], role_b[1], role_b[2] });
        const size_t stride_a = ((max_role + 4095) & ~size_t(4095));
        const size_t stride_m = ((max_role + 255) & ~size_t(255)) + 256;
        memory buf_a(6 * stride_a);
        memory buf_m(6 * stride_m);
        std::memset(buf_m.data, 0x7f, buf_m.bytes);
        const size_t shifts[3] = { 32, 96, 160 };
        std::vector<ssd_vram_prefill_transient> tr_a(2), tr_m(2);
        for (int e = 0; e < 2; ++e) {
            tr_a[e] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, {}, nullptr, nullptr };
            tr_m[e] = { e, SSD_VRAM_PREFILL_TRANSIENT_RAM, {}, nullptr, nullptr };
            for (int r = 0; r < 3; ++r) {
                const int rows = r == 2 ? latent : hidden;
                const int cols = r == 2 ? hidden : latent;
                const auto src = normal(size_t(rows) * size_t(cols), 1200u + unsigned(e * 3 + r));
                char * da = buf_a.at((size_t(e) * 3 + size_t(r)) * stride_a);
                char * dm = buf_m.at((size_t(e) * 3 + size_t(r)) * stride_m + shifts[r]);
                if (wtype == GGML_TYPE_F32) {
                    std::memcpy(da, src.data(), role_b[r]);
                } else {
                    ggml_quantize_chunk(wtype, src.data(), da, 0, rows, cols, nullptr);
                }
                std::memcpy(dm, da, role_b[r]);
                tr_a[e].role[r] = da;
                tr_m[e].role[r] = dm;
            }
        }
        const bool registered = provider->host->register_host(sub_lane, buf_m.data, buf_m.bytes, error, sizeof(error)) == 0;
        // Expert 0 gets 3 rows (exercises mul_mat_vec), expert 1 gets 32 rows (exercises mul_mm).
        std::vector<int32_t> rt(size_t(tokens), -1);
        std::vector<float> rw(size_t(tokens), 0.75f);
        for (int t = 0; t < 3; ++t) { rt[size_t(t)] = 0; }
        for (int t = 3; t < 35; ++t) { rt[size_t(t)] = 1; }
        ssd_vram_prefill_launch sub_opt = { { SSD_VRAM_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f }, nullptr, 0.0f, 1 };
        std::vector<float> out_a(size_t(tokens) * latent, 0.0f), out_m(size_t(tokens) * latent, 0.0f);
        ssd_vram_prefill_stats sub_st = {};
        if (provider->prefill->launch(sub_lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                tr_a.data(), 2, &sub_opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(sub_lane, out_a.data(), latent, &sub_st, error, sizeof(error))) { fail(error); }
        if (provider->prefill->launch(sub_lane, input.data(), size_t(latent) * sizeof(float), rt.data(), rw.data(), 1, tokens,
                tr_m.data(), 2, &sub_opt, error, sizeof(error))) { fail(error); }
        if (provider->prefill->finish(sub_lane, out_m.data(), latent, &sub_st, error, sizeof(error))) { fail(error); }
        if (out_a != out_m) {
            std::fprintf(stderr, "test-graph-lane: sub-aligned %s weights diverged from aligned reference\n", ggml_type_name(wtype));
            std::exit(1);
        }
        if (registered && provider->host->unregister_host(sub_lane, buf_m.data, error, sizeof(error))) { fail(error); }
        if (provider->elastic->phase_complete(sub_lane, 1, error, sizeof(error))) { fail(error); }
        provider->api->destroy(sub_lane);
        std::printf("SUBALIGN_%s_PASS registered=%d\n", ggml_type_name(wtype), int(registered));
    }
    ungated_relu_sqr_suite(*provider, services, "device");
    std::printf("GRAPH_LANE_PASS\n");
    return 0;
}
