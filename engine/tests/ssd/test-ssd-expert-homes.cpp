// SPDX-License-Identifier: Apache-2.0
// Unit tests for llama_expert_homes: eligibility filtering, contiguous prefix holding across
// both host-accessible unified GPUs and discrete GPUs, direct I/O and host-copy payload parity,
// tail-first elastic eviction with device/unified filters, allocation-failure rollback, and
// destructor pointer restoration.
#include "ssd/expert-homes.h"
#include "ggml-ssd/place/runtime-policy.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct mock_buf_ctx {
    std::vector<uint8_t> storage;
    std::atomic<int> * live_buffers = nullptr;
};

struct mock_gpu_state {
    const char * name = "MOCK_GPU";
    bool unified = false;
    bool host_accessible = false;
    int fail_after_allocs = -1; // >= 0: fail alloc once alloc_count reaches this
    int alloc_count = 0;
    std::atomic<int> live_buffers{0};
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};
};

static bool mock_shares_host_memory(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st && st->unified;
}

static bool mock_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    return st && st->host_accessible;
}

static const char * mock_reg_get_name(ggml_backend_reg_t reg) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    return st ? st->name : "MOCK";
}
static size_t mock_reg_get_device_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_get_device(ggml_backend_reg_t reg, size_t) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    return &st->dev;
}
static void * mock_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    if (std::strcmp(name, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
        return reinterpret_cast<void *>(&mock_shares_host_memory);
    }
    if (std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return reinterpret_cast<void *>(&mock_buft_is_host_accessible);
    }
    return nullptr;
}

static const char * mock_dev_get_name(ggml_backend_dev_t dev) {
    return static_cast<mock_gpu_state *>(dev->context)->name;
}
static const char * mock_dev_get_desc(ggml_backend_dev_t dev) { return mock_dev_get_name(dev); }
static void mock_dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = 16ULL << 30;
    *total = 16ULL << 30;
}
static enum ggml_backend_dev_type mock_dev_get_type(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->unified ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}
static ggml_backend_buffer_type_t mock_dev_get_buft(ggml_backend_dev_t dev) {
    return &static_cast<mock_gpu_state *>(dev->context)->buft;
}

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    if (ctx) {
        if (ctx->live_buffers) {
            ctx->live_buffers->fetch_sub(1, std::memory_order_relaxed);
        }
        delete ctx;
    }
}
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    return ctx->storage.data();
}
static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}
static void mock_buf_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}
static void mock_buf_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}
static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}
static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    std::memset(ctx->storage.data(), value, ctx->storage.size());
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<mock_gpu_state *>(buft->context)->name;
}
static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    if (st->fail_after_allocs >= 0 && st->alloc_count >= st->fail_after_allocs) {
        return nullptr;
    }
    ++st->alloc_count;
    auto * ctx = new mock_buf_ctx();
    ctx->storage.resize(size, 0);
    ctx->live_buffers = &st->live_buffers;
    st->live_buffers.fetch_add(1, std::memory_order_relaxed);
    ggml_backend_buffer_i iface{};
    iface.free_buffer = mock_buf_free;
    iface.get_base = mock_buf_get_base;
    iface.init_tensor = mock_buf_init_tensor;
    iface.memset_tensor = mock_buf_memset_tensor;
    iface.set_tensor = mock_buf_set_tensor;
    iface.get_tensor = mock_buf_get_tensor;
    iface.clear = mock_buf_clear;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
}
static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t) { return 64; }
static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
}
static bool mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }

void init_mock_gpu(mock_gpu_state & st, const char * name, bool unified, bool host_accessible) {
    st.name = name;
    st.unified = unified;
    st.host_accessible = host_accessible;
    st.fail_after_allocs = -1;
    st.alloc_count = 0;

    st.reg = {};
    st.reg.api_version = GGML_BACKEND_API_VERSION;
    st.reg.iface.get_name = mock_reg_get_name;
    st.reg.iface.get_device_count = mock_reg_get_device_count;
    st.reg.iface.get_device = mock_reg_get_device;
    st.reg.iface.get_proc_address = mock_reg_get_proc_address;
    st.reg.context = &st;

    st.dev = {};
    st.dev.iface.get_name = mock_dev_get_name;
    st.dev.iface.get_description = mock_dev_get_desc;
    st.dev.iface.get_memory = mock_dev_get_memory;
    st.dev.iface.get_type = mock_dev_get_type;
    st.dev.iface.get_buffer_type = mock_dev_get_buft;
    st.dev.reg = &st.reg;
    st.dev.context = &st;

    st.buft = {};
    st.buft.iface.get_name = mock_buft_get_name;
    st.buft.iface.alloc_buffer = mock_buft_alloc;
    st.buft.iface.get_alignment = mock_buft_get_alignment;
    st.buft.iface.get_alloc_size = mock_buft_get_alloc_size;
    st.buft.iface.is_host = mock_buft_is_host;
    st.buft.device = &st.dev;
    st.buft.context = &st;
}

struct host_tensor_fixture {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<void *> orig_data;

    host_tensor_fixture(int n_layers, int tensors_per_layer, int64_t ne0, int64_t ne1) {
        const size_t n = size_t(n_layers) * size_t(tensors_per_layer);
        ggml_init_params p{ ggml_tensor_overhead() * (n + 4), nullptr, true };
        ctx = ggml_init(p);
        require(ctx != nullptr, "ggml_init failed");
        for (size_t i = 0; i < n; ++i) {
            tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1));
        }
        host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(host_buf != nullptr, "host buffer allocation failed");
        orig_data.resize(n);
        for (size_t i = 0; i < n; ++i) {
            orig_data[i] = tensors[i]->data;
            auto * bytes = static_cast<uint8_t *>(tensors[i]->data);
            const size_t sz = ggml_nbytes(tensors[i]);
            for (size_t b = 0; b < sz; ++b) {
                bytes[b] = static_cast<uint8_t>((i * 37 + b * 13 + 7) & 0xff);
            }
        }
    }

    ~host_tensor_fixture() {
        if (host_buf) { ggml_backend_buffer_free(host_buf); }
        if (ctx) { ggml_free(ctx); }
    }
};

struct temp_weights_file {
    std::filesystem::path path;
    std::vector<size_t> offsets;

    temp_weights_file(const std::string & tag, const std::vector<ggml_tensor *> & tensors) {
        path = std::filesystem::temp_directory_path() / ("chelaserver-expert-homes-" + tag + ".bin");
        std::FILE * f = std::fopen(path.string().c_str(), "wb");
        require(f != nullptr, "failed to create temp weights file");
        // Deliberately start at a non-4K-aligned offset (32 bytes, like GGUF) to test unaligned direct I/O spans.
        std::vector<uint8_t> pad(32, 0xA5);
        require(std::fwrite(pad.data(), 1, pad.size(), f) == pad.size(), "fwrite header failed");
        size_t off = pad.size();
        for (auto * t : tensors) {
            offsets.push_back(off);
            const size_t sz = ggml_nbytes(t);
            require(std::fwrite(t->data, 1, sz, f) == sz, "fwrite tensor failed");
            off += sz;
        }
        std::fclose(f);
    }

    ~temp_weights_file() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void verify_tensor_bytes(const ggml_tensor * t, const void * expected) {
    const size_t sz = ggml_nbytes(t);
    std::vector<uint8_t> actual(sz, 0);
    ggml_backend_tensor_get(t, actual.data(), 0, sz);
    require(std::memcmp(actual.data(), expected, sz) == 0, "tensor payload mismatch on device");
}

void test_full_fit_and_elastic_eviction(bool unified, bool host_accessible, bool with_file) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, unified ? "MOCK_UMA" : "MOCK_DISCRETE", unified, host_accessible);

    constexpr int n_layers = 4;
    constexpr int per_layer = 3; // up, gate, down
    host_tensor_fixture fix(n_layers, per_layer, 64, 32); // 8 KiB each, 24 KiB per layer
    std::unique_ptr<temp_weights_file> file;
    if (with_file) {
        file = std::make_unique<temp_weights_file>(
            std::string(unified ? "uma-" : "disc-") + (host_accessible ? "ha" : "noha"),
            fix.tensors);
    }

    int drop_calls = 0;
    {
        llama_expert_homes homes;
        if (file) {
            homes.add_file(file->path.string());
        }
        for (int il = 0; il < n_layers; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                homes.add_tensor(il, &gpu.buft, fix.tensors[idx],
                    file ? 0u : UINT32_MAX, file ? file->offsets[idx] : 0);
            }
        }
        homes.set_drop_pages([&](const void *, size_t) { ++drop_calls; });
        homes.finish();

        require(homes.total_layers() == n_layers, "total_layers mismatch");
        require(homes.eligible_layers() == n_layers, "eligible_layers mismatch");
        require(homes.held_layers() == 0 && !homes.all_held(), "initial held state wrong");
        require(homes.generation() == 0, "initial generation wrong");

        const size_t layer_bytes = homes.next_bytes();
        require(layer_bytes >= 3 * 8192, "layer_bytes too small");
        require(homes.total_bytes() == layer_bytes * n_layers, "total_bytes mismatch");
        for (size_t i = 0; i < size_t(n_layers); ++i) {
            require(homes.order_layer_bytes(i) == layer_bytes, "order_layer_bytes mismatch");
            require(homes.order_layer_dev(i) == &gpu.dev, "order_layer_dev mismatch");
            require(homes.order_layer_id(i) == int(i), "order_layer_id mismatch");
        }
        require(homes.order_layer_bytes(n_layers) == 0 &&
                homes.order_layer_dev(n_layers) == nullptr &&
                homes.order_layer_id(n_layers) == -1,
                "out-of-bounds order_layer_* accessors mismatch");

        // Plan hold for 2 layers via dev budget.
        std::map<ggml_backend_dev_t, size_t> budget = { { &gpu.dev, layer_bytes * 2 } };
        size_t planned_unified = 0;
        const size_t planned = homes.plan_hold(budget, SIZE_MAX, n_layers, &planned_unified);
        require(planned == 2, "plan_hold should select 2 layers");
        require(planned_unified == (unified ? layer_bytes * 2 : 0), "planned_unified mismatch");

        // Hold first 2 layers.
        const size_t held1 = homes.hold_to(2);
        require(held1 == layer_bytes * 2, "hold_to(2) bytes mismatch");
        require(homes.held_layers() == 2 && !homes.all_held(), "held_layers after hold_to(2)");
        require(homes.is_held(0) && homes.is_held(1) && !homes.is_held(2) && !homes.is_held(3), "prefix mask wrong");
        require(homes.generation() == 1, "generation should increment to 1");
        require(drop_calls == 2 * per_layer, "drop_pages count mismatch");
        require(gpu.live_buffers.load() == 2, "expected 2 live GPU buffers");

        for (int il = 0; il < 2; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                require(fix.tensors[idx]->buffer != fix.host_buf, "held tensor should point to device buffer");
                verify_tensor_bytes(fix.tensors[idx], fix.orig_data[idx]);
            }
        }
        for (int il = 2; il < n_layers; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
                    "unheld tensor should stay on host");
            }
        }

        // Hold remaining layers -> all_held().
        const size_t held2 = homes.hold_to(n_layers);
        require(held2 == layer_bytes * 2, "hold_to(4) delta bytes mismatch");
        require(homes.all_held() && homes.held_layers() == n_layers, "all_held should be true");
        require(homes.held_unified_bytes() == (unified ? layer_bytes * n_layers : 0), "held_unified_bytes mismatch");
        require(homes.generation() == 2, "generation should increment to 2");
        require(gpu.live_buffers.load() == n_layers, "expected 4 live GPU buffers");

        for (size_t idx = 0; idx < fix.tensors.size(); ++idx) {
            verify_tensor_bytes(fix.tensors[idx], fix.orig_data[idx]);
        }

        // If discrete, unified_only give_back must be a no-op.
        if (!unified) {
            const size_t noop = homes.give_back(nullptr, layer_bytes, /*unified_only=*/true);
            require(noop == 0 && homes.all_held() && homes.generation() == 2,
                "unified_only give_back must not evict discrete GPU layers");
        }

        // Evict 1 layer from tail (layer 3).
        const size_t evicted1 = homes.give_back(&gpu.dev, 1, unified);
        require(evicted1 == layer_bytes, "should evict exactly 1 tail layer");
        require(homes.held_layers() == 3 && !homes.all_held(), "held_layers after tail eviction");
        require(homes.is_held(0) && homes.is_held(1) && homes.is_held(2) && !homes.is_held(3),
            "tail-first eviction order violated");
        require(homes.generation() == 3, "generation should increment to 3");
        require(gpu.live_buffers.load() == 3, "expected 3 live GPU buffers after evicting 1");
        for (int r = 0; r < per_layer; ++r) {
            const size_t idx = size_t(3 * per_layer + r);
            require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
                "evicted layer tensor was not restored to host");
        }

        // Re-promote layer 3 back to full fit.
        const size_t held3 = homes.hold_to(n_layers);
        require(held3 == layer_bytes && homes.all_held() && homes.generation() == 4, "re-promotion failed");
        verify_tensor_bytes(fix.tensors[3 * per_layer], fix.orig_data[3 * per_layer]);
    }

    // Destructor must restore all tensors to host buffers and free all GPU buffers.
    require(gpu.live_buffers.load() == 0, "destructor leaked GPU buffers");
    for (size_t idx = 0; idx < fix.tensors.size(); ++idx) {
        require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
            "destructor did not restore tensor to host");
    }
}

void test_eligibility_and_alloc_failure() {
    mock_gpu_state gpu0, gpu1;
    init_mock_gpu(gpu0, "MOCK_GPU0", false, false);
    init_mock_gpu(gpu1, "MOCK_GPU1", true, true);

    // 4 layers:
    //   layer 0: eligible on gpu0
    //   layer 1: ineligible (one tensor has host/null buft)
    //   layer 2: ineligible (mixed bufts across tensors)
    //   layer 3: eligible on gpu1 (unified)
    host_tensor_fixture fix(4, 2, 32, 16);

    llama_expert_homes homes;
    homes.add_tensor(0, &gpu0.buft, fix.tensors[0]);
    homes.add_tensor(0, &gpu0.buft, fix.tensors[1]);

    homes.add_tensor(1, &gpu0.buft, fix.tensors[2]);
    homes.add_tensor(1, ggml_backend_cpu_buffer_type(), fix.tensors[3]); // host buft -> layer 1 ineligible

    homes.add_tensor(2, &gpu0.buft, fix.tensors[4]);
    homes.add_tensor(2, &gpu1.buft, fix.tensors[5]); // mixed devices -> layer 2 ineligible

    homes.add_tensor(3, &gpu1.buft, fix.tensors[6]);
    homes.add_tensor(3, &gpu1.buft, fix.tensors[7]);

    homes.finish();
    require(homes.total_layers() == 4, "total_layers should include ineligible layers");
    require(homes.eligible_layers() == 2, "only layers 0 and 3 should be eligible");
    require(homes.devices().size() == 2, "should track both eligible devices");

    // Hold both eligible layers: all_held() must remain false because layers 1 & 2 are ineligible!
    const size_t held = homes.hold_to(2);
    require(held == homes.total_bytes(), "held bytes should match eligible total");
    require(homes.held_layers() == 2 && !homes.all_held(), "all_held must be false when ineligible layers exist");
    require(homes.is_held(0) && !homes.is_held(1) && !homes.is_held(2) && homes.is_held(3), "held mask wrong");
    require(homes.held_bytes_on(&gpu0.dev) > 0 && homes.held_bytes_on(&gpu1.dev) > 0, "per-dev held bytes wrong");
    require(homes.held_unified_bytes() == homes.held_bytes_on(&gpu1.dev), "held_unified_bytes wrong");

    // unified_only eviction peels tail layer 3 (gpu1) without touching layer 0 (gpu0).
    const size_t evicted = homes.give_back(nullptr, 1, /*unified_only=*/true);
    require(evicted == homes.total_bytes_on(&gpu1.dev), "unified_only should evict layer 3");
    require(homes.is_held(0) && !homes.is_held(3), "layer 0 should stay held");
    require(homes.held_unified_bytes() == 0, "held_unified_bytes should be 0");

    // Allocation failure on re-holding layer 3 leaves state unchanged with zero buffer leaks.
    gpu1.fail_after_allocs = gpu1.alloc_count;
    const uint64_t gen_before = homes.generation();
    const size_t failed_hold = homes.hold_to(2);
    require(failed_hold == 0 && homes.held_layers() == 1 && homes.generation() == gen_before,
        "failed alloc should be a clean no-op");
    require(fix.tensors[6]->buffer == fix.host_buf && fix.tensors[6]->data == fix.orig_data[6],
        "failed alloc must keep tensor on host");
}

void test_uma_coverage_preserving_homing() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // 1. 4-bit full-fit (19.3 GiB total / 33 GiB host budget): all 41 layers homed.
    {
        std::vector<uint64_t> q4(41, 480 * MiB);
        q4[40] = 560 * MiB; // total ~19.3 GiB
        const size_t k = ssd::place::uma_homing_prefix(q4, 33 * GiB, 41);
        require(k == 41, "4-bit full-fit must home all 41/41 layers");
    }

    // 2. 8-bit near-fit (layers 0..39 = 31.87 GiB, layer 40 MTP = 1.50 GiB -> total 33.38 GiB,
    //    host budget = 33.06 GiB): K = 40/41 because R(40) = 1.19 GiB >= 0.70 * 1.50 GiB (1.05 GiB).
    {
        const uint64_t main_layer = uint64_t(31.87 * double(GiB)) / 40;
        const uint64_t mtp_layer  = uint64_t(1.50 * double(GiB));
        std::vector<uint64_t> q8(41, main_layer);
        q8[40] = mtp_layer;
        const uint64_t b_host = uint64_t(33.06 * double(GiB));
        const size_t k = ssd::place::uma_homing_prefix(q8, b_host, 40);
        require(k == 40, "8-bit near-fit must home 40/41 layers leaving ~79% RAM cache coverage for layer 40");
        // Verify that if residual drops below 70% of layer 40 (e.g. host budget = 32.80 GiB -> R(40) = 0.93 GiB < 1.05),
        // prefix smoothly steps down to preserve >= 70% coverage on the unheld tail.
        const uint64_t tighter = uint64_t(32.80 * double(GiB));
        const size_t k_tight = ssd::place::uma_homing_prefix(q8, tighter, 40);
        require(k_tight > 0 && k_tight < 40, "tighter 8-bit budget should step down smoothly below 40");
        uint64_t added = 0, total = 0;
        for (size_t i = 0; i < q8.size(); ++i) {
            total += q8[i];
            if (i < k_tight) { added += q8[i]; }
        }
        require(double(tighter - added) >= 0.70 * double(total - added),
            "stepped-down 8-bit prefix must still satisfy >= 70% tail coverage");
    }

    // 3. 16-bit SSD-spilled (61.5 GiB total / 32.5 GiB host budget = 52.8% < 70%): K = 0/41.
    {
        std::vector<uint64_t> f16(41, uint64_t(1.50 * double(GiB)));
        const uint64_t b_host = uint64_t(32.50 * double(GiB));
        const size_t k = ssd::place::uma_homing_prefix(f16, b_host, 21);
        require(k == 0, "16-bit SSD-spilled (52.8% < 70%) must home 0/41 layers");
    }

    // 4. End-to-end integration with llama_expert_homes::plan_hold on a heterogeneous 5-layer UMA model:
    //    layers 0..3 = 24 KiB each (96 KiB), layer 4 = 48 KiB (total 144 KiB), host budget = 136 KiB -> K = 4/5
    //    (residual 40 KiB / 48 KiB = 83.3% >= 70%), while host budget = 80 KiB (55.6% < 70%) -> K = 0/5.
    {
        mock_gpu_state uma;
        init_mock_gpu(uma, "MOCK_UMA_ELASTIC", /*unified=*/true, /*host_accessible=*/true);
        ggml_init_params p{ ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        require(ctx != nullptr, "ggml_init failed");
        std::vector<ggml_tensor *> ts;
        for (int il = 0; il < 4; ++il) { ts.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 96)); } // 24 KiB
        ts.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 192)); // 48 KiB
        ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(hbuf != nullptr, "host alloc failed");

        llama_expert_homes homes;
        for (int il = 0; il < 5; ++il) { homes.add_tensor(il, &uma.buft, ts[size_t(il)]); }
        homes.finish();
        require(homes.eligible_layers() == 5, "expected 5 eligible layers");

        std::map<ggml_backend_dev_t, size_t> unlimited = { { &uma.dev, SIZE_MAX } };
        std::vector<uint64_t> layer_bytes;
        size_t prev = 0;
        for (size_t k = 1; k <= 5; ++k) {
            size_t cum = 0;
            (void) homes.plan_hold(unlimited, SIZE_MAX, k, &cum);
            layer_bytes.push_back(uint64_t(cum - prev));
            prev = cum;
        }
        const size_t total = homes.unheld_unified_bytes();
        const size_t near_budget = total - layer_bytes[4] / 6; // fits 4 layers, leaves 5/6 = 83.3% of layer 4
        std::map<ggml_backend_dev_t, size_t> near_dev = { { &uma.dev, near_budget } };
        const size_t max_fit = homes.plan_hold(near_dev, SIZE_MAX, 5, nullptr);
        require(max_fit == 4, "plan_hold should fit 4 layers under near_budget");
        const size_t add_near = ssd::place::uma_homing_prefix(layer_bytes, near_budget, max_fit);
        require(add_near == 4, "near-fit UMA model must hold 4/5 layers");

        const size_t spill_budget = total / 2; // 50% < 70%
        std::map<ggml_backend_dev_t, size_t> spill_dev = { { &uma.dev, spill_budget } };
        const size_t spill_fit = homes.plan_hold(spill_dev, SIZE_MAX, 5, nullptr);
        const size_t add_spill = ssd::place::uma_homing_prefix(layer_bytes, spill_budget, spill_fit);
        require(add_spill == 0, "SSD-spilled UMA model must hold 0/5 layers");

        ggml_backend_buffer_free(hbuf);
        ggml_free(ctx);
    }
}

void test_discrete_tier_partial_homing() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;
    constexpr uint64_t safety = 512 * MiB;
    constexpr uint64_t driver_margin = 64 * MiB;
    constexpr uint64_t tier_bonus = safety - driver_margin; // 448 MiB
    constexpr uint64_t est_expert = 4 * MiB;

    auto make_q4_layers = [&](size_t n_trunk, uint64_t trunk_b, size_t n_draft, uint64_t draft_b) {
        std::vector<ssd::place::discrete_homing_layer> layers;
        layers.reserve(n_trunk + n_draft);
        for (size_t i = 0; i < n_trunk; ++i) { layers.push_back({ trunk_b, 0, false }); }
        for (size_t i = 0; i < n_draft; ++i) { layers.push_back({ draft_b, 0, true }); }
        return layers;
    };

    // 1. Discrete near-fit 40/41 via VRAM tier coverage rule (blk.0..39 = 480 MiB, blk.40 MTP = 528 MiB):
    //    dev_avail = 19,232 MiB fits 40 layers (19,200 MiB); tier_budget = 19,232 + 448 = 19,680 MiB
    //    leaves 480 MiB for blk.40 (90.9% >= 70%). Allowed in both normal mode and probe_mode!
    {
        const auto q4 = make_q4_layers(40, 480 * MiB, 1, 528 * MiB);
        const uint64_t avail = 19232 * MiB;
        const auto p = ssd::place::discrete_tier_homing_prefix(
            q4, { avail }, { avail + tier_bonus }, UINT64_MAX, /*host_ram=*/0, 0.70, 0, est_expert, false);
        require(p.add == 40 && !p.mtp_tail_rule && p.tail_bytes == 528 * MiB && p.tier_residual_bytes == 480 * MiB,
            "discrete near-fit 40/41 must hold 40 layers via coverage rule");

        const auto p_probe = ssd::place::discrete_tier_homing_prefix(
            q4, { avail }, { avail + tier_bonus }, UINT64_MAX, /*host_ram=*/0, 0.70, 0, est_expert, true);
        require(p_probe.add == 40 && !p_probe.mtp_tail_rule,
            "probe_mode must allow full-trunk 40/41 hold when only draft tail overflows");
    }

    // 2. MTP-only tail rule: blk.40 is large (1536 MiB) so tier VRAM leaves only 448 MiB (29.2% < 70%),
    //    but host RAM covers >= 70% of blk.40 -> holds full trunk 40/41 in normal AND probe_mode.
    //    With insufficient host RAM (< 70%), normal mode steps down via coverage rule, while probe_mode returns 0.
    {
        const auto layers = make_q4_layers(40, 480 * MiB, 1, 1536 * MiB);
        const uint64_t avail = 19200 * MiB;
        const uint64_t tier_b = avail + tier_bonus; // 19,648 MiB (448 MiB residual, 29.2% of 1536 MiB)

        const auto p_host = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { tier_b }, UINT64_MAX, 4 * GiB, 0.70, 0, est_expert, false);
        require(p_host.add == 40 && p_host.mtp_tail_rule,
            "MTP-only tail rule must hold full trunk 40/41 when host RAM covers >= 70% of draft layer");

        const auto p_host_probe = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { tier_b }, UINT64_MAX, 4 * GiB, 0.70, 0, est_expert, true);
        require(p_host_probe.add == 40 && p_host_probe.mtp_tail_rule,
            "probe_mode must also allow full-trunk 40/41 via MTP-only tail rule");

        const auto p_low_ram = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { tier_b }, UINT64_MAX, 512 * MiB, 0.70, 0, est_expert, false);
        require(p_low_ram.add > 0 && p_low_ram.add < 40 && !p_low_ram.mtp_tail_rule,
            "without 70% host RAM coverage, discrete homing should step down via coverage rule");
        require(double(p_low_ram.tier_residual_bytes) >= 0.70 * double(p_low_ram.tail_bytes),
            "stepped-down discrete prefix must satisfy >= 70% tier VRAM coverage");

        const auto p_low_ram_probe = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { tier_b }, UINT64_MAX, 512 * MiB, 0.70, 0, est_expert, true);
        require(p_low_ram_probe.add == 0,
            "probe_mode must reject partial-trunk prefix (< 40) to avoid double-counting split trunk layers");

        // Ineligible trunk layer present -> MTP-only tail rule must NOT fire.
        const auto p_inelig = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { tier_b }, UINT64_MAX, 8 * GiB, 0.70, 480 * MiB, est_expert, false);
        require(!p_inelig.mtp_tail_rule && p_inelig.add < 40,
            "MTP-only tail rule must not fire when ineligible layers exist");

        // Tiny GPU with zero headroom above driver margin -> refuse partial hold so initialize_format never fails.
        const auto p_tiny = ssd::place::discrete_tier_homing_prefix(
            layers, { avail }, { avail }, UINT64_MAX, 8 * GiB, 0.70, 0, est_expert, false);
        require(p_tiny.add < 40 && !p_tiny.mtp_tail_rule,
            "tiny GPU without min_tier_headroom_bytes must not hold full dev_avail via MTP-only tail rule");
    }

    // 3. Partial trunk near-fit (max_fit = 39/41, trunk layer 39 overflows): normal mode may hold
    //    coverage-preserving prefix, while probe_mode MUST hold 0 (never partial trunk).
    {
        const auto q4 = make_q4_layers(40, 480 * MiB, 1, 528 * MiB);
        const uint64_t avail = 39 * 480 * MiB;
        const auto p_norm = ssd::place::discrete_tier_homing_prefix(
            q4, { avail }, { avail + tier_bonus }, UINT64_MAX, 32 * GiB, 0.70, 0, est_expert, false);
        require(p_norm.add > 0 && p_norm.add <= 39 && !p_norm.mtp_tail_rule,
            "normal mode should keep coverage-preserving prefix when trunk layer 39 overflows");
        const auto p_probe = ssd::place::discrete_tier_homing_prefix(
            q4, { avail }, { avail + tier_bonus }, UINT64_MAX, 32 * GiB, 0.70, 0, est_expert, true);
        require(p_probe.add == 0,
            "probe_mode must return 0 when any trunk layer remains unheld");
    }

    // 4. Deeply-spilled models stay at 0/41 so global heat-ranked vram-tier stays untouched:
    //    ~59% fit (8-bit in 24 GB) and ~32% fit (BF16 in 24 GB), even with abundant host RAM.
    {
        const auto q8 = make_q4_layers(40, 820 * MiB, 1, 1500 * MiB); // ~34.3 GiB total
        const uint64_t avail_q8 = 19800 * MiB; // ~59% with tier_bonus
        const auto p_q8 = ssd::place::discrete_tier_homing_prefix(
            q8, { avail_q8 }, { avail_q8 + tier_bonus }, UINT64_MAX, 64 * GiB, 0.70, 0, est_expert, false);
        require(p_q8.add == 0, "8-bit ~59% fit on discrete GPU must hold 0/41 layers");

        const auto bf16 = make_q4_layers(40, 1536 * MiB, 1, 1536 * MiB); // ~61.5 GiB total
        const uint64_t avail_bf16 = 19800 * MiB; // ~32% with tier_bonus
        const auto p_bf16 = ssd::place::discrete_tier_homing_prefix(
            bf16, { avail_bf16 }, { avail_bf16 + tier_bonus }, UINT64_MAX, 64 * GiB, 0.70, 0, est_expert, false);
        require(p_bf16.add == 0, "BF16 ~32% fit on discrete GPU must hold 0/41 layers");
    }

    // 5. Multi-GPU discrete:
    //    (a) Balanced near-fit: GPU 0 hosts blk.0..19 (full-fit), GPU 1 hosts blk.20..39 + blk.40 (MTP).
    //    (b) Heterogeneous: GPU 0 full-fit (20/20), GPU 1 deeply spilled (50%) -> normal holds 20/40 (GPU 0
    //        fully homed, GPU 1 untouched for heat-ranked tier); probe_mode holds 0 (partial trunk).
    //    (c) Both GPUs deeply spilled (60%) -> holds 0.
    //    (d) Explicit total_budget caps aggregate homing across GPUs.
    {
        std::vector<ssd::place::discrete_homing_layer> mgpu;
        for (int i = 0; i < 20; ++i) { mgpu.push_back({ 480 * MiB, 0, false }); }
        for (int i = 20; i < 40; ++i) { mgpu.push_back({ 480 * MiB, 1, false }); }
        mgpu.push_back({ 528 * MiB, 1, true });

        const uint64_t g0_avail = 10000 * MiB; // > 9,600 MiB (all 20 fit on GPU 0)
        const uint64_t g1_near  = 9632 * MiB;  // fits 20 trunk on GPU 1, leaves 480 MiB tier for 528 MiB draft
        const auto pa = ssd::place::discrete_tier_homing_prefix(
            mgpu, { g0_avail, g1_near }, { g0_avail + tier_bonus, g1_near + tier_bonus },
            UINT64_MAX, 0, 0.70, 0, est_expert, false);
        require(pa.add == 40 && !pa.mtp_tail_rule, "multi-GPU near-fit should home 40/41");

        const auto pa_probe = ssd::place::discrete_tier_homing_prefix(
            mgpu, { g0_avail, g1_near }, { g0_avail + tier_bonus, g1_near + tier_bonus },
            UINT64_MAX, 0, 0.70, 0, est_expert, true);
        require(pa_probe.add == 40, "multi-GPU probe_mode should allow full-trunk 40/41");

        const uint64_t g1_spill = 4800 * MiB; // ~52% of GPU 1's 10,128 MiB
        const auto pb = ssd::place::discrete_tier_homing_prefix(
            mgpu, { g0_avail, g1_spill }, { g0_avail + tier_bonus, g1_spill + tier_bonus },
            UINT64_MAX, 32 * GiB, 0.70, 0, est_expert, false);
        require(pb.add == 20 && !pb.mtp_tail_rule,
            "multi-GPU heterogeneous should home all 20 layers of GPU 0 and leave spilled GPU 1 untouched");

        const auto pb_probe = ssd::place::discrete_tier_homing_prefix(
            mgpu, { g0_avail, g1_spill }, { g0_avail + tier_bonus, g1_spill + tier_bonus },
            UINT64_MAX, 32 * GiB, 0.70, 0, est_expert, true);
        require(pb_probe.add == 0,
            "multi-GPU probe_mode must return 0 when GPU 1 trunk layers remain unheld");

        const uint64_t g0_spill = 5000 * MiB; // ~57% of GPU 0's 9,600 MiB
        const auto pc = ssd::place::discrete_tier_homing_prefix(
            mgpu, { g0_spill, g1_spill }, { g0_spill + tier_bonus, g1_spill + tier_bonus },
            UINT64_MAX, 64 * GiB, 0.70, 0, est_expert, false);
        require(pc.add == 0, "multi-GPU deeply spilled on both GPUs must hold 0");

        // GPU 0 budget is smaller than layer 0 -> max_fit stops at 0 even though GPU 1 has plenty of VRAM.
        const auto pd = ssd::place::discrete_tier_homing_prefix(
            mgpu, { 200 * MiB, 20 * GiB }, { 648 * MiB, 20 * GiB + tier_bonus },
            UINT64_MAX, 64 * GiB, 0.70, 0, est_expert, false);
        require(pd.add == 0, "multi-GPU prefix must stop when device 0 lacks dev_avail");
    }
}

} // namespace

int main() {
    try {
        test_full_fit_and_elastic_eviction(/*unified=*/true,  /*host_accessible=*/true,  /*with_file=*/true);
        test_full_fit_and_elastic_eviction(/*unified=*/false, /*host_accessible=*/false, /*with_file=*/true);
        test_full_fit_and_elastic_eviction(/*unified=*/false, /*host_accessible=*/false, /*with_file=*/false);
        test_eligibility_and_alloc_failure();
        test_uma_coverage_preserving_homing();
        test_discrete_tier_partial_homing();
        std::printf("expert homes: UMA direct I/O, discrete direct I/O ring, host-copy fallback, eligibility, tail eviction, rollback, UMA/discrete elastic coverage homing and teardown passed\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-ssd-expert-homes FAILED: %s\n", e.what());
        return 1;
    }
}
