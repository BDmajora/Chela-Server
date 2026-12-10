// SPDX-License-Identifier: Apache-2.0
// Tests layer-wise three-tier KV cache spill (RESIDENT -> HOST -> SSD -> HOST -> RESIDENT):
// 1. Partial CPU -> SSD layer-wise spill and incremental restoration.
// 2. Discrete GPU three-tier progression (VRAM -> growable Host RAM -> SSD) and promotion back.
// 3. Automatic discrete GPU -> Host RAM spill without an SSD directory.
// 4. Reactive layer spill when live commit() refuses device growth.
// 5. Shared/reused KV layers (reuse_count > 1) stay resident ahead of unshared layers.
// 6. Scheduler graph execution over mixed resident + host-spilled + SSD-spilled layers.
// 7. Shared spill budget across two sub-caches (hot indexer + bulky attention) and teardown accounting.
// 8. Real discrete GPU hardware path (when a growable non-host GPU backend such as CUDA is present).
// 9. End-to-end fit_context SSD spill admission when transient system surplus is 0 (!fits(8192)).
// 10. DeepSeek-V4 / V4.1 llama_kv_cache_dsv4 3-tier KV spill and fit_context admission.
// 11. ssd::kv_backing Direct I/O (O_DIRECT / F_NOCACHE), mixed mmap + Direct I/O coherency,
//     partial head/tail RMW preservation, and OS page-cache eviction via mincore().
// 12. llama_kv_cache disjoint OS-page SSD slot layout, Direct I/O spill/update/evict/restore,
//     clear(true) zeroing, and budget-wide SSD page eviction.

#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "llama.h"
#include "ssd/kv-backing.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace {

constexpr uint32_t n_layer  = 4;
constexpr uint32_t n_head   = 4;
constexpr uint32_t head_dim = 8;
constexpr uint32_t row      = n_head * head_dim; // 32 floats = 128 B for K (and 128 B for V -> 256 B/cell/layer)
constexpr size_t   row_bytes = 2 * row * sizeof(float);
constexpr uint32_t grow     = 16;
constexpr uint32_t size     = 64;

bool require(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); }
    return ok;
}

float value(int kind, uint32_t il, uint32_t cell, uint32_t i) {
    return float(kind * 100000 + il * 10000 + cell * 10 + i);
}

ggml_tensor * view(ggml_context * ctx, const llama_kv_cache & kv, int kind, uint32_t il, uint32_t n) {
    const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
    return kind == 0 ? kv.get_k(ctx, int32_t(il), n, sinfo) : kv.get_v(ctx, int32_t(il), n, sinfo);
}

void write_cells(ggml_context * ctx, const llama_kv_cache & kv, uint32_t layers_count, uint32_t from, uint32_t to) {
    for (int kind = 0; kind < 2; ++kind) {
        for (uint32_t il = 0; il < layers_count; ++il) {
            ggml_tensor * t = view(ctx, kv, kind, il, to);
            std::vector<float> buf((to - from) * row);
            for (uint32_t cell = from; cell < to; ++cell) {
                for (uint32_t i = 0; i < row; ++i) {
                    buf[(cell - from) * row + i] = value(kind, il, cell, i);
                }
            }
            ggml_backend_tensor_set(t, buf.data(), from * row * sizeof(float), buf.size() * sizeof(float));
        }
    }
}

bool check_values(ggml_context * ctx, const llama_kv_cache & kv, uint32_t layers_count, uint32_t n, const char * when) {
    bool ok = true;
    std::vector<float> buf(n * row);
    for (int kind = 0; kind < 2; ++kind) {
        for (uint32_t il = 0; il < layers_count; ++il) {
            ggml_tensor * t = view(ctx, kv, kind, il, n);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            for (uint32_t cell = 0; cell < n && ok; ++cell) {
                for (uint32_t i = 0; i < row; ++i) {
                    const float want = value(kind, il, cell, i);
                    if (buf[cell * row + i] != want) {
                        std::fprintf(stderr, "FAIL: %s: layer %u %s cell %u value %u is %g (expected %g)\n",
                            when, il, kind ? "V" : "K", cell, i, buf[cell * row + i], want);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    return ok;
}

bool check_tiers(ggml_context * ctx, const llama_kv_cache & kv, const std::vector<llama_kv_cache::kv_tier> & want,
                 uint32_t n, const char * when, bool has_v = true) {
    bool ok = true;
    for (uint32_t il = 0; il < want.size(); ++il) {
        const auto actual = kv.get_layer_tier(int32_t(il));
        if (actual != want[il]) {
            std::fprintf(stderr, "FAIL: %s: layer %u tier is %d (expected %d)\n",
                when, il, int(actual), int(want[il]));
            ok = false;
        }
        const bool want_ssd_kv = want[il] != llama_kv_cache::kv_tier::RESIDENT;
        for (int kind = 0; kind < (has_v ? 2 : 1); ++kind) {
            ggml_tensor * t = view(ctx, kv, kind, il, n);
            if (ggml_backend_tensor_is_ssd_kv(t) != want_ssd_kv) {
                std::fprintf(stderr, "FAIL: %s: layer %u %s ssd_kv flag is %d (expected %d)\n",
                    when, il, kind ? "V" : "K", int(ggml_backend_tensor_is_ssd_kv(t)), int(want_ssd_kv));
                ok = false;
            }
        }
    }
    return ok;
}

// A fake discrete GPU backed by CPU growable buffers behind its own GPU device & registry,
// so tests can exercise discrete VRAM -> Host RAM -> SSD spill and ggml_backend_sched staging on CPU CI.
struct fake_gpu_growable {
    ggml_backend_buffer_type buft;
    ggml_backend_buffer_type growable_buft;
    ggml_backend_reg reg;
    ggml_backend_device device;
    ggml_backend backend;

    static ggml_backend_buffer_type * s_buft;
    static ggml_backend_buffer_type * s_growable_buft;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return s_buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeGPU0"; }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == s_buft || b == s_growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return s_growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed(buf);
    }
    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable);
        }
        if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    explicit fake_gpu_growable(ggml_backend_t cpu) {
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        s_cpu_growable = llama_kv_growable_buft(cpu_dev);
        s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
        s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_proc_address = get_proc_address;

        device = *cpu_dev;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;

        backend = *cpu;
        backend.device = &device;

        s_buft = &buft;
        s_growable_buft = &growable_buft;
    }
};

ggml_backend_buffer_type * fake_gpu_growable::s_buft = nullptr;
ggml_backend_buffer_type * fake_gpu_growable::s_growable_buft = nullptr;
ggml_backend_buffer_type_t fake_gpu_growable::s_cpu_growable = nullptr;
bool (*fake_gpu_growable::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_gpu_growable::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

std::unique_ptr<llama_model> make_model(uint32_t layers_count = n_layer) {
    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = layers_count;
    model->hparams.n_embd_head_k_full = head_dim;
    model->hparams.n_embd_head_v_full = head_dim;
    for (uint32_t il = 0; il < layers_count; ++il) {
        model->hparams.n_head_kv_arr[il] = n_head;
    }
    return model;
}

// Test 1: Partial layer-wise CPU -> SSD spill and incremental restoration.
bool test_cpu_partial_ssd_spill(const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
    if (!kv.can_spill()) {
        std::printf("kv_spill: skipped, the CPU's cache does not grow here\n");
        return true;
    }

    int32_t spilled_count = 0;
    int sync_calls = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->resident_cells  = grow;
    // Fits all 4 layers at 16 cells (16,384 B), 2 layers at 32 cells (16,384 + 128 mask <= 17,408),
    // and 1 layer at 64 cells (16,384 + 256 mask <= 17,408).
    budget->host_limit = 4 * grow * row_bytes + 1024;
    budget->synchronize = [&](int32_t delta) {
        spilled_count += delta;
        ++sync_calls;
    };

    bool ok = require(kv.set_kv_spill(budget), "cpu partial spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "cpu initial") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0, "no SSD backing before spill") && ok;

        // Grow 16 -> 32: only layers 2, 3 spill; layers 0, 1 stay resident.
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "cpu grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::SSD}, 2 * grow, "cpu partial 32") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2 && budget->total_spilled_layers == 2,
            "2 layers spilled to SSD at 32") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "cpu preserved 0..16 after partial spill") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu wrote 16..32 across mixed tiers") && ok;

        // Grow 32 -> 64: layer 1 spills too; layer 0 stays resident.
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "cpu grew to 64") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::SSD, T::SSD, T::SSD}, 4 * grow, "cpu partial 64") && ok;
        ok = require(spilled_count == 3 && budget->total_spilled_layers == 3, "3 layers spilled at 64") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu preserved 0..32 after second spill") && ok;
        write_cells(ctx, kv, n_layer, 2 * grow, 4 * grow);
        ok = check_values(ctx, kv, n_layer, 4 * grow, "cpu wrote 32..64") && ok;

        // Trim 64 -> 32: layer 1 promotes back to RESIDENT; layers 2, 3 remain on SSD.
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow, "cpu trimmed to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::SSD}, 2 * grow, "cpu restore 32") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2 && budget->total_spilled_layers == 2,
            "layer 1 promoted back to resident at 32") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu values intact after partial restore") && ok;

        // Trim 32 -> 16: layers 2, 3 promote back; SSD backing released.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "cpu trimmed to 16") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "cpu restore 16") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->total_spilled_layers == 0 && sync_calls >= 4,
            "all layers restored and SSD backing released") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "cpu values intact after full restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 2: Discrete GPU three-tier progression (VRAM -> Host RAM -> SSD -> Host RAM -> VRAM).
bool test_discrete_three_tier_spill(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
    if (!kv.can_spill()) {
        return false;
    }

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // VRAM limit: 25,600 B
    //  - n=16: 4 layers = 16,384 B <= 25,600 -> 4 RESIDENT
    //  - n=32: stage = 8,192 + 128 = 8,320 -> cap = 17,280 -> 2 RESIDENT (16,384 B), 2 spill
    //  - n=64: stage = 16,384 + 256 = 16,640 -> cap = 8,960 -> 0 RESIDENT, 4 spill
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    // Host limit: 20,000 B
    //  - n=32: 2 spilled layers = 16,384 + 128 mask = 16,512 <= 20,000 -> 2 HOST, 0 SSD!
    //  - n=64: 1 spilled layer = 16,384 + 256 mask = 16,640 <= 20,000 -> 1 HOST, 3 SSD!
    budget->host_limit = 20000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "three-tier spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "3tier initial") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0, "3tier starts resident in VRAM") && ok;

        // Grow 16 -> 32: layers 0,1 stay in VRAM; layers 2,3 spill to Host RAM (no SSD file!).
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "3tier grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "3tier 32 VRAM+HOST") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2 && budget->device_spilled_layers[&gpu.device] == 2,
            "3tier 32 uses Host RAM with zero SSD") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "3tier preserved 0..16 after VRAM->HOST") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier wrote 16..32 across VRAM+HOST") && ok;

        // Grow 32 -> 64: VRAM full, Host holds layer 0, layers 1..3 move to SSD monotonically.
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "3tier grew to 64") && ok;
        ok = check_tiers(ctx, kv, {T::HOST, T::SSD, T::SSD, T::SSD}, 4 * grow, "3tier 64 HOST+SSD") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 4,
            "3tier 64 keeps layer 0 in HOST and layers 1..3 in SSD") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier preserved 0..32 after HOST/VRAM->SSD") && ok;
        write_cells(ctx, kv, n_layer, 2 * grow, 4 * grow);
        ok = check_values(ctx, kv, n_layer, 4 * grow, "3tier wrote 32..64 across HOST+SSD") && ok;

        // Trim 64 -> 32: 2 layers return to VRAM, 2 live in Host RAM, SSD backing freed!
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow, "3tier trimmed to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "3tier trim 32 VRAM+HOST") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2, "3tier trim 32 released SSD backing") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier values intact after SSD->HOST/VRAM") && ok;

        // Trim 32 -> 16: all 4 layers return to VRAM.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "3tier trimmed to 16") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "3tier trim 16 VRAM") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->host_used == 0,
            "3tier trim 16 restored all layers to VRAM and freed Host RAM") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "3tier values intact after full VRAM restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 3: Automatic discrete GPU -> Host RAM spill with NO spill_directory configured.
bool test_host_only_spill(ggml_backend_t cpu, fake_gpu_growable & gpu) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->host_spill = true;
    budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells = grow;
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 64 * 1024;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "host-only spill accepted with empty spill_directory");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "host-only grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "host-only 32") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2, "host-only spilled 2 layers to Host RAM") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "host-only values at 32") && ok;

        kv.trim_cells(grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "host-only restored 16") && ok;
        ok = require(spilled_count == 0, "host-only restored all layers") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "host-only values after restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 4: Reactive spill fallback when commit() refuses a device allocation below static budget.
bool test_reactive_spill_on_commit_refusal(ggml_backend_t cpu, fake_gpu_growable & gpu) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    // Live VRAM cap allows at most 2 layers growing by 16 cells (8,192 B additional device bytes),
    // even though the static budget thinks all 4 layers fit.
    const size_t live_vram_delta_cap = 2 * grow * row_bytes;
    int refusals = 0;
    kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
        if (device_bytes > live_vram_delta_cap) {
            ++refusals;
            return false;
        }
        return alloc();
    });

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->host_spill = true;
    budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells = grow;
    budget->device_limit[&gpu.device]  = 1024 * 1024; // generous static limit
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 1024 * 1024;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "reactive spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "reactive spill rescued growth to 32") && ok;
        ok = require(refusals >= 1 && spilled_count == 2, "reactive spill demoted 2 layers after commit refusal") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "reactive 32") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "reactive spill preserved 0..16 values") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "reactive spill wrote 16..32 values") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 5: Shared/reused KV layers (reuse_count > 1) are evicted after unshared layers.
bool test_reused_layer_priority(const std::filesystem::path & directory) {
    auto model = make_model(n_layer + 1); // layer 4 reuses layer 3
    auto filter = [](int32_t il) { return il < int32_t(n_layer); };
    auto reuse  = [](int32_t il) { return il == int32_t(n_layer) ? int32_t(n_layer - 1) : -1; };
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, filter, reuse, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->resident_cells  = grow;
    // Fits 3 layers at 32 cells (24,576 + 128 mask <= 25,600) so exactly 1 layer must spill.
    budget->host_limit = 25600;
    budget->synchronize = [](int32_t) {};

    bool ok = require(kv.set_kv_spill(budget), "reuse priority budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "reuse test grew to 32") && ok;
        // Layer 3 is shared by layer 4 (reuse_count == 2), so unshared layer 2 must spill first.
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::RESIDENT}, 2 * grow, "reused layer stays resident") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "reuse test preserved values") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 6: Real ggml_backend_sched execution over mixed RESIDENT + HOST + SSD layers matches reference bitwise.
bool test_mixed_tier_scheduler_graph(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32: VRAM fits 2 layers (layers 0,1 RESIDENT), Host fits 1 layer (layer 2 HOST), 1 spills to SSD (layer 3 SSD)!
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 10000; // 8,192 + 128 mask = 8,320 <= 10,000 -> 1 HOST, 1 SSD
    budget->synchronize = [](int32_t) {};

    bool ok = require(kv.set_kv_spill(budget), "mixed-tier graph budget accepted");
    ggml_context * view_ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(view_ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "mixed-tier graph grew to 32") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::SSD}, 2 * grow, "mixed 2 VRAM + 1 HOST + 1 SSD") && ok;
        write_cells(view_ctx, kv, n_layer, grow, 2 * grow);

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
        });

        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> reads;
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), 2 * grow, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, row, 2 * grow);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            reads.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        // Pin all layer reads & adds to the GPU, matching llama_context::graph_get_cb.
        for (ggml_tensor * r : reads) {
            ggml_backend_sched_set_tensor_backend(sched, r, &gpu.backend);
        }
        ggml_backend_sched_set_tensor_backend(sched, acc, &gpu.backend);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mixed-tier graph placed and allocated") && ok;
        if (ok) {
            // Resident layers 0,1 read directly; spilled layers 2 (HOST), 3 (SSD) are staged on GPU.
            ok = require(ggml_backend_buffer_get_type(reads[0]->src[0]->view_src->buffer) == &gpu.growable_buft,
                "layer 0 stays on resident GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[1]->src[0]->view_src->buffer) == &gpu.growable_buft,
                "layer 1 stays on resident GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[2]->src[0]->buffer) == &gpu.buft,
                "HOST-spilled layer 2 was staged onto GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[3]->src[0]->buffer) == &gpu.buft,
                "SSD-spilled layer 3 was staged onto GPU buffer") && ok;

            const int32_t cell = 25; // in the grown [16..32) region
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                "mixed-tier graph computed") && ok;
            std::vector<float> out(row);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            for (uint32_t i = 0; i < row && ok; ++i) {
                float want = 0.0f;
                for (uint32_t il = 0; il < n_layer; ++il) {
                    want += value(0, il, uint32_t(cell), i);
                }
                if (out[i] != want) {
                    std::fprintf(stderr, "FAIL: mixed-tier graph out[%u] is %g (expected %g)\n", i, out[i], want);
                    ok = false;
                }
            }
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    }

    ggml_free(view_ctx);
    return ok;
}

// Test 7: Shared spill budget across two sub-caches (simulating hybrid attention + hot indexer).
bool test_shared_multi_cache_budget(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto attn_model = make_model(n_layer);
    auto idx_model  = make_model(n_layer);
    idx_model->hparams.n_embd_head_k_full = head_dim / 2;
    idx_model->hparams.n_embd_head_v_full = head_dim / 2;
    for (uint32_t il = 0; il < n_layer; ++il) {
        idx_model->hparams.n_head_kv_arr[il] = n_head / 2; // 1/4 row_bytes of attn_kv (64 B vs 256 B)
    }

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32:
    //  - idx_kv  = 4 * 32 * 64  =  8,192 B (stays 100% RESIDENT when grown first!)
    //  - attn_kv = 4 * 32 * 256 = 32,768 B (8,192 B per layer)
    //  - stage_row_bytes[gpu] = max(64, 256) = 256 -> stage_res = 8,192 + 128 = 8,320 B
    //  - device_limit = 34,000 -> cap = 34,000 - 8,320 = 25,680 B
    //  - idx_kv (8,192) + 2 attn layers (16,384) = 24,576 <= 25,680 -> 2 attn layers RESIDENT, 2 HOST!
    budget->device_limit[&gpu.device]  = 34000;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 32768;
    int32_t spilled_count = 0;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = true;
    {
        llama_kv_cache idx_kv(*idx_model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
            /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        llama_kv_cache attn_kv(*attn_model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
            /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        ok = require(idx_kv.set_kv_spill(budget) && attn_kv.set_kv_spill(budget), "shared budget accepted by both caches") && ok;
        ok = require(budget->stage_row_bytes[&gpu.device] == row_bytes, "stage_row_bytes tracks max across sub-caches") && ok;

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        using T = llama_kv_cache::kv_tier;
        if (ok) {
            write_cells(ctx, attn_kv, n_layer, 0, grow);

            // Grow hot indexer first, then bulky attention cache (matching llama_memory_hybrid_idx).
            ok = require(idx_kv.grow_cells(2 * grow) && attn_kv.grow_cells(2 * grow), "shared budget grew both to 32") && ok;
            ok = check_tiers(ctx, idx_kv,  {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, 2 * grow, "hot indexer stays resident") && ok;
            ok = check_tiers(ctx, attn_kv, {T::RESIDENT, T::RESIDENT, T::HOST,     T::HOST},     2 * grow, "attn spills only overflow layers") && ok;
            ok = require(spilled_count == 2 && budget->total_spilled_layers == 2, "shared budget counts 2 spilled attn layers") && ok;
            ok = check_values(ctx, attn_kv, n_layer, grow, "shared budget preserved attn values") && ok;

            // Trim both back to 16: attn restores cleanly to VRAM.
            idx_kv.trim_cells(grow);
            attn_kv.trim_cells(grow);
            idx_kv.trim_cells(grow);
            ok = check_tiers(ctx, attn_kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "shared budget restored attn to VRAM") && ok;
            ok = require(spilled_count == 0 && budget->host_used == 0, "shared budget released host memory on trim") && ok;
        }
        ggml_free(ctx);
    }
    // After both caches are destroyed, budget accounting must return cleanly to zero.
    ok = require(budget->device_used[&gpu.device] == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
        "shared budget unregistered cleanly on cache destruction") && ok;
    return ok;
}

// Test 8: Real discrete GPU hardware VMM -> Host RAM -> SSD -> VMM + real GPU scheduler graph execution.
bool test_real_gpu_three_tier_and_graph(ggml_backend_t cpu, ggml_backend_dev_t gpu_dev, const std::filesystem::path & directory) {
    ggml_backend_buffer_type_t dev_grow = llama_kv_growable_buft(gpu_dev);
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
    if (!dev_grow || ggml_backend_buft_is_host(dev_grow)) {
        return true;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        return require(false, "real GPU backend initialized");
    }

    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, gpu_dev);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32: VRAM fits 2 layers (0, 1 RESIDENT), Host fits 1 layer (2 HOST), 1 spills to SSD (3 SSD).
    budget->device_limit[gpu_dev]  = 25600;
    budget->device_shared[gpu_dev] = false;
    budget->host_limit = 10000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "real GPU three-tier budget accepted");
    ggml_context * view_ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(view_ctx, kv, n_layer, 0, grow);
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "real GPU initial") && ok;

        // Grow 16 -> 32: layers 0,1 stay on real GPU VMM; layer 2 moves GPU -> Host RAM; layer 3 moves GPU -> SSD.
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "real GPU grew to 32") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::SSD}, 2 * grow, "real GPU 32 mixed") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2, "real GPU spilled 1 HOST + 1 SSD") && ok;
        ok = check_values(view_ctx, kv, n_layer, grow, "real GPU preserved 0..16 after VMM->HOST/SSD") && ok;
        write_cells(view_ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(view_ctx, kv, n_layer, 2 * grow, "real GPU wrote 16..32 across VMM+HOST+SSD") && ok;

        // Execute a real GPU scheduler graph combining all 3 tiers.
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        const auto direct_reader = llama_kv_cache::make_kv_direct_reader(budget.get());
        ggml_backend_sched_set_kv_direct_reader(sched, &direct_reader);
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
        });

        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> reads;
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), 2 * grow, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, row, 2 * grow);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            reads.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        for (ggml_tensor * r : reads) {
            ggml_backend_sched_set_tensor_backend(sched, r, gpu);
        }
        ggml_backend_sched_set_tensor_backend(sched, acc, gpu);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "real GPU mixed-tier graph allocated") && ok;
        if (ok) {
            ok = require(ggml_backend_buffer_get_type(reads[0]->src[0]->view_src->buffer) == dev_grow,
                "real GPU layer 0 stays in hardware growable VRAM") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[1]->src[0]->view_src->buffer) == dev_grow,
                "real GPU layer 1 stays in hardware growable VRAM") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[2]->src[0]->buffer) == dev_buft,
                "real GPU HOST layer 2 staged onto hardware GPU") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[3]->src[0]->buffer) == dev_buft,
                "real GPU SSD layer 3 staged onto hardware GPU") && ok;

            const int32_t cell = 27;
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                "real GPU mixed-tier graph computed") && ok;
            std::vector<float> out(row);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            for (uint32_t i = 0; i < row && ok; ++i) {
                float want = 0.0f;
                for (uint32_t il = 0; il < n_layer; ++il) {
                    want += value(0, il, uint32_t(cell), i);
                }
                if (out[i] != want) {
                    std::fprintf(stderr, "FAIL: real GPU mixed-tier graph out[%u] is %g (expected %g)\n", i, out[i], want);
                    ok = false;
                }
            }
        }
        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);

        // Trim 32 -> 16: restore layers 2 (HOST) and 3 (SSD) back into real GPU VMM buffers.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "real GPU trimmed to 16") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "real GPU restored 16") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->host_used == 0,
            "real GPU restored all layers to VMM and freed Host/SSD") && ok;
        ok = check_values(view_ctx, kv, n_layer, grow, "real GPU values intact after full VMM restore") && ok;
    }

    ggml_free(view_ctx);
    ggml_backend_free(gpu);
    return ok;
}

// A fake GPU device (either unified IGPU or discrete GPU) backed by CPU execution and growable buffers,
// with configurable reported free VRAM for end-to-end llama_context::fit_context tests.
struct fake_fit_gpu {
    std::string name;
    enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    size_t free_vram  = size_t(256) << 20;
    size_t total_vram = size_t(256) << 20;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static fake_fit_gpu * from_dev(ggml_backend_dev_t dev) { return static_cast<fake_fit_gpu *>(dev->context); }
    static fake_fit_gpu * from_reg(ggml_backend_reg_t reg) { return static_cast<fake_fit_gpu *>(reg->context); }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) { return from_dev(dev)->type; }
    static void dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        auto * self = from_dev(dev);
        *free  = self->free_vram;
        *total = self->total_vram;
    }
    static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name        = dev_name(dev);
        props->description = dev_desc(dev);
        props->type        = dev_type(dev);
        dev_memory(dev, &props->memory_free, &props->memory_total);
    }
    static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
        ggml_backend_t b = ggml_backend_cpu_init();
        if (b) { b->device = dev; }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) { return &from_dev(dev)->buft; }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        auto * self = from_dev(dev);
        return b == &self->buft || b == &self->growable_buft;
    }
    static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
        return from_dev(dev)->cpu_dev->iface.supports_op(from_dev(dev)->cpu_dev, op);
    }
    static bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
    static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t reg, size_t idx) {
        return idx == 0 ? &from_reg(reg)->device : nullptr;
    }
    static const char * reg_name(ggml_backend_reg_t reg) { return from_reg(reg)->name.c_str(); }
    static ggml_backend_buffer_type_t get_growable_buft(ggml_backend_dev_t dev) {
        return &from_dev(dev)->growable_buft;
    }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed ? s_cpu_set_committed(buf, bytes) : false;
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed ? s_cpu_get_committed(buf) : 0;
    }
    static void * reg_get_proc_address(ggml_backend_reg_t, const char * proc) {
        if (std::strcmp(proc, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable_buft);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    fake_fit_gpu(std::string dev_name_in, enum ggml_backend_dev_type dev_type_in, size_t free_bytes, size_t total_bytes)
        : name(std::move(dev_name_in)), type(dev_type_in), free_vram(free_bytes), total_vram(total_bytes) {
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        ggml_backend_buffer_type_t cpu_growable = llama_kv_growable_buft(cpu_dev);
        if (cpu_growable && !s_cpu_set_committed) {
            s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
            s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));
        }

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *cpu_growable;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_name         = reg_name;
        reg.iface.get_device_count = reg_dev_count;
        reg.iface.get_device       = reg_dev_get;
        reg.iface.get_proc_address = reg_get_proc_address;
        reg.context = this;

        device = *cpu_dev;
        device.reg                   = &reg;
        device.context               = this;
        device.iface.get_name        = dev_name;
        device.iface.get_description = dev_desc;
        device.iface.get_memory      = dev_memory;
        device.iface.get_type        = dev_type;
        device.iface.get_props       = dev_props;
        device.iface.init_backend    = dev_init_backend;
        device.iface.get_buffer_type = dev_get_buft;
        device.iface.supports_buft   = dev_supports_buft;
        device.iface.supports_op     = dev_supports_op;
        device.iface.offload_op      = dev_offload_op;
    }
};

bool (*fake_fit_gpu::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_fit_gpu::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

void zero_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> zeros(nbytes, 0);
    ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train) {
    // n_head_kv=2, head_dim=64, F16 K+V -> 512 B/cell/layer (16 MiB/layer at 32768 cells).
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 layers_count);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
        llama_model_free);
}

// Test 9: End-to-end fit_context SSD KV spill admission when transient system surplus is 0 (!fits(8192)).
bool test_fit_context_ssd_spill_under_system_pressure(const std::filesystem::path & directory) {
    constexpr uint32_t n_train = 32768;
    bool ok = true;

    auto make_opts = [&](bool with_spill, bool force_zero_surplus) {
        char err[256] = {};
        std::string spill_json = "[\"" + directory.u8string() + "\"]";
        std::vector<llama_ssd_override> ovs;
        if (with_spill) {
            ovs.push_back({ "kv.spill_directory", spill_json.c_str() });
        }
        if (force_zero_surplus) {
            // Setting host.headroom_mib to 1 TiB pushes the system term's floor above available memory so
            // measured.surplus() == 0 (!fits(8192)), while leaving the process envelope reserve unchanged.
            ovs.push_back({ "host.headroom_mib", "1048576" });
        }
        return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
            llama_ssd_options_create(nullptr, ovs.empty() ? nullptr : ovs.data(), ovs.size(), nullptr, err, sizeof(err)),
            llama_ssd_options_free);
    };

    auto base_cparams = [](const llama_ssd_options * opts) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;
        return cp;
    };

    // 9a. Unified-memory GPU + transient system_surplus == 0 + kv.spill_directory:
    //     must admit full n_ctx_train (32768) via SSD KV spill instead of clamping to 8192,
    //     and growing past 8192 must spill cleanly to SSD with host_limit == 0.
    {
        fake_fit_gpu igpu("FakeUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9a: unified model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9a: context created under system_surplus == 0 with spill dir") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train,
                             "9a: fit_context admitted full trained context (32768) via SSD spill") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "9a: context memory is llama_kv_cache") && ok;
                if (kv) {
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "9a: KV cache grew past 8192 cells") && ok;
                    ok = require(kv->has_ssd_backing() &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 4,
                                 "9a: all layers spilled to SSD when host_limit == 0") && ok;
                }
            }
        }
    }

    // 9b. Same unified-memory GPU + transient system_surplus == 0 WITHOUT kv.spill_directory:
    //     must still clamp conservatively to 8192.
    {
        fake_fit_gpu igpu("FakeUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9b: unified model and no-spill SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9b: context created without spill dir") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 8192,
                             "9b: without spill dir, fit_context still clamps to 8192") && ok;
            }
        }
    }

    // 9c. Unified-memory GPU + transient system_surplus == 0 + kv.spill_directory + tight device staging room:
    //     12 MiB fits single-layer staging + mask at 16384 (~8.06 MiB) but NOT at 32768 (~16.13 MiB).
    {
        fake_fit_gpu igpu("FakeTightUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(12) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9c: tight unified model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9c: context created with tight device staging room") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 16384,
                             "9c: device staging room still caps logical context at 16384") && ok;
            }
        }
    }

    // 9d. Discrete GPU where device_room (24 MiB) < all 8 layers at 8192 cells (32 MiB, so !fits(8192) on device),
    //     yet holds 1-layer staging + mask at 32768 cells (~16.13 MiB), with kv.spill_directory:
    //     must still admit 32768 via SSD KV spill instead of skipping spill on !fits(8192).
    {
        fake_fit_gpu dgpu("FakeTightDiscreteGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&dgpu.device, 8, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/false);
        ok = require(model != nullptr && opts != nullptr, "9d: discrete model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9d: discrete context created when !fits(8192) on device") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train,
                             "9d: discrete GPU with tight VRAM still admits 32768 via SSD spill") && ok;
            }
        }
    }

    return ok;
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_dsv41(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train,
        const std::vector<uint32_t> & compress_ratios,
        uint32_t key_length, uint32_t indexer_key_length, bool no_alloc = false) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK41, gguf.get());
    const uint32_t n_vocab = 64;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,                llm_arch_name(LLM_ARCH_DEEPSEEK41));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                          n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                      n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                    uint32_t(256));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                         layers_count);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,                 uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,                uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,             uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,                key_length);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,              key_length);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,                uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,               uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,          uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,            uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,           compress_ratios);
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,   160000.0f);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        indexer_key_length);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,             uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,         1e-5f);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,              uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,            1e-6f);
    ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                    uint32_t(0));
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                    10.0f);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,          uint32_t(512));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                        uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                   uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                  uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                 true);
    {
        const LLM_KV kv(LLM_ARCH_DEEPSEEK41);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) { token_map[i] = int32_t(i % 31); }
        const std::vector<uint64_t> mults   = { 76632096046245ull, 4839876093313ull, 35959672319349ull };
        const std::vector<uint64_t> primes  = { 101, 103, 107, 109 };
        const std::vector<uint64_t> offsets = { 0, 101, 204, 311 };
        ms.add_kv(LLM_KV_ENGRAM_LAYER_IDS,      std::vector<uint32_t>{1});
        ms.add_kv(LLM_KV_ENGRAM_HEAD_COUNT,     uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_KEY_LENGTH,     uint32_t(64));
        ms.add_kv(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, uint32_t(3));
        ms.add_kv(LLM_KV_ENGRAM_PAD_ID,         uint32_t(2));
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, mults.data(),     mults.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_PRIMES).c_str(),      GGUF_TYPE_UINT64, primes.data(),    primes.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_OFFSETS).c_str(),     GGUF_TYPE_UINT64, offsets.data(),   offsets.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(),   GGUF_TYPE_INT32,  token_map.data(), token_map.size());
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                     "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;
    mparams.no_alloc = no_alloc;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), no_alloc ? [](ggml_tensor *, void *) {} : zero_init_tensor, nullptr, mparams),
        llama_model_free);
}

// Test 10: DeepSeek-V4 / V4.1 llama_kv_cache_dsv4 3-tier KV spill (VRAM -> Host RAM -> SSD -> VRAM),
// cell_ratio accounting across compressed sub-caches, rollback on refusal, and end-to-end fit_context admission.
bool test_dsv4_three_tier_spill(ggml_backend_t cpu, const std::filesystem::path & directory) {
    bool ok = true;
    using T = llama_kv_cache::kv_tier;

    // 10a. Direct llama_kv_cache_dsv4 3-tier progression on a discrete fake GPU:
    //      4 compressed layers (il = 2, 3, 4, 5), ratio = 16:
    //        - kv_csa: key_length=512 F16 -> 1024 B/comp-cell (initial 256 cells = 256 KiB/layer, 1024 KiB total)
    //        - kv_lid: idx_length=128 F16 ->  256 B/comp-cell (initial 256 cells =  64 KiB/layer,  256 KiB total)
    //        - kv_raw: fixed SWA window (512 <= 8192) stays resident
    {
        fake_fit_gpu dgpu("FakeDSV4GPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        auto model = make_real_tiny_dsv41(&dgpu.device, /*layers=*/6, /*n_train=*/32768,
            {0, 0, 16, 16, 16, 16}, /*key_len=*/512, /*idx_len=*/128, /*no_alloc=*/false);
        ok = require(model != nullptr, "10a: synthetic DSV4.1 model created") && ok;
        if (!model) {
            return false;
        }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        int32_t spilled_count = 0;
        {
            llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                /*swa_full=*/false, /*unified=*/false, /*kv_size=*/32768, /*n_seq_max=*/1,
                /*n_ubatch=*/128, /*n_pad=*/1, nullptr, nullptr);

            ok = require(dsv4.can_spill(), "10a: DSV4 cache reports can_spill() == true") && ok;
            ok = require(dsv4.memory_breakdown_dynamic_q8().empty(),
                         "10a: DSV4 cache keeps dynamic Q8_0 disabled (K-only compressed latent)") && ok;
            ok = require(!dsv4.has_compressible_device_f16_layers() && !dsv4.compress_one_device_f16_layer(),
                         "10a: DSV4 cache reports no dynamic-Q8 compressible layers") && ok;

            // kv_stage_bytes must reflect 1 full CSA layer (2048 comp cells * 1024 B = 2 MiB),
            // without adding fixed-size kv_raw (size_max = 512 <= 8192).
            const auto stage = dsv4.kv_stage_bytes();
            ok = require(stage.count(&dgpu.device) == 1 && stage.at(&dgpu.device) == size_t(2048) * 1024,
                         "10a: DSV4 kv_stage_bytes equals 1 compressed CSA layer") && ok;

            budget->spill_directory = directory.u8string();
            budget->host_spill      = true;
            budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->dynamic_q8      = true; // must remain a no-op on DSV4
            budget->resident_cells  = 8192;
            // Device limit 2600 KiB:
            //  - Initial 256 comp cells: 4 CSA (1024 KiB) + 4 LID (256 KiB) = 1280 KiB -> all RESIDENT.
            //  - Grow to 768 comp cells (reserve_cells(1) -> n_pos=8192 -> 513 -> pad 768):
            //    4 LID (768 KiB) grow first (all RESIDENT); stage_res at 768*16=12288 logical cells = 816 KiB
            //    -> cap = 1784 KiB -> 1 CSA layer (768 KiB) stays RESIDENT, 3 CSA layers spill to HOST!
            //  - Grow to 1792 comp cells (reserve_cells(16385) -> n_pos=24576 -> 1537 -> pad 1792):
            //    4 LID (1792 KiB), 4 CSA (7168 KiB total -> 1792 KiB each):
            //    with host_limit = 3800 KiB, CSA layers span HOST + SSD while LID stays protected!
            budget->device_limit[&dgpu.device]  = 2600 * 1024;
            budget->device_shared[&dgpu.device] = false;
            budget->host_limit                  = 3800 * 1024;
            budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

            ok = require(dsv4.set_kv_spill(budget), "10a: DSV4 set_kv_spill accepted") && ok;
            ok = require(budget->device_used[&dgpu.device] == size_t(1280) * 1024 &&
                         budget->stage_row_bytes[&dgpu.device] == 64 &&
                         budget->active_cells == 256 * 16,
                         "10a: cell_ratio-scaled initial device_used, stage_row_bytes, and active_cells exact") && ok;

            // Write deterministic FP16 patterns into cells 0..255 of all 4 CSA and 4 LID layers.
            auto write_k_layer = [](llama_kv_cache * kv, int32_t il, uint32_t n_cells, uint32_t seed_base) {
                ggml_tensor * t = kv->get_k_storage(il);
                const size_t ne0 = size_t(t->ne[0]);
                std::vector<ggml_fp16_t> buf(ne0 * n_cells);
                for (uint32_t c = 0; c < n_cells; ++c) {
                    for (size_t j = 0; j < ne0; ++j) {
                        buf[c * ne0 + j] = ggml_fp32_to_fp16(float(((seed_base + c * 17 + j * 3) % 251) - 125) * 0.25f);
                    }
                }
                ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
            };
            auto check_k_layer = [&](llama_kv_cache * kv, int32_t il, uint32_t n_cells, uint32_t seed_base, const char * label) {
                ggml_tensor * t = kv->get_k_storage(il);
                const size_t ne0 = size_t(t->ne[0]);
                std::vector<ggml_fp16_t> buf(ne0 * n_cells);
                ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                for (uint32_t c = 0; c < n_cells; ++c) {
                    for (size_t j = 0; j < ne0; ++j) {
                        const ggml_fp16_t want = ggml_fp32_to_fp16(float(((seed_base + c * 17 + j * 3) % 251) - 125) * 0.25f);
                        if (buf[c * ne0 + j] != want) {
                            std::fprintf(stderr, "FAIL: 10a %s il=%d cell=%u idx=%zu mismatch\n", label, il, c, j);
                            ok = false;
                            return;
                        }
                    }
                }
            };

            for (int32_t il = 2; il <= 5; ++il) {
                write_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100));
                write_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100));
            }

            // Step 1: Grow to 768 comp cells -> all 4 LID stay RESIDENT, CSA spills partially to HOST.
            ok = require(dsv4.reserve_cells(1) && dsv4.get_csa()->get_size() == 768 && dsv4.get_lid()->get_size() == 768,
                         "10a: grew compressed caches 256 -> 768") && ok;
            ok = require(dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: all 4 hot LID layers stayed RESIDENT ahead of bulky CSA") && ok;
            ok = require(dsv4.get_csa()->get_layer_tier(2) == T::RESIDENT &&
                         dsv4.get_csa()->get_layer_tier(3) == T::HOST &&
                         dsv4.get_csa()->get_layer_tier(4) == T::HOST &&
                         dsv4.get_csa()->get_layer_tier(5) == T::HOST &&
                         dsv4.get_csa()->get_n_layers_quantized() == 0 &&
                         !dsv4.get_csa()->has_ssd_backing() && spilled_count == 3,
                         "10a: 3 bulky CSA layers spilled VRAM -> HOST losslessly (0 Q8, 0 SSD)") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after VRAM->HOST CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after VRAM->HOST LID");
            }

            // Step 2: Grow further to 1792 comp cells -> CSA spills to HOST + SSD, bit-exact preserved.
            ok = require(dsv4.reserve_cells(16385) && dsv4.get_csa()->get_size() == 1792 && dsv4.get_lid()->get_size() == 1792,
                         "10a: grew compressed caches 768 -> 1792") && ok;
            ok = require(dsv4.get_csa()->has_ssd_backing() &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::SSD) > 0 &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::HOST) > 0 &&
                         dsv4.get_csa()->get_n_layers_quantized() == 0,
                         "10a: CSA spans HOST + SSD tiers at 1792 comp cells with 0 Q8") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after HOST->SSD CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after HOST->SSD LID");
            }

            // Step 3: fit_cells(0) trims back to 256 comp cells -> promotes all layers back to RESIDENT & releases SSD.
            ok = require(dsv4.fit_cells(0) && dsv4.get_csa()->get_size() == 256 && dsv4.get_lid()->get_size() == 256,
                         "10a: fit_cells(0) trimmed compressed caches back to 256") && ok;
            ok = require(dsv4.get_csa()->get_n_layers_in_tier(T::RESIDENT) == 4 &&
                         dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4 &&
                         !dsv4.get_csa()->has_ssd_backing() && !dsv4.get_lid()->has_ssd_backing() &&
                         spilled_count == 0 && budget->total_spilled_layers == 0 && budget->host_used == 0,
                         "10a: all CSA and LID layers promoted back to RESIDENT and SSD released") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after full promote CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after full promote LID");
            }

            // Step 4: spill_one_device_layer() spills CSA before touching LID.
            ok = require(dsv4.spill_one_device_layer(), "10a: spill_one_device_layer succeeded") && ok;
            ok = require(dsv4.get_csa()->get_n_layers_in_tier(T::HOST) == 1 &&
                         dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: spill_one_device_layer evicted CSA ahead of LID") && ok;
            ok = require(dsv4.fit_cells(0) && dsv4.get_csa()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: promoted CSA back after spill_one_device_layer") && ok;

            // Step 5: Rollback when a later sub-cache refuses growth (allow LID's 256 KiB, refuse CSA's larger delta).
            dsv4.set_commit([](size_t /*h*/, size_t d, bool /*r*/, const std::function<bool()> & alloc) {
                if (d > size_t(600) * 1024) {
                    return false;
                }
                return alloc();
            });
            // Disable spill paths temporarily so refusal propagates cleanly to rollback.
            budget->host_spill = false;
            budget->spill_directory.clear();
            ok = require(!dsv4.reserve_cells(1), "10a: reserve_cells returns false on refused CSA growth") && ok;
            ok = require(dsv4.get_lid()->get_size() == 256 && dsv4.get_csa()->get_size() == 256,
                         "10a: rollback restored LID back to 256 after CSA refused") && ok;
        }
        ok = require(budget->device_used[&dgpu.device] == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
                     "10a: DSV4 destructor returned all shared budget bytes") && ok;
    }

    // 10b. High compression ratio (ratio = 64 -> initial 256 * 64 = 16384 logical cells > resident_cells = 8192):
    //      set_kv_spill must still succeed because cell_ratio > 1 chunks span more than one 8192-token step.
    {
        fake_fit_gpu dgpu("FakeDSV4Ratio64", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        auto model = make_real_tiny_dsv41(&dgpu.device, /*layers=*/6, /*n_train=*/65536,
            {0, 0, 64, 64, 64, 64}, /*key_len=*/512, /*idx_len=*/128, /*no_alloc=*/false);
        ok = require(model != nullptr, "10b: ratio-64 DSV4.1 model created") && ok;
        if (model) {
            llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                /*swa_full=*/false, /*unified=*/false, /*kv_size=*/65536, /*n_seq_max=*/1,
                /*n_ubatch=*/128, /*n_pad=*/1, nullptr, nullptr);
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->host_spill = true;
            budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->resident_cells = 8192;
            budget->device_limit[&dgpu.device]  = 1600 * 1024;
            budget->device_shared[&dgpu.device] = false;
            budget->host_limit                  = size_t(64) << 20;
            ok = require(dsv4.set_kv_spill(budget),
                         "10b: set_kv_spill accepted when ratio=64 initial logical_size (16384) > resident_cells (8192)") && ok;
            ok = require(dsv4.reserve_cells(32768) && dsv4.get_csa()->get_n_layers_in_tier(T::HOST) > 0,
                         "10b: ratio-64 DSV4 spilled CSA layers to HOST on growth") && ok;
        }
    }

    // 10c. End-to-end llama_context::fit_context with synthetic LLM_ARCH_DEEPSEEK41:
    //      8 compressed layers (key_len=512 F16 -> 1 KiB/comp-cell, ratio=16):
    //      at 65536 tokens (4096 comp cells), 8 CSA = 32 MiB + 8 LID = 8 MiB > 22 MiB VRAM,
    //      while 1-layer staging (4 MiB) + fixed kv_raw (~5 MiB) + mask fits comfortably in 22 MiB VRAM.
    //      Verify discrete GPU admits full 65536 via Host-RAM spill, and unified GPU under
    //      zero system surplus admits full 65536 via SSD spill!
    {
        constexpr uint32_t n_train = 65536;
        const std::vector<uint32_t> ratios = {0, 0, 16, 16, 16, 16, 16, 16, 16, 16};
        auto make_opts = [&](bool with_spill, bool force_zero_surplus) {
            char err[256] = {};
            std::string spill_json = "[\"" + directory.u8string() + "\"]";
            std::vector<llama_ssd_override> ovs;
            if (with_spill) {
                ovs.push_back({ "kv.spill_directory", spill_json.c_str() });
            }
            if (force_zero_surplus) {
                ovs.push_back({ "host.headroom_mib", "1048576" });
            }
            return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
                llama_ssd_options_create(nullptr, ovs.empty() ? nullptr : ovs.data(), ovs.size(), nullptr, err, sizeof(err)),
                llama_ssd_options_free);
        };
        auto base_cparams = [](const llama_ssd_options * opts, bool swa_full = false) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 256;
            cp.n_ubatch        = 256;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.swa_full        = swa_full;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;
            return cp;
        };

        // Discrete GPU without spill_directory -> admits 65536 via Host-RAM spill.
        {
            fake_fit_gpu dgpu("FakeDSV4FitDiscrete", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(22) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&dgpu.device, 10, n_train, ratios, 512, 128);
            auto opts  = make_opts(/*with_spill=*/false, /*force_zero_surplus=*/false);
            ok = require(model != nullptr && opts != nullptr, "10c-disc: DSV4.1 model and opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
                ok = require(ctx != nullptr, "10c-disc: DSV4.1 context created") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == n_train,
                                 "10c-disc: fit_context admitted full 65536 DSV4 context via Host-RAM spill") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr && dsv4->can_spill(), "10c-disc: context memory is spillable DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(49152) &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::HOST) > 0 &&
                                     dsv4->get_csa()->get_n_layers_quantized() == 0,
                                     "10c-disc: DSV4 growth spilled CSA layers to Host RAM without Q8") && ok;
                    }
                }
            }
        }

        // Unified GPU under zero system surplus + spill_directory -> admits 65536 via SSD spill
        // (with fixed SWA window, swa_full=false).
        {
            fake_fit_gpu igpu("FakeDSV4FitUnified", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(64) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
            auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
            ok = require(model != nullptr && opts != nullptr, "10c-uma: DSV4.1 model and SSD opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get(), /*swa_full=*/false)), llama_free);
                ok = require(ctx != nullptr, "10c-uma: DSV4.1 context created with SSD spill dir") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == n_train,
                                 "10c-uma: fit_context admitted full 65536 DSV4 context via SSD spill") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr, "10c-uma: context memory is DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(16384) &&
                                     dsv4->get_csa()->has_ssd_backing() &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::SSD) == 8,
                                     "10c-uma: DSV4 growth spilled all 8 CSA layers to SSD when host_limit == 0") && ok;
                    }
                }
            }
        }

        // Unified GPU with swa_full=true: kv_stage_bytes accounts for simultaneous raw + compressed
        // staging (at 65536: 64 MiB raw + 4 MiB CSA > 64 MiB), capping safely at 57344 and spilling
        // kv_raw, kv_lid, and kv_csa cleanly to SSD.
        {
            fake_fit_gpu igpu("FakeDSV4FitSwaFull", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(64) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
            auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
            ok = require(model != nullptr && opts != nullptr, "10c-swafull: DSV4.1 model and SSD opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get(), /*swa_full=*/true)), llama_free);
                ok = require(ctx != nullptr, "10c-swafull: DSV4.1 context created") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == 57344,
                                 "10c-swafull: fit_context capped at 57344 for simultaneous raw+CSA staging") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr, "10c-swafull: context memory is DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(16384) &&
                                     dsv4->get_raw()->get_swa()->get_n_layers_in_tier(T::SSD) == 10 &&
                                     dsv4->get_lid()->get_n_layers_in_tier(T::SSD) == 8 &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::SSD) == 8,
                                     "10c-swafull: raw, lid, and csa all spilled cleanly to SSD") && ok;
                    }
                }
            }
        }
    }

    return ok;
}

#if defined(__linux__) || defined(__APPLE__)
bool count_resident_pages(const void * base, size_t bytes, size_t page, size_t & resident_out) {
    const size_t n_pages = (bytes + page - 1) / page;
    std::vector<uint8_t> vec(n_pages, 0);
#if defined(__APPLE__)
    if (mincore(reinterpret_cast<caddr_t>(const_cast<void *>(base)), bytes,
                reinterpret_cast<char *>(vec.data())) != 0) {
        return false;
    }
#else
    if (mincore(const_cast<void *>(base), bytes, vec.data()) != 0) {
        return false;
    }
#endif
    size_t cnt = 0;
    for (uint8_t state : vec) {
#if defined(__APPLE__)
        if ((state & MINCORE_INCORE) != 0) { ++cnt; }
#else
        if ((state & 1u) != 0) { ++cnt; }
#endif
    }
    resident_out = cnt;
    return true;
}
#endif

#if defined(__linux__)
bool is_linux_ram_fs(const std::filesystem::path & dir) {
    struct statfs sf{};
    if (statfs(dir.c_str(), &sf) != 0) {
        return false;
    }
    // TMPFS_MAGIC = 0x01021994, RAMFS_MAGIC = 0x858458f6
    return sf.f_type == 0x01021994L || sf.f_type == 0x858458f6L;
}
#endif

// Test 11: ssd::kv_backing Direct I/O, mixed mmap + Direct I/O coherency, partial RMW, and mincore() eviction.
bool test_kv_backing_direct_io_and_coherency(const std::filesystem::path & directory, const char * tag) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
#if defined(__linux__) || defined(__APPLE__)
    const long ps_long = sysconf(_SC_PAGESIZE);
    ok = require(ps_long > 0 && align >= size_t(ps_long) && align >= 4096,
                 "11: kv_backing::alignment >= OS page size and 4096") && ok;
#else
    ok = require(align >= 4096 && (align & (align - 1)) == 0,
                 "11: kv_backing::alignment is power-of-two >= 4096") && ok;
#endif

    // Use 2 MiB-aligned blocks so Linux 6.x large page-cache folios (up to 2 MiB) evict cleanly.
    const size_t block = std::max<size_t>(size_t(2) << 20, align);
    // Intentionally add an unaligned tail (+ 12345 B) to verify backing file padding & bounds checks.
    const size_t total_bytes = 3 * block + 12345;
    ssd::kv_backing backing(directory, total_bytes);
    const size_t ps = backing.page_alignment();

    ok = require(backing.data() != nullptr && backing.size() == total_bytes, "11: backing created with exact logical size") && ok;
    ok = require(ps >= align && (ps & (ps - 1)) == 0, "11: page_alignment is power-of-two >= alignment") && ok;

    std::printf("kv_backing[%s]: direct_io=%d nocache=%d page_align=%zu\n",
                tag, backing.is_direct_io() ? 1 : 0, backing.is_nocache() ? 1 : 0, ps);

#if defined(__APPLE__)
    ok = require(backing.is_nocache() && backing.is_direct_io(),
                 "11: macOS kv_backing enables F_NOCACHE direct I/O") && ok;
#elif defined(__linux__)
    const bool on_ram_fs = is_linux_ram_fs(directory);
    if (!on_ram_fs) {
        ok = require(backing.is_direct_io() && backing.is_nocache(),
                     "11: Linux disk kv_backing enables O_DIRECT") && ok;
    }
#endif

    // 11a: write_direct (unaligned source pointer) -> mincore() residency == 0 -> mmap read-back -> evict -> read_direct.
    {
        std::vector<uint8_t> src_storage(block + 64);
        uint8_t * src = src_storage.data() + 13; // intentionally unaligned src pointer
        for (size_t i = 0; i < block; ++i) {
            src[i] = uint8_t((i * 131 + (i >> 8) * 17 + 7) & 0xFF);
        }
        ok = require(backing.write_direct(0, src, block), "11a: write_direct(0, 2 MiB) succeeded") && ok;

#if defined(__APPLE__)
        size_t res_write = 999;
        ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_write) && res_write == 0,
                     "11a: macOS write_direct bypassed UBC (0 resident pages)") && ok;
#elif defined(__linux__)
        size_t res_write = 999;
        if (backing.is_direct_io()) {
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_write) && res_write == 0,
                         "11a: Linux O_DIRECT write_direct bypassed page cache (0 resident pages)") && ok;
        }
#endif

        // Read back through mmap view -> must match write_direct byte-for-byte.
        ok = require(std::memcmp(backing.data(), src, block) == 0,
                     "11a: mmap read-back matches write_direct byte-for-byte") && ok;

#if defined(__linux__) || defined(__APPLE__)
        size_t res_before = 0;
        size_t res_after = 999;
        {
            const size_t os_ps = size_t(ps_long);
            ok = require(count_resident_pages(backing.data(), block, os_ps, res_before) && res_before > 0,
                         "11a: mmap read faulted pages into OS cache") && ok;
            backing.evict_pages(0, block, /*dirty=*/false);
#if defined(__APPLE__)
            ok = require(count_resident_pages(backing.data(), block, os_ps, res_after) && res_after == 0,
                         "11a: macOS evict_pages dropped UBC residency to 0") && ok;
#elif defined(__linux__)
            if (!on_ram_fs) {
                ok = require(count_resident_pages(backing.data(), block, os_ps, res_after) && res_after == 0,
                             "11a: Linux evict_pages dropped page-cache residency to 0") && ok;
            }
#endif
        }
#endif

        // Direct read back into unaligned destination buffer must match byte-for-byte without repopulating cache.
        std::vector<uint8_t> dst_storage(block + 64, 0xA5);
        uint8_t * dst = dst_storage.data() + 19;
        ok = require(backing.read_direct(0, dst, block), "11a: read_direct(0, 2 MiB) succeeded") && ok;
        ok = require(std::memcmp(dst, src, block) == 0, "11a: read_direct matches write_direct byte-for-byte") && ok;
#if defined(__APPLE__)
        {
            size_t res_read = 999;
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_read) && res_read == 0,
                         "11a: macOS read_direct kept UBC residency at 0") && ok;
            std::printf("kv_backing[%s] mincore(2MiB/%zuB): after_write=%zu after_mmap=%zu after_evict=%zu after_read=%zu\n",
                        tag, size_t(ps_long), res_write, res_before, res_after, res_read);
        }
#elif defined(__linux__)
        if (backing.is_direct_io()) {
            size_t res_read = 999;
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_read) && res_read == 0,
                         "11a: Linux O_DIRECT read_direct kept page-cache residency at 0") && ok;
            std::printf("kv_backing[%s] mincore(2MiB/%zuB): after_write=%zu after_mmap=%zu after_evict=%zu after_read=%zu\n",
                        tag, size_t(ps_long), res_write, res_before, res_after, res_read);
        }
#endif
    }

    // 11b: CRITICAL mixed mmap-write + read_direct coherency (simulating single-token KV append on SSD layer).
    {
        const size_t off = block;
        std::vector<uint8_t> expected(block);
        for (size_t i = 0; i < block; ++i) {
            expected[i] = uint8_t((i * 29 + 3) & 0xFF);
        }
        ok = require(backing.write_direct(off, expected.data(), block), "11b: initial write_direct succeeded") && ok;

        // Mutate scattered rows directly through mmap (making those pages DIRTY in OS page cache).
        auto * mapped = static_cast<uint8_t *>(backing.data()) + off;
        for (size_t k = 0; k < 64; ++k) {
            const size_t pos = (k * 31337) % (block - 256);
            for (size_t j = 0; j < 256; ++j) {
                const uint8_t v = uint8_t((k * 19 + j * 7 + 113) & 0xFF);
                mapped[pos + j]   = v;
                expected[pos + j] = v;
            }
        }

        // evict_pages(..., dirty=false) MUST NEVER discard dirty mmap writes!
        backing.evict_pages(off, block, /*dirty=*/false);

        // read_direct MUST flush dirty mmap pages first and return the exact latest bytes!
        std::vector<uint8_t> got_storage(block + 64, 0x5A);
        uint8_t * got = got_storage.data() + 17;
        ok = require(backing.read_direct(off, got, block), "11b: read_direct after mmap writes succeeded") && ok;
        ok = require(std::memcmp(got, expected.data(), block) == 0,
                     "11b: read_direct sees all recent in-place mmap writes coherently") && ok;

        // Overwrite entire block via mmap again (dirty), then evict_pages(..., dirty=true):
        // must flush cleanly, drop OS page cache to 0, and preserve every byte for both read_direct and mmap!
        for (size_t i = 0; i < block; ++i) {
            const uint8_t v = uint8_t((i * 73 + (i >> 10) * 11 + 41) & 0xFF);
            mapped[i]   = v;
            expected[i] = v;
        }
        backing.evict_pages(off, block, /*dirty=*/true);
#if defined(__APPLE__)
        {
            size_t res = 999;
            ok = require(count_resident_pages(mapped, block, size_t(ps_long), res) && res == 0,
                         "11b: macOS evict_pages(dirty=true) flushed and evicted UBC to 0") && ok;
        }
#elif defined(__linux__)
        if (!on_ram_fs) {
            size_t res = 999;
            ok = require(count_resident_pages(mapped, block, size_t(ps_long), res) && res == 0,
                         "11b: Linux evict_pages(dirty=true) flushed and evicted page cache to 0") && ok;
        }
#endif
        std::fill(got, got + block, 0);
        ok = require(backing.read_direct(off, got, block) && std::memcmp(got, expected.data(), block) == 0,
                     "11b: read_direct after evict_pages(dirty=true) matches byte-for-byte") && ok;
        ok = require(std::memcmp(mapped, expected.data(), block) == 0,
                     "11b: mmap read-back after evict_pages(dirty=true) matches byte-for-byte") && ok;
    }

    // 11c: Partial head/tail unaligned write_direct & read_direct RMW preservation + tail bounds checks.
    {
        const size_t base_off = 2 * block;
        const size_t span     = 4 * ps;
        std::vector<uint8_t> expected(span);
        auto * mapped = static_cast<uint8_t *>(backing.data()) + base_off;
        // Seed via mmap (dirty!) so partial-block RMW must also preserve dirty untouched neighbor bytes!
        for (size_t i = 0; i < span; ++i) {
            expected[i] = uint8_t((i * 17 + 99) & 0xFF);
            mapped[i]   = expected[i];
        }

        // Cross-page unaligned write starting mid-page 0 and ending mid-page 2.
        const size_t patch_off = 137;
        const size_t patch_len = 2 * ps - 311;
        std::vector<uint8_t> patch(patch_len);
        for (size_t i = 0; i < patch_len; ++i) {
            patch[i] = uint8_t((i * 53 + 21) & 0xFF);
            expected[patch_off + i] = patch[i];
        }
        ok = require(backing.write_direct(base_off + patch_off, patch.data(), patch_len),
                     "11c: cross-page unaligned write_direct succeeded") && ok;

        // Tiny intra-page unaligned write inside page 3 (both head and tail in same block).
        const size_t tiny_off = 3 * ps + 500;
        const size_t tiny_len = 123;
        std::vector<uint8_t> tiny(tiny_len);
        for (size_t i = 0; i < tiny_len; ++i) {
            tiny[i] = uint8_t((i * 97 + 5) & 0xFF);
            expected[tiny_off + i] = tiny[i];
        }
        ok = require(backing.write_direct(base_off + tiny_off, tiny.data(), tiny_len),
                     "11c: intra-page unaligned write_direct succeeded") && ok;

        // Verify via BOTH read_direct and mmap that neighbor bytes were preserved intact.
        std::vector<uint8_t> check(span, 0);
        ok = require(backing.read_direct(base_off, check.data(), span) &&
                     std::memcmp(check.data(), expected.data(), span) == 0,
                     "11c: read_direct confirms partial-block RMW preserved untouched dirty neighbors") && ok;
        ok = require(std::memcmp(mapped, expected.data(), span) == 0,
                     "11c: mmap confirms partial-block RMW preserved untouched neighbors") && ok;

        // Unaligned sub-range read_direct spanning page boundaries.
        const size_t sub_off = 73;
        const size_t sub_len = 3 * ps - 91;
        std::vector<uint8_t> sub_got(sub_len, 0);
        ok = require(backing.read_direct(base_off + sub_off, sub_got.data(), sub_len) &&
                     std::memcmp(sub_got.data(), expected.data() + sub_off, sub_len) == 0,
                     "11c: unaligned cross-page read_direct succeeded byte-for-byte") && ok;

        // Unaligned tail at the very end of logical_bytes (testing padded alloc_bytes).
        const size_t tail_off = total_bytes - 777;
        std::vector<uint8_t> tail_src(777), tail_got(777, 0);
        for (size_t i = 0; i < tail_src.size(); ++i) { tail_src[i] = uint8_t((i * 41 + 9) & 0xFF); }
        ok = require(backing.write_direct(tail_off, tail_src.data(), tail_src.size()) &&
                     backing.read_direct(tail_off, tail_got.data(), tail_got.size()) &&
                     std::memcmp(tail_got.data(), tail_src.data(), tail_src.size()) == 0,
                     "11c: tail write_direct/read_direct at logical_bytes boundary succeeded") && ok;

        // Out-of-bounds write_direct / read_direct must cleanly return false.
        uint8_t dummy = 0;
        ok = require(!backing.write_direct(total_bytes, &dummy, 1), "11c: OOB write_direct returns false") && ok;
        ok = require(!backing.read_direct(total_bytes, &dummy, 1), "11c: OOB read_direct returns false") && ok;
    }

    return ok;
}

// Test 12: End-to-end llama_kv_cache Tier-3 SSD Direct I/O layout, disjoint OS pages, evict, clear(true), and restore.
bool test_kv_cache_ssd_direct_io_lifecycle(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    using T = llama_kv_cache::kv_tier;

    // 12a: F32 3-tier cache: verify every SSD layer's K and V occupy strictly disjoint OS pages,
    //      mmap updates while spilled survive evict_ssd_pages(true) + read_direct restore, and clear(true) zeroes cleanly.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true, size,
            /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->resident_cells  = grow;
        budget->device_limit[&gpu.device]  = 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force all overflow straight to Tier-3 SSD!
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "12a: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            write_cells(ctx, kv, n_layer, 0, grow);
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12a: spilled layers to SSD") && ok;
            ok = require(llama_kv_cache::has_ssd_backing_for_budget(budget.get()),
                         "12a: budget registry reports active SSD backing") && ok;

            const size_t align = ssd::kv_backing::alignment();
            ok = require(kv.ssd_backing_alignment() >= align, "12a: SSD alignment >= OS page size") && ok;

            // Verify every SSD-backed K and V tensor starts on an OS-page boundary and occupies disjoint pages.
            std::vector<uintptr_t> addrs;
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (kv.get_layer_tier(int32_t(il)) != T::SSD) {
                    continue;
                }
                ggml_tensor * tk = view(ctx, kv, 0, il, 2 * grow);
                ggml_tensor * tv = view(ctx, kv, 1, il, 2 * grow);
                const uintptr_t ak = reinterpret_cast<uintptr_t>(tk->data);
                const uintptr_t av = reinterpret_cast<uintptr_t>(tv->data);
                ok = require((ak % align) == 0 && (av % align) == 0,
                             "12a: SSD K/V tensor data pointers are OS-page aligned") && ok;
                addrs.push_back(ak);
                addrs.push_back(av);
            }
            ok = require(addrs.size() == 2 * size_t(n_layer), "12a: all 4 layers (8 K/V tensors) placed on SSD") && ok;
            std::sort(addrs.begin(), addrs.end());
            for (size_t i = 1; i < addrs.size(); ++i) {
                ok = require(addrs[i] - addrs[i - 1] >= align,
                             "12a: adjacent SSD K/V tensors occupy strictly disjoint OS pages") && ok;
            }

            // Verify spilled 0..16 data survived Direct I/O write, then append 16..32 via mmap,
            // flush+evict via budget hook, and restore all layers back to RESIDENT via read_direct!
            ok = check_values(ctx, kv, n_layer, grow, "12a: initial spill preserved 0..16 via write_direct") && ok;
            write_cells(ctx, kv, n_layer, grow, 2 * grow);
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
            ok = check_values(ctx, kv, n_layer, 2 * grow, "12a: post-evict_ssd_pages preserved 0..32") && ok;

            // Trim back to grow -> promotes SSD layers back to RESIDENT via read_direct!
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && !llama_kv_cache::has_ssd_backing_for_budget(budget.get()),
                         "12a: trim restored all SSD layers and released backing") && ok;
            ok = check_values(ctx, kv, n_layer, grow, "12a: read_direct restore preserved 0..16 bit-exact") && ok;

            // Re-spill to SSD, then test clear(true) zeroes SSD layers cleanly via write_direct!
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12a: re-spilled to SSD") && ok;
            kv.clear(/*data=*/true);
            for (uint32_t il = 0; il < n_layer && ok; ++il) {
                if (kv.get_layer_tier(int32_t(il)) != T::SSD) { continue; }
                for (int kind = 0; kind < 2 && ok; ++kind) {
                    ggml_tensor * t = view(ctx, kv, kind, il, 2 * grow);
                    std::vector<float> buf(2 * grow * row, 1.0f);
                    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
                    for (float v : buf) {
                        if (v != 0.0f) {
                            ok = require(false, "12a: clear(true) zeroed all SSD cells");
                            break;
                        }
                    }
                }
            }
        }
        ggml_free(ctx);
    }

    // 12b: F16 -> dynamic Q8_0 Direct I/O spill to SSD, post-evict bit-exact restore, and SSD F16 clear(true).
    {
        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_LLAMA;
        model->hparams.n_layer = 2;
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        model->hparams.n_head_kv_arr[0] = 2;
        model->hparams.n_head_kv_arr[1] = 2;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false, /*unified=*/true, size,
            /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->resident_cells  = grow;
        // 128 elems F16 = 256 B K + 256 B V = 512 B/cell/layer -> 2 layers * 16 cells = 16384 B.
        budget->device_limit[&gpu.device]  = 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force direct F16 -> Q8_0 SSD write_direct!
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "12b: dynamic Q8 SSD budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        if (ok) {
            for (int kind = 0; kind < 2; ++kind) {
                for (uint32_t il = 0; il < 2; ++il) {
                    ggml_tensor * t = view(ctx, kv, kind, il, grow);
                    std::vector<ggml_fp16_t> buf(grow * 128);
                    for (size_t i = 0; i < buf.size(); ++i) {
                        buf[i] = ggml_fp32_to_fp16(float(((int(i * 13 + il * 7 + kind * 31) % 101) - 50)) * 0.125f);
                    }
                    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                }
            }
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing() && kv.get_n_layers_quantized() == 2 &&
                         kv.get_n_layers_in_tier(T::SSD) == 2,
                         "12b: F16 -> Q8_0 chunked write_direct spilled both layers to SSD") && ok;

            // Snapshot exact Q8_0 bytes while spilled on SSD, evict pages, then trim to restore via read_direct.
            std::vector<std::vector<uint8_t>> snap(4);
            const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_0, 128) * grow;
            for (int kind = 0; kind < 2; ++kind) {
                for (uint32_t il = 0; il < 2; ++il) {
                    auto & s = snap[size_t(kind) * 2 + il];
                    s.resize(q8_bytes);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, 2 * grow), s.data(), 0, q8_bytes);
                }
            }
            kv.evict_ssd_pages(/*flush_dirty=*/true);
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && kv.get_n_layers_in_tier(T::RESIDENT) == 2 &&
                         kv.get_n_layers_quantized() == 2,
                         "12b: restored both Q8_0 layers from SSD via read_direct") && ok;
            for (int kind = 0; kind < 2 && ok; ++kind) {
                for (uint32_t il = 0; il < 2 && ok; ++il) {
                    std::vector<uint8_t> got(q8_bytes, 0xCC);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, grow), got.data(), 0, q8_bytes);
                    ok = require(got == snap[size_t(kind) * 2 + il],
                                 "12b: restored Q8_0 bytes match SSD snapshot bit-for-bit") && ok;
                }
            }

            // Re-spill Q8_0 to SSD and invoke clear(true) at 2 * grow -> SSD layers remain Q8_0
            // (avoiding F16 staging inflation while still spilled) and clear(true) zeroes the Q8_0 bytes.
            // Subsequent trim_cells(grow) promotes both SSD Q8_0 layers directly back to RESIDENT F16.
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12b: re-spilled Q8_0 to SSD") && ok;
            kv.clear(/*data=*/true);
            ok = require(kv.get_n_layers_quantized() == 2 && kv.get_n_layers_in_tier(T::SSD) == 2,
                         "12b: clear(true) kept unpromotable SSD layers Q8_0") && ok;
            const size_t q8_all_bytes = ggml_row_size(GGML_TYPE_Q8_0, 128) * 2 * grow;
            for (int kind = 0; kind < 2 && ok; ++kind) {
                for (uint32_t il = 0; il < 2 && ok; ++il) {
                    std::vector<uint8_t> got(q8_all_bytes, 0xFF);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, 2 * grow), got.data(), 0, q8_all_bytes);
                    for (uint8_t b : got) {
                        if (b != 0) {
                            ok = require(false, "12b: clear(true) zeroed SSD Q8_0 bytes via zero_direct");
                            break;
                        }
                    }
                }
            }
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && kv.get_n_layers_in_tier(T::RESIDENT) == 2 &&
                         kv.get_n_layers_quantized() == 0,
                         "12b: trim_cells(grow) promoted cleared SSD Q8_0 layers back to RESIDENT F16") && ok;
        }
        ggml_free(ctx);
    }

    return ok;
}

struct test_aligned_buf {
    void * ptr = nullptr;
    size_t cap = 0;

    ~test_aligned_buf() { reset(); }
    void reset() noexcept {
        if (!ptr) { return; }
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }
    bool alloc(size_t bytes, size_t align = 65536) noexcept {
        reset();
        const size_t a = std::max<size_t>(align, size_t(4096));
        const size_t padded = (bytes + a - 1) & ~(a - 1);
#ifdef _WIN32
        ptr = _aligned_malloc(padded, a);
        if (!ptr) { return false; }
#else
        if (posix_memalign(&ptr, a, padded) != 0 || !ptr) {
            ptr = nullptr;
            return false;
        }
#endif
        cap = padded;
        return true;
    }
    uint8_t * u8() const noexcept { return static_cast<uint8_t *>(ptr); }
};

// Test 13: Parallel ssd::io::read_ring read_direct (>= 8 MiB), concurrent async begin/wait_read_direct,
// unaligned fallback, flush_for_direct_read batching, contains(), and zero_direct().
bool test_kv_backing_async_read_ring_and_zero_direct(const std::filesystem::path & directory, const char * tag) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
#if defined(__linux__) || defined(__APPLE__)
    const size_t os_ps = size_t(sysconf(_SC_PAGESIZE));
#endif
#if defined(__linux__)
    const bool on_ram_fs = is_linux_ram_fs(directory);
#endif

    // 20 MiB backing + unaligned tail to exercise parallel multi-MiB ring batches & two concurrent 8 MiB reads.
    const size_t region = size_t(8) << 20;
    const size_t total_bytes = 2 * region + (size_t(4) << 20) + 4321;
    ssd::kv_backing backing(directory, total_bytes);
    const size_t ps = backing.page_alignment();

    // 13a: contains() boundary checks (including empty/end/before/wraparound).
    {
        auto * base = static_cast<uint8_t *>(backing.data());
        size_t off = 12345;
        ok = require(backing.contains(base, 1, &off) && off == 0, "13a: contains(base, 1)") && ok;
        ok = require(backing.contains(base + 4096, total_bytes - 4096, &off) && off == 4096, "13a: contains(mid..end)") && ok;
        ok = require(!backing.contains(base + total_bytes, 0, &off), "13a: contains(end, 0) is false") && ok;
        ok = require(!backing.contains(base + total_bytes - 10, 11, &off), "13a: contains OOB end is false") && ok;
        ok = require(!backing.contains(base + 16, SIZE_MAX, &off), "13a: contains wraparound is false") && ok;
        ok = require(!backing.contains(nullptr, 1, &off), "13a: contains(nullptr) is false") && ok;
        uint8_t stack_byte = 0;
        ok = require(!backing.contains(&stack_byte, 1, &off), "13a: contains(unrelated) is false") && ok;
    }

    // Seed two 8 MiB aligned regions via write_direct.
    test_aligned_buf src_a, src_b, dst_a, dst_b;
    ok = require(src_a.alloc(region, 65536) && src_b.alloc(region, 65536) &&
                 dst_a.alloc(region, 65536) && dst_b.alloc(region, 65536),
                 "13: allocated 64 KiB aligned 8 MiB buffers") && ok;
    if (!ok) {
        return false;
    }
    for (size_t i = 0; i < region; ++i) {
        src_a.u8()[i] = uint8_t((i * 131 + (i >> 12) * 19 + 7) & 0xFF);
        src_b.u8()[i] = uint8_t((i * 73 + (i >> 11) * 41 + 91) & 0xFF);
    }

    ok = require(backing.write_direct(0, src_a.ptr, region), "13b: write_direct region A (8 MiB)") && ok;
    ok = require(backing.write_direct(region, src_b.ptr, region), "13b: write_direct region B (8 MiB)") && ok;

    // 13b: Parallel sync read_direct (8 MiB >= 2 MiB threshold -> triggers ssd::io::read_ring).
    std::memset(dst_a.ptr, 0xCC, region);
    ok = require(backing.read_direct(0, dst_a.ptr, region), "13b: parallel sync read_direct (8 MiB)") && ok;
    ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0, "13b: parallel read_direct byte parity") && ok;
    const std::string backend_name = backing.async_backend_name();
    std::printf("kv_backing_async[%s]: direct_io=%d backend=%s\n",
                tag, backing.is_direct_io() ? 1 : 0, backend_name.c_str());
#if defined(__APPLE__)
    ok = require(backend_name == "pool_ring", "13b: macOS initializes pool_ring") && ok;
    {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), region, os_ps, res) && res == 0,
                     "13b: macOS parallel pool_ring read_direct keeps UBC residency at 0") && ok;
    }
#elif defined(__linux__)
    if (backing.is_direct_io()) {
        ok = require(backend_name == "io_uring" || backend_name == "pool_ring",
                     "13b: Linux initializes io_uring or pool_ring fallback") && ok;
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), region, os_ps, res) && res == 0,
                     "13b: Linux O_DIRECT read_ring keeps page-cache residency at 0") && ok;
    }
#elif defined(_WIN32)
    if (backing.is_direct_io()) {
        ok = require(backend_name == "ioring" || backend_name == "overlapped",
                     "13b: Windows initializes ioring or overlapped") && ok;
    }
#endif

    // 13c: Two overlapping async begin_read_direct calls drained out of order (t2 then t1).
    std::memset(dst_a.ptr, 0x33, region);
    std::memset(dst_b.ptr, 0x55, region);
    const uint64_t t1 = backing.begin_read_direct(0, dst_a.ptr, region);
    const uint64_t t2 = backing.begin_read_direct(region, dst_b.ptr, region);
    ok = require(t1 != 0 && t2 != 0 && t1 != t2, "13c: overlapping async tokens are distinct and non-zero") && ok;
    ok = require(backing.wait_read_direct(t2), "13c: wait_read_direct(t2) succeeded") && ok;
    ok = require(backing.wait_read_direct(t1), "13c: wait_read_direct(t1) succeeded") && ok;
    ok = require(!backing.wait_read_direct(t1), "13c: duplicate wait_read_direct returns false") && ok;
    ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0 &&
                 std::memcmp(dst_b.ptr, src_b.ptr, region) == 0,
                 "13c: overlapping async reads match byte-for-byte") && ok;
    const uint64_t t0 = backing.begin_read_direct(0, dst_a.ptr, 0);
    ok = require(t0 != 0 && backing.wait_read_direct(t0), "13c: zero-length async read succeeds") && ok;
    ok = require(backing.begin_read_direct(total_bytes, dst_a.ptr, 1) == 0, "13c: OOB async read returns 0") && ok;
    ok = require(backing.begin_read_direct(0, nullptr, 4096) == 0, "13c: null dst async read returns 0") && ok;
#if defined(__APPLE__)
    {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), 2 * region, os_ps, res) && res == 0,
                     "13c: macOS overlapping async pool_ring keeps UBC residency at 0") && ok;
    }
#elif defined(__linux__)
    if (backing.is_direct_io()) {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), 2 * region, os_ps, res) && res == 0,
                     "13c: Linux overlapping async read_ring keeps page-cache residency at 0") && ok;
    }
#endif

    // 13d: Unaligned offset, unaligned length, and unaligned dst via async begin/wait_read_direct.
    {
        const size_t u_off = 197;
        const size_t u_len = 3 * ps + 513;
        std::vector<uint8_t> u_storage(u_len + 64, 0xEE);
        uint8_t * u_dst = u_storage.data() + 23;
        const uint64_t tu = backing.begin_read_direct(u_off, u_dst, u_len);
        ok = require(tu != 0 && backing.wait_read_direct(tu), "13d: unaligned async read succeeded") && ok;
        ok = require(std::memcmp(u_dst, src_a.u8() + u_off, u_len) == 0, "13d: unaligned async read byte parity") && ok;
    }

    // 13e: Dirty mmap writes + single flush_for_direct_read + chunked already_flushed=true reads (Windows batching).
    {
        auto * mapped = static_cast<uint8_t *>(backing.data());
        for (size_t k = 0; k < 32; ++k) {
            const size_t pos = k * (size_t(256) << 10) + 128;
            for (size_t j = 0; j < 256; ++j) {
                const uint8_t v = uint8_t((k * 37 + j * 13 + 5) & 0xFF);
                mapped[pos + j]  = v;
                src_a.u8()[pos + j] = v;
            }
        }
        const bool flushed = backing.flush_for_direct_read(0, region);
        ok = require(flushed, "13e: flush_for_direct_read succeeded") && ok;
        std::memset(dst_a.ptr, 0, region);
        const size_t half = region / 2;
        const uint64_t th = backing.begin_read_direct(0, dst_a.u8(), half, /*already_flushed=*/true);
        ok = require(th != 0 && backing.wait_read_direct(th), "13e: already_flushed async read 1st half") && ok;
        ok = require(backing.read_direct(half, dst_a.u8() + half, half, /*already_flushed=*/true),
                     "13e: already_flushed sync read 2nd half") && ok;
        ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0,
                     "13e: single flush_for_direct_read made dirty mmap writes coherent across chunks") && ok;
    }

    // 13f: zero_direct() aligned multi-MiB + unaligned head/tail preserving dirty neighbor bytes + mincore() == 0.
    {
        const size_t z_base = 2 * region;
        const size_t z_span = size_t(4) << 20;
        auto * mapped = static_cast<uint8_t *>(backing.data()) + z_base;
        std::vector<uint8_t> expected(z_span);
        for (size_t i = 0; i < z_span; ++i) {
            const uint8_t v = uint8_t((i * 59 + 17) & 0xFF);
            mapped[i]   = v; // dirty mmap pages!
            expected[i] = v;
        }
        // Zero an unaligned interior spanning multiple OS pages (2 MiB + unaligned head/tail).
        const size_t z_off = 317;
        const size_t z_len = (size_t(2) << 20) + 3 * ps - 521;
        std::fill(expected.begin() + static_cast<std::ptrdiff_t>(z_off),
                  expected.begin() + static_cast<std::ptrdiff_t>(z_off + z_len), uint8_t(0));
        ok = require(backing.zero_direct(z_base + z_off, z_len), "13f: unaligned multi-MiB zero_direct succeeded") && ok;

#if defined(__APPLE__)
        {
            size_t res = 999;
            ok = require(count_resident_pages(mapped + align, size_t(2) << 20, os_ps, res) && res == 0,
                         "13f: macOS zero_direct left UBC residency at 0") && ok;
        }
#elif defined(__linux__)
        if (!on_ram_fs) {
            size_t res = 999;
            ok = require(count_resident_pages(mapped + align, size_t(2) << 20, os_ps, res) && res == 0,
                         "13f: Linux zero_direct left page-cache residency at 0") && ok;
        }
#endif
        test_aligned_buf z_got;
        ok = require(z_got.alloc(z_span, 65536), "13f: alloc z_got") && ok;
        ok = require(backing.read_direct(z_base, z_got.ptr, z_span) &&
                     std::memcmp(z_got.ptr, expected.data(), z_span) == 0,
                     "13f: read_direct confirms zero_direct cleared interior and preserved dirty neighbors") && ok;
        ok = require(std::memcmp(mapped, expected.data(), z_span) == 0,
                     "13f: mmap confirms zero_direct cleared interior and preserved dirty neighbors") && ok;

        // Multi-chunk write_direct(..., already_flushed=true) after single evict_pages(..., dirty=true).
        backing.evict_pages(z_base, z_span, /*dirty=*/true);
        const size_t chunk_sz = size_t(2) << 20;
        ok = require(backing.write_direct(z_base, src_a.u8(), chunk_sz, /*already_flushed=*/true) &&
                     backing.write_direct(z_base + chunk_sz, src_b.u8(), chunk_sz, /*already_flushed=*/true),
                     "13f: multi-chunk write_direct(already_flushed=true) succeeded") && ok;
        ok = require(backing.read_direct(z_base, z_got.ptr, z_span) &&
                     std::memcmp(z_got.u8(), src_a.u8(), chunk_sz) == 0 &&
                     std::memcmp(z_got.u8() + chunk_sz, src_b.u8(), chunk_sz) == 0,
                     "13f: multi-chunk write_direct(already_flushed=true) byte parity") && ok;
    }

    (void) align;
    return ok;
}

// Fake GPU backend exposing ggml_backend_kv_stream_v1 (configurable HOST_DIRECT flag) for testing
// ggml_sched_kv_worker_loop's ggml_backend_kv_direct_reader hook without needing hardware GPU drivers.
struct fake_gpu_kv_stream {
    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};
    ggml_backend             backend       = {};

    ggml_backend_kv_stream_i stream_api = {};
    std::atomic<uint64_t> copy_h2d_calls{0};
    std::atomic<uint64_t> patch_h2d_calls{0};
    std::atomic<uint64_t> wait_host_read_calls{0};
    std::atomic<uint64_t> pin_calls{0};
    std::atomic<uint64_t> unpin_calls{0};
    std::atomic<uint64_t> next_tok{1};

    static fake_gpu_kv_stream * s_active;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return &s_active->buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeKVStreamGPU"; }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == &s_active->buft || b == &s_active->growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return &s_active->growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) { return s_cpu_set_committed(buf, bytes); }
    static size_t get_committed(ggml_backend_buffer_t buf) { return s_cpu_get_committed(buf); }

    static void * kv_create(ggml_backend_t, ggml_backend_buffer_type_t) { return s_active; }
    static void   kv_destroy(void *) {}
    static uint64_t kv_record_release(void * ctx, ggml_backend_t) {
        return static_cast<fake_gpu_kv_stream *>(ctx)->next_tok.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_wait_release(void *, uint64_t) { return true; }
    static bool kv_copy_h2d(void * ctx, struct ggml_tensor * dst, size_t dst_off, const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        static_cast<fake_gpu_kv_stream *>(ctx)->copy_h2d_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static uint64_t kv_record_ready(void * ctx) {
        return static_cast<fake_gpu_kv_stream *>(ctx)->next_tok.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_wait_ready(void *, ggml_backend_t, uint64_t) { return true; }
    static bool kv_wait_host_read(void * ctx, uint64_t) {
        static_cast<fake_gpu_kv_stream *>(ctx)->wait_host_read_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool kv_pin_host_rw(ggml_backend_dev_t, void * buf, size_t size) {
        if (!buf || size == 0 || !s_active) { return false; }
        s_active->pin_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void kv_unpin_host_rw(ggml_backend_dev_t, void * buf) {
        if (!buf || !s_active) { return; }
        s_active->unpin_calls.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_patch_h2d(void * ctx, ggml_backend_t, struct ggml_tensor * dst, size_t dst_off,
                             const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        static_cast<fake_gpu_kv_stream *>(ctx)->patch_h2d_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void kv_synchronize(void *) {}
    static const struct ggml_backend_kv_stream_i * get_kv_stream_v1() { return &s_active->stream_api; }

    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable);
        }
        if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_STREAM_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_kv_stream_v1);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_PIN_HOST_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&kv_pin_host_rw);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_UNPIN_HOST_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&kv_unpin_host_rw);
        }
        return nullptr;
    }

    fake_gpu_kv_stream(ggml_backend_t cpu, bool host_direct) {
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        s_cpu_growable = llama_kv_growable_buft(cpu_dev);
        s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
        s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_proc_address = get_proc_address;

        device = *cpu_dev;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;

        backend = *cpu;
        backend.device = &device;

        stream_api.version        = GGML_BACKEND_KV_STREAM_VERSION;
        stream_api.size           = sizeof(stream_api);
        stream_api.flags          = host_direct ? GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT : 0u;
        stream_api.create         = kv_create;
        stream_api.destroy        = kv_destroy;
        stream_api.record_release = kv_record_release;
        stream_api.wait_release   = kv_wait_release;
        stream_api.copy_h2d       = kv_copy_h2d;
        stream_api.record_ready   = kv_record_ready;
        stream_api.wait_ready     = kv_wait_ready;
        stream_api.wait_host_read = kv_wait_host_read;
        stream_api.patch_h2d      = kv_patch_h2d;
        stream_api.synchronize    = kv_synchronize;

        s_active = this;
    }
    ~fake_gpu_kv_stream() { s_active = nullptr; }
};

fake_gpu_kv_stream * fake_gpu_kv_stream::s_active = nullptr;
ggml_backend_buffer_type_t fake_gpu_kv_stream::s_cpu_growable = nullptr;
bool (*fake_gpu_kv_stream::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_gpu_kv_stream::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

// Test 14: End-to-end ggml_backend_sched kv_direct_reader hook (staged ping-pong & HOST_DIRECT),
// verifying MADV_WILLNEED bypass, begin_prefetch/wait_prefetch, SET_ROWS patch coherency,
// clean drain on detach/free, and mincore() == 0 across SSD backing pages.
bool test_scheduler_kv_direct_reader(ggml_backend_t cpu, const std::filesystem::path & directory,
                                     const char * tag, bool host_direct) {
    bool ok = true;
    fake_gpu_kv_stream gpu(cpu, host_direct);

    // 4 layers, 256 floats (1024 B) per K/V row, 128 grown cells -> 128 KiB per tensor (multiple OS pages).
    constexpr uint32_t nl = 4;
    constexpr uint32_t nh = 8;
    constexpr uint32_t hd = 32;
    constexpr uint32_t rw = nh * hd; // 256 floats = 1024 B/row
    constexpr uint32_t g_step = 64;
    constexpr uint32_t max_c  = 128;

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = nl;
    model->hparams.n_embd_head_k_full = hd;
    model->hparams.n_embd_head_v_full = hd;
    for (uint32_t il = 0; il < nl; ++il) {
        model->hparams.n_head_kv_arr[il] = nh;
    }

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
        max_c, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = g_step;
    budget->device_limit[&gpu.device]  = 0; // force ALL 4 layers to SSD on growth!
    budget->device_shared[&gpu.device] = host_direct;
    budget->host_limit                 = 0;
    budget->synchronize = [](int32_t) {};

    ok = require(kv.set_kv_spill(budget), "14: spill budget accepted") && ok;
    ggml_context * vctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    auto cell_val = [](uint32_t il, uint32_t c, uint32_t i) -> float {
        return float(il * 100000 + c * 300 + i);
    };

    const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
    for (uint32_t il = 0; il < nl; ++il) {
        ggml_tensor * tk = kv.get_k(vctx, int32_t(il), g_step, sinfo);
        std::vector<float> buf(g_step * rw);
        for (uint32_t c = 0; c < g_step; ++c) {
            for (uint32_t i = 0; i < rw; ++i) {
                buf[c * rw + i] = cell_val(il, c, i);
            }
        }
        ggml_backend_tensor_set(tk, buf.data(), 0, buf.size() * sizeof(float));
    }

    ok = require(kv.grow_cells(max_c) && kv.has_ssd_backing() &&
                 kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == nl,
                 "14: all 4 layers spilled to SSD") && ok;

    // Fill cells [g_step..max_c) via mmap, then flush & evict all SSD pages.
    for (uint32_t il = 0; il < nl; ++il) {
        ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
        std::vector<float> buf((max_c - g_step) * rw);
        for (uint32_t c = g_step; c < max_c; ++c) {
            for (uint32_t i = 0; i < rw; ++i) {
                buf[(c - g_step) * rw + i] = cell_val(il, c, i);
            }
        }
        ggml_backend_tensor_set(tk, buf.data(), g_step * rw * sizeof(float), buf.size() * sizeof(float));
    }
    llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);

#if defined(__linux__) || defined(__APPLE__)
    const size_t os_ps = size_t(sysconf(_SC_PAGESIZE));
    auto sum_k_resident = [&]() -> size_t {
        size_t total = 0;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            size_t r = 0;
            if (count_resident_pages(tk->data, ggml_nbytes(tk), os_ps, r)) {
                total += r;
            }
        }
        return total;
    };
#endif

    // Counting wrapper around llama_kv_cache::make_kv_direct_reader.
    struct counting_ctx {
        ggml_backend_kv_direct_reader inner;
        std::atomic<uint64_t> owns_true{0};
        std::atomic<uint64_t> read_calls{0};
        std::atomic<uint64_t> begin_calls{0};
        std::atomic<uint64_t> begin_already_flushed{0};
        std::atomic<uint64_t> wait_calls{0};
        std::atomic<uint64_t> flush_range_calls{0};
        std::atomic<uint64_t> flush_range_bytes{0};
        std::atomic<uint64_t> flush_all_calls{0};
        std::atomic<int64_t>  inflight{0};
    } cctx{};
    cctx.inner = llama_kv_cache::make_kv_direct_reader(budget.get());

    ggml_backend_kv_direct_reader hook{};
    hook.ctx = &cctx;
    hook.owns_range = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        const bool yes = c->inner.owns_range(c->inner.ctx, ptr, nbytes);
        if (yes) { c->owns_true.fetch_add(1, std::memory_order_relaxed); }
        return yes;
    };
    hook.is_direct_io = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        return c->inner.is_direct_io ? c->inner.is_direct_io(c->inner.ctx, ptr, nbytes) : true;
    };
    hook.read_range = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->read_calls.fetch_add(1, std::memory_order_relaxed);
        return c->inner.read_range(c->inner.ctx, src, dst, nbytes, already_flushed);
    };
    hook.begin_prefetch = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> uint64_t {
        auto * c = static_cast<counting_ctx *>(ctx);
        const uint64_t tok = c->inner.begin_prefetch(c->inner.ctx, src, dst, nbytes, already_flushed);
        if (tok != 0) {
            c->begin_calls.fetch_add(1, std::memory_order_relaxed);
            if (already_flushed) {
                c->begin_already_flushed.fetch_add(1, std::memory_order_relaxed);
            }
            c->inflight.fetch_add(1, std::memory_order_relaxed);
        }
        return tok;
    };
    hook.wait_prefetch = [](void * ctx, uint64_t tok) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->wait_calls.fetch_add(1, std::memory_order_relaxed);
        c->inflight.fetch_sub(1, std::memory_order_relaxed);
        return c->inner.wait_prefetch(c->inner.ctx, tok);
    };
    hook.flush_ranges = [](void * ctx, const void * const * ptrs, const size_t * sizes, size_t count, bool evict) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->flush_range_calls.fetch_add(1, std::memory_order_relaxed);
        uint64_t sum = 0;
        for (size_t i = 0; i < count; ++i) { sum += sizes[i]; }
        c->flush_range_bytes.fetch_add(sum, std::memory_order_relaxed);
        return c->inner.flush_ranges(c->inner.ctx, ptrs, sizes, count, evict);
    };
    hook.flush_all_dirty = [](void * ctx, bool force) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->flush_all_calls.fetch_add(1, std::memory_order_relaxed);
        return c->inner.flush_all_dirty(c->inner.ctx, force);
    };
    hook.is_page_cache_allowed = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        return c->inner.is_page_cache_allowed && c->inner.is_page_cache_allowed(c->inner.ctx, ptr, nbytes);
    };

    // 14a: Pure read pass across 4 separate GPU splits (interleaved with CPU adds so each layer is its own group).
    {
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> gpu_ops, cpu_ops;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            gpu_ops.push_back(r);
            if (acc) {
                ggml_tensor * s = ggml_add(gctx, acc, r);
                cpu_ops.push_back(s);
                acc = s;
            } else {
                ggml_tensor * s = ggml_scale(gctx, r, 1.0f);
                cpu_ops.push_back(s);
                acc = s;
            }
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
        ggml_build_forward_expand(gf, acc);
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14a: graph allocated") && ok;
        const int32_t cell = 99;
        ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14a: graph computed") && ok;

        std::vector<float> out(rw);
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) { want += cell_val(il, uint32_t(cell), i); }
            if (out[i] != want) {
                std::fprintf(stderr, "FAIL: 14a[%s,hd=%d] out[%u]=%g want=%g\n", tag, int(host_direct), i, out[i], want);
                ok = false;
            }
        }
        ok = require(cctx.owns_true.load() >= nl, "14a: direct reader owned SSD KV layers") && ok;
        ok = require(cctx.begin_calls.load() >= nl, "14a: async begin_prefetch used for all 4 layers") && ok;
        ok = require(cctx.wait_calls.load() == cctx.begin_calls.load() && cctx.inflight.load() == 0,
                     "14a: all async prefetches drained cleanly") && ok;
        ok = require(cctx.begin_already_flushed.load() >= nl,
                     "14a: pure read pass streamed with already_flushed=true (zero per-tensor fsync)") && ok;
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched),
                     "14a: pure read pass finished cleanly with no full-layer sweep") && ok;
        if (host_direct) {
            // Group 0 is read straight into input_cpy->data without copy_h2d!
            ok = require(gpu.copy_h2d_calls.load() < nl,
                         "14a: HOST_DIRECT skipped intermediate copy_h2d on direct-into-shared-memory reads") && ok;
            ok = require(gpu.pin_calls.load() == 0,
                         "14a: HOST_DIRECT did not pin host staging buffers") && ok;
        } else {
            ok = require(gpu.pin_calls.load() >= 1 && gpu.wait_host_read_calls.load() >= 1,
                         "14a: discrete GPU pinned direct_stage and waited host read before reuse") && ok;
        }
#if defined(__APPLE__)
        {
            const size_t res = sum_k_resident();
            ok = require(res == 0, "14a: macOS scheduler direct reader kept UBC residency at 0 (MADV_WILLNEED skipped)") && ok;
        }
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            const size_t res = sum_k_resident();
            ok = require(res == 0, "14a: Linux scheduler direct reader kept page-cache residency at 0 (MADV_WILLNEED skipped)") && ok;
        }
#endif
        std::printf("kv_sched_reader[%s,hd=%d]: owns=%llu begin=%llu wait=%llu read=%llu copy_h2d=%llu\n",
                    tag, int(host_direct),
                    (unsigned long long) cctx.owns_true.load(),
                    (unsigned long long) cctx.begin_calls.load(),
                    (unsigned long long) cctx.wait_calls.load(),
                    (unsigned long long) cctx.read_calls.load(),
                    (unsigned long long) gpu.copy_h2d_calls.load());

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14a: all pinned direct_stage buffers unpinned cleanly on detach/free") && ok;
    }

    // 14b: SET_ROWS patch coherency (CPU updates row 105 on every SSD layer; GPU reads BOTH row 20 and row 105),
    // followed by post-decode evict_ssd_pages_for_budget(..., true) and a pure direct-read verification pass.
    {
        const int32_t old_cell = 20;
        const int32_t new_cell = 105;
        auto patch_val = [](uint32_t il, uint32_t i) -> float {
            return float(7000000 + il * 1000 + i);
        };

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 2);
        ggml_set_input(read_ids);

        std::vector<ggml_tensor *> write_vals;
        std::vector<ggml_tensor *> gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14b: SET_ROWS+GET_ROWS graph allocated") && ok;
        const int64_t widx = new_cell;
        const int32_t rids[2] = { old_cell, new_cell };
        ggml_backend_tensor_set(write_idx, &widx, 0, sizeof(widx));
        ggml_backend_tensor_set(read_ids, rids, 0, sizeof(rids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = patch_val(il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14b: SET_ROWS graph computed") && ok;

        std::vector<float> out(2 * rw);
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want_old = 0.0f;
            float want_new = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                want_old += cell_val(il, uint32_t(old_cell), i);
                want_new += patch_val(il, i);
            }
            if (out[i] != want_old || out[rw + i] != want_new) {
                std::fprintf(stderr, "FAIL: 14b[%s,hd=%d] i=%u old=%g(%g) new=%g(%g)\n",
                             tag, int(host_direct), i, out[i], want_old, out[rw + i], want_new);
                ok = false;
            }
        }
        ok = require(cctx.inflight.load() == 0, "14b: zero inflight prefetches after SET_ROWS pass") && ok;
        ok = require(gpu.patch_h2d_calls.load() > 0, "14b: interleaved SET_ROWS triggered live patch_h2d over prefetched SSD KV") && ok;

        // Simulate post-1-token-decode eviction and confirm mincore() == 0 AND persisted rows via Direct I/O read.
        llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14b: macOS post-decode evict dropped UBC to 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14b: Linux post-decode evict dropped page cache to 0") && ok;
        }
#endif
        for (uint32_t il = 0; il < nl && ok; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            test_aligned_buf verify_buf;
            ok = require(verify_buf.alloc(ggml_nbytes(tk), 65536), "14b: alloc verify_buf") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk->data, verify_buf.ptr, ggml_nbytes(tk), /*already_flushed=*/false),
                         "14b: direct read after post-decode evict succeeded") && ok;
            const float * f = reinterpret_cast<const float *>(verify_buf.ptr);
            for (uint32_t i = 0; i < rw && ok; ++i) {
                if (f[size_t(new_cell) * rw + i] != patch_val(il, i) ||
                    f[size_t(old_cell) * rw + i] != cell_val(il, uint32_t(old_cell), i)) {
                    ok = require(false, "14b: direct read matches flushed SET_ROWS and old SSD rows");
                    break;
                }
            }
        }
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14b: macOS direct read left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14b: Linux direct read left page cache at 0") && ok;
        }
#endif
        // Intentionally free scheduler WITHOUT explicit nullptr detach to confirm sched_free drains safely.
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(cctx.inflight.load() == 0, "14b: zero inflight prefetches after sched_free") && ok;
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14b: all pinned direct_stage buffers unpinned cleanly on sched_free") && ok;
    }

    // 14c: Multi-token decode simulation verifying surgical dirty-page flush/evict, single batched
    // file sync per pass (<= 1 instead of nl), already_flushed=true across tokens, and mincore()==0.
    {
        const int32_t old_cell = 20;
        const int32_t r1_cell  = 106;
        const int32_t r2_cell  = 107;
        auto tok_val = [](uint32_t tok_id, uint32_t il, uint32_t i) -> float {
            return float(tok_id * 1000000 + il * 1000 + i);
        };

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 3);
        ggml_set_input(read_ids);

        std::vector<ggml_tensor *> write_vals, gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14c: decode graph allocated") && ok;

        const size_t full_k_bytes = size_t(nl) * max_c * rw * sizeof(float);
        const size_t page_align   = kv.ssd_backing_alignment();

        // Token 1: append r1 on a freshly attached scheduler over an already-clean backing.
        // Confirm re-attaching a scheduler does NOT force a redundant full-backing flush.
        const auto st_before_tok1 = kv.ssd_backing_stats();
        const int64_t w1 = r1_cell;
        const int32_t r1_ids[3] = { old_cell, r1_cell, old_cell };
        ggml_backend_tensor_set(write_idx, &w1, 0, sizeof(w1));
        ggml_backend_tensor_set(read_ids, r1_ids, 0, sizeof(r1_ids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(8, il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14c: token 1 computed") && ok;
        const auto st_before_fin1 = kv.ssd_backing_stats();
        ok = require(st_before_fin1.flush_bytes == st_before_tok1.flush_bytes &&
                     st_before_fin1.file_syncs == st_before_tok1.file_syncs,
                     "14c: new scheduler on already-clean backing skipped redundant initial full flush") && ok;
        const uint64_t fr_bytes_before1 = cctx.flush_range_bytes.load();
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14c: token 1 used surgical flush_ranges") && ok;
        const auto st_after_fin1 = kv.ssd_backing_stats();
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched),
                     "14c: repeated finish_ssd_pass with no new compute pass is idempotent") && ok;
        const auto st_after_fin1_dup = kv.ssd_backing_stats();
        ok = require(st_after_fin1_dup.flush_bytes == st_after_fin1.flush_bytes &&
                     st_after_fin1_dup.file_syncs == st_after_fin1.file_syncs,
                     "14c: repeated finish_ssd_pass issued zero extra flushes or syncs") && ok;
        const uint64_t fr_bytes_tok1 = cctx.flush_range_bytes.load() - fr_bytes_before1;
        ok = require(fr_bytes_tok1 == size_t(nl) * rw * sizeof(float) && fr_bytes_tok1 < full_k_bytes / 16,
                     "14c: token 1 surgical flush_ranges bytes << full backing size") && ok;
        ok = require(st_after_fin1.flush_bytes - st_before_fin1.flush_bytes <= size_t(nl) * page_align,
                     "14c: token 1 flushed at most 1 OS page per SSD tensor") && ok;
        ok = require(st_after_fin1.file_syncs - st_before_fin1.file_syncs <= 1,
                     "14c: token 1 issued at most 1 batched file sync (not per tensor)") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14c: macOS token 1 surgical evict left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14c: Linux token 1 surgical evict left page cache at 0") && ok;
        }
#endif

        // Token 2: append r2 while GPU reads old_cell, r1 (persisted by token 1), and r2 (live patched).
        const auto st_before_tok2 = kv.ssd_backing_stats();
        const uint64_t af_before_tok2 = cctx.begin_already_flushed.load();
        const uint64_t fr_bytes_before2 = cctx.flush_range_bytes.load();
        const int64_t w2 = r2_cell;
        const int32_t r2_ids[3] = { old_cell, r1_cell, r2_cell };
        ggml_backend_tensor_set(write_idx, &w2, 0, sizeof(w2));
        ggml_backend_tensor_set(read_ids, r2_ids, 0, sizeof(r2_ids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(9, il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14c: token 2 computed") && ok;
        const auto st_after_cmp2 = kv.ssd_backing_stats();
        ok = require(st_after_cmp2.file_syncs == st_before_tok2.file_syncs,
                     "14c: token 2 begin_pass + prefetch performed ZERO file syncs") && ok;
        ok = require(cctx.begin_already_flushed.load() - af_before_tok2 >= nl,
                     "14c: token 2 prefetched all layers with already_flushed=true") && ok;

        std::vector<float> out2(3 * rw);
        ggml_backend_tensor_get(acc, out2.data(), 0, out2.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want_old = 0.0f, want_r1 = 0.0f, want_r2 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                want_old += cell_val(il, uint32_t(old_cell), i);
                want_r1  += tok_val(8, il, i);
                want_r2  += tok_val(9, il, i);
            }
            if (out2[i] != want_old || out2[rw + i] != want_r1 || out2[2 * rw + i] != want_r2) {
                std::fprintf(stderr, "FAIL: 14c[%s,hd=%d] i=%u old=%g(%g) r1=%g(%g) r2=%g(%g)\n",
                             tag, int(host_direct), i,
                             out2[i], want_old, out2[rw + i], want_r1, out2[2 * rw + i], want_r2);
                ok = false;
            }
        }
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14c: token 2 used surgical flush_ranges") && ok;
        const auto st_after_fin2 = kv.ssd_backing_stats();
        const uint64_t fr_bytes_tok2 = cctx.flush_range_bytes.load() - fr_bytes_before2;
        ok = require(fr_bytes_tok2 == size_t(nl) * rw * sizeof(float) &&
                     st_after_fin2.flush_bytes - st_before_tok2.flush_bytes <= size_t(nl) * page_align,
                     "14c: token 2 total flushed bytes <= 1 OS page per SSD tensor") && ok;
        ok = require(st_after_fin2.file_syncs - st_before_tok2.file_syncs <= 1,
                     "14c: entire token 2 decode pass issued at most 1 file sync total") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14c: macOS token 2 surgical evict left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14c: Linux token 2 surgical evict left page cache at 0") && ok;
        }
#endif
        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14c: all pinned direct_stage buffers unpinned cleanly") && ok;
    }

    // 14d: Safety fallbacks: (i) non-SET_ROWS CPU write and (ii) CPU GET_ROWS read on SSD tensor
    // both cause finish_ssd_pass() to return false so caller runs full-layer eviction (mincore()==0).
    {
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        // (i) Non-SET_ROWS CPU write (ggml_cpy into layer 0 SSD row 5).
        {
            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
            });
            ggml_tensor * src = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, rw);
            ggml_set_input(src);
            ggml_tensor * k_store = kv.get_k_storage(0);
            ggml_tensor * row5 = ggml_view_1d(gctx, k_store, rw, 5 * k_store->nb[1]);
            ggml_tensor * cp = ggml_cpy(gctx, src, row5);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
            ggml_build_forward_expand(gf, cp);
            ggml_backend_sched_set_tensor_backend(sched, cp, cpu);
            ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14d(i): alloc") && ok;
            std::vector<float> vals(rw, 12345.5f);
            ggml_backend_tensor_set(src, vals.data(), 0, vals.size() * sizeof(float));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14d(i): compute") && ok;
            ok = require(!ggml_backend_sched_kv_finish_ssd_pass(sched),
                         "14d(i): non-SET_ROWS CPU write triggered full-evict safety fallback") && ok;
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
            ok = require(sum_k_resident() == 0, "14d(i): macOS fallback evict left UBC at 0") && ok;
#elif defined(__linux__)
            if (kv.ssd_backing_direct_io()) {
                ok = require(sum_k_resident() == 0, "14d(i): Linux fallback evict left page cache at 0") && ok;
            }
#endif
            ggml_tensor * tk0 = kv.get_k(vctx, 0, max_c, sinfo);
            test_aligned_buf vb;
            ok = require(vb.alloc(ggml_nbytes(tk0), 65536), "14d(i): alloc verify") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk0->data, vb.ptr, ggml_nbytes(tk0), /*already_flushed=*/true),
                         "14d(i): direct read with already_flushed=true sees fallback-flushed ggml_cpy") && ok;
            const float * f = reinterpret_cast<const float *>(vb.ptr);
            ok = require(f[5 * rw] == 12345.5f && f[5 * rw + rw - 1] == 12345.5f,
                         "14d(i): ggml_cpy row persisted cleanly") && ok;
            ggml_free(gctx);
        }

        // (ii) CPU GET_ROWS read directly from layer 1 SSD tensor.
        {
            ggml_backend_sched_reset(sched);
            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
            });
            ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_set_input(ids);
            ggml_tensor * k4 = kv.get_k(gctx, 1, max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
            ggml_build_forward_expand(gf, r);
            ggml_backend_sched_set_tensor_backend(sched, r, cpu);
            ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14d(ii): alloc") && ok;
            const int32_t cell = 12;
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14d(ii): compute") && ok;
            ok = require(!ggml_backend_sched_kv_finish_ssd_pass(sched),
                         "14d(ii): CPU GET_ROWS read triggered full-evict safety fallback") && ok;
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
            ok = require(sum_k_resident() == 0, "14d(ii): macOS fallback evict left UBC at 0") && ok;
#elif defined(__linux__)
            if (kv.ssd_backing_direct_io()) {
                ok = require(sum_k_resident() == 0, "14d(ii): Linux fallback evict left page cache at 0") && ok;
            }
#endif
            ggml_free(gctx);
        }

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
    }

    // 14e: Standalone kv_backing::read_direct(..., already_flushed=false) stays 100% coherent
    // after raw mmap writes even when clean_for_direct_read is true.
    {
        const size_t sz = size_t(256) << 10;
        ssd::kv_backing raw(directory, sz);
        ok = require(raw.is_clean_for_direct_read(), "14e: fresh preallocated backing starts clean") && ok;
        auto * mapped = static_cast<uint8_t *>(raw.data());
        constexpr uint32_t sentinel = 0xCAFEBABEu;
        const size_t off = 65536 + 128;
        std::memcpy(mapped + off, &sentinel, sizeof(sentinel));
        test_aligned_buf dst;
        ok = require(dst.alloc(65536, 65536), "14e: alloc dst") && ok;
        ok = require(raw.read_direct(65536, dst.ptr, 65536), "14e: standalone read_direct succeeded") && ok;
        uint32_t got = 0;
        std::memcpy(&got, static_cast<const uint8_t *>(dst.ptr) + 128, sizeof(got));
        ok = require(got == sentinel, "14e: standalone read_direct saw raw mmap write while clean flag was true") && ok;
    }

    // 14f: Bounded deferred dirty-tail coalescing across multi-token 1-token decode passes:
    // deferred passes skip per-token file syncs, preserve exact byte parity via patch_h2d overlay
    // (including across non-Windows tail-trimmed direct reads), flush automatically when exceeding
    // max_defer_bytes or on explicit finish_ssd_pass(sched), and return mincore() to 0.
    {
        kv.evict_ssd_pages(/*flush_dirty=*/true);
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        auto tok_val = [](uint32_t tok_id, uint32_t il, uint32_t i) -> float {
            return float(tok_id * 1000000 + il * 1000 + i);
        };
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 4);
        ggml_set_input(read_ids);
        std::vector<ggml_tensor *> write_vals, gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }
        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14f: alloc graph") && ok;

        const size_t page_align = kv.ssd_backing_alignment();
        const int32_t old_cell = 20;
        const int32_t d1_cell  = int32_t(max_c - 3);
        const int32_t d2_cell  = int32_t(max_c - 2);
        const int32_t d3_cell  = int32_t(max_c - 1);
        const size_t generous_defer = size_t(2) << 20;

        auto run_tok = [&](uint32_t tok_tag, int64_t wcell, const int32_t rids[4], size_t defer_cap, const char * lbl) {
            ggml_backend_tensor_set(write_idx, &wcell, 0, sizeof(wcell));
            ggml_backend_tensor_set(read_ids, rids, 0, 4 * sizeof(int32_t));
            for (uint32_t il = 0; il < nl; ++il) {
                std::vector<float> wbuf(rw);
                for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(tok_tag, il, i); }
                ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
            }
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, lbl) && ok;
            ok = require(ggml_backend_sched_kv_finish_ssd_pass_deferred(sched, defer_cap), lbl) && ok;
        };

        const auto st0 = kv.ssd_backing_stats();
        const int32_t ids1[4] = { old_cell, d1_cell, old_cell, d1_cell };
        run_tok(21, d1_cell, ids1, generous_defer, "14f: deferred tok 1");
        const int32_t ids2[4] = { old_cell, d1_cell, d2_cell, d1_cell };
        run_tok(22, d2_cell, ids2, generous_defer, "14f: deferred tok 2");
        const int32_t ids3[4] = { old_cell, d1_cell, d2_cell, d3_cell };
        run_tok(23, d3_cell, ids3, generous_defer, "14f: deferred tok 3");

        const auto st_def = kv.ssd_backing_stats();
        ok = require(st_def.file_syncs == st0.file_syncs && st_def.flush_batches == st0.flush_batches,
                     "14f: 3 consecutive deferred tail tokens issued ZERO file syncs") && ok;

        std::vector<float> out3(4 * rw);
        ggml_backend_tensor_get(acc, out3.data(), 0, out3.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float w_old = 0.0f, w_d1 = 0.0f, w_d2 = 0.0f, w_d3 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                w_old += cell_val(il, uint32_t(old_cell), i);
                w_d1  += tok_val(21, il, i);
                w_d2  += tok_val(22, il, i);
                w_d3  += tok_val(23, il, i);
            }
            if (out3[i] != w_old || out3[rw + i] != w_d1 || out3[2 * rw + i] != w_d2 || out3[3 * rw + i] != w_d3) {
                std::fprintf(stderr, "FAIL: 14f[%s,hd=%d] i=%u old=%g(%g) d1=%g(%g) d2=%g(%g) d3=%g(%g)\n",
                             tag, int(host_direct), i,
                             out3[i], w_old, out3[rw + i], w_d1, out3[2 * rw + i], w_d2, out3[3 * rw + i], w_d3);
                ok = false;
            }
        }

        // Explicit immediate finish_ssd_pass(sched) with no new compute pass MUST drain deferred spans.
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14f: immediate finish drained deferred spans") && ok;
        const auto st_flushed = kv.ssd_backing_stats();
        ok = require(st_flushed.file_syncs == st0.file_syncs + 1 && st_flushed.flush_batches == st0.flush_batches + 1,
                     "14f: single batched flush committed all 3 deferred tokens") && ok;
        ok = require(st_flushed.flush_bytes - st0.flush_bytes <= size_t(nl) * 4 * page_align,
                     "14f: coalesced flush remained bounded to dirty tail pages") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14f: macOS drained deferred spans left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14f: Linux drained deferred spans left page cache at 0") && ok;
        }
#endif
        // Verify direct read with already_flushed=true sees all 3 persisted rows on disk.
        for (uint32_t il = 0; il < nl && ok; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            test_aligned_buf vb;
            ok = require(vb.alloc(ggml_nbytes(tk), 65536), "14f: alloc verify") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk->data, vb.ptr, ggml_nbytes(tk), /*already_flushed=*/true),
                         "14f: direct read after deferred drain succeeded") && ok;
            const float * f = reinterpret_cast<const float *>(vb.ptr);
            ok = require(f[size_t(d1_cell) * rw] == tok_val(21, il, 0) &&
                         f[size_t(d2_cell) * rw] == tok_val(22, il, 0) &&
                         f[size_t(d3_cell) * rw] == tok_val(23, il, 0),
                         "14f: all 3 deferred rows persisted verbatim") && ok;
        }

        // Verify tiny max_defer_bytes (1 byte) triggers automatic flush at end of pass.
        const auto st_cap0 = kv.ssd_backing_stats();
        run_tok(24, d3_cell, ids3, /*defer_cap=*/1, "14f: cap-exceeded auto-flush");
        const auto st_cap1 = kv.ssd_backing_stats();
        ok = require(st_cap1.file_syncs == st_cap0.file_syncs + 1,
                     "14f: exceeding max_defer_bytes flushed automatically") && ok;

        // Verify non-tail deferred write (cell 0) stays coherent on subsequent pass (flushed on POSIX,
        // overlaid directly on Windows).
        const int32_t ids_nt1[4] = { 0, d1_cell, d2_cell, d3_cell };
        run_tok(25, 0, ids_nt1, generous_defer, "14f: non-tail deferred tok");
        run_tok(26, d3_cell, ids_nt1, /*defer_cap=*/0, "14f: follow-up after non-tail");
        ggml_backend_tensor_get(acc, out3.data(), 0, out3.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float w_c0 = 0.0f, w_d3 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                w_c0 += tok_val(25, il, i);
                w_d3 += tok_val(26, il, i);
            }
            if (out3[i] != w_c0 || out3[3 * rw + i] != w_d3) {
                ok = false;
            }
        }
        ok = require(ok, "14f: non-tail deferred write remained byte-exact") && ok;

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14f: all triple-buffered pinned direct_stage buffers unpinned cleanly") && ok;
    }

    // 14g: Cross-scheduler direct_stage reuse via ggml_backend_kv_stage_cache: dropping and
    // rebuilding sched retains allocated/pinned staging slots with zero redundant pin/unpin churn,
    // preserves exact output parity on the replacement scheduler, and unpins all slots on cache free.
    if (!host_direct) {
        ggml_backend_kv_stage_cache_t stage_cache = ggml_backend_kv_stage_cache_new();
        ok = require(stage_cache != nullptr, "14g: stage cache allocated") && ok;
        const int pins_before   = gpu.pin_calls.load();
        const int unpins_before = gpu.unpin_calls.load();

        auto run_with_fresh_sched = [&](std::vector<float> & out, const char * lbl) -> bool {
            ggml_backend_t backends[2] = { &gpu.backend, cpu };
            ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
            ggml_backend_sched_set_kv_stage_cache(s, stage_cache);
            ggml_backend_sched_set_kv_direct_reader(s, &hook);

            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
            });
            ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 2);
            ggml_set_input(read_ids);
            ggml_tensor * acc = nullptr;
            std::vector<ggml_tensor *> gpu_ops;
            for (uint32_t il = 0; il < nl; ++il) {
                ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
                ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
                ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
                gpu_ops.push_back(r);
                acc = acc ? ggml_add(gctx, acc, r) : r;
                gpu_ops.push_back(acc);
            }
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
            ggml_build_forward_expand(gf, acc);
            for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, &gpu.backend); }
            bool step_ok = require(ggml_backend_sched_alloc_graph(s, gf), lbl);
            const int32_t ids[2] = { 0, int32_t(max_c - 1) };
            ggml_backend_tensor_set(read_ids, ids, 0, sizeof(ids));
            step_ok = require(ggml_backend_sched_graph_compute(s, gf) == GGML_STATUS_SUCCESS, lbl) && step_ok;
            step_ok = require(ggml_backend_sched_kv_finish_ssd_pass(s), lbl) && step_ok;
            out.resize(2 * rw);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            // Simulate drop_scheduler(keep_kv_stage=true): stash staging slots instead of freeing.
            ggml_backend_sched_set_kv_direct_reader(s, nullptr);
            ggml_backend_sched_free(s);
            ggml_free(gctx);
            return step_ok;
        };

        std::vector<float> out1, out2;
        ok = run_with_fresh_sched(out1, "14g: sched1 pass") && ok;
        const int pins_after_s1   = gpu.pin_calls.load();
        const int unpins_after_s1 = gpu.unpin_calls.load();
#if !defined(_WIN32)
        ok = require(pins_after_s1 > pins_before && unpins_after_s1 == unpins_before,
                     "14g: sched1 pinned direct_stage and stashed without unpinning") && ok;
#else
        (void) pins_before;
        (void) unpins_before;
        (void) pins_after_s1;
        (void) unpins_after_s1;
#endif
        ok = run_with_fresh_sched(out2, "14g: sched2 reused pass") && ok;
        ok = require(out1 == out2, "14g: reused direct_stage produced byte-identical output") && ok;
#if !defined(_WIN32)
        ok = require(gpu.pin_calls.load() == pins_after_s1 && gpu.unpin_calls.load() == unpins_after_s1,
                     "14g: sched2 reused cached pinned direct_stage with zero new pin/unpin calls") && ok;
#endif
        ggml_backend_kv_stage_cache_free(stage_cache);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14g: stage cache free unpinned all retained direct_stage buffers") && ok;
    }

    // 14h: Adaptive Tier-3 OS page-cache mode round-trip (DIRECT -> CACHED -> SET_ROWS + copy_h2d -> DIRECT flush/evict).
    {
        const bool hw_dio = kv.ssd_backing_direct_io();
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(s, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * k0_probe = kv.get_k(gctx, 0, max_c, sinfo);
        if (hw_dio) {
            ok = require(ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                         "14h: DIRECT mode advertises direct stream") && ok;
        }
        ok = require(llama_kv_cache::ssd_active_bytes_for_budget(budget.get()) > 0,
                     "14h: ssd_active_bytes_for_budget reports non-zero active SSD bytes") && ok;

        // Transition DIRECT -> CACHED.
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), true, false),
                     "14h: transitioned DIRECT -> CACHED") && ok;
        ok = require(kv.ssd_backing_page_cache_allowed() && !kv.ssd_backing_direct_io() &&
                     !ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                     "14h: CACHED mode disables direct stream routing (unlocks CPU-native decode)") && ok;

        const uint64_t begin_before = cctx.begin_calls.load();
        const uint64_t read_before  = cctx.read_calls.load();
        const int      h2d_before   = gpu.copy_h2d_calls.load();
        const auto     st_before    = kv.ssd_backing_stats();

        // Update cell 5 across all layers via CPU SET_ROWS and read it on GPU via cached copy_h2d.
        const int32_t target_cell = 5;
        ggml_tensor * write_id = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(write_id);
        ggml_tensor * read_id  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(read_id);
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> w_srcs, gpu_ops, cpu_ops;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * ws = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(ws);
            w_srcs.push_back(ws);
            ggml_tensor * wr = ggml_set_rows(gctx, k2, ws, write_id);
            cpu_ops.push_back(wr);
            ggml_tensor * r  = ggml_get_rows(gctx, wr, read_id);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
        ggml_build_forward_expand(gf, acc);
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, &gpu.backend); }
        ok = require(ggml_backend_sched_alloc_graph(s, gf), "14h: alloc cached write+read graph") && ok;
        ggml_backend_tensor_set(write_id, &target_cell, 0, sizeof(target_cell));
        ggml_backend_tensor_set(read_id,  &target_cell, 0, sizeof(target_cell));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> row_vals(rw);
            for (uint32_t i = 0; i < rw; ++i) { row_vals[i] = float((il + 1) * 1000 + i) * 0.25f; }
            ggml_backend_tensor_set(w_srcs[il], row_vals.data(), 0, row_vals.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(s, gf) == GGML_STATUS_SUCCESS, "14h: cached pass computed") && ok;
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(s), "14h: finish_ssd_pass succeeded in CACHED mode") && ok;
        const auto st_cached = kv.ssd_backing_stats();
        ok = require(cctx.begin_calls.load() == begin_before && cctx.read_calls.load() == read_before,
                     "14h: CACHED mode issued zero direct SSD reads") && ok;
        ok = require(gpu.copy_h2d_calls.load() > h2d_before,
                     "14h: CACHED mode streamed directly via copy_h2d from mmap") && ok;
        ok = require(st_cached.flush_batches == st_before.flush_batches &&
                     st_cached.file_syncs == st_before.file_syncs,
                     "14h: CACHED mode issued zero per-pass flushes/syncs") && ok;

        std::vector<float> out_cached(rw);
        ggml_backend_tensor_get(acc, out_cached.data(), 0, out_cached.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) { want += float((il + 1) * 1000 + i) * 0.25f; }
            if (out_cached[i] != want) {
                ok = require(false, "14h: CACHED pass output matched SET_ROWS write");
                break;
            }
        }

        // Thread-safe clean-page drop must preserve unflushed dirty mmap writes.
        llama_kv_cache::evict_ssd_clean_pages_threadsafe_for_budget(budget.get());

        // Transition CACHED -> DIRECT: flushes dirty writes and evicts OS page cache coherently.
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), false, true),
                     "14h: transitioned CACHED -> DIRECT") && ok;
        ok = require(!kv.ssd_backing_page_cache_allowed() && kv.ssd_backing_direct_io() == hw_dio,
                     "14h: DIRECT mode restored hardware direct_io state") && ok;
        if (hw_dio) {
            ok = require(ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                         "14h: DIRECT mode re-enabled direct stream routing") && ok;
        }
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14h: CACHED -> DIRECT cleared macOS UBC residency to 0") && ok;
#elif defined(__linux__)
        if (hw_dio) {
            ok = require(sum_k_resident() == 0, "14h: CACHED -> DIRECT cleared Linux page-cache residency to 0") && ok;
        }
#endif
        ggml_backend_sched_set_kv_direct_reader(s, nullptr);
        ggml_backend_sched_free(s);
        ggml_free(gctx);

        // Fresh DIRECT read pass must observe exact bytes written while in CACHED mode!
        ggml_backend_sched_t s2 = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(s2, &hook);
        ggml_context * gctx2 = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * rid2 = ggml_new_tensor_1d(gctx2, GGML_TYPE_I32, 1);
        ggml_set_input(rid2);
        ggml_tensor * acc2 = nullptr;
        std::vector<ggml_tensor *> gpu2;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx2, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx2, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx2, k2, rid2);
            gpu2.push_back(r);
            acc2 = acc2 ? ggml_add(gctx2, acc2, r) : r;
            gpu2.push_back(acc2);
        }
        ggml_cgraph * gf2 = ggml_new_graph_custom(gctx2, 128, false);
        ggml_build_forward_expand(gf2, acc2);
        for (ggml_tensor * t : gpu2) { ggml_backend_sched_set_tensor_backend(s2, t, &gpu.backend); }
        const uint64_t begin_dir = cctx.begin_calls.load();
        ok = require(ggml_backend_sched_alloc_graph(s2, gf2), "14h: alloc post-switch DIRECT read") && ok;
        ggml_backend_tensor_set(rid2, &target_cell, 0, sizeof(target_cell));
        ok = require(ggml_backend_sched_graph_compute(s2, gf2) == GGML_STATUS_SUCCESS, "14h: DIRECT read computed") && ok;
        ok = require(cctx.begin_calls.load() >= begin_dir + nl,
                     "14h: post-switch DIRECT pass resumed async begin_prefetch") && ok;
        std::vector<float> out_direct(rw);
        ggml_backend_tensor_get(acc2, out_direct.data(), 0, out_direct.size() * sizeof(float));
        ok = require(out_direct == out_cached,
                     "14h: post-switch DIRECT read matched CACHED SET_ROWS bytes bit-for-bit") && ok;
        ggml_backend_sched_set_kv_direct_reader(s2, nullptr);
        ggml_backend_sched_free(s2);
        ggml_free(gctx2);
    }

    ggml_free(vctx);
    return ok;
}

bool test_adaptive_kv_page_cache_policy() {
    bool ok = true;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    llama_ssd_kv_page_cache_input base{};
    base.is_discrete_host = true;
    base.room_fits        = true;
    base.ssd_active_bytes = 256 * MiB;
    base.surplus_bytes    = 4 * GiB;
    base.available_bytes  = 4 * GiB + 512 * MiB;
    base.floor_bytes      = 512 * MiB;
    base.reclaimable_file = UINT64_MAX; // Windows worst-case standby accounting

    // Spare host RAM with no streaming contention enters CACHED.
    auto d = llama_ssd_kv_eval_page_cache_policy(base);
    ok = require(d.allow && std::string(d.reason) == "surplus", "policy: spare RAM allows CACHED") && ok;

    // Empty SSD bytes stays DIRECT.
    auto in = base; in.ssd_active_bytes = 0;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "empty", "policy: empty stays DIRECT") && ok;

    // Active MoE/dense SSD weight streaming always forces DIRECT even with huge surplus.
    in = base; in.surplus_bytes = 32 * GiB; in.available_bytes = 32 * GiB; in.weights_streaming = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "weight_streaming", "policy: weight streaming forces DIRECT") && ok;
    in.currently_cached = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "weight_streaming", "policy: weight streaming evicts CACHED") && ok;

    // Shortage (!room_fits) forces DIRECT.
    in = base; in.currently_cached = true; in.room_fits = false;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "pressure", "policy: !room_fits forces DIRECT") && ok;

    // Tight host.headroom_mib (surplus 200 MiB despite 12 GiB raw available) respects floor -> DIRECT.
    in = base; in.available_bytes = 12 * GiB; in.floor_bytes = 12 * GiB - 200 * MiB; in.surplus_bytes = 200 * MiB;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "headroom", "policy: tight host.headroom_mib stays DIRECT") && ok;

    // Cooldown suppresses re-entry while DIRECT.
    in = base; in.in_cooldown = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "cooldown", "policy: cooldown suppresses re-entry") && ok;

    // Hysteresis: entering at exact threshold and then dropping surplus by 1x ssd_active_bytes
    // (dirty / working-set fault-in on Windows) must STAY cached without ping-ponging.
    in = base;
    in.ssd_active_bytes = 600 * MiB;
    in.surplus_bytes    = (1200 + 128 + 512) * MiB; // exact enter threshold for 600 MiB
    in.available_bytes  = 2 * GiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: enters at exact 600 MiB threshold") && ok;
    in.currently_cached = true;
    in.surplus_bytes   -= 600 * MiB; // after faulting 600 MiB dirty/WS pages
    in.available_bytes -= 600 * MiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: hysteresis holds after 1x WS drop") && ok;
    in.surplus_bytes    = (600 + 511) * MiB; // dips below counted + exit_margin
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "pressure", "policy: exits cleanly below exit margin") && ok;

    // Unified/UMA host clamps exit_margin to floor_bytes (preserves macOS/iGPU headroom).
    in = base; in.is_discrete_host = false; in.floor_bytes = 2 * GiB;
    in.surplus_bytes = 2 * GiB + 256 * MiB;
    ok = require(!llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: UMA respects floor-clamped margin") && ok;
    in.surplus_bytes = 4 * GiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: UMA allows CACHED with ample surplus") && ok;

    // Coexisting PLE page-cache consumer is deducted via min(other, reclaimable_file).
    in = base; in.other_page_cache = 3 * GiB; in.reclaimable_file = 3 * GiB;
    in.surplus_bytes = 3 * GiB + 512 * MiB;
    ok = require(!llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: deducts coexisting page-cache held") && ok;

    return ok;
}

bool test_dynamic_kv_host_limit_policy_and_fast_promote(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint64_t MiB = 1024ull << 10;
    constexpr uint64_t GiB = 1024ull << 20;

    // Part 1: Pure policy evaluator invariants.
    llama_ssd_kv_host_limit_input base{};
    base.current_limit     = size_t(100 * MiB);
    base.initial_limit     = size_t(100 * MiB);
    base.host_used         = 0;
    base.room_fits         = true;
    base.is_discrete_host  = true;
    base.weights_streaming = false;
    base.in_cooldown       = false;
    base.surplus_bytes     = 8 * GiB;
    base.available_bytes   = 10 * GiB;
    base.floor_bytes       = 1536 * MiB;
    base.page_cache_held   = 0;
    base.reclaimable_file  = UINT64_MAX;

    // Unlimited sentinel stays unchanged.
    auto in = base; in.current_limit = SIZE_MAX;
    ok = require(llama_ssd_kv_eval_host_limit(in) == SIZE_MAX, "host_limit: SIZE_MAX untouched") && ok;

    // Abundant surplus expands to host_used + min(avail - 2 GiB, net_surplus - 1 GiB) = 7 GiB.
    in = base;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(7 * GiB),
                 "host_limit: abundant surplus expands leaving 1 GiB reserve") && ok;

    // Blocked during active SSD weight streaming, cooldown, or low raw available (< 2 GiB).
    in = base; in.weights_streaming = true;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion while weights stream") && ok;
    in = base; in.in_cooldown = true;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion during cooldown") && ok;
    in = base; in.available_bytes = 1800 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion below 2 GiB available") && ok;

    // Deducts self-accounted page cache held clamped to reclaimable_file.
    in = base; in.page_cache_held = 3 * GiB; in.reclaimable_file = 2 * GiB;
    // net_surplus = 6 GiB -> 6 - 1 = 5 GiB (< avail - 2 = 8 GiB).
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(5 * GiB),
                 "host_limit: deducts min(page_cache_held, reclaimable_file)") && ok;

    // Preserves startup initial_limit on tight-but-fitting Tier-2 baseline (e.g. 700 MiB).
    in = base;
    in.current_limit = size_t(700 * MiB);
    in.initial_limit = size_t(700 * MiB);
    in.surplus_bytes = 773 * MiB;
    in.available_bytes = 1285 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(700 * MiB),
                 "host_limit: preserves startup Tier-2 initial_limit") && ok;

    // Previously expanded limit clamps smoothly back toward initial_limit when surplus narrows.
    in = base;
    in.current_limit = size_t(7 * GiB);
    in.initial_limit = size_t(100 * MiB);
    in.host_used     = size_t(256 * MiB);
    in.available_bytes = 1700 * MiB;
    in.surplus_bytes   = 200 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(256 * MiB),
                 "host_limit: clamps expanded limit to max(initial, host_used) when avail <= 2 GiB") && ok;

    // Over-envelope (!room_fits) immediately caps at host_used even below initial_limit.
    in = base;
    in.current_limit = size_t(700 * MiB);
    in.initial_limit = size_t(700 * MiB);
    in.host_used     = size_t(128 * MiB);
    in.room_fits     = false;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(128 * MiB),
                 "host_limit: !room_fits caps immediately at host_used") && ok;

    // 32 MiB deadband suppresses tiny updates.
    in = base;
    in.current_limit = size_t(7 * GiB - 16 * MiB);
    ok = require(llama_ssd_kv_eval_host_limit(in) == in.current_limit,
                 "host_limit: 32 MiB deadband suppresses churn") && ok;

    // Part 2 (Test 14i): SSD -> HOST promotion fast paths (CACHED live memcpy & emptied zero-copy).
    const uint32_t n_layer = 2;
    const uint32_t grow    = 16;
    const uint32_t size    = 32;
    const uint32_t head_d  = 64;
    const uint32_t n_hkv   = 2;
    const size_t   row_f   = head_d * n_hkv;
    const size_t   layer_b = row_f * sizeof(float) * 2 * size; // K+V at 32 cells

    auto make_model = [&]() {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.n_layer = n_layer;
        m->hparams.n_embd_head_k_full = head_d;
        m->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            m->hparams.n_head_kv_arr[i] = n_hkv;
        }
        return m;
    };

    // 14i-a: CACHED mode live SSD -> HOST promotion skips flush/read_direct and preserves data bit-exact.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force all layers to SSD first
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(size) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14i-a: spilled both layers to SSD") && ok;
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), true, false),
                     "14i-a: enabled CACHED mode") && ok;
        write_cells(ctx, kv, n_layer, 0, size);

        const auto st_before = kv.ssd_backing_stats();
        // Raise host_limit enough for 1 layer (keep backing alive so we can read stats after promotion!).
        budget->host_limit = layer_b + layer_b / 2;
        kv.trim_cells(size);
        const auto st_after = kv.ssd_backing_stats();
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 1 &&
                     kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD)  == 1,
                     "14i-a: promoted 1 SSD layer to HOST at same cell count") && ok;
        ok = require(st_after.flush_batches == st_before.flush_batches &&
                     st_after.flush_ranges  == st_before.flush_ranges &&
                     st_after.file_syncs    == st_before.file_syncs &&
                     st_after.async_reads   == st_before.async_reads &&
                     st_after.ring_sync_reads == st_before.ring_sync_reads &&
                     st_after.fallback_reads  == st_before.fallback_reads,
                     "14i-a: CACHED promotion used memcpy with 0 flushes/syncs/direct reads") && ok;
        ok = check_values(ctx, kv, n_layer, size, "14i-a: live rows bit-exact after CACHED SSD->HOST") && ok;

        // Promote remaining layer and verify backing is released.
        budget->host_limit = 4 * layer_b;
        kv.trim_cells(size);
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer && !kv.has_ssd_backing(),
                     "14i-a: promoted all SSD layers and released backing") && ok;
        ok = check_values(ctx, kv, n_layer, size, "14i-a: all rows bit-exact after full release") && ok;
        ggml_free(ctx);
    }

    // 14i-b: Emptied cache (clear(false)) in DIRECT mode skips direct reads and zeroes promoted HOST layer.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(size) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14i-b: spilled both layers to SSD in DIRECT mode") && ok;
        write_cells(ctx, kv, n_layer, 0, size);
        kv.clear(/*data=*/false); // marks cache emptied without rewriting SSD

        const auto st_before = kv.ssd_backing_stats();
        budget->host_limit = layer_b + layer_b / 2;
        kv.trim_cells(size);
        const auto st_after = kv.ssd_backing_stats();
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 1 &&
                     kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD)  == 1,
                     "14i-b: promoted 1 emptied SSD layer to HOST") && ok;
        ok = require(st_after.flush_batches == st_before.flush_batches &&
                     st_after.flush_ranges  == st_before.flush_ranges &&
                     st_after.file_syncs    == st_before.file_syncs &&
                     st_after.async_reads   == st_before.async_reads &&
                     st_after.ring_sync_reads == st_before.ring_sync_reads &&
                     st_after.fallback_reads  == st_before.fallback_reads,
                     "14i-b: emptied DIRECT promotion performed 0 flushes/syncs/direct reads") && ok;
        ggml_tensor * tk0 = view(ctx, kv, 0, 0, size);
        std::vector<float> buf(size * row_f, 1.0f);
        ggml_backend_tensor_get(tk0, buf.data(), 0, buf.size() * sizeof(float));
        bool all_zero = true;
        for (float v : buf) { if (v != 0.0f) { all_zero = false; break; } }
        ok = require(all_zero, "14i-b: promoted emptied HOST layer is zero-initialized") && ok;
        ggml_free(ctx);
    }

    return ok;
}

bool test_driver_pinned_host_store_lifecycle(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    const uint32_t n_layer = 2;
    const uint32_t grow    = 8;
    const uint32_t size    = 64;
    const uint32_t head_d  = 64;
    const uint32_t n_hkv   = 2;
    const size_t   row_f   = head_d * n_hkv;
    const size_t   layer_b = row_f * sizeof(float) * 2 * size;

    auto make_model = [&]() {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.n_layer = n_layer;
        m->hparams.n_embd_head_k_full = head_d;
        m->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            m->hparams.n_head_kv_arr[i] = n_hkv;
        }
        return m;
    };

    // 14j-a: Non-growable driver_host_buft (ggml_backend_cpu_buffer_type has device == nullptr, so
    // any stray llama_kv_set_committed() call would assert): spill -> grow -> trim -> SSD -> HOST.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        int sync_calls = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->driver_host_buft           = ggml_backend_cpu_buffer_type();
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 4 * layer_b;
        budget->synchronize                = [&](int32_t) { ++sync_calls; };
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                     "14j-a: spilled both layers to driver_host_buft HOST tier") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.get_k_storage(1)->ne[1] == 16,
                     "14j-a: driver-pinned tensors are sized to n_cells (16), not size_max (64)") && ok;
        ok = require(kv.is_tensor_host_pinned(kv.get_k_storage(0)) && kv.is_tensor_host_pinned(kv.get_k_storage(1)),
                     "14j-a: driver-pinned HOST tensors report pinned=true") && ok;
        write_cells(ctx, kv, n_layer, 0, 16);

        // Grow 16 -> 32: must sync, reallocate to 32 cells, preserve [0, 16), and zero [16, 32).
        const int sync_before_grow = sync_calls;
        ok = require(kv.grow_cells(32), "14j-a: grew driver-pinned HOST cache 16 -> 32") && ok;
        ok = require(sync_calls > sync_before_grow, "14j-a: synced before swapping driver-pinned HOST buffers") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 32 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: grown tensor resized to 32 cells and remains driver-pinned") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across driver-pinned grow") && ok;
        {
            ggml_tensor * full_k = view(ctx, kv, 0, 0, 32);
            std::vector<float> tail(16 * row_f, 1.0f);
            ggml_backend_tensor_get(full_k, tail.data(), 16 * row_f * sizeof(float), tail.size() * sizeof(float));
            bool zero_ok = true;
            for (float v : tail) { if (v != 0.0f) { zero_ok = false; break; } }
            ok = require(zero_ok, "14j-a: grown tail [16, 32) zero-initialized") && ok;
        }

        // Shrink 32 -> 16: must sync, shrink back to 16 cells, and preserve [0, 16).
        const int sync_before_trim = sync_calls;
        kv.trim_cells(16);
        ok = require(sync_calls > sync_before_trim, "14j-a: synced before shrinking driver-pinned HOST buffers") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: shrunk tensor resized to 16 cells and remains driver-pinned") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across driver-pinned trim") && ok;

        // Unquantized HOST (ne[1]=16) -> SSD must rebuild tensor geometry back to size_max (64).
        budget->host_limit = 0;
        ok = require(kv.grow_cells(32) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14j-a: demoted driver-pinned HOST layers to SSD") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == size && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: demoted SSD tensor restored ne[1]=size_max (64) and pinned=false") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across HOST->SSD geometry rebuild") && ok;

        // Promote SSD -> driver-pinned HOST at 32 cells and verify data + backing release.
        budget->host_limit = 4 * layer_b;
        kv.trim_cells(32);
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer && !kv.has_ssd_backing(),
                     "14j-a: promoted SSD layers back into driver-pinned HOST and released backing") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 32 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: re-promoted tensor sized to 32 cells and pinned=true") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) bit-exact after SSD->HOST round-trip") && ok;
        ggml_free(ctx);
    }

    // 14j-b: Silent wrong-buft return (simulating CUDA_Host falling back to pageable CPU on OOM)
    // is rejected cleanly and routed to the unpinned growable host_buft without pinning or asserting.
    {
        ggml_backend_buffer_type fake_mismatch_buft = *ggml_backend_cpu_buffer_type();
        fake_mismatch_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "FakeFallbackPinned"; };
        fake_mismatch_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t, size_t nbytes) {
            return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), nbytes);
        };
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->driver_host_buft           = &fake_mismatch_buft;
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 4 * layer_b;
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                     "14j-b: silent buft mismatch fell back cleanly to growable HOST tier") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == size && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-b: fallback HOST tensor uses size_max growable store and reports pinned=false") && ok;
        write_cells(ctx, kv, n_layer, 0, 16);
        ok = require(kv.grow_cells(32), "14j-b: growable fallback resizes cleanly 16 -> 32") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-b: rows [0, 16) preserved on fallback grow") && ok;
        ggml_free(ctx);
    }

    // 14j-c: driver_host_headroom proactively guards WDDM non-local shared GPU memory:
    // tight or unreadable headroom skips the driver allocator entirely and falls back to unpinned
    // growable host RAM; trim_cells shrink ignores the growth reserve as long as the smaller
    // replacement itself fits, and retains the existing pinned store when even the replacement does not.
    {
        static int alloc_calls = 0;
        alloc_calls = 0;
        ggml_backend_buffer_type fake_counted_buft = *ggml_backend_cpu_buffer_type();
        fake_counted_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "FakeCountedPinned"; };
        fake_counted_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t nbytes) {
            ++alloc_calls;
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), nbytes);
            if (b) {
                b->buft = buft;
            }
            return b;
        };
        const uint64_t tensor_16_b = uint64_t(row_f) * sizeof(float) * 16;
        const uint64_t reserve_b   = tensor_16_b * 4;
        bool     hr_ok      = true;
        uint64_t hr_avail   = reserve_b + tensor_16_b - 1;
        uint64_t hr_reserve = reserve_b;

        auto make_budget = [&]() {
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->spill_directory            = directory.u8string();
            budget->host_spill                 = true;
            budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->driver_host_buft           = &fake_counted_buft;
            budget->driver_host_headroom       = [&](uint64_t & avail, uint64_t & reserve) {
                avail   = hr_avail;
                reserve = hr_reserve;
                return hr_ok;
            };
            budget->dynamic_q8                 = false;
            budget->resident_cells             = 0;
            budget->device_limit[&gpu.device]  = 0;
            budget->device_shared[&gpu.device] = false;
            budget->host_limit                 = 4 * layer_b;
            return budget;
        };

        // 1) Insufficient headroom (avail - reserve == tensor_16_b - 1): skip driver allocator completely.
        {
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                         "14j-c: tight non-local headroom fell back to HOST tier") && ok;
            ok = require(alloc_calls == 0 && kv.get_k_storage(0)->ne[1] == size &&
                         !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: tight non-local headroom skipped driver allocator and stayed unpinned growable") && ok;
        }

        // 2) Unreadable headroom (callback returns false): skip driver allocator completely.
        {
            hr_ok = false;
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ok = require(kv.grow_cells(16) && alloc_calls == 0 && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: unreadable non-local headroom skipped driver allocator safely") && ok;
        }

        // 3) Sufficient headroom to allocate at 32 cells; shrink to 16 cells allowed with avail < reserve
        //    (as long as avail >= tensor_16_b); shrink to 8 cells rejected without losing pinned 16-cell store.
        {
            hr_ok    = true;
            hr_avail = reserve_b + 4 * layer_b;
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
            ok = require(kv.grow_cells(32) && alloc_calls > 0 && kv.get_k_storage(0)->ne[1] == 32 &&
                         kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: ample non-local headroom allocated compact 32-cell driver-pinned store") && ok;
            write_cells(ctx, kv, n_layer, 0, 16);

            hr_avail = tensor_16_b; // below reserve_b, enough for temporary replacement
            kv.trim_cells(16);
            ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: trim_cells shrank 32 -> 16 when replacement fit even below reserve") && ok;
            ok = check_values(ctx, kv, n_layer, 16, "14j-c: rows [0, 16) preserved across guarded shrink") && ok;

            const int calls_before_blocked_trim = alloc_calls;
            hr_avail = 1;
            kv.trim_cells(8);
            ok = require(alloc_calls == calls_before_blocked_trim && kv.get_k_storage(0)->ne[1] == 16 &&
                         kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: trim_cells kept existing 16-cell pinned store when replacement exceeded non-local avail") && ok;
            ggml_free(ctx);
        }
    }

    return ok;
}

} // namespace

// 14k: kv_backing::prefault_ranges() contract (DIRECT no-op, unaligned writable boundary safety,
// read-only preservation, parallel multi-range dirty marking) and direct CACHED backing initialization.
bool test_ssd_kv_cached_prefault_and_direct_init(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
    const size_t span  = std::max<size_t>(align * 64, size_t(512) << 10);
    const size_t total = span * 4;

    // 14k-a: kv_backing::prefault_ranges() semantics.
    {
        ssd::kv_backing backing(directory, total);
        auto * bytes = static_cast<uint8_t *>(backing.data());
        const size_t prefix_len = align + 137; // intentionally mid-page boundary
        std::vector<uint8_t> pattern(prefix_len);
        for (size_t i = 0; i < prefix_len; ++i) {
            pattern[i] = uint8_t((i * 37u + 11u) & 0xffu);
        }
        std::memcpy(bytes, pattern.data(), pattern.size());
        const ssd::kv_backing::byte_range full[4] = {
            { 0 * span, span },
            { 1 * span, span },
            { 2 * span, span },
            { 3 * span, span },
        };
        ok = require(backing.flush_ranges(full, 4, /*evict=*/true, /*mark_clean=*/true),
                     "14k-a: flushed initial backing clean") && ok;
        ok = require(backing.is_clean_for_direct_read(), "14k-a: clean before DIRECT prefault") && ok;

        // Strict no-op while page cache is disallowed (must keep clean_for_direct_read true and preserve bytes).
        const ssd::kv_backing::byte_range unaligned_ranges[4] = {
            { prefix_len, span - prefix_len },
            { 1 * span, span },
            { 2 * span, span },
            { 3 * span, span },
        };
        backing.prefault_ranges(unaligned_ranges, 4, /*writable=*/true);
        ok = require(backing.is_clean_for_direct_read(), "14k-a: DIRECT prefault_ranges is a strict no-op") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: DIRECT prefault_ranges preserved bytes") && ok;

        // Enable CACHED mode and re-mark clean via flush_ranges(evict=false, mark_clean=true) to test dirtying.
        ok = require(backing.set_page_cache_allowed(true), "14k-a: enabled page cache mode") && ok;
        ok = require(backing.flush_ranges(full, 4, /*evict=*/false, /*mark_clean=*/true),
                     "14k-a: marked clean in CACHED mode") && ok;

        // Read-only prefault preserves live pattern and does not dirty the mapping.
        backing.prefault_ranges(full, 1, /*writable=*/false);
        ok = require(backing.is_clean_for_direct_read(),
                     "14k-a: read-only prefault_ranges does not mark mmap dirty") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: read-only prefault_ranges preserved live bytes") && ok;

        // Fill tail of the shared partial page at [prefix_len, 2 * align) with sentinel 0xA5;
        // writable prefault starting at prefix_len must align inward to 2 * align and leave it intact.
        const size_t next_page = align * 2;
        std::memset(bytes + prefix_len, 0xA5, next_page - prefix_len);
        ok = require(backing.flush_ranges(full, 1, /*evict=*/false, /*mark_clean=*/true),
                     "14k-a: flushed sentinel partial page") && ok;
        backing.prefault_ranges(unaligned_ranges, 4, /*writable=*/true);
        ok = require(!backing.is_clean_for_direct_read(),
                     "14k-a: writable prefault_ranges marks mmap dirty") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: writable prefault_ranges preserved live prefix before mid-page boundary") && ok;
        bool partial_ok = true;
        for (size_t i = prefix_len; i < next_page; ++i) {
            if (bytes[i] != 0xA5) {
                partial_ok = false;
                break;
            }
        }
        ok = require(partial_ok, "14k-a: writable prefault_ranges did not overwrite shared partial boundary page") && ok;
        ok = require(bytes[next_page] == 0 && bytes[span] == 0 && bytes[3 * span] == 0,
                     "14k-a: writable prefault_ranges touched aligned interior whole pages as zero") && ok;
    }

    // 14k-b: should_enable_ssd_page_cache initializes a fresh SSD backing directly in CACHED mode
    // and preserves live prefix bytes across spill, grow, and DIRECT -> CACHED transition.
    {
        const uint32_t n_layer = 2;
        const uint32_t grow    = 8;
        const uint32_t size    = 64;
        const uint32_t head_d  = 64;
        const uint32_t n_hkv   = 2;
        const size_t   row_f   = head_d * n_hkv;
        const size_t   row_b   = row_f * sizeof(float) * 2;

        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_LLAMA;
        model->hparams.n_layer = n_layer;
        model->hparams.n_embd_head_k_full = head_d;
        model->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            model->hparams.n_head_kv_arr[i] = n_hkv;
        }

        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        int query_calls = 0;
        uint64_t queried_bytes = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = n_layer * row_b * 8;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->should_enable_ssd_page_cache = [&](uint64_t ssd_active_bytes) {
            ++query_calls;
            queried_bytes = ssd_active_bytes;
            return true;
        };
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        ok = require(kv.grow_cells(8) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == n_layer,
                     "14k-b: initial 8 cells stay resident before spill") && ok;
        write_cells(ctx, kv, n_layer, 0, 8);

        // Grow 8 -> 24 spills layers to SSD; backing must start directly in CACHED mode with rows [0, 8) intact.
        ok = require(kv.grow_cells(24) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) > 0,
                     "14k-b: grew 8 -> 24 and spilled to SSD") && ok;
        ok = require(query_calls == 1 && queried_bytes > 0,
                     "14k-b: queried should_enable_ssd_page_cache once with positive planned bytes") && ok;
        ok = require(kv.ssd_backing_page_cache_allowed() && budget->ssd_page_cache_allowed.load(),
                     "14k-b: new SSD backing initialized directly in CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 8, "14k-b: rows [0, 8) preserved on direct-CACHED spill") && ok;

        // Grow 24 -> 48 while already in CACHED mode (exercises grow_cells tail prefault) and toggle DIRECT -> CACHED.
        write_cells(ctx, kv, n_layer, 8, 24);
        ok = require(kv.grow_cells(48), "14k-b: grew 24 -> 48 in CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 24, "14k-b: rows [0, 24) preserved across CACHED grow_cells") && ok;

        kv.set_ssd_page_cache_allowed(false, /*evict_on_disable=*/true);
        ok = require(!kv.ssd_backing_page_cache_allowed(), "14k-b: switched backing to DIRECT mode") && ok;
        kv.set_ssd_page_cache_allowed(true, /*evict_on_disable=*/false);
        ok = require(kv.ssd_backing_page_cache_allowed(), "14k-b: switched backing back to CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 24, "14k-b: rows [0, 24) preserved across DIRECT -> CACHED prefault") && ok;

        // 14k-c: when policy denies initial caching, backing remains in DIRECT mode.
        llama_kv_cache kv_direct(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget_direct = std::make_shared<llama_kv_spill_budget>();
        budget_direct->spill_directory            = directory.u8string();
        budget_direct->host_spill                 = true;
        budget_direct->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget_direct->dynamic_q8                 = false;
        budget_direct->resident_cells             = 0;
        budget_direct->device_limit[&gpu.device]  = 0;
        budget_direct->device_shared[&gpu.device] = false;
        budget_direct->host_limit                 = 0;
        budget_direct->should_enable_ssd_page_cache = [](uint64_t) { return false; };
        kv_direct.set_kv_spill(budget_direct);
        ok = require(kv_direct.grow_cells(16) && kv_direct.has_ssd_backing() &&
                     !kv_direct.ssd_backing_page_cache_allowed() && !budget_direct->ssd_page_cache_allowed.load(),
                     "14k-c: backing stays in DIRECT mode when should_enable_ssd_page_cache returns false") && ok;

        ggml_free(ctx);
    }

    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!llama_kv_growable_buft(ggml_backend_get_device(cpu))) {
        std::printf("kv_spill: skipped, the CPU's cache does not grow here\n");
        ggml_backend_free(cpu);
        return 0;
    }

    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path() /
        ("chelaserver-kv-spill-test-" + std::to_string(std::rand()));
    std::filesystem::create_directories(directory, error);

    fake_gpu_growable gpu(cpu);

    bool ok = require(!error, "the spill directory was created");
    if (ok) {
        ok = test_cpu_partial_ssd_spill(directory) && ok;
        ok = test_discrete_three_tier_spill(cpu, gpu, directory) && ok;
        ok = test_host_only_spill(cpu, gpu) && ok;
        ok = test_reactive_spill_on_commit_refusal(cpu, gpu) && ok;
        ok = test_reused_layer_priority(directory) && ok;
        ok = test_mixed_tier_scheduler_graph(cpu, gpu, directory) && ok;
        ok = test_shared_multi_cache_budget(cpu, gpu, directory) && ok;
        ok = test_fit_context_ssd_spill_under_system_pressure(directory) && ok;
        ok = test_dsv4_three_tier_spill(cpu, directory) && ok;
        ok = test_kv_backing_direct_io_and_coherency(directory, "tempdir") && ok;
        ok = test_kv_cache_ssd_direct_io_lifecycle(cpu, gpu, directory) && ok;
        ok = test_kv_backing_async_read_ring_and_zero_direct(directory, "tempdir") && ok;
        ok = test_adaptive_kv_page_cache_policy() && ok;
        ok = test_dynamic_kv_host_limit_policy_and_fast_promote(cpu, gpu, directory) && ok;
        ok = test_driver_pinned_host_store_lifecycle(cpu, gpu, directory) && ok;
        ok = test_ssd_kv_cached_prefault_and_direct_init(cpu, gpu, directory) && ok;
        ok = test_scheduler_kv_direct_reader(cpu, directory, "tempdir", /*host_direct=*/false) && ok;
        ok = test_scheduler_kv_direct_reader(cpu, directory, "tempdir", /*host_direct=*/true) && ok;
#if defined(__linux__)
        // If temp_directory_path() is on tmpfs, also test on a local disk directory under cwd
        // so O_DIRECT + mincore() page-cache eviction are always exercised on real disk too.
        if (is_linux_ram_fs(directory)) {
            std::error_code cwd_err;
            const auto disk_dir = std::filesystem::current_path(cwd_err) /
                ("chelaserver-kv-dio-test-" + std::to_string(std::rand()));
            if (!cwd_err && !is_linux_ram_fs(std::filesystem::current_path(cwd_err))) {
                std::filesystem::create_directories(disk_dir, cwd_err);
                if (!cwd_err) {
                    ok = test_kv_backing_direct_io_and_coherency(disk_dir, "disk") && ok;
                    ok = test_kv_cache_ssd_direct_io_lifecycle(cpu, gpu, disk_dir) && ok;
                    ok = test_kv_backing_async_read_ring_and_zero_direct(disk_dir, "disk") && ok;
                    ok = test_scheduler_kv_direct_reader(cpu, disk_dir, "disk", /*host_direct=*/false) && ok;
                    ok = test_scheduler_kv_direct_reader(cpu, disk_dir, "disk", /*host_direct=*/true) && ok;
                    std::filesystem::remove_all(disk_dir, cwd_err);
                }
            }
        }
#endif
        for (size_t i = 0; i < ggml_backend_dev_count() && ok; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ok = test_real_gpu_three_tier_and_graph(cpu, dev, directory) && ok;
            }
        }
    }

    std::filesystem::remove_all(directory, error);
    ggml_backend_free(cpu);
    if (ok) { std::printf("kv_spill: ok\n"); }
    return ok ? 0 : 1;
}
