// SPDX-License-Identifier: Apache-2.0
// Tests single-tensor shader binding limits across backends, memory modules, and llama_context paths:
// 1. ggml_backend_dev_shader_tensor_limit API (nullptr, CPU, unbounded GPU, limited GPU, meta device).
// 2. llama_kv_cache::max_context_cells() (Qwen4-35B-A3B / Intel Arc 140T 1 GiB - 4 regression,
//    multi-stream unified/non-unified, quantized Q8_0 KV, v_trans with wider V, heterogeneous GPUs, CPU).
// 3. llama_kv_cache_iswa::max_context_cells() (swa_full false vs true, huge n_ubatch).
// 4. llama_memory_hybrid and llama_memory_hybrid_idx::max_context_cells() (attn-bound vs idx-bound).
// 5. llama_kv_cache_dsv4::max_context_cells() (compressed cache ratio scaling and 256-cell padding inverse).
// 6. End-to-end llama_context creation on a size-limited fake GPU whose supports_op rejects > limit
//    (non-SSD fallback -c 0 / explicit -c / -np 2; SSD fit_context -c 0 / spill dir / explicit -c / sub-step limit).
// 7. Real Vulkan device boundary check when a Vulkan backend is available (ggml_backend_dev_shader_tensor_limit
//    matches ggml_backend_dev_supports_op(SET_ROWS) on either side of the limit).

#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

// A fake discrete GPU device backed by CPU buffers & execution, with an optional per-instance
// shader tensor byte limit enforced in BOTH ggml_backend_dev_shader_tensor_limit and supports_op.
struct fake_limited_gpu {
    std::string name;
    size_t      tensor_limit = SIZE_MAX;
    bool        expose_proc  = true;
    bool        allow_grow   = true;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static fake_limited_gpu * from_dev(ggml_backend_dev_t dev) {
        return static_cast<fake_limited_gpu *>(dev->context);
    }
    static fake_limited_gpu * from_reg(ggml_backend_reg_t reg) {
        return static_cast<fake_limited_gpu *>(reg->context);
    }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }

    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static void dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
        // Report ample virtual VRAM so fit_context tests exercise the shader tensor limit rather than VRAM OOM.
        *free  = size_t(16) << 30;
        *total = size_t(16) << 30;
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
        if (b) {
            b->device = dev;
        }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) {
        return &from_dev(dev)->buft;
    }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        auto * self = from_dev(dev);
        return b == &self->buft || (self->allow_grow && b == &self->growable_buft);
    }
    static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
        auto * self = from_dev(dev);
        if (!ggml_op_is_empty(op->op) && self->tensor_limit < SIZE_MAX) {
            if (ggml_nbytes(op) > self->tensor_limit) {
                return false;
            }
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (op->src[i] != nullptr && ggml_nbytes(op->src[i]) > self->tensor_limit) {
                    return false;
                }
            }
        }
        return self->cpu_dev->iface.supports_op(self->cpu_dev, op);
    }
    static bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor *) {
        return true;
    }

    static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t reg, size_t idx) {
        return idx == 0 ? &from_reg(reg)->device : nullptr;
    }
    static const char * reg_name(ggml_backend_reg_t reg) { return from_reg(reg)->name.c_str(); }

    static size_t shader_tensor_limit(ggml_backend_dev_t dev) {
        return from_dev(dev)->tensor_limit;
    }
    static ggml_backend_buffer_type_t get_growable_buft(ggml_backend_dev_t dev) {
        auto * self = from_dev(dev);
        return self->allow_grow && self->growable_buft.device == dev ? &self->growable_buft : nullptr;
    }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed ? s_cpu_set_committed(buf, bytes) : false;
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed ? s_cpu_get_committed(buf) : 0;
    }
    static void * reg_get_proc_address(ggml_backend_reg_t reg, const char * proc) {
        auto * self = from_reg(reg);
        if (self->expose_proc && std::strcmp(proc, GGML_BACKEND_DEV_SHADER_TENSOR_LIMIT_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&shader_tensor_limit);
        }
        if (self->allow_grow && s_cpu_set_committed && s_cpu_get_committed) {
            if (std::strcmp(proc, "ggml_backend_dev_buffer_type_growable") == 0) {
                return reinterpret_cast<void *>(&get_growable_buft);
            }
            if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
                return reinterpret_cast<void *>(&set_committed);
            }
            if (std::strcmp(proc, "ggml_backend_buffer_get_committed") == 0) {
                return reinterpret_cast<void *>(&get_committed);
            }
        }
        return nullptr;
    }

    fake_limited_gpu(std::string dev_name_in, size_t limit_in, bool expose = true, bool growable = true)
        : name(std::move(dev_name_in)), tensor_limit(limit_in), expose_proc(expose), allow_grow(growable) {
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

        if (cpu_growable && allow_grow) {
            growable_buft = *cpu_growable;
            growable_buft.iface.is_host = is_host_false;
            growable_buft.device = &device;
        } else {
            allow_grow = false;
        }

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

bool (*fake_limited_gpu::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_limited_gpu::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

// Test 1: ggml_backend_dev_shader_tensor_limit API including meta devices.
bool test_shader_tensor_limit_api() {
    bool ok = true;
    ok = require(ggml_backend_dev_shader_tensor_limit(nullptr) == SIZE_MAX, "nullptr limit is SIZE_MAX") && ok;

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ok = require(ggml_backend_dev_shader_tensor_limit(cpu_dev) == SIZE_MAX, "CPU device limit is SIZE_MAX") && ok;

    fake_limited_gpu gpu_no_proc("FakeUnbounded", 4096, /*expose=*/false);
    ok = require(ggml_backend_dev_shader_tensor_limit(&gpu_no_proc.device) == SIZE_MAX,
                 "GPU without limit proc returns SIZE_MAX") && ok;

    constexpr size_t arc_140t_limit = 1073741820ull; // 1 GiB - 4
    constexpr size_t smaller_limit  = 536870912ull;  // 512 MiB
    fake_limited_gpu gpu_arc("FakeArc140T", arc_140t_limit);
    fake_limited_gpu gpu_small("FakeSmallGPU", smaller_limit);

    ok = require(ggml_backend_dev_shader_tensor_limit(&gpu_arc.device) == arc_140t_limit,
                 "GPU with limit proc returns exact configured limit") && ok;

    // Meta device over {unbounded, limited} -> limited.
    ggml_backend_dev_t pair_a[2] = { &gpu_no_proc.device, &gpu_arc.device };
    ggml_backend_dev_t meta_a = ggml_backend_meta_device(pair_a, 2, nullptr, nullptr);
    ok = require(meta_a != nullptr, "meta device pair_a created") && ok;
    ok = require(ggml_backend_dev_shader_tensor_limit(meta_a) == arc_140t_limit,
                 "meta device inherits limit from constrained member") && ok;

    // Meta device over {arc_140t, smaller} -> smaller.
    ggml_backend_dev_t pair_b[2] = { &gpu_arc.device, &gpu_small.device };
    ggml_backend_dev_t meta_b = ggml_backend_meta_device(pair_b, 2, nullptr, nullptr);
    ok = require(meta_b != nullptr, "meta device pair_b created") && ok;
    ok = require(ggml_backend_dev_shader_tensor_limit(meta_b) == smaller_limit,
                 "meta device returns minimum limit across member devices") && ok;

    return ok;
}

// Test 2: llama_kv_cache::max_context_cells().
bool test_kv_cache_max_context_cells() {
    bool ok = true;
    constexpr size_t arc_limit = 1073741820ull; // Intel Arc 140T maxStorageBufferRange = 1 GiB - 4
    fake_limited_gpu gpu_arc("FakeArc140T", arc_limit);
    fake_limited_gpu gpu_2g("FakeGPU2G", 2147483648ull);

    auto make_qwen4_model = [&](uint32_t head_k = 256, uint32_t head_v = 256) {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.no_alloc = true;
        m->hparams.n_layer = 2;
        m->hparams.n_embd_head_k_full = head_k;
        m->hparams.n_embd_head_v_full = head_v;
        m->hparams.n_head_kv_arr[0] = 2;
        m->hparams.n_head_kv_arr[1] = 2;
        return m;
    };

    // 2a. Exact Intel Arc 140T + Qwen4-35B-A3B regression: F16, n_head_kv=2, head_dim=256 -> 1024 B/cell.
    {
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
            /*unified=*/true, /*kv_size=*/1048576, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", /*n_grow=*/8192, &gpu_arc.device);
        ok = require(kv.max_context_cells() == 1048575,
                     "Arc 140T Qwen4-35B-A3B F16 single-stream max_context_cells == 1048575") && ok;
    }

    // 2b. Non-unified multi-stream (n_seq_max=2, unified=false): 2048 B/cell -> 524287 cells/seq.
    {
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, true, false,
            524288, 2, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 0, &gpu_arc.device);
        ok = require(kv.max_context_cells() == 524287,
                     "non-unified n_seq_max=2 divides cell limit by n_stream") && ok;
    }

    // 2c. Unified multi-stream (n_seq_max=2, unified=true): n_stream=1 -> 1048575 cells.
    {
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, true, true,
            1048576, 2, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 8192, &gpu_arc.device);
        ok = require(kv.max_context_cells() == 1048575,
                     "unified n_seq_max=2 keeps n_stream=1 limit") && ok;
    }

    // 2d. Quantized KV (Q8_0: 512 elems = 16 blocks * 34 B = 544 B/cell -> 1,973,790 cells).
    {
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true, true,
            1048576, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 8192, &gpu_arc.device);
        const uint32_t expected = uint32_t(arc_limit / ggml_row_size(GGML_TYPE_Q8_0, 512));
        ok = require(kv.max_context_cells() == expected && expected > 1048576,
                     "Q8_0 KV uses exact quantized row bytes and exceeds 1M cells") && ok;
    }

    // 2e. v_trans=true with wider V (head_k=256, head_v=512 -> V is 2048 B/cell -> 524287 cells).
    {
        auto m = make_qwen4_model(/*head_k=*/256, /*head_v=*/512);
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/true, true, true,
            1048576, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 0, &gpu_arc.device);
        ok = require(kv.max_context_cells() == 524287,
                     "v_trans=true with wider V is bounded by V's row size") && ok;
    }

    // 2f. CPU-only (offload=false) -> UINT32_MAX.
    {
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, /*offload=*/false, true,
            1048576, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 8192);
        ok = require(kv.max_context_cells() == UINT32_MAX,
                     "CPU-only KV cache is unbounded (UINT32_MAX)") && ok;
    }

    // 2g. Meta device combining 2 GiB GPU and 1 GiB - 4 GPU -> bounded by stricter GPU.
    {
        ggml_backend_dev_t devs[2] = { &gpu_2g.device, &gpu_arc.device };
        ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, nullptr, nullptr);
        auto m = make_qwen4_model();
        llama_kv_cache kv(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, true, true,
            1048576, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", 0, meta);
        ok = require(kv.max_context_cells() == 1048575,
                     "KV cache on meta device honors strictest member tensor limit") && ok;
    }

    return ok;
}

// Test 3: llama_kv_cache_iswa::max_context_cells().
bool test_iswa_max_context_cells() {
    bool ok = true;
    // Limit = 1 MiB.
    // Layer 0 (SWA):  n_head_kv=2, head_dim_swa=256, F16 -> 1024 B/cell -> max 1024 cells.
    // Layer 1 (Full): n_head_kv=2, head_dim_full=64, F16 ->  256 B/cell -> max 4096 cells.
    constexpr size_t limit_1m = 1048576ull;
    fake_limited_gpu gpu("FakeISWA", limit_1m);

    auto make_iswa_model = [&]() {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.no_alloc = true;
        m->hparams.n_layer = 2;
        m->hparams.n_swa = 512;
        m->hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        m->hparams.swa_layers[0] = true;
        m->hparams.swa_layers[1] = false;
        m->hparams.n_head_kv_arr[0] = 2;
        m->hparams.n_head_kv_arr[1] = 2;
        m->hparams.n_embd_head_k_swa  = 256;
        m->hparams.n_embd_head_v_swa  = 256;
        m->hparams.n_embd_head_k_full = 64;
        m->hparams.n_embd_head_v_full = 64;
        return m;
    };

    // Need layer devices via model.dev_layer(il): pass through llama_model_init_from_user or model->devices.
    // llama_model::dev_layer(il) reads pimpl->dev_layer; easier: check if dev_layer falls back when empty.
    // Wait: let's build via llama_model_init_from_user with a tiny Gemma4/SWA model OR test directly!
    // Actually, let's check dev_layer behavior with a tiny GGUF or real model below.
    // Let's construct a tiny real GGUF with SWA (LLM_ARCH_GEMMA4) on &gpu.device!
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_GEMMA4, gguf.get());
    const uint32_t n_layer = 5; // every 5th layer is full attention in Gemma4
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,            llm_arch_name(LLM_ARCH_GEMMA4));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                      uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                  uint32_t(8192));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                uint32_t(256));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                     n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,             uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,            uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,         uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,            uint32_t(64));  // Full layers: 2*64*2 = 256 B/cell -> 4096 cells
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,          uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        uint32_t(256)); // SWA layers:  2*256*2 = 1024 B/cell -> 1024 cells
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,        uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 1, 1, 0});
    ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(0));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                 "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &gpu.device, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;
    mparams.no_alloc = true;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_init_from_user(gguf.get(), [](ggml_tensor *, void *) {}, nullptr, mparams),
        llama_model_free);
    ok = require(model != nullptr, "synthetic Gemma4 iSWA model created") && ok;
    if (!model) {
        return false;
    }

    // 3a. swa_full=false, n_ubatch=256 -> size_swa = GGML_PAD(512 + 256, 256) = 768 <= 1024 (fits!).
    //     Should NOT cap base cache at 1024; limit should come from kv_base (4096).
    {
        llama_kv_cache_iswa iswa(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
            /*swa_full=*/false, /*unified=*/true, /*kv_size=*/4096, /*n_seq_max=*/1, /*n_ubatch=*/256, /*n_pad=*/1,
            {}, {});
        ok = require(iswa.max_context_cells() == 4096,
                     "iSWA (swa_full=false, fitting n_ubatch) returns base limit 4096 without false SWA cap") && ok;
    }

    // 3b. swa_full=true -> SWA cache has size_base, so SWA limit (1024) caps total context to 1024.
    {
        llama_kv_cache_iswa iswa(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, true,
            /*swa_full=*/true, true, 4096, 1, 256, 1, {}, {});
        ok = require(iswa.max_context_cells() == 1024,
                     "iSWA (swa_full=true) caps context at SWA limit 1024") && ok;
    }

    // 3c. swa_full=false, huge n_ubatch=2048 -> size_swa = GGML_PAD(min(4096, 512+2048), 256) = 2560 > 1024.
    //     SWA tensor exceeds limit, so max_context_cells() must report 1024.
    {
        llama_kv_cache_iswa iswa(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, true,
            /*swa_full=*/false, true, 4096, 1, /*n_ubatch=*/2048, 1, {}, {});
        ok = require(iswa.max_context_cells() == 1024,
                     "iSWA (swa_full=false, oversized n_ubatch) caps context at SWA limit 1024") && ok;
    }

    (void) make_iswa_model;
    return ok;
}

// Test 4: llama_memory_hybrid and llama_memory_hybrid_idx::max_context_cells().
bool test_hybrid_idx_max_context_cells() {
    bool ok = true;
    constexpr size_t limit_bytes = 1048576ull; // 1 MiB
    fake_limited_gpu gpu("FakeHybrid", limit_bytes);

    auto build_qwen4exp = [&](uint32_t head_dim_attn, uint32_t head_dim_idx) {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
        const uint32_t n_layer = 2;
        const uint32_t n_embd = std::max(head_dim_attn, uint32_t(128)) * 2;
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_QWEN4EXP));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                    uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,                uint32_t(8192));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           uint32_t(256));
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    uint32_t(256));
        ms.add_kv(LLM_KV_EXPERT_COUNT,                  uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,             uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          head_dim_attn);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        head_dim_attn);
        ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,       uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,                uint32_t(256));
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL,               uint32_t(4));
        ms.add_kv(LLM_KV_SSM_STATE_SIZE,                uint32_t(128));
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,            uint32_t(2));
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,        uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,     uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,     std::vector<uint32_t>(n_layer, 4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,  uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  head_dim_idx);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,       uint32_t(8));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,       std::vector<uint32_t>{head_dim_attn/4, head_dim_attn/4, head_dim_attn/4, head_dim_attn/4});
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &gpu.device, nullptr };
        mparams.devices = devs;
        mparams.n_gpu_layers = 999;
        mparams.no_alloc = true;

        return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_init_from_user(gguf.get(), [](ggml_tensor *, void *) {}, nullptr, mparams),
            llama_model_free);
    };

    // 4a. Attention-bound: attn K/V = 2 * 128 * 2 = 512 B/cell (2048 cells), idx K = 1 * 64 * 2 = 128 B/cell (8192 cells).
    {
        auto m = build_qwen4exp(/*head_dim_attn=*/128, /*head_dim_idx=*/64);
        ok = require(m != nullptr, "synthetic Qwen4Exp (attn-bound) created") && ok;
        if (m) {
            llama_memory_hybrid_idx mem(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, 4096, 1, 0, LLAMA_SWA_TYPE_NONE,
                GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, /*offload=*/true, /*unified=*/true, nullptr, nullptr,
                [&](int32_t il) { return !m->hparams.is_recurrent(il); });
            ok = require(mem.max_context_cells() == 2048,
                         "hybrid_idx attn-bound returns min(attn=2048, idx=8192) == 2048") && ok;
        }
    }

    // 4b. Indexer-bound: attn K/V = 2 * 64 * 2 = 256 B/cell (4096 cells).
    //     With compress_ratios={4,4}, indexer_kpool > 0 doubles indexer K width (256 * 2 = 512 -> 1024 B/cell -> 1024 cells).
    {
        auto m = build_qwen4exp(/*head_dim_attn=*/64, /*head_dim_idx=*/256);
        ok = require(m != nullptr, "synthetic Qwen4Exp (idx-bound) created") && ok;
        if (m) {
            llama_memory_hybrid_idx mem(*m, GGML_TYPE_F16, GGML_TYPE_F16, false, 4096, 1, 0, LLAMA_SWA_TYPE_NONE,
                GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, true, true, nullptr, nullptr,
                [&](int32_t il) { return !m->hparams.is_recurrent(il); });
            ok = require(mem.max_context_cells() == 1024,
                         "hybrid_idx idx-bound returns min(attn=4096, idx_kpool=1024) == 1024") && ok;
        }
    }

    return ok;
}

// Test 5: llama_kv_cache_dsv4::max_context_cells().
bool test_dsv4_max_context_cells() {
    bool ok = true;
    // DeepSeek-V4.1: n_head_kv = 1, head_dim = 64, F16 -> 128 B/cell.
    // Set limit = 128 * 600 = 76800 B -> raw cache max = 600 cells, compressed cache (ratio=4) max_comp = 600.
    // Aligned compressed cells = 600 - 600 % 256 = 512 -> logical = 512 * 4 = 2048.
    // With swa_full = false & n_ubatch = 128, n_swa = 256 -> size_swa = 512 <= 600 (fits!), and kv_base has only
    // layers 2..5 (wait: layers 0,1 are SWA; layers 2..5 are non-SWA raw + compressed!).
    // So kv_raw base max = 600, kv_csa max logical = 2048 -> overall min = 600.
    // Now test a compressed-bound case by giving indexer_head_size = 512 (F16 -> 1024 B/cell):
    //   kv_lid max_comp = 512 * 1024 / 1024 = 512 -> wait: with limit = 1024 * 300 = 307200 B:
    //   kv_raw (128 B/cell) -> max = 2400 cells.
    //   kv_lid (1024 B/cell, ratio=4) -> max_comp = 300 -> aligned = 256 -> logical = 256 * 4 = 1024 cells!
    //   Overall limit must be 1024 (bounded by kv_lid with 256-cell padding inverse)!
    constexpr size_t limit_dsv4 = 1024ull * 300ull; // 307,200 B
    fake_limited_gpu gpu("FakeDSV4", limit_dsv4);

    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK41, gguf.get());
    const uint32_t n_layer = 6;
    const uint32_t n_vocab = 64;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,                llm_arch_name(LLM_ARCH_DEEPSEEK41));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                          n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                      uint32_t(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                    uint32_t(512));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                         n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,                 uint32_t(1024));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,                uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,             uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,                uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,              uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,                uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,               uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,          uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,            uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,           std::vector<uint32_t>{0, 0, 4, 4, 4, 4});
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,   160000.0f);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        uint32_t(512)); // 1024 B/comp-cell -> max_comp=300 -> aligned=256 -> logical=1024
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,             uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,         1e-5f);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,              uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,            1e-6f);
    ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                    uint32_t(0));
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                    10.0f);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,          uint32_t(1024));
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
    ggml_backend_dev_t devs[2] = { &gpu.device, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;
    mparams.no_alloc = true;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_init_from_user(gguf.get(), [](ggml_tensor *, void *) {}, nullptr, mparams),
        llama_model_free);
    ok = require(model != nullptr, "synthetic DeepSeek-V4.1 model created") && ok;
    if (!model) {
        return false;
    }

    llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
        /*swa_full=*/false, /*unified=*/false, /*kv_size=*/2048, /*n_seq_max=*/1, /*n_ubatch=*/128, /*n_pad=*/1,
        nullptr, nullptr);
    ok = require(dsv4.max_context_cells() == 1024,
                 "DSV4 compressed cache max_context_cells() applies 256-cell padding inverse * ratio (1024)") && ok;

    return ok;
}

// Helper: zero-init synthetic model weights so real llama_context + sched_reserve can execute cleanly.
void zero_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> zeros(nbytes, 0);
    ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t n_ctx_train) {
    // 2 layers, n_embd=128, n_head=2, n_head_kv=2, head_dim=64 -> K/V F16 row = 2 * 64 * 2 = 256 B/cell.
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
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

// Test 6: End-to-end llama_context enforcement across both non-SSD fallback and SSD fit_context paths.
bool test_context_enforcement_end_to_end() {
    bool ok = true;
    // Model has 256 B/cell per K or V tensor (F16).
    // With n_ctx_train = 16384, full K/V tensor = 16384 * 256 = 4,194,304 B (4 MiB).
    // Set limit = 4,194,300 B (4 bytes short — exact analog of Intel Arc 140T 1 GiB - 4 on 1M context!).
    // Without our fix, supports_op(SET_ROWS) rejects the 4 MiB tensor and sched_reserve() aborts at ggml-backend.cpp!
    constexpr uint32_t n_ctx_train = 16384;
    constexpr size_t   limit_4m_minus_4 = size_t(n_ctx_train) * 256u - 4u; // max_cells = 16383, aligned = 16128
    fake_limited_gpu gpu("FakeLimitedGPU", limit_4m_minus_4);

    auto model = make_real_tiny_llama(&gpu.device, n_ctx_train);
    ok = require(model != nullptr, "real tiny Llama model loaded on FakeLimitedGPU") && ok;
    if (!model) {
        return false;
    }

    auto base_cparams = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        return cp;
    };

    // 6a. Non-SSD fallback path with -c 0: must auto-cap to 16128 and pass sched_reserve() without aborting.
    {
        auto cp = base_cparams();
        cp.n_ctx = 0;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        ok = require(ctx != nullptr, "6a: non-SSD -c 0 created context without aborting") && ok;
        if (ctx) {
            ok = require(llama_n_ctx_seq(ctx.get()) == 16128 && llama_n_ctx(ctx.get()) == 16128,
                         "6a: non-SSD -c 0 capped n_ctx to 16128") && ok;
        }
    }

    // 6b. Non-SSD fallback path with explicit -c 16384: must throw descriptive std::runtime_error instead of aborting.
    {
        auto cp = base_cparams();
        cp.n_ctx = 16384;
        bool threw_limit = false;
        try {
            llama_context ctx(*model, cp);
        } catch (const std::runtime_error & e) {
            threw_limit = std::strstr(e.what(), "KV tensor limit") != nullptr;
        }
        ok = require(threw_limit, "6b: non-SSD explicit -c > limit threw clear KV tensor limit error") && ok;
    }

    // 6c. Non-SSD multi-stream (-c 0, -np 2, kv_unified=false):
    //     bytes_per_cell = 256 * 2 = 512 B -> max_cells = 8191 -> aligned = 7936/seq -> n_ctx = 15872.
    {
        auto cp = base_cparams();
        cp.n_ctx      = 0;
        cp.n_seq_max  = 2;
        cp.kv_unified = false;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        ok = require(ctx != nullptr, "6c: non-SSD -c 0 -np 2 created context without aborting") && ok;
        if (ctx) {
            ok = require(llama_n_ctx_seq(ctx.get()) == 7936 && llama_n_ctx(ctx.get()) == 15872,
                         "6c: non-SSD -c 0 -np 2 capped n_ctx_seq=7936, n_ctx=15872") && ok;
        }
    }

    // Create temp directory for kv.spill_directory tests.
    const std::filesystem::path spill_dir =
        std::filesystem::temp_directory_path() / "chelaserver_test_kv_tensor_limit_spill";
    std::error_code ec;
    std::filesystem::remove_all(spill_dir, ec);
    std::filesystem::create_directories(spill_dir, ec);

    auto make_ssd_opts = [&](bool with_spill) {
        char err[256] = {};
        std::string spill_json = "[\"" + spill_dir.u8string() + "\"]";
        llama_ssd_override ov = { "kv.spill_directory", spill_json.c_str() };
        return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
            llama_ssd_options_create(nullptr, with_spill ? &ov : nullptr, with_spill ? 1 : 0, nullptr, err, sizeof(err)),
            llama_ssd_options_free);
    };

    // 6d. SSD fit_context path with -c 0 -b 16384 -ub 512 and kv.spill_directory (exact report repro!).
    {
        auto opts = make_ssd_opts(/*with_spill=*/true);
        ok = require(opts != nullptr, "6d: llama_ssd_options_create with spill dir succeeded") && ok;
        if (opts) {
            auto cp = base_cparams();
            cp.n_ctx       = 0;
            cp.n_batch     = 16384;
            cp.n_ubatch    = 512;
            cp.ssd_options = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "6d: SSD fit_context -c 0 with spill dir created context") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) <= 8192 && llama_n_ctx(ctx.get()) >= 256,
                             "6d: SSD fit_context capped n_ctx to step multiple <= 8192") && ok;
                ok = require(llama_n_batch(ctx.get()) == llama_n_ctx(ctx.get()),
                             "6d: SSD fit_context clamped n_batch to capped n_ctx") && ok;
            }
        }
    }

    // 6e. SSD fit_context path with spill dir and explicit -c 16384 > limit: must throw cleanly.
    {
        auto opts = make_ssd_opts(/*with_spill=*/true);
        if (opts) {
            auto cp = base_cparams();
            cp.n_ctx       = 16384;
            cp.ssd_options = opts.get();
            bool threw_limit = false;
            try {
                llama_context ctx(*model, cp);
            } catch (const std::runtime_error & e) {
                threw_limit = std::strstr(e.what(), "KV tensor limit") != nullptr;
            }
            ok = require(threw_limit, "6e: SSD fit_context explicit -c > limit threw clear error") && ok;
        }
    }

    // 6f. SSD fit_context path with spill dir and explicit -c 16128 <= limit: must succeed!
    {
        auto opts = make_ssd_opts(/*with_spill=*/true);
        if (opts) {
            auto cp = base_cparams();
            cp.n_ctx       = 16128;
            cp.ssd_options = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "6f: SSD fit_context explicit -c 16128 <= limit succeeded") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) <= 16128, "6f: n_ctx respected limit") && ok;
            }
        }
    }

    // 6g. Sub-step backend limit (< 8192 cells) on SSD fit_context -c 0: must cap to 256-aligned (3840), not throw!
    {
        constexpr size_t sub_step_limit = size_t(4096) * 256u - 4u; // max_cells = 4095, fit_limit = 3840
        fake_limited_gpu sub_gpu("FakeSubStepGPU", sub_step_limit);
        auto sub_model = make_real_tiny_llama(&sub_gpu.device, n_ctx_train);
        auto opts = make_ssd_opts(/*with_spill=*/false);
        ok = require(sub_model != nullptr && opts != nullptr, "6g: sub-step model and SSD opts created") && ok;
        if (sub_model && opts) {
            auto cp = base_cparams();
            cp.n_ctx       = 0;
            cp.ssd_options = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(sub_model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "6g: SSD fit_context with sub-step limit (<8192) succeeded") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) <= 3840 && llama_n_ctx(ctx.get()) >= 256,
                             "6g: sub-step fitted n_ctx is 256-aligned <= 3840") && ok;
            }
        }
    }

    // 6h. Explicit RoPE-scaled context exceeding n_ctx_train (when n_ctx_train itself fits the backend limit)
    //     with SSD spill enabled: must still reject before allocation instead of skipping the check.
    {
        auto rope_model = make_real_tiny_llama(&gpu.device, /*n_ctx_train=*/12288);
        auto opts = make_ssd_opts(/*with_spill=*/true);
        ok = require(rope_model != nullptr && opts != nullptr, "6h: RoPE-scaled model and SSD opts created") && ok;
        if (rope_model && opts) {
            auto cp = base_cparams();
            cp.n_ctx             = 16384; // > n_ctx_train (12288) and > max_cells (16383)
            cp.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            cp.rope_freq_scale   = 0.5f;
            cp.ssd_options       = opts.get();
            bool threw_limit = false;
            try {
                llama_context ctx(*rope_model, cp);
            } catch (const std::runtime_error & e) {
                threw_limit = std::strstr(e.what(), "KV tensor limit") != nullptr;
            }
            ok = require(threw_limit, "6h: explicit RoPE-scaled -c > n_train and > limit threw clear error") && ok;
        }
    }

    std::filesystem::remove_all(spill_dir, ec);
    return ok;
}

// Test 7: Real Vulkan runtime boundary check (skipped if no Vulkan backend is available).
bool test_real_vulkan_boundary() {
    ggml_backend_load_all();
    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strncmp(name, "Vulkan", 6) == 0) {
            vk_dev = dev;
            break;
        }
    }
    if (!vk_dev) {
        std::printf("  SKIP real_vulkan_boundary (no Vulkan backend available)\n");
        return true;
    }

    const size_t limit = ggml_backend_dev_shader_tensor_limit(vk_dev);
    std::printf("  Vulkan device: %s (%s), shader_tensor_limit = %zu bytes\n",
                ggml_backend_dev_name(vk_dev), ggml_backend_dev_description(vk_dev), limit);

    bool ok = require(limit > 0 && limit < SIZE_MAX, "Vulkan shader_tensor_limit is finite and > 0");
    if (!ok) {
        return false;
    }

    // Build a no_alloc SET_ROWS op matching cache_k_l3 (ne0=512, F16 -> 1024 B/row) at max_rows and max_rows + 1.
    constexpr int64_t ne0 = 512;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_F16, ne0); // 1024 B
    const int64_t max_rows = int64_t(limit / row_bytes);
    ok = require(max_rows >= 1, "Vulkan limit fits at least 1 F16 row") && ok;

    auto check_set_rows = [&](int64_t n_rows, bool expected, const char * label) {
        ggml_init_params p = { ggml_tensor_overhead() * 16, nullptr, /*no_alloc=*/true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * dst  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, n_rows);
        ggml_tensor * src  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 1);
        ggml_tensor * idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * op   = ggml_set_rows(ctx, dst, src, idxs);
        const bool supported = ggml_backend_dev_supports_op(vk_dev, op);
        ggml_free(ctx);
        if (supported != expected) {
            std::fprintf(stderr, "FAIL: %s: n_rows=%" PRId64 " (bytes=%zu vs limit=%zu) supports_op=%d (expected %d)\n",
                         label, n_rows, size_t(n_rows) * row_bytes, limit, int(supported), int(expected));
            return false;
        }
        return true;
    };

    ok = check_set_rows(max_rows,     true,  "Vulkan SET_ROWS at <= shader_tensor_limit") && ok;
    ok = check_set_rows(max_rows + 1, false, "Vulkan SET_ROWS at > shader_tensor_limit") && ok;

    // When the device limit is small enough for an in-memory test (e.g., GGML_VK_FORCE_MAX_BUFFER_SIZE=4194300),
    // verify full end-to-end llama_context auto-capping and real Vulkan sched_reserve() without aborting.
    if (limit <= (size_t(8) << 20)) {
        const uint32_t row_f16 = 256; // make_real_tiny_llama: n_head_kv=2, head_dim=64, F16
        const uint32_t max_cells = uint32_t(limit / row_f16);
        const uint32_t aligned = max_cells - max_cells % 256;
        if (aligned >= 256) {
            const uint32_t n_ctx_over = aligned + 256;
            auto model = make_real_tiny_llama(vk_dev, n_ctx_over);
            ok = require(model != nullptr, "Vulkan end-to-end model created") && ok;
            if (model) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 0;
                cp.type_k          = GGML_TYPE_F16;
                cp.type_v          = GGML_TYPE_F16;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.n_threads       = 1;
                cp.n_threads_batch = 1;
                cp.n_batch         = 256;
                cp.n_ubatch        = 256;
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                ok = require(ctx != nullptr && llama_n_ctx_seq(ctx.get()) == aligned,
                             "Vulkan end-to-end -c 0 auto-capped n_ctx and passed real Vulkan sched_reserve()") && ok;
            }
        }
    }

    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok = test_shader_tensor_limit_api()     && ok;
    ok = test_kv_cache_max_context_cells()  && ok;
    ok = test_iswa_max_context_cells()      && ok;
    ok = test_hybrid_idx_max_context_cells() && ok;
    ok = test_dsv4_max_context_cells()      && ok;
    ok = test_context_enforcement_end_to_end() && ok;
    ok = test_real_vulkan_boundary()        && ok;

    if (!ok) {
        return 1;
    }
    std::puts("KV_TENSOR_LIMIT_PASS");
    return 0;
}
