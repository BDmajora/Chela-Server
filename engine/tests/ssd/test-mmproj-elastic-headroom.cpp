// SPDX-License-Identifier: Apache-2.0
// Regression tests for multimodal projector (mmproj) allocation safety and elastic headroom:
// 1. clip_init() returns null cleanly instead of triggering GGML_ASSERT(buffer) when the GPU
//    backend fails weight allocation (OOM).
// 2. clip_init(..., warmup=true) returns null cleanly when compute-buffer reservation fails.
// 3. clip_image_batch_encode() / mtmd_encode_chunk() handles lazy warmup compute OOM cleanly,
//    reports allocation failure (clip_last_alloc_failed / return code 2), preserves AUTO flash
//    attention mode, and succeeds on retry once device headroom is freed.
// 4. common_init_from_params() invokes its before_context hook after llama_model load and before
//    context creation (allowing mmproj to reduce reported free device memory before elastic
//    homing/caching runs), and aborts context creation cleanly when the hook returns false.
// 5. llama_ssd_reclaim_device_homes() returns false safely for null and non-homed contexts.

#include "common.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-ssd.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void set_env_var(const char * key, const char * value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) {
        setenv(key, value, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct mock_device_state {
    std::atomic<size_t> budget_bytes{0};
    std::atomic<size_t> used_bytes{0};
    std::atomic<size_t> total_bytes{16ULL << 20};
    std::atomic<size_t> failed_allocs{0};
    std::atomic<size_t> mem_queries{0};

    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend_buffer_type buft{};
};

struct mock_buf_ctx {
    mock_device_state *  state;
    size_t               logical_size;
    std::vector<uint8_t> storage;
    void *               aligned_base;
};

static const char * mock_reg_name(ggml_backend_reg_t) { return "MockClip"; }
static size_t mock_reg_dev_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    auto * st = static_cast<mock_device_state *>(reg->context);
    return index == 0 ? &st->device : nullptr;
}
static void * mock_reg_get_proc_address(ggml_backend_reg_t, const char *) { return nullptr; }

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    ctx->state->used_bytes.fetch_sub(ctx->logical_size, std::memory_order_relaxed);
    delete ctx;
}
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    return ctx->aligned_base;
}
static void mock_buf_memset(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (size > 0) {
        std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
    }
}
static void mock_buf_set(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (size > 0) {
        std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
    }
}
static void mock_buf_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (size > 0) {
        std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
    }
}
static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    if (ctx->logical_size > 0 && ctx->aligned_base) {
        std::memset(ctx->aligned_base, value, ctx->logical_size);
    }
}

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MockClip0"; }
static size_t mock_buft_alignment(ggml_backend_buffer_type_t) { return 32; }
static bool mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }
static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_device_state *>(buft->context);
    const size_t used = st->used_bytes.load(std::memory_order_relaxed);
    const size_t budget = st->budget_bytes.load(std::memory_order_relaxed);
    if (size > budget || used > budget - size) {
        st->failed_allocs.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    static const ggml_backend_buffer_i buf_iface = {
        /* .free_buffer   = */ mock_buf_free,
        /* .get_base      = */ mock_buf_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ mock_buf_memset,
        /* .set_tensor    = */ mock_buf_set,
        /* .get_tensor    = */ mock_buf_get,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ mock_buf_clear,
        /* .reset         = */ nullptr,
        /* .set_usage     = */ nullptr,
    };
    constexpr size_t k_align = 32;
    auto * ctx = new mock_buf_ctx{ st, size, std::vector<uint8_t>(size > 0 ? size + k_align : 0, 0), nullptr };
    if (size > 0) {
        const auto raw = reinterpret_cast<std::uintptr_t>(ctx->storage.data());
        const auto aligned = (raw + (k_align - 1)) & ~(k_align - 1);
        ctx->aligned_base = reinterpret_cast<void *>(aligned);
    }
    st->used_bytes.fetch_add(size, std::memory_order_relaxed);
    return ggml_backend_buffer_init(buft, buf_iface, ctx, size);
}

static const char * mock_be_name(ggml_backend_t) { return "MockClip0"; }
static void mock_be_free(ggml_backend_t backend) { delete backend; }
static enum ggml_status mock_be_graph_compute(ggml_backend_t, ggml_cgraph * cgraph) {
    if (cgraph && ggml_graph_n_nodes(cgraph) > 0) {
        ggml_tensor * out = ggml_graph_node(cgraph, -1);
        if (out && out->data) {
            std::memset(out->data, 0, ggml_nbytes(out));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockClip0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Mock budget-capped iGPU for CLIP OOM tests"; }
static void mock_dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * st = static_cast<mock_device_state *>(dev->context);
    st->mem_queries.fetch_add(1, std::memory_order_relaxed);
    const size_t budget = st->budget_bytes.load(std::memory_order_relaxed);
    const size_t used = st->used_bytes.load(std::memory_order_relaxed);
    *total = st->total_bytes.load(std::memory_order_relaxed);
    *free = budget > used ? budget - used : 0;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; }
static void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->type        = mock_dev_type(dev);
    props->device_id   = nullptr;
    mock_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events               = */ false,
    };
}
static ggml_backend_t mock_dev_init(ggml_backend_dev_t dev, const char *) {
    static const ggml_backend_i be_iface = {
        /* .get_name            = */ mock_be_name,
        /* .free                = */ mock_be_free,
        /* .set_tensor_async    = */ nullptr,
        /* .get_tensor_async    = */ nullptr,
        /* .set_tensor_2d_async = */ nullptr,
        /* .get_tensor_2d_async = */ nullptr,
        /* .cpy_tensor_async    = */ nullptr,
        /* .synchronize         = */ nullptr,
        /* .graph_plan_create   = */ nullptr,
        /* .graph_plan_free     = */ nullptr,
        /* .graph_plan_update   = */ nullptr,
        /* .graph_plan_compute  = */ nullptr,
        /* .graph_compute       = */ mock_be_graph_compute,
        /* .event_record        = */ nullptr,
        /* .event_wait          = */ nullptr,
        /* .graph_optimize      = */ nullptr,
        /* .graph_reserve       = */ nullptr,
    };
    auto * be = new ggml_backend{};
    be->guid    = nullptr;
    be->iface   = be_iface;
    be->device  = dev;
    be->context = dev->context;
    return be;
}
static ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_device_state *>(dev->context);
    return &st->buft;
}
static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
static bool mock_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_device_state *>(dev->context);
    return buft == &st->buft;
}

void init_mock_device(mock_device_state & st) {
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
    st.reg.api_version = GGML_BACKEND_API_VERSION;
    st.reg.iface       = reg_iface;
    st.reg.context     = &st;
    st.device.iface    = dev_iface;
    st.device.reg      = &st.reg;
    st.device.context  = &st;
    st.buft.iface      = buft_iface;
    st.buft.device     = &st.device;
    st.buft.context    = &st;
}

void write_tiny_text_gguf(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 128);
    gguf_set_val_u32(model.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char text[8];
        std::snprintf(text, sizeof(text), "<0x%02X>", i);
        words.emplace_back(text);
    }
    std::vector<const char *> tokens;
    tokens.reserve(words.size());
    for (const auto & w : words) {
        tokens.push_back(w.c_str());
    }
    std::vector<int32_t> types(words.size(), 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add = [&](const char * name, int rows) {
        auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 32, rows)
                        : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 32);
        ggml_set_name(t, name);
        auto * values = static_cast<float *>(t->data);
        std::fill(values, values + ggml_nelements(t), 0.125f);
        gguf_add_tensor(model.get(), t);
    };
    add("token_embd.weight", 259);
    add("output_norm.weight", 0);
    add("output.weight", 259);
    add("blk.0.attn_norm.weight", 0);
    add("blk.0.attn_q.weight", 32);
    add("blk.0.attn_k.weight", 32);
    add("blk.0.attn_v.weight", 32);
    add("blk.0.attn_output.weight", 32);
    add("blk.0.ffn_norm.weight", 0);
    add("blk.0.ffn_gate.weight", 32);
    add("blk.0.ffn_down.weight", 32);
    add("blk.0.ffn_up.weight", 32);

    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "failed to write tiny text gguf");
}

void write_tiny_mmproj_gguf(const fs::path & path) {
    constexpr int n_embd     = 8;
    constexpr int proj_dim   = 32;
    constexpr int image_size = 4;
    constexpr int patch_size = 2;
    constexpr int n_patches  = (image_size / patch_size) * (image_size / patch_size);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny mmproj gguf context");

    gguf_set_val_str(gguf.get(), "general.architecture", "clip");
    gguf_set_val_str(gguf.get(), "general.name", "tiny-mmproj");
    gguf_set_val_bool(gguf.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str(gguf.get(), "clip.projector_type", "mlp");
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", n_embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 0);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", image_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    const float mean[3] = { 0.0f, 0.0f, 0.0f };
    const float stdv[3] = { 1.0f, 1.0f, 1.0f };
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    const auto zero_fill = [](ggml_tensor * t, const char * name) {
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        return t;
    };
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, patch_size, patch_size, 3, n_embd), "v.patch_embd.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_patches), "v.position_embd.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, proj_dim), "mm.0.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "mm.0.bias"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, proj_dim, proj_dim), "mm.2.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "mm.2.bias"));

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny mmproj gguf");
}

struct temp_dir_guard {
    fs::path path;
    ~temp_dir_guard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

} // namespace

int main() {
    llama_backend_init();

    static mock_device_state mock;
    init_mock_device(mock);
    ggml_backend_register(&mock.reg);
    set_env_var("MTMD_BACKEND_DEVICE", "MockClip0");

    temp_dir_guard tmp{ fs::temp_directory_path() / "chelaserver-test-mmproj-elastic-headroom" };
    std::error_code ec;
    fs::remove_all(tmp.path, ec);
    require(fs::create_directories(tmp.path, ec), "failed to create temp directory");

    const fs::path text_path   = tmp.path / "tiny-text.gguf";
    const fs::path mmproj_path = tmp.path / "tiny-mmproj.gguf";
    write_tiny_text_gguf(text_path);
    write_tiny_mmproj_gguf(mmproj_path);

    // Load tiny text model once for mtmd_init_from_file tests (public MTMD_API works with shared DLLs on Windows).
    llama_model_params text_mp = llama_model_default_params();
    text_mp.n_gpu_layers = 0;
    llama_model_ptr text_model(llama_model_load_from_file(text_path.string().c_str(), text_mp));
    require(text_model != nullptr, "failed to load tiny text model");

    // 1. Measure exact weight buffer size with generous budget.
    size_t weight_bytes = 0;
    {
        mock.budget_bytes.store(8ULL << 20);
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu         = true;
        mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        mp.warmup          = false;
        mp.print_timings   = false;
        mp.n_threads       = 1;
        mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.string().c_str(), text_model.get(), mp));
        require(mctx != nullptr, "baseline mtmd_init_from_file should succeed");
        weight_bytes = mock.used_bytes.load();
        require(weight_bytes > 0, "baseline mtmd_init_from_file should allocate weights on MockClip0");
        mctx.reset();
        require(mock.used_bytes.load() == 0, "mtmd_free should release all weight bytes");
    }

    // 2. Weight allocation OOM returns null cleanly instead of hitting GGML_ASSERT(buffer).
    {
        mock.failed_allocs.store(0);
        mock.budget_bytes.store(weight_bytes - 1);
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu         = true;
        mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        mp.warmup          = false;
        mp.print_timings   = false;
        mp.n_threads       = 1;
        mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.string().c_str(), text_model.get(), mp));
        require(mctx == nullptr, "mtmd_init_from_file must return null on weight OOM");
        require(mock.failed_allocs.load() > 0, "weight OOM must have exercised mock alloc refusal");
        require(mock.used_bytes.load() == 0, "weight OOM must leak zero device bytes");
    }

    // 3. Eager warmup compute OOM returns null cleanly.
    {
        mock.failed_allocs.store(0);
        mock.budget_bytes.store(weight_bytes);
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu         = true;
        mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        mp.warmup          = true;
        mp.print_timings   = false;
        mp.n_threads       = 1;
        mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.string().c_str(), text_model.get(), mp));
        require(mctx == nullptr, "mtmd_init_from_file warmup must return null on compute OOM");
        require(mock.failed_allocs.load() > 0, "warmup OOM must have exercised mock alloc refusal");
        require(mock.used_bytes.load() == 0, "warmup OOM must leak zero device bytes");
    }
    text_model.reset();

    // 4. Lazy warmup compute OOM reports allocation failure (code 2 via mtmd_encode_chunk)
    //    and succeeds cleanly once device headroom is freed.
    {
        mock.budget_bytes.store(weight_bytes);
        common_params params;
        params.model.path    = text_path.string();
        params.n_gpu_layers  = 0;
        params.n_ctx         = 64;
        params.n_batch       = 32;
        params.n_ubatch      = 32;
        params.warmup        = false;
        params.fit_params    = false;

        mtmd::context_ptr mctx;
        size_t free_after_mmproj = 0;
        bool hook_ran = false;

        auto llama_init = common_init_from_params(params, [&](llama_model * loaded_model) {
            hook_ran = true;
            require(loaded_model != nullptr, "before_context hook must receive loaded model");
            size_t free_before = 0, total = 0;
            mock_dev_memory(&mock.device, &free_before, &total);
            require(free_before == weight_bytes, "before_context must run with full mock budget");

            mtmd_context_params mp = mtmd_context_params_default();
            mp.use_gpu         = true;
            mp.warmup          = false;
            mp.n_threads       = 1;
            mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            mp.print_timings   = false;
            mctx.reset(mtmd_init_from_file(mmproj_path.string().c_str(), loaded_model, mp));
            require(mctx != nullptr, "mtmd_init_from_file should fit in exact weight_bytes budget");

            mock_dev_memory(&mock.device, &free_after_mmproj, &total);
            require(free_after_mmproj == 0, "mmproj allocation must already reduce reported free device memory before context init");
            return true;
        });

        require(hook_ran, "before_context hook must have executed");
        require(llama_init->model() != nullptr && llama_init->context() != nullptr, "model and context should initialize");
        require(!llama_ssd_reclaim_device_homes(nullptr, 1), "reclaim on null context must return false");
        require(!llama_ssd_reclaim_device_homes(llama_init->context(), 256ULL << 20), "reclaim without elastic homes must return false");

        // Tokenize a 4x4 RGB image into an image chunk.
        const std::vector<unsigned char> pixels(4 * 4 * 3, 128);
        mtmd::bitmap bmp(4, 4, pixels.data());
        const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
        mtmd_input_text inp = {};
        inp.text          = mtmd_default_marker();
        inp.add_special   = false;
        inp.parse_special = true;
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        require(mtmd_tokenize(mctx.get(), chunks.ptr.get(), &inp, &bmp_ptr, 1) == 0, "mtmd_tokenize should succeed");
        require(chunks.size() == 1, "expected a single image chunk");

        // With 0 bytes left for compute, encode must return 2 (allocation failure) without crashing.
        mock.failed_allocs.store(0);
        const int32_t oom_ret = mtmd_encode_chunk(mctx.get(), chunks[0]);
        require(oom_ret == 2, "mtmd_encode_chunk must return 2 on backend compute OOM, got " + std::to_string(oom_ret));
        require(mock.failed_allocs.load() > 0, "compute OOM must have exercised mock alloc refusal");

        // After freeing headroom (simulating llama_ssd_reclaim_device_homes), retry must succeed.
        mock.budget_bytes.store(8ULL << 20);
        const int32_t ok_ret = mtmd_encode_chunk(mctx.get(), chunks[0]);
        require(ok_ret == 0, "mtmd_encode_chunk retry after freeing headroom must succeed, got " + std::to_string(ok_ret));

        mctx.reset();
    }
    require(mock.used_bytes.load() == 0, "all mock device bytes should be released after mtmd free");

    // 5. Returning false from before_context aborts context creation cleanly.
    {
        common_params params;
        params.model.path   = text_path.string();
        params.n_gpu_layers = 0;
        params.n_ctx        = 64;
        params.fit_params   = false;
        auto llama_init = common_init_from_params(params, [](llama_model * loaded_model) {
            require(loaded_model != nullptr, "model must be loaded before abort hook");
            return false;
        });
        require(llama_init->model() != nullptr, "model should remain populated when before_context returns false");
        require(llama_init->context() == nullptr, "context must not be created when before_context returns false");
    }

    set_env_var("MTMD_BACKEND_DEVICE", nullptr);
    llama_backend_free();
    std::printf("test-mmproj-elastic-headroom: PASS\n");
    return 0;
}
