// SPDX-License-Identifier: Apache-2.0
#include "server-context.h"
#include "server-prompt-cache-fixture.h"
#include "chelaserver/prompt-cache.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

static constexpr int prefix_tokens = 96;
static constexpr int prompt_tokens = 384;
static constexpr llama_token merged_token = 259;
static constexpr int vocab_size = merged_token + 1;
static constexpr int width = 32;
static constexpr llama_token base_token = 3 + 'A';
static constexpr llama_token adapted_token = 3 + 'B';

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Uniform attention makes the first output depend on values stored during prefill.
// The logits choose A for the base model and B with the active value adapter.
static void write_model(const fs::path & path, bool long_rope = false, bool gemma2_swa = false) {
    const int n_layer = gemma2_swa ? 2 : 1;
    const std::string arch = gemma2_swa ? "gemma2" : "llama";
    const auto key = [&](const char * name) { return arch + "." + name; };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "could not create prompt-cache model fixture");
    gguf_set_val_str(model.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), key("context_length").c_str(), long_rope ? 1024 : 512);
    gguf_set_val_u32(model.get(), key("embedding_length").c_str(), width);
    gguf_set_val_u32(model.get(), key("block_count").c_str(), n_layer);
    gguf_set_val_u32(model.get(), key("feed_forward_length").c_str(), width);
    gguf_set_val_u32(model.get(), key("attention.head_count").c_str(), 1);
    gguf_set_val_f32(model.get(), key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (gemma2_swa) {
        gguf_set_val_u32(model.get(), "gemma2.attention.sliding_window", 16);
    }
    if (long_rope) {
        gguf_set_val_str(model.get(), "llama.rope.scaling.type", "longrope");
        gguf_set_val_u32(model.get(), "llama.rope.scaling.original_context_length", 256);
    }
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char word[7];
        std::snprintf(word, sizeof(word), "<0x%02X>", i);
        words.emplace_back(word);
    }
    words.emplace_back("yy");
    std::vector<const char *> tokens;
    for (const auto & word : words) {
        tokens.push_back(word.c_str());
    }
    std::vector<int32_t> types(vocab_size, 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    types[merged_token] = 1;
    const std::vector<float> scores(vocab_size, 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add = [&](const std::string & name, int rows = 0, float value = 0.0f) {
        auto * tensor = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, rows) :
                               ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
        ggml_set_name(tensor, name.c_str());
        auto * values = static_cast<float *>(tensor->data);
        std::fill(values, values + ggml_nelements(tensor), value);
        gguf_add_tensor(model.get(), tensor);
        return values;
    };
    auto * embeddings = add("token_embd.weight", vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        embeddings[i * width] = 1.0f;
    }
    add("output_norm.weight", 0, 1.0f);
    if (gemma2_swa) {
        // Gemma 2 ties output weights to input embeddings.
        embeddings[base_token * width] = 2.0f;
        embeddings[adapted_token * width + 1] = 2.0f;
        embeddings[merged_token * width + 2] = 10.0f;
    } else {
        auto * output = add("output.weight", vocab_size);
        output[base_token * width] = 1.0f;
        output[adapted_token * width + 1] = 1.0f;
        if (long_rope) {
            for (int i = 0; i < vocab_size * width; ++i) {
                embeddings[i] = std::sin(0.7f * (i / width) + 1.3f * (i % width));
                const int token = i / width;
                const bool printable = token >= 3 + ' ' && token <= 3 + '~';
                output[i] = printable ? std::cos(0.9f * token + 0.5f * (i % width)) : 0.0f;
            }
            for (const auto & [name, factor] : { std::pair<const char *, float>{ "rope_factors_long.weight", 32.0f },
                                                 std::pair<const char *, float>{ "rope_factors_short.weight", 1.0f } }) {
                auto * factors = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width / 2);
                ggml_set_name(factors, name);
                std::fill_n(static_cast<float *>(factors->data), width / 2, factor);
                gguf_add_tensor(model.get(), factors);
            }
        }
    }
    for (int layer = 0; layer < n_layer; ++layer) {
        const auto block = "blk." + std::to_string(layer) + ".";
        add(block + "attn_norm.weight", 0, 1.0f);
        auto * queries = add(block + "attn_q.weight", width);
        auto * keys    = add(block + "attn_k.weight", width);
        auto * values  = add(block + "attn_v.weight", width);
        auto * attn_o  = add(block + "attn_output.weight", width);
        attn_o[width + 1] = 1.0f;
        if (long_rope) {
            for (int i = 0; i < width; ++i) {
                queries[i * width + i] = keys[i * width + i] = values[i * width + i] = attn_o[i * width + i] = 1.0f;
            }
        }
        if (gemma2_swa) {
            values[width + 1] = 1.0f;
            add(block + "post_attention_norm.weight", 0, 1.0f);
            add(block + "post_ffw_norm.weight", 0, 1.0f);
        }
        add(block + "ffn_norm.weight", 0, 1.0f);
        add(block + "ffn_gate.weight", width);
        add(block + "ffn_down.weight", width);
        add(block + "ffn_up.weight", width);
    }
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write prompt-cache model fixture");
}

// A rank-one update sends the first input component to the second value component.
static void write_adapter(const fs::path & path, float value, std::optional<uint32_t> invocation = {}) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 16, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> adapter(gguf_init_empty(), gguf_free);
    require(weights && adapter, "could not create LoRA fixture");
    gguf_set_val_str(adapter.get(), "general.type", "adapter");
    gguf_set_val_str(adapter.get(), "general.architecture", "llama");
    gguf_set_val_str(adapter.get(), "adapter.type", "lora");
    gguf_set_val_f32(adapter.get(), "adapter.lora.alpha", 1.0f);
    if (invocation) {
        gguf_set_arr_data(adapter.get(), "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, &*invocation, 1);
    }

    const auto add = [&](const char * name, int columns, int rows, int component, float value) {
        auto * tensor = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, columns, rows);
        ggml_set_name(tensor, name);
        auto * values = static_cast<float *>(tensor->data);
        std::fill(values, values + ggml_nelements(tensor), 0.0f);
        values[component] = value;
        gguf_add_tensor(adapter.get(), tensor);
    };
    add("blk.0.attn_v.weight.lora_a", width, 1, 0, 1.0f);
    add("blk.0.attn_v.weight.lora_b", 1, width, 1, value);
    require(gguf_write_to_file(adapter.get(), path.string().c_str(), false), "could not write LoRA fixture");
}

static bool has_prompt_file(const fs::path & cache) {
    for (const auto & item : fs::directory_iterator(cache)) {
        if (item.path().extension() == ".prompt") {
            return true;
        }
    }
    return false;
}

struct server_run {
    server_context server;
    std::thread worker;

    explicit server_run(common_params params) {
        require(server.load_model(params), "could not load prompt-cache model fixture");
        worker = std::thread([this] { server.start_loop(); });
    }

    void stop() {
        if (worker.joinable()) {
            server.terminate();
            worker.join();
        }
    }

    ~server_run() {
        stop();
    }
};

static server_task_result_ptr receive(server_response_reader & reader) {
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
    require(result && !result->is_error(), "prompt-cache request failed");
    return result;
}

static llama_tokens make_prompt(llama_token suffix, int count = prompt_tokens) {
    llama_tokens prompt(count, suffix);
    std::fill_n(prompt.begin(), std::min(count, prefix_tokens), base_token);
    return prompt;
}

struct completion {
    int cached;
    llama_token token;
};

static void require_completion(completion actual, int cached, llama_token token, const char * message) {
    if (actual.cached != cached || actual.token != token) {
        std::fprintf(stderr, "Cached tokens: %d (expected %d), first token: %d (expected %d)\n",
                     actual.cached, cached, actual.token, token);
        throw std::runtime_error(message);
    }
}

static completion first_token(server_context & server, const llama_tokens & prompt, std::optional<float> scale,
        int id_slot, int id_adapter = 0, int n_shared = prefix_tokens, int n_cache_reuse = 0) {
    auto reader = server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.id_slot = id_slot;
    task.tokens = server_tokens(prompt, false);
    task.points.n_shared = n_shared;
    task.params.n_predict = 1;
    task.params.n_cache_reuse = n_cache_reuse;
    task.params.stream = false;
    task.params.return_tokens = true;
    task.params.sampling.temp = 0;
    if (scale) {
        task.params.lora[id_adapter] = *scale;
    }
    reader.post_task(std::move(task));
    const auto result = receive(reader);
    const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
    require(done && done->tokens.size() == 1, "the request did not complete with exactly one token");
    return {done->n_prompt_tokens_cache, done->tokens.front()};
}

static completion first_token(server_context & server, std::optional<float> scale = {}, int id_slot = -1) {
    return first_token(server, make_prompt(3 + 'y'), scale, id_slot);
}

static completion first_token(const common_params & params, std::optional<float> scale = {}) {
    server_run restarted(params);
    return first_token(restarted.server, scale);
}

static void require_prewarm(server_context & server, const llama_tokens & tokens, int cached,
        std::optional<float> adapter_scale = {}) {
    auto reader = server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.prewarm = true;
    task.tokens = server_tokens(tokens, false);
    if (adapter_scale) {
        task.params.lora[0] = *adapter_scale;
    }
    reader.post_task(std::move(task));
    const auto result = receive(reader);
    const auto * receipt = dynamic_cast<const server_task_result_prewarm *>(result.get());
    require(receipt && receipt->cached == cached && receipt->evaluated == (int) tokens.size() - cached,
            "incorrect prewarm token counts");
}

static void test_prewarm(common_params params, const fs::path & cache, bool start_from_completion) {
    require(fs::create_directory(cache), "could not create prewarm cache");
    params.cache_disk = cache.string();
    const llama_tokens prefix(prefix_tokens, base_token);
    {
        server_run run(params);
        if (start_from_completion) {
            require_completion(first_token(run.server, prefix, {}, -1, 0, 0), 0, base_token, "cold completion failed");
            require(!has_prompt_file(cache), "the completed prefix must initially be live only");
        } else {
            require_prewarm(run.server, prefix, 0);
        }
        require_prewarm(run.server, prefix, prefix_tokens);
        require(has_prompt_file(cache), "prewarm must persist before slot eviction");
    }
    require_completion(first_token(params), prefix_tokens, base_token, "first chat must reuse prewarm after restart");
}

static void test_recipe_prewarm(common_params params) {
    params.chat_template = "chatml";
    params.cache_disk.clear();
    server_run run(params);
    server_routes routes(params, run.server);
    routes.update_meta(run.server);
    const std::function<bool()> keep_reading = [] { return false; };
    const auto prewarm = [&](const json & messages) {
        const json body = {{"responses", {{"input", messages}}}};
        const auto response = routes.post_prewarm({{}, {}, "/prewarm", {}, body.dump(), {}, keep_reading});
        require(response->status == 200, "text recipe failed to prewarm");
        return json::parse(response->data);
    };
    json messages = {{{"role", "developer"}, {"content", "Shared instructions"}},
                     {{"role", "user"}, {"content", "Hello"}}};
    const int count = prewarm(messages).at("evaluated_tokens");
    require(count > 0, "expected a nonempty rendered prefix");
    for (auto & message : messages) {
        message["content"] = json::array({{{"type", "input_text"}, {"text", message.at("content")}}});
    }
    const json repeated = prewarm(messages);
    require(repeated.at("cached_tokens") == count && repeated.at("evaluated_tokens") == 0,
            "string and input_text recipes must select identical tokens");
    messages.back()["content"].push_back({{"type", "input_image"}, {"image_url", "invalid"}});
    try {
        prewarm(messages);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("a mixed text and image recipe must be rejected");
}

static void test_invoked_prewarm(common_params params, const fs::path & work) {
    const auto alora = work / "prewarm-alora.gguf";
    constexpr llama_token invocation = 3 + 'z';
    write_adapter(alora, 4.0f, invocation);
    params.lora_adapters.push_back({alora.string(), 0.0f, "", "", nullptr});
    params.cache_disk.clear();
    llama_tokens prefix(prefix_tokens, base_token);
    prefix[12] = invocation;
    server_run run(params);
    require_completion(first_token(run.server, prefix, {}, -1, 0, 0), 0, base_token, "base completion failed");
    require_prewarm(run.server, prefix, 11, 1.0f);
    prefix.push_back(base_token);
    require_completion(first_token(run.server, prefix, 1.0f, -1), 11, adapted_token,
            "aLoRA completion must observe the active adapter after prewarm");
}

static bool wait_for_prompt_file(const fs::path & cache, std::chrono::milliseconds timeout = 5000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (has_prompt_file(cache)) {
            return true;
        }
        std::this_thread::sleep_for(5ms);
    }
    return has_prompt_file(cache);
}

static void save_completed_prefix(const common_params & params, std::optional<float> scale = {}) {
    const fs::path cache = params.cache_disk;
    require(fs::create_directory(cache), "could not create prompt-cache directory");
    server_run original(params);
    first_token(original.server, llama_tokens(prefix_tokens, base_token), scale, -1, 0, 0);
    // A disjoint request reuses the one idle slot and enqueues saving its completed state to disk asynchronously.
    first_token(original.server, llama_tokens(prefix_tokens, 3 + 'x'), scale, -1, 0, 0);
    require(wait_for_prompt_file(cache), "the completed prefix was not saved on slot reuse");
}

static void test_async_disk_write_ram_hit_and_eviction(common_params params, const fs::path & work) {
    const fs::path dir = work / "async-disk-cache";
    require(fs::create_directory(dir), "could not create async disk cache directory");
    params.cache_disk.clear();
    params.cache_ram_mib = 0;

    auto runtime = common_init_from_params(params);
    auto * ctx = runtime->context();
    require(ctx != nullptr, "could not create context for async disk cache test");

    const auto decode_tokens = [&](const llama_tokens & toks, int start = 0) {
        auto batch = llama_batch_init((int) toks.size() - start, 0, 1);
        for (size_t i = start; i < toks.size(); ++i) {
            common_batch_add(batch, toks[i], (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        const int res = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(res == 0, "could not decode tokens for async disk cache test");
    };

    const std::string fp = "prefix-cache 1|async-test-model|build 1|adapter-cache=1";
    const llama_tokens toks_a(prefix_tokens, base_token);
    llama_tokens toks_b = toks_a;
    toks_b.insert(toks_b.end(), 16, 3 + 'm');

    {
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), fp);

        // 1) Async save while prefill-paused withholds disk flush while remaining immediately restorable from RAM.
        decode_tokens(toks_a);
        server_prompt pa;
        pa.tokens = server_tokens(toks_a, false);
        pa.adapter_key = std::string{};
        pa.n_conversation = prefix_tokens;
        cache.begin_prefill_pause();
        require(cache.save(pa, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, /*with_kept=*/false, /*async_disk=*/true),
                "async disk save must succeed");
        require(cache.has_cached(pa, COMMON_CONTEXT_SEQ_RM_TYPE_PART, ctx),
                "async disk entry must be immediately visible in has_cached");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(!has_prompt_file(dir),
                "prefill pause must defer creating .prompt file on disk");

        // Restore directly from the live RAM buffer while the disk write is paused.
        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        server_prompt restored;
        restored.adapter_key = std::string{};
        require(cache.load(restored, server_tokens(toks_b, false), 0, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART),
                "paused async disk entry must be restorable directly from RAM without disk file");
        require(restored.n_tokens() == prefix_tokens, "restored token count must match saved prefix");
        require(!has_prompt_file(dir),
                "RAM restore must not force deferred .prompt write while paused");

        cache.end_prefill_pause();
        cache.flush_pending_writes();
        require(has_prompt_file(dir), "flush_pending_writes must persist the .prompt file");
        for (const auto & s : cache.states) {
            require(s.pending_write_id == 0 && s.data.empty(),
                    "completed async disk entries must clear in-RAM state buffers");
        }
        for (const auto & e : fs::directory_iterator(dir)) {
            require(e.path().extension() != ".tmp", "no .tmp files may remain after async flush");
        }

        // 2) Superseded entry: saving longer extension defers unlinking the shorter file until rename succeeds.
        decode_tokens(toks_b, prefix_tokens);
        server_prompt pb;
        pb.tokens = server_tokens(toks_b, false);
        pb.adapter_key = std::string{};
        pb.n_conversation = prefix_tokens;
        require(cache.save(pb, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, /*with_kept=*/false, /*async_disk=*/true),
                "async superseded save must succeed");
        cache.flush_pending_writes();
        size_t prompt_files = 0;
        for (const auto & e : fs::directory_iterator(dir)) {
            if (e.path().extension() == ".prompt") {
                ++prompt_files;
            }
            require(e.path().extension() != ".tmp", "no .tmp files may remain after superseded flush");
        }
        require(prompt_files == 1 && cache.states.size() == 1 && cache.states.front().n_tokens() == (int) toks_b.size(),
                "superseded .prompt file must be unlinked once the replacement finishes writing");

        // 3) Evicting an in-flight async entry via update() marks it abandoned and leaves no stray .prompt or .tmp file.
        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        const llama_tokens toks_c(prefix_tokens, 3 + 'z');
        decode_tokens(toks_c);
        server_prompt pc;
        pc.tokens = server_tokens(toks_c, false);
        pc.adapter_key = std::string{};
        require(cache.save(pc, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, /*with_kept=*/false, /*async_disk=*/true),
                "third async save must succeed");
        llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
        const llama_tokens toks_d = toks_b;
        decode_tokens(toks_d);
        server_prompt pd;
        pd.tokens = server_tokens(toks_d, false);
        pd.adapter_key = std::string{};
        pd.n_conversation = prefix_tokens;
        cache.limit_size = 1;
        cache.update(); // evicts pb, leaving pc
        // Re-save pd (now newest) and evict pc immediately while pc's async write may still be in flight.
        require(cache.save(pd, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, /*with_kept=*/false, /*async_disk=*/true),
                "replacement async save must succeed");
        cache.update(); // evicts pc, leaving only pd
        cache.flush_pending_writes();
        prompt_files = 0;
        for (const auto & e : fs::directory_iterator(dir)) {
            if (e.path().extension() == ".prompt") {
                ++prompt_files;
            }
            require(e.path().extension() != ".tmp", "no .tmp files may remain after abandoned async write");
        }
        require(prompt_files == 1 && cache.states.size() == 1 && cache.states.front().n_tokens() == (int) toks_b.size(),
                "evicted async write must leave only the surviving entry on disk");
    }

    // 4) Reloading the directory after restart sees the persisted extension cleanly.
    {
        server_prompt_cache reloaded(4, 0);
        reloaded.use_dir(dir.string(), fp);
        require(reloaded.states.size() == 1 && reloaded.states.front().n_tokens() == (int) toks_b.size(),
                "reloaded cache must find the async-persisted prompt");
    }

    // 5) Idle RAM-staging (disk mode) and idle RAM-cache pre-save (RAM mode) end-to-end via server_run.
    {
        common_params ram_p = params;
        ram_p.cache_disk.clear();
        ram_p.cache_ram_mib = 4;
        server_run run(ram_p);
        const llama_tokens p1 = llama_tokens(prefix_tokens, base_token);
        const llama_tokens p2 = llama_tokens(prefix_tokens, 3 + 'x');
        require_completion(first_token(run.server, p1, {}, -1, 0, 0), 0, base_token, "RAM mode cold p1 failed");
        std::this_thread::sleep_for(30ms); // let on_idle() pre-save p1 into RAM cache
        require_completion(first_token(run.server, p2, {}, -1, 0, 0), 0, base_token, "RAM mode cold p2 failed");
        std::this_thread::sleep_for(30ms); // let on_idle() pre-save p2 into RAM cache
        // Returning to p1 must hit the idle-saved RAM cache entry!
        require_completion(first_token(run.server, make_prompt(3 + 'y'), {}, -1, 0, 0), prefix_tokens, base_token,
                           "RAM mode idle pre-save must serve subsequent p1 hit");
    }
    {
        const fs::path idle_disk = work / "idle-stage-disk";
        require(fs::create_directory(idle_disk), "could not create idle staging disk dir");
        common_params disk_p = params;
        disk_p.cache_disk = idle_disk.string();
        server_run run(disk_p);
        const llama_tokens p1 = llama_tokens(prefix_tokens, base_token);
        const llama_tokens p2 = llama_tokens(prefix_tokens, 3 + 'x');
        require_completion(first_token(run.server, p1, {}, -1, 0, 0), 0, base_token, "disk mode cold p1 failed");
        std::this_thread::sleep_for(30ms); // let on_idle() RAM-stage p1 (must NOT write to disk!)
        require(!has_prompt_file(idle_disk), "idle RAM-staging in disk mode must not write .prompt before displacement");
        // Displacing p1 with p2 uses the staged RAM buffer and enqueues async disk write.
        require_completion(first_token(run.server, p2, {}, -1, 0, 0), 0, base_token, "disk mode cold p2 failed");
        // Immediately returning to p1 hits either RAM or disk cleanly.
        require_completion(first_token(run.server, make_prompt(3 + 'y'), {}, -1, 0, 0), prefix_tokens, base_token,
                           "disk mode staged displacement must restore p1 cleanly");
        require(wait_for_prompt_file(idle_disk), "disk mode staged displacement must persist .prompt asynchronously");
    }
}

static void test_cold_state_format(common_params params) {
    params.prefix_cache = params.cache_disk;
    params.cache_disk.clear();
    params.cache_ram_mib = 4;
    const server_tokens tokens(make_prompt(3 + 'y'), false);
    for (const auto key_type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        params.cache_type_k = key_type;
        server_run run(params);
        llama_context * ctx = run.server.get_llama_context();
        char desc[256];
        llama_model_desc(llama_get_model(ctx), desc, sizeof(desc));
        server_prompt_cache index(0, 0);
        index.use_prefix_dir(params.prefix_cache,
                             "prefix-cache 1|" + server_model_files_identity({ params.model.path }) + "|" + desc);
        const int64_t expected = key_type == GGML_TYPE_F16 ? prefix_tokens : 0;
        require(!index.states.empty(), "the saved native state must be present for both cache types");
        for (bool prewarm : {false, true}) {
            require(server_prompt_cache_testing::best_compatible(
                        index, tokens, COMMON_CONTEXT_SEQ_RM_TYPE_PART, ctx, nullptr, prewarm) == expected,
                    "cold selection must exclude incompatible serialized K types");
            require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) < 0,
                    "format checks must leave the cold slot empty");
        }
        require_completion(first_token(run.server), expected, base_token,
                           "generation must agree with cold format validation");
    }
}

static void test_damaged_checkpoint_fallback(common_params params, const fs::path & work) {
    params.cache_disk.clear();
    params.cache_ram_mib = 4;
    auto runtime = common_init_from_params(params);
    auto * ctx = runtime->context();
    require(ctx != nullptr, "could not create checkpoint fallback fixture");
    const auto decode_range = [&](int start, int count, llama_token tok) {
        auto batch = llama_batch_init(count, 0, 1);
        for (int i = 0; i < count; ++i) {
            common_batch_add(batch, tok, start + i, { 0 }, i + 1 == count);
        }
        const int res = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(res == 0, "could not decode checkpoint fallback tokens");
    };
    const auto capture_checkpoint = [&](int n_tok) {
        server_prompt_checkpoint cp = {};
        cp.pos_min  = 0;
        cp.pos_max  = n_tok - 1;
        cp.n_tokens = n_tok;
        const size_t sz = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cp.data.resize(sz);
        require(sz > 0 && llama_state_seq_get_data_ext(ctx, cp.data.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == sz,
                "could not capture partial checkpoint");
        return cp;
    };

    server_prompt saved;
    saved.tokens = server_tokens(llama_tokens(96, base_token), false);
    decode_range(0, 32, base_token);
    saved.checkpoints.push_back(capture_checkpoint(32));
    decode_range(32, 32, base_token);
    saved.checkpoints.push_back(capture_checkpoint(64));
    decode_range(64, 32, base_token);

    const auto dir = work / "damaged-checkpoint";
    require(fs::create_directory(dir), "could not create damaged-checkpoint cache dir");
    size_t cp64_offset = 0;
    std::string saved_file;
    {
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), "damaged-checkpoint-test");
        cache.save(saved, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
        require(cache.states.size() == 1 && cache.states.front().checkpoints.size() == 2,
                "expected one cached prompt with two disk checkpoints");
        saved_file = cache.states.front().file;
        for (const auto & cp : cache.states.front().checkpoints) {
            if (cp.n_tokens == 64) {
                cp64_offset = cp.file_offset;
            }
        }
        require(cp64_offset > 0, "expected a disk offset for the 64-token checkpoint");
    }

    // Corrupt only the 64-token checkpoint header while keeping the file size, 32-token checkpoint, and full state intact.
    {
        std::fstream file(saved_file, std::ios::binary | std::ios::in | std::ios::out);
        const uint32_t bad_stream_count = 0xffffffffu;
        file.seekp(static_cast<std::streamoff>(cp64_offset));
        file.write(reinterpret_cast<const char *>(&bad_stream_count), sizeof(bad_stream_count));
        require(bool(file), "could not corrupt the 64-token checkpoint header");
    }

    server_prompt_cache reloaded(4, 0);
    reloaded.use_dir(dir.string(), "damaged-checkpoint-test");
    require(reloaded.states.size() == 1, "reloaded cache must index the saved prompt");

    llama_tokens query_tokens(80, base_token);
    query_tokens.push_back(adapted_token);
    const server_tokens query(query_tokens, false);
    int64_t chosen_cp = 0;
    require(server_prompt_cache_testing::best_compatible(
                reloaded, query, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, ctx, &chosen_cp) == 32 && chosen_cp == 32,
            "a damaged later checkpoint must fall back to an earlier compatible checkpoint");

    llama_memory_clear(llama_get_memory(ctx), true);
    server_prompt slot;
    require(reloaded.load(slot, query, 0, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) &&
            slot.n_tokens() == 32 && llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == 31,
            "restoring with a damaged later checkpoint must restore the earlier compatible checkpoint");
}

static void test_import_replacement(common_params params, const fs::path & work) {
    fs::path source;
    for (const auto & item : fs::directory_iterator(params.cache_disk)) {
        require(item.path().extension() != ".prompt" || source.empty(), "expected one saved prefix file");
        source = item.path().extension() == ".prompt" ? item.path() : source;
    }
    require(!source.empty(), "expected the saved prefix file");
    const auto dir = work / "imported-prefixes";
    require(fs::create_directory(dir), "could not create the prefix import directory");
    const auto imported = dir / "prefix.prompt";
    const auto replacement = work / "replacement.prompt";
    fs::copy_file(source, imported);
    const auto directory_time = fs::last_write_time(dir);

    params.prefix_cache = dir.string();
    params.cache_disk.clear();
    params.cache_ram_mib = 4;
    server_run original(params);
    const auto request = [&] {
        // Leave the shared prefix unspecified so a cold request does not save
        // another copy of it in the server's own cache.
        return first_token(original.server, make_prompt(3 + 'y'), {}, -1, 0, 0);
    };

    fs::copy_file(source, replacement);
    {
        // Keep the offsets and real KV payload intact, but replace the proven
        // base-model marker with an unrecognized value of the same length.
        std::fstream file(replacement, std::ios::binary | std::ios::in | std::ios::out);
        uint32_t fingerprint_size = 0;
        file.seekg(2 * sizeof(uint32_t));
        file.read(reinterpret_cast<char *>(&fingerprint_size), sizeof(fingerprint_size));
        require(bool(file) && fingerprint_size > 0, "could not read the prefix fingerprint length");
        file.seekp(3 * sizeof(uint32_t) + fingerprint_size - 1);
        file.put('0');
        file.close();
        require(bool(file), "could not write the invalid prefix marker");
    }
    fs::rename(replacement, imported);
    fs::last_write_time(dir, directory_time);
    require_completion(request(), 0, base_token, "a replacement must not inherit the earlier file's validation");

    auto reader = original.server.get_response_reader();
    server_task erase(SERVER_TASK_TYPE_SLOT_ERASE);
    erase.id = reader.get_new_id();
    erase.slot_action.id_slot = 0;
    reader.post_task(std::move(erase));
    const auto receipt = receive(reader);
    require(dynamic_cast<const server_task_result_slot_erase *>(receipt.get()), "could not erase the live slot");

    fs::copy_file(source, replacement);
    fs::rename(replacement, imported);
    fs::last_write_time(dir, directory_time + 2s);
    require_completion(request(), prefix_tokens, base_token, "the live server must load a valid same-path replacement");
}

static void slot_file(server_context & server, const fs::path & path, bool save) {
    auto reader = server.get_response_reader();
    server_task request(save ? SERVER_TASK_TYPE_SLOT_SAVE : SERVER_TASK_TYPE_SLOT_RESTORE);
    request.id = reader.get_new_id();
    request.slot_action = {0, path.filename().string(), path.string()};
    reader.post_task(std::move(request));
    const auto result = receive(reader);
    const auto * receipt = dynamic_cast<const server_task_result_slot_save_load *>(result.get());
    require(receipt && receipt->is_save == save && receipt->n_tokens == prompt_tokens && receipt->n_bytes > 0,
            "explicit slot operation did not contain the entire prompt");
}

static void test_explicit_slots(common_params params, const fs::path & work) {
    params.cache_disk.clear();
    params.cache_ram_mib = 4;
    params.slot_save_path = work.string();
    const auto base_path    = work / "base.slot";
    const auto adapted_path = work / "adapted.slot";
    const auto legacy_path  = work / "legacy.slot";

    auto with_base_only = params;
    with_base_only.lora_adapters.clear();
    {
        server_run original(with_base_only);
        require_completion(first_token(original.server), 0, base_token, "cold base request failed");
        slot_file(original.server, base_path, true);
    }
    {
        auto writer_params = params;
        writer_params.cache_ram_mib = 0;
        server_run original(writer_params);
        require_completion(first_token(original.server, 1.0f), 0, adapted_token, "cold adapted request failed");
        slot_file(original.server, adapted_path, true);
        original.stop();

        // The old explicit save contains native state and tokens with no adapter identity.
        const auto input = make_prompt(3 + 'y');
        require(llama_state_seq_save_file(original.server.get_llama_context(), legacy_path.string().c_str(), 0,
                    input.data(), input.size()) > 0, "could not write legacy slot fixture");
    }

    const auto alora = work / "alora.gguf";
    constexpr llama_token invocation = 3 + 'z';
    write_adapter(alora, 4.0f, invocation);
    auto with_alora = params;
    with_alora.lora_adapters.push_back({alora.string(), 0.0f, "", "", nullptr});
    const auto prompt = make_prompt(3 + 'y');
    auto invoked_prompt = prompt;
    invoked_prompt[prefix_tokens] = invocation;
    auto later_invocation = invoked_prompt;
    later_invocation[prompt_tokens - 4] = invocation;
    for (const int id_slot : {-1, 0}) {
        {
            server_run restarted(with_base_only);
            slot_file(restarted.server, base_path, false);
            require_completion(first_token(restarted.server, {}, id_slot), prompt_tokens - 1, base_token,
                    "a compatible base slot must retain its prefix when selected automatically or explicitly");
        }
        {
            server_run restarted(params);
            slot_file(restarted.server, adapted_path, false);
            require_completion(first_token(restarted.server, 1.0f, id_slot), prompt_tokens - 1, adapted_token,
                    "a slot saved with matching adapter weights and scale must reuse its prompt");
        }
        {
            server_run restarted(params);
            slot_file(restarted.server, adapted_path, false);
            require_completion(first_token(restarted.server, {}, id_slot), 0, base_token,
                    "a base request must recompute an adapted slot when selected automatically or explicitly");
        }
        {
            server_run restarted(with_alora);
            slot_file(restarted.server, adapted_path, false);
            require_completion(first_token(restarted.server, prompt, 1.0f, id_slot, 1), 0, base_token,
                    "a request without the aLoRA invocation must recompute the restored ordinary LoRA state");
            require_completion(first_token(restarted.server, invoked_prompt, 1.0f, id_slot, 1), prefix_tokens - 1, adapted_token,
                    "an invoked aLoRA must reuse the prefix computed without an adapter");
            // The last invocation moves near the end while leaving the raw prompt prefix almost intact.
            require_completion(first_token(restarted.server, later_invocation, 1.0f, id_slot, 1, prefix_tokens, 32),
                    prefix_tokens - 1, base_token, "moving the invocation must discard cached tokens after the old boundary");
        }
    }

    // An old adapted file remains unsafe even when the new server loads no adapter.
    server_run restarted(with_base_only);
    {
        auto reader = restarted.server.get_response_reader();
        server_task request(SERVER_TASK_TYPE_SLOT_RESTORE);
        request.id = reader.get_new_id();
        request.slot_action = {0, legacy_path.filename().string(), legacy_path.string()};
        reader.post_task(std::move(request));
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        const auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
        require(result && result->is_error(), "legacy slot state without adapter provenance must be rejected");
    }
    require_completion(first_token(restarted.server, {}, 0), 0, base_token,
            "a rejected legacy restore must not populate the pinned slot");
}

static void test_live_slot_text_reuse(common_params params) {
    params.cache_disk.clear();
    params.cache_ram_mib = 0;
    params.slot_save_path.clear();

    // Use the same rendered prompt with two different token boundaries. The last
    // token is evaluated again for sampling after the 384 matching cached tokens.
    const auto split = make_prompt(3 + 'y', prompt_tokens + 1);
    auto merged = split;
    merged[prefix_tokens] = merged_token;
    merged.erase(merged.begin() + prefix_tokens + 1);
    for (const int id_slot : {-1, 0}) {
        server_run server(params);
        const auto * ctx = server.server.get_llama_context();
        require(common_detokenize(ctx, split, false) == common_detokenize(ctx, merged, false),
                "the two tokenizations must render the same prompt");
        require_completion(first_token(server.server, split, 1.0f, id_slot), 0, adapted_token, "cold adapted request failed");
        require_completion(first_token(server.server, merged, 1.0f, id_slot), prompt_tokens, adapted_token,
                "a matching live LoRA slot must reuse text when shared caching is disabled");
    }
}

static void test_full_shared_cache_retry(common_params params, const fs::path & work) {
    constexpr int capacity = 256, hot = 16, shared = 8, imported = 32;
    params.n_ctx = params.n_batch = params.n_ubatch = capacity;
    params.n_parallel = 3;
    params.kv_unified = true;
    auto runtime = common_init_from_params(params);
    auto * ctx = runtime->context();
    require(ctx && llama_n_ctx(ctx) == capacity, "expected a bounded, shared KV cache");
    auto memory = llama_get_memory(ctx);
    const auto decode = [&](llama_seq_id seq, int pos, int count, llama_token id) {
        auto batch = llama_batch_init(count, 0, 1);
        for (int i = 0; i < count; ++i) {
            common_batch_add(batch, id, pos + i, {seq}, i + 1 == count);
        }
        const int result = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(result == 0, "could not decode the KV capacity fixture");
    };
    const auto state = [&](llama_seq_id seq) {
        std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx, seq));
        require(!bytes.empty() && llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), seq) == bytes.size(),
                "could not read the native hot state");
        return bytes;
    };

    // Write a normal writable .prompt from a live sequence.
    server_prompt_cache cache(4, 0);
    const auto dir = work / "full-shared-kv";
    require(fs::create_directory(dir), "could not create the writable cache");
    cache.use_dir(dir.string(), "bounded-shared-KV");
    server_prompt disk;
    disk.tokens = server_tokens(llama_tokens(imported, base_token), false);
    decode(0, 0, imported, base_token);
    cache.save(disk, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    require(cache.states.size() == 1, "expected one saved disk candidate");
    const fs::path path = cache.states.front().file;
    const auto read_file = [&] {
        std::ifstream file(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    const auto file_bytes = read_file();
    require(!file_bytes.empty(), "expected a nonempty writable state file");
    auto query = disk.tokens.clone();
    query.push_back(base_token);

    llama_memory_clear(memory, true);
    decode(0, 0, hot, adapted_token);
    llama_memory_seq_cp(memory, 0, 2, 0, shared);
    decode(1, 0, capacity - hot, base_token);
    const auto hot_state = state(0), sibling_state = state(2);
    server_prompt slot;
    slot.tokens = server_tokens(llama_tokens(hot, adapted_token), false);
    const auto hot_tokens = slot.tokens.clone();
    for (bool prewarm : {false, true}) {
        require(cache.load(slot, query, 0, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, prewarm), "cache selection failed");
        require(slot.tokens.get_tokens() == hot_tokens.get_tokens() && state(0) == hot_state,
                "capacity refusal discarded the hot slot or its native KV state");
        require(state(2) == sibling_state, "capacity refusal changed the shared prefix of another sequence");
        require(cache.states.size() == 1 && read_file() == file_bytes,
                "capacity refusal discarded the writable file or its index entry");
    }

    // Give the hot sequence one row and continue it. The sibling still owns its eight shared rows.
    const int blocker = capacity - hot;
    require(llama_memory_seq_rm(memory, 1, blocker - 1, -1), "could not release one blocker row");
    decode(0, hot, 1, adapted_token);
    slot.tokens.push_back(adapted_token);
    require(llama_memory_seq_pos_min(memory, 0) == 0 && llama_memory_seq_pos_max(memory, 0) == hot,
            "could not continue the original hot prefix after refusal");

    // Free exactly enough rows when combined with this slot's exclusive rows. Reuse the same
    // in-process cache and path, without resaving or rescanning.
    const int need = imported - (hot + 1 - shared);
    require(llama_memory_seq_rm(memory, 1, blocker - 1 - need, -1), "could not release the retry rows");
    require(cache.load(slot, query, 0, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART) &&
            slot.tokens.get_tokens() == disk.tokens.get_tokens() && llama_memory_seq_pos_max(memory, 0) == imported - 1,
            "same writable file did not restore after releasing KV capacity");
    require(state(2) == sibling_state && read_file() == file_bytes, "retry replaced the shared sibling or file");
}

static void test_vision_slot_disk_cache(common_params params, const fs::path & dir) {
    params.cache_disk.clear();
    server_context server;
    require(server.load_model(params), "could not load disk-cache fixture");
    auto * ctx = server.get_llama_context();
    llama_tokens text = { base_token, base_token };
    require(llama_decode(ctx, llama_batch_get_one(text.data(), text.size())) == 0, "could not decode text prefix");

    server_prompt_cache cache(4, 0);
    cache.use_dir(dir.string(), "vision-slot-test");
    server_prompt prompt;
    prompt.tokens = server_tokens(text, true);
    cache.save(prompt, true, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    require(has_prompt_file(dir) && cache.states.size() == 1 && !cache.states.front().tokens.has_mtmd,
            "a vision slot must save its text prefix as a text-only disk entry");

    llama_memory_clear(llama_get_memory(ctx), true);
    prompt.tokens.clear();
    require(cache.load(prompt, server_tokens(text, false), 0, ctx, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART) &&
            prompt.tokens.get_text_tokens() == text && prompt.tokens.has_mtmd,
            "restoring the text prefix must preserve the slot's ability to accept media");
}

static void test_non_causal_disables_cache(common_params params, const fs::path & work) {
    const fs::path cache = work / "non-causal-cache";
    fs::create_directory(cache);
    params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    params.cache_disk = cache.string();
    params.n_ctx_checkpoints = 4;
    server_run run(params);
    require(!llama_get_causal_attn(run.server.get_llama_context()),
            "non-causal attention must be reported by llama_get_causal_attn");
    const llama_tokens p = make_prompt(3 + 'y', 64);
    const auto first = first_token(run.server, p, {}, 0, 0, 32);
    const auto second = first_token(run.server, p, {}, 0, 0, 32);
    require(first.cached == 0 && second.cached == 0,
            "non-causal attention must never reuse cached tokens across requests");
    run.stop();
    require(!has_prompt_file(cache), "non-causal attention must never write prompt cache files");
}

static void test_context_shift_and_cache_reuse_moved_rows(common_params params, const fs::path & work) {
    // 1. Context shift: moved rows must not be reused past n_keep or saved to disk.
    {
        const fs::path cache = work / "shift-cache";
        const fs::path slots = work / "shift-slots";
        fs::create_directory(cache);
        fs::create_directory(slots);
        common_params p = params;
        p.n_ctx = 256;
        p.n_batch = p.n_ubatch = 128;
        p.ctx_shift = true;
        p.cache_disk = cache.string();
        p.slot_save_path = slots.string();
        p.n_ctx_checkpoints = 4;

        server_run run(p);
        auto reader = run.server.get_response_reader();
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = reader.get_new_id();
        task.id_slot = 0;
        llama_tokens prompt(248, base_token);
        for (int i = 33; i < 248; ++i) {
            prompt[i] = 3 + 'C' + (i % 10);
        }
        task.tokens = server_tokens(prompt, false);
        task.params.n_keep = 32;
        task.params.n_predict = 16; // 248 + 16 > 256 -> triggers context shift
        task.params.stream = false;
        task.params.return_tokens = true;
        task.params.sampling.temp = 0;
        reader.post_task(std::move(task));
        const auto res = receive(reader);
        const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(res.get());
        require(done && done->truncated, "context shift must trigger on prompt + generation > n_ctx");

        // Explicit slot save of shifted state must mark rows-moved so a restore reuses 0 tokens.
        {
            auto save_reader = run.server.get_response_reader();
            server_task save_task(SERVER_TASK_TYPE_SLOT_SAVE);
            save_task.id = save_reader.get_new_id();
            save_task.slot_action.id_slot = 0;
            save_task.slot_action.filename = "shifted.bin";
            save_task.slot_action.filepath = (slots / "shifted.bin").string();
            save_reader.post_task(std::move(save_task));
            receive(save_reader);
        }

        // Next request matching the shifted slot tokens past n_keep (+1 for BOS) must reuse at most 33 tokens.
        const int n_keep_eff = 33;
        const int n_discard = (256 - n_keep_eff) / 2;
        llama_tokens after_shift(n_keep_eff, base_token);
        for (int i = n_keep_eff + n_discard; i < 248; ++i) {
            after_shift.push_back(prompt[i]);
        }
        const auto next = first_token(run.server, after_shift, {}, 0, 0, 0);
        require(next.cached <= n_keep_eff, "a follow-up after context shift must not reuse moved rows past n_keep");
        require(!has_prompt_file(cache), "a shifted state must never be saved to disk prompt cache");

        // Restore the explicit shifted slot save and verify reuse is 0.
        {
            auto restore_reader = run.server.get_response_reader();
            server_task restore_task(SERVER_TASK_TYPE_SLOT_RESTORE);
            restore_task.id = restore_reader.get_new_id();
            restore_task.slot_action.id_slot = 0;
            restore_task.slot_action.filename = "shifted.bin";
            restore_task.slot_action.filepath = (slots / "shifted.bin").string();
            restore_reader.post_task(std::move(restore_task));
            receive(restore_reader);
        }
        const auto after_restore = first_token(run.server, after_shift, {}, 0, 0, 0);
        require(after_restore.cached == 0, "restoring a shifted slot save must not reuse moved rows");
    }

    // 2. --cache-reuse chunk shift: moved tail rows must not be reused or saved to disk.
    {
        const fs::path cache = work / "reuse-shift-cache";
        fs::create_directory(cache);
        common_params p = params;
        p.cache_disk = cache.string();
        p.n_cache_reuse = 16;
        server_run run(p);

        llama_tokens p1;
        p1.insert(p1.end(), 24, base_token);
        p1.insert(p1.end(), 24, 3 + 'x');
        p1.insert(p1.end(), 24, 3 + 'z');
        first_token(run.server, p1, {}, 0, 0, 0, 16);

        llama_tokens p2;
        p2.insert(p2.end(), 24, base_token);
        p2.insert(p2.end(), 24, 3 + 'z');
        p2.push_back(3 + 'w');
        const auto shifted = first_token(run.server, p2, {}, 0, 0, 0, 16);
        require(shifted.cached == 48, "--cache-reuse should shift and reuse the matching tail chunk");

        // A third prompt matching p2 up through its shifted tail must reuse at most the unmoved prefix (24).
        llama_tokens p3 = p2;
        p3.push_back(3 + 'v');
        const auto after = first_token(run.server, p3, {}, 0, 0, 0, 0);
        require(after.cached <= 24, "rows shifted by --cache-reuse must not be reused by later prompts");
        require(!has_prompt_file(cache), "a state with chunks moved by --cache-reuse must not be saved to disk");
    }
}

static void test_swa_full_restores_compact_swa_cache(const fs::path & work) {
    const fs::path swa_model = work / "gemma2-swa.gguf";
    const fs::path swa_cache = work / "gemma2-swa-cache";
    write_model(swa_model, false, true);
    fs::create_directory(swa_cache);

    common_params compact;
    compact.model.path = swa_model.string();
    compact.n_ctx = 512;
    compact.n_batch = compact.n_ubatch = 64;
    compact.n_parallel = 1;
    compact.n_gpu_layers = 0;
    compact.devices = { nullptr };
    compact.cpuparams.n_threads = compact.cpuparams_batch.n_threads = 1;
    compact.n_ctx_checkpoints = 4;
    compact.swa_full = false;
    compact.cache_disk = swa_cache.string();
    compact.cache_disk_mib = 4;
    compact.warmup = false;
    compact.fit_params = false;

    // 320 tokens with sliding_window=16 (> 256-cell SWA buffer) -> compact writer evicts early SWA rows (pos_min > 40).
    llama_tokens long_prompt(320, base_token);
    long_prompt[10] = merged_token;
    {
        server_run writer(compact);
        const llama_model * m = llama_get_model(writer.server.get_llama_context());
        require(llama_model_n_swa(m) == 16, "gemma2 fixture must report n_swa=16");
        require(llama_model_swa_covers(m, 0, 20), "pos_min=0 must cover any next position");
        require(llama_model_swa_covers(m, 80, 96), "pos_min=80 must cover next=96 for n_swa=16");
        require(llama_model_swa_covers(m, 80, 95), "pos_min=80 must cover next=95 for n_swa=16 (95-79=16 is masked)");
        require(!llama_model_swa_covers(m, 80, 94), "pos_min=80 must not cover next=94 for n_swa=16 (94-79=15 is visible)");
        require(!llama_model_swa_covers(m, -1, 10), "negative first must not cover");
        first_token(writer.server, long_prompt, {}, -1, 0, 0);
        // Trigger save to disk on slot switch.
        first_token(writer.server, llama_tokens(32, 3 + 'q'), {}, -1, 0, 0);
    }
    require(has_prompt_file(swa_cache), "compact SWA writer must save its prompt to disk");

    // Cold baseline on --swa-full for a 40-token prefix (truncates into evicted sliding rows).
    common_params full = compact;
    full.swa_full = true;
    full.cache_disk.clear();
    full.cache_ram_mib = 0;
    llama_tokens short_prefix(long_prompt.begin(), long_prompt.begin() + 40);
    short_prefix.push_back(3 + 'y');
    completion cold_short {};
    completion cold_exact {};
    {
        server_run cold(full);
        cold_short = first_token(cold.server, short_prefix, {}, -1, 0, 0);
        cold_exact = first_token(cold.server, long_prompt, {}, -1, 0, 0);
    }

    // --swa-full reader importing the compact cache as read-only prefix cache.
    full.cache_ram_mib = 4;
    full.prefix_cache = swa_cache.string();
    {
        server_run reader(full);
        const auto got_short = first_token(reader.server, short_prefix, {}, -1, 0, 0);
        require(got_short.cached < 40 && got_short.token == cold_short.token,
                "swa-full must not reuse uncovered compact sliding-window rows for a truncated prefix");
    }
    {
        server_run reader(full);
        const auto got_exact = first_token(reader.server, long_prompt, {}, -1, 0, 0);
        require(got_exact.cached == 319 && got_exact.token == cold_exact.token,
                "swa-full must still reuse a compact cache when retained rows cover the replay position");
    }
}

static void test_settings_binding_and_writable_replacement(common_params params, const fs::path & work) {
    // 1. Runtime RoPE setting must isolate cached prefixes.
    const fs::path rope_cache = work / "rope-cache";
    common_params rope_params = params;
    rope_params.rope_freq_base = 20000.0f;
    rope_params.cache_disk = rope_cache.string();
    save_completed_prefix(rope_params);

    require_completion(first_token(rope_params), prefix_tokens, base_token,
            "matching non-default rope_freq_base must restore its cached prefix");

    common_params default_from_rope = params;
    default_from_rope.cache_disk.clear();
    default_from_rope.cache_ram_mib = 4;
    default_from_rope.prefix_cache = rope_cache.string();
    require_completion(first_token(default_from_rope), 0, base_token,
            "default settings must not reuse a prefix saved with non-default rope_freq_base");

    // 2. LongRoPE short vs long factor selection must isolate cached prefixes.
    const fs::path lr_model = work / "longrope.gguf";
    const fs::path lr_cache = work / "longrope-cache";
    write_model(lr_model, true, false);
    common_params lr_short = params;
    lr_short.model.path = lr_model.string();
    lr_short.n_ctx = 128; // <= 256 -> short factors
    lr_short.n_batch = lr_short.n_ubatch = 64;
    lr_short.cache_disk.clear();
    {
        server_context check;
        require(check.load_model(lr_short), "could not load LongRoPE short-factor model");
        require(llama_rope_factors_long(check.get_llama_context()) == 0,
                "LongRoPE context <= orig_ctx must report short factors (0)");
    }
    lr_short.cache_disk = lr_cache.string();
    save_completed_prefix(lr_short);

    common_params lr_long = lr_short;
    lr_long.n_ctx = 512; // > 256 -> long factors
    lr_long.cache_disk.clear();
    lr_long.cache_ram_mib = 4;
    lr_long.prefix_cache = lr_cache.string();
    {
        server_run run(lr_long);
        require(llama_rope_factors_long(run.server.get_llama_context()) == 1,
                "LongRoPE context > orig_ctx must report long factors (1)");
        const auto res = first_token(run.server);
        require(res.cached == 0, "LongRoPE long-factor context must not reuse short-factor prefix cache");
    }

    // 3. Writable disk cache file replaced externally with mismatched fingerprint must be rejected cleanly on take().
    const fs::path repl_dir = work / "writable-repl-cache";
    common_params repl = params;
    repl.cache_disk = repl_dir.string();
    save_completed_prefix(repl);
    fs::path prompt_file;
    for (const auto & item : fs::directory_iterator(repl_dir)) {
        if (item.path().extension() == ".prompt") {
            prompt_file = item.path();
            break;
        }
    }
    require(!prompt_file.empty(), "expected a saved writable prompt file");
    {
        server_run run(repl);
        // Overwrite the indexed writable file with a corrupt/foreign header after server startup.
        std::ofstream out(prompt_file, std::ios::binary | std::ios::trunc);
        out << "NOT_A_VALID_PROMPT_FILE";
        out.close();
        const auto res = first_token(run.server);
        require(res.cached == 0 && res.token == base_token,
                "a writable disk cache file replaced externally must be treated as a cache miss");
    }
}

// Rewrites the |<build>| segment inside a portable writable .prompt file to simulate an earlier engine build.
static void rewrite_prompt_build(const fs::path & path, const std::string & new_build) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "could not open prompt file for build rewrite");
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    require(raw.size() >= 3 * sizeof(uint32_t), "prompt file too small for header");
    uint32_t n_fp = 0;
    std::memcpy(&n_fp, raw.data() + 2 * sizeof(uint32_t), sizeof(n_fp));
    require(raw.size() >= 3 * sizeof(uint32_t) + n_fp, "prompt file truncated in fingerprint");
    const std::string old_fp(reinterpret_cast<const char *>(raw.data() + 3 * sizeof(uint32_t)), n_fp);
    constexpr char prov[] = "|adapter-cache=1";
    const size_t prov_pos = old_fp.rfind(prov);
    require(prov_pos != std::string::npos && prov_pos > 0, "expected portable adapter-aware fingerprint");
    const size_t build_sep = old_fp.rfind('|', prov_pos - 1);
    require(build_sep != std::string::npos, "expected build separator in fingerprint");
    const std::string new_fp = old_fp.substr(0, build_sep + 1) + new_build + old_fp.substr(prov_pos);
    const uint32_t new_n_fp = static_cast<uint32_t>(new_fp.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(raw.data()), 2 * sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&new_n_fp), sizeof(new_n_fp));
    out.write(new_fp.data(), new_fp.size());
    out.write(reinterpret_cast<const char *>(raw.data() + 3 * sizeof(uint32_t) + n_fp),
              raw.size() - (3 * sizeof(uint32_t) + n_fp));
    out.close();
    require(bool(out), "failed to write build-rewritten prompt file");
}

static void test_cross_build_writable_restart(common_params params, const fs::path & work) {
    const fs::path cross_dir = work / "cross-build-cache";
    params.cache_disk = cross_dir.string();
    save_completed_prefix(params);

    fs::path prompt_file;
    for (const auto & item : fs::directory_iterator(cross_dir)) {
        if (item.path().extension() == ".prompt") {
            prompt_file = item.path();
            break;
        }
    }
    require(!prompt_file.empty(), "expected a saved prompt file for cross-build restart test");
    rewrite_prompt_build(prompt_file, "261204.481-00000000");

    // 1. Compatible state from another build must restore cleanly without recomputing the prefix.
    require_completion(first_token(params), prefix_tokens, base_token,
            "writable disk cache must reuse a compatible state saved by another engine build");

    // 2. An incompatible KV layout from another build (e.g. Q8_0 vs F16) must fall back cleanly AND
    //    allow the server to save a fresh compatible state without being blocked by the incompatible entry.
    common_params q8_params = params;
    q8_params.cache_type_k = GGML_TYPE_Q8_0;
    {
        server_run run(q8_params);
        const auto cold = first_token(run.server);
        require(cold.cached == 0, "incompatible KV type from another build must not be restored");
    }
    // The cold run saved a compatible Q8_0 state (at shared prefix), so the next restart must hit.
    {
        server_run run(q8_params);
        const auto warm = first_token(run.server);
        require(warm.cached == prefix_tokens,
                "saving a fresh compatible state must not be blocked by an earlier incompatible build entry");
    }
}

static void test_restart(const fs::path & work) {
    const fs::path model = work / "model.gguf";
    const fs::path cache = work / "cache";
    write_model(model);
    common_params params;
    params.model.path = model.string();
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 128;
    params.n_parallel = 1;
    params.n_gpu_layers = 0;
    params.devices = { nullptr };
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
    params.n_ctx_checkpoints = 0;
    params.cache_disk = cache.string();
    params.cache_disk_mib = 4;
    params.warmup = false;
    params.fit_params = false;

    test_prewarm(params, work / "prewarm-live-only", true);
    test_invoked_prewarm(params, work);
    test_recipe_prewarm(params);
    test_prewarm(params, work / "prewarm", false);
    test_vision_slot_disk_cache(params, work / "vision-cache");
    test_full_shared_cache_retry(params, work);
    test_damaged_checkpoint_fallback(params, work);
    test_non_causal_disables_cache(params, work);
    test_context_shift_and_cache_reuse_moved_rows(params, work);
    test_swa_full_restores_compact_swa_cache(work);
    test_settings_binding_and_writable_replacement(params, work);
    test_cross_build_writable_restart(params, work);
    test_async_disk_write_ram_hit_and_eviction(params, work);
    save_completed_prefix(params);
    require_completion(first_token(params), prefix_tokens, base_token,
            "restart did not restore the exact shared prefix for a different suffix");
    test_cold_state_format(params);
    test_import_replacement(params, work);

    const fs::path adapter = work / "adapter.gguf";
    write_adapter(adapter, 4.0f);
    params.lora_adapters.push_back({adapter.string(), 0.0f, "", "", nullptr});
    test_explicit_slots(params, work);
    test_live_slot_text_reuse(params);
    params.cache_disk.clear();
    const auto cold_base = first_token(params);
    const auto cold_adapted = first_token(params, 1.0f);
    const auto cold_low_scale = first_token(params, 0.03125f);
    require(cold_base.token == base_token && cold_adapted.token == adapted_token && cold_low_scale.token == base_token,
            "the fixture must distinguish the adapter and its scale in the first output token");

    params.cache_disk = cache.string();
    require_completion(first_token(params), prefix_tokens, cold_base.token,
            "loading a disabled adapter must keep base-model reuse");

    const fs::path adapted_cache = work / "adapted-cache";
    params.cache_disk = adapted_cache.string();
    save_completed_prefix(params, 1.0f);

    require_completion(first_token(params), 0, cold_base.token,
            "a default-scale request must match a cold base run after an adapted prefix was saved");
    require_completion(first_token(params, 0.03125f), 0, cold_low_scale.token,
            "a different nonzero scale must match a cold run");
    require_completion(first_token(params, 1.0f), prefix_tokens, cold_adapted.token,
            "matching adapters and scales must restore the full prefix and match a cold run");

    // Keep the path, metadata, size, and timestamp while replacing the adapter weights.
    const auto original_mtime = fs::last_write_time(adapter);
    write_adapter(adapter, 0.125f);
    fs::last_write_time(adapter, original_mtime);
    params.cache_disk.clear();
    const auto cold_replacement = first_token(params, 1.0f);
    require(cold_replacement.token == base_token, "the replacement adapter must produce a different token");
    params.cache_disk = adapted_cache.string();
    require_completion(first_token(params, 1.0f), 0, cold_replacement.token,
            "different adapter weights with the same scale must match a cold run");
}

int main() {
    const auto work = fs::temp_directory_path() / ("chelaserver-prefix-restart-" + std::to_string(std::random_device{}()));
    try {
        require(fs::create_directory(work), "could not create prompt-cache test directory");
        struct cleanup {
            const fs::path & path;
            ~cleanup() { std::error_code error; fs::remove_all(path, error); }
        } remove_fixture{work};
        ggml_backend_load_all();
        llama_backend_init();
        test_restart(work);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
