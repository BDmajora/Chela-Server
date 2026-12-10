#include "server-task.h"
#include "server-prompt-cache-fixture.h"

#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <list>
#include <optional>
#include <tuple>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static server_prompt make_prompt(std::initializer_list<llama_token> tokens) {
    server_prompt prompt;
    prompt.tokens = server_tokens(llama_tokens(tokens), false);
    return prompt;
}

static void add_checkpoint(server_prompt & prompt, int64_t n_tokens) {
    server_prompt_checkpoint checkpoint = {};
    checkpoint.pos_min  = 0;
    checkpoint.pos_max  = n_tokens;
    checkpoint.n_tokens = n_tokens;
    checkpoint.data     = { 1, 2, 3, 4 };
    prompt.checkpoints.push_back(std::move(checkpoint));
}

static void add_checkpoint_with_bounds(server_prompt & prompt, llama_pos pos_max, int64_t n_tokens, uint8_t marker) {
    server_prompt_checkpoint checkpoint = {};
    checkpoint.pos_min  = 0;
    checkpoint.pos_max  = pos_max;
    checkpoint.n_tokens = n_tokens;
    checkpoint.data     = { marker };
    prompt.checkpoints.push_back(std::move(checkpoint));
}

static void test_find_checkpoint_before_tail_truncation_pos() {
    server_prompt prompt = make_prompt({ 1, 2, 3, 4, 5, 6, 7, 8 });

    add_checkpoint_with_bounds(prompt, 3, 4, 4);
    add_checkpoint_with_bounds(prompt, 5, 6, 6);
    add_checkpoint_with_bounds(prompt, 7, 12, 12); // invalid: more tokens than prompt

    const server_prompt_checkpoint * latest = server_prompt_find_checkpoint_before_pos(prompt, 7);
    require(latest != nullptr, "expected a checkpoint before tail truncation position");
    require(latest->n_tokens == 6, "expected latest compatible checkpoint before p0");
    require(latest->data == server_state_bytes{ 6 }, "expected latest compatible checkpoint data");

    const server_prompt_checkpoint * earlier = server_prompt_find_checkpoint_before_pos(prompt, 5);
    require(earlier != nullptr, "expected an earlier checkpoint before p0");
    require(earlier->n_tokens == 4, "expected checkpoint with pos_max strictly before p0");

    require(server_prompt_find_checkpoint_before_pos(prompt, 3) == nullptr,
            "checkpoint at pos_max >= p0 must not be used for tail truncation restore");
}

static void test_oaicompat_chat_streams_reasoning_delta() {
    common_chat_parser_params parser_params;
    parser_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    parser_params.generation_prompt = "<think>";

    task_result_state state(parser_params);

    server_task_result_cmpl_partial partial = {};
    partial.content = "I am thinking";
    partial.n_decoded = 1;
    partial.res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
    partial.oaicompat_model = "test-model";
    partial.oaicompat_cmpl_id = "chatcmpl-test";
    partial.update(state);

    json chunks = partial.to_json_oaicompat_chat();
    bool found_reasoning = false;
    for (const auto & chunk : chunks) {
        if (!chunk.contains("choices") || chunk.at("choices").empty()) {
            continue;
        }
        const auto & delta = chunk.at("choices").at(0).at("delta");
        if (delta.contains("reasoning_content") && delta.at("reasoning_content") == "I am thinking") {
            found_reasoning = true;
        }
    }

    require(found_reasoning, "streaming chat response should broadcast reasoning_content deltas");
}

static void test_oaicompat_chat_final_contains_reasoning() {
    server_task_result_cmpl_final final = {};
    final.res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
    final.oaicompat_model = "test-model";
    final.oaicompat_cmpl_id = "chatcmpl-test";
    final.include_usage = true;
    final.oaicompat_msg.role = "assistant";
    final.oaicompat_msg.reasoning_content = "I am thinking";
    final.oaicompat_msg.content = "The answer is 4.";

    json body = final.to_json_oaicompat_chat();
    const auto & message = body.at("choices").at(0).at("message");
    require(message.contains("reasoning_content"), "final chat response should contain reasoning_content");
    require(message.at("reasoning_content") == "I am thinking",
            "final chat response should extract reasoning before </think>");
    require(message.at("content") == "The answer is 4.",
            "final chat response should keep post-thinking content separate");
}

static void test_full_removal_keeps_exact_shorter_without_checkpoint() {
    server_prompt_cache cache(0, 0);

    server_prompt long_prompt  = make_prompt({ 1, 2, 3, 4, 5, 6 });
    server_prompt short_prompt = make_prompt({ 1, 2, 3, 4 });

    require(server_prompt_cache_testing::alloc_metadata(cache, long_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
            "failed to allocate initial long prompt");
    require(server_prompt_cache_testing::alloc_metadata(cache, short_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
            "short exact prompt should be cached when the longer state has no restorable prefix checkpoint");
    require(cache.states.size() == 2,
            "cache should retain both long and short prompts without a restorable prefix checkpoint");
}

static void test_memory_refusal_is_local_to_the_request() {
    server_prompt_cache cache(0, 0);
    auto a = make_prompt({ 1, 2, 3 });
    auto b = make_prompt({ 1, 2, 3, 4, 5 });
    auto request = make_prompt({ 1, 2, 3, 4, 5, 6 });
    auto * shorter = server_prompt_cache_testing::alloc_metadata(cache, a, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    auto * longer  = server_prompt_cache_testing::alloc_metadata(cache, b, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    require(shorter && longer, "both recurrent checkpoints fit the cache index");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {longer}) == 3,
            "a shorter checkpoint can be tried after a resource refusal");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {longer, shorter}) == 0,
            "the request stops trying after exhausting its candidates");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {}) == 5,
            "a later request can restore the same longer checkpoint");
}

static void test_adaptive_lookup_compares_reusable_lengths() {
    server_prompt_cache cache(0, 0);
    const auto live = make_prompt({ 1, 2 });
    const auto request = make_prompt({ 1, 2, 3, 4, 5, 6 });
    const auto partial = COMMON_CONTEXT_SEQ_RM_TYPE_PART;
    auto * shorter = server_prompt_cache_testing::alloc_metadata(cache, make_prompt({ 1, 2, 3, 9 }), 8, partial);
    auto * longer = server_prompt_cache_testing::alloc_metadata(cache, make_prompt({ 1, 2, 3, 4, 5 }), 8, partial);
    require(shorter && longer, "two independently restorable cached branches");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {}, partial, live) == 0,
            "ordinary admission keeps the fully matching live state");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {}, partial, live, true) == 5,
            "a selected candidate uses the longest compatible prefix");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {longer}, partial, live, true) == 3,
            "a refused entry leaves the next compatible branch available");
    require(server_prompt_cache_testing::best_available(cache, request.tokens, {}, partial, request, true) == 0,
            "a longer live state wins over both cached branches");
}

static void test_full_removal_reuses_longer_checkpoint_for_shorter_prompt() {
    server_prompt_cache cache(0, 0);

    server_prompt long_prompt  = make_prompt({ 1, 2, 3, 4, 5, 6 });
    server_prompt short_prompt = make_prompt({ 1, 2, 3, 4 });
    add_checkpoint(long_prompt, short_prompt.n_tokens());

    require(server_prompt_cache_testing::alloc_metadata(cache, long_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
            "failed to allocate checkpointed long prompt");
    require(server_prompt_cache_testing::alloc_metadata(cache, short_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) == nullptr,
            "short exact prompt should be skipped when a longer checkpoint can restore it");
    require(cache.states.size() == 1,
            "checkpointed long prompt should make the exact shorter prompt redundant");
}

static void test_full_removal_only_removes_obsolete_shorter_with_checkpoint() {
    {
        server_prompt_cache cache(0, 0);

        server_prompt short_prompt = make_prompt({ 1, 2, 3, 4 });
        server_prompt long_prompt  = make_prompt({ 1, 2, 3, 4, 5, 6 });

        require(server_prompt_cache_testing::alloc_metadata(cache, short_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
                "failed to allocate initial short prompt");
        require(server_prompt_cache_testing::alloc_metadata(cache, long_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
                "long prompt without checkpoint should still be cached");
        require(cache.states.size() == 2,
                "short prompt must not be removed when long prompt cannot restore that prefix");
    }

    {
        server_prompt_cache cache(0, 0);

        server_prompt short_prompt = make_prompt({ 1, 2, 3, 4 });
        server_prompt long_prompt  = make_prompt({ 1, 2, 3, 4, 5, 6 });
        add_checkpoint(long_prompt, short_prompt.n_tokens());

        require(server_prompt_cache_testing::alloc_metadata(cache, short_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
                "failed to allocate initial short prompt");
        require(server_prompt_cache_testing::alloc_metadata(cache, long_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
                "failed to allocate checkpointed long prompt");
        require(cache.states.size() == 1,
                "short prompt should be removed once long prompt has a restorable prefix checkpoint");
        require(cache.states.front().n_tokens() == long_prompt.n_tokens(),
                "remaining cache entry should be the checkpointed long prompt");
    }
}

static server_prompt_points shared_at(int64_t n_shared, int64_t n_context = 0, std::vector<int64_t> branch = {},
                                      std::vector<int64_t> context_branch = {}) {
    server_prompt_points points;
    points.n_shared       = n_shared;
    points.n_context      = n_context;
    points.branch         = std::move(branch);
    points.context_branch = std::move(context_branch);
    return points;
}

// The batches update_slots fills for a prompt of n_prompt tokens from n_start, for a memory that is checkpointed only
// between batches; with at_branch (--checkpoint-branch-points), at the branch points too.
static std::vector<int64_t> prompt_batches(int64_t n_start, int64_t n_prompt, const server_prompt_points & points,
                                           int64_t n_batch, bool at_branch = false) {
    std::vector<int64_t> batches;
    for (int64_t n_done = n_start; n_done < n_prompt;) {
        int64_t n = 0;
        while (n_done < n_prompt && n < n_batch) {
            ++n_done;
            ++n;
            if (server_prompt_batch_stops(n_done, n_prompt, points, n_batch, at_branch)) {
                break;
            }
        }
        batches.push_back(n);
    }
    return batches;
}

static void test_prompt_batches_stop_at_shared_prefix_and_end() {
    // a new conversation behind a system prompt and tools of 8503 tokens: the prefix, the rest, the last 4 tokens
    require(prompt_batches(0, 8673, shared_at(8503), 65536) == std::vector<int64_t>({ 8503, 166, 4 }),
            "a new prompt stops after its shared prefix and 4 tokens before its end");
    // the next turn of a chat without a shared prefix, from the previous turn's checkpoint: no stop n_ubatch earlier
    require(prompt_batches(987, 2068, shared_at(0), 65536) == std::vector<int64_t>({ 1077, 4 }),
            "a later turn stops only 4 tokens before its end");
    // a prompt resumed at the shared prefix (from the prompt cache) or after it does not stop there again
    require(prompt_batches(8503, 8675, shared_at(8503), 65536) == std::vector<int64_t>({ 168, 4 }),
            "a prompt resumed at its shared prefix does not stop there");
    require(prompt_batches(8669, 8673, shared_at(8503), 65536) == std::vector<int64_t>({ 4 }),
            "a prompt resumed after its shared prefix stops only at its end");
    // batches still end at n_batch
    require(prompt_batches(0, 1200, shared_at(0), 512) == std::vector<int64_t>({ 512, 512, 172, 4 }),
            "a long prompt is still split at n_batch");
    // a shared prefix that is too short, or ends inside the last 4 tokens, adds no stop
    require(prompt_batches(0, 200, shared_at(40), 65536) == std::vector<int64_t>({ 196, 4 }),
            "a shared prefix under 64 tokens adds no stop");
    require(prompt_batches(0, 100, shared_at(98), 65536) == std::vector<int64_t>({ 96, 4 }),
            "a shared prefix inside the last 4 tokens adds no stop");
}

// Codex with a user's own MCP server: its app tools end at 6000, the server's at 7000, the app text at 11000, the
// user's context at 12500, where the approved commands start at 12400. A memory checkpointed only between batches
// stops at the kept prefixes and the end, not at the branch points: each stop reads the weights once more.
static void test_prompt_batches_stop_at_kept_prefixes_only() {
    const server_prompt_points points = shared_at(11000, 12500, { 6000, 7000, 12400 });
    require(prompt_batches(0, 12700, points, 65536) == std::vector<int64_t>({ 11000, 1500, 196, 4 }),
            "a new prompt stops at its shared and context prefixes and before its end");
    require(prompt_batches(11000, 12700, points, 65536) == std::vector<int64_t>({ 1500, 196, 4 }),
            "a prompt resumed at the shared prefix stops only at the points after it");
    // a server that makes prefix caches stops at every point, for a checkpoint at each in the cached prompt
    require(prompt_batches(0, 12700, points, 65536, true) == std::vector<int64_t>({ 6000, 1000, 4000, 1400, 100, 196, 4 }),
            "with --checkpoint-branch-points a new prompt stops at its branch points too");
    require(prompt_batches(6500, 12700, points, 65536, true) == std::vector<int64_t>({ 500, 4000, 1400, 100, 196, 4 }),
            "and a resumed one at those after where it resumes");
}

// A sliding-window model's prompt resumed at 8192 tokens, with batches of 2048 and ubatches of 512: a batch that holds
// a point ends with the ubatch that holds it, so that the state there can still be saved after the batch.
static void test_batches_end_with_the_ubatch_of_a_point() {
    const server_prompt_points points = shared_at(9786, 10730, { 7820, 9205, 9784, 10728 });
    std::vector<int64_t> batches;
    for (int64_t n_done = 8192; n_done < 10994;) {
        int64_t n = 0;
        bool past_point = false;
        while (n_done < 10994 && n < 2048) {
            ++n_done;
            ++n;
            past_point = past_point || points.has(n_done);
            if (server_prompt_batch_ends_for_point(past_point, n, 512)) {
                break;
            }
        }
        batches.push_back(n);
    }
    require(batches == std::vector<int64_t>({ 1024, 1024, 512, 242 }), "each batch ends with the ubatch of its first point");
}

static void test_prompt_points() {
    const server_prompt_points points = shared_at(11000, 12500, { 6000, 7000, 12400 }, { 12400 });
    require(points.all() == std::vector<int64_t>({ 6000, 7000, 11000, 12400, 12500 }), "every point, sorted");
    require(points.has(7000) && points.has(12500) && !points.has(7001), "a point is one of them");
    require(points.kept(11000) && points.kept(12500) && !points.kept(7000), "the prefixes are kept, branch points not");
    require(points.has(6000 - 6000 % 128, 128) && points.kept(12500 - 12500 % 128, 128),
            "rounded to a memory's alignment");

    // the prompt's text from token 9000 to 9200 became 30 tokens fewer
    server_prompt_points moved = points;
    moved.replaced(9000, 9200, -30);
    require(moved.n_shared == 10970 && moved.n_context == 12470 &&
                moved.branch == std::vector<int64_t>({ 6000, 7000, 12370 }) &&
                moved.context_branch == std::vector<int64_t>({ 12370 }),
            "points after the replaced tokens move with them");
    server_prompt_points inside = points;
    inside.replaced(6500, 11500, 10);
    require(inside.n_shared == 0 && inside.n_context == 12510 &&
                inside.branch == std::vector<int64_t>({ 6000, 12410 }) &&
                inside.context_branch == std::vector<int64_t>({ 12410 }),
            "points inside the replaced tokens are lost");

    // where a memory that cannot save an earlier state keeps one inside a batch: the user's context's point, not the
    // tools', also once a replaced part of the prompt has taken the shared prefix before them
    require(points.context_branch_in(11000, 12500) == 12400 && points.context_branch_in(0, 11000) == 0 &&
                points.context_branch_in(12400, 12500) == 0,
            "a batch keeps the state at the context's point inside it");
    require(inside.context_branch_in(0, 12510) == 12410, "a tool group's end stays one without the shared prefix");

    // where the data starts and, after a detail mode's sections, where the user's own data starts: a batch that holds
    // both keeps the later one, a batch that holds one keeps it
    server_prompt_points two = points;
    two.branch.push_back(12450);
    two.context_branch.push_back(12450);
    require(two.context_branch_in(11000, 12500) == 12450, "a batch keeps the last of the context's points inside it");
    require(two.context_branch_in(11000, 12420) == 12400 && two.context_branch_in(12400, 12500) == 12450,
            "a batch that holds one of them keeps that one");
}

static void test_checkpoints_at_points_are_kept_by_count() {
    const server_prompt_points points = shared_at(11000, 12500, { 6000, 7000 });
    std::list<server_prompt_checkpoint> checkpoints;
    const auto add = [&](int64_t n) {
        server_prompt_checkpoint cp = {};
        cp.n_tokens = n;
        cp.data     = { 1 };
        checkpoints.push_back(cp);
    };
    add(6000);
    add(7000);
    add(11000);
    // --ctx-checkpoints 1: the points' checkpoints stay, a new one at a point needs no room by count
    require(server_prompt_checkpoint_over_count(checkpoints, points, 1, 12500, 1) == checkpoints.end(),
            "a checkpoint at a point drops none by count");
    require(server_prompt_checkpoint_over_count(checkpoints, points, 1, 12696, 1) == checkpoints.end(),
            "no other checkpoint yet: the first ordinary one drops none");
    add(12696);
    const auto it = server_prompt_checkpoint_over_count(checkpoints, points, 1, 14000, 1);
    require(it != checkpoints.end() && it->n_tokens == 12696, "the next ordinary one drops the ordinary one, not a point's");
    require(server_prompt_checkpoint_over_count(checkpoints, shared_at(0), 1, 14000, 1) == checkpoints.begin(),
            "without points, the oldest goes as before");
}

// Codex's next conversation behind the same 9207 tokens of instructions and tools, while the slot holds the 15,000
// tokens of the conversation before: a sliding-window or hybrid model keeps none of the old conversation's tail, so the
// old state is saved; a model that truncates keeps it as before (upstream's rule: less than half kept).
static void test_a_state_that_cannot_roll_back_is_saved_when_left() {
    const float f_keep = 9207.0f / 15000.0f;
    require(server_prompt_save_before_switch(f_keep, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, 9207, 15000),
            "a state that cannot be rolled back is saved when a new prompt parts from it");
    require(!server_prompt_save_before_switch(f_keep, COMMON_CONTEXT_SEQ_RM_TYPE_PART, 9207, 15000),
            "a state that truncates keeps upstream's rule");
    require(server_prompt_save_before_switch(4000.0f / 15000.0f, COMMON_CONTEXT_SEQ_RM_TYPE_PART, 4000, 15000),
            "less than half kept: saved");
    require(!server_prompt_save_before_switch(1.0f, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, 15000, 15000),
            "the next turn of the same conversation extends the state: not saved");
}

static void test_shared_prefix_serves_a_new_conversation() {
    // The previous conversation as the slot leaves it, with its one checkpoint 4 tokens before the end of its prompt,
    // and the shared prefix the prompt cache keeps; a new conversation shares only the prefix.
    server_prompt previous = make_prompt({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 });
    add_checkpoint(previous, 8);
    const server_prompt prefix = make_prompt({ 1, 2, 3, 4, 5, 6 });
    const server_tokens next(llama_tokens({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }), false);

    const server_prompt_checkpoint * checkpoint = nullptr;
    require(server_prompt_reuse_full(previous, next, &checkpoint) == -1,
            "the previous conversation's state and checkpoint lie past where the new one branches off");
    require(server_prompt_reuse_full(prefix, next, &checkpoint) == 6 && checkpoint == nullptr,
            "the shared prefix restores its whole state for the new conversation");
    require(server_prompt_reuse_full(prefix, prefix.tokens, &checkpoint) == -1,
            "generation must evaluate a token for logits");
    require(server_prompt_reuse_full(prefix, prefix.tokens, &checkpoint, true) == 6 && checkpoint == nullptr,
            "prewarm can use an exact recurrent end state");
}

// a cached prompt file as the cache writes it (no checkpoints), with `n_data` bytes of state
static void write_prompt_file(const std::string & path, const std::string & fingerprint,
                              std::initializer_list<llama_token> tokens, uint64_t n_data) {
    FILE * f = std::fopen(path.c_str(), "wb");
    require(f != nullptr, "cannot write a prompt file");
    const uint32_t magic = 0x4643504c, version = 1, n_fp = fingerprint.size(), n_tokens = tokens.size(), n_cp = 0;
    const std::vector<llama_token> t(tokens);
    const std::vector<uint8_t> data(n_data, 7);
    std::fwrite(&magic, sizeof(magic), 1, f);
    std::fwrite(&version, sizeof(version), 1, f);
    std::fwrite(&n_fp, sizeof(n_fp), 1, f);
    std::fwrite(fingerprint.data(), 1, n_fp, f);
    std::fwrite(&n_tokens, sizeof(n_tokens), 1, f);
    std::fwrite(t.data(), sizeof(llama_token), t.size(), f);
    std::fwrite(&n_cp, sizeof(n_cp), 1, f);
    std::fwrite(&n_data, sizeof(n_data), 1, f);
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
}

// a cached prompt file with checkpoints, each (n_tokens, size, byte), and a state of n_data bytes of `state`
static void write_prompt_file_cp(const std::string & path, const std::string & fingerprint,
                                 const std::vector<llama_token> & t,
                                 const std::vector<std::tuple<int64_t, uint64_t, uint8_t>> & checkpoints,
                                 uint64_t n_data, uint8_t state) {
    FILE * f = std::fopen(path.c_str(), "wb");
    require(f != nullptr, "cannot write a prompt file");
    const uint32_t magic = 0x4643504c, version = 1, n_fp = fingerprint.size(), n_tokens = t.size(),
                   n_cp = checkpoints.size();
    std::fwrite(&magic, sizeof(magic), 1, f);
    std::fwrite(&version, sizeof(version), 1, f);
    std::fwrite(&n_fp, sizeof(n_fp), 1, f);
    std::fwrite(fingerprint.data(), 1, n_fp, f);
    std::fwrite(&n_tokens, sizeof(n_tokens), 1, f);
    std::fwrite(t.data(), sizeof(llama_token), t.size(), f);
    std::fwrite(&n_cp, sizeof(n_cp), 1, f);
    for (const auto & [n, size, byte] : checkpoints) {
        const llama_pos pos = (llama_pos) n - 1;
        std::fwrite(&pos, sizeof(pos), 1, f);
        std::fwrite(&pos, sizeof(pos), 1, f);
        std::fwrite(&n, sizeof(n), 1, f);
        std::fwrite(&size, sizeof(size), 1, f);
        (void) byte;
    }
    std::fwrite(&n_data, sizeof(n_data), 1, f);
    for (const auto & [n, size, byte] : checkpoints) {
        (void) n;
        const std::vector<uint8_t> data(size, byte);
        std::fwrite(data.data(), 1, data.size(), f);
    }
    const std::vector<uint8_t> data(n_data, state);
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
}

static std::vector<uint8_t> read_bytes(const std::string & path, size_t offset, size_t size) {
    std::vector<uint8_t> out(size);
    FILE * f = std::fopen(path.c_str(), "rb");
    require(f != nullptr && std::fseek(f, (long) offset, SEEK_SET) == 0 && std::fread(out.data(), 1, size, f) == size,
            "cannot read a prompt file");
    std::fclose(f);
    return out;
}

static std::filesystem::path fresh_dir(const char * name) {
    const auto dir = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

// a directory written within the same clock tick may keep its time; the cache reads it again when its time changes
static void touch_dir(const std::filesystem::path & dir, int seconds) {
    std::filesystem::last_write_time(dir, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(seconds));
}

static size_t count_read_only(const server_prompt_cache & cache) {
    size_t n = 0;
    for (const auto & s : cache.states) {
        n += s.read_only;
    }
    return n;
}

static void test_prefix_dir_takes_only_this_models_files() {
    const auto dir = fresh_dir("chelaserver-test-prefix-dir-models");
    // a file of another build's prompt cache for this model, one for another model, one whose model's fingerprint
    // only starts the same
    const std::string digest(64, 'a');
    const auto published = dir / ("prefix-cache-" + digest + ".prompt");
    write_prompt_file(published.string(), "prefix-cache 1|this model|build 2|adapter-cache=1",
                      { 1, 2, 3, 4, 5, 6 }, 64);
    write_prompt_file((dir / "b.prompt").string(), "prefix-cache 1|another model|build 1|adapter-cache=1",
                      { 1, 2, 3, 4, 5, 6 }, 64);
    write_prompt_file((dir / "c.prompt").string(), "prefix-cache 1|this model 2|build 1|adapter-cache=1",
                      { 1, 2, 3, 4, 5, 6 }, 64);
    // An old local file has no base-model provenance, even under a release filename.
    const auto legacy = dir / "prefix-cache-09be34f60064f237dd7bc0fc70e78e5deb14c4af36b315ceab9a92e635c8ae75.prompt";
    write_prompt_file(legacy.string(), "prefix-cache 1|this model|build 2",
                      { 1, 2, 3, 4, 5, 6 }, 64);
    write_prompt_file((dir / "lora.prompt").string(),
                      "prefix-cache 1|this model|build 1|adapter-cache=1|lora=0123456789abcdef",
                      { 1, 2, 3, 4, 5, 6 }, 64);

    server_prompt_cache cache(1, 0);
    cache.use_prefix_dir(dir.string(), "prefix-cache 1|this model");
    require(cache.states.size() == 1 && cache.states.front().read_only, "the cache takes the prefix cache of its model");
    require(cache.states.front().n_tokens() == 6 && cache.states.front().file == published.string(),
            "the prefix cache keeps its tokens and its file");
    require(std::filesystem::exists(dir / "b.prompt"), "a prefix cache of another model stays where it is");
    require(std::filesystem::exists(legacy), "an unverified legacy file stays where it is");
    require(cache.size() == 0 && cache.n_tokens() == 0, "a prefix cache does not count against the cache's limits");
    auto adapted = make_prompt({ 1, 2, 3, 4, 5, 6 });
    adapted.adapter_key = "0123456789abcdef";
    require(!server_prompt_cache_testing::contains(cache, adapted, COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
            "a portable base prefix does not satisfy an adapted request");
    require(cache.published_tokens(digest).size() == 6, "the publisher basename must resolve by digest");
    std::filesystem::rename(published, dir / (digest + ".prompt"));
    touch_dir(dir, 2);
    require(cache.published_tokens(digest).size() == 6, "the bare digest basename must also resolve");
    std::filesystem::remove_all(dir);
}

static void test_writable_adapter_fingerprint() {
    const auto dir = fresh_dir("chelaserver-test-writable-adapter-cache");
    const std::string current = "prefix-cache 1|this model|unknown|adapter-cache=1";
    write_prompt_file((dir / "legacy.prompt").string(), "prefix-cache 1|this model|unknown", { 1, 2, 3 }, 64);
    write_prompt_file((dir / "base.prompt").string(), current, { 1, 2, 3 }, 64);
    write_prompt_file((dir / "lora.prompt").string(), current + "|lora=0123456789abcdef", { 1, 2, 3 }, 64);

    {   // the cache goes before its directory
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), current);
        require(cache.states.size() == 2, "writable caches take only their adapter-aware fingerprint");
        require(!std::filesystem::exists(dir / "legacy.prompt"), "legacy writable state has no adapter provenance");
        require(server_prompt_cache_testing::contains(cache, make_prompt({ 1, 2, 3 }), COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
                "a base-model writable state keeps its empty adapter key");
        auto adapted = make_prompt({ 1, 2, 3 });
        adapted.adapter_key = "0123456789abcdef";
        require(server_prompt_cache_testing::contains(cache, adapted, COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
                "an adapted writable state keeps its distinct adapter key");
    }
    std::filesystem::remove_all(dir);
}

static void test_prefix_cache_outlives_the_cache_limits_and_newer_states() {
    const auto dir = fresh_dir("chelaserver-test-prefix-dir-limits");
    write_prompt_file((dir / "p.prompt").string(), "fp|build|adapter-cache=1", { 1, 2, 3, 4, 5, 6 }, 64);

    // a cache of 1 MiB in memory, with the prefix cache and two states of its own of 0.75 MiB each
    server_prompt_cache cache(1, 0);
    cache.use_prefix_dir(dir.string(), "fp");
    // a conversation that starts with the prefix: as obsolete as the prefix is restorable from it, and newer
    server_prompt first = make_prompt({ 1, 2, 3, 4, 5, 6, 7, 8 });
    first.n_conversation = 6;
    require(server_prompt_cache_testing::alloc_metadata(cache, first, 768*1024, COMMON_CONTEXT_SEQ_RM_TYPE_PART) != nullptr,
            "the cache saves the conversation");
    require(count_read_only(cache) == 1, "a newer state that contains the prefix cache leaves it in place");
    server_prompt second = make_prompt({ 1, 2, 3, 4, 5, 6, 9, 10, 11 });
    second.n_conversation = 7;
    require(server_prompt_cache_testing::alloc_metadata(cache, second, 768*1024, COMMON_CONTEXT_SEQ_RM_TYPE_PART) != nullptr,
            "the cache saves the second conversation");
    cache.update();
    require(count_read_only(cache) == 1, "the size limit removes the cache's own states, not the prefix cache");
    require(cache.states.size() == 2 && cache.states.back().n_tokens() == 9, "the newest own state stays");
    require(std::filesystem::exists(dir / "p.prompt"), "the prefix cache's file stays");

    // a prompt the prefix cache already holds is not saved again
    require(server_prompt_cache_testing::alloc_metadata(cache, make_prompt({ 1, 2, 3, 4, 5, 6 }), 64, COMMON_CONTEXT_SEQ_RM_TYPE_PART) == nullptr,
            "the prefix cache's own tokens are not saved again");
    std::filesystem::remove_all(dir);
}

static void test_prefix_dir_is_read_again_when_it_changes() {
    const auto dir = fresh_dir("chelaserver-test-prefix-dir-changes");
    const auto original = dir / "p.prompt";
    const auto neighbor = dir / "q.prompt";
    server_prompt_cache cache(1, 0);
    cache.use_prefix_dir(dir.string(), "fp");
    require(cache.states.empty(), "an empty directory has no prefix caches");

    // a download finishes while the server runs
    write_prompt_file(original.string(), "fp|build|adapter-cache=1", { 1, 2, 3, 4 }, 16);
    touch_dir(dir, 2);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 1, "a prefix cache put in the directory is found");
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 1, "a prefix cache is taken once");

    const auto indexed_original = [&]() -> server_prompt & {
        const auto entry = std::find_if(cache.states.begin(), cache.states.end(), [&](const auto & prompt) {
            return prompt.read_only && prompt.file == original.string();
        });
        require(entry != cache.states.end(), "the surviving prefix stays in the index");
        return *entry;
    };
    // This in-memory field is not serialized. Reloading the same header would reset it.
    indexed_original().n_conversation = 3;
    write_prompt_file(neighbor.string(), "fp|build|adapter-cache=1", { 5, 6, 7 }, 16);
    touch_dir(dir, 4);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 2, "adding a neighbor indexes the new prefix");
    require(indexed_original().n_conversation == 3, "adding a neighbor must not reindex an unchanged prefix");

    std::filesystem::remove(neighbor);
    touch_dir(dir, 6);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 1, "removing a neighbor removes its indexed prefix");
    require(indexed_original().n_conversation == 3, "removing a neighbor must not reindex an unchanged prefix");

    // A download can replace a prefix while retaining the pathname, size, and modification time.
    const auto replacement = dir / "replacement.tmp";
    const auto original_time = std::filesystem::last_write_time(original);
    write_prompt_file(replacement.string(), "fp|build|adapter-cache=1", { 1, 2, 3, 4, 5 }, 16 - sizeof(llama_token));
    require(std::filesystem::file_size(replacement) == std::filesystem::file_size(original),
            "the replacement must have the same file size");
    std::filesystem::last_write_time(replacement, original_time);
    std::filesystem::rename(replacement, original);
    require(std::filesystem::last_write_time(original) == original_time,
            "the replacement must have the same modification time");
    touch_dir(dir, 8);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 1 && indexed_original().n_tokens() == 5 &&
            indexed_original().file_data_size == 16 - sizeof(llama_token) && indexed_original().n_conversation == 0,
            "a same-path replacement must update the indexed tokens and state size");
    std::filesystem::remove_all(dir);
}

static void test_rejected_prefix_versions() {
    const auto dir = fresh_dir("chelaserver-test-prefix-dir-rejected");
    const auto prefix = dir / "prefix.prompt";
    const auto neighbor = dir / "neighbor.prompt";
    write_prompt_file(prefix.string(), "fp|old", { 1, 2, 3 }, 16);
    server_prompt_cache cache(1, 0);
    cache.use_prefix_dir(dir.string(), "fp");
    require(cache.states.empty() && server_prompt_cache_testing::unusable_prefixes(cache) == 1,
            "an unpublished legacy header is rejected and its file version remembered");

    write_prompt_file(neighbor.string(), "fp|old", { 4, 5, 6 }, 16);
    touch_dir(dir, 2);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(cache.states.empty() && server_prompt_cache_testing::unusable_prefixes(cache) == 2,
            "refresh keeps the earlier rejection and records the new one");

    std::filesystem::remove(neighbor);
    const auto replacement = dir / "replacement.tmp";
    write_prompt_file(replacement.string(), "fp|build|adapter-cache=1", { 1, 2, 3 }, 16);
    std::filesystem::rename(replacement, prefix);
    touch_dir(dir, 4);
    server_prompt_cache_testing::scan_prefix_dir(cache);
    require(count_read_only(cache) == 1 && server_prompt_cache_testing::unusable_prefixes(cache) == 0,
            "a valid replacement is admitted and the removed file's rejection is forgotten");
    std::filesystem::remove_all(dir);
}

// a GGUF file with one value and one tensor
static void write_gguf(const std::string & path, const char * value) {
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.name", value);
    ggml_init_params params = { /*.mem_size =*/ 1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_set_name(t, "w");
    for (int i = 0; i < 16; ++i) {
        ((float *) t->data)[i] = (float) i;
    }
    gguf_add_tensor(gguf, t);
    require(gguf_write_to_file(gguf, path.c_str(), false), "cannot write a GGUF file");
    gguf_free(gguf);
    ggml_free(ctx);
}

static void test_model_identity_ignores_path_and_time() {
    const auto dir = fresh_dir("chelaserver-test-model-identity");
    const std::string a = (dir / "model.gguf").string();
    write_gguf(a, "one");
    const std::string id = server_model_files_identity({ a });
    require(!id.empty(), "a GGUF file has an identity");

    // the same file elsewhere, written later
    std::filesystem::create_directories(dir / "elsewhere");
    const std::string b = (dir / "elsewhere" / "model.gguf").string();
    std::filesystem::copy_file(a, b);
    std::filesystem::last_write_time(b, std::filesystem::file_time_type::clock::now() + std::chrono::hours(1));
    require(server_model_files_identity({ b }) == id, "the identity does not depend on the file's place or time");

    // another model
    write_gguf(b, "two");
    require(server_model_files_identity({ b }) != id, "another header is another identity");
    require(server_model_files_identity({ (dir / "missing.gguf").string() }).empty(), "a missing file has no identity");
    std::filesystem::remove_all(dir);
}

// A large state block freed is kept for the next state of its size, and released when the server is idle.
static void test_state_bytes_reuse_freed_blocks() {
    server_state_bytes_release();
    const size_t size = (size_t(3) << 20) + 5;
    const uint8_t * first = nullptr;
    {
        server_state_bytes a(size);
        a[0] = 1;
        a[size - 1] = 2;
        first = a.data();
    }
    {
        server_state_bytes b(size);
        require(b.data() == first, "a freed block is used again for a state of its size");
        server_state_bytes c(size);
        require(c.data() != first, "a block in use is not given out again");
        server_state_bytes d(size + (size_t(4) << 20));
        require(d.data() != first, "a block is used again only for a state of its size");
    }
    require(server_state_bytes_release() >= 3*size, "the release frees the blocks kept");
    require(server_state_bytes_release() == 0, "nothing is kept after a release");
    server_state_bytes small(64);
    small.clear();
    small.shrink_to_fit();
    require(server_state_bytes_release() == 0, "a small state is not kept");
}

// The kept checkpoint goes into a file the cache saved, as a checkpoint more in its place, the rest as it was; a
// file that changed since its save stays as it is.
static void test_kept_checkpoint_added_to_a_saved_file() {
    const auto dir = fresh_dir("chelaserver-test-kept-checkpoint");
    const std::string fp = "prefix-cache 1|this model|unknown|adapter-cache=1";
    const std::string file = (dir / "x.prompt").string();
    const std::vector<llama_token> tokens = { 1, 2, 3, 4, 5, 6, 7, 8 };
    write_prompt_file_cp(file, fp, tokens, { { 2, 40, 0x22 }, { 7, 30, 0x77 } }, 64, 0x5a);

    const std::vector<uint8_t> kept(50, 0x44);
    size_t entry_data_offset = 0, entry_checkpoints = 0;
    {
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), fp);
        require(cache.states.size() == 1 && cache.states.front().checkpoints.size() == 2, "the cache has the saved file");
        require(server_prompt_cache_testing::add_kept(cache, file, nullptr, 4, kept), "the file gets the checkpoint");

        const auto & entry = cache.states.front();
        std::vector<int64_t> order;
        for (const auto & cp : entry.checkpoints) {
            order.push_back(cp.n_tokens);
        }
        require(order == std::vector<int64_t>({ 2, 4, 7 }), "the checkpoint goes in its place among the others");
        entry_data_offset = entry.file_data_offset;
        entry_checkpoints = entry.checkpoints.size();
    }
    {   // the cache goes before its directory
        server_prompt_cache again(4, 0);   // the next server on the directory
        again.use_dir(dir.string(), fp);
        require(again.states.size() == 1 && again.states.front().checkpoints.size() == 3,
                "a cache that reads the directory again finds the file with the checkpoint");
        const auto & read = again.states.front();
        auto cp = read.checkpoints.begin();
        require(read_bytes(file, cp->file_offset, cp->file_size) == std::vector<uint8_t>(40, 0x22),
                "the checkpoint before it is the one saved");
        ++cp;
        require(cp->n_tokens == 4 && read_bytes(file, cp->file_offset, cp->file_size) == kept,
                "the kept checkpoint is the memory's state");
        ++cp;
        require(read_bytes(file, cp->file_offset, cp->file_size) == std::vector<uint8_t>(30, 0x77),
                "the checkpoint after it is the one saved");
        require(read.file_data_size == 64 &&
                read_bytes(file, read.file_data_offset, read.file_data_size) == std::vector<uint8_t>(64, 0x5a),
                "the state is the one saved");
        require(entry_data_offset == read.file_data_offset && entry_checkpoints == 3,
                "the index had the file's new layout");

        // a file that changed since the cache saved it (another state size) keeps what it has
        server_prompt before;
        before.tokens = server_tokens(tokens, false);
        before.file_data_size = 64;
        write_prompt_file_cp(file, fp, tokens, { { 2, 40, 0x22 } }, 80, 0x5b);
        const auto size = std::filesystem::file_size(file);
        require(!server_prompt_cache_testing::add_kept(again, file, &before, 5, kept),
                "a file that changed since its save does not get the checkpoint");
        require(std::filesystem::file_size(file) == size, "it stays as it is");
        size_t tmp = 0;
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            tmp += e.path().extension() == ".tmp";
        }
        require(tmp == 0, "no file is left behind");
    }
    std::filesystem::remove_all(dir);
}

// An upgrade is of the file the cache saved: a file that replaced it by a rename, with the same fingerprint, tokens,
// checkpoints and state size but other bytes, gets no checkpoint and keeps its own bytes.
static void test_kept_checkpoint_skips_a_replaced_file() {
    const auto dir = fresh_dir("chelaserver-test-kept-checkpoint-replaced");
    const std::string fp = "prefix-cache 1|this model|unknown|adapter-cache=1";
    const std::string file = (dir / "a.prompt").string();
    const std::vector<llama_token> tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    write_prompt_file_cp(file, fp, tokens, { { 2, 40, 0x22 }, { 7, 30, 0x77 } }, 64, 0x5a);
    {   // the cache goes before its directory
        server_prompt_cache cache(0, 0);
        cache.use_dir(dir.string(), fp);
        const std::string other = (dir / "other.prompt").string(), expect = (dir / "expect.bin").string();
        write_prompt_file_cp(expect, fp, tokens, { { 2, 40, 0x22 }, { 7, 30, 0x77 } }, 64, 0x6b);
        const auto replace = [&]() {
            write_prompt_file_cp(other, fp, tokens, { { 2, 40, 0x22 }, { 7, 30, 0x77 } }, 64, 0x6b);
            std::filesystem::rename(other, file);
        };
        require(!server_prompt_cache_testing::add_kept(cache, file, nullptr, 5, std::vector<uint8_t>(32, 0x33),
                                                       replace),
                "a file that replaced the saved one does not get the checkpoint");
        const auto bytes = [](const std::string & path) {
            std::FILE * f = std::fopen(path.c_str(), "rb");
            std::vector<uint8_t> out;
            for (int c; f != nullptr && (c = std::fgetc(f)) != EOF;) {
                out.push_back((uint8_t) c);
            }
            if (f != nullptr) {
                std::fclose(f);
            }
            return out;
        };
        require(bytes(file) == bytes(expect), "the replacement keeps its own checkpoints and state bytes");
        size_t tmp = 0;
        for (const auto & e : std::filesystem::directory_iterator(dir)) {
            tmp += e.path().extension() == ".tmp";
        }
        require(tmp == 0, "no file is left behind");
    }
    std::filesystem::remove_all(dir);
}

// A directory is one cache's while it has it: another cache, of this process or another server, cannot open it, so
// each file of it changes only through its cache; once the cache is gone the directory opens again.
static void test_cache_dir_has_one_owner() {
    const auto dir = fresh_dir("chelaserver-test-cache-dir-owner");
    const std::string fp = "prefix-cache 1|this model|unknown|adapter-cache=1";
    write_prompt_file_cp((dir / "a.prompt").string(), fp, { 1, 2, 3 }, {}, 16, 0x11);
    {
        server_prompt_cache owner(0, 0);
        owner.use_dir(dir.string(), fp);
        bool refused = false;
        try {
            server_prompt_cache other(0, 0);
            other.use_dir(dir.string(), fp);
        } catch (const std::runtime_error & e) {
            refused = std::string(e.what()).find("in use by another server") != std::string::npos;
        }
        require(refused, "a second cache cannot open a directory a cache has");
        require(owner.states.size() == 1 && std::filesystem::exists(dir / "a.prompt"),
                "the refused cache changed nothing in it");
    }
    {   // the cache goes before its directory
        server_prompt_cache next(0, 0);
        next.use_dir(dir.string(), fp);
        require(next.states.size() == 1, "the directory opens again once its cache is gone");
    }
    std::filesystem::remove(dir / "cache.lock");
    std::filesystem::create_directory(dir / "cache.lock");
    bool reported_lock_error = false;
    try {
        server_prompt_cache cache(0, 0);
        cache.use_dir(dir.string(), fp);
    } catch (const std::runtime_error & e) {
        reported_lock_error = std::string(e.what()).find("cannot lock the prompt cache directory") != std::string::npos;
    }
    require(reported_lock_error, "a filesystem error opening the lock identifies the failed operation");
    std::filesystem::remove_all(dir);
}

// The handles the cache reads its files through (ssd::platform::open_stream) let the file be removed while they are
// open, also on Windows, so an eviction removes a file the kept-checkpoint writer is copying.
static void test_open_file_can_be_removed() {
    const auto dir = fresh_dir("chelaserver-test-open-file-removed");
    const std::string file = (dir / "a.prompt").string();
    write_prompt_file_cp(file, "prefix-cache 1|this model|unknown", { 1, 2 }, {}, 16, 0x11);
    std::FILE * f = ssd::platform::open_stream(file.c_str());
    require(f != nullptr, "the file opens");
    std::error_code ec;
    std::filesystem::remove(file, ec);
    require(!ec, "a file open for reading can be removed");
    std::fclose(f);
    require(!std::filesystem::exists(file), "it is gone");
    std::filesystem::remove_all(dir);
}

// A checkpoint at a state the memory kept is in no entry of the cache (a memory entry leaves it out), so it does not
// make an entry of its prefix obsolete: a fresh slot finds the shorter entry.
static void test_kept_checkpoint_keeps_the_shorter_entry() {
    server_prompt_cache cache(0, 0);
    server_prompt short_prompt = make_prompt({ 1, 2, 3, 4 });
    server_prompt long_prompt  = make_prompt({ 1, 2, 3, 4, 5, 6 });
    add_checkpoint(long_prompt, short_prompt.n_tokens());
    long_prompt.checkpoints.back().kept = true; // the slot took it from the memory: it has its data
    require(server_prompt_cache_testing::alloc_metadata(cache, short_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
            "failed to allocate the short prompt");
    require(server_prompt_cache_testing::alloc_metadata(cache, long_prompt, 8, COMMON_CONTEXT_SEQ_RM_TYPE_FULL) != nullptr,
            "failed to allocate the long prompt");
    require(cache.states.size() == 2, "a kept checkpoint does not make the shorter entry obsolete");
}

// A file that gets the kept checkpoint takes its room in the cache's size limit, as after any save: of two 3 MiB
// files under a 7 MiB limit, the older goes when the newer gets 3 MiB more, with no request after it; the state the
// writer held goes with its work.
static void test_kept_checkpoint_counts_against_the_limit() {
    const auto dir = fresh_dir("chelaserver-test-kept-checkpoint-limit");
    const std::string fp = "prefix-cache 1|this model|unknown|adapter-cache=1";
    const std::string older = (dir / "a.prompt").string(), newer = (dir / "b.prompt").string();
    const uint64_t mib = 1024*1024;
    write_prompt_file_cp(older, fp, { 1, 2, 3, 4 }, {}, 3*mib, 0x11);
    std::filesystem::last_write_time(older, std::filesystem::file_time_type::clock::now() - std::chrono::seconds(10));
    write_prompt_file_cp(newer, fp, { 5, 6, 7, 8 }, {}, 3*mib, 0x22);

    {   // the cache goes before its directory
        server_prompt_cache cache(7, 0);
        cache.use_dir(dir.string(), fp);
        require(cache.states.size() == 2 && cache.size() <= 7*mib, "both files fit under the limit");
        server_state_bytes_release();
        require(server_prompt_cache_testing::add_kept(cache, newer, nullptr, 2, std::vector<uint8_t>(3*mib, 0x33)),
                "the newer file gets the checkpoint");
        require(server_state_bytes_release() == 0,
                "the writer gives the state's memory back to the system, not to the blocks kept for reuse");
        require(cache.size() <= 7*mib && cache.states.size() == 1 && cache.states.front().file == newer,
                "the older file gives it room");
        require(!std::filesystem::exists(older) && std::filesystem::file_size(newer) > 6*mib,
                "on disk, the older file is gone and the newer one has the checkpoint");
        require(server_prompt_cache_testing::kept_bytes(cache) == 0, "the writer holds no state once it is done");
    }
    std::filesystem::remove_all(dir);
}

struct scoped_env_var {
    std::string name;
    std::optional<std::string> prev;

    scoped_env_var(const char * key, const char * val) : name(key) {
        if (const char * old = std::getenv(key)) {
            prev = old;
        }
        set(val);
    }

    ~scoped_env_var() {
        set(prev ? prev->c_str() : nullptr);
    }

    void set(const char * val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

static void test_settings_identity() {
    scoped_env_var clear_rot("LLAMA_ATTN_ROT_DISABLE", nullptr);
    common_params base;
    require(server_prompt_settings_identity(base, -1).empty(),
            "default settings with context-independent RoPE must keep an empty settings identity");

    common_params with_rope = base;
    with_rope.rope_freq_base = 20000.0f;
    const std::string rope_id = server_prompt_settings_identity(with_rope, -1);
    require(rope_id.size() == 16, "non-default rope_freq_base must produce a 16-hex settings hash");

    common_params with_yarn = base;
    with_yarn.yarn_orig_ctx = 8192;
    const std::string yarn_id = server_prompt_settings_identity(with_yarn, -1);
    require(yarn_id.size() == 16 && yarn_id != rope_id, "different runtime settings must produce distinct hashes");

    common_params with_kv = base;
    llama_model_kv_override ov {};
    std::snprintf(ov.key, sizeof(ov.key), "llama.rope.freq_base");
    ov.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
    ov.val_f64 = 500000.0;
    with_kv.kv_overrides.push_back(ov);
    with_kv.kv_overrides.push_back({});
    require(server_prompt_settings_identity(with_kv, -1).size() == 16, "kv_overrides must alter settings identity");

    const std::string lr_short = server_prompt_settings_identity(base, 0);
    const std::string lr_long  = server_prompt_settings_identity(base, 1);
    require(lr_short.size() == 16 && lr_long.size() == 16 && lr_short != lr_long,
            "LongRoPE short and long factor selections must produce distinct settings hashes");

    common_params with_cvec = base;
    with_cvec.control_vectors.push_back({ 1.0f, "vec.gguf" });
    with_cvec.control_vector_identity = "0123456789abcdef";
    const std::string cvec_a = server_prompt_settings_identity(with_cvec, -1);
    with_cvec.control_vector_identity = "fedcba9876543210";
    const std::string cvec_b = server_prompt_settings_identity(with_cvec, -1);
    require(cvec_a.size() == 16 && cvec_b.size() == 16 && cvec_a != cvec_b,
            "distinct applied control vectors must produce distinct settings hashes");

    {
        scoped_env_var rot_off("LLAMA_ATTN_ROT_DISABLE", "1");
        require(server_prompt_settings_identity(base, -1).empty(),
                "LLAMA_ATTN_ROT_DISABLE must not affect unquantized F16 KV settings identity");
        common_params q8 = base;
        q8.cache_type_k = GGML_TYPE_Q8_0;
        require(server_prompt_settings_identity(q8, -1).size() == 16,
                "LLAMA_ATTN_ROT_DISABLE must alter settings identity for quantized KV caches");
    }
}

static void test_prefix_dir_mtp_compatibility() {
    const auto dir = fresh_dir("chelaserver-test-prefix-dir-mtp");
    const std::string base = "prefix-cache 1|100:aaaaaaaaaaaaaaaa|qwen4exp 35B Q4_K";
    const std::string mtp_a = base + "|mtp=200:bbbbbbbbbbbbbbbb";
    const std::string mtp_b = base + "|mtp=300:cccccccccccccccc";

    write_prompt_file((dir / "base.prompt").string(), base + "|build 1|adapter-cache=1",
                      { 1, 2, 3, 4 }, 64);
    write_prompt_file((dir / "mtp_a.prompt").string(), mtp_a + "|build 1|adapter-cache=1",
                      { 1, 2, 3, 4, 5, 6 }, 64);
    write_prompt_file((dir / "other.prompt").string(),
                      "prefix-cache 1|999:dddddddddddddddd|qwen4exp 35B Q4_K|mtp=200:bbbbbbbbbbbbbbbb|build 1|adapter-cache=1",
                      { 1, 2, 3, 4, 5, 6, 7 }, 64);
    write_prompt_file((dir / "empty_mtp.prompt").string(), base + "|mtp=|build 1|adapter-cache=1",
                      { 1, 2, 3, 4, 5 }, 64);

    // Base server (no MTP) accepts both base-only and MTP prefix caches for the same base model.
    {
        server_prompt_cache cache(1, 0);
        cache.use_prefix_dir(dir.string(), base);
        bool saw_base = false, saw_mtp = false, saw_other = false;
        for (const auto & s : cache.states) {
            saw_base  |= s.file == (dir / "base.prompt").string();
            saw_mtp   |= s.file == (dir / "mtp_a.prompt").string();
            saw_other |= s.file == (dir / "other.prompt").string();
        }
        require(saw_base && saw_mtp && !saw_other,
                "non-MTP server accepts both base and MTP prefix caches of its model only");
    }

    // MTP server with same MTP file accepts MTP prefix cache and rejects non-MTP and malformed files.
    {
        server_prompt_cache cache(1, 0);
        cache.use_prefix_dir(dir.string(), mtp_a);
        require(cache.states.size() == 1 && cache.states.front().file == (dir / "mtp_a.prompt").string(),
                "MTP server accepts matching MTP prefix cache and rejects non-MTP files");
    }

    // MTP server with a different MTP quantization for the same base model also reuses the MTP prefix cache.
    {
        server_prompt_cache cache(1, 0);
        cache.use_prefix_dir(dir.string(), mtp_b);
        require(cache.states.size() == 1 && cache.states.front().file == (dir / "mtp_a.prompt").string(),
                "MTP server accepts MTP prefix cache made with another MTP quant of the same base model");
    }

    // Writable prompt cache stays strict on the exact MTP head (while allowing compatible engine builds).
    {
        const auto wdir = fresh_dir("chelaserver-test-writable-mtp");
        write_prompt_file((wdir / "mtp_a.prompt").string(), mtp_a + "|build 1|adapter-cache=1",
                          { 1, 2, 3 }, 64);
        server_prompt_cache cache(4, 0);
        cache.use_dir(wdir.string(), mtp_b + "|build 1|adapter-cache=1");
        require(cache.states.empty(), "writable cache requires exact MTP fingerprint match");
        std::filesystem::remove_all(wdir);
    }

    std::filesystem::remove_all(dir);
}

static void test_writable_cross_build_fingerprint() {
    const std::string base      = "prefix-cache 1|100:aaaaaaaaaaaaaaaa|qwen4 35B Q4_K";
    const std::string settings  = "prefix-cache 1|settings=1234567890abcdef|100:aaaaaaaaaaaaaaaa|qwen4 35B Q4_K";
    const std::string other     = "prefix-cache 1|200:bbbbbbbbbbbbbbbb|qwen4 35B Q4_K";
    const std::string mtp_a     = base + "|mtp=300:cccccccccccccccc";
    const std::string mtp_b     = base + "|mtp=400:dddddddddddddddd";
    const std::string build_old = "261204.481-bad24ac4";
    const std::string build_new = "261205.500-9451253a";

    // Portable writable caches reuse across engine builds when model, settings, MTP and provenance match.
    {
        const auto dir = fresh_dir("chelaserver-test-writable-cross-build");
        write_prompt_file((dir / "base_old.prompt").string(), base + "|" + build_old + "|adapter-cache=1",
                          { 1, 2, 3 }, 64);
        write_prompt_file((dir / "lora_old.prompt").string(),
                          base + "|" + build_old + "|adapter-cache=1|lora=0123456789abcdef",
                          { 1, 2, 3, 4 }, 64);
        write_prompt_file((dir / "settings_old.prompt").string(), settings + "|" + build_old + "|adapter-cache=1",
                          { 5, 6, 7 }, 64);
        write_prompt_file((dir / "other_model.prompt").string(), other + "|" + build_old + "|adapter-cache=1",
                          { 8, 9, 10 }, 64);
        write_prompt_file((dir / "mtp_a_old.prompt").string(), mtp_a + "|" + build_old + "|adapter-cache=1",
                          { 11, 12, 13 }, 64);
        write_prompt_file((dir / "legacy_old.prompt").string(), base + "|" + build_old,
                          { 14, 15, 16 }, 64);
        write_prompt_file((dir / "bad_prov.prompt").string(), base + "|" + build_old + "|adapter-cache=0",
                          { 17, 18, 19 }, 64);
        write_prompt_file((dir / "missing_build_mtp.prompt").string(), mtp_a + "|adapter-cache=1",
                          { 20, 21, 22 }, 64);

        {
            server_prompt_cache cache(4, 0);
            cache.use_dir(dir.string(), base + "|" + build_new + "|adapter-cache=1");
            require(cache.states.size() == 2,
                    "cross-build writable cache must keep matching base and LoRA files only");
            require(std::filesystem::exists(dir / "base_old.prompt") &&
                    std::filesystem::exists(dir / "lora_old.prompt"),
                    "matching cross-build files must stay on disk");
            require(!std::filesystem::exists(dir / "settings_old.prompt") &&
                    !std::filesystem::exists(dir / "other_model.prompt") &&
                    !std::filesystem::exists(dir / "mtp_a_old.prompt") &&
                    !std::filesystem::exists(dir / "legacy_old.prompt") &&
                    !std::filesystem::exists(dir / "bad_prov.prompt") &&
                    !std::filesystem::exists(dir / "missing_build_mtp.prompt"),
                    "mismatched settings, model, MTP, legacy, or malformed files must be removed");
            require(server_prompt_cache_testing::contains(cache, make_prompt({ 1, 2, 3 }), COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
                    "cross-build base prompt must stay accessible to base requests");
            auto adapted = make_prompt({ 1, 2, 3, 4 });
            adapted.adapter_key = "0123456789abcdef";
            require(server_prompt_cache_testing::contains(cache, adapted, COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
                    "cross-build LoRA prompt must stay accessible to matching adapter requests");
            require(!server_prompt_cache_testing::contains(cache, make_prompt({ 1, 2, 3, 4 }), COMMON_CONTEXT_SEQ_RM_TYPE_FULL),
                    "cross-build LoRA prompt must remain isolated from base requests");
        }
        std::filesystem::remove_all(dir);
    }

    // Matching exact |mtp=<id> also reuses across builds, while a different MTP head or non-MTP file is rejected.
    {
        const auto dir = fresh_dir("chelaserver-test-writable-cross-build-mtp");
        write_prompt_file((dir / "mtp_a_old.prompt").string(), mtp_a + "|" + build_old + "|adapter-cache=1",
                          { 1, 2, 3 }, 64);
        write_prompt_file((dir / "mtp_b_old.prompt").string(), mtp_b + "|" + build_old + "|adapter-cache=1",
                          { 4, 5, 6 }, 64);
        write_prompt_file((dir / "base_old.prompt").string(), base + "|" + build_old + "|adapter-cache=1",
                          { 7, 8, 9 }, 64);
        {
            server_prompt_cache cache(4, 0);
            cache.use_dir(dir.string(), mtp_a + "|" + build_new + "|adapter-cache=1");
            require(cache.states.size() == 1 && cache.states.front().file == (dir / "mtp_a_old.prompt").string(),
                    "cross-build MTP writable cache must reuse only the exact same MTP head");
        }
        std::filesystem::remove_all(dir);
    }

    // Non-portable (non-GGUF fallback) fingerprints continue to require an exact match.
    {
        const auto dir = fresh_dir("chelaserver-test-writable-nonportable-build");
        write_prompt_file((dir / "fallback.prompt").string(),
                          build_old + "|/model.bin|1234|5678|desc|adapter-cache=1", { 1, 2, 3 }, 64);
        {
            server_prompt_cache cache(4, 0);
            cache.use_dir(dir.string(), build_new + "|/model.bin|1234|5678|desc|adapter-cache=1");
            require(cache.states.empty(), "non-portable fallback fingerprints must still require exact build match");
        }
        std::filesystem::remove_all(dir);
    }
}

static void test_prompt_batches_stop_at_end_toggle() {
    const server_prompt_points points = shared_at(200, 300);
    // With stop_at_end = false (in-batch keep_at for n_end), batches still stop at shared/context prefixes
    // but do NOT split the final 4 tokens into a separate pass.
    auto batches_no_end = [&](int64_t start, int64_t n_prompt, const server_prompt_points & pts, int32_t n_batch) {
        std::vector<int64_t> out;
        for (int64_t done = start; done < n_prompt;) {
            int64_t cur = 0;
            while (done < n_prompt && cur < n_batch) {
                ++done;
                ++cur;
                if (server_prompt_batch_stops(done, n_prompt, pts, n_batch, false, /*stop_at_end=*/false)) {
                    break;
                }
            }
            out.push_back(cur);
        }
        return out;
    };
    require(batches_no_end(0, 461, shared_at(0), 512) == std::vector<int64_t>({ 461 }),
            "stop_at_end=false keeps a 461-token prompt in a single batch");
    require(batches_no_end(0, 461, points, 512) == std::vector<int64_t>({ 200, 100, 161 }),
            "stop_at_end=false still stops at shared/context prefixes but not at n_end");
    // Short prompts (< 68 tokens -> n_end < 64) never split at n_end even with stop_at_end = true.
    require(prompt_batches(0, 66, shared_at(0), 512) == std::vector<int64_t>({ 66 }),
            "prompts with n_end < 64 must not split before the last 4 tokens");
    require(prompt_batches(0, 68, shared_at(0), 512) == std::vector<int64_t>({ 64, 4 }),
            "prompts with n_end == 64 still split when stop_at_end = true");
}

static void test_state_bytes_relaxed_reuse_and_cow_buffer() {
    server_state_bytes_release();
    // 10 MiB block freed, then reused by 8 MiB (within 25%: 10 - 8 <= 8 >> 2 == 2 MiB),
    // while preserving logical size() == 8 MiB and full 10 MiB mapped length on return.
    const size_t len_10 = size_t(10) << 20;
    const size_t len_8  = size_t(8)  << 20;
    const size_t len_6  = size_t(6)  << 20;
    const uint8_t * ptr_10 = nullptr;
    {
        server_state_bytes a(len_10);
        ptr_10 = a.data();
    }
    {
        // 6 MiB is outside 25% of 6 MiB (10 - 6 = 4 > 1.5 MiB): must NOT reuse the 10 MiB block.
        server_state_bytes too_small(len_6);
        require(too_small.data() != ptr_10, "a block >25% larger than requested must not be reused");
    }
    {
        server_state_bytes reused(len_8);
        require(reused.data() == ptr_10, "a spare block within +25% must be reused");
        require(reused.size() == len_8, "reused spare block must preserve logical size()");
    }
    {
        // Returning the 8 MiB vector must put the full 10 MiB block back so 10 MiB reuses it again.
        server_state_bytes full_again(len_10);
        require(full_again.data() == ptr_10, "returning a partially-used spare must keep its full mapped length");
    }
    require(server_state_bytes_release() >= len_10 + len_6, "release must unmap all relaxed spare blocks");
    require(server_state_bytes_release() == 0, "no spares left after release");

    // Copy-on-write server_state_buffer: copy is O(1) shared, mutation detaches cleanly.
    server_state_buffer buf1;
    buf1 = { 1, 2, 3, 4 };
    server_state_buffer buf2 = buf1;
    require(buf1.cdata() == buf2.cdata(), "copying server_state_buffer must share underlying storage");
    require(buf1.size() == 4 && buf2.size() == 4, "shared buffer size must match");
    buf2.data()[0] = 99;
    require(buf1.cdata() != buf2.cdata(), "mutable data() access must detach shared buffer");
    require(buf1.cdata()[0] == 1 && buf2.cdata()[0] == 99, "detaching must preserve original contents");

    // server_prompt::clone() shares checkpoint buffers without deep copying.
    server_prompt p = make_prompt({ 1, 2, 3, 4 });
    add_checkpoint(p, 2);
    server_prompt p_copy = p.clone();
    require(p_copy.checkpoints.size() == 1 &&
            p_copy.checkpoints.front().data.cdata() == p.checkpoints.front().data.cdata(),
            "server_prompt::clone() must share checkpoint buffers zero-copy");
}

static void test_moved_rows_are_not_saved() {
    server_prompt moved = make_prompt({ 1, 2, 3, 4 });
    moved.n_in_place = 2;
    require(!moved.rows_in_place(), "n_in_place < n_tokens marks rows as moved");
    server_prompt_cache cache(4, 0);
    cache.save(moved, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART);
    require(cache.states.empty(), "states with moved rows must never be saved to the prompt cache");

    moved.n_in_place = 4;
    require(moved.rows_in_place(), "n_in_place >= n_tokens means all rows are in place");
}

static void test_async_disk_write_prefill_pause() {
    const auto count_ext = [](const std::filesystem::path & d, const char * ext) {
        size_t n = 0;
        for (const auto & e : std::filesystem::directory_iterator(d)) {
            if (e.path().extension() == ext) {
                ++n;
            }
        }
        return n;
    };
    const auto wait_until = [](auto && pred, int timeout_ms = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!pred()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    };
    const auto make_buf = [](size_t n, uint8_t fill) {
        server_state_bytes raw(n, fill);
        return server_state_buffer(std::move(raw));
    };
    const std::string fp = "prefix-cache 1|pause-test-model|build 1|adapter-cache=1";

    // 1) Pause holds async disk flush off disk while keeping live RAM entry intact; nested refcounts
    //    stay paused until balanced, extra end_prefill_pause() does not underflow, and multi-chunk
    //    (> 4 MiB) payloads flush byte-exact on resume.
    {
        const auto dir = fresh_dir("chelaserver-test-prefill-pause-basic");
        const size_t large_size = (size_t(5) << 20) + 123;
        std::string expected_file;
        {
            server_prompt_cache cache(32, 0);
            cache.use_dir(dir.string(), fp);

            // Extra end_prefill_pause() at count 0 must not underflow.
            cache.end_prefill_pause();

            cache.begin_prefill_pause();
            server_prompt p = make_prompt({ 10, 20, 30, 40 });
            add_checkpoint_with_bounds(p, 1, 2, 0x33);
            const server_state_buffer staged = make_buf(large_size, 0x5a);
            require(cache.save(p, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                               /*with_kept=*/false, /*async_disk=*/true, &staged),
                    "paused async disk save must succeed");
            require(cache.has_cached(p, COMMON_CONTEXT_SEQ_RM_TYPE_PART),
                    "paused async disk entry must remain immediately visible in RAM index");
            require(cache.states.size() == 1 && cache.states.front().pending_write_id != 0 &&
                    cache.states.front().data.size() == large_size &&
                    cache.states.front().data.cdata()[0] == 0x5a &&
                    cache.states.front().data.cdata()[large_size - 1] == 0x5a &&
                    cache.states.front().checkpoints.size() == 1 &&
                    cache.states.front().checkpoints.front().data == server_state_bytes{ 0x33 },
                    "paused async entry must preserve immutable RAM state and checkpoint bytes");
            expected_file = cache.states.front().file;

            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            require(count_ext(dir, ".prompt") == 0 && count_ext(dir, ".tmp") == 0,
                    "paused async write must not create .prompt or .tmp files on disk");
            require(server_prompt_cache_testing::pending_write_count(cache) == 1,
                    "pending write must remain queued while paused");

            // Nested pause: begin + end must keep writer paused.
            cache.begin_prefill_pause();
            cache.end_prefill_pause();
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            require(count_ext(dir, ".prompt") == 0 && count_ext(dir, ".tmp") == 0,
                    "writer must remain paused while nested prefill refcount is non-zero");

            // Balanced final end_prefill_pause() resumes writer and finalizes file promptly.
            cache.end_prefill_pause();
            require(wait_until([&]() { return server_prompt_cache_testing::pending_write_count(cache) == 0; }),
                    "pending write must flush promptly after final end_prefill_pause");
            require(count_ext(dir, ".prompt") == 1 && count_ext(dir, ".tmp") == 0,
                    "resumed async write must finalize .prompt with no leftover .tmp");
            require(cache.states.size() == 1 && cache.states.front().pending_write_id == 0 &&
                    cache.states.front().data.empty(),
                    "completed async entry must clear in-RAM buffer after resume");
        }
        {
            server_prompt_cache reloaded(32, 0);
            reloaded.use_dir(dir.string(), fp);
            require(reloaded.states.size() == 1 && reloaded.states.front().file == expected_file &&
                    reloaded.states.front().file_data_size == large_size,
                    "reloaded multi-chunk .prompt file must match saved state size");
            const auto tail = read_bytes(expected_file,
                    reloaded.states.front().file_data_offset + large_size - 16, 16);
            require(tail == std::vector<uint8_t>(16, 0x5a),
                    "reloaded multi-chunk .prompt payload bytes must match");
        }
        std::filesystem::remove_all(dir);
    }

    // 2) flush_pending_writes() overrides active pause without deadlocking, and pause remains
    //    in effect for subsequent async saves afterwards.
    {
        const auto dir = fresh_dir("chelaserver-test-prefill-pause-flush");
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), fp);
        cache.begin_prefill_pause();

        server_prompt p1 = make_prompt({ 1, 2, 3, 4 });
        const server_state_buffer s1 = make_buf(128, 0x11);
        require(cache.save(p1, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           /*with_kept=*/false, /*async_disk=*/true, &s1),
                "first paused save must succeed");
        cache.flush_pending_writes();
        require(count_ext(dir, ".prompt") == 1 && count_ext(dir, ".tmp") == 0 &&
                server_prompt_cache_testing::pending_write_count(cache) == 0,
                "flush_pending_writes must override active prefill pause");

        server_prompt p2 = make_prompt({ 5, 6, 7, 8 });
        const server_state_buffer s2 = make_buf(128, 0x22);
        require(cache.save(p2, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           /*with_kept=*/false, /*async_disk=*/true, &s2),
                "second paused save must succeed");
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        require(count_ext(dir, ".prompt") == 1 && count_ext(dir, ".tmp") == 0 &&
                server_prompt_cache_testing::pending_write_count(cache) == 1,
                "prefill pause must still apply after flush_pending_writes returns");
        cache.end_prefill_pause();
        cache.flush_pending_writes();
        require(count_ext(dir, ".prompt") == 2, "second save must flush after end_prefill_pause");
        std::filesystem::remove_all(dir);
    }

    // 3) Destroying server_prompt_cache while paused drains pending writes without deadlocking.
    {
        const auto dir = fresh_dir("chelaserver-test-prefill-pause-dtor");
        {
            server_prompt_cache cache(4, 0);
            cache.use_dir(dir.string(), fp);
            cache.begin_prefill_pause();

            server_prompt p = make_prompt({ 9, 8, 7, 6 });
            const server_state_buffer s = make_buf(256, 0x44);
            require(cache.save(p, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                               /*with_kept=*/false, /*async_disk=*/true, &s),
                    "save before paused destruction must succeed");
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            require(count_ext(dir, ".prompt") == 0, "file must still be deferred before destruction");
            // Intentionally leave prefill pause active across ~server_prompt_cache().
        }
        require(count_ext(dir, ".prompt") == 1 && count_ext(dir, ".tmp") == 0,
                "destructor must override active prefill pause and complete pending write");
        std::filesystem::remove_all(dir);
    }

    // 4) Abandoning/evicting a queued job while paused frees it immediately without flushing
    //    surviving paused jobs or leaving stray files.
    {
        const auto dir = fresh_dir("chelaserver-test-prefill-pause-abandon");
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), fp);
        cache.begin_prefill_pause();

        server_prompt p1 = make_prompt({ 1, 2, 3, 4 });
        p1.n_conversation = 2;
        const server_state_buffer s1 = make_buf(300, 0x61);
        require(cache.save(p1, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           /*with_kept=*/false, /*async_disk=*/true, &s1),
                "initial conversation save must succeed");

        // Supersede p1 with longer p2 while paused: p1's pending write must be dropped immediately.
        server_prompt p2 = make_prompt({ 1, 2, 3, 4, 5, 6 });
        p2.n_conversation = 2;
        const server_state_buffer s2 = make_buf(180, 0x62);
        require(cache.save(p2, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           /*with_kept=*/false, /*async_disk=*/true, &s2),
                "superseding conversation save must succeed");
        require(wait_until([&]() {
                    return server_prompt_cache_testing::pending_write_count(cache) == 1 &&
                           server_prompt_cache_testing::pending_write_bytes(cache) == 180;
                }),
                "superseded pending job must be reclaimed immediately even while paused");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        require(count_ext(dir, ".prompt") == 0 && count_ext(dir, ".tmp") == 0,
                "surviving paused job must remain deferred after reclaiming superseded job");

        // Save unrelated p3 and evict p2 via update() while paused: p2 must also be reclaimed immediately.
        server_prompt p3 = make_prompt({ 90, 91, 92, 93 });
        const server_state_buffer s3 = make_buf(96, 0x63);
        require(cache.save(p3, true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           /*with_kept=*/false, /*async_disk=*/true, &s3),
                "unrelated save must succeed");
        cache.limit_size = 1;
        cache.update(); // evicts p2, keeping p3
        require(wait_until([&]() {
                    return server_prompt_cache_testing::pending_write_count(cache) == 1 &&
                           server_prompt_cache_testing::pending_write_bytes(cache) == 96;
                }),
                "evicted pending job must be reclaimed immediately even while paused");
        require(count_ext(dir, ".prompt") == 0 && count_ext(dir, ".tmp") == 0,
                "no .prompt or .tmp files may be created for evicted or still-paused jobs");

        cache.end_prefill_pause();
        cache.flush_pending_writes();
        require(count_ext(dir, ".prompt") == 1 && count_ext(dir, ".tmp") == 0 &&
                cache.states.size() == 1 && cache.states.front().file_data_size == 96,
                "only surviving entry must be written on resume");
        std::filesystem::remove_all(dir);
    }

    // 5) Safety-cap bypass: both pending RAM byte cap and pending job-count cap drain oldest
    //    jobs while paused until back under limits, then resume pausing.
    {
        const auto dir = fresh_dir("chelaserver-test-prefill-pause-caps");
        server_prompt_cache cache(4, 0);
        cache.use_dir(dir.string(), fp);
        cache.begin_prefill_pause();

        // Byte cap = 256 bytes, job cap = 4.
        server_prompt_cache_testing::set_prefill_pause_limits(cache, 256, 4);
        const server_state_buffer b1 = make_buf(128, 0x71);
        const server_state_buffer b2 = make_buf(200, 0x72);
        require(cache.save(make_prompt({ 11, 12 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &b1),
                "under-cap save must succeed");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(count_ext(dir, ".prompt") == 0 &&
                server_prompt_cache_testing::pending_write_count(cache) == 1,
                "save within byte cap must remain paused");

        // Total 128 + 200 = 328 > 256 -> drains oldest (128), then re-pauses with 200 <= 256.
        require(cache.save(make_prompt({ 13, 14 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &b2),
                "over-byte-cap save must succeed");
        require(wait_until([&]() {
                    return count_ext(dir, ".prompt") == 1 &&
                           server_prompt_cache_testing::pending_write_count(cache) == 1 &&
                           server_prompt_cache_testing::pending_write_bytes(cache) == 200;
                }),
                "exceeding byte cap must flush oldest job while paused and keep remainder queued");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(count_ext(dir, ".prompt") == 1 &&
                server_prompt_cache_testing::pending_write_count(cache) == 1,
                "remaining job back under byte cap must stay paused");

        // Single oversized job (300 > 256) drains both queued jobs immediately.
        const server_state_buffer b3 = make_buf(300, 0x73);
        require(cache.save(make_prompt({ 15, 16 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &b3),
                "oversized save must succeed");
        require(wait_until([&]() {
                    return count_ext(dir, ".prompt") == 3 &&
                           server_prompt_cache_testing::pending_write_count(cache) == 0;
                }),
                "single job larger than byte cap must bypass prefill pause immediately");

        // Job-count cap = 2 with ample byte cap: 2 jobs stay paused, 3rd drains oldest back to 2.
        server_prompt_cache_testing::set_prefill_pause_limits(cache, size_t(1) << 20, 2);
        const server_state_buffer j1 = make_buf(32, 0x81);
        const server_state_buffer j2 = make_buf(40, 0x82);
        const server_state_buffer j3 = make_buf(48, 0x83);
        require(cache.save(make_prompt({ 21, 22 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &j1) &&
                cache.save(make_prompt({ 23, 24 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &j2),
                "two small paused saves must succeed");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(count_ext(dir, ".prompt") == 3 &&
                server_prompt_cache_testing::pending_write_count(cache) == 2,
                "up to max_jobs pending writes must remain paused");
        require(cache.save(make_prompt({ 25, 26 }), true, nullptr, 0, COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                           false, true, &j3),
                "third small paused save must succeed");
        require(wait_until([&]() {
                    return count_ext(dir, ".prompt") == 4 &&
                           server_prompt_cache_testing::pending_write_count(cache) == 2 &&
                           server_prompt_cache_testing::pending_write_bytes(cache) == 88;
                }),
                "exceeding max_jobs must flush oldest job while keeping newest two paused");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(count_ext(dir, ".prompt") == 4 &&
                server_prompt_cache_testing::pending_write_count(cache) == 2,
                "newest two jobs back within max_jobs must stay paused");

        cache.end_prefill_pause();
        cache.flush_pending_writes();
        require(count_ext(dir, ".prompt") == 6 && count_ext(dir, ".tmp") == 0,
                "all remaining paused writes must finalize after resume");
        std::filesystem::remove_all(dir);
    }

    server_state_bytes_release();
}

int main() {
    for (bool multimodal : { false, true }) {
        const llama_tokens text = { 1, 2, 3 };
        const server_tokens plain(text, multimodal);
        const auto * disk_tokens = plain.get_tokens_if_text_only();
        require(disk_tokens && *disk_tokens == text, "text must be cacheable in either slot");
        const server_tokens media(llama_tokens{ 1, LLAMA_TOKEN_NULL }, multimodal);
        require(!media.get_tokens_if_text_only(), "media placeholders cannot identify an image on disk");
    }

    test_prefix_dir_takes_only_this_models_files();
    test_writable_adapter_fingerprint();
    test_prefix_cache_outlives_the_cache_limits_and_newer_states();
    test_prefix_dir_is_read_again_when_it_changes();
    test_rejected_prefix_versions();
    test_model_identity_ignores_path_and_time();
    test_prompt_batches_stop_at_shared_prefix_and_end();
    test_prompt_batches_stop_at_kept_prefixes_only();
    test_prompt_points();
    test_batches_end_with_the_ubatch_of_a_point();
    test_checkpoints_at_points_are_kept_by_count();
    test_state_bytes_reuse_freed_blocks();
    test_kept_checkpoint_added_to_a_saved_file();
    test_kept_checkpoint_counts_against_the_limit();
    test_kept_checkpoint_skips_a_replaced_file();
    test_kept_checkpoint_keeps_the_shorter_entry();
    test_cache_dir_has_one_owner();
    test_open_file_can_be_removed();
    test_shared_prefix_serves_a_new_conversation();
    test_a_state_that_cannot_roll_back_is_saved_when_left();
    test_find_checkpoint_before_tail_truncation_pos();
    test_oaicompat_chat_streams_reasoning_delta();
    test_oaicompat_chat_final_contains_reasoning();
    test_full_removal_keeps_exact_shorter_without_checkpoint();
    test_memory_refusal_is_local_to_the_request();
    test_adaptive_lookup_compares_reusable_lengths();
    test_full_removal_reuses_longer_checkpoint_for_shorter_prompt();
    test_full_removal_only_removes_obsolete_shorter_with_checkpoint();
    test_settings_identity();
    test_prefix_dir_mtp_compatibility();
    test_writable_cross_build_fingerprint();
    test_prompt_batches_stop_at_end_toggle();
    test_state_bytes_relaxed_reuse_and_cow_buffer();
    test_moved_rows_are_not_saved();
    test_async_disk_write_prefill_pause();

    return 0;
}
