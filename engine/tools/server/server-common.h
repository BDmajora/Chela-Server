#pragma once

#include "common.h"
#include "log.h"
#include "llama.h"
#include "chat.h"
#include "mtmd.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

#include <functional>
#include <string>
#include <vector>
#include <cinttypes>

using json = nlohmann::ordered_json;

#define SLT_INF(slot, fmt, ...) LOG_INF("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_CNT(slot, fmt, ...) LOG_CNT(""                                 fmt,                                                                __VA_ARGS__)
#define SLT_WRN(slot, fmt, ...) LOG_WRN("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_ERR(slot, fmt, ...) LOG_ERR("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define SLT_DBG(slot, fmt, ...) LOG_DBG("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)

#define SRV_INF(fmt, ...) LOG_INF("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)
#define SRV_WRN(fmt, ...) LOG_WRN("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_ERR(fmt, ...) LOG_ERR("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SRV_DBG(fmt, ...) LOG_DBG("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

using raw_buffer = std::vector<uint8_t>;

template <typename T>
static T json_value(const json & body, const std::string & key, const T & default_value) {
    // Fallback null to default value
    if (body.contains(key) && !body.at(key).is_null()) {
        try {
            return body.at(key);
        } catch (NLOHMANN_JSON_NAMESPACE::detail::type_error const & err) {
            LOG_WRN("Wrong type supplied for parameter '%s'. Expected '%s', using default value: %s\n", key.c_str(), json(default_value).type_name(), err.what());
            return default_value;
        }
    } else {
        return default_value;
    }
}

// https://community.openai.com/t/openai-chat-list-of-error-codes-and-types/357791/11
enum error_type {
    ERROR_TYPE_INVALID_REQUEST,
    ERROR_TYPE_AUTHENTICATION,
    ERROR_TYPE_SERVER,
    ERROR_TYPE_NOT_FOUND,
    ERROR_TYPE_PERMISSION,
    ERROR_TYPE_UNAVAILABLE, // custom error
    ERROR_TYPE_NOT_SUPPORTED, // custom error
    ERROR_TYPE_EXCEED_CONTEXT_SIZE, // custom error
    ERROR_TYPE_OUT_OF_MEMORY, // custom error
};

// thin wrapper around common_grammar_trigger with (de)serialization functions
struct server_grammar_trigger {
    common_grammar_trigger value;

    server_grammar_trigger() = default;
    server_grammar_trigger(const common_grammar_trigger & value) : value(value) {}
    server_grammar_trigger(const json & in) {
        value.type = (common_grammar_trigger_type) in.at("type").get<int>();
        value.value = in.at("value").get<std::string>();
        if (value.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            value.token = (llama_token) in.at("token").get<int>();
        }
    }

    json to_json() const {
        json out {
            {"type", (int) value.type},
            {"value", value.value},
        };
        if (value.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            out["token"] = (int) value.token;
        }
        return out;
    }
};

json format_error_response(const std::string & message, const enum error_type type);

//
// random string / id
//

std::string random_string();
std::string gen_chatcmplid();
std::string gen_tool_call_id();

// get a random marker; note: each time the server restarts, the marker will be different
const char * get_media_marker();

//
// lora utils
//

// check whether the given lora set has only aloras activated (empty => false)
bool lora_all_alora(const std::vector<common_adapter_lora_info> & loras);

std::map<int, float> parse_lora_request(const json & data);

bool are_lora_equal(
        const std::vector<common_adapter_lora_info> & l1,
        const std::vector<common_adapter_lora_info> & l2);

// get the ids of all enabled loras
std::vector<size_t> lora_get_enabled_ids(const std::vector<common_adapter_lora_info> & loras);

//
// server_tokens
//

/**
 * server_tokens is a helper to manage the input tokens and image for the server.
 * it is made this way to simplify the logic of KV cache management.
 */
struct server_tokens {
    bool has_mtmd = false;

private: // disallow accessing these members directly, risking out-of-sync

    // map a **start** index in tokens to the image chunk
    // note: the order need to be in-sync with tokens
    std::map<size_t, mtmd::input_chunk_ptr> map_idx_to_media;

    // list of tokens
    //   if the token is LLAMA_TOKEN_NULL, it indicates that this position is occupied by media chunk
    //   otherwise, it is a normal text token
    // note: a non-text chunk can occupy multiple tokens (aka memory cells) in the token list
    // note(2): for M-RoPE, an image can occupy different number of pos; do not assume 1-to-1 mapping tokens <-> pos
    llama_tokens tokens;

    // for ex. with input of 5 text tokens and 2 images (each image occupies 3 tokens and 2 pos):
    //      [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1] [img1]
    // idx  0   1   2   3   4   5      6      7      8      9      10
    // pos  0   1   2   3   4   5      5      5      7      7      7
    // map_idx_to_media will contain: {5, img0}, {8, img1}

public:
    server_tokens() = default;
    ~server_tokens() = default;

    // Prevent copying
    // TODO: server_tokens should be copyable - remove this:
    server_tokens(const server_tokens&) = delete;
    server_tokens& operator=(const server_tokens&) = delete;

    // Allow moving (usually implicitly generated if members are movable)
    server_tokens(server_tokens&&) = default;
    server_tokens& operator=(server_tokens&&) = default;

    // Allow accessing elements using [] operator
    llama_token operator[](size_t index) { return tokens[index]; }
    const llama_token& operator[](size_t index) const { return tokens[index]; }

    server_tokens(mtmd::input_chunks & mtmd_chunks, bool has_mtmd);
    server_tokens(const llama_tokens & tokens, bool has_mtmd);

    // for debugging
    std::string str() const;

    // the next position after n_tokens. if n_tokens < 0, return the next position after all tokens.
    llama_pos pos_next(int64_t n_tokens = -1) const;

    // number of tokens with position < max_pos
    size_t size_up_to_pos(llama_pos max_pos) const;

    const mtmd::input_chunk_ptr & find_chunk(size_t idx) const;

    void push_back(llama_token tok);

    // will create a copy of the chunk if it contains non-text data
    void push_back(const mtmd_input_chunk * chunk);

    // appends server tokens, updates the media map. copies media chunks.
    void push_back(server_tokens & tokens);

    // for compatibility with context shift and prompt truncation
    void insert(const llama_tokens & inp_tokens);

    // for compatibility with speculative decoding, ctx shift, slot save/load
    const llama_tokens & get_tokens() const;

    // Disk prompt files can represent only sequences without media chunks.
    const llama_tokens * get_tokens_if_text_only() const;

    llama_tokens get_text_tokens() const;

    // for compatibility with speculative decoding
    void set_token(llama_pos pos, llama_token id);

    size_t size() const { return tokens.size(); }

    bool empty() const { return tokens.empty(); }

    void clear() {
        map_idx_to_media.clear();
        tokens.clear();
    }

    void keep_first(size_t n);

    std::string detokenize(const llama_context * ctx, bool special) const;

    size_t get_common_prefix(const server_tokens & b) const;

    // make sure all text tokens are within the vocab range
    bool validate(const struct llama_context * ctx) const;

    // encode and decode the image chunk
    int32_t process_chunk(
                llama_context * ctx,
                mtmd_context * mctx,
                size_t idx,
                llama_pos pos,
                int32_t seq_id,
                size_t & n_tokens_out, std::function<bool()> reclaim_kv) const;

    server_tokens clone() const;
};

// A prompt that continues, as text, the cached tokens it shares a prefix with takes their token ids for that text.
// A reply rendered back into the next turn's history can give back other tokens than the ones generated (a text
// does not tokenize back to the tokens it was generated as), so the prompt parts from the cache inside the reply;
// the cached ids are the ones the model produced for that text, and their KV is what it computed. From where the
// token ids part, the prompt's tokens that spell exactly the text of the cached ones up to a boundary where both
// end a token are replaced by those cached ones, up to the furthest such boundary. `piece` gives a token's text,
// or nothing for a token that stands for more than its spelling (a control or user-defined token) or has no text:
// such a token matches only the same id at a boundary of both, so a control token never trades places with its
// literal spelling and no token the prompt lacks is taken. Returns the common prefix of `cached` and `prompt` after.
size_t server_tokens_reuse_text(const llama_tokens & cached, llama_tokens & prompt,
                                const std::function<std::string(llama_token)> & piece);


//
// tokenizer and input processing utils
//

bool json_is_array_of_numbers(const json & data);

// is array having BOTH numbers & strings?
bool json_is_array_of_mixed_numbers_strings(const json & data);

// does array have any individual integers/tokens?
bool json_is_array_and_contains_numbers(const json & data);

// get value by path(key1 / key2)
json json_get_nested_values(const std::vector<std::string> & paths, const json & js);

/**
 * this handles 2 cases:
 * - only string, example: "string"
 * - mixed string and tokens, example: [12, 34, "string", 56, 78]
 */
llama_tokens tokenize_chat_prompt(const llama_vocab * vocab, const json & data, bool add_special = true);

llama_tokens server_prompt_head_tokens(const llama_vocab * vocab, const json & data, size_t n_chars,
        bool add_special = true);
int64_t server_prompt_prefix_tokens(const llama_vocab * vocab, const json & data, const llama_tokens & tokens,
        const char * key, bool add_special = true);

llama_tokens tokenize_mixed(const llama_vocab * vocab, const json & json_prompt, bool add_special, bool parse_special);

// return the last index of character that can form a valid string
// if the last character is potentially cut in half, return the index before the cut
// if validate_utf8(text) == text.size(), then the whole text is valid utf8
size_t validate_utf8(const std::string& text);

// process mtmd prompt, return the server_tokens containing both text tokens and media chunks
server_tokens process_mtmd_prompt(mtmd_context * mctx, std::string prompt, std::vector<raw_buffer> files, const std::vector<llama_tokenize_input_span> & input_spans = {});

/**
 * break the input "prompt" object into multiple prompt if needed, then tokenize them
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 * and multiple prompts (multi-tasks):
 * - "prompt": ["string1", "string2"]
 * - "prompt": ["string1", [12, 34, 56]]
 * - "prompt": [[12, 34, 56], [78, 90, 12]]
 * - "prompt": [[12, 34, "string", 56, 78], [12, 34, 56], { "prompt_string": "string", "multimodal_data": [ "base64" ]}]
 */
std::vector<server_tokens> tokenize_input_prompts(
                                        const llama_vocab * vocab,
                                        mtmd_context * mctx,
                                        const json & json_prompt,
                                        bool add_special,
                                        bool parse_special);

//
// OAI utils
//

// global server parameters for chat formatting / parsing
struct server_chat_params {
    bool use_jinja;
    bool prefill_assistant;
    common_reasoning_format reasoning_format;
    std::map<std::string, std::string> chat_template_kwargs; // mapping key --> json value
    common_chat_templates_ptr tmpls;
    bool allow_image;
    bool allow_audio;
    bool enable_thinking = true;
    int  reasoning_budget = -1;
    std::string reasoning_budget_message;
    std::string reasoning_budget_suffix;
    std::string media_path;
    bool force_pure_content = false;
    std::optional<common_chat_reasoning> reasoning; // what the template offers for thinking, read once at load
};

// used by /completions endpoint
json oaicompat_completion_params_parse(const json & body);

// used by /chat/completions endpoint
// Recent assistant turns as this server generated them (content, reasoning, tool-call arguments). Clients send
// earlier turns back re-serialized, often without the reasoning; oaicompat_chat_params_parse renders the turns it
// recognizes as generated, so the prompt matches the cache and the model sees what it actually wrote. `context` is
// the request's "turn_context" (set by oaicompat_chat_params_parse): the turn is found after the same messages.
void server_turn_memory_record(const common_chat_msg & msg, const std::string & context);

// A chat request field set by the conversion of a Responses request (server_chat_convert_responses_to_chatcmpl): the
// second of its two leading system messages holds the user's context and the first the app's own text, so the
// shared prefix ends with the first. oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_USER_CONTEXT_SYSTEM_MESSAGE = "chelaserver_user_context_system_message";

// A chat request field set with SERVER_USER_CONTEXT_SYSTEM_MESSAGE: the number of characters at the end of the
// user's context that are data the user adds to over time or chooses (the commands approved, the tools deferred, the
// sections of a detail mode), moved there so that the context before them stays the same
// (server_chat_convert_responses_to_chatcmpl). The server keeps a state where they start. oaicompat_chat_params_parse
// reads and removes it, and counts the data again once the identifiers' stand-ins are in it (chelaserver/identifiers.h).
inline constexpr const char * SERVER_USER_CONTEXT_DATA_CHARS = "chelaserver_user_context_data_chars";

// A chat request field set with SERVER_USER_CONTEXT_DATA_CHARS when the data opens with the sections of a detail mode,
// which every user of the mode has: their number of characters, from the data's start (after the blank line before
// it). The user's own data follows them (the skills of the user's own roots, the commands approved, the tools
// deferred, the tools of the user's MCP servers), and the server keeps a state where it starts as well.
// oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_USER_CONTEXT_MODE_DATA_CHARS = "chelaserver_user_context_mode_data_chars";

// A chat request field set by the conversion of a Responses request (server_chat_convert_responses_to_chatcmpl): the
// names of the tools that the request's user context offers as text at its end, with the data there (the tools of the
// MCP servers that not every user of the app has, see chelaserver/app-versions.h). oaicompat_chat_params_parse reads and
// removes it, renders the prompt without them, and builds the grammar and the parser of the reply with every tool.
inline constexpr const char * SERVER_CONTEXT_TOOLS = "chelaserver_context_tools";

// A chat request field set when an app profile matched (chelaserver/app-versions.h): the canonical rendered tool order
// for that app and system, so known tools stay in reference order and new or schema-changed tools move to the end
// (server_order_tools). oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_CANONICAL_TOOLS = "chelaserver_canonical_tools";

// A chat request field set alongside SERVER_CANONICAL_TOOLS: names of non-context tools whose schema contract did not
// match the profile (or that are excluded by per-tool max_version), so server_order_tools places them after all
// matched canonical tools. oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_UNMATCHED_TOOLS = "chelaserver_unmatched_tools";

// A chat request field set by the conversion of a Responses request (server_chat_convert_responses_to_chatcmpl): the
// names of its custom tools as the prompt offers them, each a function of the one string argument "input".
// oaicompat_chat_params_parse offers them after the other tools (server_order_tools) and passes the field on; the task
// keeps it (task_params::custom_tools), and the Responses output calls these tools with custom_tool_call items.
inline constexpr const char * SERVER_CUSTOM_TOOLS = "chelaserver_custom_tools";

// A chat request field set by the conversion of a Responses request whose tools hold Codex's code-mode exec
// (chelaserver/code-mode.h): {"exec": <exec as the prompt would name it>, "tools": {<a tool exec declares, offered in
// its place>: <whether it takes a string>, ...}}. oaicompat_chat_params_parse offers these tools after the other tools,
// as it does custom tools (server_order_tools), and passes the field on; the task keeps it (task_params::code_mode),
// and the Responses output makes each call of one an exec call (server_code_mode_input).
inline constexpr const char * SERVER_CODE_MODE = "chelaserver_code_mode";

// A chat request field set by the conversion of an Anthropic Messages request (server_chat_convert_anthropic_to_oai):
// the number of characters at the start of the first user message's text (its text parts in order) that are the
// user's context, ahead of the user's own words: the system reminders that open the message and the environment block
// that Claude Code and the Claude desktop app send after it, moved there, up to the date that ends the block when it
// ends with one, which changes each day. Set by the conversion of a Responses request too
// (server_chat_convert_responses_to_chatcmpl): the environment Codex and the ChatGPT desktop app open the
// conversation with, up to the date and the time zone, moved to its end. The server keeps a state there, the context
// prefix.
// oaicompat_chat_params_parse reads and removes it, and counts the characters again once the identifiers' stand-ins
// are in them (chelaserver/identifiers.h).
inline constexpr const char * SERVER_FIRST_USER_CONTEXT_CHARS = "chelaserver_first_user_context_chars";

// A chat request field set with SERVER_FIRST_USER_CONTEXT_CHARS by the conversion of a Claude Code request whose
// working directories went to the user's part of the environment, after the state the server keeps
// (server_chat_convert_anthropic_to_oai): they then keep their place under the home's stand-in, and only the folder
// of Claude Code's memory for the project, in the system prompt, gets the stand-in of a project folder
// (chelaserver/identifiers.h), so a folder beside the working directory is where the model sees it.
// oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_WORKING_DIRECTORIES_AS_IS = "chelaserver_working_directories_as_is";

// A chat request field set with SERVER_FIRST_USER_CONTEXT_CHARS: sorted non-overlapping [offset, length] byte ranges
// inside the first user message's concatenated text (at or after SERVER_FIRST_USER_CONTEXT_CHARS) holding optional
// user-owned context (custom skills, deferred MCP names, CLAUDE.md / gitStatus reminders, user MCP tool text) that
// may be dropped when first-turn prefill exceeds the time budget. oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_FIRST_USER_TRIM_RANGES = "chelaserver_first_user_trim_ranges";

// A chat request flag set when the caller supplied a published prefix digest (X-WiCi-Prefill-Prefix): instructs
// oaicompat_chat_params_parse to record generic splice boundaries (and shown-only tool syntax when context tools are
// separated out). oaicompat_chat_params_parse reads and removes it.
inline constexpr const char * SERVER_PINNED_PREFIX = "chelaserver_pinned_prefix";

json oaicompat_chat_params_parse(
    json & body, /* openai api json semantics */
    const server_chat_params & opt,
    std::vector<raw_buffer> & out_files);

// TODO: move it to server-task.cpp
json format_embeddings_response_oaicompat(
    const json & request,
    const std::string & model_name,
    const json & embeddings,
    bool use_base64 = false);

// TODO: move it to server-task.cpp
json format_response_rerank(
        const json & request,
        const std::string & model_name,
        const json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n);

//
// other utils
//

// The n most likely tokens with their probabilities, most likely first, and the probability of `token` (left as it is
// when the token has no logit): what a softmax over every logit in descending order gives them, bit for bit.
std::vector<llama_token_data> get_token_probabilities(llama_context * ctx, int idx, size_t n, llama_token token,
                                                      float & token_p);

std::string safe_json_to_str(const json & data);

std::string tokens_to_str(llama_context * ctx, const llama_tokens & tokens);
std::string tokens_to_str(const llama_vocab * vocab, const llama_tokens & tokens);

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context * ctx, const llama_token token);

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string format_oai_sse(const json & data);

std::string format_oai_resp_sse(const json & data);

// format Anthropic-style SSE with event types
std::string format_anthropic_sse(const json & data);

bool is_valid_utf8(const std::string & str);

//
// formatting output responses
// TODO: move these to server-task.cpp
//

llama_tokens format_prompt_infill(
        const llama_vocab * vocab,
        const json & input_prefix,
        const json & input_suffix,
        const json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const llama_tokens & tokens_prompt);

// format rerank task: [BOS]query[EOS][SEP]doc[EOS].
server_tokens format_prompt_rerank(
        const struct llama_model * model,
        const struct llama_vocab * vocab,
        mtmd_context * mctx,
        const std::string & query,
        const std::string & doc);
