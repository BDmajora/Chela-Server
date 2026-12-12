#include "common.h"
#include "download.h"
#include "log.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "chat.h"
#include "base64.hpp"

#include "server-common.h"
#include "chelaserver/identifiers.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <deque>
#include <list>
#include <mutex>
#include <optional>
#include <random>
#include <unordered_map>
#include <sstream>
#include <fstream>

json format_error_response(const std::string & message, const enum error_type type) {
    std::string type_str;
    int code = 500;
    switch (type) {
        case ERROR_TYPE_INVALID_REQUEST:
            type_str = "invalid_request_error";
            code = 400;
            break;
        case ERROR_TYPE_AUTHENTICATION:
            type_str = "authentication_error";
            code = 401;
            break;
        case ERROR_TYPE_NOT_FOUND:
            type_str = "not_found_error";
            code = 404;
            break;
        case ERROR_TYPE_SERVER:
            type_str = "server_error";
            code = 500;
            break;
        case ERROR_TYPE_PERMISSION:
            type_str = "permission_error";
            code = 403;
            break;
        case ERROR_TYPE_NOT_SUPPORTED:
            type_str = "not_supported_error";
            code = 501;
            break;
        case ERROR_TYPE_UNAVAILABLE:
            type_str = "unavailable_error";
            code = 503;
            break;
        case ERROR_TYPE_EXCEED_CONTEXT_SIZE:
            type_str = "exceed_context_size_error";
            code = 400;
            break;
        case ERROR_TYPE_OUT_OF_MEMORY:
            // the server runs on: a shorter prompt, or the same one with more memory free, may work
            type_str = "out_of_memory_error";
            code = 500;
            break;
    }
    return json {
        {"code", code},
        {"message", message},
        {"type", type_str},
    };
}

//
// random string / id
//

std::string random_string() {
    static const std::string str("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");

    std::random_device rd;
    std::mt19937 generator(rd());

    std::string result(32, ' ');

    for (int i = 0; i < 32; ++i) {
        result[i] = str[generator() % str.size()];
    }

    return result;
}

std::string gen_chatcmplid() {
    return "chatcmpl-" + random_string();
}

std::string gen_tool_call_id() {
    return random_string();
}

const char * get_media_marker() {
    static const std::string marker = []() {
        // allow user to pin a reproducible marker via env var
        const char * env = getenv("LLAMA_MEDIA_MARKER");
        if (env && env[0] != '\0') {
            return std::string(env);
        }
        return std::string("<__media_") + random_string() + "__>";
    }();
    return marker.c_str();
}

//
// lora utils
//

bool lora_all_alora(const std::vector<common_adapter_lora_info> & loras) {
    bool found_alora = false;
    for (const auto & lora : loras) {
        if (lora.scale != 0) {
            if (llama_adapter_get_alora_n_invocation_tokens(lora.ptr) == 0) {
                return false;
            }
            found_alora = true;
        }
    }
    return found_alora;
}

std::map<int, float> parse_lora_request(const json & data) {
    std::map<int, float> lora;

    // set value
    for (const auto & entry : data) {
        int id      = json_value(entry, "id", -1);
        float scale = json_value(entry, "scale", 0.0f);
        lora[id] = scale;
    }

    return lora;
}

bool are_lora_equal(
        const std::vector<common_adapter_lora_info> & l1,
        const std::vector<common_adapter_lora_info> & l2) {
    if (l1.size() != l2.size()) {
        return false;
    }
    for (size_t i = 0; i < l1.size(); ++i) {
        // we don't check lora.path to reduce the time complexity
        if (l1[i].scale != l2[i].scale || l1[i].ptr != l2[i].ptr) {
            return false;
        }
    }
    return true;
}

std::vector<size_t> lora_get_enabled_ids(const std::vector<common_adapter_lora_info> & loras) {
    std::vector<size_t> enabled_ids;
    for (size_t i = 0; i < loras.size(); ++i) {
        if (loras[i].scale > 0) {
            enabled_ids.push_back(i);
        }
    }
    return enabled_ids;
}

//
// base64 utils (TODO: use the base64::decode from base64.hpp)
//

static const std::string base64_chars =
             "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "abcdefghijklmnopqrstuvwxyz"
             "0123456789+/";

static inline bool is_base64(uint8_t c) {
    return (isalnum(c) || (c == '+') || (c == '/'));
}

static inline raw_buffer base64_decode(const std::string & encoded_string) {
    int i = 0;
    int j = 0;
    int in_ = 0;

    int in_len = encoded_string.size();

    uint8_t char_array_4[4];
    uint8_t char_array_3[3];

    raw_buffer ret;

    while (in_len-- && (encoded_string[in_] != '=') && is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_]; in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++) {
                char_array_4[i] = base64_chars.find(char_array_4[i]);
            }

            char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

            for (i = 0; (i < 3); i++) {
                ret.push_back(char_array_3[i]);
            }

            i = 0;
        }
    }

    if (i) {
        for (j = i; j < 4; j++) {
            char_array_4[j] = 0;
        }

        for (j = 0; j < 4; j++) {
            char_array_4[j] = base64_chars.find(char_array_4[j]);
        }

        char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

        for (j = 0; j < i - 1; j++) {
            ret.push_back(char_array_3[j]);
        }
    }

    return ret;
}

//
// server_tokens implementation
//

server_tokens::server_tokens(mtmd::input_chunks & mtmd_chunks, bool has_mtmd) : has_mtmd(has_mtmd) {
    for (size_t i = 0; i < mtmd_chunks.size(); ++i) {
        push_back(mtmd_chunks[i]);
    }
}

server_tokens::server_tokens(const llama_tokens & tokens, bool has_mtmd) : has_mtmd(has_mtmd), tokens(tokens) {
}

llama_pos server_tokens::pos_next(int64_t n_tokens) const {
    if (!has_mtmd) {
        if (n_tokens < 0) {
            return tokens.size();
        }

        return n_tokens;
    }

    if (n_tokens < 0) {
        llama_pos res = tokens.size();

        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ++it) {
            const auto & chunk = it->second;
            res += mtmd_input_chunk_get_n_pos(chunk.get()) - mtmd_input_chunk_get_n_tokens(chunk.get());
        }

        return res;
    }

    int64_t idx = 0;
    llama_pos pos = 0;

    GGML_ASSERT(n_tokens <= (int64_t)tokens.size());

    while (idx < n_tokens) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }
    }

    return pos;
}

size_t server_tokens::size_up_to_pos(llama_pos max_pos) const {
    if (!has_mtmd) {
        return std::min((size_t)max_pos, tokens.size());
    }

    size_t idx = 0;
    llama_pos pos = 0;

    while (idx < tokens.size()) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }

        if (pos >= max_pos) {
            break;
        }
    }

    return idx;
}

std::string server_tokens::str() const {
    std::ostringstream oss;
    oss << "tokens: ";
    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        llama_token t = tokens[idx];
        oss << "idx:" << idx << " ";
        if (t == LLAMA_TOKEN_NULL) {
            oss << "<embd> ";
        } else {
            oss << t << " ";
        }
    }
    oss << "\n";
    oss << "image idx: ";
    for (const auto & it : map_idx_to_media) {
        oss << it.first << ", ";
    }
    return oss.str();
}

const mtmd::input_chunk_ptr & server_tokens::find_chunk(size_t idx) const {
    auto it = map_idx_to_media.find(idx);
    if (it != map_idx_to_media.end()) {
        return it->second;
    }
    throw std::runtime_error("Chunk not found");
}

void server_tokens::push_back(llama_token tok) {
    if (tok == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("Invalid token");
    }
    tokens.emplace_back(tok);
}

void server_tokens::push_back(const mtmd_input_chunk * chunk) {
    auto type = mtmd_input_chunk_get_type(chunk);
    if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE || type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        GGML_ASSERT(has_mtmd);
        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        size_t start_idx = tokens.size();
        for (size_t i = 0; i < n_tokens; ++i) {
            tokens.emplace_back(LLAMA_TOKEN_NULL);
        }
        mtmd::input_chunk_ptr new_chunk(mtmd_input_chunk_copy(chunk));
        map_idx_to_media[start_idx] = std::move(new_chunk);
    } else if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n_tokens;
        const auto * text_tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        for (size_t i = 0; i < n_tokens; ++i) {
            push_back(text_tokens[i]);
        }
    } else {
        GGML_ABORT("Invalid chunk type");
    }
}

void server_tokens::push_back(server_tokens & tokens) {
    size_t start_idx = size();
    for (size_t i = 0; i < tokens.size(); i++) {
        push_back(tokens[i]);
    }
    if (tokens.has_mtmd) {
        // Assert if we are copying MTMD chunks to a server_tokens that does not have mtmd.
        // We could also just check, but this will prevent silently dropping MTMD data.
        GGML_ASSERT(has_mtmd);
        for (auto it = tokens.map_idx_to_media.begin(); it != tokens.map_idx_to_media.end(); ) {
            auto * chunk = tokens.map_idx_to_media[it->first].get();
            mtmd::input_chunk_ptr new_chunk(mtmd_input_chunk_copy(chunk));
            map_idx_to_media[start_idx + it->first] = std::move(new_chunk);
        }
    }
}

void server_tokens::insert(const llama_tokens & inp_tokens) {
    tokens.insert(tokens.end(), inp_tokens.begin(), inp_tokens.end());
}

const llama_tokens & server_tokens::get_tokens() const {
    GGML_ASSERT(!has_mtmd);
    return tokens;
}

const llama_tokens * server_tokens::get_tokens_if_text_only() const {
    if (!map_idx_to_media.empty() || std::find(tokens.begin(), tokens.end(), LLAMA_TOKEN_NULL) != tokens.end()) {
        return nullptr;
    }
    return &tokens;
}

llama_tokens server_tokens::get_text_tokens() const {
    llama_tokens res;
    res.reserve(tokens.size());
    for (llama_token t : tokens) {
        if (t != LLAMA_TOKEN_NULL) {
            res.push_back(t);
        }
    }
    return res;
}

void server_tokens::set_token(llama_pos pos, llama_token id) {
    GGML_ASSERT(!has_mtmd); // only allow this if mtmd is disabled
    tokens[pos] = id;
}

void server_tokens::keep_first(size_t n) {
    GGML_ASSERT(n <= tokens.size());
    if (has_mtmd) {
        if (n == tokens.size()) {
            return; // nothing to do
        }
        // we throw an error if we try to remove a token in the middle of an image
        // for ex. with input of 5 text tokens and 2 images:
        //    [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1]
        // n  1   2   3   4   5   6      7      8      9      10
        // allowed to resize      ^                    ^
        // disallowed to resize          ^      ^             ^
        if (n > 0) {
            // make sure we never remove tokens in the middle of an image
            // note that the case where we keep a full image at the end is allowed:
            //   tokens[n - 1] == LLAMA_TOKEN_NULL && tokens[n] != LLAMA_TOKEN_NULL
            if (tokens[n - 1] == LLAMA_TOKEN_NULL && tokens[n] == LLAMA_TOKEN_NULL) {
                find_chunk(n - 1); // will throw an error if the token is not begin-of-chunk
            }
        }
        // remove all image chunks that are not used anymore
        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ) {
            size_t idx = it->first;
            if (idx >= n) {
                it = map_idx_to_media.erase(it);
            } else {
                ++it;
            }
        }
    }
    tokens.resize(n);
}

std::string server_tokens::detokenize(const llama_context * ctx, bool special) const {
    llama_tokens text_tokens;
    text_tokens.reserve(tokens.size());
    for (const auto & t : tokens) {
        if (t != LLAMA_TOKEN_NULL) {
            text_tokens.push_back(t);
        }
    }
    return common_detokenize(ctx, text_tokens, special);
}

size_t server_tokens_reuse_text(const llama_tokens & cached, llama_tokens & prompt,
                                const std::function<std::string(llama_token)> & piece) {
    size_t n = 0;
    while (n < cached.size() && n < prompt.size() && cached[n] == prompt[n]) {
        n++;
    }
    if (n == cached.size() || n == prompt.size()) {
        return n;
    }
    // Both sides from where the ids part. `ahead` is the text one side has spelled beyond the other; where it is
    // empty both end a token, and the furthest such point is kept. A token without text matches only its own id
    // there.
    size_t ic = n, ip = n, n_cached = n, n_prompt = n;
    std::string ahead;
    bool cached_ahead = false;
    while (true) {
        if (ahead.empty()) {
            n_cached = ic;
            n_prompt = ip;
            if (ic == cached.size() || ip == prompt.size()) {
                break;
            }
            const std::string a = piece(cached[ic]), b = piece(prompt[ip]);
            if (a.empty() || b.empty()) {
                if (cached[ic] != prompt[ip]) {
                    break;
                }
                ic++;
                ip++;
                continue;
            }
            const size_t m = std::min(a.size(), b.size());
            if (a.compare(0, m, b, 0, m) != 0) {
                break;
            }
            ic++;
            ip++;
            cached_ahead = a.size() > m;
            ahead = cached_ahead ? a.substr(m) : b.substr(m);
            continue;
        }
        // the side behind spells on: a token that ends inside `ahead` shortens it, one that goes past it leads
        size_t & i = cached_ahead ? ip : ic;
        const llama_tokens & side = cached_ahead ? prompt : cached;
        if (i == side.size()) {
            break;
        }
        const std::string p = piece(side[i]);
        const size_t m = std::min(p.size(), ahead.size());
        if (p.empty() || p.compare(0, m, ahead, 0, m) != 0) {
            break;
        }
        i++;
        if (p.size() > m) {
            ahead = p.substr(m);
            cached_ahead = !cached_ahead;
        } else {
            ahead.erase(0, m);
        }
    }
    if (n_cached == n) {
        return n;
    }
    prompt.erase(prompt.begin() + n, prompt.begin() + n_prompt);
    prompt.insert(prompt.begin() + n, cached.begin() + n, cached.begin() + n_cached);
    return n_cached;
}

size_t server_tokens::get_common_prefix(const server_tokens & b) const {
    const size_t max_idx = std::min(tokens.size(), b.tokens.size());

    if (!has_mtmd) {
        for (size_t i = 0; i < max_idx; ++i) {
            if (tokens[i] == b.tokens[i]) {
                continue;
            }

            return i;
        }

        return max_idx;
    }

    for (size_t i = 0; i < max_idx; ++i) {
        const llama_token ai =   tokens[i];
        const llama_token bi = b.tokens[i];

        if (ai == LLAMA_TOKEN_NULL && bi == LLAMA_TOKEN_NULL) {
            const auto & a_chunk =   find_chunk(i);
            const auto & b_chunk = b.find_chunk(i);

            GGML_ASSERT(a_chunk && b_chunk);

            const std::string id_ai = mtmd_input_chunk_get_id(a_chunk.get());
            const std::string id_bi = mtmd_input_chunk_get_id(b_chunk.get());

            const size_t n_tok_a = mtmd_input_chunk_get_n_tokens(a_chunk.get());
            const size_t n_tok_b = mtmd_input_chunk_get_n_tokens(b_chunk.get());

            if (id_ai == id_bi && n_tok_a == n_tok_b) {
                GGML_ASSERT(n_tok_a > 0 && "Invalid media chunk"); // should never happen
                i += n_tok_a - 1; // will be +1 by the for loop
                continue;
            }

            return i;
        }

        if (ai == bi) {
            continue;
        }

        return i;
    }

    return max_idx; // all tokens are equal
}

bool server_tokens::validate(const struct llama_context * ctx) const {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto & t = tokens[i];
        if (t == LLAMA_TOKEN_NULL) {
            try {
                const auto & chunk = find_chunk(i);
                size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk.get());
                i += n_tokens - 1; // will be +1 by the for loop
            } catch (const std::exception & e) {
                return false;
            }
        } else if (t < 0 || t >= n_vocab) {
            return false;
        }
    }
    return true;
}

int32_t server_tokens::process_chunk(
            llama_context * ctx,
            mtmd_context * mctx,
            size_t idx,
            llama_pos pos,
            int32_t seq_id,
            size_t & n_tokens_out, std::function<bool()> reclaim_kv) const {
    const auto & chunk = find_chunk(idx);
    const char * name = mtmd_input_chunk_get_type(chunk.get()) == MTMD_INPUT_CHUNK_TYPE_IMAGE
                        ? "image" : "audio";
    SRV_INF("processing %s...\n", name);
    int32_t n_batch = llama_n_batch(ctx);
    int64_t t0 = ggml_time_ms();
    llama_pos new_n_past; // unused for now
    int32_t result = mtmd_helper_eval_chunk_single_with_reclaim(mctx, ctx,
        chunk.get(),
        pos,
        seq_id,
        n_batch,
        true, // logits last
        &new_n_past,
        [](void * data) { return (*static_cast<std::function<bool()> *>(data))(); },
        &reclaim_kv);
    SRV_INF("%s processed in %" PRId64 " ms\n", name, ggml_time_ms() - t0);
    if (result != 0) {
        LOG_ERR("mtmd_helper_eval failed with status %d", result);
        n_tokens_out = 0;
        return result;
    }
    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
    return 0;
}

server_tokens server_tokens::clone() const {
    server_tokens res;
    res.has_mtmd = has_mtmd;
    res.tokens   = tokens;
    for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ++it) {
        size_t idx = it->first;
        const mtmd::input_chunk_ptr & chunk = it->second;
        res.map_idx_to_media[idx] = mtmd::input_chunk_ptr(mtmd_input_chunk_copy(chunk.get()));
    }
    return res;
}

//
// tokenizer and input processing utils
//

bool json_is_array_of_numbers(const json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (!e.is_number_integer()) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool json_is_array_of_mixed_numbers_strings(const json & data) {
    bool seen_string = false;
    bool seen_number = false;
    if (data.is_array()) {
        for (const auto & e : data) {
            seen_string |= e.is_string();
            seen_number |= e.is_number_integer();
            if (seen_number && seen_string) {
                return true;
            }
        }
    }
    return false;
}

bool json_is_array_and_contains_numbers(const json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (e.is_number_integer()) {
                return true;
            }
        }
        return false;
    }
    return false;
}

json json_get_nested_values(const std::vector<std::string> & paths, const json & js) {
    json result = json::object();

    for (const std::string & path : paths) {
        json current = js;
        const auto keys = string_split<std::string>(path, /*separator*/ '/');
        bool valid_path = true;
        for (const std::string & k : keys) {
            if (valid_path && current.is_object() && current.contains(k)) {
                current = current[k];
            } else {
                valid_path = false;
            }
        }
        if (valid_path) {
            result[path] = current;
        }
    }
    return result;
}

llama_tokens tokenize_chat_prompt(const llama_vocab * vocab, const json & data, bool add_special) {
    // Legacy fallback is allowed only when there is no special spelling to
    // disambiguate. This keeps clean legacy requests byte-identical.
    for (const auto & item : data.value("chat_untracked_content", json::array())) {
        const auto text = item.get<std::string>();
        if (text.size() > size_t(INT32_MAX)) throw std::invalid_argument("Chat content too large");
        llama_tokenize_input_span span{0, int32_t(text.size())};
        const auto old = common_tokenize(vocab, text, false, true);
        int32_t count = llama_tokenize_with_input_spans(vocab, text.data(), text.size(), nullptr, 0, false, &span, 1);
        if (count == INT32_MIN) throw std::invalid_argument("Invalid chat content");
        llama_tokens plain(size_t(-count));
        count = llama_tokenize_with_input_spans(vocab, text.data(), text.size(), plain.data(), plain.size(), false, &span, 1);
        if (count < 0 || plain != old) {
            throw std::invalid_argument("This legacy template cannot track literal control tokens; enable Jinja");
        }
    }
    const auto & text = data.at("prompt").get_ref<const std::string &>();
    std::vector<llama_tokenize_input_span> spans;
    for (const auto & span : data.at("chat_input_spans")) {
        spans.push_back({span.at(0).get<int32_t>(), span.at(1).get<int32_t>()});
    }
    if (text.size() > size_t(INT32_MAX) || spans.size() > size_t(INT32_MAX)) {
        throw std::invalid_argument("Chat prompt exceeds tokenizer byte limit");
    }
    // Typical prompts fit in half their byte length. Size once and retry with the exact count only when denser.
    llama_tokens tokens(text.size() / 2 + 8);
    const auto tokenize = [&] {
        return llama_tokenize_with_input_spans(vocab, text.data(), int32_t(text.size()),
                tokens.data(), int32_t(tokens.size()), add_special, spans.data(), int32_t(spans.size()));
    };
    int32_t count = tokenize();
    if (count == INT32_MIN) throw std::invalid_argument("Invalid chat input spans");
    if (count < 0) {
        tokens.resize(size_t(-count));
        count = tokenize();
    }
    if (count < 0) throw std::runtime_error("Chat tokenization failed");
    tokens.resize(count);
    return tokens;
}

// The first n_chars of a chat prompt tokenized on their own, as the prompt is (its chat input spans cut there); empty
// if they cannot be.
llama_tokens server_prompt_head_tokens(const llama_vocab * vocab, const json & data, size_t n_chars, bool add_special) {
    const std::string prompt = json_value(data, "prompt", std::string());
    if (n_chars == 0 || n_chars >= prompt.size()) {
        return {};
    }

    json prefix = json::object();
    prefix["prompt"]           = prompt.substr(0, n_chars);
    prefix["chat_input_spans"] = json::array();
    for (const auto & span : data.at("chat_input_spans")) {
        const int64_t offset = span.at(0).get<int64_t>();
        const int64_t length = span.at(1).get<int64_t>();
        if (offset < (int64_t) n_chars) {
            prefix["chat_input_spans"].push_back({offset, std::min<int64_t>(length, (int64_t) n_chars - offset)});
        }
    }

    try {
        return tokenize_chat_prompt(vocab, prefix, add_special);
    } catch (const std::exception &) {
        return {};
    }
}

// The number of tokens of a prompt prefix the chat template reported in `key` ("shared_prefix_chars",
// "context_prefix_chars" or "conversation_prefix_chars", see oaicompat_chat_params_parse), if that prefix tokenizes
// to a prefix of the prompt's tokens; 0 otherwise.
int64_t server_prompt_prefix_tokens(const llama_vocab * vocab, const json & data, const llama_tokens & tokens,
        const char * key, bool add_special) {
    const llama_tokens prefix_tokens = server_prompt_head_tokens(vocab, data, json_value(data, key, (size_t) 0), add_special);
    if (!prefix_tokens.empty() && prefix_tokens.size() < tokens.size() &&
            std::equal(prefix_tokens.begin(), prefix_tokens.end(), tokens.begin())) {
        return (int64_t) prefix_tokens.size();
    }
    return 0;
}

llama_tokens tokenize_mixed(const llama_vocab * vocab, const json & json_prompt, bool add_special, bool parse_special) {
    // If `add_bos` is true, we only add BOS, when json_prompt is a string,
    // or the first element of the json_prompt array is a string.
    llama_tokens prompt_tokens;

    if (json_prompt.is_array()) {
        bool first = true;
        for (const auto & p : json_prompt) {
            if (p.is_string()) {
                auto s = p.template get<std::string>();

                llama_tokens p;
                if (first) {
                    p = common_tokenize(vocab, s, add_special, parse_special);
                    first = false;
                } else {
                    p = common_tokenize(vocab, s, false, parse_special);
                }

                prompt_tokens.insert(prompt_tokens.end(), p.begin(), p.end());
            } else {
                if (first) {
                    first = false;
                }

                prompt_tokens.push_back(p.template get<llama_token>());
            }
        }
    } else {
        auto s = json_prompt.template get<std::string>();
        prompt_tokens = common_tokenize(vocab, s, add_special, parse_special);
    }

    return prompt_tokens;
}

size_t validate_utf8(const std::string& text) {
    size_t len = text.size();
    if (len == 0) return 0;

    // Check the last few bytes to see if a multi-byte character is cut off
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        unsigned char c = text[len - i];
        // Check for start of a multi-byte sequence from the end
        if ((c & 0xE0) == 0xC0) {
            // 2-byte character start: 110xxxxx
            // Needs at least 2 bytes
            if (i < 2) return len - i;
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte character start: 1110xxxx
            // Needs at least 3 bytes
            if (i < 3) return len - i;
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte character start: 11110xxx
            // Needs at least 4 bytes
            if (i < 4) return len - i;
        }
    }

    // If no cut-off multi-byte character is found, return full length
    return len;
}

// Computes FNV-1a hash of the data
static std::string fnv_hash(const uint8_t * data, size_t len) {
    const uint64_t fnv_prime = 0x100000001b3ULL;
    uint64_t hash = 0xcbf29ce484222325ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return std::to_string(hash);
}

server_tokens process_mtmd_prompt(mtmd_context * mctx, std::string prompt, std::vector<raw_buffer> files,
        const std::vector<llama_tokenize_input_span> & input_spans) {
    mtmd::bitmaps bitmaps;
    for (auto & file : files) {
        mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size()));
        if (!bmp.ptr) {
            throw std::runtime_error("Failed to load image or audio file");
        }
        // calculate bitmap hash (for KV caching)
        std::string hash = fnv_hash(bmp.data(), bmp.n_bytes());
        bmp.set_id(hash.c_str());
        bitmaps.entries.push_back(std::move(bmp));
    }
    // process prompt
    std::vector<server_tokens> inputs;
    // multimodal
    mtmd_input_text inp_txt = {
        prompt.c_str(),
        /* add_special */   true,
        /* parse_special */ true,
    };
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    auto bitmaps_c_ptr = bitmaps.c_ptr();
    int32_t tokenized = mtmd_tokenize_with_input_spans(mctx,
                                      chunks.ptr.get(),
                                      &inp_txt,
                                      bitmaps_c_ptr.data(),
                                      bitmaps_c_ptr.size(), input_spans.data(), input_spans.size());
    if (tokenized != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    bool has_media = false;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            has_media = true;
            break;
        }
    }
    auto result = server_tokens(chunks, has_media);
    return result;
}

/**
 * break the input "prompt" object into multiple prompt if needed, then tokenize them
 * use tokenize_input_prompts() if the input could be an array.
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 */
static server_tokens tokenize_input_subprompt(const llama_vocab * vocab, mtmd_context * mctx, const json & json_prompt, bool add_special, bool parse_special) {
    constexpr char JSON_STRING_PROMPT_KEY[] = "prompt_string";
    constexpr char JSON_MTMD_DATA_KEY[] = "multimodal_data";
    const bool has_mtmd = mctx != nullptr;
    if (json_prompt.is_string() || json_is_array_of_mixed_numbers_strings(json_prompt)) {
        // string or mixed
        llama_tokens tmp = tokenize_mixed(vocab, json_prompt, add_special, parse_special);
        return server_tokens(tmp, false);
    } else if (json_is_array_of_numbers(json_prompt)) {
        // array of tokens
        llama_tokens tmp = json_prompt.get<llama_tokens>();
        return server_tokens(tmp, false);
    } else if (json_prompt.contains(JSON_STRING_PROMPT_KEY)) {
        // JSON object with prompt key.
        if (json_prompt.contains(JSON_MTMD_DATA_KEY)) {
            if (!has_mtmd)
                throw std::runtime_error("Multimodal data provided, but model does not support multimodal requests.");

            // JSON object with prompt and multimodal key.
            std::vector<raw_buffer> files;
            for (const auto & entry : json_prompt.at(JSON_MTMD_DATA_KEY)) {
                files.push_back(base64_decode(entry));
            }
            return process_mtmd_prompt(mctx, json_prompt.at(JSON_STRING_PROMPT_KEY), files);
        } else {
            // Not multimodal, but contains a subobject.
            llama_tokens tmp = tokenize_mixed(vocab, json_prompt.at(JSON_STRING_PROMPT_KEY), add_special, parse_special);
            return server_tokens(tmp, false);
        }
   } else {
       throw std::runtime_error("\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens.");
   }
}

std::vector<server_tokens> tokenize_input_prompts(const llama_vocab * vocab, mtmd_context * mctx, const json & json_prompt, bool add_special, bool parse_special) {
    std::vector<server_tokens> result;
    if (json_prompt.is_array() && !json_is_array_and_contains_numbers(json_prompt)) {
        result.reserve(json_prompt.size());
        for (const auto & p : json_prompt) {
            result.push_back(tokenize_input_subprompt(vocab, mctx, p,add_special, parse_special));
        }
    } else {
        result.push_back(tokenize_input_subprompt(vocab, mctx, json_prompt, add_special, parse_special));
    }
    if (result.empty()) {
        throw std::runtime_error("\"prompt\" must not be empty");
    }
    return result;
}

//
// OAI utils
//

// used by /completions endpoint
json oaicompat_completion_params_parse(const json & body) {
    json llama_params;

    if (!body.contains("prompt")) {
        throw std::runtime_error("\"prompt\" is required");
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        llama_params["stop"] = json::array({body.at("stop").get<std::string>()});
    } else {
        llama_params["stop"] = json_value(body, "stop", json::array());
    }

    // Handle "echo" field
    if (json_value(body, "echo", false)) {
        throw std::runtime_error("Only no echo is supported");
    }

    // Params supported by OAI but unsupported by llama.cpp
    static const std::vector<std::string> unsupported_params { "best_of", "suffix" };
    for (const auto & param : unsupported_params) {
        if (body.contains(param)) {
            throw std::runtime_error("Unsupported param: " + param);
        }
    }

    // Copy remaining properties to llama_params
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!llama_params.contains(item.key()) || item.key() == "n_predict") {
            llama_params[item.key()] = item.value();
        }
    }

    return llama_params;
}

// media_path always end with '/', see arg.cpp
static void handle_media(
        std::vector<raw_buffer> & out_files,
        json & media_obj,
        const std::string & media_path) {
    std::string url = json_value(media_obj, "url", std::string());
    if (string_starts_with(url, "http")) {
        // download remote image
        // TODO @ngxson : maybe make these params configurable
        common_remote_params params;
        params.max_size = 1024 * 1024 * 10; // 10MB
        params.timeout  = 10; // seconds
        SRV_INF("downloading image from '%s'\n", url.c_str());
        auto res = common_remote_get_content(url, params);
        if (200 <= res.first && res.first < 300) {
            SRV_INF("downloaded %zu bytes\n", res.second.size());
            raw_buffer data;
            data.insert(data.end(), res.second.begin(), res.second.end());
            out_files.push_back(data);
        } else {
            throw std::runtime_error("Failed to download image");
        }

    } else if (string_starts_with(url, "file://")) {
        if (media_path.empty()) {
            throw std::invalid_argument("file:// URLs are not allowed unless --media-path is specified");
        }
        // load local image file
        std::string file_path = url.substr(7); // remove "file://"
        raw_buffer data;
        if (!fs_validate_filename(file_path, true)) {
            throw std::invalid_argument("file path is not allowed: " + file_path);
        }
        SRV_INF("loading image from local file '%s'\n", (media_path + file_path).c_str());
        std::ifstream file(media_path + file_path, std::ios::binary);
        if (!file) {
            throw std::invalid_argument("file does not exist or cannot be opened: " + file_path);
        }
        data.assign((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        out_files.push_back(data);

    } else {
        // try to decode base64 image
        std::vector<std::string> parts = string_split<std::string>(url, /*separator*/ ',');
        if (parts.size() != 2) {
            throw std::runtime_error("Invalid url value");
        } else if (!string_starts_with(parts[0], "data:image/")) {
            throw std::runtime_error("Invalid url format: " + parts[0]);
        } else if (!string_ends_with(parts[0], "base64")) {
            throw std::runtime_error("url must be base64 encoded");
        } else {
            auto base64_data = parts[1];
            auto decoded_data = base64_decode(base64_data);
            out_files.push_back(decoded_data);
        }
    }
}

// used by /chat/completions endpoint
namespace {

// An assistant turn as this server generated it. Clients send earlier turns back re-serialized: content trimmed,
// tool-call arguments re-encoded (sorted keys, other spacing and escaping), reasoning left out or an empty one
// padded. The template then renders a history that differs from the tokens in the cache, and a cache that cannot
// roll back processes the whole conversation again. A turn is found by what survives the re-serialization: the
// messages before it (turn_context) and its trimmed content and tool calls with arguments compared as JSON values.
// The messages before it tell apart turns alike in content and tool calls, which differ in reasoning: a model
// that reads the same file twice in a conversation, or the same file in two conversations, thinks differently
// each time.
struct generated_turn {
    std::string              content;
    std::string              reasoning_content;
    std::vector<std::string> arguments; // tool-call arguments as generated, in call order

    size_t bytes() const {
        size_t n = content.size() + reasoning_content.size();
        for (const auto & a : arguments) {
            n += a.size();
        }
        return n;
    }
};

// The turns, least recently generated or restored first: the turns of a conversation still going on are restored
// by each of its requests and stay, however long it gets.
struct turn_memory {
    static constexpr size_t max_bytes = 64u << 20; // keys, content, reasoning and arguments of all turns

    using entry = std::pair<std::string, generated_turn>; // key, turn
    std::mutex                                                         mutex;
    std::list<entry>                                                   turns;
    std::unordered_map<std::string, std::list<entry>::iterator>        by_key;
    size_t                                                             bytes = 0;
};

turn_memory g_turn_memory;

std::string turn_trim(const std::string & s) {
    const size_t begin = s.find_first_not_of(" \t\n\r");
    if (begin == std::string::npos) {
        return std::string();
    }
    return s.substr(begin, s.find_last_not_of(" \t\n\r") - begin + 1);
}

std::string turn_key(const std::string & content, const std::vector<std::pair<std::string, std::string>> & calls) {
    std::string key = turn_trim(content);
    for (const auto & [name, arguments] : calls) {
        key += '\x1f';
        key += name;
        key += '\x1e';
        try {
            key += nlohmann::json::parse(arguments).dump(); // nlohmann::json orders object keys
        } catch (const std::exception &) {
            key += arguments;
        }
    }
    return key;
}

std::string message_turn_key(const json & msg) {
    const json content = msg.contains("content") ? msg.at("content") : json();
    std::vector<std::pair<std::string, std::string>> calls;
    for (const auto & call : json_value(msg, "tool_calls", json::array())) {
        const json function  = json_value(call, "function", json::object());
        const json arguments = json_value(function, "arguments", json());
        calls.emplace_back(json_value(function, "name", std::string()),
                           arguments.is_string() ? arguments.get<std::string>() : arguments.dump());
    }
    return turn_key(content.is_string() ? content.get<std::string>() : std::string(), calls);
}

// The history up to a message, as far as finding turns goes: each message's role, content and tool calls (with
// arguments compared as JSON values), chained by FNV-1a. Reasoning is left out, since clients leave it out or send
// it back changed, and so are cache_control marks, which clients move from one request to the next.
struct turn_context {
    uint64_t hash = 0xcbf29ce484222325ULL;

    void add(const std::string & part) {
        for (const unsigned char c : part) {
            hash ^= c;
            hash *= 0x100000001b3ULL;
        }
        hash ^= 0xff; // ends the part: "ab" + "c" differs from "a" + "bc"
        hash *= 0x100000001b3ULL;
    }

    void add(const json & msg) {
        add(json_value(msg, "role", std::string()));
        add(message_turn_key(msg));
        const json content = msg.contains("content") ? msg.at("content") : json();
        if (content.is_array()) {
            for (json part : content) {
                if (part.is_object()) {
                    part.erase("cache_control");
                }
                add(part.dump());
            }
        }
    }

    std::string str() const {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016" PRIx64, hash);
        return buf;
    }
};

std::string turn_memory_key(const std::string & context, const std::string & message_key) {
    return context + '\x1d' + message_key;
}

// Renders the request's assistant turns this server generated as it generated them; returns the turn_context of the
// whole request, which the turn generated for it is recorded under.
std::string server_turn_memory_restore(json & messages) {
    std::lock_guard<std::mutex> lock(g_turn_memory.mutex);
    auto & memory = g_turn_memory;
    turn_context context;
    for (auto & msg : messages) {
        const bool generated = json_value(msg, "role", std::string()) == "assistant" &&
            (!msg.contains("content") || msg.at("content").is_null() || msg.at("content").is_string());
        const auto found = generated ? memory.by_key.find(turn_memory_key(context.str(), message_turn_key(msg)))
                                     : memory.by_key.end();
        context.add(msg);
        if (found == memory.by_key.end()) {
            continue;
        }
        memory.turns.splice(memory.turns.end(), memory.turns, found->second);
        const generated_turn & turn = found->second->second;

        if ((msg.contains("content") && msg.at("content").is_string()) || !turn.content.empty()) {
            msg["content"] = turn.content;
        }
        for (size_t i = 0; i < turn.arguments.size(); ++i) {
            msg["tool_calls"][i]["function"]["arguments"] = turn.arguments[i];
        }
        // Reasoning the client left out, padded or sent back unchanged (up to whitespace) is the generated one;
        // reasoning the client changed is kept. Whether earlier reasoning is rendered is up to the template.
        const std::string sent = turn_trim(json_value(msg, "reasoning_content", std::string()));
        if (sent.empty() || sent == turn_trim(turn.reasoning_content)) {
            if (turn.reasoning_content.empty()) {
                msg.erase("reasoning_content");
            } else {
                msg["reasoning_content"] = turn.reasoning_content;
            }
        }
    }
    return context.str();
}

} // namespace

void server_turn_memory_record(const common_chat_msg & msg, const std::string & context) {
    // a turn without content and tool calls has no identity to find it by
    if (context.empty() || (turn_trim(msg.content).empty() && msg.tool_calls.empty())) {
        return;
    }
    std::vector<std::pair<std::string, std::string>> calls;
    generated_turn turn { msg.content, msg.reasoning_content, {} };
    for (const auto & call : msg.tool_calls) {
        calls.emplace_back(call.name, call.arguments);
        turn.arguments.push_back(call.arguments);
    }
    std::string key = turn_memory_key(context, turn_key(msg.content, calls));
    std::lock_guard<std::mutex> lock(g_turn_memory.mutex);
    auto & memory = g_turn_memory;
    // a turn generated again after the same messages (a retry) takes the place of the earlier one
    if (const auto found = memory.by_key.find(key); found != memory.by_key.end()) {
        memory.bytes -= found->first.size() + found->second->second.bytes();
        memory.turns.erase(found->second);
        memory.by_key.erase(found);
    }
    memory.bytes += key.size() + turn.bytes();
    memory.turns.emplace_back(key, std::move(turn));
    memory.by_key.emplace(std::move(key), std::prev(memory.turns.end()));
    while (memory.bytes > turn_memory::max_bytes && memory.turns.size() > 1) {
        const auto & [old_key, old_turn] = memory.turns.front();
        memory.bytes -= old_key.size() + old_turn.bytes();
        memory.by_key.erase(old_key);
        memory.turns.pop_front();
    }
}

// Where an effort stands among the ones clients name, least first: OpenAI's and Codex's minimal to xhigh, and max,
// which Anthropic's and Codex's go up to. Codex's ultra and persistent ask for more than max. -1 for any other word.
static int reasoning_effort_rank(const std::string & effort) {
    static const std::vector<std::string> ladder = {"minimal", "low", "medium", "high", "xhigh", "max"};
    const auto it = std::find(ladder.begin(), ladder.end(), effort);
    if (it != ladder.end()) {
        return (int) (it - ladder.begin());
    }
    return effort == "ultra" || effort == "persistent" ? (int) ladder.size() : -1;
}

// How a request runs: thinking or not, and the reasoning_effort the template gets (empty: none, its own default).
struct reasoning_choice {
    bool        think = false;
    std::string effort;
};

// Fits a request's reasoning_effort to what the chat template offers, as /props reports it, so that each client's
// own words run as the nearest the model has instead of being refused. A value the template takes is used as it is.
// "none" turns thinking off, or, where the template cannot, takes its least effort. An effort on the ladder above
// takes the template's highest that does not exceed it, or its least if all of them do; a template with no such
// efforts (one that only turns thinking on and off) thinks as it does by default, as do "on" and any other word.
// A model that does not think runs without thinking whatever is asked.
static reasoning_choice resolve_reasoning_effort(const std::optional<common_chat_reasoning> & reasoning,
                                                 const std::string & effort) {
    if (!reasoning) {
        return {false, ""};
    }
    const auto & offered = reasoning->efforts;
    if (std::find(offered.begin(), offered.end(), effort) != offered.end()) {
        return {true, effort};
    }
    std::vector<std::pair<int, std::string>> ladder; // the template's efforts on the ladder, least first
    for (const auto & value : offered) {
        const int rank = reasoning_effort_rank(value);
        if (rank >= 0) {
            ladder.emplace_back(rank, value);
        }
    }
    std::sort(ladder.begin(), ladder.end());
    if (effort == "none") {
        if (reasoning->can_turn_off) {
            return {false, ""};
        }
        return {true, ladder.empty() ? std::string() : ladder.front().second};
    }
    const int rank = reasoning_effort_rank(effort);
    if (rank < 0 || ladder.empty()) {
        return {true, ""};
    }
    std::string chosen = ladder.front().second;
    for (const auto & [value_rank, value] : ladder) {
        if (value_rank <= rank) {
            chosen = value;
        }
    }
    return {true, chosen};
}

// The MCP server a tool belongs to: "mcp__<server>" for a tool named "mcp__<server>::<tool>" (a Codex namespace,
// see server_chat_convert_responses_to_chatcmpl) or "mcp__<server>__<tool>" (Claude Code); empty for any other tool.
static std::string server_tool_mcp_server(const json & tool) {
    const json function = json_value(tool, "function", json::object());
    const std::string name = function.is_object() ? json_value(function, "name", std::string()) : std::string();
    static const std::string mcp = "mcp__";
    if (name.compare(0, mcp.size(), mcp) != 0) {
        return "";
    }
    const size_t ns = name.find("::", mcp.size());
    if (ns != std::string::npos) {
        return name.substr(0, ns);
    }
    const size_t sep = name.find("__", mcp.size());
    return name.substr(0, sep == std::string::npos ? name.size() : sep);
}

// The set a tool belongs to: its MCP server (server_tool_mcp_server), or the namespace of a tool named
// "<namespace>::<tool>" (a Responses namespace, such as functions or collaboration in the ChatGPT desktop app); empty
// for any other tool.
static std::string server_tool_set(const json & tool) {
    const std::string server = server_tool_mcp_server(tool);
    if (!server.empty()) {
        return server;
    }
    const json function = json_value(tool, "function", json::object());
    const std::string name = function.is_object() ? json_value(function, "name", std::string()) : std::string();
    const size_t ns = name.find("::");
    return ns == std::string::npos ? "" : name.substr(0, ns);
}

// Large contiguous runs of tools in one set (such as the ChatGPT desktop app's 35+ mcp__codex_app tools or Claude's
// built-in tools) get intermediate branch points every SERVER_TOOL_SUBGROUP_CHARS serialized JSON characters when at
// least SERVER_TOOL_SUBGROUP_TAIL_CHARS remain in the run, bounding recomputation if a tool inside the run changes.
static constexpr size_t SERVER_TOOL_SUBGROUP_CHARS      = 18000;
static constexpr size_t SERVER_TOOL_SUBGROUP_TAIL_CHARS = 9000;

// The tools in the order every user of an app shares the most of. When canonical_tools is non-empty (from a matched
// app profile, chelaserver/app-versions.h), tools in canonical_tools whose schema contract matched (not in
// unmatched_tools) come first in canonical_tools order, and any unknown or schema-changed tools follow them sorted
// deterministically by (is_custom, server_tool_set, name). Without canonical_tools: the client's own tools as sent,
// then MCP servers sorted by server name, then custom and code-mode tools as sent. Returns the end of each group and
// subgroup in the new order.
static std::vector<size_t> server_order_tools(json & tools, const std::vector<std::string> & custom_tools,
                                              const std::vector<std::string> & canonical_tools,
                                              const std::vector<std::string> & unmatched_tools) {
    const auto name_of = [](const json & tool) {
        const json function = json_value(tool, "function", json::object());
        return function.is_object() ? json_value(function, "name", std::string()) : std::string();
    };
    const std::unordered_set<std::string> custom_set(custom_tools.begin(), custom_tools.end());
    const auto run_key = [&](const json & tool) -> std::pair<bool, std::string> {
        return { custom_set.count(name_of(tool)) > 0, server_tool_set(tool) };
    };

    std::vector<size_t> ends;
    json ordered = json::array();
    // Emit one contiguous group of tools, recording group ends and intermediate split points for very large runs.
    const auto emit_runs = [&](std::vector<json> & group) {
        size_t i = 0;
        while (i < group.size()) {
            const auto key = run_key(group[i]);
            size_t j = i + 1;
            while (j < group.size() && run_key(group[j]) == key) {
                ++j;
            }
            std::vector<size_t> sizes(j - i);
            size_t remaining = 0;
            for (size_t k = i; k < j; ++k) {
                sizes[k - i] = group[k].dump().size();
                remaining += sizes[k - i];
            }
            size_t since_split = 0;
            for (size_t k = i; k < j; ++k) {
                ordered.push_back(std::move(group[k]));
                since_split += sizes[k - i];
                remaining   -= sizes[k - i];
                if (k + 1 == j) {
                    ends.push_back(ordered.size());
                } else if (since_split >= SERVER_TOOL_SUBGROUP_CHARS && remaining >= SERVER_TOOL_SUBGROUP_TAIL_CHARS) {
                    ends.push_back(ordered.size());
                    since_split = 0;
                }
            }
            i = j;
        }
    };

    if (!canonical_tools.empty()) {
        std::unordered_map<std::string, size_t> canonical_pos;
        canonical_pos.reserve(canonical_tools.size());
        for (size_t i = 0; i < canonical_tools.size(); ++i) {
            canonical_pos.emplace(canonical_tools[i], i);
        }
        const std::unordered_set<std::string> unmatched_set(unmatched_tools.begin(), unmatched_tools.end());
        std::vector<std::pair<size_t, json>> matched_indexed;
        std::vector<json>                    trailing;
        for (auto & tool : tools) {
            const std::string name = name_of(tool);
            const auto        it   = canonical_pos.find(name);
            if (it != canonical_pos.end() && unmatched_set.count(name) == 0) {
                matched_indexed.emplace_back(it->second, std::move(tool));
            } else {
                trailing.push_back(std::move(tool));
            }
        }
        std::stable_sort(matched_indexed.begin(), matched_indexed.end(),
                         [](const auto & a, const auto & b) { return a.first < b.first; });
        std::vector<json> matched;
        matched.reserve(matched_indexed.size());
        for (auto & [pos, tool] : matched_indexed) {
            matched.push_back(std::move(tool));
        }
        emit_runs(matched);
        if (!trailing.empty()) {
            std::stable_sort(trailing.begin(), trailing.end(), [&](const json & a, const json & b) {
                const auto ka = run_key(a);
                const auto kb = run_key(b);
                if (ka != kb) {
                    return ka < kb;
                }
                return name_of(a) < name_of(b);
            });
            emit_runs(trailing);
        }
        tools = std::move(ordered);
        return ends;
    }

    std::vector<json> own;
    std::vector<std::pair<std::string, json>> servers; // (server, tool)
    std::vector<json> custom;
    for (auto & tool : tools) {
        const std::string name   = name_of(tool);
        std::string       server = server_tool_mcp_server(tool);
        if (custom_set.count(name) > 0) {
            custom.push_back(std::move(tool));
        } else if (server.empty()) {
            own.push_back(std::move(tool));
        } else {
            servers.emplace_back(std::move(server), std::move(tool));
        }
    }
    std::stable_sort(servers.begin(), servers.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    std::vector<json> server_tools;
    server_tools.reserve(servers.size());
    for (auto & [srv, tool] : servers) {
        server_tools.push_back(std::move(tool));
    }
    emit_runs(own);
    emit_runs(server_tools);
    emit_runs(custom);
    tools = std::move(ordered);
    return ends;
}

json oaicompat_chat_params_parse(
    json & body, /* openai api json semantics */
    const server_chat_params & opt,
    std::vector<raw_buffer> & out_files)
{
    json llama_params;

    // The line Claude Code bills by goes, so do the time zone and the account name in the Claude desktop app's
    // environment block and the writable root of Codex that is its cwd, and stand-ins take the place of the
    // identifiers of the user and the session, so that the context an app starts every conversation with is the same
    // prompt (see chelaserver/identifiers.h).
    const bool user_context_system = json_value(body, SERVER_USER_CONTEXT_SYSTEM_MESSAGE, false);
    body.erase(SERVER_USER_CONTEXT_SYSTEM_MESSAGE);
    size_t user_context_data_chars = user_context_system ? json_value(body, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0) : 0;
    body.erase(SERVER_USER_CONTEXT_DATA_CHARS);
    const size_t user_context_mode_chars =
        user_context_data_chars > 0 ? json_value(body, SERVER_USER_CONTEXT_MODE_DATA_CHARS, (size_t) 0) : 0;
    body.erase(SERVER_USER_CONTEXT_MODE_DATA_CHARS);
    size_t first_user_context_chars = json_value(body, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0);
    body.erase(SERVER_FIRST_USER_CONTEXT_CHARS);
    const json raw_first_user_trim = json_value(body, SERVER_FIRST_USER_TRIM_RANGES, json::array());
    body.erase(SERVER_FIRST_USER_TRIM_RANGES);
    const bool want_prefix_splice = json_value(body, SERVER_PINNED_PREFIX, false);
    body.erase(SERVER_PINNED_PREFIX);
    const bool working_directories_as_is = json_value(body, SERVER_WORKING_DIRECTORIES_AS_IS, false);
    body.erase(SERVER_WORKING_DIRECTORIES_AS_IS);
    const std::vector<std::string> context_tool_names = json_value(body, SERVER_CONTEXT_TOOLS, std::vector<std::string>());
    body.erase(SERVER_CONTEXT_TOOLS);
    const std::vector<std::string> canonical_tool_names = json_value(body, SERVER_CANONICAL_TOOLS, std::vector<std::string>());
    body.erase(SERVER_CANONICAL_TOOLS);
    const std::vector<std::string> unmatched_tool_names = json_value(body, SERVER_UNMATCHED_TOOLS, std::vector<std::string>());
    body.erase(SERVER_UNMATCHED_TOOLS);
    if (body.contains("messages")) {
        server_strip_anthropic_billing_header(body.at("messages"));
        server_strip_claude_env_user_lines(body.at("messages"));
        server_drop_codex_cwd_root(body.at("messages"));
    }
    // the data at the end of the user's context as sent: the stand-ins may make it longer or shorter (a home folder,
    // the version of a plugin in a skill's path), so its length is counted again in the text the model sees
    std::string user_context_data;
    if (user_context_data_chars > 0 && body.contains("messages") && body.at("messages").is_array() &&
            body.at("messages").size() > 1 && body.at("messages")[1].is_object()) {
        const std::string context = json_value(body.at("messages")[1], "content", std::string());
        if (user_context_data_chars <= context.size()) {
            user_context_data = context.substr(context.size() - user_context_data_chars);
        }
    }
    // the same for the context that opens the first user message: its text parts in order, as sent
    std::string first_user_context;
    std::string first_user_trim_window;
    std::vector<std::string> first_user_trim_pieces;
    if (first_user_context_chars > 0 && body.contains("messages") && body.at("messages").is_array()) {
        const json & messages = body.at("messages");
        size_t first = 0;
        while (first < messages.size() && json_value(messages[first], "role", std::string()) == "system") {
            ++first;
        }
        std::string text;
        if (first < messages.size() && json_value(messages[first], "role", std::string()) == "user") {
            const json content = json_value(messages[first], "content", json());
            if (content.is_string()) {
                text = content.get<std::string>();
            } else if (content.is_array()) {
                for (const json & part : content) {
                    if (json_value(part, "type", std::string()) == "text") {
                        text += json_value(part, "text", std::string());
                    }
                }
            }
        }
        if (first_user_context_chars <= text.size()) {
            first_user_context = text.substr(0, first_user_context_chars);
            if (want_prefix_splice && raw_first_user_trim.is_array()) {
                size_t prev_end = first_user_context_chars;
                for (const auto & item : raw_first_user_trim) {
                    if (!item.is_array() || item.size() != 2) {
                        continue;
                    }
                    const size_t off = item[0].get<size_t>();
                    const size_t len = item[1].get<size_t>();
                    if (len > 0 && off >= prev_end && off + len <= text.size()) {
                        first_user_trim_pieces.push_back(text.substr(off, len));
                        prev_end = off + len;
                    }
                }
                if (prev_end > first_user_context_chars) {
                    first_user_trim_window = text.substr(first_user_context_chars, prev_end - first_user_context_chars);
                }
            }
        } else {
            first_user_context_chars = 0;
        }
    }
    const server_identifier_map identifiers =
        server_identifiers_apply(body, server_identifier_env::current(), working_directories_as_is);
    if (!identifiers.empty()) {
        llama_params["prompt_identifiers"] = identifiers.to_json();
        if (!user_context_data.empty()) {
            user_context_data_chars = identifiers.to_stand_ins(user_context_data).size();
        }
        if (!first_user_context.empty()) {
            first_user_context_chars = identifiers.to_stand_ins(first_user_context).size();
        }
        if (!first_user_trim_window.empty()) {
            first_user_trim_window = identifiers.to_stand_ins(first_user_trim_window);
            for (std::string & piece : first_user_trim_pieces) {
                piece = identifiers.to_stand_ins(piece);
            }
        }
    }

    auto tools = json_value(body, "tools", json());
    auto has_tools = tools.is_array() && !tools.empty();
    // the tools the user's context offers (SERVER_CONTEXT_TOOLS), apart from those the template offers
    json context_tools = json::array();
    if (has_tools && !context_tool_names.empty()) {
        json shown = json::array();
        for (auto & tool : tools) {
            const json function = json_value(tool, "function", json::object());
            const std::string name = function.is_object() ? json_value(function, "name", std::string()) : std::string();
            const bool in_context =
                std::find(context_tool_names.begin(), context_tool_names.end(), name) != context_tool_names.end();
            (in_context ? context_tools : shown).push_back(std::move(tool));
        }
        tools = std::move(shown);
    }
    // the custom tools of a Responses request (SERVER_CUSTOM_TOOLS) and the tools its code-mode exec declares
    // (SERVER_CODE_MODE), whose fields stay in the request
    std::vector<std::string> custom_tools = json_value(body, SERVER_CUSTOM_TOOLS, std::vector<std::string>());
    const json code_mode       = json_value(body, SERVER_CODE_MODE, json::object());
    const json code_mode_tools = json_value(code_mode, "tools", json::object());
    for (const auto & [name, string_input] : code_mode_tools.items()) {
        custom_tools.push_back(name);
    }
    const std::vector<size_t> tool_groups =
        has_tools ? server_order_tools(tools, custom_tools, canonical_tool_names, unmatched_tool_names)
                  : std::vector<size_t>();
    auto stream = json_value(body, "stream", false);
    auto tool_choice = json_value(body, "tool_choice", std::string("auto"));

    if (!opt.use_jinja) {
        if (has_tools) {
            throw std::runtime_error("tools param requires --jinja flag");
        }
        if (tool_choice != "auto") {
            throw std::runtime_error("tool_choice param requires --jinja flag");
        }
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        llama_params["stop"] = json::array({body.at("stop").get<std::string>()});
    } else {
        llama_params["stop"] = json_value(body, "stop", json::array());
    }

    auto json_schema = json_value(body, "json_schema", json());
    auto grammar = json_value(body, "grammar", std::string());
    if (!json_schema.is_null() && !grammar.empty()) {
        throw std::runtime_error("Cannot use both json_schema and grammar");
    }

    // Handle "response_format" field
    if (body.contains("response_format")) {
        json response_format      = json_value(body, "response_format", json::object());
        std::string response_type = json_value(response_format, "type", std::string());
        if (response_type == "json_object") {
            if (response_format.contains("schema") || json_schema.empty()) {
                json_schema = json_value(response_format, "schema", json::object());
            }
        } else if (response_type == "json_schema") {
            auto schema_wrapper = json_value(response_format, "json_schema", json::object());
            json_schema = json_value(schema_wrapper, "schema", json::object());
        } else if (!response_type.empty() && response_type != "text") {
            throw std::invalid_argument("response_format type must be one of \"text\" or \"json_object\", but got: " + response_type);
        }
    }

    // get input files
    if (!body.contains("messages")) {
        throw std::invalid_argument("'messages' is required");
    }
    json & messages = body.at("messages");
    if (!messages.is_array()) {
        throw std::invalid_argument("Expected 'messages' to be an array");
    }
    for (auto & msg : messages) {
        std::string role = json_value(msg, "role", std::string());
        if (role != "assistant" && !msg.contains("content")) {
            throw std::invalid_argument("All non-assistant messages must contain 'content'");
        }
        if (role == "assistant") {
            if (!msg.contains("content") && !msg.contains("tool_calls")) {
                throw std::invalid_argument("Assistant message must contain either 'content' or 'tool_calls'!");
            }
            if (!msg.contains("content")) {
                continue; // avoid errors with no content
            }
        }
        json & content = msg.at("content");
        if (content.is_string() || content.is_null()) {
            continue;
        }

        if (!content.is_array()) {
            throw std::invalid_argument("Expected 'content' to be a string or an array");
        }

        for (auto & p : content) {
            std::string type      = json_value(p, "type", std::string());
            if (type == "image_url") {
                if (!opt.allow_image) {
                    throw std::runtime_error("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
                }

                json image_url = json_value(p, "image_url", json::object());
                handle_media(out_files, image_url, opt.media_path);

                p["type"] = "media_marker";
                p["text"] = get_media_marker();
                p.erase("image_url");

            } else if (type == "input_audio") {
                if (!opt.allow_audio) {
                    throw std::runtime_error("audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
                }

                json input_audio   = json_value(p, "input_audio", json::object());
                std::string data   = json_value(input_audio, "data", std::string());
                std::string format = json_value(input_audio, "format", std::string());
                // while we also support flac, we don't allow it here so we matches the OAI spec
                if (format != "wav" && format != "mp3") {
                    throw std::invalid_argument("input_audio.format must be either 'wav' or 'mp3'");
                }
                auto decoded_data = base64_decode(data); // expected to be base64 encoded
                out_files.push_back(decoded_data);

                // TODO: add audio_url support by reusing handle_media()

                p["type"] = "media_marker";
                p["text"] = get_media_marker();
                p.erase("input_audio");

            } else if (type != "text") {
                throw std::invalid_argument("unsupported content[].type");
            }
        }
    }

    auto caps = common_chat_templates_get_caps(opt.tmpls.get());

    // Render the assistant turns this server generated as they were generated (see server_turn_memory_record); the
    // turn generated for this request is recorded under its messages.
    llama_params["turn_context"] = server_turn_memory_restore(messages);

    common_chat_templates_inputs inputs;
    inputs.messages              = common_chat_msgs_parse_oaicompat(messages);
    inputs.tools                 = common_chat_tools_parse_oaicompat(tools);
    const size_t n_shown_tools   = inputs.tools.size();
    for (auto & tool : common_chat_tools_parse_oaicompat(context_tools)) {
        inputs.tools.push_back(std::move(tool));
    }
    inputs.tool_choice           = common_chat_tool_choice_parse_oaicompat(tool_choice);
    inputs.json_schema           = json_schema.is_null() ? "" : json_schema.dump();
    inputs.grammar               = grammar;
    inputs.use_jinja             = opt.use_jinja;
    inputs.parallel_tool_calls   = json_value(body, "parallel_tool_calls", caps["supports_parallel_tool_calls"]);
    inputs.add_generation_prompt = json_value(body, "add_generation_prompt", true);
    inputs.reasoning_format      = opt.reasoning_format;
    if (body.contains("reasoning_format")) {
        inputs.reasoning_format = common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>());
    }
    inputs.enable_thinking       = opt.enable_thinking;
    if (!inputs.tools.empty() && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
        if (body.contains("grammar")) {
            throw std::invalid_argument("Cannot use custom grammar constraints with tools.");
        }
        llama_params["parse_tool_calls"] = true;
        llama_params["tool_call_required"] = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    }

    // merge the template args provided from command line with the args provided in the user request
    auto chat_template_kwargs_object = json_value(body, "chat_template_kwargs", json::object());
    inputs.chat_template_kwargs = opt.chat_template_kwargs;
    for (const auto & item : chat_template_kwargs_object.items()) {
        inputs.chat_template_kwargs[item.key()] = item.value().dump();
    }

    // reasoning_effort (the OpenAI chat-completions field) switches thinking per request: it is fitted to what the
    // template offers (resolve_reasoning_effort), so that OpenAI's, Codex's and Anthropic's efforts all run on any
    // model, and "on" thinks as the template does with no reasoning_effort. Template kwargs given in the request take
    // precedence.
    if (body.contains("reasoning_effort") && !body.at("reasoning_effort").is_null()) {
        const json & effort = body.at("reasoning_effort");
        if (!effort.is_string()) {
            throw std::invalid_argument("\"reasoning_effort\" must be a string");
        }
        const std::string      asked  = effort.get<std::string>();
        const reasoning_choice choice = resolve_reasoning_effort(opt.reasoning, asked);
        const std::string used = !choice.think         ? std::string("thinking off") :
                                 choice.effort.empty() ? std::string("the template's default") :
                                                         "\"" + choice.effort + "\"";
        if (choice.effort != asked && asked != "on" && !(asked == "none" && !choice.think)) {
            SRV_INF("reasoning_effort \"%s\" runs as %s\n", asked.c_str(), used.c_str());
        }
        if (!chat_template_kwargs_object.contains("enable_thinking")) {
            inputs.chat_template_kwargs["enable_thinking"] = choice.think ? "true" : "false";
        }
        if (!choice.effort.empty() && !chat_template_kwargs_object.contains("reasoning_effort")) {
            inputs.chat_template_kwargs["reasoning_effort"] = json(choice.effort).dump();
        }
    }

    // parse the "enable_thinking" kwarg to override the default value
    auto enable_thinking_kwarg = json_value(inputs.chat_template_kwargs, "enable_thinking", std::string(""));
    if (enable_thinking_kwarg == "true") {
        inputs.enable_thinking = true;
    } else if (enable_thinking_kwarg == "false") {
        inputs.enable_thinking = false;
    } else if (!enable_thinking_kwarg.empty() && enable_thinking_kwarg[0] == '"') {
        throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }

    // if the assistant message appears at the end of list, we do not add end-of-turn token
    // for ex. this can be useful to modify the reasoning process in reasoning models
    bool prefill_assistant_message = !inputs.messages.empty() && inputs.messages.back().role == "assistant" && opt.prefill_assistant;
    common_chat_msg last_message;
    if (prefill_assistant_message) {
        last_message = inputs.messages.back();
        inputs.messages.pop_back();

        /* sanity check, max one assistant message at the end of the list */
        if (!inputs.messages.empty() && inputs.messages.back().role == "assistant"){
            throw std::invalid_argument("Cannot have 2 or more assistant messages at the end of the list.");
        }

        /* TODO: test this properly */
        inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;

        if ( inputs.enable_thinking ) {
            throw std::invalid_argument("Assistant response prefill is incompatible with enable_thinking.");
        }

        inputs.add_generation_prompt = true;
    }
    inputs.force_pure_content = opt.force_pure_content;

    // Apply chat template to the list of messages
    auto chat_params = common_chat_templates_apply(opt.tmpls.get(), inputs);
    // Subsequent renders below only read the rendered prompt (and input spans for the shown-tools prompt);
    // the parser and grammar already came from the full render above.
    inputs.prompt_only = true;
    // The tools the user's context offers (SERVER_CONTEXT_TOOLS) are in the grammar and the parser of the reply, which
    // take every tool, and not in the template's list of tools: the prompt, and its prefixes below, leave them out.
    std::optional<common_chat_params> shown_chat_params;
    if (inputs.tools.size() > n_shown_tools) {
        inputs.tools.resize(n_shown_tools);
        inputs.prompt_only = !want_prefix_splice;
        common_chat_params shown = common_chat_templates_apply(opt.tmpls.get(), inputs);
        inputs.prompt_only = true;
        chat_params.prompt             = std::move(shown.prompt);
        chat_params.prompt_input_spans = std::move(shown.prompt_input_spans);
        chat_params.untracked_content  = std::move(shown.untracked_content);
        if (want_prefix_splice) {
            shown_chat_params = std::move(shown);
        }
    }

    // The leading system messages with the tools: what every conversation with this setup starts with. Rendered on
    // their own they must be a prefix of the prompt; their length tells the server where to keep a reusable state.
    // When the last of them holds the user's context (SERVER_USER_CONTEXT_SYSTEM_MESSAGE), the shared prefix is the
    // app's own system message with the tools, which every user of the app starts with, and the context prefix is
    // all of them, which the users with the same context start with: the server keeps a state at both. When the first
    // user message opens with the user's context (SERVER_FIRST_USER_CONTEXT_CHARS), the context prefix runs to where
    // the context ends: where the user's words start, or the date that ends Claude's environment.
    // The user messages that follow them, up to the first reply, open the conversation: every later state of it
    // starts with them, which tells the prompt cache which of its states a new one replaces.
    {
        // the length of the first n messages rendered on their own, if that is a prefix of the prompt; 0 otherwise
        const auto prefix_chars = [&](size_t n) -> size_t {
            common_chat_templates_inputs prefix_inputs = inputs;
            prefix_inputs.messages.resize(n);
            prefix_inputs.add_generation_prompt = false;
            try {
                const auto prefix = common_chat_templates_apply(opt.tmpls.get(), prefix_inputs).prompt;
                if (!prefix.empty() && chat_params.prompt.compare(0, prefix.size(), prefix) == 0) {
                    return prefix.size();
                }
            } catch (const std::exception &) {
                // a template that cannot render these messages alone: no such prefix
            }
            return 0;
        };

        // For templates that merge the leading system messages into one turn (Qwen3.6), where the first n messages
        // rendered on their own end the turn that the prompt goes on with the user's context: if the text they
        // share with the prompt holds all of the app's text, its length up to the start of its last line; 0
        // otherwise. A line start is where tokenizers start a token, so that prefix tokenizes as in the prompt.
        const auto merged_prefix_chars = [&](size_t n) -> size_t {
            common_chat_templates_inputs prefix_inputs = inputs;
            prefix_inputs.messages.resize(n);
            prefix_inputs.add_generation_prompt = false;
            std::string prefix;
            try {
                prefix = common_chat_templates_apply(opt.tmpls.get(), prefix_inputs).prompt;
            } catch (const std::exception &) {
                return 0;
            }
            const std::string & prompt = chat_params.prompt;
            size_t common = 0;
            while (common < prefix.size() && common < prompt.size() && prefix[common] == prompt[common]) {
                ++common;
            }
            // templates may trim a message's text, so its end is looked for without trailing white space
            const std::string & content = inputs.messages[n - 1].content;
            const std::string text = content.substr(0, content.find_last_not_of(" \t\r\n") + 1);
            const std::string tail = text.substr(text.size() - std::min<size_t>(text.size(), 64));
            const size_t at = tail.empty() ? std::string::npos : prefix.rfind(tail);
            if (at == std::string::npos || at + tail.size() > common) {
                return 0;
            }
            const size_t line = prompt.rfind('\n', common - 1);
            return line == std::string::npos ? 0 : line + 1;
        };

        // For a first user message (message n) that opens with n_text characters of the user's context: where the
        // context ends (the user's words start, or the date that ends Claude's environment), which is where the prompt
        // of another conversation of the same setup parts from this one: the length the prompt shares with the
        // messages up to that one whose text after the context is other. 0 if there is none.
        const auto words_start_chars = [&](size_t n, size_t n_text) -> size_t {
            common_chat_templates_inputs probe_inputs = inputs;
            probe_inputs.messages.resize(n + 1);
            probe_inputs.add_generation_prompt = false;
            common_chat_msg & first = probe_inputs.messages.back();
            // the text after the context: one character that is not the words' first
            const auto other_words = [](const std::string & text, size_t at) {
                return text.substr(0, at) + (at < text.size() && text[at] == '-' ? "+" : "-");
            };
            if (first.content_parts.empty()) {
                if (n_text > first.content.size()) {
                    return 0;
                }
                first.content = other_words(first.content, n_text);
            } else {
                size_t i = 0;
                for (; i < first.content_parts.size(); ++i) {
                    const std::string & text = first.content_parts[i].text;
                    if (first.content_parts[i].type != "text") {
                        return 0;
                    }
                    if (n_text <= text.size()) {
                        break;
                    }
                    n_text -= text.size();
                }
                if (i == first.content_parts.size()) {
                    return 0;
                }
                first.content_parts[i].text = other_words(first.content_parts[i].text, n_text);
                first.content_parts.resize(i + 1);
            }
            std::string probe;
            try {
                probe = common_chat_templates_apply(opt.tmpls.get(), probe_inputs).prompt;
            } catch (const std::exception &) {
                return 0;
            }
            const std::string & prompt = chat_params.prompt;
            size_t common = 0;
            while (common < probe.size() && common < prompt.size() && probe[common] == prompt[common]) {
                ++common;
            }
            return common;
        };

        size_t n_system = 0;
        while (n_system < inputs.messages.size() &&
                (inputs.messages[n_system].role == "system" || inputs.messages[n_system].role == "developer")) {
            ++n_system;
        }
        if (n_system > 0 && n_system < inputs.messages.size()) {
            size_t n_chars = 0;
            size_t n_context_chars = 0;
            size_t n_system_end = 0;
            if (user_context_system && n_system == 2) {
                n_chars = prefix_chars(1);
                if (n_chars == 0) {
                    n_chars = merged_prefix_chars(1);
                }
                n_system_end = prefix_chars(n_system);
                n_context_chars = n_system_end;
                // the environment that opens the conversation, up to its date (SERVER_FIRST_USER_CONTEXT_CHARS)
                if (first_user_context_chars > 0 && inputs.messages[n_system].role == "user") {
                    n_context_chars = std::max(n_context_chars, words_start_chars(n_system, first_user_context_chars));
                }
            } else {
                n_chars = prefix_chars(n_system);
                n_system_end = n_chars;
                if (first_user_context_chars > 0 && inputs.messages[n_system].role == "user") {
                    n_context_chars = words_start_chars(n_system, first_user_context_chars);
                }
            }
            if (n_chars > 0) {
                llama_params["shared_prefix_chars"] = n_chars;
                if (n_context_chars > n_chars) {
                    llama_params["context_prefix_chars"] = n_context_chars;
                }

                // Places inside these prefixes where the prompt of another user or setup is likely to part from
                // this one, where the server keeps a state as well (server_prompt_points): where the tools start
                // (a template that puts the instructions first renders them the same whatever the tools), where each
                // group of tools ends (server_order_tools; a user with more or fewer MCP servers or plugins, or
                // another version of the app, goes on differently there)
                // and, in the user's context, where the data the user adds to over time starts
                // (SERVER_USER_CONTEXT_DATA_CHARS), or would start, and where the user's own data starts after the
                // sections of a detail mode (SERVER_USER_CONTEXT_MODE_DATA_CHARS). Each is where the leading
                // messages with part of the tools, or of the context, and the same with one more tool, or one more
                // line, stop being the same; the server keeps the state after the last whole token before it.
                const size_t n_lead = user_context_system && n_system == 2 ? 1 : n_system;
                const auto render = [&](size_t n, const std::vector<common_chat_tool> & with_tools,
                                        const std::string * last_text) -> std::optional<std::string> {
                    common_chat_templates_inputs part_inputs = inputs;
                    part_inputs.messages.resize(n);
                    if (last_text != nullptr) {
                        part_inputs.messages.back().content = *last_text;
                    }
                    part_inputs.tools                 = with_tools;
                    part_inputs.add_generation_prompt = false;
                    try {
                        return common_chat_templates_apply(opt.tmpls.get(), part_inputs).prompt;
                    } catch (const std::exception &) {
                        return std::nullopt;
                    }
                };
                // where `part` and `more` part, if the prompt holds `part` up to there; 0 otherwise. Without `more`
                // the prompt itself goes on with more.
                const auto part_end = [&](const std::optional<std::string> & part,
                                          const std::optional<std::string> & more) -> size_t {
                    const std::string & other = more ? *more : chat_params.prompt;
                    if (!part) {
                        return 0;
                    }
                    size_t n = 0;
                    while (n < part->size() && n < other.size() && (*part)[n] == other[n]) {
                        ++n;
                    }
                    return chat_params.prompt.compare(0, n, *part, 0, n) == 0 ? n : 0;
                };
                std::vector<size_t> branch;
                std::vector<size_t> context_branch;
                const common_chat_tool another = {"x", "x", R"({"type": "object", "properties": {}})"};
                std::vector<size_t> tool_ends = tool_groups;
                if (!tool_ends.empty()) {
                    tool_ends.insert(tool_ends.begin(), 0);
                }
                for (const size_t end : tool_ends) {
                    if (end > inputs.tools.size()) {
                        break;
                    }
                    const std::vector<common_chat_tool> part(inputs.tools.begin(), inputs.tools.begin() + end);
                    std::optional<std::string> more;
                    if (end == inputs.tools.size()) {
                        std::vector<common_chat_tool> more_tools = part;
                        more_tools.push_back(another);
                        more = render(n_lead, more_tools, nullptr);
                        if (!more) {
                            continue;
                        }
                    }
                    branch.push_back(part_end(render(n_lead, part, nullptr), more));
                }
                if (user_context_system && n_context_chars > n_chars && inputs.messages[1].content_parts.empty() &&
                        user_context_data_chars <= inputs.messages[1].content.size()) {
                    const std::string & context = inputs.messages[1].content;
                    const std::string before = context.substr(0, context.size() - user_context_data_chars);
                    std::optional<std::string> more;
                    if (user_context_data_chars == 0) {
                        const std::string more_text = before + "\n\n-";
                        more = render(2, inputs.tools, &more_text);
                    }
                    if (user_context_data_chars > 0 || more) {
                        branch.push_back(part_end(render(2, inputs.tools, &before), more));
                        context_branch.push_back(branch.back());
                    }
                    // where the user's own data starts, after the sections of the detail mode that open the data
                    // (SERVER_USER_CONTEXT_MODE_DATA_CHARS), when some follows them
                    const size_t mode_end = before.size() + (before.empty() ? 0 : 2) + user_context_mode_chars;
                    if (user_context_data_chars > 0 && user_context_mode_chars > 0 && mode_end + 2 < context.size() &&
                            context.compare(mode_end, 2, "\n\n") == 0) {
                        const std::string mode = context.substr(0, mode_end);
                        branch.push_back(part_end(render(2, inputs.tools, &mode), std::nullopt));
                        context_branch.push_back(branch.back());
                    }
                    // Where the user's system/developer context ends (after user skills, deferred tools, etc.) and
                    // before the first user turn's <environment_context>. Keeping a branch point here avoids re-prefilling
                    // large user-owned context (e.g. installed skills) when <cwd> or <workspace_roots> changes across
                    // conversations on both SWA (Gemma) and hybrid/recurrent (Qwen) models.
                    if (user_context_data_chars > 0 && n_system_end > n_chars && n_system_end < n_context_chars) {
                        branch.push_back(n_system_end);
                        context_branch.push_back(n_system_end);
                    }
                }
                // the points inside the prefixes, each once; those in the user's context are also reported apart
                // from the tools' (server_prompt_points::context_branch)
                const size_t n_kept = std::max(n_chars, n_context_chars);
                for (auto * points : { &branch, &context_branch }) {
                    points->erase(std::remove_if(points->begin(), points->end(), [&](size_t p) {
                        return p == 0 || p >= n_kept || p == n_chars;
                    }), points->end());
                    std::sort(points->begin(), points->end());
                    points->erase(std::unique(points->begin(), points->end()), points->end());
                }
                if (!branch.empty()) {
                    llama_params["branch_points_chars"] = branch;
                }
                if (!context_branch.empty()) {
                    llama_params["context_branch_points_chars"] = context_branch;
                }

                size_t n_opening = n_system;
                while (n_opening < inputs.messages.size() && inputs.messages[n_opening].role == "user") {
                    ++n_opening;
                }
                const size_t n_opening_chars = n_opening > n_system ? prefix_chars(n_opening) : 0;
                if (n_opening_chars > n_chars) {
                    llama_params["conversation_prefix_chars"] = n_opening_chars;
                }
            }
            // Generic splice boundaries derived from the same template and converter classification above,
            // only emitted when a published prefix digest was supplied on the request.
            if (want_prefix_splice && chat_params.untracked_content.empty() && !prefill_assistant_message) {
                const auto & prompt = chat_params.prompt;
                const bool has_reply = std::any_of(inputs.messages.begin() + n_system, inputs.messages.end(),
                        [](const common_chat_msg & msg) { return msg.role == "assistant" || msg.role == "tool"; });
                const size_t user_start = inputs.messages[n_system].role == "user" ? words_start_chars(n_system, 0) : 0;
                const size_t sys_end    = n_system_end > 0 ? n_system_end : user_start;
                const auto & last_sys   = inputs.messages[n_system - 1];
                size_t sys_text_len = last_sys.content.size();
                if (!last_sys.content_parts.empty()) {
                    sys_text_len = 0;
                    for (const auto & p : last_sys.content_parts) {
                        if (p.type == "text") {
                            sys_text_len += p.text.size();
                        }
                    }
                }
                const size_t sys_text_end = words_start_chars(n_system - 1, sys_text_len);
                const std::string sys_close = sys_text_end > 0 && sys_text_end <= sys_end
                        ? prompt.substr(sys_text_end, sys_end - sys_text_end)
                        : std::string();
                std::string user_open;
                if (n_system_end > 0 && user_start > n_system_end) {
                    user_open = prompt.substr(n_system_end, user_start - n_system_end);
                    if (!sys_close.empty()) {
                        const size_t last_close = user_open.rfind(sys_close);
                        if (last_close != std::string::npos) {
                            user_open = user_open.substr(last_close + sys_close.size());
                        }
                    }
                }
                json splice = {
                    { "system_end_chars", sys_end },
                    { "system_close",     sys_close },
                    { "user_open",        user_open },
                    { "has_reply",        has_reply },
                    { "has_user_extras",  false },
                    { "trim_ranges",      json::array() },
                };
                if (user_context_system && n_system == 2 && inputs.messages[1].content_parts.empty() &&
                        user_context_data_chars <= inputs.messages[1].content.size()) {
                    const std::string & context = inputs.messages[1].content;
                    const std::string before    = context.substr(0, context.size() - user_context_data_chars);
                    const size_t mode_end       = before.size() + (before.empty() ? 0 : 2) + user_context_mode_chars;
                    const bool has_mode         = user_context_data_chars > 0 && user_context_mode_chars > 0 &&
                                                  mode_end <= context.size() &&
                                                  (mode_end == context.size() || context.compare(mode_end, 2, "\n\n") == 0);
                    const size_t keep_len       = has_mode ? mode_end : before.size();
                    const size_t p_chars        = words_start_chars(1, keep_len);
                    if (p_chars > 0 && p_chars <= sys_end) {
                        splice["mode"]            = "system_context";
                        splice["prefix_chars"]    = p_chars;
                        splice["has_user_extras"] = keep_len < context.size();
                        llama_params["prefix_splice"] = std::move(splice);
                    } else if (sys_end > 0 && sys_end < prompt.size()) {
                        splice["mode"]         = "system_only";
                        splice["prefix_chars"] = sys_end;
                        llama_params["prefix_splice"] = std::move(splice);
                    }
                } else if (!user_context_system && n_context_chars > n_chars && n_context_chars <= prompt.size()) {
                    splice["mode"]         = "user_context";
                    splice["prefix_chars"] = n_context_chars;
                    if (!first_user_trim_window.empty() &&
                            prompt.compare(n_context_chars, first_user_trim_window.size(), first_user_trim_window) == 0) {
                        const size_t win_end = n_context_chars + first_user_trim_window.size();
                        size_t cursor = n_context_chars;
                        for (const std::string & piece : first_user_trim_pieces) {
                            const size_t pos = prompt.find(piece, cursor);
                            if (pos != std::string::npos && pos + piece.size() <= win_end) {
                                splice["trim_ranges"].push_back(json::array({ pos, piece.size() }));
                                cursor = pos + piece.size();
                            }
                        }
                        splice["has_user_extras"] = !splice["trim_ranges"].empty();
                    }
                    llama_params["prefix_splice"] = std::move(splice);
                } else if (sys_end > 0 && sys_end < prompt.size()) {
                    splice["mode"]         = "system_only";
                    splice["prefix_chars"] = sys_end;
                    llama_params["prefix_splice"] = std::move(splice);
                }
            }
        }
    }

    const auto append_input = [&](const std::string & text) {
        if (chat_params.prompt.size() + text.size() > size_t(INT32_MAX)) {
            throw std::invalid_argument("Chat prompt exceeds tokenizer byte limit");
        }
        chat_params.prompt_input_spans.push_back({int32_t(chat_params.prompt.size()), int32_t(text.size())});
        chat_params.prompt += text;
    };
    /* Append assistant prefilled message */
    if (prefill_assistant_message) {
        if (!last_message.content_parts.empty()) {
            for (auto & p : last_message.content_parts) {
                append_input(p.text);
            }
        } else {
            append_input(last_message.content);
        }
    }

    llama_params["chat_format"] = static_cast<int>(chat_params.format);
    llama_params["prompt"]      = chat_params.prompt;
    llama_params["chat_untracked_content"] = chat_params.untracked_content;
    llama_params["chat_input_spans"] = json::array();
    for (const auto & span : chat_params.prompt_input_spans) {
        llama_params["chat_input_spans"].push_back({span.offset, span.length});
    }
    if (!chat_params.grammar.empty()) {
        llama_params["grammar"]      = chat_params.grammar;
        llama_params["grammar_type"] = std::string("tool_calls");
    }
    llama_params["grammar_lazy"] = chat_params.grammar_lazy;
    auto grammar_triggers        = json::array();
    for (const auto & trigger : chat_params.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }
    llama_params["grammar_triggers"]  = grammar_triggers;
    llama_params["preserved_tokens"]  = chat_params.preserved_tokens;
    llama_params["generation_prompt"] = chat_params.generation_prompt;
    const json base_stops = llama_params["stop"];
    for (const auto & stop : chat_params.additional_stops) {
        llama_params["stop"].push_back(stop);
    }
    if (!chat_params.parser.empty()) {
        llama_params["chat_parser"] = chat_params.parser;
    }
    if (shown_chat_params) {
        json trimmed_syntax = {
            { "chat_format",       static_cast<int>(shown_chat_params->format) },
            { "grammar_lazy",      shown_chat_params->grammar_lazy },
            { "preserved_tokens",  shown_chat_params->preserved_tokens },
            { "generation_prompt", shown_chat_params->generation_prompt },
            { "stop",              base_stops },
        };
        if (!shown_chat_params->grammar.empty()) {
            trimmed_syntax["grammar"]      = shown_chat_params->grammar;
            trimmed_syntax["grammar_type"] = std::string("tool_calls");
        }
        auto shown_triggers = json::array();
        for (const auto & trigger : shown_chat_params->grammar_triggers) {
            server_grammar_trigger ct(trigger);
            shown_triggers.push_back(ct.to_json());
        }
        trimmed_syntax["grammar_triggers"] = std::move(shown_triggers);
        for (const auto & stop : shown_chat_params->additional_stops) {
            trimmed_syntax["stop"].push_back(stop);
        }
        if (!shown_chat_params->parser.empty()) {
            trimmed_syntax["chat_parser"] = shown_chat_params->parser;
        }
        llama_params["trimmed_chat_syntax"] = std::move(trimmed_syntax);
    }

    // Reasoning budget: pass parameters through to sampling layer
    {
        int reasoning_budget = opt.reasoning_budget;
        std::string reasoning_budget_suffix = opt.reasoning_budget_suffix;
        if (reasoning_budget == -1 && body.contains("thinking_budget_tokens")) {
            reasoning_budget = json_value(body, "thinking_budget_tokens", -1);
        }
        if (body.contains("reasoning_budget_suffix")) {
            reasoning_budget_suffix = json_value(body, "reasoning_budget_suffix", std::string());
        }

        if (!chat_params.thinking_end_tag.empty()) {
            llama_params["reasoning_budget_tokens"] = reasoning_budget;
            llama_params["reasoning_budget_start_tag"] = chat_params.thinking_start_tag;
            llama_params["reasoning_budget_end_tag"] = chat_params.thinking_end_tag;
            llama_params["reasoning_budget_message"] = opt.reasoning_budget_message;
            llama_params["reasoning_budget_suffix"] = reasoning_budget_suffix;
        }
    }

    // Handle "logprobs" field
    // TODO: The response format of this option is not yet OAI-compatible, but seems like no one really using it; We may need to fix it in the future
    if (json_value(body, "logprobs", false)) {
        if (has_tools && stream) {
            throw std::invalid_argument("logprobs is not supported with tools + stream");
        }
        llama_params["n_probs"] = json_value(body, "top_logprobs", 20);
    } else if (body.contains("top_logprobs") && !body.at("top_logprobs").is_null()) {
        throw std::invalid_argument("top_logprobs requires logprobs to be set to true");
    }

    // Copy remaining properties to llama_params
    // This allows user to use llama.cpp-specific params like "mirostat", ... via OAI endpoint.
    // See "launch_slot_with_task()" for a complete list of params supported by llama.cpp
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!llama_params.contains(item.key()) || item.key() == "n_predict") {
            llama_params[item.key()] = item.value();
        }
    }

    return llama_params;
}

json format_embeddings_response_oaicompat(
        const json & request,
        const std::string & model_name,
        const json & embeddings,
        bool use_base64) {
    json data = json::array();
    int32_t n_tokens = 0;
    int i = 0;
    for (const auto & elem : embeddings) {
        json embedding_obj;

        if (use_base64) {
            const auto& vec = json_value(elem, "embedding", json::array()).get<std::vector<float>>();
            const char* data_ptr = reinterpret_cast<const char*>(vec.data());
            size_t data_size = vec.size() * sizeof(float);
            embedding_obj = {
                {"embedding", base64::encode(data_ptr, data_size)},
                {"index", i++},
                {"object", "embedding"},
                {"encoding_format", "base64"}
            };
        } else {
            embedding_obj = {
                {"embedding", json_value(elem, "embedding", json::array())},
                {"index", i++},
                {"object", "embedding"}
            };
        }
        data.push_back(embedding_obj);

        n_tokens += json_value(elem, "tokens_evaluated", 0);
    }

    json res = json {
        {"model", json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", json {
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"data", data}
    };

    return res;
}

json format_response_rerank(
        const json & request,
        const std::string & model_name,
        const json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n) {
    int32_t n_tokens = 0;
    bool return_text = is_tei_format && json_value(request, "return_text", false);
    std::vector<json> elements; // Temporary vector to hold unsorted elements
    std::string score_label = is_tei_format ? "score" : "relevance_score";
    for (const auto & rank : ranks) {
        int index = json_value(rank, "index", 0);
        json elem = json{
            {"index", index},
            {score_label, json_value(rank, "score", 0.0)},
        };
        n_tokens += json_value(rank, "tokens_evaluated", 0);
        if (return_text) {
            elem["text"] = std::move(texts[index]);
        }
        elements.push_back(elem);
    }

    std::sort(elements.begin(), elements.end(), [score_label](const json& a, const json& b) {
        return json_value(a, score_label, 0.0) > json_value(b, score_label, 0.0);
    });

    elements.resize(std::min(top_n, (int)elements.size()));
    json results = elements;

    if (is_tei_format) return results;

    json res = json{
        {"model", json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", json{
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"results", results}
    };

    return res;
}


//
// other utils
//

// Summed in descending order the softmax's total reaches 1 at its first term, the largest; a term under half an ulp of
// the total then changes nothing, nor does any after it. Below max - 17.5 a term is expf() of less than -17.5, under
// 2.6e-8, while half an ulp of 1 is 2^-24, about 6e-8: the total needs only the logits at or above that, sorted, and
// the top n. Tokens of equal logit may come in another order than a sort of all of them gives.
std::vector<llama_token_data> get_token_probabilities(llama_context * ctx, int idx, size_t n, llama_token token,
                                                      float & token_p) {
    std::vector<llama_token_data> cur;

    const auto * logits = llama_get_logits_ith(ctx, idx);
    const llama_token * sampled_ids = llama_get_sampled_candidates_ith(ctx, idx);

    const int n_logits = llama_get_sampled_logits_count_ith(ctx, idx);

    cur.resize(n_logits);
    if (sampled_ids) {
        for (int i = 0; i < n_logits; i++) {
            cur[i] = llama_token_data{sampled_ids[i], logits[i], 0.0f};
        }
    } else {
        for (llama_token token_id = 0; token_id < n_logits; token_id++) {
            cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
        }
    }

    if (cur.empty()) {
        return cur;
    }
    const auto by_logit = [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; };
    float max_l = cur[0].logit;
    for (const auto & t : cur) {
        max_l = std::max(max_l, t.logit);
    }
    const float floor_l = max_l - 17.5f;
    auto head = std::partition(cur.begin(), cur.end(), [&](const llama_token_data & t) { return t.logit >= floor_l; });
    if (size_t(head - cur.begin()) < n) {
        head = cur.begin() + std::min(n, cur.size());
        std::partial_sort(cur.begin(), head, cur.end(), by_logit);
    } else {
        std::sort(cur.begin(), head, by_logit);
    }

    // apply softmax
    float cum_sum = 0.0f;
    for (auto it = cur.begin(); it != head; ++it) {
        float p = expf(it->logit - max_l);
        it->p = p;
        cum_sum += p;
    }
    for (auto it = cur.begin(); it != head; ++it) {
        it->p /= cum_sum;
    }
    for (const auto & t : cur) {
        if (t.id == token) {
            float p = expf(t.logit - max_l);
            token_p = p / cum_sum;
            break;
        }
    }

    cur.erase(head, cur.end());
    return cur;
}

std::string safe_json_to_str(const json & data) {
    return data.dump(-1, ' ', false, json::error_handler_t::replace);
}

// TODO: reuse llama_detokenize
template <class Iter>
static std::string tokens_to_str(const llama_vocab * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += common_token_to_piece(ctx, *begin);
    }

    return ret;
}

std::string tokens_to_str(llama_context * ctx, const llama_tokens & tokens) {
    auto model = llama_get_model(ctx);
    return tokens_to_str(llama_model_get_vocab(model), tokens.begin(), tokens.end());
}

std::string tokens_to_str(const llama_vocab * vocab, const llama_tokens & tokens) {
    return tokens_to_str(vocab, tokens.begin(), tokens.end());
}

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context * ctx, const llama_token token) {
    std::string out = token == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(ctx, token);

    // if the size is 1 and first bit is 1, meaning it's a partial character
    //   (size > 1 meaning it's already a known token)
    if (out.size() == 1 && (out[0] & 0x80) == 0x80) {
        std::stringstream ss;
        ss << std::hex << (out[0] & 0xff);
        std::string res(ss.str());
        out = "byte: \\x" + res;
    }

    return out;
}

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string format_oai_sse(const json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const json & data) {
        ss << "data: " <<
            safe_json_to_str(data) <<
            "\n\n"; // required by RFC 8895 - A message is terminated by a blank line (two line terminators in a row).
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string format_oai_resp_sse(const json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const json & event_obj) {
        ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
        ss << "data: " << safe_json_to_str(event_obj.at("data")) << "\n\n";
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string format_anthropic_sse(const json & data) {
    std::ostringstream ss;

    auto send_event = [&ss](const json & event_obj) {
        if (event_obj.contains("event") && event_obj.contains("data")) {
            ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
            ss << "data: " << safe_json_to_str(event_obj.at("data")) << "\n\n";
        } else {
            ss << "data: " << safe_json_to_str(event_obj) << "\n\n";
        }
    };

    if (data.is_array()) {
        for (const auto & event : data) {
            send_event(event);
        }
    } else {
        send_event(data);
    }

    return ss.str();
}

bool is_valid_utf8(const std::string & str) {
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(str.data());
    const unsigned char* end = bytes + str.length();

    while (bytes < end) {
        if (*bytes <= 0x7F) {
            // 1-byte sequence (0xxxxxxx)
            bytes++;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // 2-byte sequence (110xxxxx 10xxxxxx)
            if (end - bytes < 2 || (bytes[1] & 0xC0) != 0x80)
                return false;
            bytes += 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // 3-byte sequence (1110xxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 3 || (bytes[1] & 0xC0) != 0x80 || (bytes[2] & 0xC0) != 0x80)
                return false;
            bytes += 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // 4-byte sequence (11110xxx 10xxxxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 4 || (bytes[1] & 0xC0) != 0x80 ||
                (bytes[2] & 0xC0) != 0x80 || (bytes[3] & 0xC0) != 0x80)
                return false;
            bytes += 4;
        } else {
            // Invalid UTF-8 lead byte
            return false;
        }
    }

    return true;
}

llama_tokens format_prompt_infill(
        const llama_vocab * vocab,
        const json & input_prefix,
        const json & input_suffix,
        const json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const llama_tokens & tokens_prompt
    ) {
    // TODO: optimize this block by reducing memory allocations and movement

    // use FIM repo-level pattern:
    // ref: https://arxiv.org/pdf/2409.12186
    //
    // [FIM_REP]myproject
    // [FIM_SEP]filename0
    // extra chunk 0
    // [FIM_SEP]filename1
    // extra chunk 1
    // ...
    // [FIM_SEP]filename
    // [FIM_PRE]prefix[FIM_SUF]suffix[FIM_MID]prompt
    //
    llama_tokens extra_tokens;
    extra_tokens.reserve(n_ctx);

    auto tokens_prefix = tokenize_mixed(vocab, input_prefix, false, false);
    auto tokens_suffix = tokenize_mixed(vocab, input_suffix, false, false);

    if (llama_vocab_fim_rep(vocab) != LLAMA_TOKEN_NULL) {
        // TODO: make project name an input
        static const auto k_fim_repo = common_tokenize(vocab, "myproject\n", false, false);

        extra_tokens.push_back(llama_vocab_fim_rep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_repo.begin(), k_fim_repo.end());
    }
    for (const auto & chunk : input_extra) {
        // { "text": string, "filename": string }
        const std::string text     = json_value(chunk, "text",     std::string());
        const std::string filename = json_value(chunk, "filename", std::string("tmp"));

        if (llama_vocab_fim_sep(vocab) != LLAMA_TOKEN_NULL) {
            const auto k_fim_file = common_tokenize(vocab, filename + "\n", false, false);

            extra_tokens.insert(extra_tokens.end(), llama_vocab_fim_sep(vocab));
            extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
        } else {
            // chunk separator in binary form to avoid confusing the AI
            static const char k_chunk_prefix_str[] = {0x0a, 0x0a, 0x2d, 0x2d, 0x2d, 0x20, 0x73, 0x6e, 0x69, 0x70, 0x70, 0x65, 0x74, 0x20, 0x2d, 0x2d, 0x2d, 0x0a, 0x0a, 0x00};
            static const auto k_chunk_prefix_tokens = common_tokenize(vocab, k_chunk_prefix_str, false, false);

            extra_tokens.insert(extra_tokens.end(), k_chunk_prefix_tokens.begin(), k_chunk_prefix_tokens.end());
        }

        const auto chunk_tokens = common_tokenize(vocab, text, false, false);
        extra_tokens.insert(extra_tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
    }

    if (llama_vocab_fim_sep(vocab) != LLAMA_TOKEN_NULL) {
        // TODO: current filename
        static const auto k_fim_file = common_tokenize(vocab, "filename\n", false, false);

        extra_tokens.insert(extra_tokens.end(), llama_vocab_fim_sep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
    }

    // for now pick FIM context to fit in a batch (ratio prefix:suffix = 3:1, TODO: configurable?)
    const int n_prefix_take = std::min<int>(tokens_prefix.size(),                3*(n_batch/4));
    const int n_suffix_take = std::min<int>(tokens_suffix.size(), std::max<int>(0, (n_batch/4) - (2 + tokens_prompt.size())));

    SRV_DBG("n_prefix_take = %d, n_suffix_take = %d, total = %d\n", n_prefix_take, n_suffix_take, (n_prefix_take + n_suffix_take));

    // fill the rest of the context with extra chunks
    const int n_extra_take = std::min<int>(std::max<int>(0, n_ctx - (n_batch) - 2*n_predict), extra_tokens.size());

    tokens_prefix.erase(tokens_prefix.begin(), tokens_prefix.begin() + tokens_prefix.size() - n_prefix_take);
    tokens_suffix.resize(n_suffix_take);

    tokens_prefix.insert(tokens_prefix.begin(), llama_vocab_fim_pre(vocab));
    tokens_prefix.insert(tokens_prefix.end(),   tokens_prompt.begin(), tokens_prompt.end());
    tokens_suffix.insert(tokens_suffix.begin(), llama_vocab_fim_suf(vocab));

    auto embd_inp = spm_infill ? tokens_suffix : tokens_prefix;
    auto embd_end = spm_infill ? tokens_prefix : tokens_suffix;

    if (llama_vocab_get_add_bos(vocab)) {
        embd_inp.insert(embd_inp.begin(), llama_vocab_bos(vocab));
    }

    SRV_DBG("extra: n_ctx = %d, n_extra_take = %d, n_extra = %d\n", n_ctx, n_extra_take, (int) extra_tokens.size());

    // put the extra context before the FIM prefix
    embd_inp.insert(embd_inp.begin(), extra_tokens.end() - n_extra_take, extra_tokens.end());

    embd_inp.insert(embd_inp.end(), embd_end.begin(), embd_end.end());
    embd_inp.push_back(llama_vocab_fim_mid(vocab));

    return embd_inp;
}

server_tokens format_prompt_rerank(
        const struct llama_model * model,
        const struct llama_vocab * vocab,
        mtmd_context * mctx,
        const std::string & query,
        const std::string & doc) {
    server_tokens result = {};

    const char * rerank_prompt = llama_model_chat_template(model, "rerank");

    if (rerank_prompt != nullptr) {
        std::string prompt = rerank_prompt;
        string_replace_all(prompt, "{query}"   , query);
        string_replace_all(prompt, "{document}", doc  );
        server_tokens tokens = tokenize_input_subprompt(vocab, mctx, prompt, false, true);
        result.push_back(tokens);
    } else {
        // Get EOS token - use SEP token as fallback if EOS is not available
        server_tokens query_tokens = tokenize_input_subprompt(vocab, mctx, query, false, false);
        server_tokens doc_tokens   = tokenize_input_subprompt(vocab, mctx, doc,   false, false);
        llama_token eos_token = llama_vocab_eos(vocab);
        if (eos_token == LLAMA_TOKEN_NULL) {
            eos_token = llama_vocab_sep(vocab);
        }

        if (llama_vocab_get_add_bos(vocab)) {
            result.push_back(llama_vocab_bos(vocab));
        }
        result.push_back(query_tokens);
        if (llama_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
        if (llama_vocab_get_add_sep(vocab)) {
            result.push_back(llama_vocab_sep(vocab));
        }
        result.push_back(doc_tokens);
        if (llama_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
    }

    return result;
}
