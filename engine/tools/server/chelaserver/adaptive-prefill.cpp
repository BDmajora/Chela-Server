// SPDX-License-Identifier: Apache-2.0
#include "adaptive-prefill.h"
#include "../server-http.h"
extern "C" {
#include "sha256/sha256.h"
}

#include <algorithm>
#include <cctype>
#include <cstring>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

bool is_valid_sha256(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

size_t find_tokens(const llama_tokens & haystack, const llama_tokens & needle) {
    if (needle.empty() || needle.size() > haystack.size()) {
        return std::string::npos;
    }
    const auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end());
    return it == haystack.end() ? std::string::npos : size_t(it - haystack.begin());
}

bool ends_with_tokens(const llama_tokens & tokens, size_t len, const llama_tokens & suffix) {
    return !suffix.empty() && len >= suffix.size() &&
           std::equal(suffix.begin(), suffix.end(), tokens.begin() + (len - suffix.size()));
}

// Slice `data["prompt"]` starting at `cut_chars`, omitting sorted non-overlapping `remove_ranges`
// inside [cut_chars, prompt.size()), while keeping every surviving input span tracked literally.
server_prefix_tail tokenize_slice(const llama_vocab * vocab,
                                  const json & data,
                                  size_t cut_chars,
                                  const std::vector<std::pair<size_t, size_t>> & remove_ranges,
                                  const llama_tokens & prepend,
                                  size_t context_end_chars = 0,
                                  size_t context_branch_chars = 0) {
    const std::string & prompt = data.at("prompt").get_ref<const std::string &>();
    const json & spans         = data.at("chat_input_spans");
    if (cut_chars > prompt.size() || !spans.is_array()) {
        return {};
    }
    std::string out_prompt;
    out_prompt.reserve(prompt.size() - cut_chars);
    size_t cursor = cut_chars;
    for (const auto & [off, len] : remove_ranges) {
        if (off < cursor || off + len > prompt.size()) {
            return {};
        }
        out_prompt.append(prompt, cursor, off - cursor);
        cursor = off + len;
    }
    out_prompt.append(prompt, cursor, prompt.size() - cursor);
    if (out_prompt.empty() && prepend.empty()) {
        return {};
    }

    const auto map_pos = [&](size_t pos) -> size_t {
        size_t removed = 0;
        for (const auto & [off, len] : remove_ranges) {
            if (pos <= off) {
                break;
            }
            removed += std::min(pos - off, len);
        }
        return pos - cut_chars - removed;
    };

    json tail = {
        { "prompt",           std::move(out_prompt) },
        { "chat_input_spans", json::array() },
    };
    for (const auto & span : spans) {
        const size_t s_off = span.at(0).get<size_t>();
        const size_t s_len = span.at(1).get<size_t>();
        const size_t a     = std::max(s_off, cut_chars);
        const size_t b     = s_off + s_len;
        if (b <= a || a >= prompt.size()) {
            continue;
        }
        size_t seg = a;
        for (const auto & [off, len] : remove_ranges) {
            if (off + len <= seg) {
                continue;
            }
            if (off >= b) {
                break;
            }
            if (off > seg) {
                tail["chat_input_spans"].push_back({ map_pos(seg), off - seg });
            }
            seg = std::min(b, off + len);
        }
        if (b > seg) {
            tail["chat_input_spans"].push_back({ map_pos(seg), b - seg });
        }
    }

    try {
        server_prefix_tail result;
        llama_tokens body = tokenize_chat_prompt(vocab, tail, false);
        const size_t opening_end = data.value("conversation_prefix_chars", size_t(0));
        if (opening_end > cut_chars) {
            tail["conversation_prefix_chars"] = map_pos(opening_end);
            result.opening = server_prompt_prefix_tokens(vocab, tail, body, "conversation_prefix_chars", false);
        }
        const auto prefix_tokens_at = [&](size_t chars) -> int64_t {
            if (chars <= cut_chars || chars >= prompt.size()) {
                return 0;
            }
            const llama_tokens head = server_prompt_head_tokens(vocab, tail, map_pos(chars), false);
            size_t n = 0;
            while (n < head.size() && n < body.size() && head[n] == body[n]) {
                ++n;
            }
            return n > 0 && n < body.size() ? int64_t(n) : 0;
        };
        const int64_t branch_toks = prefix_tokens_at(context_branch_chars);
        const int64_t end_toks    = prefix_tokens_at(context_end_chars);
        if (end_toks > branch_toks) {
            result.context_end    = end_toks;
            result.context_branch = branch_toks;
        } else if (branch_toks > 0) {
            result.context_end = branch_toks;
        }
        if (!prepend.empty()) {
            result.suffix.reserve(prepend.size() + body.size());
            result.suffix.insert(result.suffix.end(), prepend.begin(), prepend.end());
            result.suffix.insert(result.suffix.end(), body.begin(), body.end());
            result.framing = prepend.size();
            if (result.opening > 0) {
                result.opening += int64_t(prepend.size());
            }
            if (result.context_end > 0) {
                result.context_end += int64_t(prepend.size());
            }
            if (result.context_branch > 0) {
                result.context_branch += int64_t(prepend.size());
            }
        } else {
            result.suffix = std::move(body);
        }
        return result;
    } catch (const std::exception &) {
        return {};
    }
}

std::string hash_conversation(const std::string & digest,
                              const std::string & session,
                              const llama_tokens & opening_tokens,
                              int64_t opening_len) {
    std::string key = digest;
    key.push_back('\0');
    if (!session.empty()) {
        key += session;
        key.push_back('\0');
    }
    const size_t count = opening_len > 0 && size_t(opening_len) <= opening_tokens.size()
            ? size_t(opening_len)
            : opening_tokens.size();
    for (size_t i = 0; i < count; ++i) {
        const uint32_t tok = static_cast<uint32_t>(opening_tokens[i]);
        key.push_back(char(tok & 0xff));
        key.push_back(char((tok >> 8) & 0xff));
        key.push_back(char((tok >> 16) & 0xff));
        key.push_back(char((tok >> 24) & 0xff));
    }
    unsigned char hash[SHA256_DIGEST_SIZE];
    sha256_hash(hash, reinterpret_cast<const unsigned char *>(key.data()), key.size());
    return std::string(reinterpret_cast<const char *>(hash), sizeof(hash));
}

} // namespace

bool server_adaptive_sessions::contains(const std::string & key) const {
    std::lock_guard<std::mutex> lock(mutex);
    return std::find(selected.begin(), selected.end(), key) != selected.end();
}

void server_adaptive_sessions::remember(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = std::find(selected.begin(), selected.end(), key);
    if (it != selected.end()) {
        selected.erase(it);
    }
    selected.push_back(key);
    if (selected.size() > 128) {
        selected.pop_front();
    }
}

void server_adaptive_sessions::clear() {
    std::lock_guard<std::mutex> lock(mutex);
    selected.clear();
}

std::string server_pinned_prefix_header(const server_http_req & req) {
    for (const auto & [key, value] : req.headers) {
        std::string lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "x-wici-prefill-prefix") {
            return is_valid_sha256(value) ? value : std::string();
        }
    }
    return {};
}

bool server_adaptive_prefill::worth_trimming(double estimated_seconds, int remaining_tokens) const {
    return has_trimmed() && estimated_seconds >= max_prefill_seconds && remaining_tokens > 0 &&
           trimmed.suffix.size() < size_t(remaining_tokens);
}

bool server_adaptive_prefill::append_tail(server_tokens & prefix,
                                          const server_prefix_tail & tail,
                                          size_t context_limit,
                                          int64_t & out_conversation_prefix,
                                          int64_t & out_context_prefix,
                                          int64_t * out_context_branch) {
    const auto & tokens = prefix.get_tokens();
    if (tokens.empty() || tail.suffix.empty()) {
        return false;
    }
    size_t overlap = std::min({ tokens.size(), tail.suffix.size(), tail.framing });
    while (overlap > 0 && !std::equal(tokens.end() - overlap, tokens.end(), tail.suffix.begin())) {
        --overlap;
    }
    if (tokens.size() + tail.suffix.size() - overlap >= context_limit) {
        return false;
    }
    const int64_t base = int64_t(tokens.size() - overlap);
    out_conversation_prefix = tail.opening > int64_t(overlap) ? base + tail.opening : 0;
    out_context_prefix      = tail.context_end > int64_t(overlap) ? base + tail.context_end : 0;
    if (out_context_branch != nullptr) {
        *out_context_branch = tail.context_branch > int64_t(overlap) ? base + tail.context_branch : 0;
    }
    for (size_t i = overlap; i < tail.suffix.size(); ++i) {
        prefix.push_back(tail.suffix[i]);
    }
    return true;
}

bool server_adaptive_prefill::build_prompt(const server_prompt_cache::published_entry & published,
                                           bool use_trimmed,
                                           size_t context_limit,
                                           server_tokens & out_tokens,
                                           server_prompt_points & out_points,
                                           int64_t & out_conversation_prefix,
                                           bool * out_used_trimmed) const {
    const llama_tokens * src_ptr = published.tokens.get_tokens_if_text_only();
    if (!active() || !src_ptr || src_ptr->empty()) {
        return false;
    }
    if (use_trimmed && !has_trimmed()) {
        return false;
    }
    const llama_tokens & src = *src_ptr;
    const auto checkpoint_before = [&](size_t limit) -> size_t {
        for (auto it = published.checkpoints.rbegin(); it != published.checkpoints.rend(); ++it) {
            if (size_t(*it) <= limit) {
                return size_t(*it);
            }
        }
        return 0;
    };

    size_t cut = 0;
    bool used_trimmed = use_trimmed;
    const server_prefix_tail * tail = use_trimmed ? &trimmed : &full;

    if (mode == splice_mode::system_context) {
        bool matched_anchor = false;
        if (anchor.size() >= 2) {
            if (ends_with_tokens(src, src.size(), anchor)) {
                cut = src.size();
                matched_anchor = true;
            } else {
                for (auto it = published.checkpoints.rbegin(); it != published.checkpoints.rend(); ++it) {
                    if (ends_with_tokens(src, size_t(*it), anchor)) {
                        cut = size_t(*it);
                        matched_anchor = true;
                        break;
                    }
                }
            }
        }
        if (!matched_anchor) {
            const size_t user_pos = find_tokens(src, user_open);
            cut = user_pos == std::string::npos ? src.size() : checkpoint_before(user_pos);
            if (cut == 0) {
                return false;
            }
            // If the fallback checkpoint already closed the system turn, inline user extras cannot
            // follow without reopening a turn; attach the clean post-system tail instead.
            if (!use_trimmed && ends_with_tokens(src, cut, system_close) && !trimmed.empty()) {
                tail = &trimmed;
                used_trimmed = true;
            }
        }
    } else if (mode == splice_mode::user_context) {
        const size_t user_pos = find_tokens(src, user_open);
        if (!user_open.empty() && user_pos == std::string::npos) {
            if (use_trimmed || system_fallback.empty()) {
                return false;
            }
            cut  = src.size();
            tail = &system_fallback;
        } else {
            cut = src.size();
        }
    } else { // system_only
        const size_t user_pos = find_tokens(src, user_open);
        cut = user_pos == std::string::npos ? src.size() : checkpoint_before(user_pos);
        if (cut == 0) {
            return false;
        }
    }

    if (cut == 0 || cut > src.size() || !tail || tail->empty()) {
        return false;
    }
    server_tokens prefix(llama_tokens(src.begin(), src.begin() + cut), false);
    int64_t conv_prefix = 0;
    int64_t ctx_prefix  = 0;
    int64_t ctx_branch  = 0;
    if (!append_tail(prefix, *tail, context_limit, conv_prefix, ctx_prefix, &ctx_branch)) {
        return false;
    }
    out_tokens              = std::move(prefix);
    out_points              = {};
    out_points.n_shared     = int64_t(cut);
    out_points.n_context    = ctx_prefix > int64_t(cut) ? ctx_prefix : 0;
    if (ctx_branch > int64_t(cut) && ctx_branch < out_points.n_context) {
        out_points.branch.push_back(ctx_branch);
        out_points.context_branch.push_back(ctx_branch);
    }
    out_conversation_prefix = conv_prefix;
    if (out_used_trimmed != nullptr) {
        *out_used_trimmed = used_trimmed;
    }
    return true;
}

server_adaptive_prefill server_client_prefix(const server_http_req & req,
                                             const json & data,
                                             const llama_vocab * vocab,
                                             const server_adaptive_sessions & sessions) {
    const std::string digest = server_pinned_prefix_header(req);
    if (digest.empty() || !vocab || !data.contains("prefix_splice") || !data.at("prefix_splice").is_object() ||
            !data.contains("prompt") || !data.at("prompt").is_string() ||
            !data.contains("chat_input_spans") || !data.at("chat_input_spans").is_array()) {
        return {};
    }
    std::string session;
    for (const auto & [key, value] : req.headers) {
        std::string lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "session_id" || lower == "x-claude-code-session-id") {
            session = value;
        }
    }

    const json & splice          = data.at("prefix_splice");
    const std::string mode_str   = splice.value("mode", std::string());
    const size_t prefix_chars    = splice.value("prefix_chars", size_t(0));
    const size_t sys_end_chars   = splice.value("system_end_chars", size_t(0));
    const size_t ctx_end_chars   = json_value(data, "context_prefix_chars", size_t(0));
    const std::string sys_close  = splice.value("system_close", std::string());
    const std::string user_open  = splice.value("user_open", std::string());
    const bool has_user_extras   = splice.value("has_user_extras", false);
    const bool has_reply         = splice.value("has_reply", false);

    server_adaptive_prefill plan;
    plan.digest    = digest;
    plan.has_reply = has_reply;
    if (!sys_close.empty()) {
        plan.system_close = common_tokenize(vocab, sys_close, false, true);
    }
    if (!user_open.empty()) {
        plan.user_open = common_tokenize(vocab, user_open, false, true);
    }

    if (mode_str == "system_context") {
        plan.mode = server_adaptive_prefill::splice_mode::system_context;
        const llama_tokens head = server_prompt_head_tokens(vocab, data, prefix_chars);
        if (!head.empty()) {
            const size_t keep = std::min<size_t>(6, head.size());
            plan.anchor.assign(head.end() - keep, head.end());
        }
        if (has_user_extras) {
            const size_t full_ctx_end    = std::max(sys_end_chars, ctx_end_chars);
            const size_t full_ctx_branch = ctx_end_chars > sys_end_chars ? sys_end_chars : 0;
            plan.full    = tokenize_slice(vocab, data, prefix_chars, {}, {}, full_ctx_end, full_ctx_branch);
            plan.trimmed = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close, ctx_end_chars);
        } else {
            plan.full = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close, ctx_end_chars);
        }
    } else if (mode_str == "user_context") {
        plan.mode            = server_adaptive_prefill::splice_mode::user_context;
        plan.full            = tokenize_slice(vocab, data, prefix_chars, {}, {}, ctx_end_chars);
        plan.system_fallback = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close, ctx_end_chars);
        if (has_user_extras && splice.contains("trim_ranges") && splice.at("trim_ranges").is_array()) {
            std::vector<std::pair<size_t, size_t>> ranges;
            for (const auto & item : splice.at("trim_ranges")) {
                if (item.is_array() && item.size() == 2) {
                    ranges.emplace_back(item[0].get<size_t>(), item[1].get<size_t>());
                }
            }
            if (!ranges.empty()) {
                plan.trimmed = tokenize_slice(vocab, data, prefix_chars, ranges, {}, ctx_end_chars);
            }
        }
    } else if (mode_str == "system_only") {
        plan.mode = server_adaptive_prefill::splice_mode::system_only;
        plan.full = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close, ctx_end_chars);
    } else {
        return {};
    }

    if (!plan.active()) {
        return {};
    }
    if (plan.has_trimmed()) {
        plan.conversation = hash_conversation(digest, session, plan.trimmed.suffix, plan.trimmed.opening);
        plan.continuing   = has_reply && sessions.contains(plan.conversation);
    }
    return plan;
}

int server_prefill_layer_index(const char * name, int n_layer) {
    if (!name || n_layer <= 0) {
        return -1;
    }
    const char * digits = nullptr;
    if (std::strncmp(name, "l_out-", 6) == 0) {
        digits = name + 6;
    } else if (std::strncmp(name, "l_last-", 7) == 0) {
        digits = name + 7;
    } else {
        return -1;
    }
    if (*digits < '0' || *digits > '9') {
        return -1;
    }
    int value = 0;
    for (const char * p = digits; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return -1;
        }
        value = value * 10 + (*p - '0');
        if (value >= n_layer) {
            return -1;
        }
    }
    return value;
}

void server_prefill_monitor::begin(int n_layer_in, int n_ubatch_in, int total_uncached_in,
                                   int batch_start_done_in, int batch_tokens_in, int trimmed_tokens_in,
                                   double prior_elapsed_s_in, int64_t now_us,
                                   double max_seconds_in, double min_sample_s_in) {
    n_layer            = n_layer_in;
    n_ubatch           = n_ubatch_in;
    total_uncached     = total_uncached_in;
    batch_start_done   = std::max(0, batch_start_done_in);
    batch_tokens       = std::max(0, batch_tokens_in);
    trimmed_tokens     = std::max(0, trimmed_tokens_in);
    max_seconds        = max_seconds_in;
    prior_elapsed_s    = std::max(0.0, prior_elapsed_s_in);
    min_sample_s       = std::max(0.0, min_sample_s_in);
    call_start_us      = now_us;
    anchor_us          = now_us;
    anchor_work_tokens = double(batch_start_done);
    ubatch_done_tokens = 0;
    ubatch_tokens      = std::min(std::max(1, n_ubatch), batch_tokens);
    max_layer_seen     = -1;
    pending_layer      = -1;
    anchor_layer       = -1;
    has_anchor         = false;
    ubatch_overflow    = false;
    triggered          = false;
    estimated_seconds  = 0.0;
    measured_tps       = 0.0;
    prev_target        = nullptr;
    self_target        = nullptr;

    if (n_layer < 2 || n_ubatch <= 0 || batch_tokens <= 0 || max_seconds <= 0.0 ||
            total_uncached - batch_start_done <= trimmed_tokens) {
        disarmed          = true;
        next_target_layer = n_layer;
        return;
    }

    disarmed = false;
    int warmup_layers = 0;
    if (n_layer >= 16) {
        warmup_layers = batch_start_done == 0 ? 2 : 1;
        stride        = std::max(4, n_layer / 8);
    } else if (n_layer >= 8) {
        warmup_layers = 1;
        stride        = std::max(2, n_layer / 4);
    } else if (n_layer >= 4) {
        warmup_layers = 1;
        stride        = 1;
    } else {
        warmup_layers = 0;
        stride        = 1;
    }

    if (warmup_layers > 0) {
        has_anchor        = false;
        anchor_layer      = warmup_layers - 1;
        // Check layer 0 first so an ultra-slow single-pass ubatch can trigger the warm-up safety
        // net immediately, while keeping `anchor_layer` as the steady-state rate anchor.
        next_target_layer = 0;
    } else {
        has_anchor        = true;
        anchor_layer      = -1;
        next_target_layer = 0;
    }
}

bool server_prefill_monitor::want_layer(int il, int actual_ubatch_tokens) {
    if (disarmed || triggered || il < 0 || il >= n_layer) {
        return false;
    }
    if (max_layer_seen < 0) {
        // Adopt the actual executing physical ubatch size on the first layer (prefill_refit may
        // have shrunk n_ubatch inside llama_decode after begin() snapshotted it).
        if (actual_ubatch_tokens > 0) {
            n_ubatch      = actual_ubatch_tokens;
            ubatch_tokens = std::min(batch_tokens, actual_ubatch_tokens);
        }
        max_layer_seen = il;
    } else if (il < max_layer_seen) {
        // Entered the next physical ubatch inside the same llama_decode() call.
        if (!ubatch_overflow) {
            ubatch_done_tokens = std::min(batch_tokens, ubatch_done_tokens + ubatch_tokens);
        }
        const int remaining_in_batch = std::max(0, batch_tokens - ubatch_done_tokens);
        max_layer_seen = il;
        if (ubatch_overflow || remaining_in_batch <= 0) {
            // A ubatch is still executing past our estimated batch total (stale initial n_ubatch
            // without a live token counter): keep the hard elapsed-time cap armed instead of disarming.
            ubatch_overflow   = true;
            ubatch_tokens     = 0;
            next_target_layer = stride - 1;
        } else {
            const int ubatch_limit = actual_ubatch_tokens > 0 ? actual_ubatch_tokens : n_ubatch;
            ubatch_tokens = std::min(ubatch_limit, remaining_in_batch);
            if (total_uncached - (batch_start_done + ubatch_done_tokens) <= trimmed_tokens) {
                disarmed          = true;
                next_target_layer = n_layer;
                return false;
            }
            const int step = (measured_tps > 0.0 && estimated_seconds < max_seconds * 0.5)
                    ? std::max(stride, n_layer / 4)
                    : stride;
            next_target_layer = step - 1;
            const bool final_ubatch = ubatch_done_tokens + ubatch_tokens >= batch_tokens;
            if (final_ubatch && next_target_layer >= n_layer - 1) {
                next_target_layer = n_layer;
                return false;
            }
        }
    } else {
        max_layer_seen = il;
    }
    if (il < next_target_layer) {
        return false;
    }
    pending_layer = il;
    return true;
}

bool server_prefill_monitor::on_layer_done(int il, int64_t now_us) {
    if (disarmed || triggered || il < 0 || il >= n_layer) {
        return !triggered;
    }
    const double call_elapsed_s  = std::max(0.0, double(now_us - call_start_us) / 1e6);
    const double total_elapsed_s = prior_elapsed_s + call_elapsed_s;
    if (ubatch_overflow) {
        if (total_elapsed_s >= max_seconds) {
            estimated_seconds = total_elapsed_s;
            triggered         = true;
            return false;
        }
        next_target_layer = il + stride;
        return true;
    }

    const int done_layers = il + 1;
    const double done_work = std::min(
            double(total_uncached),
            double(batch_start_done + ubatch_done_tokens) +
                    double(ubatch_tokens) * (double(done_layers) / double(n_layer)));
    const double remaining_work = double(total_uncached) - done_work;
    if (remaining_work <= double(trimmed_tokens)) {
        disarmed          = true;
        next_target_layer = n_layer;
        return true;
    }

    if (!has_anchor) {
        const double warmup_work = done_work - double(batch_start_done);
        if (warmup_work > 0.0 && call_elapsed_s > 0.0 &&
                (total_elapsed_s >= max_seconds || call_elapsed_s >= warmup_abort_seconds)) {
            const double tps       = warmup_work / call_elapsed_s;
            const double projected = total_elapsed_s + remaining_work / tps;
            measured_tps           = tps;
            estimated_seconds      = projected;
            if (total_elapsed_s >= max_seconds || projected >= max_seconds) {
                triggered = true;
                return false;
            }
        }
        if (il < anchor_layer) {
            next_target_layer = anchor_layer;
        } else {
            has_anchor         = true;
            anchor_us          = now_us;
            anchor_work_tokens = done_work;
            next_target_layer  = il + stride;
        }
    } else {
        const double delta_work = done_work - anchor_work_tokens;
        const double dt         = double(now_us - anchor_us) / 1e6;
        if (delta_work > 0.0 && dt > 0.0) {
            const double tps       = delta_work / dt;
            const double projected = total_elapsed_s + remaining_work / tps;
            measured_tps           = tps;
            estimated_seconds      = projected;
            if (total_elapsed_s >= max_seconds || (dt >= min_sample_s && projected >= max_seconds)) {
                triggered = true;
                return false;
            }
        } else if (total_elapsed_s >= max_seconds) {
            estimated_seconds = total_elapsed_s;
            triggered         = true;
            return false;
        }
        const int step = (measured_tps > 0.0 && estimated_seconds < max_seconds * 0.5)
                ? std::max(stride, n_layer / 4)
                : stride;
        next_target_layer = il + step;
    }

    const bool final_ubatch = ubatch_done_tokens + ubatch_tokens >= batch_tokens;
    if (final_ubatch && next_target_layer >= n_layer - 1) {
        next_target_layer = n_layer;
    }
    return true;
}

bool server_prefill_monitor::eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * self = static_cast<server_prefill_monitor *>(user_data);
    if (ask) {
        const bool prev_need = self->prev_cb ? self->prev_cb(t, true, self->prev_user_data) : false;
        const int  il          = server_prefill_layer_index(ggml_get_name(t), self->n_layer);
        const int  live_ubatch = (il >= 0 && self->ubatch_fn) ? self->ubatch_fn(self->ubatch_user_data) : 0;
        const bool self_need   = il >= 0 && self->want_layer(il, live_ubatch);
        self->prev_target    = prev_need ? t : nullptr;
        self->self_target    = self_need ? t : nullptr;
        return prev_need || self_need;
    }
    if (self->prev_cb && self->prev_target == t) {
        self->prev_target = nullptr;
        if (!self->prev_cb(t, false, self->prev_user_data)) {
            self->self_target = nullptr;
            return false;
        }
    }
    if (self->self_target == t) {
        self->self_target = nullptr;
        return self->on_layer_done(self->pending_layer, ggml_time_us());
    }
    return true;
}

bool server_prefill_monitor::check_between_batches(int total_uncached, int done_tokens, int trimmed_tokens,
                                                   double elapsed_s, double max_seconds,
                                                   double & out_estimated_seconds, double & out_tps) {
    const int remaining = total_uncached - done_tokens;
    if (done_tokens <= 0 || remaining <= trimmed_tokens || elapsed_s <= 0.0 || max_seconds <= 0.0) {
        return false;
    }
    out_tps               = double(done_tokens) / elapsed_s;
    out_estimated_seconds = elapsed_s + double(remaining) / out_tps;
    return elapsed_s >= max_seconds || (elapsed_s >= min_sample_seconds && out_estimated_seconds >= max_seconds);
}
