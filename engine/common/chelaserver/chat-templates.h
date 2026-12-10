// SPDX-License-Identifier: MIT
#pragma once
#include "../chat.h"
#include "../chat-auto-parser.h"
#include <functional>
#include <optional>

namespace chelaserver { namespace chat {
using json = nlohmann::ordered_json;
// Borrow the existing common helpers; no renderer/iterator copies or state.
using render = std::string (*)(const common_chat_template &, const autoparser::generation_params &,
    const std::optional<json> &, const std::optional<json> &, const std::optional<json> &,
    std::vector<llama_tokenize_input_span> *);
using for_each = void (*)(const json &, const std::function<void(const json &)> &);
using for_each_parameter = void (*)(const json &,
    const std::function<void(const std::string &, const json &, bool)> &);
struct services { render apply; for_each functions; for_each_parameter parameters; };
void configure_muse_caps(common_chat_template *, common_chat_template *);
// Template variables that keep a sent assistant message rendering the same whatever follows it; set before the
// launch's and the request's own kwargs, which override them.
void keep_history_stable(const std::string & source, json & extra_context);
// Move Qwen4's "Reasoning effort is set to <effort>." directive after the leading tools and system/developer
// blocks (right before the first non-system turn) so requests at different efforts reuse the same prefix cache.
// Returns true if the template matched the expected Qwen4 structure and was rewritten; leaves source untouched otherwise.
bool normalize_qwen4_reasoning_effort(std::string & source);
common_chat_params deepseek(const common_chat_template &, const autoparser::generation_params &,
    bool v41, services);
common_chat_params muse(const common_chat_template &, const autoparser::generation_params &, services);
}} // namespace chelaserver::chat
