// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

struct server_fast_title_result {
    bool                   stream = false;
    nlohmann::ordered_json payload; // API JSON object (stream=false) or SSE event array (stream=true)
    std::string            title;
};

// Synthesize an immediate OpenAI Responses API reply for app-generated conversation title jobs (e.g. ChatGPT desktop
// app, Codex CLI) whose text.format JSON schema asks only for a title (and optional description) from a "User prompt:"
// block. This avoids paying a full model prefill and evicting the active chat KV cache on a single-slot server.
// Returns std::nullopt if the request does not match or if CHELASERVER_DISABLE_FAST_TITLE is set to a non-zero value.
std::optional<server_fast_title_result> server_responses_fast_title(
    const nlohmann::ordered_json & body,
    const std::string &            default_model = std::string());

// Synthesize an immediate Anthropic Messages API reply for app-generated session title jobs from Claude Code CLI
// (<session>...</session> returning {"title": ...}) and Claude Desktop (<description>...</description> returning
// <title>...</title> and optional <branch>claude/...</branch>).
// Returns std::nullopt if the request does not match or if CHELASERVER_DISABLE_FAST_TITLE is set to a non-zero value.
std::optional<server_fast_title_result> server_anthropic_fast_title(
    const nlohmann::ordered_json & body,
    const std::string &            default_model = std::string());
