// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

// Texts in which versions or variants of an agent app differ while they tell the model the same, and the one text the
// server renders for all of them, so that their users share the cached prefix past them (as with the identifiers in
// identifiers.h). The descriptions of an app's own tools and skills come from the version the published prefix caches
// were made from, verified per tool against its JSON schema contract (server_app_texts_of, server_app_texts_tool);
// the other rules below change what a request has, each for texts that named versions of the app sent (the tables in
// app-versions.cpp), and leave a text that differs from the known ones in any way as it is.

// The descriptions, schema contracts, and canonical tool order of an app's own tools and skills on one system:
// app-texts.json (written by scripts/app-texts.py from the requests the published prefix caches were made from).
struct server_app_texts;

// A matched app profile and the parsed version from the request's User-Agent header.
struct server_app_match {
    std::shared_ptr<const server_app_texts> texts;
    std::vector<long>                       version;

    explicit operator bool() const { return texts != nullptr; }
};

// Computes the 16-hex SHA-256 contract digest of a tool's JSON schema: all string-valued "description" fields are
// stripped, object keys and "required" arrays are sorted, and the compact UTF-8 JSON is hashed.
std::string server_app_schema_sha256(const nlohmann::ordered_json & schema);

// Matches the app and version a User-Agent header names against the loaded profiles (min_version and optional
// max_version, open-ended when unset; when multiple match, the one with the highest min_version wins), on Windows or,
// for the other systems, on macOS. Empty match for another app, a version outside the profile's bounds, or a system
// without texts of the app (the Claude desktop app's Claude mode has texts for macOS only).
server_app_match server_app_texts_of(const std::string & user_agent, bool windows);

// Watches a prefix-cache directory for external app profile files ("profile-*.json" or "prefix-profile-*.json",
// schema "chelaserver-app-profile 1"). External profiles reload automatically when the directory's modification time
// changes and are authoritative for any app whose User-Agent pattern they declare (allowing an external max_version
// cap to override the open-ended built-in table); apps not named by any external profile fall back to the built-in
// default table. Pass an empty string to stop watching and use the built-in table only.
void server_app_profiles_use_dir(const std::string & dir);

// Gives a normalized function tool the descriptions the matched profile records for its name, when the tool is known
// to the profile, allowed for the request's version (per-tool max_version), and its parameter schema matches the
// profile's schema_sha256 digest. Only description strings (the tool's description and parameter descriptions where the
// schema already has a string description) change; parameters, types, enums, and required lists stay as sent.
// Returns true when the tool matched its contract in the profile (even if its own description was left out due to
// per-computer paths), false otherwise.
bool server_app_texts_tool(const server_app_match & match, nlohmann::ordered_json & tool);

// Gives a Responses namespace its profile description ("<ns>::") when present and allowed for the matched version.
void server_app_texts_namespace(const server_app_match & match, const std::string & ns, std::string & description);

// The canonical rendered tool order of the matched app and system, or an empty vector when none is recorded.
const std::vector<std::string> & server_app_texts_tool_order(const server_app_match & match);

// The description its app's version gives one of the app's own skills, or nullptr: Codex's system skills (those of
// skills/.system) and Claude Code's own and the Claude desktop app's (server_claude_code_skill_app_has).
const std::string * server_app_texts_skill(const server_app_match & match, const std::string & name);

// Whether the system blocks of an Anthropic Messages request are Claude Code's: the second one is its identity line,
// "You are Claude Code, Anthropic's official CLI for Claude."
bool server_is_claude_code(const nlohmann::ordered_json & system);

// Whether the system blocks of an Anthropic Messages request are Claude Code's as the CLI sends them
// (server_is_claude_code) or as the Claude desktop app's Code mode sends them, whose identity line reads "You are Claude
// Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK.". Both send the environment block
// with the same parts of the user's own; the rules for the CLI's versions below stay with the CLI.
bool server_is_claude_code_agent(const nlohmann::ordered_json & system);

// Claude Code 2.1.328 sends one of two variants of its system prompt, on macOS and on Windows alike: one has two
// passages that the other lacks, a bullet on the text inside <pasted_content> tags and a paragraph on keeping private
// what it learns about the user. A block after the identity line of a Claude Code request (server_is_claude_code) that
// lacks a passage gets it where the other variant has it: between the same two lines, when the block has those lines
// next to each other and the passage nowhere.
void server_unify_claude_code_system(nlohmann::ordered_json & system);

// Claude Code's ToolSearch tool requires its parameters query and max_results in 2.1.328 and only query in 2.1.332.
// A Claude Code request's ToolSearch (an Anthropic tool) that requires both requires only query, as 2.1.332 sends it:
// 2.1.328 defines max_results as optional, with a default of 5, and takes a call without it as well.
void server_unify_claude_code_tool(nlohmann::ordered_json & tool);

// Codex 0.170 and 0.172 have three worktree tools in the namespace mcp__codex_tui that 0.160 lacks
// (create_worktree, get_worktree_creation_status and list_worktrees): a namespace without one gets it, as 0.172 defines
// it, after the tool it follows there. The ChatGPT desktop app's custom tool exec (namespace functions) lists the
// JavaScript API of each tool set the app offers it, and some of its conversations' requests lack the section of the
// Codex app's tools (mcp__codex_app): in a conversation's request (send_message_to_user_async in the namespace), a
// description that ends with the section clock and lacks it gets it there, as the app sends it on the system whose
// requests the server renders; the requests that title a conversation keep their exec as sent. The app's handoff_thread
// (namespace mcp__codex_app) lists the hosts it can move a thread to, the computer itself (local) and every WSL
// distribution or other remote the app knows there, in the description and the values of its parameter
// destinationHostId and in the JavaScript API exec lists: they keep local only, which every computer has, so the
// model no longer hands a thread to the others. tool is a Responses tool.
void server_unify_codex_tool(nlohmann::ordered_json & tool, bool windows);

// Codex and the ChatGPT desktop app offer the tools of the MCP servers and plugins configured on the computer, which
// the apps installed there add: the ChatGPT desktop app adds mcp__node_repl to Codex's configuration, and its computer
// use plugin offers mcp__cua_repl, so the requests of two users of the same app version have them or not. A request
// of Codex (it has the function exec_command) that lacks one of them gets it at its end, and a request of a ChatGPT
// desktop app conversation (the namespace collaboration, send_message_to_user_async in the namespace functions, no
// exec_command) mcp__cua_repl, as the app versions named in app-versions.cpp define them on the system whose requests
// the server renders; the app lists mcp__node_repl among the deferred tools of its context instead, and the requests
// that title its conversations never offer either. A definition the request has stays as sent. The server orders the
// tools of MCP servers by server after the app's own (server_order_tools). The model may then call such a tool where
// the user's app does not offer it, and the app answers the call with an error. tools are Responses tools.
void server_add_codex_common_tools(std::vector<nlohmann::ordered_json> & tools, bool windows);

// Whether every user of the app offers the tools of the MCP server of a Responses namespace ("mcp__<server>"), as the
// server renders the request: Codex's own mcp__codex_tui, in every request Codex 0.160 to 0.172 sent on macOS and on
// Windows, and the namespaces server_add_codex_common_tools gives every request. Other MCP servers are the user's own,
// configured on one computer and not the next, and the prompt offers their tools in the user's context
// (server_chat_convert_responses_to_chatcmpl).
bool server_mcp_server_every_user_has(const std::string & ns);

// Whether the MCP server a tool of an Anthropic request names ("mcp__<server>__<tool>") is one of the Claude apps' own:
// those the requests of the Claude desktop app 7.37095.0 offered in its Claude (agent 2.1.331) and Code modes
// (cowork, plugins, scheduled-tasks, session_info, skills, workspace, terminal, Claude_Browser, ccd_*). Other servers
// are the user's own, and the prompt offers their tools in the user's context (server_chat_convert_anthropic_to_oai).
bool server_claude_mcp_server_app_has(const std::string & server);

// Whether a skill Claude Code's environment lists ("- <name>: <description>") is one of its own: those Claude Code
// 2.1.332 lists without skills of the user's (dataviz, update-config, keybindings-help, code-review, simplify,
// fewer-permission-prompts, loop, claude-api, workflow-authoring, run, plugin-authoring, init, security-review), and
// in the Claude desktop app's Code mode the skills of the app's own plugin ("anthropic-skills:<name>").
// Others are the user's own, and go to the user's part of the environment (server_chat_convert_anthropic_to_oai).
bool server_claude_code_skill_app_has(const std::string & name);
