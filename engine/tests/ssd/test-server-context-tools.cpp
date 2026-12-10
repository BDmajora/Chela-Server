// SPDX-License-Identifier: Apache-2.0
// The tools of the user's own MCP servers, which not every user of an app has (tools/server/chelaserver/app-versions.h):
// the conversion of a Responses request offers them as text at the end of the user's context, the prompt leaves them
// out of the template's tools, and the grammar and the parser of the reply take them (SERVER_CONTEXT_TOOLS); the MCP
// tools every user has, Codex's own and those the server gives every request, stay with the template's. Run from the
// engine's source folder, for the chat templates in models/templates.

#include "server-chat.h"
#include "server-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void require(bool condition, const std::string & message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        std::exit(1);
    }
}

static std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "cannot read " + path);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

static size_t count_of(const std::string & text, const std::string & part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) {
        ++n;
    }
    return n;
}

static json namespace_of(const std::string & name, const std::string & description, const json & tools) {
    return { { "type", "namespace" }, { "name", name }, { "description", description }, { "tools", tools } };
}

static json function_of(const std::string & name, const std::string & description, const json & parameters) {
    return { { "type", "function" }, { "name", name }, { "description", description }, { "strict", false },
             { "parameters", parameters } };
}

static const std::string APP         = "You are Codex, a coding agent.";
static const std::string PERMISSIONS = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";

// A Codex request, trimmed: the app's instructions, the user's context, a question; Codex's own exec_command and
// mcp__codex_tui, the ChatGPT desktop app's mcp__node_repl, and with `user_servers` the tools of two MCP servers the
// user configured, the latter with two tools. `context` is the user's context; none leaves the developer message out.
static json codex_request(bool user_servers, const std::string & context = PERMISSIONS) {
    json tools = json::array({
        function_of("exec_command", "Runs a command.",
                    { { "type", "object" }, { "properties", { { "cmd", { { "type", "string" } } } } },
                      { "required", json::array({ "cmd" }) } }),
        namespace_of("mcp__codex_tui", "Tools in the mcp__codex_tui namespace.",
                     json::array({ function_of("create_thread", "Creates a thread.",
                                               { { "type", "object" }, { "properties", json::object() } }) })),
    });
    if (user_servers) {
        tools.push_back(namespace_of(
            "mcp__tickets", "Tools in the mcp__tickets namespace.",
            json::array({ function_of("lookup_ticket", "Look up a support ticket by its id.",
                                      { { "type", "object" },
                                        { "properties", { { "id", { { "type", "string" }, { "description", "The ticket id." } } } } },
                                        { "required", json::array({ "id" }) } }) })));
        tools.push_back(namespace_of(
            "mcp__docs", "Docs.",
            json::array({ function_of("search", "Search the docs \xe2\x80\x94 titles first.",
                                      { { "type", "object" }, { "properties", { { "query", { { "type", "string" } } } } },
                                        { "required", json::array({ "query" }) } }),
                          function_of("open_page", "Open a page.",
                                      { { "type", "object" }, { "properties", json::object() } }) })));
    }
    tools.push_back(namespace_of("mcp__node_repl", "Node REPL.",
                                 json::array({ function_of("js", "Run JavaScript.",
                                                           { { "type", "object" }, { "properties", json::object() } }) })));
    json input = json::array({
        { { "role", "developer" }, { "content", json::array({ { { "type", "input_text" }, { "text", APP } } }) } },
    });
    if (!context.empty()) {
        input.push_back({ { "role", "developer" },
                          { "content", json::array({ { { "type", "input_text" }, { "text", context } } }) } });
    }
    input.push_back({ { "role", "user" }, { "content", "Look up ticket T-1024." } });
    return { { "model", "m" }, { "input", input }, { "tools", tools } };
}

static std::vector<std::string> names_of(const json & tools) {
    std::vector<std::string> names;
    for (const auto & tool : tools) {
        names.push_back(tool.at("function").at("name").get<std::string>());
    }
    return names;
}

// The text the user's context ends with for codex_request(true): the tools of mcp__docs, then mcp__tickets (in the
// order of the servers' names), each a line as the chat templates write a tool.
static const std::string CONTEXT_TOOLS_TEXT =
    "# More tools\n\nThe user's MCP servers add the functions below. Call them the way you call the functions declared "
    "earlier in this prompt, with a tool call, not through exec_command or another tool. When a request matches one of "
    "them, call it directly.\n\n<tools>\n"
    R"({"type": "function", "function": {"name": "mcp__docs::search", "description": "Docs.\nSearch the docs )"
    "\xe2\x80\x94"
    R"( titles first.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": )"
    R"(["query"]}}})"
    "\n"
    R"({"type": "function", "function": {"name": "mcp__docs::open_page", "description": "Docs.\nOpen a page.", )"
    R"("parameters": {"type": "object", "properties": {}}}})"
    "\n"
    R"({"type": "function", "function": {"name": "mcp__tickets::lookup_ticket", "description": "Tools in the )"
    R"(mcp__tickets namespace.\nLook up a support ticket by its id.", "parameters": {"type": "object", "properties": )"
    R"({"id": {"type": "string", "description": "The ticket id."}}, "required": ["id"]}}})"
    "\n</tools>";

static void test_conversion() {
    const json chat = server_chat_convert_responses_to_chatcmpl(codex_request(true));
    const std::vector<std::string> names = names_of(chat.at("tools"));
    for (const char * name : { "exec_command", "mcp__codex_tui::create_thread", "mcp__tickets::lookup_ticket",
                               "mcp__docs::search", "mcp__docs::open_page", "mcp__node_repl::js", "mcp__cua_repl::js" }) {
        require(std::find(names.begin(), names.end(), name) != names.end(),
                std::string("the request keeps every tool, for the grammar and the parser: ") + name);
    }
    require(chat.at(SERVER_CONTEXT_TOOLS) ==
                json::array({ "mcp__docs::search", "mcp__docs::open_page", "mcp__tickets::lookup_ticket" }),
            "the tools of the user's own servers are the context's, the apps' stay: " + chat.at(SERVER_CONTEXT_TOOLS).dump());
    const std::string context = chat.at("messages").at(1).at("content").get<std::string>();
    require(context == PERMISSIONS + "\n\n" + CONTEXT_TOOLS_TEXT, "the context ends with them: " + context);
    require(chat.at(SERVER_USER_CONTEXT_DATA_CHARS) == CONTEXT_TOOLS_TEXT.size() + 2, "as data");

    // after the other data at the end of the context
    const std::string approved = "\n\n## Approved command prefixes\n- [\"git\", \"status\"]";
    const std::string roots    = "\n The writable root is `/tmp/p`.\n</permissions instructions>";
    const std::string with_approved =
        "<permissions instructions>\nApproval policy is `on-request`." + approved + roots;
    const json chat_approved = server_chat_convert_responses_to_chatcmpl(codex_request(true, with_approved));
    const std::string data   = approved.substr(2) + "\n\n" + CONTEXT_TOOLS_TEXT;
    require(chat_approved.at("messages").at(1).at("content") ==
                "<permissions instructions>\nApproval policy is `on-request`." + roots + "\n\n" + data,
            "the tools come after the approved commands: " + chat_approved.at("messages").at(1).dump());
    require(chat_approved.at(SERVER_USER_CONTEXT_DATA_CHARS) == data.size() + 2, "both are data");

    // a request without them, or without the user's context, or with no tool for the template, stays as before
    const json alone = server_chat_convert_responses_to_chatcmpl(codex_request(false));
    require(!alone.contains(SERVER_CONTEXT_TOOLS) && !alone.contains(SERVER_USER_CONTEXT_DATA_CHARS) &&
                alone.at("messages").at(1).at("content") == PERMISSIONS,
            "a request without such tools: " + alone.dump());
    const json no_context = server_chat_convert_responses_to_chatcmpl(codex_request(true, ""));
    require(!no_context.contains(SERVER_CONTEXT_TOOLS) && names_of(no_context.at("tools")) == names,
            "a request without the user's context offers them with the others");
    json only_theirs = codex_request(true);
    only_theirs["tools"] = json::array({ only_theirs.at("tools").at(2), only_theirs.at("tools").at(3) });
    require(!server_chat_convert_responses_to_chatcmpl(only_theirs).contains(SERVER_CONTEXT_TOOLS),
            "a request with no other tool offers them with the template");
}

struct rendered {
    std::string prompt;
    json        params;
};

static rendered render(const server_chat_params & opt, json chat) {
    std::vector<raw_buffer> files;
    const json params = oaicompat_chat_params_parse(chat, opt, files);
    require(!params.contains(SERVER_CONTEXT_TOOLS), "the request field is not passed on");
    return { params.at("prompt").get<std::string>(), params };
}

// With a model's template: the prompt offers the tools once, in the context; the grammar and the parser take them; a
// user without them shares the prompt up to where the data starts, where the server keeps a state.
static void test_rendered(const std::string & template_path, bool json_tool_lines) {
    server_chat_params opt{};
    opt.use_jinja         = true;
    opt.prefill_assistant = true;
    opt.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.tmpls             = common_chat_templates_init(nullptr, read_file(template_path));
    opt.reasoning         = common_chat_templates_reasoning(opt.tmpls.get());

    const json chat = server_chat_convert_responses_to_chatcmpl(codex_request(true));
    const rendered with = render(opt, chat);
    const std::string where = " (" + template_path + ")";
    for (const char * name : { "mcp__tickets::lookup_ticket", "mcp__docs::search", "mcp__docs::open_page" }) {
        require(count_of(with.prompt, name) == 1, std::string("the prompt offers ") + name + " once" + where);
    }
    const size_t text_at = with.prompt.find(CONTEXT_TOOLS_TEXT);
    require(text_at != std::string::npos && with.prompt.find(PERMISSIONS) < text_at &&
                with.prompt.find("mcp__codex_tui::create_thread") < with.prompt.find(PERMISSIONS) &&
                with.prompt.find("mcp__node_repl::js") < with.prompt.find(PERMISSIONS) &&
                with.prompt.find("mcp__cua_repl::js") < with.prompt.find(PERMISSIONS),
            "the user's servers in the context, the apps' with the template's tools" + where + ": " + with.prompt);
    for (const char * key : { "grammar", "chat_parser" }) {
        const std::string text = json_value(with.params, key, std::string());
        require(text.find("mcp__tickets::lookup_ticket") != std::string::npos &&
                    text.find("mcp__docs::open_page") != std::string::npos &&
                    text.find("exec_command") != std::string::npos,
                std::string("the ") + key + " takes every tool" + where);
    }

    // the data point: where the text starts, also a point in the user's context
    const size_t data_at = with.prompt.find("\n\n" + CONTEXT_TOOLS_TEXT);
    const json points    = json_value(with.params, "context_branch_points_chars", json::array());
    require(std::find(points.begin(), points.end(), json(data_at)) != points.end(),
            "a state is kept where the data starts" + where + ": " + with.params.dump());

    // another user, without those servers, shares the prompt up to there
    const rendered other = render(opt, server_chat_convert_responses_to_chatcmpl(codex_request(false)));
    require(other.prompt.compare(0, data_at, with.prompt, 0, data_at) == 0,
            "a user without the servers shares the prompt up to the data" + where + ": " + other.prompt);

    // the lines are those the template writes for the tools in its own list (Qwen3.6: `tool | tojson`)
    if (json_tool_lines) {
        json shown = chat;
        shown.erase(SERVER_CONTEXT_TOOLS);
        shown.erase(SERVER_USER_CONTEXT_DATA_CHARS);
        shown["messages"][1]["content"] = PERMISSIONS;
        const rendered listed = render(opt, shown);
        for (size_t at = CONTEXT_TOOLS_TEXT.find("\n{"); at != std::string::npos;
             at = CONTEXT_TOOLS_TEXT.find("\n{", at + 1)) {
            const std::string line = CONTEXT_TOOLS_TEXT.substr(at + 1, CONTEXT_TOOLS_TEXT.find('\n', at + 1) - at - 1);
            require(listed.prompt.find("\n" + line + "\n") != std::string::npos,
                    "the template writes the same line: " + line + where + ": " + listed.prompt);
        }
    }
}

// A Claude desktop app request: the tools of the user's own MCP servers go between the environment block and the
// user's words, past the state kept where the context ends; the app's own servers stay with the template's tools.
static const std::string CLAUDE_ENV =
    "<system-reminder>\n# Environment\nYou have been invoked in the following environment: \n"
    " - Primary working directory: /private/var/empty\n</system-reminder>\n\n"
    "<system-reminder>\nToday's date is 2026-12-01.\n</system-reminder>";

static json claude_request(bool user_server, bool environment = true) {
    const auto tool = [](const std::string & name, const std::string & description) {
        return json{ { "name", name }, { "description", description },
                     { "input_schema", { { "type", "object" }, { "properties", { { "id", { { "type", "string" } } } } } } } };
    };
    json tools = json::array({ tool("Read", "Reads a file."), tool("mcp__cowork__present_files", "Presents files."),
                               tool("mcp__ccd_session__spawn_task", "Spawns a task.") });
    if (user_server) {
        tools.push_back(tool("mcp__tickets__lookup_ticket", "Look up a support ticket by its id."));
    }
    json messages = json::array({ { { "role", "user" }, { "content", json::array({ { { "type", "text" }, { "text", "hi" } } }) } } });
    if (environment) {
        messages.push_back({ { "role", "system" }, { "content", CLAUDE_ENV } });
    }
    return { { "system", json::array({ { { "type", "text" }, { "text", "You are a Claude agent, built on Anthropic's Claude Agent SDK." } },
                                       { { "type", "text" }, { "text", "Claude is operating as an agent inside the Claude desktop app." } } }) },
             { "messages", messages }, { "tools", tools }, { "max_tokens", 16 } };
}

static void test_claude_conversion() {
    const json chat = server_chat_convert_anthropic_to_oai(claude_request(true));
    require(chat.at(SERVER_CONTEXT_TOOLS) == json::array({ "mcp__tickets__lookup_ticket" }),
            "the user's server is the context's, the app's stay: " + json_value(chat, SERVER_CONTEXT_TOOLS, json()).dump());
    const std::string first = chat.at("messages").at(1).at("content").at(0).at("text");
    const std::string text =
        "# More tools\n\nThe user's MCP servers add the functions below. Call them the way you call the functions declared "
        "earlier in this prompt, with a tool call, not through a shell or another tool. When a request matches one of "
        "them, call it directly.\n\n<tools>\n"
        R"({"type": "function", "function": {"name": "mcp__tickets__lookup_ticket", "description": "Look up a support )"
        R"(ticket by its id.", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}})"
        "\n</tools>";
    require(first == CLAUDE_ENV + "\n\n" + text + "\n\nhi", "between the block and the words: " + first);
    require(chat.at(SERVER_FIRST_USER_CONTEXT_CHARS) == CLAUDE_ENV.find("Today's date is "),
            "the context still ends before the date");
    require(chat.at("tools").size() == 4, "the request keeps every tool");
    const json without = server_chat_convert_anthropic_to_oai(claude_request(true, false));
    require(!without.contains(SERVER_CONTEXT_TOOLS) && without.at("tools").size() == 4,
            "without the environment block, the tools stay together");
    const json none = server_chat_convert_anthropic_to_oai(claude_request(false));
    require(!none.contains(SERVER_CONTEXT_TOOLS) &&
                none.at("messages").at(1).at("content").at(0).at("text") == CLAUDE_ENV + "\n\nhi",
            "a user without servers of their own: as before");

    // rendered: once, after the date; the grammar takes it; a user without it shares the prompt up to the context's end
    server_chat_params opt{};
    opt.use_jinja         = true;
    opt.prefill_assistant = true;
    opt.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.tmpls             = common_chat_templates_init(nullptr, read_file("models/templates/unsloth-Qwen3.6-35B-A3B.jinja"));
    opt.reasoning         = common_chat_templates_reasoning(opt.tmpls.get());
    json body = chat;
    const rendered with = render(opt, body);
    require(count_of(with.prompt, "mcp__tickets__lookup_ticket") == 1 &&
                with.prompt.find("mcp__tickets__lookup_ticket") > with.prompt.find("Today's date is "),
            "offered once, after the date: " + with.prompt.substr(0, 300));
    require(json_value(with.params, "grammar", std::string()).find("mcp__tickets__lookup_ticket") != std::string::npos,
            "the grammar takes it");
    json other_body = none;
    const rendered other = render(opt, other_body);
    const size_t at = json_value(with.params, "context_prefix_chars", (size_t) 0);
    require(at > 0 && at == json_value(other.params, "context_prefix_chars", (size_t) 0) &&
                other.prompt.compare(0, at, with.prompt, 0, at) == 0,
            "both share the prompt up to the context's end");
}

int main() {
    test_conversion();
    test_rendered("models/templates/unsloth-Qwen3.6-35B-A3B.jinja", true);
    test_rendered("models/templates/google-gemma-4-31B-it.jinja", false);
    test_claude_conversion();
    return 0;
}
