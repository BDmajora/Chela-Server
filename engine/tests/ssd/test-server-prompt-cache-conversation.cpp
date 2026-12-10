// SPDX-License-Identifier: Apache-2.0
// The prompt cache keeps one state per conversation: a state saved for a conversation replaces the earlier states
// of the same conversation, also the ones it does not extend (the history was rendered or sent differently, a reply
// was generated again). Two prompts are states of one conversation when they share its opening: the system messages,
// the tools and the user messages before the first reply. Conversations that share only the system messages and the
// tools, and the shared prefix kept for all of them, are left alone. Runs on token lists and on the server's own
// chat request step; no model is loaded.
#include "server-chat.h"
#include "server-common.h"
#include "server-task.h"
#include "chelaserver/identifiers.h"
#include "server-prompt-cache-fixture.h"
#include "chat.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static const common_context_seq_rm_type FULL = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

// Tokens 1..4 are the system message and the tools; a conversation opens with two more.
static server_prompt make_prompt(std::vector<llama_token> tokens, int64_t n_conversation) {
    server_prompt prompt;
    prompt.tokens         = server_tokens(tokens, false);
    prompt.n_conversation = n_conversation;
    return prompt;
}

static bool cached(const server_prompt_cache & cache, const std::vector<llama_token> & tokens) {
    for (const auto & state : cache.states) {
        if (state.tokens.get_tokens() == tokens) {
            return true;
        }
    }
    return false;
}

static void test_supersedes() {
    const server_prompt state = make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6);

    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 0)),
            "a state replaces an earlier state of its conversation that it does not extend");
    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21 }, 0)),
            "a state replaces an earlier state of its conversation that it extends");
    require(server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12, 13 }, 0)),
            "a state replaces a state of its conversation of the same length");

    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4 }, 0)),
            "the shared prefix is not a state of the conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 7, 8, 30, 31 }, 0)),
            "a conversation that shares only the system messages and tools is another conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 9, 30, 31 }, 0)),
            "a conversation that parts inside the opening user message is another conversation");
    require(!server_prompt_supersedes(state, make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14 }, 0)),
            "a longer state of the conversation stays");
    require(!server_prompt_supersedes(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 0),
                                      make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6)),
            "a state whose opening is unknown replaces nothing");
    require(!server_prompt_supersedes(make_prompt({ 1, 2, 3, 4, 5, 6 }, 6), make_prompt({ 1, 2, 3, 4, 5, 6 }, 0)),
            "a state that ends with its opening replaces nothing");
}

static void test_memory_cache() {
    server_prompt_cache cache(0, 0);

    const auto add = [&](std::vector<llama_token> tokens, int64_t n_conversation) {
        return server_prompt_cache_testing::alloc_metadata(cache, make_prompt(tokens, n_conversation), 8, FULL) != nullptr;
    };

    require(add({ 1, 2, 3, 4 }, 0), "the shared prefix is cached");
    require(add({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6), "the first conversation is cached");
    require(add({ 1, 2, 3, 4, 7, 8, 30, 31, 32 }, 6), "the second conversation is cached");
    require(cache.states.size() == 3, "two conversations behind one shared prefix do not replace each other");

    // the first conversation again, its history rendered differently after the opening
    require(add({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6), "the newer state is cached");
    require(cache.states.size() == 3, "the newer state replaces the earlier one");
    require(!cached(cache, { 1, 2, 3, 4, 5, 6, 10, 11, 12 }), "the earlier state of the conversation is gone");
    require(cached(cache, { 1, 2, 3, 4 }), "the shared prefix stays");
    require(cached(cache, { 1, 2, 3, 4, 7, 8, 30, 31, 32 }), "the other conversation stays");

    // a state without a known opening (a raw completion) that runs along a conversation removes nothing
    require(add({ 1, 2, 3, 4, 7, 8, 40, 41, 42, 43 }, 0), "a prompt with no known opening is cached");
    require(cache.states.size() == 4, "a prompt with no known opening replaces nothing");
}

struct temp_dir {
    std::filesystem::path path;

    temp_dir() {
        path = std::filesystem::temp_directory_path() /
            ("chelaserver-prompt-cache-test-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(path);
    }

    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    std::string file(const std::string & name) const {
        const std::string res = (path / name).string();
        std::ofstream(res, std::ios::binary) << "state";
        return res;
    }
};

static void test_disk_cache() {
    const temp_dir dir;
    server_prompt_cache cache(0, 0);

    const auto add = [&](const server_prompt & prompt, const std::string & file) {
        return server_prompt_cache_testing::add_file_metadata(cache, prompt, file, 5, FULL) != nullptr;
    };
    const auto exists = [](const std::string & file) { return std::filesystem::exists(file); };

    const std::string f_prefix = dir.file("prefix.prompt");
    const std::string f_a1     = dir.file("a1.prompt");
    const std::string f_a2     = dir.file("a2.prompt");
    const std::string f_a3     = dir.file("a3.prompt");
    const std::string f_a4     = dir.file("a4.prompt");
    const std::string f_b1     = dir.file("b1.prompt");
    const std::string f_b2     = dir.file("b2.prompt");

    require(add(make_prompt({ 1, 2, 3, 4 }, 0), f_prefix), "the shared prefix is cached");

    // a state with checkpoints in its file: they go with the file, and with nothing else
    server_prompt a1 = make_prompt({ 1, 2, 3, 4, 5, 6, 10, 11, 12 }, 6);
    server_prompt_checkpoint checkpoint = {};
    checkpoint.pos_min  = 3;
    checkpoint.pos_max  = 3;
    checkpoint.n_tokens = 4;
    checkpoint.data     = { 1, 2, 3, 4 };
    a1.checkpoints.push_back(checkpoint);
    require(add(a1, f_a1), "the first conversation is cached");

    server_prompt b1 = make_prompt({ 1, 2, 3, 4, 7, 8, 30, 31, 32 }, 6);
    b1.checkpoints.push_back(checkpoint);
    require(add(b1, f_b1), "the second conversation is cached");
    require(cache.states.size() == 3 && exists(f_a1) && exists(f_b1) && exists(f_prefix),
            "two conversations behind one shared prefix do not replace each other");

    // the first conversation again, parting from its earlier state after the opening
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23 }, 6), f_a2), "the newer state is cached");
    require(cache.states.size() == 3, "the newer state replaces the earlier one");
    require(!exists(f_a1), "the earlier state's file is removed");
    require(exists(f_a2) && exists(f_b1) && exists(f_prefix), "the other files stay");
    require(cache.states.front().file == f_prefix && cache.states.back().file == f_a2, "the newest state is last");

    // the next turn extends it: the state it extends goes too, the shared prefix it also extends does not
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 20, 21, 22, 23, 24, 25 }, 6), f_a3), "the extended state is cached");
    require(cache.states.size() == 3 && !exists(f_a2) && exists(f_a3) && exists(f_prefix),
            "a state replaces the state of its conversation that it extends");

    // a shorter state of the conversation (a short request beside it, a reply generated again) leaves the longer
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 50, 51 }, 6), f_a4), "the shorter state is cached");
    require(cache.states.size() == 4 && exists(f_a3) && exists(f_a4), "a shorter state replaces nothing");

    // once the conversation outgrows both, both go
    const std::string f_a5 = dir.file("a5.prompt");
    require(add(make_prompt({ 1, 2, 3, 4, 5, 6, 50, 51, 52, 53, 54, 55, 56 }, 6), f_a5), "the longest state is cached");
    require(cache.states.size() == 3 && !exists(f_a3) && !exists(f_a4) && exists(f_a5),
            "the longest state replaces every earlier state of the conversation");

    // the other conversation moves on; the first one is untouched
    require(add(make_prompt({ 1, 2, 3, 4, 7, 8, 60, 61, 62, 63 }, 6), f_b2), "the second conversation is cached again");
    require(cache.states.size() == 3 && !exists(f_b1) && exists(f_b2) && exists(f_a5) && exists(f_prefix),
            "each conversation keeps its newest state");
}

// The chat request step reports where the shared prefix and the conversation's opening end in the prompt.
static void test_chat_request_reports_the_opening() {
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls              = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    const auto parse = [&](const char * messages) {
        json body = json::parse(std::string(R"({"messages": )") + messages + "}");
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files);
    };
    const auto prefix = [](const json & params, const char * key) {
        return params.at("prompt").get<std::string>().substr(0, json_value(params, key, (size_t) 0));
    };

    const std::string system = "<|im_start|>system\nBe brief.<|im_end|>\n";
    const std::string first  = "<|im_start|>user\nWhat is two plus two?<|im_end|>\n";

    const json one_turn = parse(R"([{"role": "system", "content": "Be brief."},
                                    {"role": "user", "content": "What is two plus two?"}])");
    require(prefix(one_turn, "shared_prefix_chars") == system, "the shared prefix ends after the system message");
    require(prefix(one_turn, "conversation_prefix_chars") == system + first,
            "the opening ends after the first user message");

    const json later = parse(R"([{"role": "system", "content": "Be brief."},
                                 {"role": "user", "content": "What is two plus two?"},
                                 {"role": "assistant", "content": "Four."},
                                 {"role": "user", "content": "And three plus three?"}])");
    require(prefix(later, "conversation_prefix_chars") == system + first,
            "a later turn of the conversation has the same opening");

    const json two_users = parse(R"([{"role": "system", "content": "Be brief."},
                                     {"role": "user", "content": "The folder is /work."},
                                     {"role": "user", "content": "What is two plus two?"},
                                     {"role": "assistant", "content": "Four."},
                                     {"role": "user", "content": "And three plus three?"}])");
    require(prefix(two_users, "conversation_prefix_chars") ==
            system + "<|im_start|>user\nThe folder is /work.<|im_end|>\n" + first,
            "the opening holds every user message before the first reply");

    const json no_system = parse(R"([{"role": "user", "content": "What is two plus two?"}])");
    require(!no_system.contains("shared_prefix_chars") && !no_system.contains("conversation_prefix_chars"),
            "a chat without a system message reports neither");

    // A Responses request whose second system message holds the user's context (SERVER_USER_CONTEXT_SYSTEM_MESSAGE):
    // the shared prefix is the app's system message alone, the context prefix both, the opening still holds both.
    const auto parse_with_context = [&](const server_chat_params & params) {
        json body = json::parse(R"({"messages": [{"role": "system", "content": "Be brief.\nAnswer in English.\n"},
                                                 {"role": "system", "content": "The folder is /work."},
                                                 {"role": "user", "content": "What is two plus two?"}]})");
        body[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, params, files);
    };
    const json separate = parse_with_context(opt);
    const std::string app     = "<|im_start|>system\nBe brief.\nAnswer in English.\n<|im_end|>\n";
    const std::string context = "<|im_start|>system\nThe folder is /work.<|im_end|>\n";
    require(prefix(separate, "shared_prefix_chars") == app, "the shared prefix ends after the app's system message");
    require(prefix(separate, "context_prefix_chars") == app + context, "the context prefix ends after the user's context");
    require(prefix(separate, "conversation_prefix_chars") == app + context + first, "the opening holds the user's context");
    require(!parse(R"([{"role": "system", "content": "Be brief."}, {"role": "system", "content": "And kind."},
                       {"role": "user", "content": "Hi."}])").contains("context_prefix_chars"),
            "leading system messages that the request does not mark have no context prefix");
    require(!separate.contains(SERVER_USER_CONTEXT_SYSTEM_MESSAGE), "the request field is not passed on");

    // a template that merges the leading system messages into one turn and trims their texts: the shared prefix ends
    // at the start of the app text's last line, where tokenizers start a token; the context prefix after the turn
    server_chat_params merged{};
    merged.use_jinja          = opt.use_jinja;
    merged.prefill_assistant  = opt.prefill_assistant;
    merged.reasoning_format   = opt.reasoning_format;
    merged.force_pure_content = opt.force_pure_content;
    merged.tmpls              = common_chat_templates_init(/* model= */ nullptr,
            "<|im_start|>system\n{% for message in messages %}{% if message.role == 'system' %}{% if not loop.first %}{{ '\\n' }}{% endif %}"
            "{{ message.content | trim }}{% endif %}{% endfor %}<|im_end|>\n{% for message in messages %}{% if message.role != 'system' %}"
            "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const json one_turn_system = parse_with_context(merged);
    require(prefix(one_turn_system, "shared_prefix_chars") == "<|im_start|>system\nBe brief.\n",
            "the shared prefix of a merged system turn ends at the start of the app text's last line");
    require(prefix(one_turn_system, "context_prefix_chars") ==
            "<|im_start|>system\nBe brief.\nAnswer in English.\nThe folder is /work.<|im_end|>\n",
            "the context prefix of a merged system turn ends with the turn");
}

// The environment block Claude Code and the Claude desktop app send as a system message after the user's first
// words, trimmed from what they send: it goes into the first user message ahead of the words, after the system
// reminders that open it, so a new conversation of the same setup shares everything up to the date that ends the block,
// where the server keeps a state, and on the same day up to the words.
static void test_claude_environment_opens_the_conversation() {
    const std::string reminder = "<system-reminder>\nAttribution for git commits.\n</system-reminder>\n";
    const std::string code_env =
        "# Environment\nYou have been invoked in the following environment: \n"
        " - Primary working directory: /work/project\n - Plugins: /opt/.codex/plugins/cache/tools/run/26.1123.11515/bin\n"
        " - Platform: linux\n\nToday's date is 2026-11-25.";
    const std::string desktop_env =
        "<system-reminder>\n# Environment\nYou have been invoked in the following environment: \n"
        " - Primary working directory: /private/var/empty\n</system-reminder>\n\n"
        "<system-reminder>\nToday's date is 2026-11-24.\n</system-reminder>";
    const json system = json::array({{{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}},
                                      {{"type", "text"}, {"text", "Plugins are in /opt/.codex/plugins/cache/tools/run/26.1123.11515/bin."}}});
    const auto text = [](const std::string & t) { return json{{"type", "text"}, {"text", t}}; };
    const auto code_messages = [&](const std::string & words, const std::string & env = "") {
        return json::array({
            {{"role", "user"}, {"content", json::array({text(reminder), text(words)})}},
            {{"role", "system"}, {"content", json::array({{{"type", "text"}, {"text", env.empty() ? code_env : env},
                                                           {"cache_control", {{"type", "ephemeral"}}}}})}},
        });
    };
    const auto convert = [&](const json & messages) {
        return server_chat_convert_anthropic_to_oai({{"system", system}, {"messages", messages}, {"max_tokens", 16}});
    };
    const auto context_chars = [](const json & chat) { return json_value(chat, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0); };

    // Claude Code: the block goes after the reminder, ahead of the words, with a blank line
    const json code = convert(code_messages("hi"));
    require(code.at("messages").size() == 2 &&
                code.at("messages").at(1) == json({{"role", "user"},
                                                   {"content", json::array({text(reminder), text(code_env + "\n\nhi")})}}),
            "the environment opens the first user message: " + code.at("messages").dump());
    const std::string date = "Today's date is ";
    require(context_chars(code) == reminder.size() + code_env.find(date),
            "the request says how long the context is, up to the date that ends the block");

    // the Claude desktop app: a string in a reminder, a message without reminders; the words keep their fields
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};
    const json desktop = convert(json::array({
        {{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "hi"}, {"cache_control", cache_control}}})}},
        {{"role", "system"}, {"content", desktop_env}},
    }));
    require(desktop.at("messages").at(1).at("content") ==
                json::array({{{"type", "text"}, {"text", desktop_env + "\n\nhi"}, {"cache_control", cache_control}}}) &&
                context_chars(desktop) == desktop_env.find(date),
            "the desktop app's environment: " + desktop.dump());
    const json words_string = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                                   {{"role", "system"}, {"content", desktop_env}}}));
    require(words_string.at("messages").at(1).at("content") == desktop_env + "\n\nhi", "words sent as a string");

    // a later turn: the environment opens the conversation as in its first request; a later system message becomes a
    // user message where it stands, as before
    json later_messages = code_messages("hi");
    later_messages.push_back({{"role", "assistant"}, {"content", "Hello."}});
    later_messages.push_back({{"role", "user"}, {"content", "Thanks."}});
    later_messages.push_back({{"role", "system"}, {"content", "<system-reminder>\nLater.\n</system-reminder>"}});
    const json later = convert(later_messages);
    require(later.at("messages").at(1) == code.at("messages").at(1) && later.at("messages").size() == 5 &&
                later.at("messages").at(4) == json({{"role", "user"}, {"content", "<system-reminder>\nLater.\n</system-reminder>"}}),
            "a later turn: " + later.at("messages").dump());

    // requests without that shape convert as before: an environment after a reply, another system message there
    const json after_reply = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                                  {{"role", "assistant"}, {"content", "Hello."}},
                                                  {{"role", "system"}, {"content", desktop_env}}}));
    require(after_reply.at("messages").at(3) == json({{"role", "user"}, {"content", desktop_env}}) &&
                context_chars(after_reply) == 0,
            "an environment after a reply is demoted where it stands: " + after_reply.dump());
    const json other = convert(json::array({{{"role", "user"}, {"content", "hi"}},
                                            {{"role", "system"}, {"content", "<system-reminder>\nOther.\n</system-reminder>"}}}));
    require(other.at("messages") == json::array({{{"role", "system"}, {"content", system[0].at("text").get<std::string>() +
                                                                                   system[1].at("text").get<std::string>()}},
                                                 {{"role", "user"}, {"content", "hi"}},
                                                 {{"role", "user"}, {"content", "<system-reminder>\nOther.\n</system-reminder>"}}}) &&
                context_chars(other) == 0,
            "another system message after the words is demoted where it stands: " + other.dump());

    // rendered, two conversations of the same setup share the prompt up to where the words start, where the server
    // keeps the context prefix, though a plugin's version folder is shorter in the prompt (0.0.0) than as sent; also
    // with a template that trims each text part
    for (const char * tmpl : {
             "{% for message in messages %}<|im_start|>{{ message.role }}\n{% if message.content is string %}"
             "{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
             "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
             "{% for message in messages %}<|im_start|>{{ message.role }}\n{% if message.content is string %}"
             "{{ message.content | trim }}{% else %}{% for part in message.content %}{{ part.text | trim }}{% endfor %}"
             "{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}" }) {
        server_chat_params opt{};
        opt.use_jinja          = true;
        opt.prefill_assistant  = true;
        opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
        opt.tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl);
        const auto parse = [&](json chat) {
            std::vector<raw_buffer> files;
            const json params = oaicompat_chat_params_parse(chat, opt, files);
            require(!params.contains(SERVER_FIRST_USER_CONTEXT_CHARS), "the request field is not passed on");
            return params;
        };
        const json a = parse(code);
        const json b = parse(convert(code_messages("What is in this folder?")));
        const std::string pa = a.at("prompt").get<std::string>();
        const std::string pb = b.at("prompt").get<std::string>();
        const size_t at = json_value(a, "context_prefix_chars", (size_t) 0);
        require(pa.find("/run/0.0.0/bin\n") != std::string::npos, "the stand-in: " + pa);
        require(at > json_value(a, "shared_prefix_chars", (size_t) 0) && at == json_value(b, "context_prefix_chars", (size_t) 0) &&
                    pa.compare(0, at, pb, 0, at) == 0,
                std::string("both conversations share the context prefix: ") + tmpl + "\n" + a.dump());
        require(pa.compare(at - 2, 2 + date.size(), "\n\n" + date) == 0,
                "the context prefix ends where the date starts: " + pa.substr(at - 20));
        require(json_value(a, "conversation_prefix_chars", (size_t) 0) > at, "the opening holds the words");

        // a conversation of another day shares the context prefix too
        std::string later_env = code_env;
        later_env.replace(later_env.find("2026-11-25"), 10, "2026-11-26");
        const json c = parse(convert(code_messages("hi", later_env)));
        require(json_value(c, "context_prefix_chars", (size_t) 0) == at &&
                    c.at("prompt").get<std::string>().compare(0, at, pa, 0, at) == 0,
                "another day shares the context prefix: " + c.dump());

        // a block without the date keeps the context prefix where the words start
        const std::string undated_env = code_env.substr(0, code_env.find("\n\n" + date));
        const json undated_chat = convert(code_messages("hi", undated_env));
        require(context_chars(undated_chat) == reminder.size() + undated_env.size() + 2,
                "a block without the date: " + undated_chat.dump());
        const json u = parse(undated_chat);
        const std::string pu = u.at("prompt").get<std::string>();
        const size_t u_at = json_value(u, "context_prefix_chars", (size_t) 0);
        require(u_at > 0 && pu.compare(u_at - 2, 4, "\n\nhi") == 0,
                "the context prefix of a block without the date ends where the words start: " + pu);
        require(!parse(other).contains("context_prefix_chars"), "a request without the environment has no context prefix");
    }
}

// The environment of two Claude Code users of one system with other project folders and other editions of the system,
// on other days, renders the same up to the date that ends it, where the server keeps the context prefix: the working
// directory has its stand-in, the OS Version line the system's fixed text, and what the model writes in the stand-in
// folder goes back to the user's.
// Claude Code's environment and first message, trimmed from what Claude Code 2.1.332 sends: the working directory and
// whether it is a git repository, the user's MCP tool among the deferred tools, the user's skill and the git status
// reminder are the user's own; they go after the rest of the block, before its date, and the state is kept before
// them, so a user in another folder without any of them shares the block up to there.
// Claude Code's ToolSearch answers with tool_reference blocks naming the deferred tools it found. Each becomes a
// line naming the tool in the tool's result, the same text whether the client sent the blocks or had them written as
// text before (the text blocks of a result are kept as they are).
static void test_claude_tool_reference_results() {
    const json system = json::array({{{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.332.18b;"}},
                                      {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}}});
    const auto convert = [&](const json & result) {
        return server_chat_convert_anthropic_to_oai({{"system", system}, {"max_tokens", 16}, {"messages", json::array({
            {{"role", "user"}, {"content", "Look up ticket T-1024."}},
            {{"role", "assistant"}, {"content", json::array({{{"type", "tool_use"}, {"id", "t1"}, {"name", "ToolSearch"},
                                                              {"input", {{"query", "select:mcp__tickets__lookup_ticket"}}}}})}},
            {{"role", "user"}, {"content", json::array({{{"type", "tool_result"}, {"tool_use_id", "t1"}, {"content", result}}})}},
        })}});
    };
    const json refs = convert(json::array({{{"type", "tool_reference"}, {"tool_name", "mcp__tickets__lookup_ticket"}},
                                           {{"type", "tool_reference"}, {"tool_name", "WebSearch"}}}));
    const json & tool = refs.at("messages").at(3);
    require(tool.at("role") == "tool" && tool.at("tool_call_id") == "t1" &&
                tool.at("content") == "Tool reference: \"mcp__tickets__lookup_ticket\"\nTool reference: \"WebSearch\"\n",
            "each reference names its tool: " + tool.dump());
    const json text = convert(json::array({{{"type", "text"}, {"text", "Tool reference: \"mcp__tickets__lookup_ticket\"\n"}},
                                           {{"type", "text"}, {"text", "Tool reference: \"WebSearch\"\n"}}}));
    require(text.at("messages") == refs.at("messages"), "the same result written as text converts alike: " + text.dump());
}

static void test_claude_code_user_part() {
    const std::string attribution = "<system-reminder>\nAttribution for git commits.\n</system-reminder>\n";
    const std::string git_status  = "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n"
                                    "# gitStatus\nCurrent branch: main\n</system-reminder>\n";
    const std::string invoked     = "You have been invoked in the following environment: \n - Primary working directory: ";
    const std::string deferred    = "The following deferred tools are now available via ToolSearch. Load them with ToolSearch:";
    const std::string skills      = "The following skills are available for use with the Skill tool:\n\n";
    const auto env = [&](const std::string & folder, bool own) {
        return "# Environment\n" + invoked + folder + "\n - Is a git repository: " + (own ? "true" : "false") +
               "\n - Platform: linux\n\nYou are powered by the model chelaserver.\n\n" + deferred +
               "\nCronCreate\nWebSearch" + (own ? "\nmcp__tickets__lookup_ticket" : "") + "\n\n" + skills +
               (own ? "- release-notes: Write release notes.\nGroup them by area.\n" : "") +
               "- dataviz: Charts.\nTRIGGER when a chart is asked for.\n- init: Initialize.\n\n"
               "Today's date is 2026-11-25.";
    };
    const json system = json::array({{{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.332.18b;"}},
                                      {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}},
                                      {{"type", "text"}, {"text", "Help with code."}}});
    const auto text = [](const std::string & t) { return json{{"type", "text"}, {"text", t}}; };
    const auto convert = [&](const std::string & folder, bool own) {
        json first = json::array();
        if (own) {
            first.push_back(text(git_status));
        }
        first.push_back(text(attribution));
        first.push_back(text("hi"));
        return server_chat_convert_anthropic_to_oai({{"system", system}, {"max_tokens", 16}, {"messages", json::array({
            {{"role", "user"}, {"content", first}},
            {{"role", "system"}, {"content", json::array({text(env(folder, own))})}},
        })}});
    };
    const std::string lead   = "You have been invoked in the following environment: \n";
    const std::string shared = "# Environment\n" + lead + " - Platform: linux\n\n"
                               "You are powered by the model chelaserver.\n\n" + deferred + "\nCronCreate\nWebSearch\n\n" +
                               skills + "- dataviz: Charts.\nTRIGGER when a chart is asked for.\n- init: Initialize.\n\n";
    const std::string user_part = invoked + "/work/project\n - Is a git repository: true\n\n" + deferred +
                                  "\nmcp__tickets__lookup_ticket\n\n" +
                                  skills + "- release-notes: Write release notes.\nGroup them by area.\n\n" +
                                  git_status.substr(0, git_status.size() - 1) + "\n\n";
    const json own = convert("/work/project", true);
    const json & content = own.at("messages").at(1).at("content");
    require(content.size() == 2 && content.at(0) == text(attribution) &&
                content.at(1) == text(shared + user_part + "Today's date is 2026-11-25.\n\nhi"),
            "the user's own parts go after the rest of the block, before the date: " + content.dump());
    require(json_value(own, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == attribution.size() + shared.size(),
            "the state is kept before them");
    require(json_value(own, SERVER_WORKING_DIRECTORIES_AS_IS, false), "the working directories keep their place");

    const json other = convert("/work/other", false);
    require(json_value(other, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == attribution.size() + shared.size() &&
                other.at("messages").at(1).at("content").at(1).at("text").get<std::string>().rfind(
                    shared + invoked + "/work/other\n - Is a git repository: false\n\nToday's date", 0) == 0,
            "a user in another folder without parts of their own shares the block up to there: " +
                other.at("messages").at(1).dump());

    // a request that is not Claude Code's keeps its block as it is
    json not_code = system;
    not_code[1]["text"] = "You are a helpful assistant.";
    const json plain = server_chat_convert_anthropic_to_oai({{"system", not_code}, {"max_tokens", 16}, {"messages", json::array({
        {{"role", "user"}, {"content", json::array({text(git_status), text("hi")})}},
        {{"role", "system"}, {"content", json::array({text(env("/work/project", true))})}},
    })}});
    require(plain.at("messages").at(1).at("content").size() == 2 &&
                plain.at("messages").at(1).at("content").at(1).at("text").get<std::string>().rfind("# Environment\n" + invoked, 0) == 0,
            "another app's block stays as sent: " + plain.at("messages").at(1).dump());
}

// The Claude desktop app's Code mode sends Claude Code's environment with each part a reminder of its own, the date
// last, and the skills of the app's own plugin ahead of Claude Code's (trimmed from what agent 2.1.330 sends). The
// user's own parts go, as a reminder of their own, before the date's reminder, and the state is kept before them; a
// user in another folder without parts of their own shares the block up to there, the skill list's reminder intact.
static void test_claude_desktop_code_user_part() {
    const std::string attribution = "<system-reminder>\nAttribution for git commits.\n</system-reminder>\n";
    const std::string git_status  = "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n"
                                    "# gitStatus\nCurrent branch: main\n</system-reminder>\n";
    const std::string open = "<system-reminder>\n", close = "\n</system-reminder>";
    const std::string lead   = "You have been invoked in the following environment: \n";
    const std::string skills = "The following skills are available for use with the Skill tool:\n\n";
    const std::string app_skills = "- anthropic-skills:pdf: PDF files.\n- dataviz: Charts.\nTRIGGER when a chart is asked for.";
    const auto env = [&](const std::string & folder, bool own) {
        return open + "# Environment\n" + lead + " - Primary working directory: " + folder +
               "\n - Is a git repository: " + (own ? "true" : "false") + "\n - Platform: win32\n - Shell: bash" + close +
               "\n\n" + open + "You are powered by the model named Sonnet 5." + close + "\n\n" + open + skills +
               app_skills + (own ? "\n- release-notes: Write release notes.\nGroup them by area." : "") + close +
               "\n\n" + open + "Today's date is 2026-11-29." + close;
    };
    const json system = json::array({{{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.330.d01;"}},
                                      {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude, "
                                                                  "running within the Claude Agent SDK."}},
                                      {{"type", "text"}, {"text", "Help with code."}}});
    const auto text = [](const std::string & t) { return json{{"type", "text"}, {"text", t}}; };
    const auto convert = [&](const std::string & folder, bool own) {
        json first = json::array();
        if (own) {
            first.push_back(text(git_status));
        }
        first.push_back(text(attribution));
        first.push_back(text("hi"));
        return server_chat_convert_anthropic_to_oai({{"system", system}, {"max_tokens", 16}, {"messages", json::array({
            {{"role", "user"}, {"content", first}},
            {{"role", "system"}, {"content", env(folder, own)}},
        })}});
    };
    const std::string shared = open + "# Environment\n" + lead + " - Platform: win32" + close + "\n\n" +
                               open + "You are powered by the model named Sonnet 5." + close + "\n\n" + open + skills +
                               app_skills + close + "\n\n";
    const std::string user_part = open + lead + " - Primary working directory: C:\\work\\webapp\n - Is a git repository: true\n - Shell: bash\n\n" +
                                  skills + "- release-notes: Write release notes.\nGroup them by area." + close + "\n\n" +
                                  git_status.substr(0, git_status.size() - 1) + "\n\n";
    const json own = convert("C:\\work\\webapp", true);
    const json & content = own.at("messages").at(1).at("content");
    require(content.size() == 2 && content.at(0) == text(attribution) &&
                content.at(1) == text(shared + user_part + open + "Today's date is 2026-11-29." + close + "\n\nhi"),
            "the user's own parts go before the date's reminder, in one of their own: " + content.dump());
    require(json_value(own, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == attribution.size() + shared.size(),
            "the state is kept before them");
    require(json_value(own, SERVER_WORKING_DIRECTORIES_AS_IS, false), "the working directories keep their place");

    const json other = convert("C:\\work\\other", false);
    require(json_value(other, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == attribution.size() + shared.size() &&
                other.at("messages").at(1).at("content").at(1).at("text").get<std::string>().rfind(
                    shared + open + lead + " - Primary working directory: C:\\work\\other\n - Is a git repository: false\n - Shell: bash" +
                    close + "\n\n" + open + "Today's date", 0) == 0,
            "a user in another folder without parts of their own shares the block up to there: " +
                other.at("messages").at(1).dump());
}

static void test_claude_environment_of_two_users() {
    const auto convert = [](const std::string & cwd, const std::string & os, const std::string & words,
                            const std::string & day) {
        const std::string env = "# Environment\nYou have been invoked in the following environment: \n"
                                " - Primary working directory: " + cwd + "\n - Is a git repository: false\n"
                                " - Platform: win32\n - Shell: bash\n - OS Version: " + os +
                                "\n\nToday's date is 2026-11-" + day + ".";
        return server_chat_convert_anthropic_to_oai({
            {"system", json::array({{{"type", "text"},
                                     {"text", "You are Claude Code, Anthropic's official CLI for Claude."}}})},
            {"messages", json::array({{{"role", "user"}, {"content", words}}, {{"role", "system"}, {"content", env}}})},
            {"max_tokens", 16}});
    };
    const json a = convert("/work/app", "Windows 11 Home China 10.0.26200", "hi", "27");
    const json b = convert("/srv/site", "Windows 11 Pro for Workstations 10.0.26100", "Create notes.txt.", "28");
    const std::string a_text = a.at("messages").at(1).at("content").get<std::string>();
    const std::string fixed = " - OS Version: Windows 11 Pro 10.0.26200\n";
    require(a_text.find(fixed) != std::string::npos &&
                b.at("messages").at(1).at("content").get<std::string>().find(fixed) != std::string::npos,
            "the system's fixed text: " + a_text);
    require(json_value(a, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == a_text.find("Today's date is "),
            "the context's characters count the fixed text");

    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto parse = [&](json chat) {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(chat, opt, files);
    };
    const json pa = parse(a), pb = parse(b);
    const std::string prompt_a = pa.at("prompt").get<std::string>(), prompt_b = pb.at("prompt").get<std::string>();
    const server_identifier_env & env = server_identifier_env::current();
    const std::string project = env.home_stand_in + (env.windows ? "\\" : "/") + "project";
    const size_t at = json_value(pa, "context_prefix_chars", (size_t) 0);
    require(prompt_a.find(" - Primary working directory: " + project + "\n") != std::string::npos,
            "the working directory's stand-in: " + prompt_a);
    require(at > 0 && at == json_value(pb, "context_prefix_chars", (size_t) 0) &&
                prompt_a.compare(0, at, prompt_b, 0, at) == 0 && prompt_a.compare(at, 16, "Today's date is ") == 0,
            "both users' prompts are the same up to the date: " + prompt_a + " | " + prompt_b);
    const server_identifier_map map = server_identifier_map::from_json(pa.at("prompt_identifiers"));
    require(map.to_identifiers("Wrote " + project + "/notes.txt", false) == "Wrote /work/app/notes.txt",
            "the model's path goes back to the user's folder");
}

// The layout of a request for reuse: the tools of MCP servers after the app's own tools, by server; a state kept
// where each group of tools ends and where the data at the end of the user's context starts, or would start.
static void test_chat_request_reports_branch_points() {
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    // the first system message with the tools in one turn, as Gemma 4 renders them, then the other messages
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}"
            "{% if loop.first and tools %}{% for tool in tools %}<tool>{{ tool.function.name }}</tool>{% endfor %}{% endif %}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto tool = [](const char * name) {
        return json{{"type", "function"}, {"function", {{"name", name}, {"description", "d"},
                                                        {"parameters", {{"type", "object"}}}}}};
    };
    const auto parse = [&](json body) {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files);
    };
    const auto points_of = [](const json & params, const char * key) {
        std::vector<std::string> out;
        const std::string prompt = params.at("prompt").get<std::string>();
        for (const auto & p : json_value(params, key, json::array())) {
            out.push_back(prompt.substr(0, p.get<size_t>()));
        }
        return out;
    };
    const auto points = [&](const json & params) { return points_of(params, "branch_points_chars"); };
    // the points in the user's context, apart from the tools' (server_prompt_points::context_branch)
    const auto context_points = [&](const json & params) { return points_of(params, "context_branch_points_chars"); };

    json body = {
        {"messages", json::array({{{"role", "system"}, {"content", "App."}},
                                  {{"role", "user"}, {"content", "Hi."}}})},
        {"tools", json::array({tool("mcp__web::fetch"), tool("read"), tool("mcp__docs__search"), tool("write"),
                               tool("mcp__web::open")})},
    };
    const json params = parse(body);
    const std::string system = "<|im_start|>system\nApp.";
    require(params.at("prompt").get<std::string>().rfind(system + "<tool>read</tool><tool>write</tool>"
                "<tool>mcp__docs__search</tool><tool>mcp__web::fetch</tool><tool>mcp__web::open</tool><|im_end|>\n", 0) == 0,
            "the app's tools come first, then each MCP server's in the order of their names: " +
                params.at("prompt").get<std::string>());
    const std::vector<std::string> tools_points = points(params);
    require(tools_points.size() == 4, "a point where the tools start and where each group of tools ends");
    require(context_points(params).empty(), "none of them in the user's context");
    // where the renders part, here one byte into the next tag; the server keeps the state of the whole tokens before
    require(tools_points[0] == system + "<", "where the tools start, after the instructions: " + tools_points[0]);
    require(tools_points[1] == system + "<tool>read</tool><tool>write</tool><", "after the app's tools: " + tools_points[1]);
    require(tools_points[2] == system + "<tool>read</tool><tool>write</tool><tool>mcp__docs__search</tool><",
            "after the first server's: " + tools_points[2]);
    require(tools_points[3] == system + "<tool>read</tool><tool>write</tool><tool>mcp__docs__search</tool>"
                "<tool>mcp__web::fetch</tool><tool>mcp__web::open</tool><",
            "after the last tool, where another would go: " + tools_points[3]);

    // the app's own tools and the custom ones in sets, as the ChatGPT desktop app offers them: namespaces, then tools
    // of no set; the custom tools the code-mode exec declares, the app's own, then those of its MCP server mcp__app.
    // A point where each run of one set ends, the order as sent.
    json with_sets = body;
    with_sets["tools"] = json::array({tool("functions::wait"), tool("functions::ask"), tool("collaboration::spawn"),
                                      tool("read"), tool("patch"), tool("clock__now"), tool("mcp__app__open"),
                                      tool("mcp__app__close")});
    with_sets[SERVER_CUSTOM_TOOLS] = json::array({"patch", "clock__now", "mcp__app__open", "mcp__app__close"});
    const json sets_params = parse(with_sets);
    const std::string own_sets = system + "<tool>functions::wait</tool><tool>functions::ask</tool>";
    require(points(sets_params) ==
                std::vector<std::string>({ system + "<", own_sets + "<", own_sets + "<tool>collaboration::spawn</tool><",
                                           own_sets + "<tool>collaboration::spawn</tool><tool>read</tool><",
                                           own_sets + "<tool>collaboration::spawn</tool><tool>read</tool>"
                                                      "<tool>patch</tool><tool>clock__now</tool><",
                                           own_sets + "<tool>collaboration::spawn</tool><tool>read</tool>"
                                                      "<tool>patch</tool><tool>clock__now</tool><tool>mcp__app__open</tool>"
                                                      "<tool>mcp__app__close</tool><" }),
            "a point where each set's tools end: " + json(points(sets_params)).dump());

    // the custom tools that the conversion of a Responses request names (SERVER_CUSTOM_TOOLS) come last, after the
    // MCP servers' tools, so a state is kept before them; the field stays in the request
    json with_custom = body;
    with_custom["tools"] = json::array({tool("functions::exec"), tool("read"), tool("mcp__web::fetch"), tool("write")});
    with_custom[SERVER_CUSTOM_TOOLS] = json::array({"functions::exec"});
    const json custom_params = parse(with_custom);
    const std::string own_and_web = system + "<tool>read</tool><tool>write</tool><tool>mcp__web::fetch</tool>";
    require(custom_params.at("prompt").get<std::string>().rfind(own_and_web + "<tool>functions::exec</tool><|im_end|>\n", 0) == 0,
            "the custom tools come after the MCP servers' tools: " + custom_params.at("prompt").get<std::string>());
    require(points(custom_params) == std::vector<std::string>({ system + "<", system + "<tool>read</tool><tool>write</tool><",
                                                                own_and_web + "<", own_and_web + "<tool>functions::exec</tool><" }),
            "a point where the MCP servers' tools end, before the custom tools: " + json(points(custom_params)).dump());
    require(custom_params.at(SERVER_CUSTOM_TOOLS) == json::array({"functions::exec"}), "the field is passed on");
    with_custom.erase(SERVER_CUSTOM_TOOLS);
    require(parse(with_custom).at("prompt").get<std::string>().rfind(
                system + "<tool>functions::exec</tool><tool>read</tool><tool>write</tool><tool>mcp__web::fetch</tool>", 0) == 0,
            "without the field the tool is one of the app's own");

    // Large contiguous runs of one tool set (e.g. mcp__codex_app or Claude built-in tools) get intermediate branch
    // points so a change late in the run does not drop the entire group.
    {
        json large_tools = json::array();
        const std::string filler(3500, 'x');
        for (int i = 0; i < 12; ++i) {
            large_tools.push_back({{"type", "function"}, {"function", {{"name", "mcp__big__t" + std::to_string(i)},
                                                                       {"description", filler},
                                                                       {"parameters", {{"type", "object"}}}}}});
        }
        const json large = parse({
            {"messages", json::array({{{"role", "system"}, {"content", "App."}}, {{"role", "user"}, {"content", "Hi."}}})},
            {"tools", large_tools},
        });
        const auto pts = points(large);
        require(pts.size() >= 3, "large contiguous tool group gets intermediate branch points: " + std::to_string(pts.size()));
    }

    // a Responses request's user context with the approved commands at its end
    const std::string data = "\n\n## Approved command prefixes\n- [\"git\", \"status\"]";
    json with_data = {
        {"messages", json::array({{{"role", "system"}, {"content", "App."}},
                                  {{"role", "system"}, {"content", "<permissions instructions>\nAsk.\n</permissions instructions>" + data}},
                                  {{"role", "user"}, {"content", "Hi."}}})},
    };
    with_data[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
    with_data[SERVER_USER_CONTEXT_DATA_CHARS]     = data.size();
    const json data_params = parse(with_data);
    const std::string context = "<|im_start|>system\nApp.<|im_end|>\n<|im_start|>system\n<permissions instructions>\nAsk.\n</permissions instructions>";
    require(points(data_params) == std::vector<std::string>({ context }), "a point where the data starts");
    require(context_points(data_params) == std::vector<std::string>({ context }), "in the user's context");
    require(!data_params.contains(SERVER_USER_CONTEXT_DATA_CHARS), "the request field is not passed on");

    // data that names the folder of a plugin's version, which the model sees as 0.0.0 (chelaserver/identifiers.h): the
    // data is shorter in the prompt than as sent, and the point is still where it starts
    const std::string plugin_data =
        "\n\n## Approved command prefixes\n- [\"/opt/.codex/plugins/cache/tools/run/26.1123.11515/bin/run\"]";
    json with_plugin = with_data;
    with_plugin["messages"][1]["content"] = "<permissions instructions>\nAsk.\n</permissions instructions>" + plugin_data;
    with_plugin[SERVER_USER_CONTEXT_DATA_CHARS] = plugin_data.size();
    const json plugin_params = parse(with_plugin);
    require(plugin_params.at("prompt").get<std::string>().find("/run/0.0.0/bin/run") != std::string::npos,
            "the stand-in is in the prompt: " + plugin_params.at("prompt").get<std::string>());
    require(points(plugin_params) == std::vector<std::string>({ context }),
            "the point is where the data starts: " + (points(plugin_params).empty() ? "" : points(plugin_params)[0]));

    json no_data = with_data;
    no_data["messages"][1]["content"] = "<permissions instructions>\nAsk.\n</permissions instructions>";
    no_data.erase(SERVER_USER_CONTEXT_DATA_CHARS);
    require(points(parse(no_data)) == std::vector<std::string>({ context }),
            "a point where the data would start, so that a later context with data finds it");
}

// The conversion of a Responses request moves the data the user adds to over time to the end of the user's context
// and replaces the sub-agent tool's model list.
static void test_responses_request_layout() {
    const std::string permissions = "<permissions instructions>\nApproval policy is `granular`.\n- `skill_approval`";
    const std::string approved    = "\n\n## Approved command prefixes\nThe following prefix rules have already been approved: - [\"git\", \"status\"]";
    const std::string roots       = "\n The writable roots are `/private/tmp`.\n</permissions instructions>";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";
    const std::string mode        = "<collaboration_mode># Collaboration Mode: Default</collaboration_mode>";
    const std::string models      = "Available model overrides (optional; inherited parent model is preferred):\n"
                                    "- `gpt-6.2-sol`: Fast. Reasoning efforts: low (default), high.\n"
                                    "- `gpt-6.1-sol`: Previous. Reasoning efforts: low (default).\n";
    const json body = {
        {"model", "m"},
        {"input", json::array({
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", permissions + approved + roots}},
                                                             {{"type", "input_text"}, {"text", deferred}},
                                                             {{"type", "input_text"}, {"text", mode}}})}},
            {{"role", "user"}, {"content", "hi"}},
        })},
        {"tools", json::array({{{"type", "namespace"}, {"name", "multi_agent_v1"}, {"description", "Sub-agents."},
                                {"tools", json::array({{{"type", "function"}, {"name", "spawn_agent"},
                                                        {"description", "Spawns an agent.\n\n" + models + "\nDo not spawn unless asked."},
                                                        {"parameters", {{"type", "object"}}}}})}}})},
    };
    const json chat = server_chat_convert_responses_to_chatcmpl(body);
    const std::string context = chat.at("messages").at(1).at("content").get<std::string>();
    const std::string moved   = approved.substr(2) + "\n\n" + deferred;
    require(context == permissions + roots + "\n\n" + mode + "\n\n" + moved,
            "the approved commands and the deferred tools go to the end of the context, Codex's writable roots stay: " + context);
    require(json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0) == moved.size() + 2,
            "the request says how long the data at the end is");
    require(chat.at("tools").at(0).at("function").at("description").get<std::string>() ==
                "Sub-agents.\nSpawns an agent.\n\nModel overrides: none; the new agent runs on the parent's model.\n"
                "\nDo not spawn unless asked.",
            "the model list becomes one sentence: " + chat.at("tools").at(0).at("function").at("description").get<std::string>());
}

// The ChatGPT desktop app's app context in its detail modes, trimmed from what the app sends: Prose adds the sections
// Non-technical UI and Writing blocks to what Commands sends. They go to the end of the user's context, so a request
// of either mode renders the same up to where the data starts, and the server keeps a state there.
static void test_chatgpt_detail_modes_share_the_context() {
    const std::string head =
        "<app-context>\n# Codex desktop context\n"
        "- You are running inside the Codex (desktop) app, which allows some additional features not available in the "
        "CLI alone:\n\n"
        "### Thread Coordination\n"
        "- Only use `create_thread` when the user explicitly asks to create a new thread.\n";
    const std::string non_technical =
        "### Non-technical UI\n"
        "- The user has requested a non-technical UI.\n"
        "- However, if the user asks for detail or it would help the user debug, you can still decide to dive into "
        "technical details.";
    const std::string comments =
        "### Inline Code Comments\n"
        "- Keep line ranges tight; end defaults to start.\n"
        "</app-context>";
    const std::string writing =
        "### Writing blocks\n\n"
        "- A writing block contains a finished, reusable writing artifact that the user can copy, edit, or use outside "
        "this conversation.\n"
        "- Use this syntax for non-email drafts:\n\n"
        ":::writing{variant=\"<variant>\" id=\"<id>\" title=\"<title>\"}\n<content>\n:::\n\n"
        "- If distinct tone or style choices would materially help the user, put two or three alternatives in one "
        "writing block and start every alternative with a line in this exact form:\n\n"
        "---tone <label>\n<alternative content>\n\n"
        "- Keep any explanation outside the writing block and do not mention this formatting contract to the user.";
    const std::string projectless =
        "### Projectless Chat\n"
        "Do not write directly in the home directory unless the user explicitly asks.";
    const std::string commands = head + "\n" + comments + "\n\n" + projectless;
    const std::string prose    = head + "\n" + non_technical + "\n\n" + comments + "\n\n" + writing + "\n\n" + projectless;
    const std::string permissions = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";

    const auto convert = [&](const std::string & app_context, const std::string & last) {
        json parts = json::array({{{"type", "input_text"}, {"text", app_context}},
                                  {{"type", "input_text"}, {"text", permissions}}});
        if (!last.empty()) {
            parts.push_back({{"type", "input_text"}, {"text", last}});
        }
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", parts}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const auto context_of = [](const json & chat) { return chat.at("messages").at(1).at("content").get<std::string>(); };
    const auto data_of    = [](const json & chat) { return json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0); };

    const json chat_commands = convert(commands, deferred);
    const json chat_prose    = convert(prose, deferred);
    const std::string rest   = head + "\n" + comments + "\n\n" + permissions;
    require(context_of(chat_commands) == rest + "\n\n" + projectless + "\n\n" + deferred,
            "Projectless Chat goes to the user's own part: " + context_of(chat_commands));
    const std::string moved = non_technical + "\n\n" + writing + "\n\n" + projectless + "\n\n" + deferred;
    require(context_of(chat_prose) == rest + "\n\n" + moved,
            "the sections go to the end of the context, before the deferred tools: " + context_of(chat_prose));
    require(data_of(chat_prose) == moved.size() + 2, "the sections are data");
    require(json_value(chat_prose, SERVER_USER_CONTEXT_MODE_DATA_CHARS, (size_t) 0) ==
                (non_technical + "\n\n" + writing).size() &&
                !chat_commands.contains(SERVER_USER_CONTEXT_MODE_DATA_CHARS),
            "the request says how long the mode's sections that open the data are");

    // either section alone, and no other data
    const json only_non_technical = convert(head + "\n" + non_technical + "\n\n" + comments + "\n\n" + projectless, "");
    require(context_of(only_non_technical) == rest + "\n\n" + non_technical + "\n\n" + projectless &&
                data_of(only_non_technical) == (non_technical + "\n\n" + projectless).size() + 2,
            "Non-technical UI alone: " + context_of(only_non_technical));
    const json last_section = convert(head + "\n" + comments + "\n\n" + writing, "");
    require(context_of(last_section) == head + "\n" + comments + "\n\n" + permissions + "\n\n" + writing,
            "a section that ends the text: " + context_of(last_section));

    // the headings in another part stay
    const json elsewhere = convert(commands, "<skills_instructions>\n\n### Writing blocks\nA skill.\n</skills_instructions>");
    require(context_of(elsewhere) == rest + "\n\n<skills_instructions>\n\n### Writing blocks\nA skill.\n</skills_instructions>\n\n" + projectless &&
                data_of(elsewhere) == projectless.size() + 2,
            "a heading outside the app context stays: " + context_of(elsewhere));

    // rendered, both modes share the prompt up to the state the server keeps where the data starts
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto render = [&](json chat, size_t n_points) {
        std::vector<raw_buffer> files;
        const json params = oaicompat_chat_params_parse(chat, opt, files);
        const std::string prompt = params.at("prompt").get<std::string>();
        const json points = json_value(params, "branch_points_chars", json::array());
        require(points.size() == n_points && json_value(params, "context_branch_points_chars", json::array()) == points,
                "a point where the data starts and, after the mode's sections, one where the user's own data starts, "
                "both in the user's context: " + params.dump());
        std::vector<size_t> at;
        for (const auto & p : points) {
            at.push_back(p.get<size_t>());
        }
        return std::make_pair(prompt, at);
    };
    const auto [prompt_commands, at_commands] = render(chat_commands, 1);
    const auto [prompt_prose, at_prose]       = render(chat_prose, 2);
    require(at_commands[0] == at_prose[0] && prompt_commands.compare(0, at_commands[0], prompt_prose, 0, at_prose[0]) == 0,
            "both modes render the same up to the data: " + prompt_commands.substr(0, at_commands[0]) + " | " +
                prompt_prose.substr(0, at_prose[0]));
    require(prompt_prose.compare(at_prose[0], 2 + non_technical.size(), "\n\n" + non_technical) == 0,
            "and part where the data starts: " + prompt_prose.substr(at_prose[0]));
    require(prompt_prose.compare(at_prose[1], 2 + projectless.size(), "\n\n" + projectless) == 0,
            "the user's own part starts after the mode's sections, with Projectless Chat: " + prompt_prose.substr(at_prose[1]));

    // a Prose request with the user's own data in other parts too shares the prompt with one without up to there
    const json chat_own = convert(prose, "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n- mcp__tickets\n</tools>");
    const auto [prompt_own, at_own] = render(chat_own, 2);
    require(at_own == at_prose && prompt_own.compare(0, at_own[1], prompt_prose, 0, at_prose[1]) == 0 &&
                prompt_own.compare(0, at_own[1] + 5 + projectless.size() + deferred.size(), prompt_prose, 0,
                                   at_prose[1] + 5 + projectless.size() + deferred.size()) != 0,
            "another user of the mode parts after the point: " + prompt_own.substr(at_own[1]));
}

// The environment Codex and the ChatGPT desktop app open a conversation with, trimmed from what they send: its date
// and time zone go to its end, and the context prefix, where the server keeps the state that goes to the prompt
// cache, ends before them, so a new conversation of the same setup shares the folders and the sandbox after them, on
// another day and in another time zone too.
static void test_responses_environment_date_at_end() {
    const auto env = [](const std::string & cwd, const std::string & date, const std::string & zone) {
        return "<environment_context>\n  <cwd>" + cwd + "</cwd>\n  <shell>zsh</shell>\n  <current_date>" + date +
               "</current_date>\n  <timezone>" + zone + "</timezone>\n  <filesystem><permission_profile type=\"managed\">"
               "<entry access=\"write\"><path>" + cwd + "</path></entry></permission_profile></filesystem>\n</environment_context>";
    };
    const auto convert = [&](json user_parts) {
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"},
                                                                  {"text", "<permissions instructions>\nAsk.\n</permissions instructions>"}}})}},
                {{"role", "user"}, {"content", user_parts}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const auto parts = [](std::vector<std::string> texts) {
        json out = json::array();
        for (const auto & text : texts) {
            out.push_back({{"type", "input_text"}, {"text", text}});
        }
        return out;
    };
    const auto text_of = [](const json & message) {
        std::string text;
        for (const auto & part : message.at("content")) {
            text += part.at("text").get<std::string>();
        }
        return text;
    };

    const std::string folder = "/work/project";
    const json chat = convert(parts({ env(folder, "2026-12-01", "Asia/Shanghai") }));
    const std::string moved = "<environment_context>\n  <cwd>" + folder + "</cwd>\n  <filesystem>"
                              "<permission_profile type=\"managed\"><entry access=\"write\"><path>" + folder +
                              "</path></entry></permission_profile></filesystem>\n";
    const std::string date_lines = "  <shell>zsh</shell>\n  <current_date>2026-12-01</current_date>\n  <timezone>Asia/Shanghai</timezone>\n</environment_context>";
    require(text_of(chat.at("messages").at(2)) == moved + date_lines,
            "the shell, date and time zone go to the end of the environment: " + text_of(chat.at("messages").at(2)));
    require(json_value(chat, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == moved.size(),
            "the request says where they start");
    const json & words = chat.at("messages").at(3).at("content");
    require((words.is_string() ? words.get<std::string>() : text_of(chat.at("messages").at(3))) == "hi",
            "the user's words stay as sent: " + words.dump());

    // A different shell (<shell>fish</shell> vs <shell>zsh</shell>) shares the exact same prefix before <shell>.
    {
        std::string fish_env = env(folder, "2026-12-02", "America/New_York");
        fish_env.replace(fish_env.find("<shell>zsh</shell>"), 18, "<shell>fish</shell>");
        const json fish_chat = convert(parts({ fish_env }));
        require(json_value(fish_chat, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == moved.size() &&
                    text_of(fish_chat.at("messages").at(2)).compare(0, moved.size(), moved) == 0,
                "different shell shares the environment prefix up to <shell>: " + text_of(fish_chat.at("messages").at(2)));
    }

    // after the user's instructions in the same message, the point counts them
    const std::string agents = "# AGENTS.md instructions for /work/project\n\n<INSTRUCTIONS>\nBe brief.\n</INSTRUCTIONS>";
    const json with_agents = convert(parts({ agents, env(folder, "2026-12-01", "Asia/Shanghai") }));
    require(json_value(with_agents, SERVER_FIRST_USER_CONTEXT_CHARS, (size_t) 0) == agents.size() + moved.size(),
            "the point counts the message's text before the environment");

    // a first user message without an environment, and an environment without a date, stay as sent
    require(!convert(parts({ "Write a title." })).contains(SERVER_FIRST_USER_CONTEXT_CHARS), "no environment, no point");
    const std::string undated = "<environment_context>\n  <cwd>/w</cwd>\n</environment_context>";
    const json chat_undated = convert(parts({ undated }));
    require(!chat_undated.contains(SERVER_FIRST_USER_CONTEXT_CHARS) && text_of(chat_undated.at("messages").at(2)) == undated,
            "an environment without a date stays as sent");

    // rendered: the context prefix ends before the date, and a conversation on another day in another time zone shares
    // the prompt up to there
    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n"
            "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto parse = [&](json body) {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files);
    };
    const json today    = parse(chat);
    const json tomorrow = parse(convert(parts({ env(folder, "2026-12-02", "Europe/Berlin") })));
    const std::string prompt = today.at("prompt").get<std::string>();
    const size_t at = json_value(today, "context_prefix_chars", (size_t) 0);
    require(at > 0 && prompt.substr(0, at).size() >= moved.size() &&
                prompt.compare(at - moved.size(), moved.size(), moved) == 0,
            "the context prefix ends before the date: " + prompt.substr(0, at));
    require(json_value(tomorrow, "context_prefix_chars", (size_t) 0) == at &&
                tomorrow.at("prompt").get<std::string>().compare(0, at, prompt, 0, at) == 0,
            "another day's conversation shares the prompt up to there");
    const size_t context_end = prompt.find("<|im_start|>user\n");
    require(json_value(today, "context_branch_points_chars", json::array()).size() == 1 &&
                json_value(today, "context_branch_points_chars", json::array()).at(0).get<size_t>() < context_end,
            "the point where data would start stays a branch point inside the context prefix: " + today.dump());

    // a conversation in another folder parts inside the environment, after the user's context
    const json elsewhere = parse(convert(parts({ env("/work/other", "2026-12-01", "Asia/Shanghai") })));
    size_t common = 0;
    const std::string other = elsewhere.at("prompt").get<std::string>();
    while (common < prompt.size() && common < other.size() && prompt[common] == other[common]) {
        ++common;
    }
    require(common > context_end && common < at, "another folder parts inside the environment");

    // When the user's developer context also carries user-owned data (e.g. installed skills, deferred tools) AND the
    // first user message carries <environment_context>, a branch point is also emitted right at the system/user
    // boundary (after user data, before <environment_context>). Changing <cwd> then keeps the entire user-data prefix
    // on both ChatML/Qwen-like and Gemma-like templates instead of falling back before the user's skills.
    const std::string skills =
        "<skills_instructions>\n## Skills\nA skill is a set of local instructions.\n### Skill roots\n"
        "- `r0` = `/Users/infer/.codex/skills/.system`\n"
        "- `r1` = `/Users/infer/.agents/skills`\n"
        "### Available skills\n"
        "- skill-creator: Create skills. (file: r0/skill-creator/SKILL.md)\n"
        "- custom-skill: Custom user skill with long instructions. (file: r1/custom-skill/SKILL.md)\n"
        "</skills_instructions>";
    const auto convert_with_skills = [&](const std::string & cwd) {
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", skills}}})}},
                {{"role", "user"},      {"content", json::array({{{"type", "input_text"}, {"text", env(cwd, "2026-12-01", "Asia/Shanghai")}}})}},
                {{"role", "user"},      {"content", "hi"}},
            })},
        });
    };
    for (const std::pair<std::string, std::string> & tmpl_case : {
             std::make_pair(
                 std::string("{% for message in messages %}<|im_start|>{{ message.role }}\n"
                             "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
                             "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"),
                 std::string("<|im_start|>user\n")),
             std::make_pair(
                 std::string("{% for message in messages %}<|turn>{{ message.role }}\n"
                             "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
                             "<turn|>\n{% endfor %}{% if add_generation_prompt %}<|turn>model\n{% endif %}"),
                 std::string("<|turn>user\n")),
         }) {
        server_chat_params t_opt{};
        t_opt.use_jinja          = true;
        t_opt.prefill_assistant  = true;
        t_opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
        t_opt.force_pure_content = true;
        t_opt.tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl_case.first);
        std::vector<raw_buffer> f1, f2;
        json c1 = convert_with_skills("/work/proj-a");
        json c2 = convert_with_skills("/work/proj-b");
        const json p1 = oaicompat_chat_params_parse(c1, t_opt, f1);
        const json p2 = oaicompat_chat_params_parse(c2, t_opt, f2);
        const std::string s1 = p1.at("prompt").get<std::string>();
        const std::string s2 = p2.at("prompt").get<std::string>();
        const size_t user_turn = s1.find(tmpl_case.second);
        const size_t custom_skill_pos = s1.find("custom-skill");
        require(user_turn != std::string::npos && custom_skill_pos != std::string::npos && custom_skill_pos < user_turn,
                "user skill appears before user turn");
        const json cb = json_value(p1, "context_branch_points_chars", json::array());
        const json br = json_value(p1, "branch_points_chars", json::array());
        require(cb.size() >= 2 && cb.back().get<size_t>() == user_turn,
                "system-end boundary is emitted as a context branch point after user skills: " + p1.dump());
        require(std::find(br.begin(), br.end(), json(user_turn)) != br.end(),
                "system-end boundary is also in branch_points_chars: " + p1.dump());
        require(s1.compare(0, user_turn, s2, 0, user_turn) == 0,
                "conversations in different folders share the full prompt up to the system-end branch point");
    }
}

// A ChatGPT chat in a project and one outside a project, trimmed from what the app sends: the one outside has the
// section Projectless Chat and more writable roots, one of them its own folder, the cwd. Both go to the user's own
// part of the data, the cwd's root leaving first, so the two chats render the same up to where that part starts.
static void test_chatgpt_project_shares_the_context() {
    const std::string head        = "<app-context>\n# Codex desktop context\n- Desktop app.\n\n### Thread Coordination\n- Threads.\n";
    const std::string comments    = "### Inline Code Comments\n- Tight ranges.\n</app-context>";
    const std::string non_tech    = "### Non-technical UI\n- The user has requested a non-technical UI.";
    const std::string writing     = "### Writing blocks\n\n- Use writing blocks for drafts.";
    const std::string projectless = "### Projectless Chat\nThis projectless thread starts in a generated directory.";
    const std::string escalation  = "<permissions instructions>\nFilesystem sandboxing.\n# Escalation Requests\n\nAsk with require_escalated.";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";
    const auto convert = [&](bool project) {
        const std::string folder = project ? "/work/ChatGPT/demo" : "/work/Codex/0000-00-00/task";
        const std::string app    = head + "\n" + non_tech + "\n\n" + comments + "\n\n" + writing + (project ? "" : "\n\n" + projectless);
        const std::string roots  = project ? "\n The writable roots are `" + folder + "`, `/private/tmp`.\n</permissions instructions>"
                                           : "\n The writable roots are `/work/Codex`, `" + folder + "`, `/private/tmp`.\n</permissions instructions>";
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", app}},
                                                                 {{"type", "input_text"}, {"text", escalation + roots}},
                                                                 {{"type", "input_text"}, {"text", deferred}}})}},
                {{"role", "user"}, {"content", json::array({{{"type", "input_text"},
                                                             {"text", "<environment_context>\n  <cwd>" + folder + "</cwd>\n</environment_context>"}}})}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const json project = convert(true), outside = convert(false);
    const std::string outside_context = outside.at("messages").at(1).at("content").get<std::string>();
    require(outside_context.find("\n\n The writable roots are `/work/Codex`, `/private/tmp`.\n\n") != std::string::npos &&
                outside_context.find("0000-00-00/task`") == std::string::npos,
            "the cwd leaves the writable roots, which go to the data: " + outside_context);
    require(project.at("messages").at(1).at("content").get<std::string>().find("\n\n The writable root is `/private/tmp`.\n\n") !=
                std::string::npos,
            "in a project too: " + project.at("messages").at(1).at("content").get<std::string>());

    server_chat_params opt{};
    opt.use_jinja          = true;
    opt.prefill_assistant  = true;
    opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
    opt.force_pure_content = true;
    opt.tmpls = common_chat_templates_init(/* model= */ nullptr,
            "{% for message in messages %}<|im_start|>{{ message.role }}\n"
            "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const auto render = [&](json chat) {
        std::vector<raw_buffer> files;
        const json params = oaicompat_chat_params_parse(chat, opt, files);
        const json points = json_value(params, "context_branch_points_chars", json::array());
        require(points.size() == 2, "where the data and the user's own part start: " + params.dump());
        return std::make_pair(params.at("prompt").get<std::string>(), points.at(1).get<size_t>());
    };
    const auto [prompt_project, at_project] = render(project);
    const auto [prompt_outside, at_outside] = render(outside);
    require(at_project == at_outside && prompt_project.compare(0, at_project, prompt_outside, 0, at_outside) == 0,
            "a chat in a project renders as one outside up to the user's own part: " + prompt_project.substr(0, at_project));
    require(prompt_outside.compare(at_outside, 2 + projectless.size(), "\n\n" + projectless) == 0 &&
                prompt_project.rfind("\n\n The writable root is `", at_project) == at_project,
            "and they part there: " + prompt_outside.substr(at_outside, 80) + " | " + prompt_project.substr(at_project, 80));
}

// Codex's skills: every skill root but Codex's system skills, the user's own and the plugins', goes with its skills to
// the end of the user's context, so users with other skills and plugins share the context up to there; the system
// skills stay, numbered as for a user with nothing else.
static void test_responses_user_skills_move() {
    const std::string head = "<skills_instructions>\n## Skills\nA skill is a set of local instructions.\n";
    const auto skills = [&](const std::vector<std::pair<std::string, std::string>> & roots,
                            const std::vector<std::string> & lines) {
        std::string t = head + "### Skill roots\n";
        for (const auto & [label, path] : roots) {
            t += "- `" + label + "` = `" + path + "`\n";
        }
        t += "### Available skills\n";
        for (const auto & line : lines) {
            t += line + "\n";
        }
        return t + "</skills_instructions>";
    };
    const std::string permissions = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";
    const auto convert = [&](const std::string & skills_text) {
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", skills_text}},
                                                                 {{"type", "input_text"}, {"text", permissions}}})}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };
    const auto context_of = [](const json & chat) { return chat.at("messages").at(1).at("content").get<std::string>(); };
    const auto data_of    = [](const json & chat) { return json_value(chat, SERVER_USER_CONTEXT_DATA_CHARS, (size_t) 0); };

    // macOS: Codex lists the user's root first
    const std::string sys  = "/Users/infer/.codex/skills/.system";
    const std::string own  = "/Users/infer/.codex/skills";
    const std::string none = skills({ { "r0", sys } }, { "- imagegen: Images. (file: r0/imagegen/SKILL.md)",
                                                         "- skill-creator: Skills. (file: r0/skill-creator/SKILL.md)" });
    const std::string with = skills({ { "r0", own }, { "r1", sys } },
                                    { "- imagegen: Images. (file: r1/imagegen/SKILL.md)",
                                      "- skill-creator: Skills. (file: r1/skill-creator/SKILL.md)",
                                      "- release-notes: Notes. (file: r0/release-notes/SKILL.md)" });
    const json chat_none = convert(none);
    const json chat_with = convert(with);
    require(context_of(chat_none) == none + "\n\n" + permissions && data_of(chat_none) == 0,
            "a user without skills of their own: as sent: " + context_of(chat_none));
    const std::string moved =
        "<skills_instructions>\n## More skills\nThe user also installed the skills below. Use them exactly like the "
        "skills above: when a task matches one, read its SKILL.md first. Their short paths expand with these roots.\n"
        "### Skill roots\n- `r1` = `" + own + "`\n### Available skills\n"
        "- release-notes: Notes. (file: r1/release-notes/SKILL.md)\n</skills_instructions>";
    require(context_of(chat_with) == none + "\n\n" + permissions + "\n\n" + moved,
            "the user's skills go to the end, the system skills stay as a user without any has them: " +
                context_of(chat_with));
    require(data_of(chat_with) == moved.size() + 2, "they are data");

    // Windows with the ChatGPT desktop app: its plugins go too, after the user's own root
    const std::string wsys = "C:/Users/infer/.codex/skills/.system", bundled = "C:/Users/infer/.codex/plugins/cache/openai-bundled";
    const std::string wown = "C:/Users/infer/.codex/skills";
    const json chat_win = convert(skills({ { "r0", wown }, { "r1", wsys }, { "r2", bundled } },
                                         { "- imagegen: Images. (file: r1/imagegen/SKILL.md)",
                                           "- pdf:pdf: PDFs. (file: r2/pdf/1.0.0/skills/pdf/SKILL.md)",
                                           "- notes: Notes. (file: r0/notes/SKILL.md)" }));
    const std::string win_kept = skills({ { "r0", wsys } }, { "- imagegen: Images. (file: r0/imagegen/SKILL.md)" });
    require(context_of(chat_win).rfind(win_kept + "\n\n" + permissions + "\n\n<skills_instructions>", 0) == 0 &&
                context_of(chat_win).find("- `r1` = `" + wown + "`\n- `r2` = `" + bundled + "`\n### Available skills\n"
                                          "- pdf:pdf: PDFs. (file: r2/pdf/1.0.0/skills/pdf/SKILL.md)\n"
                                          "- notes: Notes. (file: r1/notes/SKILL.md)\n") != std::string::npos,
            "the system skills stay, the user's root and the plugin's follow in the order sent: " + context_of(chat_win));

    // the plugins of two users' apps: one with the app's own, one whose account adds plugins and replaces the app's
    // visualize with its own; they share the context up to the moved skills, as a Codex CLI user without plugins does
    const std::string curated = "C:/Users/infer/.codex/plugins/cache/openai-curated-remote";
    const std::string runtime = "C:/Users/infer/.codex/plugins/cache/openai-primary-runtime";
    const json chat_app = convert(skills({ { "r0", wsys }, { "r1", bundled }, { "r2", runtime } },
                                         { "- imagegen: Images. (file: r0/imagegen/SKILL.md)",
                                           "- computer-use:computer-use: Apps. (file: r1/computer-use/0.0.0/skills/computer-use/SKILL.md)",
                                           "- pdf:pdf: PDFs. (file: r2/pdf/0.0.0/skills/pdf/SKILL.md)",
                                           "- visualize:visualize: Charts. (file: r1/visualize/0.0.0/skills/visualize/SKILL.md)" }));
    const json chat_account = convert(skills({ { "r0", wsys }, { "r1", bundled }, { "r2", curated + "/google-drive/0.0.0/skills" },
                                               { "r3", curated }, { "r4", runtime } },
                                             { "- imagegen: Images. (file: r0/imagegen/SKILL.md)",
                                               "- computer-use:computer-use: Apps. (file: r1/computer-use/0.0.0/skills/computer-use/SKILL.md)",
                                               "- google-drive:google-docs: Docs. (file: r2/google-docs/SKILL.md)",
                                               "- pdf:pdf: PDFs. (file: r4/pdf/0.0.0/skills/pdf/SKILL.md)",
                                               "- visualize:visualize: Charts, newer. (file: r3/visualize/0.0.0/skills/visualize/SKILL.md)" }));
    const std::string shared = win_kept + "\n\n" + permissions + "\n\n<skills_instructions>\n## More skills\n";
    require(context_of(chat_app).rfind(shared, 0) == 0 && context_of(chat_account).rfind(shared, 0) == 0,
            "the app's plugins and the account's go to the end alike: " + context_of(chat_app) + " | " + context_of(chat_account));
    require(context_of(chat_app).find("- `r1` = `" + bundled + "`\n- `r2` = `" + runtime + "`\n") != std::string::npos &&
                context_of(chat_app).find("- visualize:visualize: Charts. (file: r1/visualize/") != std::string::npos,
            "numbered after the system skills' root, in the order sent: " + context_of(chat_app));
    require(context_of(convert(win_kept)) == win_kept + "\n\n" + permissions, "only the system skills: as sent");

    // only the user's own roots, or a table Codex does not write so: as sent
    const std::string only_own = skills({ { "r0", own } }, { "- notes: Notes. (file: r0/notes/SKILL.md)" });
    require(context_of(convert(only_own)) == only_own + "\n\n" + permissions, "no shared root: as sent");
    std::string odd = with;
    odd.replace(odd.find("- `r0`"), 6, "* `r0`");
    require(context_of(convert(odd)) == odd + "\n\n" + permissions, "another layout: as sent");
}

static void test_prompt_only_fast_path() {
    auto verify = [](const std::string & src, const common_chat_templates_inputs & base) {
        common_chat_templates_ptr tmpls(common_chat_templates_init(nullptr, src));
        common_chat_templates_inputs full_in = base;
        full_in.prompt_only = false;
        const auto full = common_chat_templates_apply(tmpls.get(), full_in);

        common_chat_templates_inputs probe_in = base;
        probe_in.prompt_only = true;
        const auto probe = common_chat_templates_apply(tmpls.get(), probe_in);

        require(probe.prompt == full.prompt, "prompt_only prompt diverged from full render");
        require(probe.prompt_input_spans.size() == full.prompt_input_spans.size(),
                "prompt_only span count diverged from full render");
        for (size_t i = 0; i < full.prompt_input_spans.size(); ++i) {
            require(probe.prompt_input_spans[i].offset == full.prompt_input_spans[i].offset &&
                    probe.prompt_input_spans[i].length == full.prompt_input_spans[i].length,
                    "prompt_only input spans diverged from full render");
        }
        require(probe.parser.empty() && probe.grammar.empty(),
                "prompt_only fast path unexpectedly constructed parser or grammar");
    };

    common_chat_msg sys;
    sys.role = "system";
    sys.content = "System instructions.";
    common_chat_msg user;
    user.role = "user";
    user.content = "Hello";

    common_chat_tool tool;
    tool.name = "lookup";
    tool.description = "Look up a key.";
    tool.parameters = R"({"type":"object","properties":{"key":{"type":"string"}},"required":["key"]})";

    // Autoparser (ChatML/Qwen-like) template
    const std::string chatml =
        "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
    for (bool add_gen : { false, true }) {
        common_chat_templates_inputs in;
        in.messages = { sys, user };
        in.tools = { tool };
        in.use_jinja = true;
        in.add_generation_prompt = add_gen;
        verify(chatml, in);
    }

    // Gemma 4 template with <turn|>\n -> <|turn>model\n completion on add_generation_prompt
    const std::string gemma4 =
        "{#- OpenAI Chat Completions: test -#}"
        "{%- for m in messages -%}<|turn>{{ m['role'] }}\n{{ m['content'] }}<turn|>\n{%- endfor -%}"
        "{%- if tools -%}{# <|call: #}{%- endif -%}";
    for (bool add_gen : { false, true }) {
        common_chat_templates_inputs in;
        in.messages = { sys, user };
        in.tools = { tool };
        in.use_jinja = true;
        in.add_generation_prompt = add_gen;
        verify(gemma4, in);
    }
}

// ChatGPT desktop app 26.1123+ appends a per-account <recommended_plugins> block listing curated plugins not yet
// installed. Moving it into the user-owned context data tail keeps the preceding developer context (including
// <multi_agent_role>, <multi_agent_mode>, and Prose detail-mode sections) identical across accounts and compatible
// with caches built without <recommended_plugins>.
static void test_responses_recommended_plugins_move() {
    const std::string app_ctx =
        "<app-context>\n# Codex desktop context\n- Desktop app.\n\n"
        "### Non-technical UI\n- The user has requested a non-technical UI.\n\n"
        "### Inline Code Comments\n- Tight ranges.\n</app-context>";
    const std::string permissions = "<permissions instructions>\nApproval policy is `never`.\n</permissions instructions>";
    const std::string deferred    = "<tools>\nDeferred tool namespaces:\n- mcp__node_repl\n</tools>";
    const std::string multi_role  = "<multi_agent_role>Primary agent.</multi_agent_role>";
    const std::string multi_mode  = "<multi_agent_mode>Mode rules.</multi_agent_mode>";
    const std::string rec_a =
        "<recommended_plugins>\nHere is a list of plugins that are available but not installed.\n\n"
        "- Alpha (alpha-plugin)\n- Beta (beta-plugin)\n</recommended_plugins>";
    const std::string rec_b =
        "<recommended_plugins>\nHere is a list of plugins that are available but not installed.\n\n"
        "- Gamma (gamma-plugin)\n</recommended_plugins>";

    const auto convert = [&](const std::string & rec) {
        json dev_parts = json::array({
            {{"type", "input_text"}, {"text", app_ctx}},
            {{"type", "input_text"}, {"text", permissions}},
            {{"type", "input_text"}, {"text", deferred}},
        });
        if (!rec.empty()) {
            dev_parts.push_back({{"type", "input_text"}, {"text", rec}});
        }
        return server_chat_convert_responses_to_chatcmpl({
            {"model", "m"},
            {"input", json::array({
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
                {{"role", "developer"}, {"content", dev_parts}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", multi_role}}})}},
                {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", multi_mode}}})}},
                {{"role", "user"}, {"content", "hi"}},
            })},
        });
    };

    const json none = convert("");
    const json with_a = convert(rec_a);
    const json with_b = convert(rec_b);
    const std::string ctx_a = with_a.at("messages").at(1).at("content").get<std::string>();
    require(ctx_a.find(multi_mode) < ctx_a.find("<recommended_plugins>"),
            "recommended_plugins moves after multi_agent_mode: " + ctx_a);
    require(ctx_a.find("Non-technical UI") < ctx_a.find("<recommended_plugins>"),
            "recommended_plugins moves after Prose detail-mode section: " + ctx_a);

    for (const std::string & tmpl : {
             std::string("{% for message in messages %}<|im_start|>{{ message.role }}\n"
                         "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
                         "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"),
             std::string("{% for message in messages %}<|turn>{{ message.role }}\n"
                         "{% if message.content is string %}{{ message.content }}{% else %}{% for part in message.content %}{{ part.text }}{% endfor %}{% endif %}"
                         "<turn|>\n{% endfor %}{% if add_generation_prompt %}<|turn>model\n{% endif %}"),
         }) {
        server_chat_params opt{};
        opt.use_jinja          = true;
        opt.prefill_assistant  = true;
        opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
        opt.force_pure_content = true;
        opt.tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl);
        const auto parse = [&](json chat) {
            std::vector<raw_buffer> files;
            return oaicompat_chat_params_parse(chat, opt, files);
        };
        const json p_none = parse(none);
        const json p_a    = parse(with_a);
        const json p_b    = parse(with_b);
        const json pts_none = json_value(p_none, "context_branch_points_chars", json::array());
        const json pts_a    = json_value(p_a, "context_branch_points_chars", json::array());
        const json pts_b    = json_value(p_b, "context_branch_points_chars", json::array());
        require(pts_none.size() == 2 && pts_a == pts_none && pts_b == pts_none,
                "context branch points match across none / rec_a / rec_b: " + pts_none.dump() + " | " + pts_a.dump());
        const size_t at = pts_none.at(1).get<size_t>();
        const std::string s_none = p_none.at("prompt").get<std::string>();
        const std::string s_a    = p_a.at("prompt").get<std::string>();
        const std::string s_b    = p_b.at("prompt").get<std::string>();
        require(s_a.compare(0, at, s_none, 0, at) == 0 && s_b.compare(0, at, s_none, 0, at) == 0,
                "prompts with/without/different recommended_plugins match up to user-data branch point");
    }

    // Also starts the user-context system message when <recommended_plugins> is the only user-context developer part.
    const json rec_only = server_chat_convert_responses_to_chatcmpl({
        {"model", "m"},
        {"input", json::array({
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
            {{"role", "developer"}, {"content", json::array({{{"type", "input_text"}, {"text", rec_a}}})}},
            {{"role", "user"}, {"content", "hi"}},
        })},
    });
    require(rec_only.at("messages").size() == 3 &&
                rec_only.at("messages").at(0).at("content") == "You are Codex." &&
                rec_only.at("messages").at(1).at("content") == rec_a,
            "recommended_plugins alone splits into user context: " + rec_only.dump());
}

int main() {
    try {
        test_supersedes();
        test_memory_cache();
        test_disk_cache();
        test_chat_request_reports_the_opening();
        test_claude_environment_opens_the_conversation();
        test_claude_environment_of_two_users();
        test_claude_tool_reference_results();
        test_claude_code_user_part();
        test_claude_desktop_code_user_part();
        test_chat_request_reports_branch_points();
        test_responses_request_layout();
        test_chatgpt_detail_modes_share_the_context();
        test_chatgpt_project_shares_the_context();
        test_responses_environment_date_at_end();
        test_responses_user_skills_move();
        test_responses_recommended_plugins_move();
        test_prompt_only_fast_path();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    return 0;
}
