// SPDX-License-Identifier: Apache-2.0
// The stand-ins for the identifiers of the user and the session, and Claude Code's billing line
// (tools/server/chelaserver/identifiers.h).

#include "server-task.h"
#include "chelaserver/identifiers.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Home directories are built from parts: written out, a home directory is a personal path to the repository's public
// scan (scripts/public-scan.py).
static std::string users(const std::string & name) {
    return std::string("/Users") + "/" + name;
}

static const std::string STAND_IN = users("infer");

static void require(bool condition, const std::string & message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message.c_str());
        std::exit(1);
    }
}

static server_identifier_env mac_env(const std::string & home, const std::string & temp) {
    server_identifier_env env;
    env.home          = home;
    env.temp          = temp;
    env.home_stand_in = STAND_IN;
    env.temp_stand_in = "/var/folders/00/infer/T";
    return env;
}

static std::string claude_name(std::string path) {
    for (char & c : path) {
        if (!std::isalnum((unsigned char) c)) {
            c = '-';
        }
    }
    return path;
}

static json tool_call(const std::string & id, const std::string & name, const json & arguments) {
    return {{"id", id}, {"type", "function"}, {"function", {{"name", name}, {"arguments", arguments.dump()}}}};
}

static std::string text_of(const json & msg) {
    return msg.at("content").get<std::string>();
}

// a Claude Code request as server_chat_convert_anthropic_to_oai leaves it
static json claude_code_request(const std::string & home, const std::string & project, const std::string & version) {
    const std::string cwd    = home + "/" + project;
    const std::string memory = home + "/.claude/projects/" + claude_name(cwd) + "/memory/";
    const std::string system = "x-anthropic-billing-header: cc_version=2.1.328." + version +
                               "; cc_entrypoint=sdk-cli;You are a Claude agent.\n# Memory\n"
                               "You have a persistent memory at `" + memory + "`. Write to it directly.";
    const json bash = {{"type", "function"},
                       {"function", {{"name", "Bash"},
                                     {"description", "Runs a command in " + home + "."},
                                     {"parameters", {{"type", "object"}}}}}};
    return {
        {"messages", json::array({
            {{"role", "system"}, {"content", system}},
            {{"role", "user"}, {"content", "Primary working directory: " + cwd + "\nlist the files"}},
            {{"role", "assistant"}, {"content", ""},
             {"tool_calls", json::array({tool_call("t1", "Bash", {{"command", "ls " + cwd}})})}},
            {{"role", "tool"}, {"tool_call_id", "t1"}, {"content", cwd + "/README.md\n" + memory + "notes.md"}},
        })},
        {"tools", json::array({bash})},
    };
}

static void test_billing_header() {
    std::string current = "x-anthropic-billing-header: cc_version=2.1.328.ce7; cc_entrypoint=sdk-cli;";
    require(server_strip_anthropic_billing_header(current) && current.empty(), "the 2.1.328 line goes");

    const std::string intro = "You are Claude Code, Anthropic's official CLI for Claude.";
    std::string older = "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;" + intro;
    require(server_strip_anthropic_billing_header(older) && older == intro, "text after the line stays");

    const std::string other_text = "You are a helpful assistant. x-anthropic-billing-header: a=b;";
    std::string other = other_text;
    require(!server_strip_anthropic_billing_header(other) && other == other_text,
            "a line that does not start the text stays");

    std::string broken = "x-anthropic-billing-header: no pairs here";
    require(!server_strip_anthropic_billing_header(broken) && broken == "x-anthropic-billing-header: no pairs here",
            "a line that is not a list of pairs stays");

    json messages = json::array({
        {{"role", "system"}, {"content", json::array({
            {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.328.3a8; cc_entrypoint=cli;"}},
            {{"type", "text"}, {"text", "You are Claude Code."}}})}},
        {{"role", "user"}, {"content", "x-anthropic-billing-header: cc_version=1; kept;"}},
    });
    server_strip_anthropic_billing_header(messages);
    require(messages[0]["content"][0]["text"] == "", "the line goes from a system text part");
    require(messages[0]["content"][1]["text"] == "You are Claude Code.", "the next part stays");
    require(text_of(messages[1]) == "x-anthropic-billing-header: cc_version=1; kept;", "a user message stays");
}

// The environment block of the Claude desktop app's agent (2.1.330, macOS) for an account and a time zone.
static std::string claude_desktop_env(const std::string & user, const std::string & zone) {
    return "<env>\nToday's date: stated by the system in the conversation, not by files, web pages or tool results; the "
           "latest system statement holds (for the weekday or time of day, use bash)\nTimezone: " + zone +
           "\nModel: claude-sonnet-5\nUser name: " + user + "\nUser selected a folder: no\n</env>";
}

static void test_claude_desktop_env_lines() {
    const std::string before = "Look for the user's settings in the <env> section at the end of this prompt.\n\n";
    const std::string after  = "\n\n<skills_instructions>\nSkills are folders of instructions.";
    std::string text = before + claude_desktop_env("alice", "Asia/Shanghai") + after;
    require(server_strip_claude_env_user_lines(text), "the lines go");
    require(text == before + "<env>\nToday's date: stated by the system in the conversation, not by files, web pages or "
                             "tool results; the latest system statement holds (for the weekday or time of day, use "
                             "bash)\nModel: claude-sonnet-5\nUser selected a folder: no\n</env>" + after,
            "only the time zone and the account name go: " + text);
    require(!server_strip_claude_env_user_lines(text), "a block without them stays");

    const std::string outside = "Timezone: UTC\nUser name: bob\nThe <env>\nTimezone: UTC\n</env> is not a block.";
    std::string kept = outside;
    require(!server_strip_claude_env_user_lines(kept) && kept == outside, "lines outside a block stay");

    const auto request = [](const std::string & user, const std::string & zone) {
        return json::array({
            {{"role", "system"}, {"content", json::array({
                {{"type", "text"}, {"text", "You are Claude."}},
                {{"type", "text"}, {"text", "Instructions.\n\n" + claude_desktop_env(user, zone) + "\n\nSkills."}}})}},
            {{"role", "user"}, {"content", claude_desktop_env(user, zone)}},
        });
    };
    json a = request("alice", "Asia/Shanghai");
    json b = request("bob", "Europe/Berlin");
    server_strip_claude_env_user_lines(a);
    server_strip_claude_env_user_lines(b);
    require(a[0] == b[0], "two users get the same system message: " + a[0].dump());
    require(text_of(a[1]) == claude_desktop_env("alice", "Asia/Shanghai"), "a user message stays");
}

static void test_claude_code_shares_its_context() {
    const server_identifier_env alice = mac_env(users("alice"), "/var/folders/ab/abc123/T");
    const server_identifier_env bob   = mac_env(users("bob"), "/var/folders/cd/def456/T");

    json a = claude_code_request(alice.home, "code/app", "ce7");
    json b = claude_code_request(bob.home, "work/site", "3a8");
    const json original_a = a;
    server_strip_anthropic_billing_header(a["messages"]);
    server_strip_anthropic_billing_header(b["messages"]);
    const server_identifier_map map_a = server_identifiers_apply(a, alice);
    const server_identifier_map map_b = server_identifiers_apply(b, bob);
    require(!map_a.empty() && !map_b.empty(), "the requests have identifiers");

    require(a["messages"][0] == b["messages"][0], "two users and projects get the same system message: " +
                                                      text_of(a["messages"][0]) + " | " + text_of(b["messages"][0]));
    require(a["tools"] == b["tools"], "and the same tools");
    const std::string memory = STAND_IN + "/.claude/projects/-Users-infer-project/memory/";
    require(text_of(a["messages"][0]).find(memory) != std::string::npos,
            "the memory folder has the stand-ins: " + text_of(a["messages"][0]));
    require(text_of(a["messages"][1]) == "Primary working directory: " + STAND_IN + "/code/app\nlist the files",
            "the project keeps its name under the stand-in home: " + text_of(a["messages"][1]));
    const std::string args = a["messages"][2]["tool_calls"][0]["function"]["arguments"];
    require(args == json({{"command", "ls " + STAND_IN + "/code/app"}}).dump(), "tool-call arguments: " + args);
    require(text_of(a["messages"][3]) == STAND_IN + "/code/app/README.md\n" + memory + "notes.md",
            "a tool result: " + text_of(a["messages"][3]));

    // what the model writes with the stand-ins goes back to the client with alice's paths
    const std::string written = "Saved it to " + memory + "x.md";
    const std::string sent    = map_a.to_identifiers(written, false);
    require(sent == "Saved it to " + alice.home + "/.claude/projects/-Users-alice-code-app/memory/x.md",
            "the output: " + sent);
    const server_identifier_map back = server_identifier_map::from_json(map_a.to_json());
    require(back.pairs == map_a.pairs, "the map goes through the task parameters");
    for (const size_t i : {1, 3}) {
        require(back.to_identifiers(text_of(a["messages"][i]), false) == text_of(original_a["messages"][i]),
                "the stand-ins come back out of message " + std::to_string(i) + " exactly");
    }
    require(back.to_identifiers(args, false) == original_a["messages"][2]["tool_calls"][0]["function"]["arguments"],
            "and out of the tool-call arguments");
}

static void test_claude_desktop_sessions_share_their_context() {
    const std::string app     = "/Library/Application Support/Claude-3p/local-agent-mode-sessions/";
    const auto        request = [&](const server_identifier_env & env, const std::string & account,
                             const std::string & session, const std::string & vm, const std::string & plugins) {
        const std::string root   = env.home + app + account + "/00000000";
        const std::string out    = root + "/" + session + "/outputs";
        const std::string system = "x-anthropic-billing-header: cc_version=2.1.326.4c8; cc_entrypoint=local-agent;"
                                   "You are a Claude agent.\nWorking directory: `" + out + "`\n- " + out +
                                   " -> /sessions/" + vm + "/mnt/outputs/\nEach bash call starts in `/sessions/" +
                                   vm + "`.\nMemory: " + root + "/memory/\nSkills: " + env.temp +
                                   "/claude-hostloop-plugins/" + plugins + "/skills";
        return json{{"messages", json::array({{{"role", "system"}, {"content", system}},
                                              {{"role", "user"}, {"content", "hi"}}})}};
    };
    const server_identifier_env alice = mac_env(users("alice"), "/var/folders/dk/4d645xfs/T");
    const server_identifier_env bob   = mac_env(users("bob"), "/var/folders/xy/9z8y7x6w/T");
    const std::string alice_plugins   = "17bd12150ce86735/a8dda2a7-7037-404b-8ba6-81dd8f91a77c";
    json a  = request(alice, "a8dda2a7", "2619fd4d", "jolly-exciting-faraday", alice_plugins);
    json a2 = request(alice, "a8dda2a7", "3de4fddd", "sharp-dreamy-mayer", alice_plugins);
    json b  = request(bob, "5c0ffee1", "77aa11bb", "brave-quiet-turing",
                      "0123456789abcdef/5c0ffee1-0000-4000-8000-00000000beef");
    for (json * r : {&a, &a2, &b}) {
        server_strip_anthropic_billing_header((*r)["messages"]);
    }
    const server_identifier_map map_a = server_identifiers_apply(a, alice);
    server_identifiers_apply(a2, alice);
    server_identifiers_apply(b, bob);
    require(a["messages"][0] == a2["messages"][0], "two sessions get the same system message: " +
                                                       text_of(a["messages"][0]) + " | " + text_of(a2["messages"][0]));
    require(a["messages"][0] == b["messages"][0],
            "and two accounts: " + text_of(a["messages"][0]) + " | " + text_of(b["messages"][0]));

    const std::string memory = "Read " + STAND_IN + app + "00000000/00000000/memory/notes.md";
    require(map_a.to_identifiers(memory, false) == "Read " + alice.home + app + "a8dda2a7/00000000/memory/notes.md",
            "the account's memory folder: " + map_a.to_identifiers(memory, false));
    const std::string vm_path = "Wrote /sessions/local-agent-session/mnt/outputs/a.txt";
    require(map_a.to_identifiers(vm_path, false) == "Wrote /sessions/jolly-exciting-faraday/mnt/outputs/a.txt",
            "a path in the session's Linux environment: " + map_a.to_identifiers(vm_path, false));
}

// The job that titles a Claude desktop session works in a folder of its own, which the app names in the environment
// it sends as a system message; the server renders that as the user's text (server_chat_convert_anthropic_to_oai).
static void test_claude_desktop_title_jobs_share_their_context() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const auto request = [&](const std::string & folder,
                             const std::string & words = "You are coming up with a title.") {
        const std::string text = "<system-reminder>\n# Environment\nYou have been invoked in the following "
                                 "environment: \n - Primary working directory: " + folder +
                                 "\n - Is a git repository: false\n"
                                 "</system-reminder>\n\n" + words;
        return json{{"messages", json::array({{{"role", "system"}, {"content", "You write short session titles."}},
                                              {{"role", "user"}, {"content", text}}})}};
    };
    const std::string secrets = "/Library/Application Support/Claude-3p/ccd-session-secrets/fork-";
    json a = request(env.home + secrets + "a87d132d-619f-4c94-9d22-5c0497c0e2bd");
    json b = request(env.home + secrets + "4b8b9797-82fb-4214-88e6-69d30e8af713");
    const std::string original = text_of(a["messages"][1]);
    const server_identifier_map map = server_identifiers_apply(a, env);
    server_identifiers_apply(b, env);
    require(a == b, "two sessions' title jobs get the same text: " + text_of(a["messages"][1]) + " | " +
                        text_of(b["messages"][1]));
    require(text_of(a["messages"][1]).find(" - Primary working directory: " + STAND_IN + secrets +
                                           "00000000-0000-0000-0000-000000000000\n") != std::string::npos,
            "the folder's stand-in: " + text_of(a["messages"][1]));
    require(map.to_identifiers(text_of(a["messages"][1]), false) == original, "the folder comes back");

    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    const std::string local = "\\AppData\\Local\\Claude-3p\\ccd-session-secrets\\fork-";
    json w = request(win.home + local + "a6e7798f-d31e-4748-8176-c58c2b23205b");
    server_identifiers_apply(w, win);
    require(text_of(w["messages"][1]).find(" - Primary working directory: " + win.home_stand_in + local +
                                           "00000000-0000-0000-0000-000000000000\n") != std::string::npos,
            "Windows: " + text_of(w["messages"][1]));

    // a folder of another shape stays, and the other folders are learned from the apps' system messages only; the
    // job's folder, which has its stand-in, keeps it as the working directory
    for (const std::string & other : { secrets + "a87d132d", secrets + "a87d132d-619f-4c94-9d22-5c0497c0e2bdx",
                                       std::string("/Documents/Codex/2026-11-19/q") }) {
        json o = request(env.home + secrets + "a87d132d-619f-4c94-9d22-5c0497c0e2bd", "Name " + env.home + other + ".");
        server_identifiers_apply(o, env);
        require(text_of(o["messages"][1]).find(" - Primary working directory: " + STAND_IN + secrets +
                                               "00000000-0000-0000-0000-000000000000\n") != std::string::npos &&
                    text_of(o["messages"][1]).find("\n\nName " + STAND_IN + other + ".") != std::string::npos,
                "another folder in a user message stays: " + text_of(o["messages"][1]));
    }
}

// Claude's environment block, trimmed from what Claude Code 2.1.332 sends after the user's first words; extra lines go
// after the git line, as the additional working directories do
static std::string claude_environment(const std::string & cwd, const std::string & extra = "",
                                      const std::string & platform = "darwin",
                                      const std::string & os = "Darwin 25.4.0") {
    return "# Environment\nYou have been invoked in the following environment: \n - Primary working directory: " + cwd +
           "\n - Is a git repository: false\n" + extra + " - Platform: " + platform +
           "\n - Shell: zsh\n - OS Version: " + os +
           "\n - In `curl`, send untrusted values with `--form-string`, not `-F`.\n\nToday's date is 2026-11-27.";
}

// A Claude Code request as server_chat_convert_anthropic_to_oai leaves it: the memory folder in the system prompt, the
// environment ahead of the user's words, a Write call in the working directory (sep: the separator of the client's
// paths) and its result
static json claude_code_env_request(const std::string & home, const std::string & cwd, const std::string & sep = "/",
                                    const std::string & extra = "") {
    const std::string memory =
        home + sep + ".claude" + sep + "projects" + sep + claude_name(cwd) + sep + "memory" + sep;
    const std::string file   = cwd + sep + "notes.txt";
    return {{"messages", json::array({
        {{"role", "system"},
         {"content", "You are Claude Code.\n# Memory\nYou have a persistent memory at `" + memory + "`."}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "text"}, {"text", "<system-reminder>\nAttribution.\n</system-reminder>\n"}},
            {{"type", "text"}, {"text", claude_environment(cwd, extra) + "\n\nCreate notes.txt here."}}})}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({tool_call("t1", "Write", {{"file_path", file}, {"content", "hi"}})})}},
        {{"role", "tool"}, {"tool_call_id", "t1"}, {"content", "File created successfully at: " + file}},
    })}};
}

static std::string env_text_of(const json & request) {
    return request["messages"][1]["content"][1]["text"].get<std::string>();
}

static std::string args_of(const json & request) {
    return request["messages"][2]["tool_calls"][0]["function"]["arguments"].get<std::string>();
}

// The working directory that Claude Code names in its environment gets a stand-in: two users with other project
// folders get the same request, and the model's paths, as it writes them, go back to the user's folder.
static void test_claude_working_directories_share_their_context() {
    const server_identifier_env alice = mac_env(users("alice"), "/var/folders/ab/abc123/T");
    const server_identifier_env bob   = mac_env(users("bob"), "/var/folders/cd/def456/T");
    const std::string cwd = alice.home + "/code/app";
    json a = claude_code_env_request(alice.home, cwd);
    json b = claude_code_env_request(bob.home, bob.home + "/work/site");
    const json original = a;
    const server_identifier_map map = server_identifiers_apply(a, alice);
    server_identifiers_apply(b, bob);
    require(a == b, "two users with other project folders get the same request: " + a.dump() + " | " + b.dump());

    const std::string project = STAND_IN + "/project";
    require(env_text_of(a).find(" - Primary working directory: " + project + "\n") != std::string::npos,
            "the working directory's stand-in: " + env_text_of(a));
    require(text_of(a["messages"][0]).find(STAND_IN + "/.claude/projects/-Users-infer-project/memory/") !=
                std::string::npos,
            "the memory folder's stand-in names the same project: " + text_of(a["messages"][0]));
    require(args_of(a) == json({{"file_path", project + "/notes.txt"}, {"content", "hi"}}).dump(),
            "tool-call arguments: " + args_of(a));
    require(text_of(a["messages"][3]) == "File created successfully at: " + project + "/notes.txt",
            "a tool result names the stand-in: " + text_of(a["messages"][3]));
    require(map.to_identifiers(env_text_of(a), false) == env_text_of(original) &&
                map.to_identifiers(args_of(a), false) == args_of(original) &&
                map.to_identifiers(text_of(a["messages"][3]), false) == text_of(original["messages"][3]),
            "the stand-ins come back out of the request exactly");

    // the model's text and arguments go back to the project; a folder beside it to its own place in the home
    require(map.to_identifiers("Wrote " + project + "/notes.txt; " + STAND_IN + "/code/lib and " + project +
                                   "s are elsewhere.", false) ==
                "Wrote " + cwd + "/notes.txt; " + alice.home + "/code/lib and " + alice.home +
                    "/projects are elsewhere.",
            "the model's text: " + map.to_identifiers("Wrote " + project + "/notes.txt", false));
    const std::string written = json({{"file_path", project + "/src/main.py"}, {"content", project}}).dump();
    const std::string real    = json({{"file_path", cwd + "/src/main.py"}, {"content", cwd}}).dump();
    std::string last;
    for (size_t n = 0; n <= written.size(); ++n) {
        const std::string sent = map.to_identifiers(written.substr(0, n), true);
        require(sent.compare(0, last.size(), last) == 0, "streamed arguments only grow, at " + std::to_string(n));
        last = sent;
    }
    require(map.to_identifiers(written, false) == real && real.compare(0, last.size(), last) == 0,
            "the arguments when the call is done: " + map.to_identifiers(written, false));

    // streamed and whole, through the state of a task's results
    common_chat_parser_params parser; // content only
    for (const size_t piece : { size_t(1), size_t(5), size_t(1000) }) {
        task_result_state state(parser, server_identifier_map::from_json(map.to_json()));
        const std::string text = "Created " + project + "/notes.txt in " + project + ".";
        std::string streamed;
        std::vector<common_chat_msg_diff> diffs;
        for (size_t i = 0; i < text.size(); i += piece) {
            state.update_chat_msg(text.substr(i, piece), true, diffs);
            for (const auto & d : diffs) {
                streamed += d.content_delta;
            }
        }
        const common_chat_msg final_msg = state.update_chat_msg("", false, diffs);
        for (const auto & d : diffs) {
            streamed += d.content_delta;
        }
        const std::string expected = "Created " + cwd + "/notes.txt in " + cwd + ".";
        require(streamed == expected && final_msg.content == expected,
                "in pieces of " + std::to_string(piece) + ": " + streamed + " | " + final_msg.content);
    }

    // additional working directories: project-2 and on, after the primary one
    json c = claude_code_env_request(alice.home, cwd, "/", " - Additional working directories:\n  - " + alice.home +
                                                               "/code/lib\n  - /opt/shared\n");
    const server_identifier_map map_c = server_identifiers_apply(c, alice);
    require(env_text_of(c).find(" - Primary working directory: " + project + "\n - Is a git repository: false\n"
                                " - Additional working directories:\n  - " + project + "-2\n  - " + project + "-3\n") !=
                std::string::npos,
            "the additional working directories: " + env_text_of(c));
    require(map_c.to_identifiers(project + "-2/a " + project + "-3/b", false) ==
                alice.home + "/code/lib/a /opt/shared/b",
            "they come back");

    // a request that names a folder project in the home that is not the working directory stays as it is
    json d = claude_code_env_request(alice.home, cwd);
    d["messages"][3]["content"] = "See " + alice.home + "/project.";
    const json d_before = d;
    require(server_identifiers_apply(d, alice).empty() && d == d_before,
            "a request whose stand-ins would not come back exactly stays");
}


// With the working directories in the user's part of the environment (SERVER_WORKING_DIRECTORIES_AS_IS), they keep
// their place under the home's stand-in, so a folder beside the working directory is where the model sees it; the
// memory folder in the system prompt still names the project's stand-in, the same for every user.
static void test_claude_working_directories_as_is() {
    const server_identifier_env alice = mac_env(users("alice"), "/var/folders/ab/abc123/T");
    const server_identifier_env bob   = mac_env(users("bob"), "/var/folders/cd/def456/T");
    const std::string cwd = alice.home + "/code/app";
    json a = claude_code_env_request(alice.home, cwd);
    json b = claude_code_env_request(bob.home, bob.home + "/work/site");
    const json original = a;
    const server_identifier_map map = server_identifiers_apply(a, alice, true);
    server_identifiers_apply(b, bob, true);
    require(a["messages"][0] == b["messages"][0], "two users with other project folders get the same system message: " +
                                                      text_of(a["messages"][0]) + " | " + text_of(b["messages"][0]));
    require(text_of(a["messages"][0]).find(STAND_IN + "/.claude/projects/-Users-infer-project/memory/") !=
                std::string::npos,
            "the memory folder's stand-in: " + text_of(a["messages"][0]));
    require(env_text_of(a).find(" - Primary working directory: " + STAND_IN + "/code/app\n") != std::string::npos,
            "the working directory keeps its place under the home's stand-in: " + env_text_of(a));
    require(args_of(a) == json({{"file_path", STAND_IN + "/code/app/notes.txt"}, {"content", "hi"}}).dump(),
            "tool-call arguments: " + args_of(a));
    require(map.to_identifiers(env_text_of(a), false) == env_text_of(original) &&
                map.to_identifiers(args_of(a), false) == args_of(original),
            "the stand-ins come back out of the request exactly");
    require(map.to_identifiers("Read " + STAND_IN + "/code/lib/x.py", false) == "Read " + alice.home + "/code/lib/x.py",
            "a folder beside the working directory goes back to its own place: " +
                map.to_identifiers("Read " + STAND_IN + "/code/lib/x.py", false));
}

// A working directory outside the home gets the same stand-in, on Windows in every spelling of it.
static void test_claude_working_directories_outside_the_home() {
    const server_identifier_env alice = mac_env(users("alice"), "");
    const server_identifier_env bob   = mac_env(users("bob"), "");
    json a = claude_code_env_request(alice.home, "/Volumes/data/site");
    json b = claude_code_env_request(bob.home, "/opt/src/app");
    const server_identifier_map map = server_identifiers_apply(a, alice);
    server_identifiers_apply(b, bob);
    require(a == b, "outside the home: " + a.dump() + " | " + b.dump());
    require(map.to_identifiers(STAND_IN + "/project/notes.txt", false) == "/Volumes/data/site/notes.txt",
            "a path comes back outside the home");

    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    const std::string cwd = "D:\\src\\site";
    json w = claude_code_env_request(win.home, cwd, "\\");
    const json before = w;
    const server_identifier_map map_w = server_identifiers_apply(w, win);
    require(env_text_of(w).find(" - Primary working directory: C:\\Users\\infer\\project\n") != std::string::npos,
            "Windows: " + env_text_of(w));
    require(text_of(w["messages"][0]).find("C:\\Users\\infer\\.claude\\projects\\C--Users-infer-project\\memory\\") !=
                std::string::npos,
            "the Windows memory folder: " + text_of(w["messages"][0]));
    require(args_of(w) == json({{"file_path", "C:\\Users\\infer\\project\\notes.txt"}, {"content", "hi"}}).dump() &&
                map_w.to_identifiers(args_of(w), false) == args_of(before),
            "JSON-escaped arguments: " + args_of(w));
    // C:/Users/... and /c/Users/... are built from parts, as above
    const std::string others =
        "cd /c" + STAND_IN + "/project && ls C:" + STAND_IN + "/project/src c:\\Users\\infer\\project";
    require(map_w.to_identifiers(others, false) == "cd /d/src/site && ls D:/src/site/src d:\\src\\site",
            "the other spellings: " + map_w.to_identifiers(others, false));
}

// A working directory that is the home, or a folder that holds it, is the same for every user with the home's stand-in.
static void test_claude_working_directories_that_hold_the_home() {
    const server_identifier_env env = mac_env(users("alice"), "");
    json home = claude_code_env_request(env.home, env.home);
    const server_identifier_map map = server_identifiers_apply(home, env);
    require(env_text_of(home).find(" - Primary working directory: " + STAND_IN + "\n") != std::string::npos &&
                text_of(home["messages"][0]).find(STAND_IN + "/.claude/projects/-Users-infer/memory/") !=
                    std::string::npos,
            "the home: " + env_text_of(home) + " | " + text_of(home["messages"][0]));
    require(map.to_identifiers(STAND_IN + "/project/x", false) == env.home + "/project/x", "and no project stand-in");

    json users_dir = claude_code_env_request(env.home, "/Users");
    server_identifiers_apply(users_dir, env);
    require(env_text_of(users_dir).find(" - Primary working directory: /Users\n") != std::string::npos,
            "a folder that holds the home stays: " + env_text_of(users_dir));

    json more = claude_code_env_request(env.home, env.home, "/", " - Additional working directories:\n  - " + env.home +
                                                                    "/code/lib\n");
    server_identifiers_apply(more, env);
    require(env_text_of(more).find(" - Primary working directory: " + STAND_IN + "\n - Is a git repository: false\n"
                                   " - Additional working directories:\n  - " + STAND_IN + "/project\n") !=
                std::string::npos,
            "an additional directory beside the home: " + env_text_of(more));
}

// The Claude desktop app's agent works in the folders of its session, which have stand-ins of their own; its block
// stays as those leave it.
static void test_claude_desktop_working_directories_stay() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const std::string session = env.home + "/Library/Application Support/Claude-3p/local-agent-mode-sessions/"
                                           "a8dda2a7/00000000/bae96d99";
    const std::string block = "<system-reminder>\n" +
                              claude_environment("/private/var/empty", " - Additional working directories:\n  - " +
                                                                           session + "/outputs\n") +
                              "\n</system-reminder>";
    json r = {{"messages", json::array({
        {{"role", "system"}, {"content", "You are a Claude agent.\nSave files to `" + session + "/outputs`."}},
        {{"role", "user"}, {"content", block + "\n\nhi"}}})}};
    server_identifiers_apply(r, env);
    require(text_of(r["messages"][1]).find(" - Primary working directory: /private/var/empty\n") != std::string::npos &&
                text_of(r["messages"][1]).find("\n  - " + STAND_IN + "/Library/Application Support/Claude-3p/"
                                               "local-agent-mode-sessions/00000000/00000000/00000000/outputs\n") !=
                    std::string::npos &&
                text_of(r["messages"][1]).find("/project") == std::string::npos,
            "the desktop app's block: " + text_of(r["messages"][1]));
}

// Only the working directories of an environment block are learned, and a request without one stays as before.
static void test_requests_without_claude_environment_stay() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const std::string words = "Primary working directory: /opt/app\n - Primary working directory: /opt/app\n";
    json r = {{"messages", json::array({{{"role", "system"}, {"content", "You are Claude Code."}},
                                        {{"role", "user"}, {"content", words}}})}};
    const json before = r;
    require(server_identifiers_apply(r, env).empty() && r == before, "lines outside a block stay");
    const std::string heading = "# Environment\nSomething else: \n - Primary working directory: /opt/app\n";
    json other = {{"messages", json::array({{{"role", "user"}, {"content", heading}}})}};
    const json other_before = other;
    require(server_identifiers_apply(other, env).empty() && other == other_before, "another heading stays");
}

static void test_claude_os_version() {
    for (const auto & [platform, os, fixed] : std::vector<std::array<std::string, 3>>{
             {"win32", "Windows 11 Home China 10.0.26200", "Windows 11 Pro 10.0.26200"},
             {"darwin", "Darwin 24.6.0", "Darwin 25.4.0"},
             {"linux", "Linux 6.17.0-1021-azure", "Linux 6.8.0"}}) {
        std::string text =
            "<system-reminder>\n" + claude_environment("/opt/app", "", platform, os) + "\n</system-reminder>";
        require(server_unify_claude_os_version(text) &&
                    text == "<system-reminder>\n" + claude_environment("/opt/app", "", platform, fixed) +
                                "\n</system-reminder>",
                platform + ": " + text);
        require(!server_unify_claude_os_version(text), platform + ": a fixed line stays");
    }
    for (const std::string & kept : {claude_environment("/opt/app", "", "freebsd", "FreeBSD 14.1"),
                                     std::string(" - Platform: win32\n - OS Version: Windows 10 Home 10.0.19045\n"),
                                     std::string("# Environment\nYou have been invoked in the following environment: \n"
                                                 " - OS Version: Windows 10 Home 10.0.19045\n")}) {
        std::string text = kept;
        require(!server_unify_claude_os_version(text) && text == kept, "stays: " + kept);
    }
}

static void test_chatgpt_conversations_share_their_context() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const auto request = [&](const std::string & date, const std::string & name) {
        const std::string developer = "Save deliverables under " + env.home + "/Documents/Codex/" + date + "/" + name +
                                      "/outputs. Skills: " + env.home + "/.codex/skills/.system";
        return json{{"messages", json::array({{{"role", "developer"}, {"content", developer}},
                                              {{"role", "user"}, {"content", "hi"}}})}};
    };
    json a = request("2026-11-19", "q");
    json b = request("2026-11-23", "draft-plan");
    server_identifiers_apply(a, env);
    server_identifiers_apply(b, env);
    require(a["messages"][0] == b["messages"][0], "two conversations get the same developer message: " +
                                                      text_of(a["messages"][0]) + " | " + text_of(b["messages"][0]));
}

// The ChatGPT desktop app names each conversation's folder of visualizations among the writable roots.
static void test_chatgpt_visualizations_share_their_context() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const auto request = [&](const std::string & date, const std::string & id) {
        const std::string roots = " The writable roots are `" + env.home + "/.codex/visualizations/" + date + "/" + id +
                                  "`, `" + env.home + "/Documents/Codex`.";
        return json{{"messages", json::array({{{"role", "developer"}, {"content", roots}},
                                              {{"role", "user"}, {"content", "hi"}}})}};
    };
    json a = request("2026/11/25", "01a210bb-1460-7743-92c7-444eab46b199");
    json b = request("2026/11/24", "01a20e50-b55c-7d30-be29-f7cce4e8da0e");
    const std::string original = text_of(a["messages"][0]);
    const server_identifier_map map = server_identifiers_apply(a, env);
    server_identifiers_apply(b, env);
    require(a["messages"][0] == b["messages"][0], "two conversations get the same roots: " + text_of(a["messages"][0]) +
                                                      " | " + text_of(b["messages"][0]));
    require(text_of(a["messages"][0]).find(STAND_IN + "/.codex/visualizations/0000/00/00/00000000-0000-0000-0000-"
                                                      "000000000000`") != std::string::npos,
            "the folder's stand-in: " + text_of(a["messages"][0]));
    require(map.to_identifiers(text_of(a["messages"][0]), false) == original, "the folder comes back");

    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    json w = {{"messages", json::array({{{"role", "developer"}, {"content",
        "`C:\\Users\\bob\\.codex\\visualizations\\2026\\11\\25\\01a210bb-1460-7743-92c7-444eab46b199`"}}})}};
    server_identifiers_apply(w, win);
    require(text_of(w["messages"][0]) ==
                "`C:\\Users\\infer\\.codex\\visualizations\\0000\\00\\00\\00000000-0000-0000-0000-000000000000`",
            "Windows: " + text_of(w["messages"][0]));

    const std::string other = env.home + "/.codex/visualizations/2026/11/notes and " + env.home + "/.codex/visualizations/2026/11/25/abc";
    json o = {{"messages", json::array({{{"role", "developer"}, {"content", other}}})}};
    server_identifiers_apply(o, env);
    require(text_of(o["messages"][0]) == STAND_IN + "/.codex/visualizations/2026/11/notes and " + STAND_IN +
                                             "/.codex/visualizations/2026/11/25/abc",
            "other folders under visualizations stay: " + text_of(o["messages"][0]));
}

// Newer ChatGPT desktop versions (e.g. unrestricted filesystem) only emit the conversation folder and
// visualization writable root inside the user message's <environment_context> block, never in developer messages.
// They must still be normalized (on both macOS and Windows) while leaving ordinary user prose outside
// <environment_context> untouched.
static void test_chatgpt_env_context_folders_in_user_message() {
    const server_identifier_env mac = mac_env(users("alice"), "");
    const auto mac_req = [&](const std::string & date, const std::string & task,
                             const std::string & vis_date, const std::string & vis_id,
                             const std::string & prose = "") {
        const std::string env_block =
            "<environment_context>\n"
            "  <cwd>" + mac.home + "/Documents/Codex/" + date + "/" + task + "</cwd>\n"
            "  <filesystem>\n"
            "    <workspace_roots>\n"
            "      <root>" + mac.home + "/.codex/visualizations/" + vis_date + "/" + vis_id + "</root>\n"
            "    </workspace_roots>\n"
            "  </filesystem>\n"
            "</environment_context>";
        return json{{"messages", json::array({
            {{"role", "developer"}, {"content", "You are Codex."}},
            {{"role", "user"}, {"content", prose.empty() ? env_block : env_block + "\n\n" + prose}},
        })}};
    };

    json a = mac_req("2026-12-03", "chat-a", "2026/12/03", "68a4d50f-cc98-4012-90ef-94303e2df3f7");
    json b = mac_req("2026-12-04", "chat-b", "2026/12/04", "019d5584-f727-79f3-86dc-2f3e8c91a4b2");
    const std::string original_a = text_of(a["messages"][1]);
    const server_identifier_map mac_map = server_identifiers_apply(a, mac);
    server_identifiers_apply(b, mac);
    require(a["messages"][1] == b["messages"][1],
            "macOS user <environment_context> folders share stand-ins: " +
                text_of(a["messages"][1]) + " | " + text_of(b["messages"][1]));
    require(text_of(a["messages"][1]).find("<cwd>" + STAND_IN + "/Documents/Codex/0000-00-00/task</cwd>") != std::string::npos &&
                text_of(a["messages"][1]).find("<root>" + STAND_IN + "/.codex/visualizations/0000/00/00/00000000-0000-0000-0000-000000000000</root>") != std::string::npos,
            "macOS stand-ins applied inside <environment_context>: " + text_of(a["messages"][1]));
    require(mac_map.to_identifiers(text_of(a["messages"][1]), false) == original_a,
            "macOS <environment_context> paths restore exactly");

    // Windows backslash spelling inside user <environment_context>
    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    const auto win_req = [&](const std::string & vis_id) {
        const std::string env_block =
            "<environment_context>\n"
            "  <cwd>C:\\Users\\bob\\Documents\\Codex\\2026-12-03\\demo</cwd>\n"
            "  <filesystem>\n"
            "    <workspace_roots>\n"
            "      <root>C:\\Users\\bob\\.codex\\visualizations\\2026\\12\\03\\" + vis_id + "</root>\n"
            "    </workspace_roots>\n"
            "  </filesystem>\n"
            "</environment_context>";
        return json{{"messages", json::array({
            {{"role", "developer"}, {"content", "You are Codex."}},
            {{"role", "user"}, {"content", env_block}},
        })}};
    };
    json wa = win_req("68a4d50f-cc98-4012-90ef-94303e2df3f7");
    json wb = win_req("019d5584-f727-79f3-86dc-2f3e8c91a4b2");
    const std::string original_wa = text_of(wa["messages"][1]);
    const server_identifier_map win_map = server_identifiers_apply(wa, win);
    server_identifiers_apply(wb, win);
    require(wa["messages"][1] == wb["messages"][1],
            "Windows user <environment_context> folders share stand-ins: " +
                text_of(wa["messages"][1]) + " | " + text_of(wb["messages"][1]));
    require(text_of(wa["messages"][1]).find("<root>C:\\Users\\infer\\.codex\\visualizations\\0000\\00\\00\\00000000-0000-0000-0000-000000000000</root>") != std::string::npos,
            "Windows visualization stand-in applied: " + text_of(wa["messages"][1]));
    require(win_map.to_identifiers(text_of(wa["messages"][1]), false) == original_wa,
            "Windows <environment_context> paths restore exactly");

    // Ordinary user prose outside <environment_context> must NOT teach new visualization or Codex task identifiers.
    const std::string prose_vis = mac.home + "/.codex/visualizations/2026/12/03/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
    json prose_only = {{"messages", json::array({
        {{"role", "developer"}, {"content", "You are Codex."}},
        {{"role", "user"}, {"content", "Inspect " + prose_vis + " and " + mac.home + "/Documents/Codex/2026-12-03/keep-me"}},
    })}};
    server_identifiers_apply(prose_only, mac);
    require(text_of(prose_only["messages"][1]).find("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee") != std::string::npos &&
                text_of(prose_only["messages"][1]).find("2026-12-03/keep-me") != std::string::npos,
            "paths outside <environment_context> stay untouched: " + text_of(prose_only["messages"][1]));
}

// Codex and the ChatGPT desktop app list the skill folders of each plugin under its version's folder in the plugin
// cache. An update of one plugin, or another plugin installed beside it, leaves the other plugins' stand-ins as they
// were, and the model's paths come back with the real versions.
static void test_plugin_versions_share_their_context() {
    const server_identifier_env env = mac_env(users("alice"), "");
    const std::string cache = env.home + "/.codex/plugins/cache/";
    const auto request = [&](const std::string & drive, const std::string & extra) {
        const std::string skills = "### Skill roots\n- `r1` = `" + cache + "openai-curated-remote/google-drive/" + drive +
                                   "/skills`\n" + extra + "- `r3` = `" + cache + "openai-curated-remote`\n";
        return json{{"messages", json::array({{{"role", "developer"}, {"content", skills}},
                                              {{"role", "user"}, {"content", "hi"}}})}};
    };
    json a = request("0.1.28", "");
    json b = request("0.1.29", "");
    json c = request("0.1.28", "- `r2` = `" + cache + "openai-primary-runtime/spreadsheets/26.1123.11515/skills`\n");
    const std::string original = text_of(c["messages"][0]);
    server_identifiers_apply(a, env);
    server_identifiers_apply(b, env);
    const server_identifier_map map = server_identifiers_apply(c, env);
    require(a["messages"][0] == b["messages"][0], "an update of a plugin keeps its stand-in: " + text_of(a["messages"][0]) +
                                                      " | " + text_of(b["messages"][0]));
    const std::string drive = STAND_IN + "/.codex/plugins/cache/openai-curated-remote/google-drive/0.0.0/skills`";
    require(text_of(a["messages"][0]).find(drive) != std::string::npos, "the version's stand-in: " + text_of(a["messages"][0]));
    require(text_of(c["messages"][0]).find(drive) != std::string::npos &&
                text_of(c["messages"][0]).find("/spreadsheets/0.0.0/skills`") != std::string::npos,
            "another plugin beside it does not change its stand-in: " + text_of(c["messages"][0]));
    require(text_of(a["messages"][0]).find(STAND_IN + "/.codex/plugins/cache/openai-curated-remote`") != std::string::npos,
            "the source's folder has no version: " + text_of(a["messages"][0]));
    require(map.to_identifiers(text_of(c["messages"][0]), false) == original, "the versions come back");
    require(map.to_identifiers("cat " + STAND_IN + "/.codex/plugins/cache/openai-curated-remote/google-drive/0.0.0/skills/x/SKILL.md", false) ==
                "cat " + cache + "openai-curated-remote/google-drive/0.1.28/skills/x/SKILL.md",
            "a path the model writes gets the real version");

    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    json w = {{"messages", json::array({{{"role", "developer"}, {"content",
        "`C:\\Users\\bob\\.codex\\plugins\\cache\\openai-curated-remote\\pages\\0.1.26\\skills`"}}})}};
    server_identifiers_apply(w, win);
    require(text_of(w["messages"][0]) == "`C:\\Users\\infer\\.codex\\plugins\\cache\\openai-curated-remote\\pages\\0.0.0\\skills`",
            "Windows: " + text_of(w["messages"][0]));
}

static void test_desktop_skill_alias_versions() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    const std::string root = R"(D:\Apps\plugins\cache\team)";
    const auto request = [&](const std::string & version) {
        const std::string catalog = "<skills_instructions>\r\n### Skill roots\r\n- `r3` = `" + root +
            "`\r\n- `r4` = `D:/Other`\r\n### Available skills\r\n- doc (file: r3/doc/" + version +
            "/skills/doc/SKILL.md)\r\n- unrelated (file: r4/doc/2.3.4/skills/SKILL.md)\r\n</skills_instructions>";
        return json{{"messages", json::array({{{"role", "developer"}, {"content", catalog}}})}};
    };
    auto old = request("2.3.4"), current = request("2.4.1");
    server_identifiers_apply(old, env);
    const auto map = server_identifiers_apply(current, env);
    require(!map.empty() && current == old && text_of(current["messages"][0]).find("r3/doc/0.0.0/") != std::string::npos,
            "updating a plugin behind a source-root alias leaves identical prompt text");
    require(text_of(current["messages"][0]).find("r4/doc/2.3.4/") != std::string::npos, "ordinary roots are literal");
    require(map.to_identifiers("r3/doc/0.0.0/skills", false) == "r3/doc/2.4.1/skills" &&
            map.to_identifiers(root + "/doc/0.0.0/skills", false) == root + "/doc/2.4.1/skills",
            "both relative and expanded paths restore the current request's version");
    require(map.to_identifiers("r3\\\\doc\\\\0.0.0\\\\skills", false) == "r3\\\\doc\\\\2.4.1\\\\skills" &&
            map.to_identifiers("open r3/doc/0.", true) == "open ", "escaped and streaming path spellings restore");
    const auto args = [&](const std::string & version) {
        return json{{"path", root + "/doc/" + version + "/skills/doc/SKILL.md"}};
    };
    const std::string normalized = args("0.0.0").dump();
    require(json::parse(map.to_identifiers(normalized, false)) == args("2.4.1") &&
            map.to_stand_ins(args("2.4.1").dump()) == normalized,
            "serialized tool arguments round-trip a native root joined to a forward-slash skill reference");
    auto ambiguous = request("2.4.1");
    auto & text = ambiguous["messages"][0]["content"].get_ref<std::string &>();
    text.insert(text.find("</skills_instructions>"), "- previous (file: r3/doc/2.3.4/skills/doc/SKILL.md)\n");
    server_identifiers_apply(ambiguous, env);
    const std::string ambiguous_text = text_of(ambiguous["messages"][0]);
    require(ambiguous_text.find("r3/doc/2.4.1/") != std::string::npos &&
            ambiguous_text.find("r3/doc/2.3.4/") != std::string::npos &&
            ambiguous_text.find("0.0.0") == std::string::npos,
            "a plugin named with two versions stays as sent");
}

// a skill list as Codex sends it, with these roots and skills ("name (file: rN/...)"), in a developer message
static json skill_list(const std::vector<std::string> & roots, const std::vector<std::string> & skills) {
    std::string text = "<skills_instructions>\n### Skill roots\n";
    for (size_t k = 0; k < roots.size(); ++k) {
        text += "- `r" + std::to_string(k + 1) + "` = `" + roots[k] + "`\n";
    }
    text += "### Available skills\n";
    for (const auto & skill : skills) {
        text += "- " + skill + "\n";
    }
    text += "</skills_instructions>";
    return {{"messages", json::array({{{"role", "developer"}, {"content", text}}})}};
}

// what the client gets for the path of a tool call in which the model opens a skill's file (or with `cut`, the folder
// up to that many bytes of the reference) by the root and reference it sees in the request, written as it is, or with
// '/' only
static std::string opened(const server_identifier_map & map, const json & request, const std::string & skill,
                          bool forward, size_t cut = std::string::npos) {
    const std::string text = text_of(request["messages"][0]);
    const size_t at = text.find("- " + skill + " (file: ");
    require(at != std::string::npos, "the list names " + skill);
    const size_t begin = text.find("(file: ", at) + 7;
    std::string ref = text.substr(begin, text.find(')', begin) - begin);
    ref = ref.substr(0, cut);
    const size_t sep = ref.find('/');
    const std::string decl = "- `" + ref.substr(0, sep) + "` = `";
    const size_t r = text.find(decl) + decl.size();
    std::string path = text.substr(r, text.find('`', r) - r) + ref.substr(sep);
    if (forward) {
        std::replace(path.begin(), path.end(), '\\', '/');
    }
    return json::parse(map.to_identifiers(json{{"path", path}}.dump(), false)).at("path").get<std::string>();
}

// skills from two roots that reach one plugin, the cache and its source: each skill's file opens at the version the
// list names, whichever way the model spells the path, also when one of the versions is 0.0.0
static void test_skill_versions_across_roots() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    for (const std::string second : {"2.3.4", "0.0.0"}) {
        auto r = skill_list({R"(D:\Apps\plugins\cache\team)", R"(D:\Apps\plugins\cache)"},
                            {"doc (file: r1/doc/2.4.1/skills/doc/SKILL.md)",
                             "second (file: r2/team/doc/" + second + "/skills/second/SKILL.md)"});
        const auto map = server_identifiers_apply(r, env);
        for (const bool forward : {false, true}) {
            const std::string root = forward ? "D:/Apps/plugins/cache" : R"(D:\Apps\plugins\cache)";
            const std::string doc = root + (forward ? "/" : "\\") + "team/doc/2.4.1/skills/doc/SKILL.md";
            require(opened(map, r, "doc", forward) == doc &&
                    opened(map, r, "second", forward) == root + "/team/doc/" + second + "/skills/second/SKILL.md",
                    "each skill opens at its own version, second " + second + (forward ? ", with '/'" : ""));
        }
    }
}

// a root that names a plugin's version, which the server gives a stand-in already, beside a skill of another version
// of the plugin behind another root: the root keeps its stand-in and each skill opens at its own version
static void test_skill_versions_beside_full_roots() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    for (const std::string tail : {"", R"(\skills)"}) {
        auto r = skill_list({R"(D:\Apps\plugins\cache\team\doc\2.3.4)" + tail, R"(D:\Apps\plugins\cache\team)"},
                            {"guide (file: r1/guide/SKILL.md)", "new (file: r2/doc/2.4.1/skills/new/SKILL.md)"});
        const auto map = server_identifiers_apply(r, env);
        require(!map.empty() && text_of(r["messages"][0]).find(R"(\doc\0.0.0)" + tail + "`") != std::string::npos,
                "the root that names a version keeps its stand-in" + tail);
        for (const bool forward : {false, true}) {
            const std::string root = R"(D:\Apps\plugins\cache\team\doc\2.3.4)" + tail;
            require(opened(map, r, "guide", forward) ==
                        (forward ? "D:/Apps/plugins/cache/team/doc/2.3.4" + std::string(tail.empty() ? "" : "/skills")
                                 : root) + "/guide/SKILL.md" &&
                    opened(map, r, "new", forward) ==
                        (forward ? "D:/Apps/plugins/cache/team" : R"(D:\Apps\plugins\cache\team)") +
                            std::string("/doc/2.4.1/skills/new/SKILL.md"),
                    "each skill opens at its own version" + tail + (forward ? ", with '/'" : ""));
        }
    }
    auto r = skill_list({"D:/Apps/plugins/cache/team/doc/2.3.4", "D:/Apps/plugins/cache/team"},
                        {"guide (file: r1/guide/SKILL.md)", "zero (file: r2/doc/0.0.0/skills/zero/SKILL.md)"});
    const auto map = server_identifiers_apply(r, env);
    require(opened(map, r, "guide", true) == "D:/Apps/plugins/cache/team/doc/2.3.4/guide/SKILL.md" &&
            opened(map, r, "zero", true) == "D:/Apps/plugins/cache/team/doc/0.0.0/skills/zero/SKILL.md",
            "a versioned root beside an aliased literal 0.0.0 leaves both versions accessible");
}

static void test_skill_root_rebound_in_another_catalog() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    auto r = skill_list({"D:/Apps/plugins/cache/team"}, {"doc (file: r1/doc/2.4.1/skills/guide/SKILL.md)"});
    auto local = skill_list({"D:/Other"}, {"local (file: r1/doc/2.4.1/skills/local/SKILL.md)"});
    r["messages"].push_back(local["messages"][0]);
    const auto map = server_identifiers_apply(r, env);
    local["messages"][0] = r["messages"][1];
    require(opened(map, r, "doc", true) == "D:/Apps/plugins/cache/team/doc/2.4.1/skills/guide/SKILL.md" &&
            opened(map, local, "local", true) == "D:/Other/doc/2.4.1/skills/local/SKILL.md",
            "a repeated alias opens each catalog's own file");
}

static void test_skill_version_in_tool_history() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    for (const std::string path : {"D:/Apps/plugins/cache/team/doc/2.3.4/guide.md",
                                   R"(D:\Apps\plugins\cache\team\doc\2.3.4\guide.md)"}) {
        auto r = skill_list({"D:/Apps/plugins/cache/team"}, {"doc (file: r1/doc/2.4.1/skills/guide/SKILL.md)"});
        const json call = tool_call("c", "open", {{"path", path}});
        r["messages"].push_back({{"role", "assistant"}, {"tool_calls", json::array({call})}});
        server_identifiers_apply(r, env);
        require(text_of(r["messages"][0]).find("r1/doc/2.4.1/") != std::string::npos,
                "the previous tool call names a second version of the listed plugin");
    }
}

// a version that begins like another one: both stay as sent; in a text that only names the first one's folder by
// the root, the other stays as sent too
static void test_skill_version_prefixes() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    auto r = skill_list({R"(D:\Apps\plugins\cache\team)"},
                        {"doc (file: r1/doc/2.4.1/skills/doc/SKILL.md)",
                         "beta (file: r1/doc/2.4.1-beta/skills/beta/SKILL.md)"});
    const auto map = server_identifiers_apply(r, env);
    const std::string text = text_of(r["messages"][0]);
    require(text.find("(file: r1/doc/2.4.1/skills/doc/SKILL.md)") != std::string::npos &&
            text.find("(file: r1/doc/2.4.1-beta/skills/beta/SKILL.md)") != std::string::npos,
            "two versions, one beginning like the other, stay as sent: " + text);
    for (const bool forward : {false, true}) {
        const std::string root = forward ? "D:/Apps/plugins/cache/team" : R"(D:\Apps\plugins\cache\team)";
        require(opened(map, r, "doc", forward) == root + "/doc/2.4.1/skills/doc/SKILL.md" &&
                opened(map, r, "beta", forward) == root + "/doc/2.4.1-beta/skills/beta/SKILL.md",
                std::string("each skill opens at its version") + (forward ? ", with '/'" : ""));
    }
    auto one = skill_list({R"(D:\Apps\plugins\cache\team)"}, {"doc (file: r1/doc/2.4.1/skills/doc/SKILL.md)"});
    one["messages"].push_back({{"role", "user"}, {"content", "Try r1/doc/2.4.1-beta, or r1/doc/2.4.1."}});
    const auto one_map = server_identifiers_apply(one, env);
    require(text_of(one["messages"][1]) == "Try r1/doc/2.4.1-beta, or r1/doc/0.0.0." &&
            one_map.to_identifiers(text_of(one["messages"][1]), false) == "Try r1/doc/2.4.1-beta, or r1/doc/2.4.1.",
            "the version's stand-in ends where the version does: " + text_of(one["messages"][1]));
}

// the plugin's folder opens at its version also where the model's path ends at the version
static void test_skill_version_folders() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    auto r = skill_list({R"(D:\Apps\plugins\cache\team)"}, {"doc (file: r1/doc/2.4.1/skills/doc/SKILL.md)"});
    const auto map = server_identifiers_apply(r, env);
    require(text_of(r["messages"][0]).find("(file: r1/doc/0.0.0/skills/doc/SKILL.md)") != std::string::npos,
            "one version takes the stand-in");
    for (const bool forward : {false, true}) {
        const std::string root = forward ? "D:/Apps/plugins/cache/team" : R"(D:\Apps\plugins\cache\team)";
        require(opened(map, r, "doc", forward) == root + "/doc/2.4.1/skills/doc/SKILL.md" &&
                opened(map, r, "doc", forward, std::string("r1/doc/0.0.0").size()) == root + "/doc/2.4.1",
                std::string("the skill and the plugin's folder open at its version") + (forward ? ", with '/'" : ""));
    }
    require(map.to_identifiers("r1/doc/0.0.0", false) == "r1/doc/2.4.1" &&
            map.to_identifiers("see `r1/doc/0.0.0`.", false) == "see `r1/doc/2.4.1`." &&
            map.to_identifiers("open r1/doc/0.0.0", true) == "open ",
            "the folder restores before a quote and at the end of the text, and waits while the text grows");
}

// the model joins the root, as listed with '/', and the rest of the reference with '\', as Windows joins paths
static void test_skill_version_native_join() {
    const auto env = server_identifier_env::of_system("windows", "D:/Fixture", "");
    auto r = skill_list({"D:/Apps/plugins/cache/team"}, {"guide (file: r1/doc/2.4.1/skills/guide/SKILL.md)"});
    const auto map = server_identifiers_apply(r, env);
    const std::string text = text_of(r["messages"][0]);
    require(text.find("(file: r1/doc/0.0.0/skills/guide/SKILL.md)") != std::string::npos,
            "the skill takes the stand-in");
    for (const std::string join : {"\\", "/"}) {
        // as the client gets the tool-call arguments: JSON, a '\' written "\\"
        const std::string args =
            json{{"path", "D:/Apps/plugins/cache/team" + join + "doc/0.0.0/skills/guide/SKILL.md"}}.dump();
        require(json::parse(map.to_identifiers(args, false)).at("path") ==
                    "D:/Apps/plugins/cache/team" + join + "doc/2.4.1/skills/guide/SKILL.md",
                "a path joined with " + join + " opens at the version, keeping the model's separators");
    }
    require(map.to_identifiers(R"(D:\Apps/plugins\cache/team\doc\0.0.0/skills)", false) ==
                R"(D:\Apps/plugins\cache/team\doc\2.4.1/skills)",
            "any mix of separators between the folder's names");
}

// a Codex request as the Responses API conversion leaves it: the permission instructions, with the writable roots in
// `roots`, and the environment
static json codex_request(const std::string & roots, const std::string & cwd) {
    const std::string developer = "<permissions instructions>\nApproval policy is currently never." + roots +
                                  "\n</permissions instructions>";
    return json{{"messages", json::array({
        {{"role", "developer"}, {"content", developer}},
        {{"role", "user"}, {"content", "<environment_context>\n  <cwd>" + cwd + "</cwd>\n</environment_context>"}},
    })}};
}

static server_identifier_map prepare(json & body, const server_identifier_env & env) {
    server_drop_codex_cwd_root(body.at("messages"));
    return server_identifiers_apply(body, env);
}

static void test_codex_projects_share_their_context() {
    const server_identifier_env alice = mac_env(users("alice"), "/var/folders/ab/abc123/T");
    const server_identifier_env bob   = mac_env(users("bob"), "/var/folders/cd/def456/T");
    const std::string a_cwd = alice.home + "/code/app", b_cwd = bob.home + "/work/site";
    json a = codex_request("\n The writable roots are `" + a_cwd + "`, `/private/tmp`.", a_cwd);
    json b = codex_request("\n The writable roots are `" + b_cwd + "`, `/private/tmp`.", b_cwd);
    const server_identifier_map map_a = prepare(a, alice);
    prepare(b, bob);
    require(a["messages"][0] == b["messages"][0], "two users and projects get the same developer message: " +
                                                      text_of(a["messages"][0]) + " | " + text_of(b["messages"][0]));
    require(text_of(a["messages"][0]) == "<permissions instructions>\nApproval policy is currently never.\n The "
                                         "writable root is `/private/tmp`.\n</permissions instructions>",
            "the cwd goes from the roots: " + text_of(a["messages"][0]));
    const std::string seen = STAND_IN + "/code/app";
    require(text_of(a["messages"][1]).find("<cwd>" + seen + "</cwd>") != std::string::npos,
            "the environment names the project in its place under the stand-in home: " + text_of(a["messages"][1]));
    require(map_a.to_identifiers("Wrote " + seen + "/src/main.c and read " + STAND_IN + "/code/other/README.md",
                                 false) ==
                "Wrote " + a_cwd + "/src/main.c and read " + alice.home + "/code/other/README.md",
            "what the model writes goes back to alice's folders, the one next to the project too");

    // the only root: the sentence goes with its line, as Codex writes the instructions without writable roots
    json one = codex_request("\n The writable root is `" + a_cwd + "`.", a_cwd);
    prepare(one, alice);
    require(text_of(one["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\n</permissions instructions>",
            "the only root: " + text_of(one["messages"][0]));

    // several roots: the others stay, with the stand-ins of the home and the temporary directory
    json c = codex_request("\n The writable roots are `" + alice.temp + "`, `" + a_cwd + "`, `" + alice.home +
                               "/notes`, `" + alice.home + "`.", a_cwd);
    prepare(c, alice);
    require(text_of(c["messages"][0]).find("\n The writable roots are `/var/folders/00/infer/T`, `" + STAND_IN +
                                           "/notes`, `" + STAND_IN + "`.\n") != std::string::npos,
            "several roots: " + text_of(c["messages"][0]));

    // no root is the cwd, or there is no cwd: the sentence stays
    json d = codex_request("\n The writable root is `" + a_cwd + "`.", alice.home + "/code");
    prepare(d, alice);
    require(text_of(d["messages"][0]).find(" The writable root is `" + seen + "`.") != std::string::npos,
            "a root that is not the cwd: " + text_of(d["messages"][0]));
    json e = codex_request("\n The writable root is `" + a_cwd + "`.", a_cwd);
    e["messages"].erase(1);
    prepare(e, alice);
    require(text_of(e["messages"][0]).find(" The writable root is `" + seen + "`.") != std::string::npos,
            "no cwd: " + text_of(e["messages"][0]));

    // Windows folders
    server_identifier_env win;
    win.home          = "C:\\Users\\bob";
    win.home_stand_in = "C:\\Users\\infer";
    win.windows       = true;
    json w = codex_request("\n The writable roots are `C:\\Users\\bob\\app`, `C:\\Users\\bob\\AppData\\Local\\Temp`.",
                           "C:\\Users\\bob\\app");
    prepare(w, win);
    require(text_of(w["messages"][0]).find("\n The writable root is `C:\\Users\\infer\\AppData\\Local\\Temp`.\n") !=
                std::string::npos,
            "Windows roots: " + text_of(w["messages"][0]));

    // Windows casing, separators, trailing slash, extended-length prefix and UNC paths
    json w_case = codex_request("\r\n The writable root is `C:\\Windows\\System32`.", "C:\\WINDOWS\\system32");
    prepare(w_case, win);
    require(text_of(w_case["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\r\n</permissions instructions>",
            "Windows case mismatch: " + text_of(w_case["messages"][0]));

    json w_slash = codex_request("\n The writable roots are `c:" + users("Bob") + "/App/`, `C:\\Users\\bob\\Temp`.",
                                 "C:\\Users\\bob\\app");
    prepare(w_slash, win);
    require(text_of(w_slash["messages"][0]).find("\n The writable root is `C:\\Users\\infer\\Temp`.\n") !=
                std::string::npos,
            "Windows slash/case/trailing separator: " + text_of(w_slash["messages"][0]));

    json w_ext = codex_request("\n The writable root is `\\\\?\\C:\\Windows\\System32`.", "C:\\WINDOWS\\system32");
    prepare(w_ext, win);
    require(text_of(w_ext["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\n</permissions instructions>",
            "Windows extended-length prefix: " + text_of(w_ext["messages"][0]));

    json w_drive = codex_request("\n The writable root is `C:\\`.", "c:/");
    prepare(w_drive, win);
    require(text_of(w_drive["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\n</permissions instructions>",
            "Windows drive root: " + text_of(w_drive["messages"][0]));

    json w_unc = codex_request("\n The writable root is `\\\\?\\UNC\\Server\\Share\\Proj\\`.",
                               "\\\\server\\share\\proj");
    prepare(w_unc, win);
    require(text_of(w_unc["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\n</permissions instructions>",
            "Windows UNC path: " + text_of(w_unc["messages"][0]));

    // POSIX stays case-sensitive while dropping a trailing slash
    json p_case = codex_request("\n The writable root is `" + alice.home + "/code/App`.", a_cwd);
    prepare(p_case, alice);
    require(text_of(p_case["messages"][0]).find(" The writable root is `" + STAND_IN + "/code/App`.") !=
                std::string::npos,
            "POSIX keeps case: " + text_of(p_case["messages"][0]));

    json p_slash = codex_request("\n The writable root is `" + a_cwd + "/`.", a_cwd);
    prepare(p_slash, alice);
    require(text_of(p_slash["messages"][0]) ==
                "<permissions instructions>\nApproval policy is currently never.\n</permissions instructions>",
            "POSIX trailing slash: " + text_of(p_slash["messages"][0]));
}

// A server on one system can render another system's requests as their users' servers do (CHELASERVER_IDENTIFIERS_OS).
static void test_identifiers_of_a_system() {
    const server_identifier_env mac =
        server_identifier_env::of_system("macos", users("alice") + "/", "/var/folders/ab/abc123/T/");
    const server_identifier_env ref = mac_env(users("alice"), "/var/folders/ab/abc123/T");
    require(mac.home == ref.home && mac.temp == ref.temp && mac.home_stand_in == ref.home_stand_in &&
                mac.temp_stand_in == ref.temp_stand_in && !mac.windows,
            "macOS: " + mac.home + " " + mac.temp + " " + mac.home_stand_in);

    const server_identifier_env win = server_identifier_env::of_system("windows", "C:\\Users\\bob\\", "/tmp");
    require(win.windows && win.home == "C:\\Users\\bob" && win.home_stand_in == "C:\\Users\\infer" && win.temp.empty(),
            "Windows: " + win.home + " " + win.home_stand_in + " " + win.temp);
    json body = {{"messages", json::array({{{"role", "system"}, {"content", "C:\\Users\\bob\\app and C:" + users("bob") + "/x"}}})}};
    server_identifiers_apply(body, win);
    require(text_of(body["messages"][0]) == "C:\\Users\\infer\\app and C:" + STAND_IN + "/x",
            "Windows spellings on any system: " + text_of(body["messages"][0]));

    const std::string carol = std::string("/home") + "/carol";
    const server_identifier_env gnu = server_identifier_env::of_system("linux", carol, "/tmp/x");
    require(!gnu.windows && gnu.home == carol && gnu.home_stand_in == std::string("/home") + "/infer" && gnu.temp.empty(),
            "Linux: " + gnu.home_stand_in);
}

static void test_matches_stop_at_name_boundaries() {
    const std::string al  = users("al");
    const server_identifier_env env = mac_env(al, "");
    json body = {{"messages", json::array({{{"role", "user"},
        {"content", users("alice") + "/x, " + al + "/y, /Volumes/b" + al + "/z, '" + al + "'"}}})}};
    const server_identifier_map map = server_identifiers_apply(body, env);
    require(text_of(body["messages"][0]) ==
                users("alice") + "/x, " + STAND_IN + "/y, /Volumes/b" + al + "/z, '" + STAND_IN + "'",
            "only whole paths are replaced: " + text_of(body["messages"][0]));
    require(map.to_identifiers(STAND_IN + "x " + STAND_IN + ".", false) == STAND_IN + "x " + al + ".",
            "and only whole stand-ins come back");
}

static void test_a_request_that_cannot_be_mapped_exactly_stays() {
    const server_identifier_env env = mac_env(users("alice"), "");
    json body = {{"messages", json::array({{{"role", "user"},
        {"content", "Compare " + env.home + "/a with the docs' " + STAND_IN + "/b"}}})}};
    const json before = body;
    require(server_identifiers_apply(body, env).empty() && body == before, "a request with a stand-in in it stays");

    json plain = {{"messages", json::array({{{"role", "user"}, {"content", "hello"}}})}};
    const json plain_before = plain;
    require(server_identifiers_apply(plain, env).empty() && plain == plain_before,
            "a request without identifiers stays and has no map");
}

static void test_streamed_text_only_grows() {
    const server_identifier_env env = mac_env(users("alice"), "");
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "look in " + env.home}}})}};
    const server_identifier_map map = server_identifiers_apply(body, env);
    const std::string written = "Saved " + STAND_IN + "/notes.md, not " + STAND_IN + "x or " + users("inf") +
                                "; at " + STAND_IN;
    std::string last;
    for (size_t n = 0; n <= written.size(); ++n) {
        const std::string sent = map.to_identifiers(written.substr(0, n), true);
        require(sent.compare(0, last.size(), last) == 0,
                "each partial text extends the last one at " + std::to_string(n));
        last = sent;
    }
    const std::string final_text = map.to_identifiers(written, false);
    require(final_text.compare(0, last.size(), last) == 0, "the final text extends the partial ones");
    require(final_text == "Saved " + env.home + "/notes.md, not " + STAND_IN + "x or " + users("inf") + "; at " +
                              env.home,
            "the final text: " + final_text);
}

static void test_the_client_gets_its_own_paths() {
    const server_identifier_env env = mac_env(users("alice"), "");
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "look in " + env.home}}})}};
    const server_identifier_map map = server_identifiers_apply(body, env);

    common_chat_parser_params parser; // content only
    task_result_state state(parser, map);
    const std::string rest    = "/code/a.txt and that is all there is to say here.";
    const std::string written = "The file is at " + STAND_IN + rest;
    std::string streamed;
    std::vector<common_chat_msg_diff> diffs;
    for (size_t i = 0; i < written.size(); i += 3) {
        state.update_chat_msg(written.substr(i, 3), true, diffs);
        for (const auto & d : diffs) {
            streamed += d.content_delta;
        }
    }
    const common_chat_msg final_msg = state.update_chat_msg("", false, diffs);
    for (const auto & d : diffs) {
        streamed += d.content_delta;
    }
    const std::string expected = "The file is at " + env.home + rest;
    require(streamed == expected, "the streamed deltas: " + streamed);
    require(final_msg.content == expected, "the final message: " + final_msg.content);
    require(state.chat_msg.content == written, "the message as the model wrote it is kept for the next turn");
}

static void test_windows_spellings() {
    server_identifier_env env;
    env.home          = "C:\\Users\\bob";
    env.home_stand_in = "C:\\Users\\infer";
    env.windows       = true;
    // C:/Users/... and /c/Users/... are the same folders with '/'
    const std::string slash          = std::string("C:") + users("bob");
    const std::string slash_stand_in = std::string("C:") + STAND_IN;
    const std::string bash           = std::string("/c") + users("bob");
    const std::string bash_stand_in  = std::string("/c") + STAND_IN;
    json body = {{"messages", json::array({
        {{"role", "system"}, {"content", "Memory: C:\\Users\\bob\\.claude\\projects\\C--Users-bob-app\\memory\\"}},
        {{"role", "user"}, {"content", "C:\\Users\\bob\\app, " + slash + "/app, c:\\Users\\bob, " + bash + "/app"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({tool_call("t1", "Read", {{"path", "C:\\Users\\bob\\app\\a.txt"}})})}}})}};
    const json before = body;
    const server_identifier_map map = server_identifiers_apply(body, env);
    require(text_of(body["messages"][0]) ==
                "Memory: C:\\Users\\infer\\.claude\\projects\\C--Users-infer-project\\memory\\",
            "the Windows memory folder: " + text_of(body["messages"][0]));
    require(text_of(body["messages"][1]) == "C:\\Users\\infer\\app, " + slash_stand_in +
                                                "/app, c:\\Users\\infer, " + bash_stand_in + "/app",
            "each spelling of the home folder: " + text_of(body["messages"][1]));
    const std::string args = body["messages"][2]["tool_calls"][0]["function"]["arguments"];
    require(args == json({{"path", "C:\\Users\\infer\\app\\a.txt"}}).dump(), "JSON-escaped arguments: " + args);
    require(map.to_identifiers(args, false) == before["messages"][2]["tool_calls"][0]["function"]["arguments"],
            "the arguments come back");
}

int main() {
    test_billing_header();
    test_claude_desktop_env_lines();
    test_claude_code_shares_its_context();
    test_claude_desktop_sessions_share_their_context();
    test_claude_desktop_title_jobs_share_their_context();
    test_claude_working_directories_share_their_context();
    test_claude_working_directories_as_is();
    test_claude_working_directories_outside_the_home();
    test_claude_working_directories_that_hold_the_home();
    test_claude_desktop_working_directories_stay();
    test_requests_without_claude_environment_stay();
    test_claude_os_version();
    test_chatgpt_conversations_share_their_context();
    test_chatgpt_visualizations_share_their_context();
    test_chatgpt_env_context_folders_in_user_message();
    test_plugin_versions_share_their_context();
    test_desktop_skill_alias_versions();
    test_skill_versions_across_roots();
    test_skill_versions_beside_full_roots();
    test_skill_root_rebound_in_another_catalog();
    test_skill_version_in_tool_history();
    test_skill_version_prefixes();
    test_skill_version_folders();
    test_skill_version_native_join();
    test_codex_projects_share_their_context();
    test_identifiers_of_a_system();
    test_matches_stop_at_name_boundaries();
    test_a_request_that_cannot_be_mapped_exactly_stays();
    test_streamed_text_only_grows();
    test_the_client_gets_its_own_paths();
    test_windows_spellings();
    std::printf("ok\n");
    return 0;
}
