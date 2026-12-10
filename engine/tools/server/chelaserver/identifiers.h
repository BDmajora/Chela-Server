// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <string>
#include <utility>
#include <vector>

// Identifiers of the user, the machine and the session in the context a coding agent starts every conversation with,
// and the fixed stand-ins the model sees in their place.
//
// A prompt is cached as a prefix: the state of an app's leading context (its system prompt and tools, 10k-50k tokens)
// is shared only up to the first byte that differs. Claude Code writes its memory directory into that context (the home
// directory and the project), the Claude desktop app the folders of the session, Codex and the ChatGPT desktop app the
// skill folders under the home directory, and the ChatGPT desktop app the conversation's folder and the folder of its
// visualizations, both dated; Codex and the ChatGPT desktop app name the folder of each version of a plugin they list
// skills of, in the path or behind the skill root the path starts with; the Claude desktop app names the folder of the
// job that titles a session as its working directory; the environment Claude Code sends after the user's first words,
// which the server puts ahead of them, opens with the working directory. A new project, session, user or plugin update
// would process all of the context after them again.
// The server gives the model stand-ins for these identifiers wherever they occur in a request, and puts the request's
// identifiers back in place of the stand-ins in what the model writes. The model only copies such strings into paths,
// so it does the same work, and the client sees its own paths. The user name in the stand-ins is infer: with chelaserver,
// three tokens to Qwen3.6, Qwen3.6-35B-A3B left out the .claude after it in 3 of 4 copies of Claude Code's memory
// folder, with infer in none of 6.
//
// The identifiers are the home directory, the user's temporary directory, and the folders the apps name in their system
// and developer messages (see identifiers.cpp), and in any message the title job's folder and the working directories
// of Claude's environment: the apps send them in system messages that the server renders as the user's. A working
// directory's stand-in is the folder project in the stand-in home (C:\Users\infer\project on Windows), wherever the
// directory is: a folder beside it keeps its place under the stand-in home, so the model sees it elsewhere. A match
// must start and end at a name boundary. A request whose text the stand-ins cannot be taken back out of exactly (one
// that has a stand-in in it already, or names a folder project in the home that is not the working directory) is left
// as it is.
// A plugin's version that the model sees as 0.0.0 where the request names the plugin's folder: from plugins/cache
// on, or behind a root of a skill list (see identifiers.cpp). The names of a folder match joined by '/', '\' or "\\"
// (inside JSON text), in any mix, as the model may join a root and what follows it; only the version changes.
struct server_plugin_version {
    std::vector<std::vector<std::string>> folders;  // the names of each spelling of the folder, e.g. plugins, cache,
                                                    // <source>, <plugin>, or r1, <plugin>
    std::string                           version;
};

struct server_identifier_map {
    // (identifier, stand-in), every spelling; empty with no versions: the request is left as it is
    std::vector<std::pair<std::string, std::string>> pairs;
    std::vector<server_plugin_version>               versions;

    bool empty() const { return pairs.empty() && versions.empty(); }

    // the text with stand-ins in place of the identifiers
    std::string to_stand_ins(const std::string & text) const;

    // the text with the identifiers in place of the stand-ins. With partial, the text is still growing: the tail that
    // may yet turn out to be a stand-in is left out, so that each result is a prefix of the next one.
    std::string to_identifiers(const std::string & text, bool partial) const;

    nlohmann::ordered_json to_json() const;
    static server_identifier_map from_json(const nlohmann::ordered_json & value);

    // The pairs in the order a text is matched against them (the longest first), for each direction, and the
    // plugins' folders by their first name (versions[k].folders[j] as (k, j)), with the bytes a match of each can
    // start with. order_pairs makes them once for the pairs and versions there are; ordered gives them, or makes them
    // into scratch if those have changed since.
    struct order {
        std::vector<size_t>   pairs;
        std::array<bool, 256> first {};
        std::vector<std::pair<std::string, std::vector<std::pair<size_t, size_t>>>> folders;
        std::array<bool, 256> folder_first {};
    };
    void          order_pairs();
    const order & ordered(bool reverse, order & scratch) const;

  private:
    order  orders[2];
    size_t ordered_pairs    = (size_t) -1;
    size_t ordered_versions = (size_t) -1;
};

// The identifiers of the machine the server runs on, and the stand-ins for them.
struct server_identifier_env {
    std::string home;             // the user's home directory, e.g. C:\Users\name
    std::string temp;             // the user's temporary directory if it is outside the home directory (macOS)
    std::string home_stand_in;    // a home directory of a user named infer: C:\Users\infer on Windows
    std::string temp_stand_in;    // /var/folders/00/infer/T
    bool        windows = false;  // paths are spelled with '\' as well as '/'

    // Those of a user of a system ("macos", "windows" or "linux") with this home directory and, on macOS, this
    // temporary directory, with the stand-ins of that system's servers.
    static server_identifier_env of_system(const std::string & os, std::string home, std::string temp);

    // This machine's. With CHELASERVER_IDENTIFIERS_OS set to macos, windows or linux, those of that system instead, for
    // the home directory in HOME (USERPROFILE for windows) and the temporary directory in TMPDIR (macos): a server on
    // one system then renders another system's requests as their users' servers do, to make prefix caches for them.
    static const server_identifier_env & current();
};

// Puts stand-ins in place of the identifiers in the messages and tools of a chat request (OpenAI chat completions
// form), and returns the map that takes them back; empty when the request has none or cannot be mapped exactly.
// With working_directories_as_is, the working directories of Claude's environment get no stand-in of their own: they
// keep their place under the home's (SERVER_WORKING_DIRECTORIES_AS_IS); the folder of Claude Code's memory for the
// project still gets the stand-in of a project folder.
server_identifier_map server_identifiers_apply(nlohmann::ordered_json & body, const server_identifier_env & env,
                                               bool working_directories_as_is = false);

// Codex names the project's folder in that context as well, as a writable root in its permission instructions
// (" The writable roots are `<cwd>`, `/private/tmp`."), after it says that the sandbox permits "editing files in `cwd`
// and `writable_roots`". The environment Codex sends in a user message, after the tools, names the folder:
// <cwd>...</cwd>. The root that is the cwd goes from the sentence, which reads as Codex writes it for the roots left,
// and the model learns which folder the cwd is from the environment. The project keeps its place among the other
// folders, which a stand-in for it would not: a folder next to the project, say, would seem to be somewhere else.
void server_drop_codex_cwd_root(nlohmann::ordered_json & messages);

// Claude Code, and the Claude desktop app's agent, start their system prompt with a line such as
// "x-anthropic-billing-header: cc_version=2.1.328.ce7; cc_entrypoint=sdk-cli;" (older versions add "cch=a5145;").
// Its values follow the conversation's first message or change with each request, so a prompt that keeps the line
// shares no cached state past it. The line is for Anthropic's billing, not for the model: it is removed from the
// system messages, as vLLM does. Text after it in the same message stays.
void server_strip_anthropic_billing_header(nlohmann::ordered_json & messages);

// The same for one text; returns whether the line was there.
bool server_strip_anthropic_billing_header(std::string & text);

// The Claude desktop app's agent (2.1.330 on macOS) closes its system prompt's instructions with an environment block,
// before the skills it lists:
//   <env>
//   Today's date: stated by the system in the conversation, ... (for the weekday or time of day, use bash)
//   Timezone: Asia/Shanghai
//   Model: claude-sonnet-5
//   User name: <the account's name on the computer>
//   User selected a folder: no
//   </env>
// The time zone and the account name differ from one user to the next, so a prompt that keeps them shares no cached
// state past them. Both lines go from the block: the prompt sends the model to bash for the weekday or the time of day,
// and the account name is the one the model sees as infer in every path (above). The other lines stay.
void server_strip_claude_env_user_lines(nlohmann::ordered_json & messages);

// The same for one text; returns whether a line went.
bool server_strip_claude_env_user_lines(std::string & text);

// Claude Code and the Claude desktop app name the system in the environment they send after the user's first words
// (server_chat_convert_anthropic_to_oai):
//   # Environment
//   You have been invoked in the following environment:
//    - Primary working directory: C:\Users\name\app
//    - Is a git repository: false
//    - Platform: win32
//    - Shell: bash
//    - OS Version: Windows 11 Home China 10.0.26200
// The OS Version line differs with the edition, the language and each update of the system, so users of one system
// share no cached state past it. It becomes a fixed text of the system that the Platform line names: Windows 11 Pro
// 10.0.26200 (win32), Darwin 25.4.0 (darwin), Linux 6.8.0 (linux); another platform's line stays. The model learns the
// system from the Platform and Shell lines, which stay, and asks the shell for the exact version. Returns whether the
// line changed. (The working directories get stand-ins: server_identifiers_apply.)
bool server_unify_claude_os_version(std::string & text);
