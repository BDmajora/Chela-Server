#include "server-chat.h"
#include "server-common.h"
#include "chelaserver/app-versions.h"
#include "chelaserver/code-mode.h"
#include "chelaserver/identifiers.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>

// The text of a Responses tool output: a string as is, or the text parts of an array joined by newlines.
static std::string responses_output_text(const json & output) {
    if (output.is_string()) {
        return output.get<std::string>();
    }
    std::string text;
    for (const json & part : output) {
        const std::string type = json_value(part, "type", std::string());
        if (!text.empty()) {
            text += "\n";
        }
        text += type == "input_text" || type == "output_text" ? json_value(part, "text", std::string())
                                                              : "[Unsupported " + type + "]";
    }
    return text;
}

// The texts of the parts of a system or developer message that holds only text; empty parts are left out.
static std::optional<std::vector<std::string>> responses_system_parts(const json & message) {
    const std::string role = json_value(message, "role", std::string());
    if (role != "system" && role != "developer") {
        return std::nullopt;
    }
    const json content = json_value(message, "content", json());
    if (content.is_string()) {
        const std::string text = content.get<std::string>();
        return text.empty() ? std::vector<std::string>() : std::vector<std::string>{ text };
    }
    if (!content.is_array()) {
        return std::nullopt;
    }
    std::vector<std::string> parts;
    for (const json & part : content) {
        if (json_value(part, "type", std::string()) != "text") {
            return std::nullopt;
        }
        std::string part_text = json_value(part, "text", std::string());
        if (!part_text.empty()) {
            parts.push_back(std::move(part_text));
        }
    }
    return parts;
}

static std::string join_texts(const std::vector<std::string> & texts) {
    std::string joined;
    for (const auto & text : texts) {
        joined += (joined.empty() ? "" : "\n\n") + text;
    }
    return joined;
}

// Whether a part of Codex's leading developer messages depends on the user, the computer or the session rather than
// on the app: its display mode and the folders it may write (app-context), the skills and plugins installed and the
// account's (skills_instructions), the sandbox and approval settings and the commands approved
// (permissions instructions), the mode the user chose (collaboration_mode), the tools the account defers (tools), and
// the plugins not yet installed on the account (recommended_plugins).
// The app's instructions before the first of them are the same for every user of an app version.
static bool responses_user_context(const std::string & text) {
    static const char * const tags[] = { "<app-context>", "<skills_instructions>", "<permissions instructions>",
                                         "<collaboration_mode>", "<tools>", "<recommended_plugins>" };
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return false;
    }
    for (const char * tag : tags) {
        if (text.compare(start, std::char_traits<char>::length(tag), tag) == 0) {
            return true;
        }
    }
    return false;
}

// Codex's sub-agent tool lists the OpenAI models a sub-agent may run on, with their reasoning efforts and service
// tiers. With this server the sub-agent runs on the same model whatever it names, and the list changes with the
// models Codex knows of (Codex 0.160 listed gpt-6.1-sol first, 0.172 gpt-6.2-sol), changing the tools every user of
// the app shares. It is replaced by a sentence that says so; the rest of the description stays.
static std::string responses_tool_without_model_list(const std::string & description) {
    static const std::string header = "Available model overrides (optional; inherited parent model is preferred):\n";
    const size_t begin = description.find(header);
    if (begin == std::string::npos) {
        return description;
    }
    // the list: one line "- `<model>`: ..." for each model
    size_t end = begin + header.size();
    while (description.compare(end, 3, "- `") == 0) {
        const size_t line_end = description.find('\n', end);
        end = line_end == std::string::npos ? description.size() : line_end + 1;
    }
    if (end == begin + header.size()) {
        return description;
    }
    std::string out = description.substr(0, begin);
    out += "Model overrides: none; the new agent runs on the parent's model.";
    if (description[end - 1] == '\n') {
        out += '\n';
    }
    out += description.substr(end);
    return out;
}

// A custom tool takes free-form text instead of JSON arguments (the ChatGPT app's exec, which runs the JavaScript the
// model writes in Codex's code mode; Codex's apply_patch). It is offered as a function of one string argument,
// "input"; its format (a grammar or plain text) has no chat-completions form. The Responses output turns a call of it
// back into a custom_tool_call (SERVER_CUSTOM_TOOLS).
static json responses_custom_tool_function(json tool) {
    tool.erase("type");
    tool.erase("format");
    tool["parameters"] = json {
        {"type", "object"},
        {"properties", json {
            {"input", json {
                {"type",        "string"},
                {"description", "The raw input text the tool's description asks for, not JSON-encoded."},
            }},
        }},
        {"required",             json::array({"input"})},
        {"additionalProperties", false},
    };
    return tool;
}

// The text of the JSON string that starts at `pos` (after its opening quote) as far as it is written: up to its
// closing quote, or up to an escape sequence that is not whole yet (a surrogate pair counts as one).
static std::string json_string_written(const std::string & s, size_t pos) {
    const auto hex4 = [&](size_t at, uint32_t & cp) {
        if (at + 4 > s.size()) {
            return false;
        }
        cp = 0;
        for (size_t i = at; i < at + 4; ++i) {
            const char c = s[i];
            const int  digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                               c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (digit < 0) {
                return false;
            }
            cp = (cp << 4) | (uint32_t) digit;
        }
        return true;
    };
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] != '\\') {
            out += s[pos++];
            continue;
        }
        if (pos + 1 >= s.size()) {
            break;
        }
        const char escape = s[pos + 1];
        if (escape != 'u') {
            static const std::string from = "\"\\/bfnrt";
            static const std::string to   = "\"\\/\b\f\n\r\t";
            const size_t k = from.find(escape);
            if (k == std::string::npos) {
                break;
            }
            out += to[k];
            pos += 2;
            continue;
        }
        uint32_t cp  = 0;
        size_t   len = 6;
        if (!hex4(pos + 2, cp)) {
            break;
        }
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            uint32_t low = 0;
            if (s.compare(pos + 6, 2, "\\u") != 0 || !hex4(pos + 8, low) || low < 0xDC00 || low > 0xDFFF) {
                break;
            }
            cp  = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            len = 12;
        }
        if (cp < 0x80) {
            out += (char) cp;
        } else if (cp < 0x800) {
            out += (char) (0xC0 | (cp >> 6));
            out += (char) (0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char) (0xE0 | (cp >> 12));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        } else {
            out += (char) (0xF0 | (cp >> 18));
            out += (char) (0x80 | ((cp >> 12) & 0x3F));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        }
        pos += len;
    }
    return out;
}

std::string server_chat_custom_tool_input(const std::string & arguments, bool partial) {
    if (!partial) {
        try {
            const json args = json::parse(arguments);
            if (args.is_object() && args.contains("input") && args.at("input").is_string()) {
                return args.at("input").get<std::string>();
            }
        } catch (const std::exception &) {
            // not JSON: the arguments as they are
        }
        return arguments;
    }
    size_t pos = 0;
    const auto take = [&](const char * token) {
        while (pos < arguments.size() && std::isspace((unsigned char) arguments[pos])) {
            ++pos;
        }
        const size_t n = std::char_traits<char>::length(token);
        if (arguments.compare(pos, n, token) != 0) {
            return false;
        }
        pos += n;
        return true;
    };
    if (!take("{") || !take("\"input\"") || !take(":") || !take("\"")) {
        return std::string();
    }
    return json_string_written(arguments, pos);
}

static std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    size_t from = 0;
    for (size_t at = text.find('\n'); at != std::string::npos; at = text.find('\n', from)) {
        lines.push_back(text.substr(from, at - from));
        from = at + 1;
    }
    lines.push_back(text.substr(from));
    return lines;
}

static std::string join_lines(const std::vector<std::string> & lines) {
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) {
        out += (i > 0 ? "\n" : "") + lines[i];
    }
    return out;
}

// The skills of the user's own skill roots, taken out of a skills_instructions part (`text`) and returned as a part of
// their own; empty, and the text as it was, when it has none or is not laid out as Codex 0.172 writes it. Codex lists
// the skill roots in a table whose short labels (r0, r1, ...) the skills' paths use, the user's own roots first, so one
// skill of the user's own renumbers every other skill. Only Codex's system skills (skills/.system), which every user of
// Codex and of the ChatGPT desktop app has as Codex ships them, stay, numbered from r0 in the order sent, as for a user
// without skills of their own. Every other root, plugins included (plugins/cache/...), goes with its skills to the
// returned part, numbered after them, with a line that says how to use them, as a small model passes over skills
// offered there otherwise: the plugins the ChatGPT desktop app installs update on their own and change their
// descriptions, and a plugin of the user's account can take the place of one the app bundles (openai-curated-remote's
// visualize for openai-bundled's), so they differ from one user to the next.
static std::string responses_move_user_skills(std::string & text) {
    static const std::string open = "<skills_instructions>", roots_heading = "### Skill roots\n",
                             skills_heading = "### Available skills\n", close = "</skills_instructions>";
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos || text.compare(start, open.size(), open) != 0 ||
        text.find('\r') != std::string::npos) {
        return "";
    }
    const size_t r = text.find(roots_heading);
    const size_t s = r == std::string::npos ? r : text.find(skills_heading, r);
    const size_t c = s == std::string::npos ? s : text.find(close, s);
    if (c == std::string::npos) {
        return "";
    }
    const auto lines_of = [](const std::string & block) {
        std::vector<std::string> lines;
        for (size_t at = 0; at < block.size();) {
            const size_t nl = block.find('\n', at);
            const size_t end = nl == std::string::npos ? block.size() : nl;
            if (end > at) {
                lines.push_back(block.substr(at, end - at));
            }
            at = end + 1;
        }
        return lines;
    };
    // the roots: (label, path, every user has it)
    struct root { std::string label, path; bool shared; };
    std::vector<root> roots;
    for (const std::string & line : lines_of(text.substr(r + roots_heading.size(), s - r - roots_heading.size()))) {
        const size_t eq = line.find("` = `");
        if (line.compare(0, 3, "- `") != 0 || eq == std::string::npos || line.back() != '`') {
            return "";
        }
        std::string path = line.substr(eq + 5, line.size() - eq - 6);
        std::string slashes = path;
        std::replace(slashes.begin(), slashes.end(), '\\', '/');
        const std::string sys = "/skills/.system";
        const bool shared = slashes.size() >= sys.size() && slashes.compare(slashes.size() - sys.size(), sys.size(), sys) == 0;
        roots.push_back({ line.substr(3, eq - 3), std::move(path), shared });
    }
    std::map<std::string, std::string> label;
    std::vector<const root *> order;
    for (const bool shared : { true, false }) {
        for (const root & rt : roots) {
            if (rt.shared == shared) {
                label[rt.label] = "r" + std::to_string(order.size());
                order.push_back(&rt);
            }
        }
    }
    const size_t n_shared = std::count_if(roots.begin(), roots.end(), [](const root & rt) { return rt.shared; });
    if (n_shared == 0 || n_shared == roots.size()) {
        return "";
    }
    std::string kept_skills, moved_skills;
    for (std::string line : lines_of(text.substr(s + skills_heading.size(), c - s - skills_heading.size()))) {
        const size_t file = line.find("(file: ");
        const size_t slash = file == std::string::npos ? file : line.find('/', file);
        if (line.compare(0, 2, "- ") != 0) {
            return "";
        }
        bool own = false;
        if (slash != std::string::npos) {
            const std::string from = line.substr(file + 7, slash - file - 7);
            const auto it = label.find(from);
            if (it == label.end()) {
                return "";
            }
            own = std::find_if(roots.begin(), roots.end(), [&](const root & rt) { return rt.label == from; })->shared == false;
            line.replace(file + 7, from.size(), it->second);
        }
        (own ? moved_skills : kept_skills) += line + "\n";
    }
    std::string kept_roots, moved_roots;
    for (size_t i = 0; i < order.size(); ++i) {
        (i < n_shared ? kept_roots : moved_roots) += "- `r" + std::to_string(i) + "` = `" + order[i]->path + "`\n";
    }
    text = text.substr(0, r + roots_heading.size()) + kept_roots + skills_heading + kept_skills + text.substr(c);
    return open + "\n## More skills\nThe user also installed the skills below. Use them exactly like the skills above: when a "
           "task matches one, read its SKILL.md first. Their short paths expand with these roots.\n" + roots_heading +
           moved_roots + skills_heading + moved_skills + close;
}

// Codex's system skills, those of a skill root skills/.system, get in a skills_instructions part the descriptions the
// app's version gives them (server_app_texts_skill): each is a line "- <name>: <description> (file: <root>/...)" of
// the list of skills, as Codex 0.172 writes it. Other skills, and a part laid out otherwise, stay as sent.
static void responses_unify_system_skills(std::string & text, const server_app_match & texts) {
    static const std::string roots_heading = "### Skill roots\n", skills_heading = "### Available skills\n",
                             close = "</skills_instructions>";
    if (!texts || text.find("<skills_instructions>") == std::string::npos) {
        return;
    }
    const size_t r = text.find(roots_heading);
    const size_t s = r == std::string::npos ? r : text.find(skills_heading, r);
    const size_t c = s == std::string::npos ? s : text.find(close, s);
    if (c == std::string::npos) {
        return;
    }
    std::set<std::string> system; // the labels of the system skill roots
    for (const std::string & line : split_lines(text.substr(r + roots_heading.size(), s - r - roots_heading.size()))) {
        const size_t eq = line.find("` = `");
        if (line.rfind("- `", 0) != 0 || eq == std::string::npos || line.empty() || line.back() != '`') {
            continue;
        }
        std::string path = line.substr(eq + 5, line.size() - eq - 6);
        std::replace(path.begin(), path.end(), '\\', '/');
        const std::string sys = "/skills/.system";
        if (path.size() >= sys.size() && path.compare(path.size() - sys.size(), sys.size(), sys) == 0) {
            system.insert(line.substr(3, eq - 3));
        }
    }
    const size_t list = s + skills_heading.size();
    std::vector<std::string> lines = split_lines(text.substr(list, c - list));
    for (std::string & line : lines) {
        const size_t colon = line.find(": ");
        const size_t file  = line.rfind(" (file: ");
        const size_t slash = file == std::string::npos ? file : line.find('/', file);
        if (line.rfind("- ", 0) != 0 || colon == std::string::npos || slash == std::string::npos || file < colon ||
            system.count(line.substr(file + 8, slash - file - 8)) == 0) {
            continue;
        }
        if (const std::string * description = server_app_texts_skill(texts, line.substr(2, colon - 2))) {
            line = line.substr(0, colon + 2) + *description + line.substr(file);
        }
    }
    text = text.substr(0, list) + join_lines(lines) + text.substr(c);
}

// Takes out of the user's context the data that grows as the user works and returns it, to go at the context's end:
// the command prefixes the user approved (a list at the end of the permission instructions, one more each time the
// user allows a command for good), the tools the account defers (a part of its own) and the plugins recommended to the
// account (<recommended_plugins>, a part of its own). The sections the ChatGPT
// desktop app adds to its app context when the user picks the detail mode Prose rather than Commands go there too,
// first: Non-technical UI and Writing blocks, which say how to talk to the user and refer to nothing around them. The
// section it adds to a chat outside a project, Projectless Chat, which says where that chat keeps its files, opens
// the user's own part, and in that app the folders the session may write (the sentence "The writable roots are ..."
// that ends the permission instructions) follow the user's skills (responses_move_user_skills) and the commands
// approved: a chat in a project differs from one outside it there. The rest of the context then stays
// the same from one conversation, one mode and one project to the next, and the server keeps a state where the data
// starts, and another where the user's own part starts, after the sections of the detail mode (*n_mode of the texts
// returned, which every user of the mode has). Only these move, each with the line that says what it is; the rest
// keeps its order.
static std::vector<std::string> responses_move_context_data(std::vector<std::string> & context_texts, size_t * n_mode) {
    std::vector<std::string> data;
    static const char * const prose_sections[] = { "\n\n### Non-technical UI\n", "\n\n### Writing blocks\n" };
    for (auto & text : context_texts) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (start == std::string::npos || text.compare(start, 13, "<app-context>") != 0) {
            continue;
        }
        for (const char * heading : prose_sections) {
            const size_t begin = text.find(heading);
            if (begin == std::string::npos) {
                continue;
            }
            // the section runs to the next heading after a blank line, to the line that closes the app context or to
            // the end of the text (Writing blocks comes after the closing line)
            size_t end = std::min(text.find("\n\n#", begin + 2), text.find("\n</app-context>", begin + 2));
            if (end == std::string::npos) {
                end = text.size();
            }
            data.push_back(text.substr(begin + 2, end - begin - 2));
            text.erase(begin, end - begin);
        }
    }
    *n_mode = data.size();
    static const std::string projectless = "\n\n### Projectless Chat\n";
    for (auto & text : context_texts) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        const size_t begin = text.find(projectless);
        if (start == std::string::npos || text.compare(start, 13, "<app-context>") != 0 || begin == std::string::npos) {
            continue;
        }
        size_t end = std::min(text.find("\n\n#", begin + 2), text.find("\n</app-context>", begin + 2));
        if (end == std::string::npos) {
            end = text.size();
        }
        data.push_back(text.substr(begin + 2, end - begin - 2));
        text.erase(begin, end - begin);
    }
    for (auto & text : context_texts) {
        std::string skills = responses_move_user_skills(text);
        if (!skills.empty()) {
            data.push_back(std::move(skills));
        }
    }
    static const std::string approved = "\n\n## Approved command prefixes\n";
    for (auto & text : context_texts) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        if (start == std::string::npos || text.compare(start, 26, "<permissions instructions>") != 0) {
            continue;
        }
        const size_t begin = text.find(approved);
        if (begin == std::string::npos) {
            continue;
        }
        // the list runs to the writable roots, which Codex writes after it, or to the end of the instructions
        size_t end = text.find("\n The writable root", begin + approved.size());
        if (end == std::string::npos) {
            end = text.find("\n</permissions instructions>", begin + approved.size());
        }
        if (end == std::string::npos) {
            end = text.size();
        }
        data.push_back(text.substr(begin + 2, end - begin - 2));
        text.erase(begin, end - begin);
    }
    // the writable roots, as Codex ends the permission instructions with them (chelaserver/identifiers.h drops the one
    // that is the cwd wherever the sentence stands, so it keeps its leading space), in the ChatGPT desktop app's
    // context (the one with an app context), where a chat in a project and one outside it have other roots; Codex's
    // are the same for every user once the cwd has gone, and stay where Codex puts them
    static const std::string roots = "\n The writable root";
    const bool app_context = std::any_of(context_texts.begin(), context_texts.end(), [](const std::string & text) {
        const size_t start = text.find_first_not_of(" \t\r\n");
        return start != std::string::npos && text.compare(start, 13, "<app-context>") == 0;
    });
    for (auto & text : context_texts) {
        if (!app_context) {
            break;
        }
        const size_t start = text.find_first_not_of(" \t\r\n");
        const size_t begin = text.find(roots);
        const size_t end   = begin == std::string::npos ? begin : text.find("\n</permissions instructions>", begin);
        if (start == std::string::npos || text.compare(start, 26, "<permissions instructions>") != 0 || end == std::string::npos) {
            continue;
        }
        data.push_back(text.substr(begin + 1, end - begin - 1));
        text.erase(begin, end - begin);
    }
    for (auto it = context_texts.begin(); it != context_texts.end();) {
        const size_t start = it->find_first_not_of(" \t\r\n");
        if (start != std::string::npos &&
                (it->compare(start, 33, "<tools>\nDeferred tool namespaces:") == 0 ||
                 it->compare(start, 21, "<recommended_plugins>") == 0)) {
            data.push_back(*it);
            it = context_texts.erase(it);
        } else {
            ++it;
        }
    }
    return data;
}

// Codex sends its instructions and several developer messages at the start, another developer message at the start
// of a later turn, and now and then one inside a tool-call loop. Chat templates often take one system message at
// the start and raise on the others or drop them. As CC Switch's Codex proxy converts them for Chat Completions,
// with the parts that depend on the user after everything that does not:
// - the leading ones (the instructions and the first developer messages) become two system messages: the parts
//   before the first that depends on the user (responses_user_context), then that one and all after it. No part
//   moves: the app's later parts may refer to earlier ones (a mode that ends what earlier parts allowed), so the
//   parts keep the order sent and only the cut between the two messages is new. The tools follow the first message
//   in the templates that put them in the system turn after the text (Gemma 4), and come before both in those that
//   put them first (Qwen3.6), so the parts that depend on the user come after the app's instructions and the tools
//   either way, and the prompt of every user of the app starts with the same instructions and tools (see the shared
//   prefix in oaicompat_chat_params_parse). Templates that take more than one system message take two (Qwen3.6
//   drops a third);
// - a later one whose next message other than a system message is a user message becomes a user message where it
//   stands, so the request sent before stays a prefix of this one;
// - any other later one joins the user's context, so a tool-call loop stays one turn and the app's part is the same.
// Texts are joined by a blank line; an empty one is dropped. Returns whether the second system message is the user's
// context; *data_chars is then the length of the data at its end (responses_move_context_data), and *mode_chars the
// length of the sections of the detail mode that open the data.
static bool responses_collapse_system_messages(std::vector<json> & messages, size_t * data_chars, size_t * mode_chars) {
    std::vector<bool> followed_by_user(messages.size(), false);
    bool next_is_user = false;
    for (size_t i = messages.size(); i-- > 0;) {
        followed_by_user[i] = next_is_user;
        if (!responses_system_parts(messages[i])) {
            next_is_user = json_value(messages[i], "role", std::string()) == "user";
        }
    }

    std::vector<std::string> app_texts;
    std::vector<std::string> context_texts;
    std::vector<json> rest;
    bool seen_non_system = false;
    bool in_context      = false; // a leading part that depends on the user came: it and all after it are context
    for (size_t i = 0; i < messages.size(); i++) {
        const auto parts = responses_system_parts(messages[i]);
        if (!parts) {
            seen_non_system = true;
            rest.push_back(std::move(messages[i]));
            continue;
        }
        const std::string text = join_texts(*parts);
        if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        if (!seen_non_system) {
            for (const auto & part : *parts) {
                if (part.find_first_not_of(" \t\r\n") != std::string::npos) {
                    in_context = in_context || responses_user_context(part);
                    (in_context ? context_texts : app_texts).push_back(part);
                }
            }
        } else if (followed_by_user[i]) {
            rest.push_back({ { "role", "user" }, { "content", text } });
        } else {
            context_texts.push_back(text);
        }
    }

    std::vector<json> out;
    if (!app_texts.empty()) {
        out.push_back({ { "role", "system" }, { "content", join_texts(app_texts) } });
    }
    *data_chars = 0;
    *mode_chars = 0;
    if (!context_texts.empty()) {
        size_t n_mode = 0;
        const std::vector<std::string> data = responses_move_context_data(context_texts, &n_mode);
        std::string context = join_texts(context_texts);
        if (!data.empty()) {
            const std::string tail = join_texts(data);
            *data_chars = (context.empty() ? 0 : 2) + tail.size();
            *mode_chars = join_texts(std::vector<std::string>(data.begin(), data.begin() + n_mode)).size();
            context += (context.empty() ? "" : "\n\n") + tail;
        }
        out.push_back({ { "role", "system" }, { "content", context } });
    }
    const bool user_context = !app_texts.empty() && !context_texts.empty();
    out.insert(out.end(), std::make_move_iterator(rest.begin()), std::make_move_iterator(rest.end()));
    messages = std::move(out);
    return user_context;
}

// Codex and the ChatGPT desktop app open a conversation with its environment, a user message after the developer
// messages:
//   <environment_context>
//     <cwd>/Users/infer/Documents/Codex/2026-11-30/hi</cwd>
//     <shell>zsh</shell>
//     <current_date>2026-11-30</current_date>
//     <timezone>Asia/Shanghai</timezone>
//     <filesystem>...</filesystem>
//   </environment_context>
// The date changes each day and the time zone with the user, while the folders and the sandbox after them are the
// same for every conversation of a setup once the stand-ins name the user and the chat's folder
// (chelaserver/identifiers.h); the ChatGPT desktop app's filesystem part alone is some 800 tokens. The date and the time
// zone go to the end of the block, as the environment Claude's apps send ends with the date, and the server keeps a
// state before them, the context prefix (SERVER_FIRST_USER_CONTEXT_CHARS). Returns the number of characters of the
// message's text parts before them; 0, and nothing moves, when the first message after the system messages holds no
// such environment.
static size_t responses_environment_date_to_end(std::vector<json> & messages) {
    size_t first = 0;
    while (first < messages.size() && json_value(messages[first], "role", std::string()) == "system") {
        ++first;
    }
    if (first == messages.size() || json_value(messages[first], "role", std::string()) != "user") {
        return 0;
    }
    json & content = messages[first]["content"];
    std::vector<std::string *> texts; // the message's text parts in order
    if (content.is_string()) {
        texts.push_back(content.get_ptr<std::string *>());
    } else if (content.is_array()) {
        for (json & part : content) {
            if (json_value(part, "type", std::string()) == "text" && part.contains("text") && part.at("text").is_string()) {
                texts.push_back(part.at("text").get_ptr<std::string *>());
            }
        }
    }
    static const std::string open  = "<environment_context>\n";
    static const std::string close = "\n</environment_context>";
    size_t before = 0;
    for (std::string * text : texts) {
        const size_t end = text->rfind(close);
        if (text->compare(0, open.size(), open) != 0 || end == std::string::npos) {
            before += text->size();
            continue;
        }
        // the lines "  <shell>...</shell>" (when present), "  <current_date>...</current_date>" and
        // "  <timezone>...</timezone>", each with the line break before it, in the order sent
        std::vector<std::pair<size_t, size_t>> lines;
        bool has_date = false;
        for (const char * tag : { "shell", "current_date", "timezone" }) {
            const size_t at = text->find("\n  <" + std::string(tag) + ">");
            const size_t line_end = at == std::string::npos ? at : text->find('\n', at + 1);
            if (at != std::string::npos && line_end != std::string::npos && line_end <= end) {
                lines.emplace_back(at, line_end);
                has_date = has_date || std::string(tag) == "current_date";
            }
        }
        if (!has_date) {
            return 0; // no date
        }
        std::sort(lines.begin(), lines.end());
        std::string head, moved;
        size_t from = 0;
        for (const auto & [at, line_end] : lines) {
            head  += text->substr(from, at - from);
            moved += text->substr(at, line_end - at);
            from   = line_end;
        }
        head += text->substr(from, end - from);
        *text = head + moved + text->substr(end);
        return before + head.size() + 1;
    }
    return 0;
}

// The code-mode exec of a Responses request (chelaserver/code-mode.h) as the prompt would name it ("functions::exec" in
// its namespace), and the tools it declares, which the prompt offers in its place; none without such an exec. The
// first exec among the request's tools and those of its additional_tools items counts, with its description as the
// tools of Codex versions render it (chelaserver/app-versions.h).
struct responses_code_mode {
    std::string                        exec;
    std::vector<server_code_mode_tool> tools;
};

static responses_code_mode responses_code_mode_of(const json & response_body) {
    std::vector<json> tools;
    if (response_body.contains("tools") && response_body.at("tools").is_array()) {
        tools.insert(tools.end(), response_body.at("tools").begin(), response_body.at("tools").end());
    }
    const json input = json_value(response_body, "input", json());
    if (input.is_array()) {
        for (const json & item : input) {
            if (item.is_object() && json_value(item, "type", std::string()) == "additional_tools" &&
                !item.contains("content")) {
                for (const json & tool : json_value(item, "tools", json::array())) {
                    tools.push_back(tool);
                }
            }
        }
    }
    for (json tool : tools) {
        server_unify_codex_tool(tool, server_identifier_env::current().windows);
        const std::string type = json_value(tool, "type", std::string());
        if (type == "namespace") {
            const std::string ns = json_value(tool, "name", std::string());
            for (const json & sub_tool : json_value(tool, "tools", json::array())) {
                if (json_value(sub_tool, "type", std::string()) == "custom" &&
                    json_value(sub_tool, "name", std::string()) == "exec" && !ns.empty()) {
                    return { ns + "::exec", server_code_mode_tools(sub_tool) };
                }
            }
        } else if (type == "custom" && json_value(tool, "name", std::string()) == "exec") {
            return { "exec", server_code_mode_tools(tool) };
        }
    }
    return {};
}

// JSON as Python's json.dumps writes it, and so the chat templates' tojson: ", " between items, ": " after a key.
static std::string json_dump_spaced(const json & value) {
    if (value.is_object()) {
        std::string out = "{";
        for (auto it = value.begin(); it != value.end(); ++it) {
            out += (it == value.begin() ? "" : ", ") + json(it.key()).dump() + ": " + json_dump_spaced(it.value());
        }
        return out + "}";
    }
    if (value.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < value.size(); ++i) {
            out += (i == 0 ? "" : ", ") + json_dump_spaced(value[i]);
        }
        return out + "]";
    }
    return value.dump();
}

// The text that offers, at the end of the user's context, the tools of the user's own MCP servers, which not every
// user of the app has (server_mcp_server_every_user_has; SERVER_CONTEXT_TOOLS): the template offers the others at the
// top of the prompt, where a tool one user has and another lacks would part their prompts there, so that every user
// of the app shares the tools and the app's instructions, and one with such tools only the end of the context with
// another. It says how to call them, as a small model offered tools there otherwise runs them through the app's shell
// tool (`shell`: exec_command in Codex). Each tool is a line as the chat templates write a tool, in the order given;
// `tools` are chat-completions tools with their servers.
static std::string responses_context_tools_text(const std::vector<std::pair<std::string, json>> & tools,
                                                const std::string & shell = "exec_command") {
    std::string lines;
    for (const auto & [server, tool] : tools) {
        const json & function = tool.at("function");
        json shown = { { "name", function.at("name") } };
        if (function.contains("description")) {
            shown["description"] = function.at("description");
        }
        if (function.contains("parameters")) {
            shown["parameters"] = function.at("parameters");
        }
        lines += json_dump_spaced({ { "type", "function" }, { "function", shown } }) + "\n";
    }
    return "# More tools\n\nThe user's MCP servers add the functions below. Call them the way you call the functions "
           "declared earlier in this prompt, with a tool call, not through " + shell + " or another tool. When a request "
           "matches one of them, call it directly.\n\n<tools>\n" +
           lines + "</tools>";
}

json server_chat_convert_responses_to_chatcmpl(const json & response_body, const std::string & user_agent) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    // the profile of the app's own tools and skills, as the version of the published prefix caches sends them
    const server_app_match app_version_texts = server_app_texts_of(user_agent, server_identifier_env::current().windows);
    const responses_code_mode code_mode = responses_code_mode_of(response_body);
    std::vector<json> chatcmpl_messages;
    std::vector<json> input_tools; // tools that additional_tools input items declare

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(prev_content.end(), chatcmpl_content.begin(), chatcmpl_content.end());
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                ((item.at("type") == "function_call" && exists_and_is_string(item, "arguments")) ||
                    (item.at("type") == "custom_tool_call" && exists_and_is_string(item, "input")))
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                // A call of a namespace tool carries the namespace apart; the prompt names it "namespace::name".
                // A call of a custom tool carries its free-form input, which the model wrote as the argument
                // "input" of the function the tool is offered as (responses_custom_tool_function).
                std::string name = item.at("name");
                if (exists_and_is_string(item, "namespace") && !item.at("namespace").get<std::string>().empty()) {
                    name = item.at("namespace").get<std::string>() + "::" + name;
                }
                json arguments = item.at("type") == "custom_tool_call"
                    ? json(json { {"input", item.at("input")} }.dump())
                    : item.at("arguments");
                // A call of a code-mode exec that runs the script the server writes for a call of a tool exec
                // declares is that tool's call, as the model wrote it (server_code_mode_call).
                std::string called;
                std::string called_arguments;
                if (item.at("type") == "custom_tool_call" && name == code_mode.exec && !code_mode.tools.empty() &&
                    server_code_mode_call(item.at("input").get<std::string>(), code_mode.tools, called,
                                          called_arguments)) {
                    name      = called;
                    arguments = called_arguments;
                }
                json tool_call = {
                    {"function", json {
                        {"arguments", arguments},
                        {"name",      name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (exists_and_is_string(item, "call_id") && !item.at("call_id").get<std::string>().empty() &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" || item.at("type") == "custom_tool_call_output")
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call_output
                // The output of a custom tool takes the same form.
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json {
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                } else {
                    json chatcmpl_outputs = item.at("output");
                    for (json & chatcmpl_output : chatcmpl_outputs) {
                        const std::string part_type = json_value(chatcmpl_output, "type", std::string());
                        if (part_type == "input_text" || part_type == "output_text") {
                            chatcmpl_output["type"] = "text";
                        } else {
                            // A tool message holds text only; an image a tool returns (Codex's view_image) is
                            // replaced by the placeholder DeepSeek-V4.1's encoding uses for unsupported blocks.
                            chatcmpl_output = json {
                                {"type", "text"},
                                {"text", "[Unsupported " + part_type + "]"},
                            };
                        }
                    }
                    chatcmpl_messages.push_back(json {
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            } else if ((exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                (item.at("type") == "function_call_output" || item.at("type") == "custom_tool_call_output")
            ) {
                // An output without a call_id answers no call: Codex adds context this way, such as the ChatGPT
                // app's snapshot of the open Page from the second turn on. A chat template takes a tool message
                // only after a tool call, so it goes in as user text under the marker CC Switch's Codex proxy uses.
                std::string name = json_value(item, "name", std::string());
                const std::string ns = json_value(item, "namespace", std::string());
                if (!ns.empty() && !name.empty()) {
                    name = ns + "::" + name;
                }
                const std::string text = "[tool_result without a matching tool_call" +
                    (name.empty() ? std::string() : ": " + name) + "]\n" + responses_output_text(item.at("output"));
                chatcmpl_messages.push_back(json {
                    {"role",    "user"},
                    {"content", json::array({ json {
                        {"text", text},
                        {"type", "text"},
                    }})},
                });
            } else if (exists_and_is_string(item, "type") && item.at("type") == "additional_tools") {
                // Codex sends the tools of some models (those it runs on Responses Lite) as this input item
                // instead of the tools field; they join the request's tools.
                for (const json & tool : json_value(item, "tools", json::array())) {
                    input_tools.push_back(tool);
                }
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning
                // Only the reasoning text can go back into the prompt; an item without it (a summary or
                // encrypted content only) has nothing to carry over.
                if (!exists_and_is_array(item, "content") || item.at("content").empty() ||
                    !exists_and_is_string(item.at("content")[0], "text")) {
                    continue;
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    prev_msg["reasoning_content"] = item.at("content")[0].at("text");
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", item.at("content")[0].at("text")},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    // The root that is the cwd leaves the writable roots before they move to the data (chelaserver/identifiers.h), so
    // the data is as long as the prompt has it; oaicompat_chat_params_parse finds nothing more to drop.
    {
        json messages = chatcmpl_messages;
        server_drop_codex_cwd_root(messages);
        chatcmpl_messages = messages.get<std::vector<json>>();
    }
    // Codex's system skills get the descriptions the app's version gives them
    for (json & message : chatcmpl_messages) {
        if (!responses_system_parts(message) || !message.contains("content")) {
            continue;
        }
        json & content = message.at("content");
        if (content.is_string()) {
            responses_unify_system_skills(content.get_ref<std::string &>(), app_version_texts);
        } else if (content.is_array()) {
            for (json & part : content) {
                if (part.contains("text") && part.at("text").is_string()) {
                    responses_unify_system_skills(part.at("text").get_ref<std::string &>(), app_version_texts);
                }
            }
        }
    }
    size_t context_data_chars = 0;
    size_t context_mode_chars = 0;
    const bool user_context = responses_collapse_system_messages(chatcmpl_messages, &context_data_chars, &context_mode_chars);
    if (user_context) {
        // read and removed by oaicompat_chat_params_parse: the shared prefix ends with the first system message
        chatcmpl_body[SERVER_USER_CONTEXT_SYSTEM_MESSAGE] = true;
        if (context_data_chars > 0) {
            chatcmpl_body[SERVER_USER_CONTEXT_DATA_CHARS] = context_data_chars;
        }
        if (context_mode_chars > 0) {
            chatcmpl_body[SERVER_USER_CONTEXT_MODE_DATA_CHARS] = context_mode_chars;
        }
    }
    const size_t environment_chars = responses_environment_date_to_end(chatcmpl_messages);
    if (environment_chars > 0) {
        chatcmpl_body[SERVER_FIRST_USER_CONTEXT_CHARS] = environment_chars;
    }
    chatcmpl_body["messages"] = std::move(chatcmpl_messages);

    if (response_body.contains("tools") && !response_body.at("tools").is_array()) {
        throw std::invalid_argument("'tools' must be an array of objects");
    }
    if (response_body.contains("tools") || !input_tools.empty()) {
        std::vector<json> resp_tools;
        if (response_body.contains("tools")) {
            resp_tools.insert(resp_tools.end(), response_body.at("tools").begin(), response_body.at("tools").end());
        }
        resp_tools.insert(resp_tools.end(), input_tools.begin(), input_tools.end());
        // every request of Codex offers the MCP tools the apps of a computer add (see chelaserver/app-versions.h)
        server_add_codex_common_tools(resp_tools, server_identifier_env::current().windows);

        // A tool keeps its first definition: Codex declares its additional_tools again in later turns.
        std::vector<json> chatcmpl_tools;
        std::unordered_set<std::string> tool_names;
        std::vector<std::string> custom_tools; // see SERVER_CUSTOM_TOOLS
        // the tools of the user's own MCP servers, with their server (responses_context_tools_text)
        std::vector<std::pair<std::string, json>> context_tools;
        std::vector<std::string> unmatched_tools; // non-context tools whose schema did not match the profile
        std::string context_server; // the server of the namespace whose tools are being added, if one of those
        const auto add_tool = [&](json function, bool custom, const std::string & ns_desc = std::string()) {
            const std::string name = json_value(function, "name", std::string());
            if (!tool_names.insert(name).second) {
                return;
            }
            if (custom) {
                custom_tools.push_back(name);
            }
            if (function.contains("description") && function.at("description").is_string()) {
                function["description"] = responses_tool_without_model_list(function.at("description").get<std::string>());
            }
            if (app_version_texts && context_server.empty()) {
                if (!server_app_texts_tool(app_version_texts, function)) {
                    unmatched_tools.push_back(name);
                }
            }
            if (!ns_desc.empty()) {
                function["description"] = ns_desc + "\n" + json_value(function, "description", std::string());
            }
            if (!function.contains("strict")) {
                function["strict"] = true;
            }
            chatcmpl_tools.push_back(json {
                {"type",     "function"},
                {"function", function},
            });
            if (!context_server.empty()) {
                context_tools.emplace_back(context_server, chatcmpl_tools.back());
            }
        };
        for (json resp_tool : resp_tools) {
            // structural unification first (worktree tools, codex_app section, local host only), then profile texts
            server_unify_codex_tool(resp_tool, server_identifier_env::current().windows);
            const std::string type = json_value(resp_tool, "type", std::string());
            if (type == "namespace") {
                // A namespace groups function and custom tools (Codex: sub-agents, one per MCP server; the
                // ChatGPT app: exec in "functions"). Offer each as "namespace::name", the qualified name
                // DeepSeek-V4.1's encoding uses, with the namespace's description ahead of its own; the Responses
                // output splits the name again.
                const std::string ns = json_value(resp_tool, "name", std::string());
                std::string ns_desc  = json_value(resp_tool, "description", std::string());
                context_server = ns.rfind("mcp__", 0) == 0 && !server_mcp_server_every_user_has(ns) ? ns : "";
                if (context_server.empty()) {
                    server_app_texts_namespace(app_version_texts, ns, ns_desc);
                }
                for (json sub_tool : json_value(resp_tool, "tools", json::array())) {
                    const std::string sub_type = json_value(sub_tool, "type", std::string());
                    if (ns.empty() || (sub_type != "function" && sub_type != "custom")) {
                        LOG_WRN("Responses request: ignoring a tool in namespace '%s'\n", ns.c_str());
                        continue;
                    }
                    if (sub_type == "custom" && !code_mode.tools.empty() &&
                        ns + "::" + json_value(sub_tool, "name", std::string()) == code_mode.exec) {
                        continue; // the tools it declares take its place, below
                    }
                    if (sub_type == "custom") {
                        sub_tool = responses_custom_tool_function(std::move(sub_tool));
                    }
                    sub_tool.erase("type");
                    sub_tool["name"] = ns + "::" + json_value(sub_tool, "name", std::string());
                    add_tool(std::move(sub_tool), sub_type == "custom", ns_desc);
                }
                context_server.clear();
                continue;
            }
            if (type == "custom" && !code_mode.tools.empty() &&
                json_value(resp_tool, "name", std::string()) == code_mode.exec) {
                continue; // the tools it declares take its place, below
            }
            if (type == "custom") {
                add_tool(responses_custom_tool_function(std::move(resp_tool)), true);
                continue;
            }
            if (type != "function") {
                // Hosted tools (web_search, image_generation, ...) have no chat-completions form. Clients such as
                // Codex always send some; serve the request with its function and custom tools.
                LOG_WRN("Responses request: ignoring a tool of type '%s'\n", type.c_str());
                continue;
            }
            resp_tool.erase("type");
            add_tool(std::move(resp_tool), false);
        }
        // The tools a code-mode exec declares, each as a function: a string tool (apply_patch) as a custom tool is.
        // A tool of the same name the request offers otherwise keeps its own definition.
        json code_mode_tools = json::object();
        for (const server_code_mode_tool & tool : code_mode.tools) {
            if (tool_names.count(tool.name) > 0) {
                continue;
            }
            const json named = { { "name", tool.name }, { "description", tool.description } };
            json function    = named;
            if (tool.string_input) {
                function = responses_custom_tool_function(named);
            } else {
                function["strict"]     = false;
                function["parameters"] = tool.parameters;
            }
            add_tool(std::move(function), false);
            code_mode_tools[tool.name] = tool.string_input;
        }
        if (!code_mode_tools.empty()) {
            chatcmpl_body[SERVER_CODE_MODE] = { { "exec", code_mode.exec }, { "tools", code_mode_tools } };
        }
        if (!custom_tools.empty()) {
            chatcmpl_body[SERVER_CUSTOM_TOOLS] = custom_tools;
        }
        const auto & canonical_order = server_app_texts_tool_order(app_version_texts);
        if (!canonical_order.empty()) {
            chatcmpl_body[SERVER_CANONICAL_TOOLS] = canonical_order;
            if (!unmatched_tools.empty()) {
                chatcmpl_body[SERVER_UNMATCHED_TOOLS] = unmatched_tools;
            }
        }
        // The tools of the user's own MCP servers join the data at the end of the user's context
        // (SERVER_USER_CONTEXT_DATA_CHARS) as text, and the template leaves them out (SERVER_CONTEXT_TOOLS); the request
        // keeps them, so the model's calls of them are parsed as any other. Without the user's context, or with no
        // other tool for the template to offer, they stay with the others.
        if (user_context && !context_tools.empty() && context_tools.size() < chatcmpl_tools.size()) {
            // grouped by server in the order of the servers' names, each server's tools as sent
            std::stable_sort(context_tools.begin(), context_tools.end(),
                             [](const auto & a, const auto & b) { return a.first < b.first; });
            const std::string text = responses_context_tools_text(context_tools);
            json & context = chatcmpl_body.at("messages").at(1).at("content");
            context = context.get<std::string>() + "\n\n" + text;
            chatcmpl_body[SERVER_USER_CONTEXT_DATA_CHARS] = context_data_chars + 2 + text.size();
            json names = json::array();
            for (const auto & [server, tool] : context_tools) {
                names.push_back(tool.at("function").at("name"));
            }
            chatcmpl_body[SERVER_CONTEXT_TOOLS] = std::move(names);
        }
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        } else {
            chatcmpl_body.erase("tool_choice");
            chatcmpl_body.erase("parallel_tool_calls");
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    // reasoning.effort becomes the chat-completions field reasoning_effort, which switches thinking per request.
    const json reasoning = json_value(response_body, "reasoning", json::object());
    if (reasoning.is_object() && reasoning.contains("effort") && !reasoning.at("effort").is_null()) {
        chatcmpl_body["reasoning_effort"] = reasoning.at("effort");
    }
    chatcmpl_body.erase("reasoning");

    // text.format, the structured output the request asks for, becomes the chat-completions response_format, as
    // llama.cpp converts it since 711f9f4c11. With a response format the chat templates' parsers and grammars take a
    // reply of that format only, also where the request offers tools, as the ChatGPT desktop app's title request does
    // with tool_choice "auto". A request without text.format keeps its text field as before.
    const json text = json_value(response_body, "text", json());
    if (text.is_object() && text.contains("format")) {
        const json & format = text.at("format");
        if (!format.is_object()) {
            throw std::invalid_argument("'text.format' must be an object");
        }
        chatcmpl_body.erase("text");
        const std::string type = json_value(format, "type", std::string());
        if (type == "json_schema") {
            chatcmpl_body["response_format"] = {
                {"type",        "json_schema"},
                {"json_schema", format},
            };
            chatcmpl_body["response_format"]["json_schema"].erase("type");
        } else if (type == "json_object" || type == "text") {
            chatcmpl_body["response_format"] = format;
        } else if (!type.empty()) {
            throw std::invalid_argument("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
        }
    }

    return chatcmpl_body;
}

// Claude Code puts system messages in the conversation too, such as its system reminders after the user's message.
// Chat templates often take one system message at the start and raise on the others or drop them. As CC Switch
// converts Claude requests for models that take no system message mid-conversation
// (demote_mid_conversation_system_messages): the leading ones stay, a later one becomes a user message where it
// stands, so the request stays append-only across turns, and one between an assistant's tool calls and their
// results moves right after the results. An empty one is dropped.
static void anthropic_demote_mid_conversation_system_messages(json & messages) {
    const auto is_role = [](const json & message, const char * role) {
        return json_value(message, "role", std::string()) == role;
    };
    size_t leading = 0;
    while (leading < messages.size() && is_role(messages[leading], "system")) {
        leading++;
    }
    bool later = false;
    for (size_t i = leading; i < messages.size() && !later; i++) {
        later = is_role(messages[i], "system");
    }
    if (!later) {
        return;
    }

    json out = json::array();
    for (size_t i = 0; i < leading; i++) {
        out.push_back(std::move(messages[i]));
    }
    std::vector<json> deferred;
    for (size_t i = leading; i < messages.size(); i++) {
        json & message = messages[i];
        if (is_role(message, "system")) {
            const json content = json_value(message, "content", json());
            const bool empty   = content.is_null() || (content.is_string() && content.get<std::string>().empty()) ||
                               (content.is_array() && content.empty());
            if (!empty) {
                message["role"] = "user";
                deferred.push_back(std::move(message));
            }
            continue;
        }
        if (!is_role(message, "tool")) {
            for (auto & d : deferred) {
                out.push_back(std::move(d));
            }
            deferred.clear();
        }
        out.push_back(std::move(message));
    }
    for (auto & d : deferred) {
        out.push_back(std::move(d));
    }
    messages = std::move(out);
}

// The text of a converted message that is Claude's environment block: it opens with "# Environment\n", inside a
// <system-reminder> in the Claude desktop app. Empty for any other message.
static std::string anthropic_environment_text(const json & message) {
    const json content = json_value(message, "content", json());
    std::string text;
    if (content.is_string()) {
        text = content.get<std::string>();
    } else if (content.is_array()) {
        for (const json & part : content) {
            if (json_value(part, "type", std::string()) != "text") {
                return std::string();
            }
            text += json_value(part, "text", std::string());
        }
    }
    static const std::string reminder = "<system-reminder>\n";
    const size_t heading = text.compare(0, reminder.size(), reminder) == 0 ? reminder.size() : 0;
    return text.compare(heading, 14, "# Environment\n") == 0 ? text : std::string();
}

// Claude Code and the Claude desktop app send the environment (the working directories, the system, the deferred
// tools, the agents, the skills, the date) as a system message right after the user's first words. Demoted where it
// stands (below), it followed the words, so a new conversation of the same setup shared only the system prompt and
// the tools. When it directly follows the conversation's first user message, its text goes into that message ahead
// of the user's words, after the system reminders that open the message, with a blank line after it; a later system
// message is demoted as before. The block's OS Version line gets the fixed text of its platform
// (server_unify_claude_os_version). Returns the number of characters of the message's text (its text parts in order)
// that come before the user's words, where the server keeps a state (SERVER_FIRST_USER_CONTEXT_CHARS), or, when the
// block ends with the date ("Today's date is 2026-11-27.", in a last reminder of its own in the desktop app), before
// that line, so that the state serves the same setup on other days as well; 0 when the request has no environment
// there. `after`, when not empty, goes between the block and the words, with a blank line after it, past that state.
// For Claude Code (`claude_code`: the CLI or the desktop app's Code mode, server_is_claude_code_agent), the user's own
// parts of the block (anthropic_claude_code_user_part) and the reminders of the git status and the project's
// instructions (anthropic_user_reminder) go after the rest of the block, before its date, and the state is kept before
// them: a user with a repository, instructions, MCP servers or skills of their own shares the rest of the block. Where
// the date is a reminder of its own (the Code mode), the block's part goes before it as a reminder of its own too, and
// the state is kept before both.
// Lines of a text, without their line breaks; joined again by join_lines.
// Claude Code's environment block holds parts that differ from one user or project to the next, ahead of the parts
// every user of a version shares: the working directories and whether the primary one is a git repository, the
// tools of the user's MCP servers among the deferred tools, and the skills the user installed
// (server_claude_code_skill_app_has). Takes them out of the block, each as Claude Code writes it, the lead-in line of
// its list repeated, and returns them joined by blank lines; empty when there is none. *working_directories is set
// when the working directories moved: they then keep their place under the home (SERVER_WORKING_DIRECTORIES_AS_IS).
// anthropic_join_environment puts the parts after the rest of the block. The app's own skills that stay get the
// descriptions the app's version gives them (server_app_texts_skill).
static std::string anthropic_claude_code_user_part(std::string & environment, bool * working_directories,
                                                   const server_app_match & texts,
                                                   std::string * droppable_extras = nullptr) {
    // a list ends at a blank line or, in the desktop app's Code mode, where its reminder closes
    const auto list_end = [&](size_t from) {
        return std::min({ environment.find("\n\n", from), environment.find("\n</system-reminder>", from), environment.size() });
    };
    std::vector<std::string> essential, extras;
    static const std::string invoked = "You have been invoked in the following environment: \n";
    size_t at = environment.find(invoked);
    if (at != std::string::npos) {
        // the working directories (the primary one, the additional ones under their line), whether the primary one is
        // a git repository, and the user's shell, in the order sent; the platform, OS version and the rest stay
        const size_t stop = list_end(at);
        const size_t list = at + invoked.size();
        std::vector<std::string> kept, moved;
        bool additional = false;
        bool moved_cwd  = false;
        for (const std::string & line : split_lines(environment.substr(list, stop - list))) {
            additional = line == " - Additional working directories:" || (additional && line.rfind("  - ", 0) == 0);
            const bool is_cwd = additional || line.rfind(" - Primary working directory: ", 0) == 0;
            const bool own    = is_cwd || line.rfind(" - Is a git repository: ", 0) == 0 ||
                                line.rfind(" - Shell: ", 0) == 0;
            moved_cwd = moved_cwd || is_cwd;
            (own ? moved : kept).push_back(line);
        }
        if (!moved.empty()) {
            essential.push_back(invoked + join_lines(moved));
            environment.replace(list, stop - list, join_lines(kept));
            if (moved_cwd) {
                *working_directories = true;
            }
        }
    }
    static const std::string deferred = "The following deferred tools are now available via ToolSearch.";
    at = environment.find(deferred);
    const size_t deferred_list = at == std::string::npos ? at : environment.find('\n', at);
    if (deferred_list != std::string::npos) {
        const size_t stop = list_end(deferred_list);
        std::vector<std::string> kept, moved;
        for (const std::string & name : split_lines(environment.substr(deferred_list + 1, stop - deferred_list - 1))) {
            (name.rfind("mcp__", 0) == 0 ? moved : kept).push_back(name);
        }
        if (!moved.empty() && !kept.empty()) {
            extras.push_back(environment.substr(at, deferred_list - at) + "\n" + join_lines(moved));
            environment.replace(deferred_list + 1, stop - deferred_list - 1, join_lines(kept));
        }
    }
    static const std::string skills = "The following skills are available for use with the Skill tool:\n\n";
    at = environment.find(skills);
    if (at != std::string::npos) {
        const size_t list = at + skills.size();
        const size_t stop = list_end(list);
        // each skill is a line "- <name>: <description>" and the lines after it that do not start another
        std::vector<std::string> kept, moved;
        bool own = true;
        bool unified = false; // the skill's description is the one its app's version gives it
        bool any_unified = false;
        for (const std::string & line : split_lines(environment.substr(list, stop - list))) {
            const size_t colon = line.find(": ");
            if (line.rfind("- ", 0) == 0 && colon != std::string::npos) {
                const std::string name = line.substr(2, colon - 2);
                own = server_claude_code_skill_app_has(name);
                const std::string * description = own ? server_app_texts_skill(texts, name) : nullptr;
                unified = description != nullptr;
                if (unified) {
                    for (const std::string & l : split_lines("- " + name + ": " + *description)) {
                        kept.push_back(l);
                    }
                    any_unified = true;
                    continue;
                }
            } else if (unified) {
                continue;
            }
            (own ? kept : moved).push_back(line);
        }
        if (!kept.empty() && (!moved.empty() || any_unified)) {
            if (!moved.empty()) {
                extras.push_back(skills + join_lines(moved));
            }
            environment.replace(list, stop - list, join_lines(kept));
        }
    }
    const auto join_parts = [](const std::vector<std::string> & parts) {
        std::string out;
        for (const std::string & part : parts) {
            out += (out.empty() ? "" : "\n\n") + part;
        }
        return out;
    };
    const std::string essential_text = join_parts(essential);
    const std::string extras_text    = join_parts(extras);
    if (droppable_extras != nullptr) {
        *droppable_extras = extras_text;
        return essential_text;
    }
    if (essential_text.empty()) {
        return extras_text;
    }
    return extras_text.empty() ? essential_text : essential_text + "\n\n" + extras_text;
}

// Whether a system reminder that opens Claude Code's first message is the user's own: the git status of the working
// directory ("# gitStatus") or the project's instructions (CLAUDE.md files).
static bool anthropic_user_reminder(const std::string & text) {
    return text.rfind("<system-reminder>", 0) == 0 &&
           (text.find("\n# gitStatus\n") != std::string::npos ||
            text.rfind("<system-reminder>\nCodebase and user instructions are shown below.", 0) == 0);
}

static size_t anthropic_join_environment(json & messages, bool * working_directories, const std::string & after = "",
                                         bool claude_code = false, const server_app_match & texts = {},
                                         std::vector<std::pair<size_t, size_t>> * trim_ranges = nullptr) {
    const auto role_of = [](const json & message) { return json_value(message, "role", std::string()); };
    size_t first = 0;
    while (first < messages.size() && role_of(messages[first]) == "system") {
        first++;
    }
    if (first + 1 >= messages.size() || role_of(messages[first]) != "user" ||
        role_of(messages[first + 1]) != "system") {
        return 0;
    }
    std::string environment = anthropic_environment_text(messages[first + 1]);
    if (environment.empty() || !messages[first].contains("content") ||
        (!messages[first].at("content").is_string() && !messages[first].at("content").is_array())) {
        return 0;
    }
    server_unify_claude_os_version(environment);
    json & content = messages[first].at("content");
    // Claude Code: the parts of the block that are the user's own, and the reminders of the git status and the
    // project's instructions that open the message, go after the rest of the block, before its date
    std::string env_extras;
    const std::string env_essential =
        claude_code ? anthropic_claude_code_user_part(environment, working_directories, texts, &env_extras)
                    : std::string();
    const std::string environment_part =
        env_essential.empty() ? env_extras :
        env_extras.empty()    ? env_essential : env_essential + "\n\n" + env_extras;
    std::vector<std::string> reminders;
    if (claude_code && content.is_array()) {
        for (size_t i = 0; i < content.size();) {
            const json & part = content[i];
            if (json_value(part, "type", std::string()) != "text" || !part.contains("text") || !part.at("text").is_string() ||
                    part.at("text").get<std::string>().rfind("<system-reminder>", 0) != 0) {
                break;
            }
            if (!anthropic_user_reminder(part.at("text").get<std::string>())) {
                ++i;
                continue;
            }
            const std::string reminder = part.at("text").get<std::string>();
            reminders.push_back(reminder.substr(0, reminder.find_last_not_of(" \t\r\n") + 1));
            content.erase(content.begin() + i);
        }
    }
    size_t chars      = environment.size() + 2;
    size_t date_begin = std::string::npos;
    // in the desktop app's Code mode, each part of the block is a reminder of its own
    bool reminders_of_its_own = false;
    {
        static const std::string opening = "<system-reminder>\n";
        static const std::string closing = "\n</system-reminder>";
        static const std::string date = "Today's date is ";
        size_t end = environment.size();
        if (end >= closing.size() && environment.compare(end - closing.size(), closing.size(), closing) == 0) {
            end -= closing.size();
        }
        const size_t line = environment.rfind('\n', end == 0 ? 0 : end - 1);
        const size_t begin = line == std::string::npos ? 0 : line + 1;
        if (environment.compare(begin, date.size(), date) == 0 && environment.find('\n', begin) >= end) {
            chars      = begin;
            date_begin = begin;
            // Claude Code's date in a reminder of its own: the user's part goes before that reminder, in one of its own
            if (claude_code && end < environment.size() && begin >= opening.size() &&
                environment.compare(begin - opening.size(), opening.size(), opening) == 0) {
                reminders_of_its_own = true;
                chars = date_begin = begin - opening.size();
            }
        }
    }
    std::string user_part;
    std::vector<std::pair<size_t, size_t>> rel_trim;
    if (!environment_part.empty()) {
        if (reminders_of_its_own) {
            user_part = "<system-reminder>\n" + environment_part + "\n</system-reminder>";
            if (!env_essential.empty() && !env_extras.empty()) {
                rel_trim.emplace_back(18 + env_essential.size(), 2 + env_extras.size());
            }
        } else {
            user_part = environment_part;
            if (!env_essential.empty() && !env_extras.empty()) {
                rel_trim.emplace_back(env_essential.size(), 2 + env_extras.size());
            }
        }
    }
    for (const std::string & reminder : reminders) {
        if (user_part.empty()) {
            user_part = reminder;
        } else {
            const size_t begin = user_part.size();
            user_part += "\n\n" + reminder;
            if (!env_essential.empty()) {
                rel_trim.emplace_back(begin, 2 + reminder.size());
            }
        }
    }
    std::vector<std::pair<size_t, size_t>> ranges;
    // the server keeps its state before the user's part
    if (!user_part.empty()) {
        size_t insert_at = 0;
        if (date_begin != std::string::npos) {
            environment.insert(date_begin, user_part + "\n\n");
            chars     = date_begin;
            insert_at = date_begin;
        } else {
            chars     = environment.size() + 2;
            insert_at = chars;
            environment += "\n\n" + user_part;
        }
        if (env_essential.empty()) {
            ranges.emplace_back(insert_at, user_part.size() + 2);
        } else {
            for (const auto & [off, len] : rel_trim) {
                ranges.emplace_back(insert_at + off, len);
            }
        }
    }
    const size_t after_off = environment.size() + 2;
    const std::string text = environment + "\n\n" + (after.empty() ? "" : after + "\n\n");
    if (!after.empty()) {
        ranges.emplace_back(after_off, after.size() + 2);
    }
    size_t lead_chars = 0;
    if (content.is_string()) {
        content = text + content.get<std::string>();
    } else {
        const auto is_text = [](const json & part) {
            return json_value(part, "type", std::string()) == "text" && part.contains("text") &&
                   part.at("text").is_string();
        };
        size_t words = 0;
        while (words < content.size() && is_text(content[words]) &&
               content[words].at("text").get<std::string>().rfind("<system-reminder>", 0) == 0) {
            lead_chars += content[words].at("text").get<std::string>().size();
            words++;
        }
        chars += lead_chars;
        if (words < content.size() && is_text(content[words])) {
            content[words]["text"] = text + content[words].at("text").get<std::string>();
        } else {
            content.insert(content.begin() + words, json{ { "type", "text" }, { "text", text } });
        }
    }
    if (trim_ranges != nullptr) {
        for (const auto & [off, len] : ranges) {
            trim_ranges->emplace_back(lead_chars + off, len);
        }
    }
    messages.erase(messages.begin() + first + 1);
    return chars;
}

json server_chat_convert_anthropic_to_oai(const json & body, const std::string & user_agent) {
    json oai_body;
    // the profile of the app's own tools and skills, as the version of the published prefix caches sends them
    const server_app_match app_version_texts = server_app_texts_of(user_agent, server_identifier_env::current().windows);

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    // the variants of Claude Code's system prompt and tools render as one (see chelaserver/app-versions.h)
    const bool claude_code = server_is_claude_code(system_param);
    // Claude Code's environment, from the CLI or the desktop app's Code mode (anthropic_join_environment)
    const bool claude_code_agent = server_is_claude_code_agent(system_param);
    if (claude_code) {
        server_unify_claude_code_system(system_param);
    }
    if (!system_param.is_null()) {
        std::string system_content;

        // Claude Code's billing line at the start goes in oaicompat_chat_params_parse (see chelaserver/identifiers.h).
        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    auto system_text = json_value(block, "text", std::string());
                    system_content += system_text;
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
        });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back(block);
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                        });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                        });
                    }
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                    });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    std::string result_text;
                    if (result_content.is_string()) {
                        result_text = result_content.get<std::string>();
                    } else if (result_content.is_array()) {
                        for (const auto & c : result_content) {
                            const std::string c_type = json_value(c, "type", std::string());
                            if (c_type == "text") {
                                result_text += json_value(c, "text", std::string());
                            } else if (c_type == "tool_reference" && c.contains("tool_name") &&
                                       c.at("tool_name").is_string()) {
                                // Claude Code's ToolSearch answers with the deferred tools it found, whose definitions
                                // the next request brings among its tools; a line names each, so the model sees what
                                // the search found whatever its template does with other parts
                                result_text += "Tool reference: " + c.at("tool_name").dump() + "\n";
                            }
                        }
                    }

                    tool_results.push_back({
                        {"role", "tool"},
                        {"tool_call_id", tool_use_id},
                        {"content", result_text}
                    });
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = {{"role", role}};
                if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    // Convert tools
    json oai_tools;
    // the tools of the user's own MCP servers, with their server (responses_context_tools_text)
    std::vector<std::pair<std::string, json>> context_tools;
    std::vector<std::string> unmatched_tools;
    if (body.contains("tools") && body.at("tools").is_array()) {
        oai_tools = json::array();
        for (json tool : body.at("tools")) {
            if (claude_code) {
                server_unify_claude_code_tool(tool);
            }
            const std::string name = json_value(tool, "name", std::string());
            const size_t sep = name.rfind("mcp__", 0) == 0 ? name.find("__", 5) : std::string::npos;
            const bool user_mcp = sep != std::string::npos && !server_claude_mcp_server_app_has(name.substr(5, sep - 5));
            if (app_version_texts && !user_mcp) {
                if (!server_app_texts_tool(app_version_texts, tool)) {
                    unmatched_tools.push_back(name);
                }
            }
            oai_tools.push_back({
                {"type", "function"},
                {"function", {
                    {"name", name},
                    {"description", json_value(tool, "description", std::string())},
                    {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                }}
            });
            if (user_mcp) {
                context_tools.emplace_back(name.substr(0, sep), oai_tools.back());
            }
        }
    }
    // The tools of the user's own MCP servers go, as text, between the environment block and the user's words, past
    // the state the server keeps where the context ends, so a user with servers of their own shares the context with
    // one without (as the Responses conversion offers them at the end of the user's context); the template leaves them
    // out (SERVER_CONTEXT_TOOLS), and the request keeps them for the grammar and the parser. Without the block, or with
    // no other tool for the template to offer, they stay with the others.
    std::string context_tools_text;
    if (!context_tools.empty() && context_tools.size() < oai_tools.size()) {
        std::stable_sort(context_tools.begin(), context_tools.end(),
                         [](const auto & a, const auto & b) { return a.first < b.first; });
        context_tools_text = responses_context_tools_text(context_tools, "a shell");
    }

    bool working_directories_as_is = false;
    std::vector<std::pair<size_t, size_t>> first_user_trim_ranges;
    const size_t first_user_context_chars =
        anthropic_join_environment(oai_messages, &working_directories_as_is, context_tools_text, claude_code_agent,
                                   app_version_texts, &first_user_trim_ranges);
    anthropic_demote_mid_conversation_system_messages(oai_messages);
    oai_body["messages"] = oai_messages;
    if (first_user_context_chars > 0) {
        // read and removed by oaicompat_chat_params_parse
        oai_body[SERVER_FIRST_USER_CONTEXT_CHARS] = first_user_context_chars;
        if (!first_user_trim_ranges.empty()) {
            json ranges = json::array();
            for (const auto & [off, len] : first_user_trim_ranges) {
                ranges.push_back(json::array({ off, len }));
            }
            oai_body[SERVER_FIRST_USER_TRIM_RANGES] = std::move(ranges);
        }
        if (working_directories_as_is) {
            oai_body[SERVER_WORKING_DIRECTORIES_AS_IS] = true;
        }
        if (!context_tools_text.empty()) {
            json names = json::array();
            for (const auto & [server, tool] : context_tools) {
                names.push_back(tool.at("function").at("name"));
            }
            oai_body[SERVER_CONTEXT_TOOLS] = std::move(names);
        }
    }

    if (!oai_tools.is_null()) {
        oai_body["tools"] = oai_tools;
        const auto & canonical_order = server_app_texts_tool_order(app_version_texts);
        if (!canonical_order.empty()) {
            oai_body[SERVER_CANONICAL_TOOLS] = canonical_order;
            if (!unmatched_tools.empty()) {
                oai_body[SERVER_UNMATCHED_TOOLS] = unmatched_tools;
            }
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "any" || type == "tool") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs"}) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Anthropic's thinking becomes reasoning_effort, which is fitted to what the chat template offers, as on every
    // route: "enabled" or "adaptive" thinks at output_config.effort where it names one, else as the template does by
    // default ("on"); "disabled", or no thinking at all, is "none", as in Anthropic's API, where a request thinks only
    // when it asks to. Claude Code turns thinking off that way for a model it does not know, keeping
    // output_config.effort. A budget stays a budget.
    const json thinking = json_value(body, "thinking", json::object());
    const std::string thinking_type = thinking.is_object() ? json_value(thinking, "type", std::string()) : std::string();
    if (thinking_type == "enabled") {
        int budget_tokens = json_value(thinking, "budget_tokens", 10000);
        oai_body["thinking_budget_tokens"] = budget_tokens;
    }
    if (thinking_type.empty() || thinking_type == "disabled") {
        oai_body["reasoning_effort"] = "none";
    } else if (thinking_type == "enabled" || thinking_type == "adaptive") {
        const json output_config = json_value(body, "output_config", json::object());
        const std::string effort = output_config.is_object() ? json_value(output_config, "effort", std::string()) : std::string();
        oai_body["reasoning_effort"] = effort.empty() ? "on" : effort;
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    return oai_body;
}

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const common_chat_templates * tmpls,
        const std::map<std::string, uploaded_file> & in_files,
        std::vector<raw_buffer> & out_files) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second.data);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt          = json_value(inp_body, "prompt", std::string());
    std::string language        = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    const common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls);
    if (prompt.empty()) {
        prompt = preset.user;
    }
    if (!language.empty()) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    prompt += get_media_marker();

    json messages = json::array();
    if (!preset.system.empty()) {
        messages.push_back({{"role", "system"}, {"content", preset.system}});
    }
    messages.push_back({{"role", "user"}, {"content", prompt}});

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = messages;

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}
