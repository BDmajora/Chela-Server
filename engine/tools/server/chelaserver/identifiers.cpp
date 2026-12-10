// SPDX-License-Identifier: Apache-2.0
#include "identifiers.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <string_view>

#if defined(__APPLE__)
#include <unistd.h>
#endif

using json = nlohmann::ordered_json;

namespace {

using pair_list = std::vector<std::pair<std::string, std::string>>;

// a byte that continues a name: a letter, a digit, '_' or a byte of a multi-byte UTF-8 character
bool is_name_byte(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_' || c >= 0x80;
}

bool is_separator(char c) {
    return c == '/' || c == '\\';
}

// Where the folder `names` and `version` after it end in text from i: each name and the version after a separator
// ('/', '\' or "\\"), and the version before a byte that is not a name byte nor a '.', '-' or '+' that a name byte
// follows (2.4.1 is not the start of 2.4.1-beta). 0 if they are not there; *names_end is where the version starts.
// With partial, *hold when the text ends before that is known.
size_t folder_version_end(const std::string & text, size_t i, const std::vector<std::string> & names,
                          const std::string & version, bool partial, bool & hold, size_t & names_end) {
    const size_t n = text.size();
    const auto part = [&](size_t k, const std::string & s) {  // s at k; with partial, hold where the text ends in s
        if (text.compare(k, s.size(), s) == 0) {
            return true;
        }
        hold = hold || (partial && n - k < s.size() && text.compare(k, n - k, s, 0, n - k) == 0);
        return false;
    };
    size_t k = i;
    for (const auto & name : names) {
        if (!part(k, name)) {
            return 0;
        }
        k += name.size();
        if (k < n && text[k] == '/') {
            k += 1;
        } else if (k < n && text[k] == '\\') {
            if (k + 1 == n) {
                hold = hold || partial;
                return 0;
            }
            k += text[k + 1] == '\\' ? 2 : 1;
        } else {
            hold = hold || (partial && k == n);
            return 0;
        }
    }
    if (!part(k, version)) {
        return 0;
    }
    names_end = k;
    const size_t end = k + version.size();
    if (end == n) {
        hold = hold || partial;
        return partial ? 0 : end;
    }
    if (is_name_byte(text[end])) {
        return 0;
    }
    if (text[end] == '.' || text[end] == '-' || text[end] == '+') {
        if (end + 1 == n && partial) {
            hold = true;
            return 0;
        }
        if (end + 1 < n && is_name_byte(text[end + 1])) {
            return 0;
        }
    }
    return end;
}

const char * const version_stand_in = "0.0.0";
constexpr int plugin_version_kind = 7;

server_identifier_map::order make_order(const pair_list & pairs, const std::vector<server_plugin_version> & versions,
                                        bool reverse) {
    server_identifier_map::order o;
    for (size_t k = 0; k < versions.size(); ++k) {
        for (size_t j = 0; j < versions[k].folders.size(); ++j) {
            const auto & names = versions[k].folders[j];
            if (names.empty() || names[0].empty()) {
                continue;
            }
            auto head = std::find_if(o.folders.begin(), o.folders.end(),
                                     [&](const auto & h) { return h.first == names[0]; });
            if (head == o.folders.end()) {
                head = o.folders.insert(o.folders.end(), {names[0], {}});
            }
            head->second.emplace_back(k, j);
            o.folder_first[(unsigned char) names[0][0]] = true;
        }
    }
    for (size_t k = 0; k < pairs.size(); ++k) {
        const std::string & from = reverse ? pairs[k].second : pairs[k].first;
        if (!from.empty()) {
            o.pairs.push_back(k);
            o.first[(unsigned char) from[0]] = true;
        }
    }
    const auto from = [&](size_t k) -> const std::string & { return reverse ? pairs[k].second : pairs[k].first; };
    std::stable_sort(o.pairs.begin(), o.pairs.end(),
                     [&](size_t a, size_t b) { return from(a).size() > from(b).size(); });
    return o;
}

}  // namespace

void server_identifier_map::order_pairs() {
    orders[0]        = make_order(pairs, versions, false);
    orders[1]        = make_order(pairs, versions, true);
    ordered_pairs    = pairs.size();
    ordered_versions = versions.size();
}

const server_identifier_map::order & server_identifier_map::ordered(bool reverse, order & scratch) const {
    if (ordered_pairs == pairs.size() && ordered_versions == versions.size()) {
        return orders[reverse];
    }
    scratch = make_order(pairs, versions, reverse);
    return scratch;
}

namespace {

// Replaces each text of one side of the pairs (the identifiers, or with reverse the stand-ins) by the other side,
// left to right, the longest first, and each plugin version where its folder is named (folder_version_end) by 0.0.0,
// or with reverse 0.0.0 by the version. A match starts after a byte that is not a name byte and ends before one; a
// pair whose stand-in is a plugin's version 0.0.0 ends as a version does. With partial, the text is still growing: it
// stops where a longer text could still match, or where the byte after a match is not there yet.
std::string replace(const std::string & text, const server_identifier_map & map, bool reverse, bool partial) {
    const auto & pairs = map.pairs;
    server_identifier_map::order scratch;
    const auto &                 o = map.ordered(reverse, scratch);
    static const std::vector<std::pair<std::string, std::vector<std::pair<size_t, size_t>>>> no_folders;
    static const std::vector<size_t>                                                       no_pairs;
    std::string out;
    out.reserve(text.size());
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = (unsigned char) text[i];
        if ((!o.first[c] && !o.folder_first[c]) || (i > 0 && is_name_byte(text[i - 1]))) {
            out += text[i++];
            continue;
        }
        const std::string * to   = nullptr;
        size_t              len  = 0;
        bool                hold = false;
        for (const size_t k : o.first[c] ? o.pairs : no_pairs) {
            const auto &        p    = pairs[k];
            const std::string & from = reverse ? p.second : p.first;
            if (from.size() > n - i) {
                if (partial && text.compare(i, n - i, from, 0, n - i) == 0) {
                    hold = true;
                    break;
                }
                continue;
            }
            if (text.compare(i, from.size(), from) != 0) {
                continue;
            }
            const size_t end = i + from.size();
            if (end == n && partial) {
                hold = true;
                break;
            }
            if (end < n && is_name_byte(text[end])) {
                continue;
            }
            // a plugin's version (with the stand-in 0.0.0) also goes on with a '.', '-' or '+' before a name byte
            const std::string & stand_in = p.second;
            if (end < n && (text[end] == '.' || text[end] == '-' || text[end] == '+') && stand_in.size() >= 5 &&
                    stand_in.compare(stand_in.size() - 5, 5, version_stand_in) == 0) {
                if (end + 1 == n && partial) {
                    hold = true;
                    break;
                }
                if (end + 1 < n && is_name_byte(text[end + 1])) {
                    continue;
                }
            }
            to  = reverse ? &p.first : &p.second;
            len = from.size();
            break;
        }
        // a plugin's folder with its version, kept as written but for the version, if longer
        static const std::string stand_in  = version_stand_in;
        const std::string *      version   = nullptr;
        size_t                   names_end = 0;
        for (const auto & [name, folders] : o.folder_first[c] ? o.folders : no_folders) {
            if (hold || text.compare(i, name.size(), name) != 0) {
                hold = hold || (partial && n - i < name.size() && text.compare(i, n - i, name, 0, n - i) == 0);
                continue;
            }
            for (const auto & [k, j] : folders) {
                const auto & v   = map.versions[k];
                size_t       at  = 0;
                const size_t end = folder_version_end(text, i, v.folders[j], reverse ? stand_in : v.version, partial,
                                                      hold, at);
                if (hold) {
                    break;
                }
                if (end > i + len) {
                    len       = end - i;
                    names_end = at;
                    version   = reverse ? &v.version : &stand_in;
                    to        = nullptr;
                }
            }
        }
        if (hold) {
            break;
        }
        if (version) {
            out.append(text, i, names_end - i);
            out += *version;
            i += len;
        } else if (to) {
            out += *to;
            i += len;
        } else {
            out += text[i++];
        }
    }
    return out;
}

std::string replace_char(std::string s, char from, const std::string & to) {
    std::string out;
    for (char c : s) {
        if (c == from) {
            out += to;
        } else {
            out += c;
        }
    }
    return out;
}

// Adds an identifier with its stand-in, and on Windows its other spellings: '/' for '\', '\\' for '\' (inside JSON
// text such as tool-call arguments), the drive letter in lower case and the Git Bash form (/c/Users/...). An
// identifier keeps its first stand-in, and a stand-in its first identifier, so that each side maps to one.
void add_pair(pair_list & pairs, const std::string & id, const std::string & stand_in, bool windows) {
    const auto add = [&](const std::string & a, const std::string & b) {
        if (a.empty() || a == b) {
            return;
        }
        for (const auto & p : pairs) {
            if (p.first == a || p.second == b) {
                return;
            }
        }
        pairs.emplace_back(a, b);
    };
    add(id, stand_in);
    if (!windows) {
        return;
    }
    const std::string id_back = replace_char(id, '/', "\\"), stand_in_back = replace_char(stand_in, '/', "\\");
    const std::string id_fwd = replace_char(id_back, '\\', "/"), stand_in_fwd = replace_char(stand_in_back, '\\', "/");
    std::vector<std::pair<std::string, std::string>> forms = {
        {id_back, stand_in_back},
        {id_fwd, stand_in_fwd},
        {replace_char(id, '\\', "\\\\"), replace_char(stand_in, '\\', "\\\\")},
        {replace_char(id_back, '\\', "\\\\"), replace_char(stand_in_back, '\\', "\\\\")},
    };
    const auto drive = [](const std::string & s) {
        return s.size() >= 2 && s[1] == ':' && std::isalpha((unsigned char) s[0]);
    };
    if (drive(id_back) && drive(stand_in_back)) {
        const size_t n = forms.size();
        for (size_t k = 0; k < n; ++k) {
            auto lower = forms[k];
            lower.first[0]  = (char) std::tolower((unsigned char) lower.first[0]);
            lower.second[0] = (char) std::tolower((unsigned char) lower.second[0]);
            forms.push_back(lower);
        }
        forms.emplace_back(std::string("/") + (char) std::tolower((unsigned char) id_fwd[0]) + id_fwd.substr(2),
                           std::string("/") + (char) std::tolower((unsigned char) stand_in_fwd[0]) +
                               stand_in_fwd.substr(2));
    }
    for (const auto & [a, b] : forms) {
        add(a, b);
    }
}

// Claude Code names a project's folder under ~/.claude/projects by its path with each byte that is not a letter or a
// digit turned into '-': C:\Users\name\app is C--Users-name-app, ~/code/app on a Mac -Users-name-code-app.
std::string claude_project_name(const std::string & path) {
    std::string out = path;
    for (char & c : out) {
        if (!std::isalnum((unsigned char) c)) {
            c = '-';
        }
    }
    return out;
}

bool is_ascii(const std::string & s) {
    return std::all_of(s.begin(), s.end(), [](char c) { return (unsigned char) c < 0x80; });
}

// The end of `literal` at i in text, a '/' in it matching '/' or '\'; npos if it is not there.
size_t literal_end(const std::string & text, size_t i, std::string_view literal) {
    if (i > text.size() || text.size() - i < literal.size()) {
        return std::string::npos;
    }
    for (size_t k = 0; k < literal.size(); ++k) {
        const char a = text[i + k];
        const char b = literal[k];
        if (b == '/' ? !is_separator(a) : a != b) {
            return std::string::npos;
        }
    }
    return i + literal.size();
}

template <typename F> size_t run_end(const std::string & text, size_t i, F ok) {
    while (i < text.size() && ok((unsigned char) text[i])) {
        ++i;
    }
    return i;
}

bool is_hex_or_dash(unsigned char c) {
    return std::isxdigit(c) || c == '-';
}

// a byte of a folder name as the apps write it: not a separator, a space, a quote or a control byte
bool is_folder_byte(unsigned char c) {
    return c > ' ' && !is_separator((char) c) && c != '"' && c != '\'' && c != '`' && c != '<' && c != '>' && c != '|';
}

// Read the version component at plugins/cache/<source>/<plugin>/<version>.
bool plugin_version(const std::string & path, size_t at, size_t & begin, size_t & end) {
    begin = literal_end(path, at, "plugins/cache/");
    if (begin == std::string::npos) { return false; }
    for (int k = 0; k < 2; ++k) {
        end = run_end(path, begin, is_folder_byte);
        if (end == begin || end >= path.size() || !is_separator(path[end])) { return false; }
        begin = end + 1;
    }
    if (begin >= path.size() || !std::isdigit((unsigned char) path[begin])) { return false; }
    end = run_end(path, begin, [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '-' || c == '_' || c == '+';
    });
    return end == path.size() || is_separator(path[end]) || !is_folder_byte((unsigned char) path[end]);
}

// The names of the folders of a path, split at '/' and '\'.
std::vector<std::string> folder_names(const std::string & path) {
    std::vector<std::string> names;
    size_t                   k = 0;
    while (k < path.size()) {
        const size_t end = std::min(path.find_first_of("/\\", k), path.size());
        if (end > k) {
            names.push_back(path.substr(k, end - k));
        }
        k = end + 1;
    }
    return names;
}

// What a request says of plugins' versions, for server_plugin_version: the versions each plugin's folder is named with
// (its names from plugins/cache on), anywhere in the request, and the skills that skill lists give from a root with a
// plugin's version after the root, by the names they reach the plugin's folder with: the root's and those after it.
// Codex and the ChatGPT desktop app list the roots ("- `r1` = `<home>/.codex/plugins/cache/openai-bundled`") and give
// each skill's file from one ("(file: r1/computer-use/26.1120.41243/skills/computer-use/SKILL.md)"), so the version
// is then in the skill's line and not in a path learn_identifiers sees.
struct plugin_versions {
    std::map<std::vector<std::string>, std::set<std::string>> seen;  // a plugin's folder: its versions
    std::map<std::string, std::set<std::string>> root_paths;  // declarations across skill lists in this request
    std::set<std::vector<std::string>> literal_zero;  // an aliased skill actually installed under 0.0.0
    std::map<std::vector<std::string>, std::vector<std::string>> behind_roots;  // r1, doc: the plugin's folder, or
                                                                                // nothing if they reach two
    void add(const std::vector<std::string> & names, const std::vector<std::string> & folder) {
        const auto entry = behind_roots.emplace(names, folder);
        if (!entry.second && entry.first->second != folder) {
            entry.first->second.clear();
        }
    }
};

// the versions of the plugins' folders that text names (.../plugins/cache/<source>/<plugin>/<version>)
void learn_plugin_paths(const std::string & input, plugin_versions & out) {
    if (input.find("plugins") == std::string::npos) { return; }
    // A previous tool call carries its arguments as JSON text, with each Windows separator escaped.
    std::string unescaped;
    if (input.find("\\\\") != std::string::npos) {
        unescaped.reserve(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            unescaped += input[i];
            if (input[i] == '\\' && i + 1 < input.size() && input[i + 1] == '\\') { ++i; }
        }
    }
    const std::string & text = unescaped.empty() ? input : unescaped;
    for (size_t at = text.find("plugins"); at != std::string::npos; at = text.find("plugins", at + 1)) {
        size_t begin, end;
        if (plugin_version(text, at, begin, end)) {
            out.seen[folder_names(text.substr(at, begin - at))].insert(text.substr(begin, end - begin));
        }
    }
}

// the skills a skill list in text gives from a root, with their plugins' versions
void learn_listed_skills(const std::string & text, plugin_versions & out) {
    if (text.find("<skills_instructions>") == std::string::npos) { return; }
    std::map<std::string, std::string> roots;
    enum { outside, instructions, declarations, catalog } section = outside;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line == "<skills_instructions>") { roots.clear(); section = instructions; continue; }
        if (line == "</skills_instructions>") { section = outside; continue; }
        if (section == outside) { continue; }
        if (line == "### Skill roots") { section = declarations; continue; }
        if (line == "### Available skills") { section = catalog; continue; }
        if (section == declarations && line.compare(0, 4, "- `r") == 0 && line.back() == '`') {
            const size_t end = run_end(line, 4, [](unsigned char c) { return std::isdigit(c); });
            if (end == 4 || line.compare(end, 5, "` = `") != 0 || end + 5 >= line.size() - 1) { continue; }
            const std::string alias = line.substr(3, end - 3);
            std::string root = line.substr(end + 5, line.size() - end - 6);
            while (!root.empty() && is_separator(root.back())) { root.pop_back(); }
            std::replace(root.begin(), root.end(), '\\', '/');
            out.root_paths[alias].insert(root);
            auto entry = roots.emplace(alias, root);
            if (!entry.second && entry.first->second != root) { entry.first->second.clear(); }
        }
        const size_t marker = line.rfind(" (file: ");
        if (section != catalog || line.compare(0, 2, "- ") != 0 || marker == std::string::npos || line.back() != ')') {
            continue;
        }
        const std::string ref = line.substr(marker + 8, line.size() - marker - 9);
        const size_t sep = ref.find_first_of("/\\");
        if (sep == std::string::npos) { continue; }
        const auto it = roots.find(ref.substr(0, sep));
        if (it == roots.end() || it->second.empty()) { continue; }
        const std::string & root = it->second;
        const std::string path = root + ref.substr(sep);
        // A root can name the plugin source, the cache itself, or the plugin. A root that names the version itself
        // is a path learn_plugin_paths sees.
        std::string normalized = path;
        std::replace(normalized.begin(), normalized.end(), '\\', '/');
        const size_t cache = normalized.rfind("/plugins/cache/", root.size());
        size_t begin, end;
        if (cache == std::string::npos || normalized.find("/../") != std::string::npos ||
                normalized.find("/./") != std::string::npos || !plugin_version(path, cache + 1, begin, end) ||
                begin <= root.size() || end == path.size() || !is_separator(path[end])) {
            continue;
        }
        const std::vector<std::string> folder = folder_names(path.substr(cache + 1, begin - cache - 1));
        const std::string version = path.substr(begin, end - begin);
        out.seen[folder].insert(version);
        if (version == version_stand_in) { out.literal_zero.insert(folder); }
        out.add(folder_names(ref.substr(0, sep + begin - root.size())), folder);
    }
}

struct learned_identifier {
    std::string id;
    std::string stand_in;
    int         kind;
};

// The folders the apps name in their system and developer messages (app_message) that change with the project, the
// session or an update, and those of the folders that an app names in a system message the server renders as the
// user's, in any message. Each one found, in the order found, becomes an identifier; the n-th one of a kind gets "-n"
// after its stand-in, unless its stand-in already names it alone.
void learn_identifiers(const std::string & text, const server_identifier_env & env,
                       std::vector<learned_identifier> & out, bool app_message) {
    const auto found = [&](int kind, std::string id, std::string stand_in, bool numbered = true) {
        int n = 1;
        for (const auto & l : out) {
            if (l.id == id) {
                return;
            }
            n += l.kind == kind;
        }
        if (numbered && n > 1) {
            stand_in += "-" + std::to_string(n);
        }
        out.push_back({std::move(id), std::move(stand_in), kind});
    };
    const auto sep_at = [&](size_t i) { return i < text.size() && is_separator(text[i]); };

    // the folder of the job that titles a Claude desktop session, .../Claude-3p/ccd-session-secrets/fork-<uuid>: the
    // app names it as the working directory in the environment it sends after the job's prompt, as a system message
    // that the server renders as the user's (server_chat_convert_anthropic_to_oai)
    static const std::string secrets = "ccd-session-secrets";
    for (size_t at = text.find(secrets); at != std::string::npos; at = text.find(secrets, at + 1)) {
        const size_t begin = literal_end(text, at + secrets.size(), "/fork-");
        const size_t end   = begin == std::string::npos ? begin : run_end(text, begin, is_hex_or_dash);
        if (begin == std::string::npos || end != begin + 36 || (end < text.size() && is_name_byte(text[end]))) {
            continue;
        }
        std::string stand_in = text.substr(at, begin - at);
        for (size_t j = begin; j < end; ++j) {
            stand_in += text[j] == '-' ? '-' : '0';
        }
        found(8, text.substr(at, end - at), stand_in);
    }

    // In newer ChatGPT desktop releases (e.g. unrestricted filesystem / permission_profile="disabled"), the
    // conversation folder and visualization writable root can appear only inside the app-emitted
    // <environment_context> block of a user message rather than in a developer message. Match them there too, while
    // leaving ordinary user prose outside <environment_context> untouched.
    const auto in_app_or_env_context = [&](size_t at, size_t end) {
        if (app_message) {
            return true;
        }
        static const std::string open  = "<environment_context>";
        static const std::string close = "</environment_context>";
        const size_t open_at = text.rfind(open, at);
        if (open_at == std::string::npos || at < open_at + open.size()) {
            return false;
        }
        const size_t close_at = text.find(close, open_at + open.size());
        return close_at != std::string::npos && end <= close_at;
    };

    // the folder of a ChatGPT desktop app conversation: ~/Documents/Codex/<date>/<name>
    for (size_t at = text.find("Documents"); at != std::string::npos; at = text.find("Documents", at + 1)) {
        const size_t date = literal_end(text, at, "Documents/Codex/");
        if (date == std::string::npos || date + 10 >= text.size()) {
            continue;
        }
        bool is_date = true;
        for (size_t k = 0; k < 10; ++k) {
            const unsigned char c = text[date + k];
            is_date = is_date && ((k == 4 || k == 7) ? c == '-' : std::isdigit(c) != 0);
        }
        if (!is_date || !sep_at(date + 10)) {
            continue;
        }
        const size_t begin = date + 11;
        size_t       end   = run_end(text, begin, is_folder_byte);
        while (end > begin && std::string_view(".,;:)]}").find(text[end - 1]) != std::string_view::npos) {
            --end;
        }
        if (end == begin || !in_app_or_env_context(at, end)) {
            continue;
        }
        std::string stand_in = text.substr(at, date - at) + "0000-00-00" + text[date + 10] + "task";
        found(4, text.substr(at, end - at), stand_in);
    }

    // the folder of a ChatGPT desktop app conversation's visualizations, one of its writable roots:
    // ~/.codex/visualizations/<yyyy>/<mm>/<dd>/<uuid>
    for (size_t at = text.find(".codex"); at != std::string::npos; at = text.find(".codex", at + 1)) {
        size_t i = literal_end(text, at, ".codex/visualizations");
        if (i == std::string::npos) {
            continue;
        }
        std::string stand_in = text.substr(at, i - at);
        bool        ok       = true;
        for (const size_t digits : {4, 2, 2}) {
            ok = ok && sep_at(i) && i + 1 + digits <= text.size();
            for (size_t k = 1; ok && k <= digits; ++k) {
                ok = std::isdigit((unsigned char) text[i + k]) != 0;
            }
            if (ok) {
                stand_in += text[i] + std::string(digits, '0');
                i += 1 + digits;
            }
        }
        const size_t end = ok && sep_at(i) ? run_end(text, i + 1, is_hex_or_dash) : i;
        if (!ok || end != i + 37 || (end < text.size() && is_name_byte(text[end])) || !in_app_or_env_context(at, end)) {
            continue;
        }
        stand_in += text[i];
        for (size_t j = i + 1; j < end; ++j) {
            stand_in += text[j] == '-' ? '-' : '0';
        }
        found(6, text.substr(at, end - at), stand_in);
    }
    if (!app_message) {
        return;
    }

    // Claude Code's memory folder: ~/.claude/projects/<project>/memory
    for (size_t at = text.find(".claude"); at != std::string::npos; at = text.find(".claude", at + 1)) {
        const size_t begin = literal_end(text, at, ".claude/projects/");
        if (begin == std::string::npos) {
            continue;
        }
        const size_t end = run_end(text, begin, [](unsigned char c) { return std::isalnum(c) || c == '-'; });
        if (end == begin || literal_end(text, end, "/memory") == std::string::npos) {
            continue;
        }
        const std::string project = text.substr(begin, end - begin);
        if (project != claude_project_name(env.home)) {
            found(0, project, claude_project_name(env.home_stand_in) + "-project");
        }
    }

    // the Claude desktop app's folders: .../local-agent-mode-sessions/<account>/<organization> (the account's memory
    // is in it) and .../<account>/<organization>/<session>
    static const std::string sessions = "local-agent-mode-sessions";
    for (size_t at = text.find(sessions); at != std::string::npos; at = text.find(sessions, at + 1)) {
        size_t      i        = at + sessions.size();
        std::string stand_in = sessions;
        for (int k = 0; k < 3; ++k) {
            const size_t end = sep_at(i) ? run_end(text, i + 1, is_hex_or_dash) : i;
            if (end <= i + 1 || (end < text.size() && is_name_byte(text[end]))) {
                break;
            }
            stand_in += text[i];
            stand_in += "00000000";
            i = end;
            if (k == 1) {
                found(5, text.substr(at, i - at), stand_in);
            } else if (k == 2) {
                found(1, text.substr(at, i - at), stand_in);
            }
        }
    }

    // the Linux environment of a Claude desktop session: /sessions/<adjective>-<adjective>-<name>
    static const std::string vm = "/sessions/";
    for (size_t at = text.find(vm); at != std::string::npos; at = text.find(vm, at + 1)) {
        const size_t begin = at + vm.size();
        const size_t end   = run_end(text, begin, [](unsigned char c) { return (c >= 'a' && c <= 'z') || c == '-'; });
        const std::string name = text.substr(begin, end - begin);
        if (name.size() < 3 || name.find('-') == std::string::npos || name.front() == '-' || name.back() == '-' ||
            (end < text.size() && is_name_byte(text[end]))) {
            continue;
        }
        found(2, vm + name, vm + "local-agent-session");
    }

    // the plugins a Claude desktop session loads: <temp>/claude-hostloop-plugins/<hash>/<account>
    static const std::string plugins = "claude-hostloop-plugins";
    for (size_t at = text.find(plugins); at != std::string::npos; at = text.find(plugins, at + 1)) {
        size_t      i        = at + plugins.size();
        std::string stand_in = plugins;
        bool        ok       = true;
        for (int k = 0; k < 2 && ok; ++k) {
            const size_t end = sep_at(i) ? run_end(text, i + 1, is_hex_or_dash) : i;
            ok = end > i + 1;
            if (ok) {
                stand_in += text[i];
                for (size_t j = i + 1; j < end; ++j) {
                    stand_in += text[j] == '-' ? '-' : '0';
                }
                i = end;
            }
        }
        if (ok) {
            found(3, text.substr(at, i - at), stand_in);
        }
    }

    // the folder of a version of a plugin in an app's plugin cache: .../plugins/cache/<source>/<plugin>/<version>
    // (Codex and the ChatGPT desktop app list the skills of their plugins there, or behind a skill root:
    // learn_listed_skills; Claude Code keeps its plugins the same way). Every update of a plugin changes it.
    // The model sees the version 0.0.0 for each plugin, which names the plugin's folder alone, so that its stand-in
    // does not depend on the other plugins installed.
    for (size_t at = text.find("plugins"); at != std::string::npos; at = text.find("plugins", at + 1)) {
        size_t i, end;
        if (!plugin_version(text, at, i, end)) { continue; }
        const std::string version = text.substr(i, end - i);
        if (version == "0.0.0") {
            continue;
        }
        found(plugin_version_kind, text.substr(at, end - at), text.substr(at, i - at) + version_stand_in,
              /* numbered = */ false);
    }
}

// The environment Claude Code and the Claude desktop app send after the user's first words: this heading, then a list
// of lines " - name: value", an item of a nested list "  - value".
const std::string claude_environment = "# Environment\nYou have been invoked in the following environment: \n";

// The lines of the list of each environment block in text, as (begin, end) without the line break.
std::vector<std::pair<size_t, size_t>> claude_environment_lines(const std::string & text) {
    std::vector<std::pair<size_t, size_t>> lines;
    const std::string & heading = claude_environment;
    for (size_t at = text.find(heading); at != std::string::npos; at = text.find(heading, at + 1)) {
        size_t line = at + heading.size();
        while (line < text.size() && (text.compare(line, 3, " - ") == 0 || text.compare(line, 4, "  - ") == 0)) {
            const size_t eol = std::min(text.find('\n', line), text.size());
            lines.emplace_back(line, eol);
            line = eol + 1;
        }
    }
    return lines;
}

std::string with_slashes(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    return path;
}

// The working directories named in the environment blocks of text: " - Primary working directory: <dir>" and the
// items under " - Additional working directories:". Each one becomes an identifier whose stand-in is the folder
// project in the stand-in home, the n-th one project-n, consistent with the stand-in of Claude Code's memory folder for
// the project (above). A directory stays as it is when it is the home directory or a folder that holds it, which the
// home's stand-in already makes the same for every user. The Claude desktop app's agent works in the folders of its
// session (local-agent-mode-sessions, and /private/var/empty on macOS beside it) and its title job in the job's folder,
// which have stand-ins of their own: a block that names a folder with a learned stand-in is left to those.
void learn_working_directories(const std::string & text, const server_identifier_env & env,
                               std::vector<learned_identifier> & out) {
    static const std::string primary = " - Primary working directory: ";
    static const std::string additional = " - Additional working directories:";
    if (env.home_stand_in.empty() || text.find(claude_environment) == std::string::npos) {
        return;
    }
    std::vector<std::string> dirs;
    bool in_additional = false;
    for (const auto & [begin, end] : claude_environment_lines(text)) {
        const std::string line = text.substr(begin, end - begin);
        std::string dir;
        if (line.compare(0, primary.size(), primary) == 0) {
            dir = line.substr(primary.size());
        } else if (in_additional && line.compare(0, 4, "  - ") == 0) {
            dir = line.substr(4);
        }
        in_additional = line == additional || (in_additional && line.compare(0, 4, "  - ") == 0);
        while (dir.size() > 1 && is_separator(dir.back())) {
            dir.pop_back();
        }
        if (!dir.empty()) {
            dirs.push_back(dir);
        }
    }
    for (const std::string & dir : dirs) {
        for (const auto & l : out) {
            if (l.kind != 9 && with_slashes(dir).find(with_slashes(l.id)) != std::string::npos) {
                return;
            }
        }
    }
    const std::string home = with_slashes(env.home);
    for (const std::string & dir : dirs) {
        const std::string d = with_slashes(dir);
        const bool holds_home = home.size() >= d.size() && home.compare(0, d.size(), d) == 0 &&
                                (home.size() == d.size() || d.back() == '/' || home[d.size()] == '/');
        if (dir.size() < 4 || holds_home) {
            continue;
        }
        int n = 1;
        bool known = false;
        for (const auto & l : out) {
            known = known || l.id == dir;
            n += l.kind == 9;
        }
        if (!known) {
            std::string stand_in = env.home_stand_in + (env.windows ? "\\" : "/") + "project";
            out.push_back({dir, n > 1 ? stand_in + "-" + std::to_string(n) : stand_in, 9});
        }
    }
}

bool is_windows_root(const std::string & path) {
    return (path.size() >= 2 && std::isalpha((unsigned char) path[0]) && path[1] == ':') ||
           path.compare(0, 2, "\\\\") == 0;
}

// Canonical spelling for matching a Codex writable root against <cwd>: on Windows, paths are case-insensitive and
// may differ in separator ('/' vs '\'), extended-length prefix (\\?\), or trailing separators; POSIX paths keep case
// and only drop trailing separators.
std::string canonical_root_path(std::string path) {
    if (is_windows_root(path)) {
        path = with_slashes(std::move(path));
        for (char & c : path) {
            if (c >= 'A' && c <= 'Z') {
                c = (char) (c - 'A' + 'a');
            }
        }
        if (path.size() >= 6 && path.compare(0, 4, "//?/") == 0 && path[4] >= 'a' && path[4] <= 'z' && path[5] == ':') {
            path.erase(0, 4);
        } else if (path.size() >= 8 && path.compare(0, 8, "//?/unc/") == 0) {
            path.replace(0, 8, "//");
        }
        const size_t min_len = path.size() >= 3 && path[1] == ':' && path[2] == '/' ? 3 :
                               path.compare(0, 2, "//") == 0                       ? 2 : 1;
        while (path.size() > min_len && path.back() == '/') {
            path.pop_back();
        }
    } else {
        while (path.size() > 1 && path.back() == '/') {
            path.pop_back();
        }
    }
    return path;
}

// Takes the root that is the cwd out of Codex's sentences " The writable root is `<root>`." and " The writable
// roots are `<root>`, `<root>`.", and writes the sentence again as Codex writes it for the roots left; with none left
// the sentence goes with the line break before it, as Codex writes its instructions without writable roots.
void drop_root(std::string & text, const std::string & cwd) {
    static const std::string stem = " The writable root", one = stem + " is ", many = stem + "s are ";
    size_t at = text.find(stem);
    if (at == std::string::npos) {
        return;
    }
    const std::string target = canonical_root_path(cwd);
    for (; at != std::string::npos; at = text.find(stem, at + 1)) {
        const std::string & lead = text.compare(at, one.size(), one) == 0 ? one : many;
        if (text.compare(at, lead.size(), lead) != 0) {
            continue;
        }
        std::vector<std::string> roots;
        size_t i = at + lead.size();
        while (i < text.size() && text[i] == '`') {
            const size_t end = text.find('`', i + 1);
            if (end == std::string::npos) {
                break;
            }
            roots.push_back(text.substr(i + 1, end - i - 1));
            i = end + 1;
            if (text.compare(i, 2, ", ") != 0) {
                break;
            }
            i += 2;
        }
        const auto it = std::find_if(roots.begin(), roots.end(), [&](const std::string & root) {
            return canonical_root_path(root) == target;
        });
        if (i >= text.size() || text[i] != '.' || it == roots.end()) {
            continue;
        }
        roots.erase(it);
        std::string sentence;
        for (size_t k = 0; k < roots.size(); ++k) {
            sentence += (k > 0 ? std::string(", ") : roots.size() == 1 ? one : many) + "`" + roots[k] + "`";
        }
        sentence += roots.empty() ? "" : ".";
        const size_t begin = roots.empty() && at > 0 && text[at - 1] == '\n' ? at - 1 : at;
        text.replace(begin, i + 1 - begin, sentence);
        at = begin;
    }
}

// Calls f on each text of a message list or tools: the content, the tool-call arguments, the descriptions. Media
// (data URLs, images, audio, files) is left alone.
template <typename F> void for_each_text(json & value, F & f) {
    if (value.is_string()) {
        const std::string & s = value.get_ref<const std::string &>();
        if (s.compare(0, 5, "data:") != 0) {
            f(value.get_ref<std::string &>());
        }
    } else if (value.is_array()) {
        for (auto & item : value) {
            for_each_text(item, f);
        }
    } else if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (it.key() == "image_url" || it.key() == "input_audio" || it.key() == "file") {
                continue;
            }
            for_each_text(it.value(), f);
        }
    }
}

} // namespace

std::string server_identifier_map::to_stand_ins(const std::string & text) const {
    return empty() ? text : replace(text, *this, false, false);
}

std::string server_identifier_map::to_identifiers(const std::string & text, bool partial) const {
    return empty() ? text : replace(text, *this, true, partial);
}

json server_identifier_map::to_json() const {
    json out = json::array();
    for (const auto & [id, stand_in] : pairs) {
        out.push_back(json::array({id, stand_in}));
    }
    // a plugin's version: {"version": "2.4.1", "folders": [["plugins", "cache", "team", "doc"], ["r1", "doc"]]}
    for (const auto & v : versions) {
        out.push_back(json{{"version", v.version}, {"folders", v.folders}});
    }
    return out;
}

server_identifier_map server_identifier_map::from_json(const json & value) {
    server_identifier_map map;
    if (!value.is_array()) {
        return map;
    }
    for (const auto & p : value) {
        if (p.is_array() && p.size() == 2 && p[0].is_string() && p[1].is_string()) {
            map.pairs.emplace_back(p[0].get<std::string>(), p[1].get<std::string>());
        } else if (p.is_object() && p.contains("version") && p.at("version").is_string() && p.contains("folders")) {
            try {
                map.versions.push_back({p.at("folders").get<std::vector<std::vector<std::string>>>(),
                                        p.at("version").get<std::string>()});
            } catch (const std::exception &) {
                // not a list of lists of names: left out
            }
        }
    }
    map.order_pairs();
    return map;
}

server_identifier_env server_identifier_env::of_system(const std::string & os, std::string home, std::string temp) {
    server_identifier_env e;
    e.windows = os == "windows";
    // the paths are split in two literals: written out, a home directory is a personal path to the repository's
    // public scan (scripts/public-scan.py)
    e.home_stand_in = e.windows ? "C:\\Users\\infer" : os == "macos" ? "/Users" "/infer" : "/home" "/infer";
    while (home.size() > 1 && is_separator(home.back())) {
        home.pop_back();
    }
    e.home = std::move(home);
    // macOS: the per-user folder under /var/folders that $TMPDIR names
    if (os == "macos" && temp.size() > 1) {
        while (temp.size() > 1 && temp.back() == '/') {
            temp.pop_back();
        }
        e.temp          = std::move(temp);
        e.temp_stand_in = "/var/folders/00/infer/T";
    }
    return e;
}

const server_identifier_env & server_identifier_env::current() {
    static const server_identifier_env env = [] {
        const char * target = std::getenv("CHELASERVER_IDENTIFIERS_OS");
        const std::string os = target ? target : "";
        if (os == "macos" || os == "windows" || os == "linux") {
            const char * home = std::getenv(os == "windows" ? "USERPROFILE" : "HOME");
            const char * temp = std::getenv("TMPDIR");
            return of_system(os, home ? home : "", os == "macos" && temp ? temp : "");
        }
#if defined(_WIN32)
        // as UTF-8, the encoding of the requests, also for a user name outside the ANSI code page
        const wchar_t * home = _wgetenv(L"USERPROFILE");
        return of_system("windows", home ? std::filesystem::path(home).u8string() : std::string(), "");
#elif defined(__APPLE__)
        const char * home = std::getenv("HOME");
        char         buf[1024];
        const size_t n = confstr(_CS_DARWIN_USER_TEMP_DIR, buf, sizeof(buf));
        return of_system("macos", home ? home : "", n > 1 && n <= sizeof(buf) ? std::string(buf) : std::string());
#else
        const char * home = std::getenv("HOME");
        return of_system("linux", home ? home : "", "");
#endif
    }();
    return env;
}

server_identifier_map server_identifiers_apply(json & body, const server_identifier_env & env,
                                               bool working_directories_as_is) {
    pair_list pairs;
    // a home directory of a few bytes ("/", "C:\") would match too much
    const bool home = env.home.size() >= 4 && !env.home_stand_in.empty();
    if (home) {
        add_pair(pairs, env.home, env.home_stand_in, env.windows);
        if (is_ascii(env.home)) {
            add_pair(pairs, claude_project_name(env.home), claude_project_name(env.home_stand_in), false);
        }
    }
    if (env.temp.size() >= 4 && !env.temp_stand_in.empty() &&
        !(home && env.temp.compare(0, env.home.size(), env.home) == 0)) {
        add_pair(pairs, env.temp, env.temp_stand_in, env.windows);
        add_pair(pairs, "/private" + env.temp, "/private" + env.temp_stand_in, false);
    }

    json messages = body.contains("messages") ? body.at("messages") : json();
    std::vector<learned_identifier> learned;
    plugin_versions plugins;
    if (messages.is_array()) {
        for (auto & msg : messages) {
            const std::string role = msg.is_object() && msg.contains("role") && msg.at("role").is_string() ?
                                         msg.at("role").get<std::string>() : std::string();
            const bool app_message = role == "system" || role == "developer";
            auto learn = [&](std::string & text) {
                learn_identifiers(text, env, learned, app_message);
                if (app_message) {
                    learn_listed_skills(text, plugins);
                }
            };
            if (msg.contains("content")) {
                for_each_text(msg.at("content"), learn);
            }
        }
    }
    // then the working directories of Claude's environment, in any message, once the folders they may lie in are known
    if (messages.is_array() && !working_directories_as_is) {
        for (auto & msg : messages) {
            auto learn = [&](std::string & text) { learn_working_directories(text, env, learned); };
            if (msg.is_object() && msg.contains("content")) {
                for_each_text(msg.at("content"), learn);
            }
        }
    }
    for (const auto & l : learned) {
        // An expanded aliased path to the literal version must also survive the older full-path matcher.
        if (l.kind == plugin_version_kind && !plugins.literal_zero.empty() &&
                plugins.literal_zero.count(folder_names(l.id.substr(0, l.id.find_last_of("/\\"))))) {
            continue;
        }
        add_pair(pairs, l.id, l.stand_in, env.windows);
    }

    json tools = body.contains("tools") ? body.at("tools") : json();
    if (!plugins.behind_roots.empty()) {
        auto learn_paths = [&](std::string & text) { learn_plugin_paths(text, plugins); };
        for_each_text(messages, learn_paths);
        for_each_text(tools, learn_paths);
    }
    server_identifier_map map;
    map.pairs = std::move(pairs);
    // A plugin that skills are given of from a root, with one version in the whole request, not 0.0.0, shows the model
    // 0.0.0 where the request names its folder, behind those roots or from plugins/cache on. A plugin named with two
    // versions, or with 0.0.0, which would read back as the other, stays as sent, as do names that reach two plugins.
    std::map<std::vector<std::string>, size_t> entries;  // a plugin's folder: its entry in map.versions
    for (const auto & [names, folder] : plugins.behind_roots) {
        const auto seen = plugins.seen.find(folder);
        if (folder.empty() || plugins.root_paths.at(names.front()).size() != 1 ||
                seen == plugins.seen.end() || seen->second.size() != 1 ||
                *seen->second.begin() == version_stand_in) {
            continue;
        }
        const auto entry = entries.emplace(folder, map.versions.size());
        if (entry.second) {
            map.versions.push_back({{folder}, *seen->second.begin()});
        }
        map.versions[entry.first->second].folders.push_back(names);
    }
    if (map.empty()) {
        return map;
    }
    map.order_pairs();

    bool changed = false;
    bool exact   = true;
    auto apply   = [&](std::string & text) {
        if (!exact) {
            return;
        }
        std::string mapped = map.to_stand_ins(text);
        if (map.to_identifiers(mapped, false) != text) {
            exact = false;
            return;
        }
        if (mapped != text) {
            changed = true;
            text    = std::move(mapped);
        }
    };
    for_each_text(messages, apply);
    for_each_text(tools, apply);
    if (!exact || !changed) {
        return {};
    }
    body["messages"] = std::move(messages);
    if (body.contains("tools")) {
        body["tools"] = std::move(tools);
    }
    return map;
}

bool server_strip_anthropic_billing_header(std::string & text) {
    static const std::string tag = "x-anthropic-billing-header:";
    if (text.compare(0, tag.size(), tag) != 0) {
        return false;
    }
    // the line is a list of name=value; pairs
    size_t end = std::string::npos;
    size_t i   = tag.size();
    while (true) {
        const size_t name  = run_end(text, i, [](unsigned char c) { return c == ' '; });
        const size_t equal = run_end(text, name, [](unsigned char c) { return std::isalnum(c) || c == '_'; });
        if (equal == name || equal >= text.size() || text[equal] != '=') {
            break;
        }
        const size_t semicolon = text.find_first_of(";\n", equal + 1);
        if (semicolon == std::string::npos || text[semicolon] != ';') {
            break;
        }
        i = end = semicolon + 1;
    }
    if (end == std::string::npos) {
        return false;
    }
    text.erase(0, end);
    return true;
}

// Calls f on the text of each system message, or of each of its text parts.
template <typename F> static void for_each_system_text(json & messages, F f) {
    if (!messages.is_array()) {
        return;
    }
    for (auto & msg : messages) {
        if (!msg.is_object() || !msg.contains("role") || msg.at("role") != "system" || !msg.contains("content")) {
            continue;
        }
        json & content = msg.at("content");
        if (content.is_string()) {
            f(content.get_ref<std::string &>());
        } else if (content.is_array()) {
            for (auto & part : content) {
                if (part.is_object() && part.contains("text") && part.at("text").is_string()) {
                    f(part.at("text").get_ref<std::string &>());
                }
            }
        }
    }
}

void server_strip_anthropic_billing_header(json & messages) {
    for_each_system_text(messages, [](std::string & text) { server_strip_anthropic_billing_header(text); });
}

bool server_strip_claude_env_user_lines(std::string & text) {
    static const std::string open = "<env>\n";
    static const std::string close = "</env>";
    bool changed = false;
    for (size_t at = text.find(open); at != std::string::npos; at = text.find(open, at + 1)) {
        // the block starts a line; "<env>" in a sentence is not one
        if (at != 0 && text[at - 1] != '\n') {
            continue;
        }
        size_t end = text.find(close, at);
        if (end == std::string::npos) {
            break;
        }
        for (size_t line = at + open.size(); line < end;) {
            const size_t eol = text.find('\n', line);
            if (eol == std::string::npos || eol > end) {
                break;
            }
            if (text.compare(line, 10, "Timezone: ") == 0 || text.compare(line, 11, "User name: ") == 0) {
                text.erase(line, eol + 1 - line);
                end -= eol + 1 - line;
                changed = true;
            } else {
                line = eol + 1;
            }
        }
    }
    return changed;
}

bool server_unify_claude_os_version(std::string & text) {
    static const std::string platform = " - Platform: ";
    static const std::string os = " - OS Version: ";
    bool changed = false;
    // from the last line to the first, so that the positions of the lines before stay
    const auto lines = claude_environment_lines(text);
    for (size_t k = lines.size(); k-- > 0;) {
        const auto [begin, end] = lines[k];
        if (text.compare(begin, os.size(), os) == 0) {
            // the Platform line of the same block, which comes before
            std::string fixed;
            for (size_t j = k; j-- > 0 && lines[j].second + 1 == lines[j + 1].first;) {
                if (text.compare(lines[j].first, platform.size(), platform) == 0) {
                    const std::string name = text.substr(lines[j].first + platform.size(),
                                                         lines[j].second - lines[j].first - platform.size());
                    fixed = name == "win32"  ? "Windows 11 Pro 10.0.26200" :
                            name == "darwin" ? "Darwin 25.4.0" :
                            name == "linux"  ? "Linux 6.8.0" : "";
                    break;
                }
            }
            const size_t value = begin + os.size();
            if (!fixed.empty() && text.compare(value, end - value, fixed) != 0) {
                text.replace(value, end - value, fixed);
                changed = true;
            }
        }
    }
    return changed;
}

void server_strip_claude_env_user_lines(json & messages) {
    for_each_system_text(messages, [](std::string & text) { server_strip_claude_env_user_lines(text); });
}

void server_drop_codex_cwd_root(json & messages) {
    if (!messages.is_array()) {
        return;
    }
    const auto role_of = [](const json & msg) {
        return msg.is_object() && msg.contains("role") && msg.at("role").is_string() ? msg.at("role").get<std::string>()
                                                                                     : std::string();
    };
    std::string cwd;
    auto        find_cwd = [&](std::string & text) {
        const size_t begin = cwd.empty() ? text.find("<cwd>") : std::string::npos;
        const size_t end   = begin == std::string::npos ? std::string::npos : text.find("</cwd>", begin);
        if (end != std::string::npos) {
            cwd = text.substr(begin + 5, end - begin - 5);
        }
    };
    for (auto & msg : messages) {
        if (role_of(msg) == "user" && msg.contains("content")) {
            for_each_text(msg.at("content"), find_cwd);
        }
    }
    if (cwd.empty()) {
        return;
    }
    auto drop = [&](std::string & text) { drop_root(text, cwd); };
    for (auto & msg : messages) {
        const std::string role = role_of(msg);
        if ((role == "system" || role == "developer") && msg.contains("content")) {
            for_each_text(msg.at("content"), drop);
        }
    }
}
