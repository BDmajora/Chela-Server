#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the profile table the server uses to unify app tool and skill texts (engine/tools/server/chelaserver/app-texts.json).

Usage: scripts/app-texts.py --macos REQUEST.json... --windows REQUEST.json... [--out FILE] [--profile-id ID]

Each REQUEST.json is a request an app sent, as the server received it: {"headers": {...}, "body": {...}}. Give the
requests the published prefix caches were made from, of the version named in APPS below, on the system named by the
option. The User-Agent header says which app sent a request.

For each app, the profile holds:
- the minimum compatible version (min_version) and an optional maximum version (max_version, null for forward-open);
- the canonical rendered tool order per system (tool_order), so known tools stay in reference order and new or
  schema-changed tools move to the end;
- each known tool's schema contract digest (schema_sha256, descriptions stripped), its description, and its parameter
  descriptions by JSON pointer, including tools declared by the ChatGPT desktop app's code-mode exec;
- the descriptions of the app's own skills, keyed by name.

Texts that name a path of the computer are left out so the server's identifier stand-in mapping still sees and restores
the user's paths; the tool's schema_sha256 and safe parameter descriptions stay so the tool remains in canonical order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "engine/tools/server/chelaserver/app-texts.json"
SCHEMA = "chelaserver-app-profile 1"

# The apps: User-Agent pattern whose first group is the version, compatible lower bound (and optional upper bound),
# the reference capture version, and the kind of skill list.
APPS = [
    {
        "name": "codex",
        "user_agent": r"^codex-tui/(\d+\.\d+\.\d+) ",
        "min_version": "0.160.0",
        "max_version": None,
        "from": "0.172.0",
        "skills": "codex",
    },
    {
        "name": "chatgpt-desktop",
        "user_agent": r"^Codex Desktop/\S+ \(.*\(Codex Desktop; (\d+\.\d+\.\d+)\)$",
        "min_version": "26.1120.41243",
        "max_version": None,
        "from": "26.1120.50957",
        "skills": "codex",
    },
    {
        "name": "claude-code",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, cli\)",
        "min_version": "2.1.328",
        "max_version": None,
        "from": "2.1.332",
        "skills": "claude",
    },
    {
        "name": "claude-desktop-code",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, claude-desktop-3p[,)]",
        "min_version": "2.1.330",
        "max_version": None,
        "from": "2.1.330",
        "skills": "claude",
    },
    {
        "name": "claude-cowork",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, local-agent,",
        "min_version": "2.1.326",
        "max_version": None,
        "from": "2.1.330",
        "skills": None,
    },
]

# Claude Code's own skills (tools/server/chelaserver/app-versions.cpp, server_claude_code_skill_app_has)
CLAUDE_SKILLS = [
    "dataviz", "update-config", "keybindings-help", "code-review", "simplify", "fewer-permission-prompts",
    "loop", "claude-api", "workflow-authoring", "run", "plugin-authoring", "init", "security-review",
]

# Custom tool schema matching responses_custom_tool_function in engine/tools/server/server-chat.cpp
CUSTOM_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "The raw input text the tool's description asks for, not JSON-encoded.",
        }
    },
    "required": ["input"],
    "additionalProperties": False,
}

# Mirrors engine/tools/server/server-chat.cpp responses_tool_without_model_list
MODEL_LIST_HEADER = "Available model overrides (optional; inherited parent model is preferred):\n"

# Mirrors engine/tools/server/chelaserver/code-mode.cpp
DECL_HEAD = "\n\nexec tool declaration:\n```ts\ndeclare const tools: { "

# Paths of the computer (which identifiers.h maps and reverses, so descriptions naming them must stay as sent).
COMPUTER_PATH = re.compile(r"(?:^|[\s`'\"(=])(?:/Users/|/home/|/var/folders/|[A-Za-z]:[\\/])")
# Example paths under the superuser home directory that repository scans exclude from committed tables.
REPO_SCAN_PATH = re.compile(r"(?:^|[\s`'\"(=])/" + r"root/")


def fail(message: str) -> None:
    sys.exit("app-texts: " + message)


def pointer_token(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def descriptions(schema, path: str = "") -> dict[str, str]:
    """The description strings of a JSON schema, by JSON pointer."""
    out: dict[str, str] = {}
    if isinstance(schema, dict):
        for key, value in schema.items():
            at = path + "/" + pointer_token(key)
            if key == "description" and isinstance(value, str):
                out[at] = value
            else:
                out.update(descriptions(value, at))
    elif isinstance(schema, list):
        for i, value in enumerate(schema):
            out.update(descriptions(value, path + "/" + str(i)))
    return out


def strip_schema_descriptions(value):
    """Canonical contract skeleton of a JSON schema (matching server_app_schema_sha256 in app-versions.cpp)."""
    if isinstance(value, dict):
        out = {}
        for key in sorted(value.keys()):
            val = value[key]
            if key == "description" and isinstance(val, str):
                continue
            if key == "required" and isinstance(val, list) and all(isinstance(x, str) for x in val):
                out[key] = sorted(val)
            else:
                out[key] = strip_schema_descriptions(val)
        return out
    if isinstance(value, list):
        return [strip_schema_descriptions(item) for item in value]
    return value


def schema_sha256(schema) -> str:
    """First 16 lowercase hex characters of SHA-256 of the description-stripped canonical schema JSON."""
    if not isinstance(schema, dict):
        schema = {}
    canonical = strip_schema_descriptions(schema)
    raw = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def strip_model_list(description: str) -> str:
    """Matches responses_tool_without_model_list in engine/tools/server/server-chat.cpp."""
    begin = description.find(MODEL_LIST_HEADER)
    if begin < 0:
        return description
    end = begin + len(MODEL_LIST_HEADER)
    while description.startswith("- `", end):
        nl = description.find("\n", end)
        end = len(description) if nl < 0 else nl + 1
    if end == begin + len(MODEL_LIST_HEADER):
        return description
    out = description[:begin] + "Model overrides: none; the new agent runs on the parent's model."
    if description[end - 1] == "\n":
        out += "\n"
    return out + description[end:]


def keep_local_host(text: str) -> str:
    """Matches keep_local_host in engine/tools/server/chelaserver/app-versions.cpp."""
    lead = "Available hosts: "
    param = "destinationHostId?: "
    at = text.find(lead)
    while at >= 0:
        begin = at + len(lead)
        end = text.find(").", begin)
        if end < 0:
            return text
        local = ""
        written_so = True
        p = begin
        while p <= end and written_so:
            close = text.find(")", p)
            open_paren = text.rfind(" (", 0, close) if close >= 0 else -1
            written_so = (
                close >= 0 and open_paren > p and close <= end
                and (close == end or text[close + 1:close + 3] == ", ")
            )
            if written_so and text[open_paren + 2:close] == "local":
                local = text[p:close + 1]
            p = close + 3
        if written_so and local:
            text = text[:begin] + local + text[end + 1:]
            nxt = text.find("\n", begin + len(local))
            if nxt == begin + len(local) + 1:
                name = nxt + 1
                while name < len(text) and text[name] == " ":
                    name += 1
                if text.startswith(param, name):
                    type_pos = name + len(param)
                    semi = text.find(";\n", type_pos)
                    if semi >= 0 and text.find("\n", type_pos) == semi + 1 and '"local"' in text[type_pos:semi]:
                        text = text[:type_pos] + '"local"' + text[semi:]
        at = text.find(lead, at + 1)
    return text


class TsReader:
    """Exact port of ts_reader in engine/tools/server/chelaserver/code-mode.cpp."""

    def __init__(self, text: str, pos: int = 0) -> None:
        self.s = text
        self.i = pos
        self.comments: list[str] = []

    def skip(self) -> None:
        s, n = self.s, len(self.s)
        while self.i < n:
            if s[self.i].isspace():
                self.i += 1
            elif s.startswith("//", self.i):
                end = s.find("\n", self.i)
                if end < 0:
                    end = n
                at = self.i + 2
                if at < end and s[at] == " ":
                    at += 1
                self.comments.append(s[at:end])
                self.i = end
            else:
                break

    def peek(self, ch: str) -> bool:
        self.skip()
        return self.i < len(self.s) and self.s[self.i] == ch

    def eat(self, ch: str) -> bool:
        if not self.peek(ch):
            return False
        self.i += 1
        return True

    def expect(self, ch: str) -> None:
        if not self.eat(ch):
            raise ValueError(f"expected {ch!r} at {self.i}")

    def identifier(self) -> str:
        self.skip()
        begin = self.i
        while self.i < len(self.s) and (self.s[self.i].isalnum() or self.s[self.i] in "_$"):
            self.i += 1
        if self.i == begin:
            raise ValueError(f"expected identifier at {self.i}")
        return self.s[begin:self.i]

    def string_literal(self) -> str:
        self.skip()
        begin = self.i
        self.i += 1
        while self.i < len(self.s) and self.s[self.i] != '"':
            if self.s[self.i] == "\\":
                self.i += 1
            self.i += 1
        if self.i >= len(self.s):
            raise ValueError("unterminated string")
        self.i += 1
        return json.loads(self.s[begin:self.i])

    def type(self) -> dict:
        self.eat("|")
        members = [self.postfix()]
        while self.eat("|"):
            members.append(self.postfix())
        return self.merge(members)

    def postfix(self) -> dict:
        t = self.primary()
        while self.peek("[") and self.s.startswith("[]", self.i):
            self.i += 2
            t = {"type": "array", "items": t}
        return t

    def primary(self) -> dict:
        self.skip()
        if self.eat("{"):
            return self.obj()
        if self.eat("("):
            t = self.type()
            self.expect(")")
            return t
        if self.peek('"'):
            return {"type": "string", "enum": [self.string_literal()]}
        if self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "-"):
            begin = self.i
            self.i += 1
            while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] in ".e"):
                self.i += 1
            return {"type": "number", "enum": [json.loads(self.s[begin:self.i])]}
        name = self.identifier()
        if name in ("string", "number", "boolean", "null"):
            return {"type": name}
        if name in ("true", "false"):
            return {"type": "boolean", "enum": [name == "true"]}
        if name in ("unknown", "any"):
            return {}
        if name == "Array":
            self.expect("<")
            items = self.type()
            self.expect(">")
            return {"type": "array", "items": items}
        if name == "Record":
            self.expect("<")
            self.type()
            self.expect(",")
            values = self.type()
            self.expect(">")
            return {"type": "object", "additionalProperties": values}
        raise ValueError(f"unknown type {name!r} at {self.i}")

    def obj(self) -> dict:
        properties = {}
        required = []
        additional = False
        self.comments = []
        while not self.eat("}"):
            desc = self.comments
            self.comments = []
            if self.eat("["):
                self.identifier()
                self.expect(":")
                self.type()
                self.expect("]")
                self.expect(":")
                additional = self.type()
            else:
                self.skip()
                name = self.string_literal() if (self.i < len(self.s) and self.s[self.i] == '"') else self.identifier()
                optional = self.eat("?")
                self.expect(":")
                properties[name] = self.described(self.type(), desc)
                if not optional:
                    required.append(name)
            if not self.eat(";"):
                self.eat(",")
            self.comments = []
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": additional,
        }

    @staticmethod
    def described(t: dict, lines: list[str]) -> dict:
        if not lines:
            return t
        text = "\n".join(lines)
        out = {}
        if "type" in t:
            out["type"] = t["type"]
        out["description"] = text
        for k, v in t.items():
            if k != "type":
                out[k] = v
        return out

    @staticmethod
    def merge(members: list[dict]) -> dict:
        if len(members) == 1:
            return members[0]
        literals = True
        plain = True
        for m in members:
            if not m:
                return {}
            literal = len(m) == 2 and "enum" in m and len(m["enum"]) == 1
            null = len(m) == 1 and m.get("type") == "null"
            literals = literals and (literal or null)
            plain = plain and len(m) == 1 and isinstance(m.get("type"), str)
        if not literals and not plain:
            return {"anyOf": members}
        types = []
        values = []
        for m in members:
            if m["type"] not in types:
                types.append(m["type"])
            values.append(m["enum"][0] if "enum" in m else None)
        out = {"type": types[0] if len(types) == 1 else types}
        if literals:
            out["enum"] = values
        return out


def parse_code_mode_tools(exec_desc: str) -> list[dict]:
    """Exact port of server_code_mode_tools in engine/tools/server/chelaserver/code-mode.cpp."""
    heading = "\n### `"
    tools = []
    at = exec_desc.find(heading)
    while at >= 0:
        begin = at + len(heading)
        nxt = exec_desc.find(heading, begin)
        section = exec_desc[begin:] if nxt < 0 else exec_desc[begin:nxt]
        name_end = section.find("`\n")
        if name_end < 0:
            return []
        name = section[:name_end]
        text_end = section.find(DECL_HEAD, name_end)
        call = name + "("
        if (
            not name or name[0].isdigit()
            or not all(c.isalnum() or c in "_$" for c in name)
            or text_end < 0
            or not section.startswith(call, text_end + len(DECL_HEAD))
        ):
            return []
        desc = section[name_end + 2:text_end]
        reader = TsReader(section, text_end + len(DECL_HEAD) + len(call))
        try:
            reader.identifier()
            reader.expect(":")
            t = reader.type()
            reader.expect(")")
            reader.expect(":")
            if reader.identifier() != "Promise":
                return []
        except ValueError:
            return []
        string_input = t == {"type": "string"}
        if string_input:
            parameters = CUSTOM_TOOL_SCHEMA
        elif t.get("type") == "object":
            parameters = t
        else:
            parameters = {"type": "object", **t}
        tools.append({"name": name, "description": desc, "parameters": parameters, "string_input": string_input})
        at = nxt
    return tools


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)


def codex_skills(body) -> dict[str, str]:
    """The skills of Codex's system skill root (skills/.system) that a skills_instructions part lists."""
    for text in strings(body.get("input", [])):
        if "<skills_instructions>" not in text:
            continue
        roots_at = text.find("### Skill roots\n")
        skills_at = text.find("### Available skills\n", roots_at)
        end = text.find("</skills_instructions>", skills_at)
        if roots_at < 0 or skills_at < 0 or end < 0:
            fail("a skills_instructions part without its lists")
        system = set()
        for line in text[roots_at:skills_at].splitlines()[1:]:
            m = re.match(r"- `(r\d+)` = `(.*)`$", line)
            if m and m.group(2).replace("\\", "/").endswith("/skills/.system"):
                system.add(m.group(1))
        skills = {}
        for line in text[skills_at:end].splitlines()[1:]:
            m = re.match(r"- ([^:]+): (.*) \(file: (r\d+)/[^)]*\)$", line)
            if m and m.group(3) in system:
                skills[m.group(1)] = m.group(2)
        return skills
    return {}


def claude_skills(body) -> dict[str, str]:
    """The skills of Claude Code's own and of the Claude desktop app's plugin that its environment lists."""
    lead = "The following skills are available for use with the Skill tool:\n\n"
    for text in strings(body.get("messages", [])):
        at = text.find(lead)
        if at < 0:
            continue
        start = at + len(lead)
        stop = min(i for i in (text.find("\n\n", start), text.find("\n</system-reminder>", start), len(text)) if i >= 0)
        skills: dict[str, list[str]] = {}
        name = None
        for line in text[start:stop].split("\n"):
            m = re.match(r"- (.+?): (.*)$", line, re.S)
            if m:
                name = m.group(1)
                own = name in CLAUDE_SKILLS or name.startswith("anthropic-skills:")
                if own:
                    skills[name] = [m.group(2)]
                else:
                    name = None
            elif name is not None:
                skills[name].append(line)
        return {k: "\n".join(v) for k, v in skills.items()}
    return {}


def mcp_server_of(name: str) -> str:
    """Matches server_tool_mcp_server in engine/tools/server/server-common.cpp."""
    if not name.startswith("mcp__"):
        return ""
    ns = name.find("::", 5)
    if ns >= 0:
        return name[:ns]
    sep = name.find("__", 5)
    return name[:sep] if sep >= 0 else name


def order_tools_like_server(tool_names: list[str], custom_names: set[str]) -> list[str]:
    """Matches server_order_tools in engine/tools/server/server-common.cpp."""
    own, servers, custom = [], [], []
    for name in tool_names:
        srv = mcp_server_of(name)
        if name in custom_names:
            custom.append(name)
        elif not srv:
            own.append(name)
        else:
            servers.append((srv, name))
    servers.sort(key=lambda pair: pair[0])
    return own + [name for _, name in servers] + custom


def merge_order(orders: list[list[str]]) -> list[str]:
    """Merge tool orders from multiple reference requests of one app/OS into a single superset order."""
    # Start from the longest list, then insert any item missing from it after its closest preceding neighbor.
    non_empty = [o for o in orders if o]
    if not non_empty:
        return []
    merged = list(max(non_empty, key=len))
    for order in sorted(non_empty, key=len, reverse=True):
        for idx, name in enumerate(order):
            if name in merged:
                continue
            # Find the last predecessor in `order` already in `merged`, or first successor.
            pos = None
            for prev in reversed(order[:idx]):
                if prev in merged:
                    pos = merged.index(prev) + 1
                    break
            if pos is None:
                for nxt in order[idx + 1:]:
                    if nxt in merged:
                        pos = merged.index(nxt)
                        break
            if pos is None:
                merged.append(name)
            else:
                merged.insert(pos, name)
    return merged


def extract_tools(body) -> tuple[dict[str, dict], list[str]]:
    """Extract normalized tools (with schema_sha256, descriptions, parameter descriptions) and rendered tool order."""
    out: dict[str, dict] = {}
    rendered_names: list[str] = []
    seen_rendered: set[str] = set()
    custom_names: set[str] = set()

    def record_tool(name: str, desc: str | None, schema: dict, is_custom: bool = False) -> None:
        if name not in seen_rendered:
            seen_rendered.add(name)
            rendered_names.append(name)
            if is_custom:
                custom_names.add(name)
        entry: dict = {"schema_sha256": schema_sha256(schema)}
        if isinstance(desc, str):
            entry["description"] = strip_model_list(desc)
        params = descriptions(schema)
        if params:
            entry["parameters"] = params
        out.setdefault(name, entry)

    if "messages" in body and "input" not in body:
        for tool in body.get("tools", []) or []:
            if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                schema = tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {}
                record_tool(tool["name"], tool.get("description"), schema)
        return out, order_tools_like_server(rendered_names, custom_names)

    tools = list(body.get("tools", []) or [])
    if isinstance(body.get("input"), list):
        for item in body["input"]:
            if isinstance(item, dict) and item.get("type") == "additional_tools" and "content" not in item:
                tools += item.get("tools", [])

    # Mirror responses_code_mode_of: parse functions::exec (after keep_local_host) before converting tools.
    code_mode_exec = ""
    code_mode_tools: list[dict] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns = tool.get("name", "")
            for sub in tool.get("tools", []) or []:
                if isinstance(sub, dict) and sub.get("type") == "custom" and sub.get("name") == "exec" and ns:
                    parsed = parse_code_mode_tools(keep_local_host(sub.get("description", "")))
                    if parsed:
                        code_mode_exec = ns + "::exec"
                        code_mode_tools = parsed
                        break
        elif tool.get("type") == "custom" and tool.get("name") == "exec":
            parsed = parse_code_mode_tools(keep_local_host(tool.get("description", "")))
            if parsed:
                code_mode_exec = "exec"
                code_mode_tools = parsed
        if code_mode_tools:
            break

    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        ttype = tool.get("type")
        if ttype == "namespace":
            ns = tool["name"]
            if isinstance(tool.get("description"), str):
                out.setdefault(ns + "::", {"description": tool["description"]})
            for sub in tool.get("tools", []) or []:
                if not isinstance(sub, dict) or not isinstance(sub.get("name"), str):
                    continue
                sub_type = sub.get("type")
                full_name = ns + "::" + sub["name"]
                if sub_type == "custom" and code_mode_tools and full_name == code_mode_exec:
                    continue
                if sub_type not in ("function", "custom"):
                    continue
                sub_copy = json.loads(json.dumps(sub))
                if ns == "mcp__codex_app" and sub["name"] == "handoff_thread":
                    dest = (sub_copy.get("parameters") or {}).get("properties", {}).get("destinationHostId")
                    if isinstance(dest, dict) and isinstance(dest.get("description"), str):
                        before = dest["description"]
                        dest["description"] = keep_local_host(before)
                        if dest["description"] != before and isinstance(dest.get("enum"), list) and "local" in dest["enum"]:
                            dest["enum"] = ["local"]
                schema = CUSTOM_TOOL_SCHEMA if sub_type == "custom" else (
                    sub_copy.get("parameters") if isinstance(sub_copy.get("parameters"), dict) else {}
                )
                record_tool(full_name, sub_copy.get("description"), schema, is_custom=(sub_type == "custom"))
        elif ttype == "custom":
            if code_mode_tools and tool["name"] == code_mode_exec:
                continue
            record_tool(tool["name"], tool.get("description"), CUSTOM_TOOL_SCHEMA, is_custom=True)
        elif ttype == "function":
            schema = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {}
            record_tool(tool["name"], tool.get("description"), schema)

    for cm in code_mode_tools:
        record_tool(cm["name"], cm["description"], cm["parameters"], is_custom=True)

    return out, order_tools_like_server(rendered_names, custom_names)


def merge_text(into: dict, key: tuple, value: str, where: str, left_out: set, allow_external_paths: bool) -> None:
    if key[-1] != "schema_sha256":
        if COMPUTER_PATH.search(value):
            left_out.add((where, key, "names a path of the computer"))
            return
        if not allow_external_paths and REPO_SCAN_PATH.search(value):
            left_out.add((where, key, "contains a superuser example path"))
            return
    if key in into and into[key] != value:
        fail(f"{where}: two requests of one system describe {key} differently")
    into[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--macos", nargs="*", default=[], action="extend")
    parser.add_argument("--windows", nargs="*", default=[], action="extend")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--profile-id", default="builtin-20261202")
    parser.add_argument("--allow-external-paths", action="store_true",
                        help="Keep descriptions with non-personal superuser example paths for external profiles")
    args = parser.parse_args()

    flat: dict[str, dict[str, dict[tuple, str]]] = {app["name"]: {"macos": {}, "windows": {}} for app in APPS}
    orders: dict[str, dict[str, list[list[str]]]] = {app["name"]: {"macos": [], "windows": []} for app in APPS}
    left_out: set = set()

    for system in ("macos", "windows"):
        for path in getattr(args, system):
            request = json.loads(Path(path).read_text(encoding="utf-8"))
            headers = {k.lower(): v for k, v in request.get("headers", {}).items()}
            agent = headers.get("user-agent", "")
            app = next((a for a in APPS if re.match(a["user_agent"], agent)), None)
            if app is None:
                fail(f"{path}: no app sends the User-Agent {agent!r}")
            version = re.match(app["user_agent"], agent).group(1)
            if version != app["from"]:
                fail(f"{path}: {app['name']} {version}, the texts come from {app['from']}")
            body = request["body"]
            texts = flat[app["name"]][system]
            where = f"{app['name']} on {system}"
            tools, order = extract_tools(body)
            orders[app["name"]][system].append(order)
            for name, t in tools.items():
                if "schema_sha256" in t:
                    merge_text(texts, ("tools", name, "schema_sha256"), t["schema_sha256"], where, left_out, True)
                if "description" in t:
                    merge_text(texts, ("tools", name, "description"), t["description"], where, left_out, args.allow_external_paths)
                for pointer, text in t.get("parameters", {}).items():
                    merge_text(texts, ("tools", name, "parameters", pointer), text, where, left_out, args.allow_external_paths)
            skills = codex_skills(body) if app["skills"] == "codex" else claude_skills(body) if app["skills"] else {}
            for name, text in skills.items():
                merge_text(texts, ("skills", name), text, where, left_out, args.allow_external_paths)

    table: dict = {"schema": SCHEMA, "profile_id": args.profile_id, "apps": []}
    for app in APPS:
        systems = flat[app["name"]]
        if not systems["macos"] and not systems["windows"]:
            continue
        mac_order = merge_order(orders[app["name"]]["macos"])
        win_order = merge_order(orders[app["name"]]["windows"])
        if mac_order and win_order and mac_order == win_order:
            tool_order = mac_order
        else:
            tool_order = {k: v for k, v in (("macos", mac_order), ("windows", win_order)) if v}
        entry = {
            "name": app["name"],
            "user_agent": app["user_agent"],
            "min_version": app["min_version"],
            "max_version": app["max_version"],
            "from": app["from"],
            "tool_order": tool_order,
            "tools": {},
            "skills": {},
        }
        for key in sorted(set(systems["macos"]) | set(systems["windows"])):
            mac, win = systems["macos"].get(key), systems["windows"].get(key)
            value = mac if mac == win else {k: v for k, v in (("macos", mac), ("windows", win)) if v is not None}
            node = entry
            for part in key[:-1]:
                node = node.setdefault(part, {})
            node[key[-1]] = value
        table["apps"].append(entry)

    out = json.dumps(table, ensure_ascii=False, indent=1) + "\n"
    for where, key, why in sorted(left_out):
        print(f"app-texts: {where}: {'/'.join(key)} {why}, left out")
    Path(args.out).write_text(out, encoding="utf-8", newline="\n")
    print(f"app-texts: {args.out}, {len(out.encode())} bytes")


if __name__ == "__main__":
    main()
