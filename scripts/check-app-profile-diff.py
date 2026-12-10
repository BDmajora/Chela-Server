#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Classify how a newly captured app request compares with a published app profile (L0/L1/L2).

Usage:
  scripts/check-app-profile-diff.py --profile PROFILE.json --os macos|windows [--reference REF.json] REQUEST.json...

Classification:
  L0 (AUTO_COMPAT):    every app tool matches its schema_sha256 contract; description/skill wording diffs are unified
                       automatically by the server at full prefix reuse.
  L1 (PARTIAL_COMPAT): some tools were added or changed schema, but matched canonical tools still cover at least
                       --min-reuse (default 0.80) of tool bytes (changed/added tools move to the end).
  L2 (NEW_EPOCH):      app version outside profile bounds, system prompt changed (when --reference is provided), or
                       matched tool coverage fell below --min-reuse -> start a new compatible epoch.

Exit status: 0 if every request is L0 or L1, 2 if any request requires L2 (new epoch).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def load_app_texts_module():
    spec = importlib.util.spec_from_file_location("app_texts", SCRIPT_DIR / "app-texts.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def pick_on_system(value, system: str):
    if isinstance(value, str) or isinstance(value, list):
        return value
    if isinstance(value, dict):
        return value.get(system)
    return None


def system_prompt_text(body: dict) -> str:
    if isinstance(body.get("instructions"), str) and body["instructions"]:
        return body["instructions"]
    if "system" in body:
        sys_val = body["system"]
        if isinstance(sys_val, str):
            text = sys_val
        elif isinstance(sys_val, list):
            text = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
        else:
            text = ""
        text = re.sub(r"^x-anthropic-billing-header:[^\n]*\n?", "", text)
        return text
    # Responses API leading app instructions in developer messages before user-context tags
    tags = ("<app-context>", "<skills_instructions>", "<permissions instructions>", "<collaboration_mode>", "<tools>")
    parts = []
    for item in body.get("input", []) if isinstance(body.get("input"), list) else []:
        if not isinstance(item, dict) or item.get("role") not in ("system", "developer"):
            break
        content = item.get("content", "")
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "input_text":
                    t = c.get("text", "")
                    if t.lstrip().startswith(tags):
                        return "\n\n".join(parts)
                    if t.strip():
                        parts.append(t)
        elif isinstance(content, str):
            if content.lstrip().startswith(tags):
                break
            if content.strip():
                parts.append(content)
    return "\n\n".join(parts)


def classify_request(at, profile: dict, system: str, req_path: Path, ref_sys: str | None, min_reuse: float) -> dict:
    req = json.loads(req_path.read_text(encoding="utf-8"))
    headers = {k.lower(): v for k, v in req.get("headers", {}).items()}
    ua = headers.get("user-agent", "")
    body = req.get("body", {})

    matched_app = None
    matched_ver = None
    for app in profile.get("apps", []):
        m = re.search(app["user_agent"], ua)
        if not m:
            continue
        ver = m.group(1)
        min_v = app.get("min_version") or (app.get("versions") or [None])[0]
        max_v = app.get("max_version") if "min_version" in app else (app.get("versions") or [None, None])[1]
        in_bounds = (min_v is None or version_tuple(ver) >= version_tuple(min_v)) and (
            max_v is None or version_tuple(ver) <= version_tuple(max_v)
        )
        if matched_app is None or (in_bounds and not matched_app[2]):
            matched_app = (app, ver, in_bounds)
            matched_ver = ver

    if matched_app is None:
        return {"request": str(req_path), "level": "L2", "reason": f"unknown User-Agent: {ua!r}"}

    app, ver, in_bounds = matched_app
    if not in_bounds:
        return {
            "request": str(req_path),
            "app": app["name"],
            "version": ver,
            "level": "L2",
            "reason": f"version {ver} outside profile bounds [{app.get('min_version')}, {app.get('max_version')}]",
        }

    tools, order = at.extract_tools(body)
    prof_tools = app.get("tools", {})
    canonical_order = pick_on_system(app.get("tool_order"), system) or []
    canonical_set = set(canonical_order)

    matched_names = []
    desc_diffs = []
    schema_changed = []
    added_tools = []
    matched_bytes = 0
    total_bytes = 0

    for name in order:
        t = tools.get(name, {})
        sz = len(json.dumps(t, ensure_ascii=False))
        total_bytes += sz
        pt = prof_tools.get(name)
        if pt is None or name not in canonical_set:
            added_tools.append(name)
            continue
        expected_sha = pick_on_system(pt.get("schema_sha256"), system)
        actual_sha = t.get("schema_sha256")
        per_tool_max = pt.get("max_version")
        capped = isinstance(per_tool_max, str) and version_tuple(ver) > version_tuple(per_tool_max)
        if capped or (expected_sha and actual_sha != expected_sha):
            schema_changed.append({"name": name, "expected_sha": expected_sha, "actual_sha": actual_sha, "capped": capped})
            continue
        matched_names.append(name)
        matched_bytes += sz
        expected_desc = pick_on_system(pt.get("description"), system)
        if expected_desc is not None and t.get("description") != expected_desc:
            desc_diffs.append(name)
        else:
            for ptr, pval in t.get("parameters", {}).items():
                exp_p = pick_on_system((pt.get("parameters") or {}).get(ptr), system)
                if exp_p is not None and pval != exp_p:
                    desc_diffs.append(f"{name}{ptr}")
                    break

    removed_tools = [n for n in canonical_order if n not in set(order)]
    tool_coverage = 1.0 if total_bytes == 0 else matched_bytes / total_bytes
    sys_changed = ref_sys is not None and system_prompt_text(body) != ref_sys

    reasons = []
    if sys_changed:
        reasons.append("system prompt / instructions changed relative to reference")
    if tool_coverage < min_reuse:
        reasons.append(f"matched tool coverage {tool_coverage:.1%} < {min_reuse:.0%}")

    if reasons:
        level = "L2"
    elif schema_changed or added_tools:
        level = "L1"
    else:
        level = "L0"

    return {
        "request": str(req_path),
        "app": app["name"],
        "version": ver,
        "profile_from": app.get("from"),
        "level": level,
        "system_prompt_changed": sys_changed,
        "tool_coverage": round(tool_coverage, 4),
        "matched_tools": len(matched_names),
        "total_tools": len(order),
        "auto_unified_description_diffs": desc_diffs,
        "schema_changed_tools": schema_changed,
        "added_tools": added_tools,
        "removed_from_canonical": removed_tools,
        "reasons": reasons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", required=True, help="Path to app-texts.json or profile-*.json")
    parser.add_argument("--os", required=True, choices=["macos", "windows"])
    parser.add_argument("--reference", help="Optional reference capture JSON to detect system-prompt changes")
    parser.add_argument("--min-reuse", type=float, default=0.80, help="Minimum tool byte coverage before L2")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("requests", nargs="+", help="Captured request JSON files to classify")
    args = parser.parse_args()

    at = load_app_texts_module()
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    ref_sys = None
    if args.reference:
        ref_body = json.loads(Path(args.reference).read_text(encoding="utf-8")).get("body", {})
        ref_sys = system_prompt_text(ref_body)

    results = [classify_request(at, profile, args.os, Path(p), ref_sys, args.min_reuse) for p in args.requests]
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for r in results:
            cov = f"{r['tool_coverage'] * 100:.1f}%" if "tool_coverage" in r else "-"
            print(f"[{r['level']}] {r.get('app', '?')} {r.get('version', '?')} ({Path(r['request']).name}): "
                  f"tool_cov={cov} matched={r.get('matched_tools', 0)}/{r.get('total_tools', 0)} "
                  f"desc_diffs={len(r.get('auto_unified_description_diffs', []))} "
                  f"schema_changed={len(r.get('schema_changed_tools', []))} "
                  f"added={len(r.get('added_tools', []))}")
            for sc in r.get("schema_changed_tools", []):
                print(f"    schema_changed: {sc['name']} ({sc['expected_sha']} -> {sc['actual_sha']})")
            if r.get("added_tools"):
                print(f"    added: {', '.join(r['added_tools'][:10])}")
            for reason in r.get("reasons", []):
                print(f"    reason: {reason}")
    if any(r["level"] == "L2" for r in results):
        sys.exit(2)


if __name__ == "__main__":
    main()
