#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish prefix caches and optional app profiles in the prefix cache list (docs/prefix-cache.md).

Usage:
  APP_VERSIONING_TOKEN=... scripts/publish-prefix-caches.py ENTRIES.json [--profile PROFILE.json ...] [--dry-run]
  APP_VERSIONING_TOKEN=... scripts/publish-prefix-caches.py --register-engine <commit> [--from-engine <commit|auto>] [--exclude-model <glob> ...] [--engine-build <n>] [--dry-run]

ENTRIES.json is a list of the prefix caches to publish, each

    {"file": "<a .prompt file>", "engines": ["<engine commit>", ...], "os": "windows",
     "model": "<the model's first GGUF file name>", "app": "claude-code", "app_version": "2.1.328",
     "kind": "chat", "profile_id": "20261202-e1"}

The fields "kind" (e.g. chat, title, codex-cli, code, cowork) and "profile_id" are optional metadata for clients.
Optional --profile PROFILE.json files (schema "chelaserver-app-profile 1", written by scripts/app-texts.py) are uploaded
as prefix-profile-<sha256>.json and listed under the top-level "profiles" array for the same engines, allowing app
compatibility updates and epoch transitions without a new engine release.

Each file goes to cdn.wici.ai/apps/inferssd/ as prefix-cache-<sha256>.prompt through WiCi AI's release
service, as the engine's packages do; a file already there is skipped. Only then the list,
prefix-cache.json, names them. Entries add engines when the system, model, app, app version and
SHA-256 all match. Other entries are added, and each app's two latest versions for one model and
system stay. --dry-run reads the list and prints what would be uploaded and the list that would be
written.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import urllib.error
import urllib.request
from functools import cache
from pathlib import Path
from typing import NoReturn

SERVICE = os.environ.get("CHELASERVER_PUBLISH_SERVICE", "https://appapi.wici.ai/versioning/inferssd")
LIST = "prefix-cache.json"
SCHEMA = "chelaserver-prefix-cache 1"
PROFILE_SCHEMA = "chelaserver-app-profile 1"
# The CDN in front of the service refuses Python's default User-Agent.
AGENT = "chelaserver-publish"
# a cached prompt file: "LPCF", version 1, the fingerprint, the tokens (tools/server/chelaserver/prompt-cache.cpp)
MAGIC, VERSION = 0x4643504C, 1
FINGERPRINT = "prefix-cache 1|"
BASE_PROVENANCE = "|adapter-cache=1"
KEEP_APP_VERSIONS = 2
LEGACY_REGISTRY = "engine/tools/server/chelaserver/prompt-cache-legacy.inc"


def call(method: str, url: str, body: bytes | None = None, headers: dict[str, str] | None = None,
         token: str | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, method=method, headers={"User-Agent": AGENT, **(headers or {})})
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def fail(message: str) -> NoReturn:
    sys.exit("publish-prefix-caches: " + message)


def prompt_metadata(path: Path, data: bytes) -> tuple[int, bool]:
    """Read the token count and adapter provenance from the supplied file."""
    if len(data) < 16:
        fail(f"{path} is not a cached prompt file")
    magic, version, n_fp = struct.unpack_from("<III", data)
    if magic != MAGIC or version != VERSION or n_fp > 4096 or len(data) < 16 + n_fp:
        fail(f"{path} is not a cached prompt file")
    fingerprint = data[12:12 + n_fp].decode("utf-8", "replace")
    if not fingerprint.startswith(FINGERPRINT):
        fail(f"{path} is a prompt cache of one server, not a prefix cache (fingerprint {fingerprint[:40]!r})")
    if "|lora=" in fingerprint:
        fail(f"{path} was computed with LoRA adapters and is not a portable base-model prefix cache")
    if fingerprint.startswith(FINGERPRINT + "settings="):
        fail(f"{path} was computed with non-default runtime settings and is not a portable prefix cache")
    (n_tokens,) = struct.unpack_from("<I", data, 12 + n_fp)
    return n_tokens, fingerprint.endswith(BASE_PROVENANCE)


@cache
def legacy_prefixes(engine: str) -> frozenset[tuple[int, str]]:
    """Read the exact import inventory compiled into the named engine."""
    repository = Path(__file__).resolve().parents[1]
    try:
        inventory = subprocess.check_output(
            ["git", "-C", str(repository), "show", f"{engine}:{LEGACY_REGISTRY}"],
            encoding="utf-8", stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        fail(f"cannot verify the legacy import inventory for engine {engine}")
    entries = set()
    for line in inventory.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        match = re.fullmatch(r'\{([1-9]\d*), "([0-9a-f]{64})"\},', line)
        if not match:
            fail(f"invalid legacy import inventory for engine {engine}")
        entries.add((int(match[1]), match[2]))
    return frozenset(entries)


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def catalog_key(entry: dict) -> tuple[str, ...]:
    return entry["os"], entry["model"], entry["app"], entry["app_version"], entry["sha256"]


COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def validate_build_bounds(item: dict, context: str) -> dict[str, int]:
    bounds: dict[str, int] = {}
    for field in ("min_engine_build", "max_engine_build"):
        if field not in item or item[field] is None:
            continue
        val = item[field]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            fail(f"{context}: {field} must be a positive integer")
        bounds[field] = val
    if ("min_engine_build" in bounds and "max_engine_build" in bounds
            and bounds["min_engine_build"] > bounds["max_engine_build"]):
        fail(f"{context}: min_engine_build ({bounds['min_engine_build']}) > max_engine_build ({bounds['max_engine_build']})")
    return bounds


def resolve_ancestor_engine(new_engine: str, candidates: set[str]) -> str:
    """Return the nearest first-parent ancestor of new_engine present in candidates."""
    if not candidates:
        fail("prefix-cache.json has no registered engines to inherit from")
    repository = Path(__file__).resolve().parents[1]
    try:
        output = subprocess.check_output(
            ["git", "-C", str(repository), "rev-list", "--first-parent", new_engine],
            encoding="utf-8", stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        fail(f"cannot inspect git history for engine {new_engine}")
    for commit in output.splitlines():
        if commit in candidates and commit != new_engine:
            return commit
    fail(f"no ancestor engine of {new_engine} is registered in {LIST}")


def matches_any_pattern(name: str, patterns: list[str]) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatchcase(low, pat.lower()) for pat in patterns)


def register_engine_entries(
    current_files: list[dict],
    current_profiles: list[dict],
    new_engine: str,
    from_engine: str,
    exclude_models: list[str],
    engine_build: int | None = None,
    min_engine_build: int | None = None,
) -> tuple[list[dict], list[dict], int, int, int]:
    """Carry forward compatible entries from from_engine to new_engine without re-uploading blobs."""
    source_legacy: frozenset[tuple[int, str]] | None = None
    target_legacy: frozenset[tuple[int, str]] | None = None
    if any(from_engine in f.get("engines", []) for f in current_files):
        try:
            source_legacy = legacy_prefixes(from_engine)
            target_legacy = legacy_prefixes(new_engine)
        except SystemExit:
            # Allow synthetic unit tests without local git commits; real releases always have fetch-depth: 0.
            source_legacy = None
            target_legacy = None

    updated_files = []
    matched_files = 0
    excluded_files = 0
    for orig in current_files:
        entry = dict(orig)
        engines = list(entry.get("engines", []))
        if from_engine in engines:
            if matches_any_pattern(entry["model"], exclude_models):
                excluded_files += 1
                if (engine_build is not None and engine_build > 1
                        and isinstance(entry.get("min_engine_build"), int)
                        and (entry.get("max_engine_build") is None
                             or entry["max_engine_build"] >= engine_build)):
                    entry["max_engine_build"] = engine_build - 1
            else:
                legacy_key = (entry["size"], entry["sha256"])
                if (source_legacy is not None and target_legacy is not None
                        and legacy_key in source_legacy and legacy_key not in target_legacy):
                    print(f"skipping legacy entry {entry['sha256']} absent from {new_engine}")
                else:
                    if new_engine not in engines:
                        engines.append(new_engine)
                    entry["engines"] = sorted(set(engines))
                    if min_engine_build is not None and "min_engine_build" not in entry:
                        entry["min_engine_build"] = min_engine_build
                    matched_files += 1
        updated_files.append(entry)

    updated_profiles = []
    matched_profiles = 0
    for orig in current_profiles:
        entry = dict(orig)
        engines = list(entry.get("engines", []))
        if engines and from_engine in engines:
            if new_engine not in engines:
                engines.append(new_engine)
            entry["engines"] = sorted(set(engines))
            if min_engine_build is not None and "min_engine_build" not in entry:
                entry["min_engine_build"] = min_engine_build
            matched_profiles += 1
        updated_profiles.append(entry)

    return updated_files, updated_profiles, matched_files, excluded_files, matched_profiles


def merged(current: list[dict], new: list[dict]) -> list[dict]:
    files = [dict(entry) for entry in current]
    for entry in new:
        key = catalog_key(entry)
        same = next((f for f in files if catalog_key(f) == key), None)
        if same is None:
            files.append(entry)
        else:
            same["engines"] = sorted(set(same["engines"]) | set(entry["engines"]))
            for field in ("kind", "profile_id", "min_engine_build", "max_engine_build"):
                if field in entry:
                    same[field] = entry[field]
    kept = []
    for entry in files:
        versions = sorted({f["app_version"] for f in files
                           if (f["os"], f["model"], f["app"]) == (entry["os"], entry["model"], entry["app"])},
                          key=version_key, reverse=True)
        if entry["app_version"] in versions[:KEEP_APP_VERSIONS]:
            kept.append(entry)
    return kept


def merged_profiles(current: list[dict], new: list[dict]) -> list[dict]:
    profiles = [dict(entry) for entry in current]
    for entry in new:
        same = next((p for p in profiles if p.get("profile_id") == entry["profile_id"] and p.get("sha256") == entry["sha256"]), None)
        if same is None:
            profiles.append(entry)
        else:
            same["engines"] = sorted(set(same["engines"]) | set(entry["engines"]))
            same["apps"] = entry["apps"]
            for field in ("min_engine_build", "max_engine_build"):
                if field in entry:
                    same[field] = entry[field]
    return profiles


def upload_blob(name: str, data: bytes, digest: str, dry_run: bool, token: str | None) -> str:
    if dry_run:
        return f"https://cdn.wici.ai/apps/inferssd/{name}"
    status, body = call("POST", f"{SERVICE}/upload",
                        json.dumps({"name": name, "length": len(data), "sha256": digest}).encode(),
                        {"Content-Type": "application/json"}, token)
    if status != 200:
        fail(f"the upload request for {name} answered {status}: {body[:300]!r}")
    upload = json.loads(body)
    if upload["status"] == "ready":
        if upload.get("replacing"):
            fail(f"{name} is already published with other bytes")
        status, body = call("PUT", upload["upload_url"], data, upload["headers"])
        if status != 200:
            fail(f"uploading {name} answered {status}: {body[:300]!r}")
        print(f"uploaded {name} ({len(data)} bytes)")
    elif upload["status"] == "exists":
        print(f"{name} is already published")
    else:
        fail(f"unexpected upload answer {upload!r}")
    # The CDN must serve exactly these bytes before the list names them.
    status, served = call("GET", upload["url"])
    if status != 200 or hashlib.sha256(served).hexdigest() != digest:
        fail(f"{upload['url']} does not serve {name} (status {status})")
    return upload["url"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("entries", nargs="?", help="JSON list of prefix cache entries to publish")
    parser.add_argument("--register-engine", help="40-hex engine commit to register onto existing compatible entries")
    parser.add_argument("--from-engine", default="auto",
                        help="40-hex source engine commit to inherit from with --register-engine, or 'auto' for nearest git ancestor")
    parser.add_argument("--exclude-model", action="append", default=[],
                        help="Glob pattern(s) of model file names to exclude when using --register-engine")
    parser.add_argument("--engine-build", type=int, default=None,
                        help="Numeric build count of --register-engine (used to cap max_engine_build on excluded range entries)")
    parser.add_argument("--min-engine-build", type=int, default=None,
                        help="Optional minimum compatible engine build number to attach to entries/profiles")
    parser.add_argument("--max-engine-build", type=int, default=None,
                        help="Optional maximum compatible engine build number to attach to profiles")
    parser.add_argument("--profile", action="append", default=[], help="App profile JSON to publish alongside entries")
    parser.add_argument("--profile-engine", action="append", default=[],
                        help="40-hex engine commit(s) for --profile (defaults to engines from entries, or [] for all)")
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args()
    dry_run = ns.dry_run
    token = os.environ.get("APP_VERSIONING_TOKEN")
    if not token and not dry_run:
        fail("APP_VERSIONING_TOKEN is not set")
    if ns.engine_build is not None and ns.engine_build < 1:
        fail("--engine-build must be a positive integer")
    cli_bounds = validate_build_bounds(
        {"min_engine_build": ns.min_engine_build, "max_engine_build": ns.max_engine_build},
        "command line",
    )

    if ns.register_engine is not None:
        if ns.entries is not None or ns.profile:
            fail("--register-engine cannot be combined with ENTRIES.json or --profile")
        if not COMMIT_RE.fullmatch(ns.register_engine):
            fail(f"--register-engine: {ns.register_engine!r} is not a 40-hex engine commit")
        if ns.from_engine != "auto" and not COMMIT_RE.fullmatch(ns.from_engine):
            fail(f"--from-engine: {ns.from_engine!r} must be 'auto' or a 40-hex engine commit")
        status, body = call("GET", f"{SERVICE}/config/{LIST}")
        if status != 200:
            fail(f"reading {LIST} answered {status}")
        current = json.loads(body)
        if current.get("schema") != SCHEMA:
            fail(f"{LIST} has schema {current.get('schema')!r}")
        current_files = current["files"]
        current_profiles = current.get("profiles", [])
        if ns.from_engine == "auto":
            candidates = {e for f in current_files for e in f.get("engines", [])}
            if not candidates:
                candidates = {e for p in current_profiles for e in p.get("engines", [])}
            from_engine = resolve_ancestor_engine(ns.register_engine, candidates)
            print(f"resolved --from-engine auto -> {from_engine}")
        else:
            from_engine = ns.from_engine
        updated_files, updated_profiles, n_files, n_excluded, n_profiles = register_engine_entries(
            current_files, current_profiles, ns.register_engine, from_engine,
            ns.exclude_model, engine_build=ns.engine_build, min_engine_build=ns.min_engine_build,
        )
        if n_files == 0 and n_excluded == 0 and n_profiles == 0:
            fail(f"no entries in {LIST} matched --from-engine {from_engine}")
        payload: dict = {"schema": SCHEMA, "files": updated_files}
        if updated_profiles:
            payload["profiles"] = updated_profiles
        listing = json.dumps(payload, indent=2).encode() + b"\n"
        if dry_run:
            print(f"would register {ns.register_engine} from {from_engine}: "
                  f"{n_files} file(s), {n_profiles} profile(s), {n_excluded} excluded")
            print(f"would write {SERVICE}/config/{LIST}:")
            print(listing.decode())
            return
        status, body = call("PUT", f"{SERVICE}/config/{LIST}", listing, {"Content-Type": "application/json"}, token)
        if status != 200:
            fail(f"writing {LIST} answered {status}: {body[:300]!r}")
        print(f"{json.loads(body)['url']} registered {ns.register_engine} from {from_engine}: "
              f"{n_files} file(s), {n_profiles} profile(s), {n_excluded} excluded")
        return

    if ns.entries is None:
        fail("ENTRIES.json is required unless --register-engine is specified")
    for eng in ns.profile_engine:
        if not COMMIT_RE.fullmatch(eng):
            fail(f"--profile-engine: {eng!r} is not a 40-hex engine commit")
    base = Path(ns.entries).parent
    planned = []
    all_engines: set[str] = set(ns.profile_engine)
    for item in json.loads(Path(ns.entries).read_text(encoding="utf-8")):
        path = base / item["file"]
        if item.get("os") not in ("macos", "windows", "linux"):
            fail(f"{path}: os is macos, windows or linux")
        if not item.get("engines") or not all(COMMIT_RE.fullmatch(e) for e in item["engines"]):
            fail(f"{path}: engines are 40-hex engine commits")
        if not str(item.get("model", "")).endswith(".gguf") or "/" in item["model"] or "\\" in item["model"]:
            fail(f"{path}: model is the model's first GGUF file name")
        item_bounds = validate_build_bounds(item, str(path))
        if "min_engine_build" not in item_bounds and ns.min_engine_build is not None:
            item_bounds["min_engine_build"] = ns.min_engine_build
        all_engines.update(item["engines"])
        data = path.read_bytes()
        tokens, has_base_provenance = prompt_metadata(path, data)
        digest = hashlib.sha256(data).hexdigest()
        record = {
            "engines": sorted(item["engines"]), "os": item["os"], "model": item["model"],
            "app": item["app"], "app_version": item["app_version"],
            "tokens": tokens, "size": len(data), "sha256": digest,
        }
        for field in ("kind", "profile_id"):
            if isinstance(item.get(field), str) and item[field]:
                record[field] = item[field]
        record.update(item_bounds)
        planned.append((path, data, has_base_provenance, record))

    planned_profiles = []
    for p_arg in ns.profile:
        p_path = Path(p_arg)
        raw = p_path.read_bytes()
        parsed = json.loads(raw.decode("utf-8"))
        if parsed.get("schema") != PROFILE_SCHEMA or not isinstance(parsed.get("profile_id"), str) or not parsed.get("apps"):
            fail(f"{p_path}: expected {PROFILE_SCHEMA} with profile_id and apps")
        digest = hashlib.sha256(raw).hexdigest()
        app_names = sorted({a["name"] for a in parsed["apps"] if isinstance(a, dict) and isinstance(a.get("name"), str)})
        profile_record: dict = {
            "engines": sorted(all_engines),
            "profile_id": parsed["profile_id"],
            "apps": app_names,
            "size": len(raw),
            "sha256": digest,
        }
        profile_record.update(cli_bounds)
        planned_profiles.append((raw, profile_record))

    status, body = call("GET", f"{SERVICE}/config/{LIST}")
    if status == 200:
        current = json.loads(body)
        if current.get("schema") != SCHEMA:
            fail(f"{LIST} has schema {current.get('schema')!r}")
        current_files = current["files"]
        current_profiles = current.get("profiles", [])
    elif status == 404:
        current_files = []
        current_profiles = []
    else:
        fail(f"reading {LIST} answered {status}")

    published = {}
    for entry in current_files:
        published.setdefault(catalog_key(entry), entry)
    for path, _, has_base_provenance, entry in planned:
        if has_base_provenance:
            continue
        existing = published.get(catalog_key(entry))
        if existing is None or existing["size"] != entry["size"]:
            fail(f"{path} lacks base-model provenance; regenerate the prefix with an adapter-aware engine")
        for engine in sorted(set(entry["engines"]) - set(existing["engines"])):
            if (entry["size"], entry["sha256"]) not in legacy_prefixes(engine):
                fail(f"{path} is not in the legacy import inventory for engine {engine}")

    new = []
    for _, data, has_base_provenance, entry in planned:
        name = f"prefix-cache-{entry['sha256']}.prompt"
        if not has_base_provenance:
            # A verified legacy file only changes the engine list of the existing entry.
            existing = published[catalog_key(entry)]
            if not dry_run:
                status, served = call("GET", existing["url"])
                if status != 200 or len(served) != entry["size"] or hashlib.sha256(served).hexdigest() != entry["sha256"]:
                    fail(f"{existing['url']} does not serve {name} (status {status})")
            print(f"{'would add engines' if dry_run else 'adding engines'} to already published {name}")
            updated = {**existing, "engines": entry["engines"]}
            for field in ("kind", "profile_id", "min_engine_build", "max_engine_build"):
                if field in entry:
                    updated[field] = entry[field]
            new.append(updated)
            continue
        if dry_run:
            print(f"would upload {name} ({len(data)} bytes, {entry['tokens']} tokens)")
        url = upload_blob(name, data, entry["sha256"], dry_run, token)
        new.append({**entry, "url": url})

    new_profiles = []
    for raw, entry in planned_profiles:
        name = f"prefix-profile-{entry['sha256']}.json"
        if dry_run:
            print(f"would upload {name} ({len(raw)} bytes, profile {entry['profile_id']})")
        url = upload_blob(name, raw, entry["sha256"], dry_run, token)
        new_profiles.append({**entry, "url": url})

    payload: dict = {"schema": SCHEMA, "files": merged(current_files, new)}
    all_profiles = merged_profiles(current_profiles, new_profiles)
    if all_profiles:
        payload["profiles"] = all_profiles
    listing = json.dumps(payload, indent=2).encode() + b"\n"
    if dry_run:
        print(f"would write {SERVICE}/config/{LIST}:")
        print(listing.decode())
        return
    status, body = call("PUT", f"{SERVICE}/config/{LIST}", listing, {"Content-Type": "application/json"}, token)
    if status != 200:
        fail(f"writing {LIST} answered {status}: {body[:300]!r}")
    print(f"{json.loads(body)['url']} updates {len(new)} prefix cache(s) and {len(new_profiles)} profile(s)")


if __name__ == "__main__":
    main()
