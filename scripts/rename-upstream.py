#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Give an InferSSD source tree Chela Server's names.

Chela Server is built on InferSSD (https://github.com/wici-ai/inferssd) and
renames it throughout. Merging a later InferSSD goes through the same renaming,
so that only upstream's changes are left to merge:

    git fetch inferssd
    python3 scripts/rename-upstream.py --commit OLD inferssd/main

renames the trees of OLD (the InferSSD commit merged last; `git log
--grep='^InferSSD-commit:'` finds it) and of inferssd/main, writes them as two
commits and prints the command that merges their difference.

    python3 scripts/rename-upstream.py --apply

renames the files of the checkout in place.

Names that identify upstream itself stay: its repository and its web services,
the attribution in NOTICE, and the licenses.
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

# Attribution, third-party sources, and this script's own documentation.
KEEP = re.compile(
    r"^(NOTICE|LICENSE|scripts/rename-upstream\.py|engine/vendor/|engine/licenses/|engine/LICENSE|docs/upstream\.md)"
)
# Upstream's repository and services.
UPSTREAM = re.compile(
    r"wici-ai/inferssd(?:-[a-z-]+)?|wici\.ai/(?:[A-Za-z0-9_-]+/)*inferssd|wici-ai\.inferssd"
)
RULES = [
    # the native server
    (re.compile(r"inferssd-server"), "chelaserver"),
    (re.compile(r"inferssd_server"), "chelaserver_server"),
    # the Python launcher, a command of its own beside the native server
    (re.compile(r"(?<=bin/)inferssd(?![-_./\w])|(?<=bin\\)inferssd(?![-_./\\\w])"), "chela-server"),
    (re.compile(r"\binferssd(?=\.(?:exe|cmd)\b)"), "chela-server"),
    (re.compile(r"\binferssd(?= (?:serve|cli|profile|--version|--help|-h)\b)"), "chela-server"),
    (re.compile(r"InferSSD(?=\w)|(?<=project\()InferSSD|(?<=[\w-])InferSSD"), "ChelaServer"),
    (re.compile(r"\b([Aa])n (?=InferSSD|INFERSSD|inferssd)"), r"\1 "),
    (re.compile(r"InferSSD"), "Chela Server"),
    (re.compile(r"INFERSSD"), "CHELASERVER"),
    (re.compile(r"inferssd"), "chelaserver"),
]
PATH_RULES = [(re.compile(r"inferssd-server"), "chelaserver"), (re.compile(r"inferssd"), "chelaserver")]


def rename_text(text):
    kept = []

    def hold(match):
        kept.append(match.group(0))
        return f"\x00{len(kept) - 1}\x00"

    text = UPSTREAM.sub(hold, text)
    for pattern, name in RULES:
        text = pattern.sub(name, text)
    return re.sub("\x00(\\d+)\x00", lambda match: kept[int(match.group(1))], text)


def rename_path(path):
    for pattern, name in PATH_RULES:
        path = pattern.sub(name, path)
    return path


def rename_bytes(path, data):
    """The renamed contents of PATH, or DATA as it is."""
    if KEEP.match(path) or b"inferssd" not in data.lower() or b"\0" in data:
        return data
    try:
        return rename_text(data.decode("utf-8")).encode("utf-8")
    except UnicodeDecodeError:
        return data


def git(*args, data=None, env=None):
    return subprocess.run(
        ["git", *args], check=True, input=data, stdout=subprocess.PIPE, env=env
    ).stdout


def apply(root):
    for name in git("-C", str(root), "ls-files", "-z").decode().split("\0"):
        path = root / name
        if not name or path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        renamed = rename_bytes(name, data)
        if renamed != data:
            path.write_bytes(renamed)
        target = rename_path(name) if not KEEP.match(name) else name
        if target != name:
            (root / target).parent.mkdir(parents=True, exist_ok=True)
            git("-C", str(root), "mv", name, target)


def renamed_tree(commit):
    """The tree of COMMIT with every name and path changed."""
    entries = []
    found = [
        line.split("\t", 1) for line in git("ls-tree", "-r", "-z", commit).decode().split("\0") if line
    ]
    hits = git("grep", "-I", "-i", "-l", "-z", "inferssd", commit).decode().split("\0")
    prefix = len(commit) + 1
    changed = {hit[prefix:] for hit in hits if hit}
    for info, path in found:
        mode, _, blob = info.split()
        if path in changed and mode != "120000":
            data = git("cat-file", "blob", blob)
            renamed = rename_bytes(path, data)
            if renamed != data:
                blob = git("hash-object", "-w", "--stdin", data=renamed).decode().strip()
        entries.append(f"{mode} {blob}\t{path if KEEP.match(path) else rename_path(path)}")
    with tempfile.TemporaryDirectory() as folder:
        env = {**os.environ, "GIT_INDEX_FILE": os.path.join(folder, "index")}
        git("update-index", "-z", "--index-info", data=("\0".join(entries) + "\0").encode(), env=env)
        return git("write-tree", env=env).decode().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="rename the checkout's files in place")
    parser.add_argument("--commit", nargs=2, metavar=("OLD", "NEW"), help="rename two upstream commits")
    args = parser.parse_args()
    if args.apply:
        apply(pathlib.Path(git("rev-parse", "--show-toplevel").decode().strip()))
        return 0
    if not args.commit:
        parser.error("give --apply or --commit OLD NEW")
    old, new = (git("rev-parse", "--verify", f"{name}^{{commit}}").decode().strip() for name in args.commit)
    base = git("commit-tree", renamed_tree(old), "-m", f"InferSSD {old[:12]}, renamed").decode().strip()
    tip = git("commit-tree", renamed_tree(new), "-p", base, "-m", f"InferSSD {new[:12]}, renamed").decode().strip()
    print(f"git cherry-pick --no-commit {tip}   # then commit with the trailer InferSSD-commit: {new}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
