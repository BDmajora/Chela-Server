#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export and execute a portable CTest CI manifest on test-only shards."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# Executables that may initialize Metal/GPU backends and must run serially on
# shared virtual macOS GPUs when --serial-gpu is enabled.
GPU_TEST_BINARIES = frozenset({
    "test-backend-ops",
    "test-backend-sampler",
    "test-dsv41-candidate",
    "test-gallocr-moe-fusion",
    "test-gallocr-topk-moe-fusion",
    "test-graph-lane",
    "test-model-mlock-buffers",
    "test-opt",
    "test-qwen4-dspark",
    "test-sched-cpu-overlap",
    "test-sched-kv-stream",
    "test-sched-plan-cache",
    "test-sched-uma-zero-copy",
    "test-server-anthropic-stream",
    "test-server-draft-probs",
    "test-server-prompt-cache-cancel",
    "test-server-prompt-cache-native",
    "test-server-prompt-cache-restart",
    "test-spec-adapt",
    "test-ssd-cpu-growable",
    "test-ssd-kv-spill",
    "test-ssd-kv-tensor-limit",
    "test-ssd-spilled-kv-cpu-attn",
    "test-vulkan-keep-awake",
    "test-vulkan-large-ubatch",
    "test-vulkan-vram-tier",
})

_PYTHON_BASENAME = re.compile(r"^python(\d+(\.\d+)*)?(\.exe)?$", re.IGNORECASE)


def estimate(name: str) -> int:
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq3_"):
        return 30
    if name.startswith("ssd_cpu_sink_swiglu_workspace_iq1_"):
        return 32
    if name.startswith("ssd_cpu_sink_swiglu_workspace_"):
        return 10
    if name.startswith("ssd_cpu_sink_swiglu_q2"):
        return 32
    if name.startswith("ssd_cpu_sink_swiglu"):
        return 36
    if name.startswith("ssd_cpu_sink_activation_"):
        return 5
    return {
        "test-kv-cache-grow-deepseek41": 80,
        "test-kv-cache-grow-qwen35moe": 36,
        "test-kv-cache-grow-llama": 24,
        "test-kv-cache-grow-qwen4exp": 24,
        "test-dsv41-engram-layouts": 4,
        "qwen4_dspark": 12,
        "qwen4_tokenizer": 18,
        "sched_cpu_overlap": 12,
        "gallocr_moe_fusion": 8,
        "sched_uma_zero_copy": 18,
        "ssd_spilled_kv_cpu_attn": 20,
        "ssd_kv_spill": 18,
        "ssd_kv_dynamic_q8": 18,
        "ssd_kv_tensor_limit": 20,
        "ssd_cpu_growable": 18,
        "fa_sparse_idx": 18,
        "kv_cache_iswa_state_at": 20,
        "kv_range_mask": 18,
        "test-cpu-softplus": 15,
        "test-gemma4-shared-kv": 14,
        "test-llama-archs-nextn": 28,
        "test-llama-archs-keep-at": 20,
        "test-server-adaptive-prefill": 17,
    }.get(name, 2)


def partition(tests: list[dict], shard: int, count: int) -> list[dict]:
    if not 1 <= shard <= count:
        raise SystemExit(f"Invalid CTest shard {shard}/{count}")
    if len({test["name"] for test in tests}) != len(tests):
        raise SystemExit("CTest CI inventory contains duplicate names")
    groups: list[list[dict]] = [[] for _ in range(count)]
    duration = [0] * count
    ordered = sorted(tests, key=lambda test: (-estimate(test["name"]), test["name"]))
    # Give outlier fixtures (>=70s weight) their own shard on 8+-shard matrices.
    isolated = [test for test in ordered if estimate(test["name"]) >= 70][: max(1, count // 4)]
    if count < 8:
        isolated = []
    for index, test in enumerate(isolated):
        groups[index].append(test)
    for test in ordered[len(isolated) :]:
        index = min(range(len(isolated), count), key=duration.__getitem__)
        groups[index].append(test)
        duration[index] += estimate(test["name"])
    selected = groups[shard - 1]
    if not selected:
        raise SystemExit(f"CTest shard {shard}/{count} has no tests")
    return selected


def _path_variants(root: Path) -> list[str]:
    raw = str(root)
    resolved = str(root.resolve())
    variants = []
    for base in (resolved, raw):
        for form in (base, base.replace("\\", "/"), base.replace("/", "\\")):
            trimmed = form.rstrip("/\\")
            if trimmed and trimmed not in variants:
                variants.append(trimmed)
    return sorted(variants, key=len, reverse=True)


def _relativize(value: str, build_variants: list[str], source_variants: list[str]) -> str:
    flags = re.IGNORECASE if os.name == "nt" else 0
    for token, variants in (("@BUILD@", build_variants), ("@SRC@", source_variants)):
        for prefix in variants:
            pattern = re.compile(re.escape(prefix) + r"(?=$|[/\\])", flags)
            updated = pattern.sub(lambda _: token, value)
            if updated != value:
                return updated.replace("\\", "/")
    return value


def _materialize(value: str, build_dir: Path, source_dir: Path) -> str:
    if value == "@PYTHON@":
        return sys.executable
    out = value.replace("@BUILD@", str(build_dir)).replace("@SRC@", str(source_dir))
    if os.name == "nt" and ("@BUILD@" in value or "@SRC@" in value):
        out = out.replace("/", "\\")
    return out


def _prop(test: dict, name: str, default=None):
    for prop in test.get("properties", []):
        if prop.get("name") == name:
            return prop.get("value")
    return default


def _as_list(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return [part for part in str(value).split(";") if part]


def export_manifest(build_dir: Path, source_dir: Path, output: Path) -> None:
    raw = subprocess.check_output(
        ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1", "-L", "^ci$"],
        text=True,
    )
    data = json.loads(raw)
    build_variants = _path_variants(build_dir)
    source_variants = _path_variants(source_dir)
    entries = []
    extra_files: set[str] = set()
    for test in data["tests"]:
        command = [
            _relativize(arg, build_variants, source_variants)
            for arg in (test.get("command") or [])
        ]
        if command and not command[0].startswith(("@BUILD@", "@SRC@")):
            base = os.path.basename(command[0].replace("\\", "/"))
            if _PYTHON_BASENAME.match(base):
                command[0] = "@PYTHON@"
        for arg in command:
            if arg.startswith("@BUILD@/"):
                rel = arg[len("@BUILD@/"):]
                if not rel.startswith("bin/"):
                    candidate = build_dir / rel
                    if candidate.is_file():
                        extra_files.add(rel)
        workdir = _prop(test, "WORKING_DIRECTORY", str(build_dir))
        workdir = _relativize(str(workdir), build_variants, source_variants)
        env_raw = _prop(test, "ENVIRONMENT", []) or []
        env_norm = [_relativize(str(item), build_variants, source_variants) for item in env_raw]
        entries.append({
            "name": test["name"],
            "command": command,
            "labels": list(_prop(test, "LABELS", []) or []),
            "working_directory": workdir,
            "environment": env_norm,
            "timeout": _prop(test, "TIMEOUT", 300),
            "skip_return_code": _prop(test, "SKIP_RETURN_CODE", None),
            "pass_regex": _as_list(_prop(test, "PASS_REGULAR_EXPRESSION")),
            "fail_regex": _as_list(_prop(test, "FAIL_REGULAR_EXPRESSION")),
            "will_fail": bool(_prop(test, "WILL_FAIL", False)),
            "run_serial": bool(_prop(test, "RUN_SERIAL", False)),
        })
    payload = {
        "version": 1,
        "tests": entries,
        "extra_files": sorted(extra_files),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    paths_file = output.with_name("ci-bundle-paths.txt")
    rel_manifest = output.resolve().relative_to(build_dir.resolve()).as_posix() if output.resolve().is_relative_to(build_dir.resolve()) else output.name
    bundle_paths = ["bin", rel_manifest, *sorted(extra_files)]
    paths_file.write_text("\n".join(bundle_paths) + "\n", encoding="utf-8")
    print(f"Exported {len(entries)} CI tests ({len(extra_files)} extra build files) to {output}")


_PARALLEL_DEVICE_EXACT = frozenset(
    {
        "ssd_cpu_sink_swiglu",
        "ssd_cpu_sink_swiglu_ordinary",
        "ssd_cpu_sink_swiglu_q2",
        "ssd_cpu_sink_swiglu_q2_ordinary",
    }
)

_PARALLEL_DEVICE_PREFIXES = (
    "ssd_cpu_sink_activation_",
    "ssd_cpu_sink_early_t",
    "ssd_cpu_sink_poll_t",
    "ssd_cpu_sink_poll_early",
    "ssd_cpu_sink_role_major_",
    "ssd_cpu_sink_nonblocking_down_",
    "ssd_cpu_sink_ordinary_schedule_",
)


def _needs_serial(entry: dict, serial_gpu: bool) -> bool:
    labels = set(entry.get("labels", []))
    name = entry.get("name", "")
    if entry.get("run_serial"):
        return True
    if ("device" in labels or "cgroup" in labels or "envelope" in labels) and not (
        name in _PARALLEL_DEVICE_EXACT or name.startswith(_PARALLEL_DEVICE_PREFIXES)
    ):
        return True
    if not serial_gpu:
        return False
    cmd0 = entry["command"][0] if entry.get("command") else ""
    stem = Path(cmd0.replace("\\", "/")).stem.lower()
    return stem in GPU_TEST_BINARIES


def _evaluate_outcome(entry: dict, returncode: int, output: str) -> tuple[bool, bool]:
    skip_code = entry.get("skip_return_code")
    if skip_code is not None and returncode == int(skip_code):
        return False, True
    fail_regex = entry.get("fail_regex") or []
    pass_regex = entry.get("pass_regex") or []
    if any(re.search(pat, output) for pat in fail_regex):
        passed = False
    elif pass_regex:
        passed = any(re.search(pat, output) for pat in pass_regex)
    else:
        passed = returncode == 0
    if entry.get("will_fail"):
        passed = not passed
    return passed, False


def _run_one(entry: dict, build_dir: Path, source_dir: Path, base_env: dict[str, str]) -> tuple[str, bool, bool, float, str]:
    cmd = [_materialize(arg, build_dir, source_dir) for arg in (entry.get("command") or [])]
    if not cmd:
        return entry["name"], False, False, 0.0, "Missing test command (target was not built)"
    cwd = Path(_materialize(entry["working_directory"], build_dir, source_dir))
    cwd.mkdir(parents=True, exist_ok=True)
    env = dict(base_env)
    for item in entry.get("environment", []):
        if "=" in item:
            key, val = item.split("=", 1)
            env[key] = _materialize(val, build_dir, source_dir)
    timeout = entry.get("timeout") or 300
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed = time.monotonic() - start
        output = proc.stdout or ""
        passed, skipped = _evaluate_outcome(entry, proc.returncode, output)
        if not passed and not skipped:
            output = f"Exit code {proc.returncode} for {cmd}\n{output}"
        return entry["name"], passed, skipped, elapsed, output
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - start
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return entry["name"], False, False, elapsed, f"Timeout after {timeout}s\n{out}"
    except OSError as exc:
        elapsed = time.monotonic() - start
        return entry["name"], False, False, elapsed, f"Launch failed for {cmd}: {exc}"


def run_manifest(
    manifest_path: Path,
    build_dir: Path,
    source_dir: Path,
    shard: int,
    shards: int,
    jobs: int,
    serial_gpu: bool,
) -> int:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = partition(data["tests"], shard, shards)
    portable = [entry for entry in selected if not _needs_serial(entry, serial_gpu)]
    serial = [entry for entry in selected if _needs_serial(entry, serial_gpu)]
    print(
        f"Manifest shard {shard}/{shards}: {len(portable)} parallel and {len(serial)} serial tests "
        f"of {len(data['tests'])} (jobs={jobs}, serial_gpu={serial_gpu})",
        flush=True,
    )

    base_env = dict(os.environ)
    bin_dir = str((build_dir / "bin").resolve())
    if sys.platform.startswith("linux"):
        prev = base_env.get("LD_LIBRARY_PATH", "")
        base_env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    elif sys.platform == "darwin":
        prev = base_env.get("DYLD_LIBRARY_PATH", "")
        base_env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    elif os.name == "nt":
        prev = base_env.get("PATH", "")
        base_env["PATH"] = f"{bin_dir};{prev}" if prev else bin_dir

    failures: list[tuple[str, str]] = []
    skips: list[str] = []
    done = 0
    total = len(selected)

    def record(name: str, passed: bool, skipped: bool, elapsed: float, output: str) -> None:
        nonlocal done
        done += 1
        if skipped:
            print(f"[{done}/{total}] Test {name} ... ***Skipped {elapsed:.2f} sec", flush=True)
            skips.append(name)
        elif passed:
            print(f"[{done}/{total}] Test {name} ... Passed {elapsed:.2f} sec", flush=True)
        else:
            print(f"[{done}/{total}] Test {name} ... ***Failed {elapsed:.2f} sec", flush=True)
            failures.append((name, output))

    if portable:
        workers = max(1, min(jobs, len(portable)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, entry, build_dir, source_dir, base_env) for entry in portable]
            for future in as_completed(futures):
                record(*future.result())

    for entry in serial:
        record(*_run_one(entry, build_dir, source_dir, base_env))

    for name, output in failures:
        print(f"\n=== FAILED: {name} ===\n{output}", file=sys.stderr, flush=True)
    if skips:
        print(f"\nUnexpected skipped tests: {', '.join(skips)}", file=sys.stderr, flush=True)
    if failures or skips:
        return 1
    print(f"All {total} tests in shard {shard}/{shards} passed.", flush=True)
    return 0


def shard_targets(build_dir: Path, shard: int, shards: int) -> list[str]:
    build_dir = build_dir.resolve()
    raw = subprocess.check_output(
        ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1", "-L", "^ci$"],
        text=True,
    )
    tests = json.loads(raw)["tests"]
    return _targets_for_tests(build_dir, tests, shard, shards)


def _ctest_testfile_tokens(build_dir: Path) -> dict[str, list[str]]:
    by_name: dict[str, list[str]] = {}
    for path in sorted(build_dir.rglob("CTestTestfile.cmake")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^\s*add_test\((.+)\)\s*$", line)
            if not m:
                continue
            tokens = [
                t[0] or t[1] or t[2]
                for t in re.findall(r'\[=\[(.*?)\]=\]|"((?:[^"\\]|\\.)*)"|([^\s"]+)', m.group(1))
            ]
            if len(tokens) >= 2:
                by_name[tokens[0]] = tokens[1:]
    return by_name


def _targets_for_tests(build_dir: Path, tests: list[dict], shard: int, shards: int) -> list[str]:
    selected = partition(tests, shard, shards)
    testfile_tokens = _ctest_testfile_tokens(build_dir)
    ninja = build_dir / "build.ninja"
    valid = (
        set(
            re.findall(
                r"^build ([A-Za-z0-9_.+-]+): phony\b", ninja.read_text(encoding="utf-8"), re.M
            )
        )
        if ninja.is_file()
        else None
    )
    build_prefixes = [v.rstrip("/") + "/" for v in _path_variants(build_dir)]
    found: set[str] = set()
    for test in selected:
        props = {p["name"]: p["value"] for p in test.get("properties", [])}
        tokens = list(test.get("command") or testfile_tokens.get(test["name"], []))
        for item in props.get("ENVIRONMENT", []) or []:
            if "=" in item:
                tokens.append(item.split("=", 1)[1])
        for token in tokens:
            norm = token.replace("\\", "/")
            for prefix in build_prefixes:
                if norm.startswith(prefix):
                    rel = norm[len(prefix) :]
                    if rel.startswith("bin/"):
                        stem = Path(rel).stem
                        if valid is None or stem in valid:
                            found.add(stem)
                    break
        if "server" in test["name"].lower() and (valid is None or "inferssd-server" in valid):
            found.add("inferssd-server")
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--build-dir", type=Path, required=True)
    p_exp.add_argument("--source-dir", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, required=True)

    p_tgt = sub.add_parser("targets")
    p_tgt.add_argument("--build-dir", type=Path, required=True)
    p_tgt.add_argument("--shard", type=int, required=True)
    p_tgt.add_argument("--shards", type=int, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--build-dir", type=Path, required=True)
    p_run.add_argument("--source-dir", type=Path, required=True)
    p_run.add_argument("--shard", type=int, required=True)
    p_run.add_argument("--shards", type=int, required=True)
    p_run.add_argument("--jobs", type=int, required=True)
    p_run.add_argument("--serial-gpu", action="store_true")

    args = parser.parse_args()
    if args.cmd == "export":
        export_manifest(args.build_dir, args.source_dir, args.output)
        return 0
    if args.cmd == "targets":
        for name in shard_targets(args.build_dir, args.shard, args.shards):
            print(name)
        return 0
    return run_manifest(
        args.manifest,
        args.build_dir,
        args.source_dir,
        args.shard,
        args.shards,
        args.jobs,
        args.serial_gpu,
    )


if __name__ == "__main__":
    raise SystemExit(main())
