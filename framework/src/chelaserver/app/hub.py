# SPDX-License-Identifier: Apache-2.0
"""Select GGUFs from a Hugging Face repository and download one pinned snapshot."""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional

from chelaserver.app import catalog
from chelaserver.platform.captured_command import run_captured

MODELS = {model.repo: model.quantization for model in catalog.MODELS}
HEADS = {model.repo: model.head for model in catalog.MODELS if model.head}
REPO = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
GLOB_LITERAL = str.maketrans({"[": "[[]", "*": "[*]", "?": "[?]"})


@dataclass(frozen=True)
class Download:
    model: Path
    projector: Optional[Path] = None


def selection(reference: str) -> tuple[str, str]:
    repo, colon, quant = reference.partition(":")
    if (
        not REPO.fullmatch(repo)
        or ".." in repo
        or "--" in repo
        or any(part.strip(".-") != part for part in repo.split("/"))
    ):
        raise ValueError("-hf requires a Hugging Face repository in owner/name form")
    if colon and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", quant):
        raise ValueError("invalid Hugging Face quantization; use -hff to select an exact GGUF path")
    return repo, quant


def check_filename(name: str) -> None:
    # Reject traversal and Windows drive or alternate-stream syntax on every host.
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts) or re.search(r"[\\:\x00-\x1f]", name):
        raise ValueError("unsafe GGUF filename in Hugging Face repository")
    if sys.platform == "win32" and (
        any(part.rstrip(" .") != part or PureWindowsPath(part).is_reserved() for part in parts)
        or re.search(r'[<>"|?*]', name)
    ):
        raise ValueError(f"GGUF filename cannot be stored on Windows: '{name}'")


def quant_pattern(quant: str) -> re.Pattern[str]:
    return re.compile(r"(?:^|[-._])" + re.escape(quant) + r"(?=[-.]|$)", re.I)


def native_plan(
    binary: str,
    names: Sequence[str],
    quant: str,
    filename: str,
    auto_projector: bool,
    require_unique: bool = False,
) -> tuple[list[str], list[str]]:
    """Ask the installed downloader to select from this revision's already resolved files."""
    request = {
        "files": list(names),
        "quant": quant,
        "filename": filename,
        "auto_projector": auto_projector,
        "require_unique": require_unique,
    }
    result = run_captured([binary, "--ssd-hub-plan"], input_text=json.dumps(request), timeout=30.0)
    if result.returncode:
        errors = [
            line.removeprefix("error: ")
            for line in result.stderr.splitlines()
            if line.startswith("error: ")
        ]
        raise ValueError(
            "the engine cannot plan the Hub download: " + (errors[-1] if errors else "query failed")
        )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError("invalid engine Hub download plan")
    available = set(names)
    groups: list[list[str]] = []
    for key in ("model", "projector"):
        files = value.get(key)
        if not isinstance(files, list) or any(
            not isinstance(name, str) or name not in available for name in files
        ):
            raise ValueError(f"invalid {key} files in engine Hub download plan")
        for name in files:
            check_filename(name)
        groups.append(files)
    model, projector = groups
    if not model or (not auto_projector and projector):
        raise ValueError("invalid model or projector selection in engine Hub download plan")
    return model, projector


def download(
    reference: str,
    revision: str,
    root: Path,
    *,
    binary: str,
    filename: str = "",
    auto_projector: bool = True,
) -> Download:
    repo, quant = selection(reference)
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as error:
        raise ValueError('Hugging Face support requires: pip install "chelaserver[hf]"') from error
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        commit: object = info.sha
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise ValueError("Hugging Face did not return a pinned commit")
        siblings = info.siblings or []
        names = [item.rfilename for item in siblings]
        default_quant = MODELS.get(repo)
        require_unique = False
        if filename:
            check_filename(filename)
        elif default_quant is not None and (
            not quant or quant.casefold() == default_quant.casefold()
        ):
            quant = default_quant
            require_unique = True
        files, projectors = native_plan(
            binary, names, quant, filename, auto_projector, require_unique
        )
        model = files[0]
        projector = projectors[0] if projectors else None
        files.extend(projectors)
        # Keep the tested model's paired draft head available to the launch strategy.
        head = HEADS.get(repo)
        if (
            head is not None
            and head in names
            and default_quant
            and quant_pattern(default_quant).search(PurePosixPath(model).name)
        ):
            check_filename(head)
            files.append(head)
        files = list(dict.fromkeys(files))
        sizes = {
            item.rfilename: item.size
            for item in siblings
            if isinstance(item.size, int) and item.size > 0
        }
        if any(name not in sizes for name in files):
            raise ValueError("Hugging Face did not return the size of every selected GGUF file")
        # One directory per repository: the Hub client compares each file with its
        # metadata, so a commit that leaves a shard unchanged does not fetch it again.
        directory = root / repo.replace("/", "--")
        directory.mkdir(parents=True, exist_ok=True)
        missing = sum(
            sizes[name]
            for name in files
            if not (directory / name).is_file() or (directory / name).stat().st_size != sizes[name]
        )
        # Conservatively require space for whole unfinished shards, plus metadata.
        if missing and shutil.disk_usage(directory).free < missing + 1024**3:
            raise ValueError(f"not enough SSD space: need {missing / 1024**3:.1f} GiB + 1 GiB")
        print(
            f"{repo}: {len(files)} files, {sum(sizes[name] for name in files) / 1024**3:.1f} GiB; "
            f"{directory / model}",
            file=sys.stderr,
        )
        # Preserve relative shard paths and only match the exact selected filenames.
        snapshot_download(
            repo_id=repo,
            revision=commit,
            allow_patterns=[name.translate(GLOB_LITERAL) for name in files],
            local_dir=directory,
            max_workers=2,
        )
        for name in files:
            if not (directory / name).is_file() or (directory / name).stat().st_size != sizes[name]:
                raise ValueError(f"download incomplete: {name}; run the command again to resume")
        return Download(directory / model, directory / projector if projector is not None else None)
    except (OSError, ValueError):
        raise
    except Exception as error:
        # Hub v0.x and v1.x use different HTTP exception hierarchies. Do not echo
        # requests or headers, which may contain HF_TOKEN.
        raise RuntimeError(
            f"Hugging Face download failed ({type(error).__name__}); check connectivity, "
            "the revision and model access (HF_TOKEN), then rerun to resume"
        ) from error
