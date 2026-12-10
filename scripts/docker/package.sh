#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Put an engine build and the framework in PACKAGE as the Docker image holds them
# (scripts/docker/cuda.Dockerfile): the engine descriptor with every path relative to it, the binaries
# and libraries in bin, the chat templates, the licenses, and a virtual environment with the
# framework.
#
# Usage, from the repository root: scripts/docker/package.sh BUILD PACKAGE
set -eu
build=$1
package=$2

mkdir -p "$package/bin" "$package/templates" "$package/licenses"
python3 scripts/engine-resources.py --build "$build" --output "$package/engine-resources.json"
cp -P "$build"/bin/*.so* "$package/bin/"
python3 - "$package" <<'PY'
import json
import shutil
import sys
from pathlib import Path

package = Path(sys.argv[1])
descriptor = package / "engine-resources.json"
data = json.loads(descriptor.read_text(encoding="utf-8"))


def place(path, folder):
    path = Path(path)
    target = package / folder / path.name
    if not target.exists():
        shutil.copy2(path, target)
    return folder + "/" + path.name


data["binary"] = place(data["binary"], "bin")
data["templates"] = {name: place(path, "templates") for name, path in data["templates"].items()}
data["probes"] = {name: place(path, "bin") for name, path in data["probes"].items()}
descriptor.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
cp LICENSE NOTICE "$package/licenses/"
cp engine/LICENSE "$package/licenses/LICENSE-llama.cpp"
cp engine/licenses/* "$package/licenses/"
python3 -m venv "$package/venv"
"$package/venv/bin/pip" install --no-cache-dir --disable-pip-version-check "./framework[hf]"
