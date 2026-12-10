#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build Chela Server into one archive for Apple silicon: the engine, its probes and a Python of its
# own with the framework, in a directory that runs wherever it is unpacked, on any Apple silicon
# Mac with macOS 15 or later. Making it needs what a source build needs (Xcode or the Command Line
# Tools, CMake, Ninja, and the branch's Git history for the build number); the Mac that unpacks it
# needs none of them. See docs/macos-package.md.
#
# Usage: scripts/package-macos.sh [OUTPUT_DIR]      (default: dist)
#
# OUTPUT_DIR receives chelaserver-<version>-macos-arm64.tar.gz, named by the build's version
# (<yymmdd>.<build>), and beside it a .json that describes it for scripts/publish-package.py.
# CHELASERVER_JOBS sets the build parallelism (default: every CPU).
set -eu

# A relocatable CPython (python-build-standalone), pinned by its checksum.
PYTHON_VERSION=3.12.16
PYTHON_RELEASE=20261026
PYTHON_SHA256=353d5f1b4fd2715e7053f12f068435d5bbad16b91e057006b5d01e0925709a7e
PYTHON_URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/cpython-$PYTHON_VERSION%2B$PYTHON_RELEASE-aarch64-apple-darwin-install_only_stripped.tar.gz"
# The oldest macOS the package runs on.
MACOS_MINIMUM=15.0

die() { printf 'package-macos: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s):$(uname -m)" = Darwin:arm64 ] || die 'run this on an Apple silicon Mac'
root=$(cd -P "$(dirname "$0")/.." && pwd)
out=${1:-"$root/dist"}
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
jobs=${CHELASERVER_JOBS:-$(sysctl -n hw.ncpu)}
[ "$(git -C "$root" rev-parse --is-shallow-repository)" = false ] ||
    die 'the build number is the commit count: clone with the history (not --depth)'

build=${CHELASERVER_BUILD_DIR:-"$root/build-package-macos"}
# The preset a source build uses, but for every Apple silicon CPU: without -mcpu or -march,
# Apple's clang targets the M1. Each binary finds its libraries beside it (@loader_path), not in
# the build directory; the server is built without OpenSSL, since the framework downloads models;
# and the oldest macOS is fixed.
cmake --preset macos-metal -B "$build" \
    -DGGML_NATIVE=OFF \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_MINIMUM" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH=@loader_path \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build" --parallel "$jobs" --target chelaserver chelaserver-cpuprobe chelaserver-ssdprobe

stage=$(mktemp -d "${TMPDIR:-/tmp}/chelaserver-package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
package="$stage/package"
mkdir -p "$package/bin" "$package/templates" "$package/licenses"
# The libraries keep their version links; each binary names @rpath/lib<name>.0.dylib.
cp -P "$build"/bin/*.dylib "$package/bin/"

# Reuse the verified Python runtime and pinned third-party wheels when CHELASERVER_PACKAGE_CACHE is set.
py_cached=0
py_cache_dir=
py_recipe=
if [ -n "${CHELASERVER_PACKAGE_CACHE:-}" ]; then
    mkdir -p "$CHELASERVER_PACKAGE_CACHE"
    script_hash=$(shasum -a 256 "$root/scripts/package-macos.sh" | awk '{print $1}')
    req_hash=$(shasum -a 256 "$root/scripts/package-macos-requirements.txt" | awk '{print $1}')
    py_recipe="$script_hash-$req_hash"
    py_cache_dir="$CHELASERVER_PACKAGE_CACHE/py-$(printf '%s' "$script_hash" | cut -c1-12)-$(printf '%s' "$req_hash" | cut -c1-12)"
    if [ -x "$py_cache_dir/python/bin/python3" ] && [ -f "$py_cache_dir/ready" ] &&
        [ -f "$py_cache_dir/python-bin" ] &&
        [ "$(cat "$py_cache_dir/ready")" = "$py_recipe" ]; then
        echo 'Using the cached Python distribution and pinned wheels.'
        cp -cR "$py_cache_dir/python" "$package/python" 2>/dev/null || cp -a "$py_cache_dir/python" "$package/python"
        cp "$py_cache_dir/python-bin" "$stage/python-bin"
        py_cached=1
    fi
fi

if [ "$py_cached" -eq 0 ]; then
    py_archive="$stage/python.tar.gz"
    if [ -n "${CHELASERVER_PACKAGE_CACHE:-}" ] && [ -f "$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.tar.gz" ] &&
        printf '%s  %s\n' "$PYTHON_SHA256" "$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.tar.gz" | shasum -a 256 -c - >/dev/null 2>&1; then
        cp "$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.tar.gz" "$py_archive"
    else
        curl -fsSL --retry 3 -o "$py_archive" "$PYTHON_URL"
        printf '%s  %s\n' "$PYTHON_SHA256" "$py_archive" | shasum -a 256 -c - >/dev/null ||
            die 'the Python download does not match its checksum'
        if [ -n "${CHELASERVER_PACKAGE_CACHE:-}" ]; then
            py_tmp="$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.$$.tmp"
            cp "$py_archive" "$py_tmp" && mv -f "$py_tmp" "$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.tar.gz" || rm -f "$py_tmp"
        fi
    fi
    tar -xzf "$py_archive" -C "$package"
    ls "$package/python/bin" >"$stage/python-bin"
fi

python="$package/python/bin/python3"
pip() { "$python" -m pip --disable-pip-version-check --no-cache-dir "$@"; }
if [ "$py_cached" -eq 0 ]; then
    # Only the pinned wheels, then cache the base Python + wheels before installing the framework.
    pip install --no-warn-script-location --only-binary=:all: --require-hashes \
        -r "$root/scripts/package-macos-requirements.txt"
    if [ -n "$py_cache_dir" ] && [ ! -f "$py_cache_dir/ready" ]; then
        py_pending="$py_cache_dir.$$.tmp"
        rm -rf "$py_pending"
        mkdir -p "$py_pending"
        if (cp -cR "$package/python" "$py_pending/python" 2>/dev/null || cp -a "$package/python" "$py_pending/python") &&
            cp "$stage/python-bin" "$py_pending/python-bin" &&
            printf '%s\n' "$py_recipe" >"$py_pending/ready"; then
            if mv "$py_pending" "$py_cache_dir" 2>/dev/null; then
                rm -f "$CHELASERVER_PACKAGE_CACHE/$PYTHON_SHA256.tar.gz"
            else
                rm -rf "$py_pending"
            fi
        else
            rm -rf "$py_pending"
        fi
    fi
fi
pip install --no-warn-script-location --no-deps --no-build-isolation --no-index "$root/framework"
pip uninstall -y -q setuptools pip
# What the framework never uses: Tcl/Tk and IDLE, what only builds against or teaches Python, and
# libpython, which bin/python3 does not load. pip's commands go too: their first line names this
# staging directory, and bin/chela-server replaces them.
for command in "$package"/python/bin/*; do
    grep -qxF "$(basename "$command")" "$stage/python-bin" || rm -f "$command"
done
lib="$package/python/lib"
stdlib="$lib/python${PYTHON_VERSION%.*}"
rm -rf "$package/python/include" "$package/python/share" "$lib/pkgconfig" "$lib"/libpython* \
    "$lib"/libtcl* "$lib"/libtk* "$lib"/tcl* "$lib"/tk* "$lib"/itcl* "$lib"/thread* \
    "$stdlib"/config-* "$stdlib/ensurepip" "$stdlib/idlelib" "$stdlib/tkinter" \
    "$stdlib/turtledemo" "$stdlib/turtle.py" "$stdlib/lib2to3" "$stdlib/pydoc_data" \
    "$stdlib"/lib-dynload/_tkinter.* \
    "$package"/python/bin/*-config "$package"/python/bin/idle* "$package"/python/bin/2to3* \
    "$package"/python/bin/pydoc* "$package"/python/bin/pip*

"$python" "$root/scripts/engine-resources.py" --build "$build" --output "$stage/engine-resources.json"
# The descriptor with every path relative to it and the files it names copied beside it, and the
# package's name.
"$python" -I - "$stage/engine-resources.json" "$package" "$stage/name" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path

from chelaserver.version import label

source, package, named = map(Path, sys.argv[1:])
data = json.loads(source.read_text(encoding="utf-8"))
if os.environ.get("GITHUB_ACTIONS") == "true":
    # CI checks out an exact commit; the branch it ran for names it, as on Windows.
    data["branch"] = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME") or data["branch"]


def place(path, folder):
    path = Path(path)
    target = package / folder / path.name
    if not target.exists():
        shutil.copy2(path, target)
    return folder + "/" + path.name


data["binary"] = place(data["binary"], "bin")
data["templates"] = {name: place(path, "templates") for name, path in data["templates"].items()}
data["probes"] = {name: place(path, "bin") for name, path in data["probes"].items()}
(package / "engine-resources.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
if not label(data.get("build"), data.get("date"), data.get("revision")) or not data.get("version"):
    sys.exit("package-macos: the build has no version, build number, day and commit")
named.write_text(f"chelaserver-{data['version']}-macos-arm64\n", encoding="utf-8")
PY
name=$(cat "$stage/name")
cp "$root/LICENSE" "$root/NOTICE" "$package/licenses/"
cp "$root/engine/LICENSE" "$package/licenses/LICENSE-llama.cpp"
cp "$root"/engine/licenses/* "$package/licenses/"

cat >"$package/bin/chela-server" <<'EOF'
#!/bin/sh
# The chelaserver command, on this package's own Python, wherever the package is.
root=$(cd -P "$(dirname "$0")/.." && pwd)
export CHELASERVER_RESOURCES="${CHELASERVER_RESOURCES:-$root/engine-resources.json}"
exec "$root/python/bin/python3" -I -c '
import sys
sys.argv[0] = "chela-server"
from chelaserver.cli import main
sys.exit(main())
' "$@"
EOF
cat >"$package/activate" <<'EOF'
#!/bin/sh
# Make this unpacked package the installed engine, as scripts/install.sh does for a source build:
# point CHELASERVER_HOME/current at it and write the chelaserver command into CHELASERVER_BIN_DIR.
set -eu
root=$(cd -P "$(dirname "$0")" && pwd)
home=${CHELASERVER_HOME:-"$HOME/.local/share/chelaserver"}
bin_dir=${CHELASERVER_BIN_DIR:-"$HOME/.local/bin"}
case "$home:$bin_dir" in
    /*:/*) ;;
    *) echo 'chelaserver: CHELASERVER_HOME and CHELASERVER_BIN_DIR must be absolute paths.' >&2; exit 1 ;;
esac
"$root/bin/chela-server" cli --help >/dev/null
"$root/bin/chela-server" serve --help >/dev/null
mkdir -p "$home" "$bin_dir"
exec "$root/python/bin/python3" -I - "$root" "$home" "$bin_dir" <<'PY'
import os
import shlex
import sys
import tempfile
from pathlib import Path

release, home, bindir = map(Path, sys.argv[1:])
wrapper = "#!/bin/sh\n"
wrapper += "export CHELASERVER_HOME=${CHELASERVER_HOME:-" + shlex.quote(str(home)) + "}\n"
wrapper += "export CHELASERVER_RESOURCES=${CHELASERVER_RESOURCES:-" + shlex.quote(str(release / "engine-resources.json")) + "}\n"
wrapper += "exec " + shlex.quote(str(release / "bin/chela-server")) + ' "$@"\n'
with tempfile.NamedTemporaryFile(mode="w", dir=bindir, prefix=".chelaserver-", delete=False) as stream:
    stream.write(wrapper)
    temporary = Path(stream.name)
try:
    temporary.chmod(0o755)
    link = home / (".current-" + os.urandom(4).hex())
    link.symlink_to(release, target_is_directory=True)
    os.replace(link, home / "current")
    os.replace(temporary, bindir / "chela-server")
finally:
    temporary.unlink(missing_ok=True)
print("Installed: " + str(bindir / "chela-server"))
PY
EOF
chmod 755 "$package/bin/chela-server" "$package/activate"

# The package must answer before it is archived.
"$package/bin/chela-server" --version --json >"$stage/version.json"
"$package/bin/chela-server" serve --help >/dev/null

mv "$package" "$stage/$name"
python="$stage/$name/python/bin/python3"
mkdir -p "$out"
if command -v pigz >/dev/null 2>&1; then
    if [ "${CHELASERVER_ARCHIVE_FAST:-0}" = 1 ]; then
        COPYFILE_DISABLE=1 tar -C "$stage" -cf - "$name" | pigz -1 >"$out/$name.tar.gz"
    else
        COPYFILE_DISABLE=1 tar -C "$stage" -cf - "$name" | pigz >"$out/$name.tar.gz"
    fi
elif [ "${CHELASERVER_ARCHIVE_FAST:-0}" = 1 ]; then
    COPYFILE_DISABLE=1 tar -C "$stage" -cf - "$name" | gzip -1 >"$out/$name.tar.gz"
else
    COPYFILE_DISABLE=1 tar -C "$stage" -czf "$out/$name.tar.gz" "$name"
fi
# What scripts/publish-package.py publishes as the package list, less the URL it is given.
"$python" -I - "$stage/version.json" "$out/$name.tar.gz" "$MACOS_MINIMUM" >"$out/$name.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

version, archive, minimum = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
name = archive.name[: -len(".tar.gz")]
fields = ("version", "tag", "build", "revision", "date", "branch", "label")
print(json.dumps({
    "schema": "chelaserver-package 1",
    "name": name,
    **{key: version[key] for key in fields},
    "platform": "darwin-arm64",
    "minimum_macos": minimum,
    "file": archive.name,
    "size": archive.stat().st_size,
    "sha256": digest,
}, indent=2))
PY
printf 'Packaged %s (%s)\n' "$out/$name.tar.gz" "$(du -h "$out/$name.tar.gz" | cut -f1)"
