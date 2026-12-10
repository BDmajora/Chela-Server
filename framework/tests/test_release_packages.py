import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "prepare_release_assets", ROOT / "scripts/prepare-release-assets.py"
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
REVISION = "1" * 40


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "source"
    (root / "scripts").mkdir(parents=True)
    for name in ("install.sh", "install.ps1"):
        shutil.copyfile(ROOT / "scripts" / name, root / "scripts" / name)
    directories = {}
    for suffix, (platform, extension, _) in release.PACKAGES.items():
        directory = tmp_path / suffix
        directory.mkdir()
        name = f"chelaserver-261109.250-{suffix}"
        archive = directory / (name + extension)
        archive.write_bytes((suffix + " checked package").encode())
        package = {
            "schema": "chelaserver-package 1",
            "name": name,
            "platform": platform,
            "file": archive.name,
            "size": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "version": "261109.250",
            "tag": "261109.250",
            "revision": REVISION,
            "build": 250,
            "date": "2026-11-09",
            "label": "261109.250.1111111",
        }
        (directory / (name + ".json")).write_text(json.dumps(package))
        directories[suffix] = directory
    return root, directories, tmp_path / "assets"


def prepare(inputs, tag="261109.250", revision=REVISION, signed_installer=None):
    root, directories, output = inputs
    return release.prepare(
        root, directories, output, tag, revision, "wici-ai/inferssd", signed_installer
    )


SIGNATURE = b"\r\n# SIG # Begin signature block\r\n# MIIx\r\n# SIG # End signature block\r\n"


def test_one_release_contains_every_package_and_both_pinned_installers(inputs):
    root, _, output = inputs
    originals = {
        name: (root / "scripts" / name).read_bytes() for name in ("install.sh", "install.ps1")
    }
    files = prepare(inputs)
    assert len(files) == 8 and set(files) == {p.name for p in output.iterdir()}
    assert {
        "install.sh",
        "install.ps1",
        "latest-macos.json",
        "latest-windows-vulkan.json",
        "latest-windows-cuda.json",
    } <= set(files)
    for platform, _, listing in release.PACKAGES.values():
        package = json.loads((output / listing).read_text())
        assert package["platform"] == platform and package["revision"] == REVISION
        assert (
            package["url"]
            == "https://github.com/wici-ai/inferssd/releases/download/261109.250/" + package["file"]
        )
        assert (output / package["file"]).exists()
    shell = (output / "install.sh").read_text()
    powershell = (output / "install.ps1").read_text()
    assert "DEFAULT_REF=261109.250" in shell
    assert (
        "PACKAGES=https://github.com/wici-ai/inferssd/releases/download/261109.250/latest-macos.json"
        in shell
    )
    assert "$DefaultRef = '261109.250'" in powershell
    base = "https://github.com/wici-ai/inferssd/releases/download/261109.250/"
    assert f"$VulkanPackages = '{base}latest-windows-vulkan.json'" in powershell
    assert f"$CudaPackages = '{base}latest-windows-cuda.json'" in powershell
    for name, original in originals.items():
        assert (root / "scripts" / name).read_bytes() == original


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", "261109.251"),
        ("tag", None),
        ("tag", "261109.251"),
        ("tag", "v261109.250"),
        ("name", "chelaserver-261109.250.1111111-windows-x64-cuda"),
        ("revision", "2" * 40),
        ("build", 251),
        ("label", "another-build"),
        ("sha256", "0" * 64),
        ("size", 1),
    ],
)
def test_other_version_commit_build_or_changed_bytes_cannot_enter_a_release(inputs, field, value):
    _, directories, output = inputs
    listing = next(directories["windows-x64-cuda"].glob("*.json"))
    package = json.loads(listing.read_text())
    package[field] = value
    listing.write_text(json.dumps(package))
    with pytest.raises(ValueError):
        prepare(inputs)
    assert not output.exists()


def test_missing_platform_and_existing_assets_are_not_silently_replaced(inputs):
    _, directories, output = inputs
    manifest = next(directories["windows-x64-vulkan"].glob("*.json"))
    saved = manifest.read_bytes()
    manifest.unlink()
    with pytest.raises(ValueError, match="expected one checked"):
        prepare(inputs)
    manifest.write_bytes(saved)
    output.mkdir()
    existing = output / "install.ps1"
    existing.write_text("published bytes")
    with pytest.raises(ValueError, match="existing assets were preserved"):
        prepare(inputs)
    assert existing.read_text() == "published bytes"


def test_the_signed_pinned_installer_is_published_byte_for_byte(inputs, tmp_path):
    root, _, output = inputs
    pinned = release.pinned_powershell(root, "261109.250", "wici-ai/inferssd")
    signed = tmp_path / "signed-install.ps1"
    signed.write_bytes(pinned.encode() + SIGNATURE)
    prepare(inputs, signed_installer=signed)
    assert (output / "install.ps1").read_bytes() == signed.read_bytes()
    assert "$DefaultRef = '261109.250'" in pinned


@pytest.mark.parametrize(
    "change",
    [
        lambda body: body.replace(b"261109.250", b"261109.249", 1) + SIGNATURE,
        lambda body: body + b"Write-Output 'added'\n" + SIGNATURE,
        lambda body: body,
    ],
)
def test_a_signed_installer_must_be_the_pinned_installer(inputs, tmp_path, change):
    root, _, output = inputs
    pinned = release.pinned_powershell(root, "261109.250", "wici-ai/inferssd").encode()
    signed = tmp_path / "signed-install.ps1"
    signed.write_bytes(change(pinned))
    with pytest.raises(ValueError, match="pinned installer"):
        prepare(inputs, signed_installer=signed)
    assert not output.exists()


def test_the_signing_job_writes_the_same_pinned_installer(tmp_path):
    written = tmp_path / "out" / "install.ps1"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare-release-assets.py"),
            "--pinned-install-ps1",
            str(written),
            "--tag",
            "261109.250",
            "--repository",
            "wici-ai/inferssd",
        ],
        check=True,
    )
    expected = release.pinned_powershell(ROOT, "261109.250", "wici-ai/inferssd")
    assert written.read_bytes() == expected.encode()


def test_released_windows_packages_are_signed_before_their_check():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.load(
        (ROOT / ".github/workflows/package-windows.yml").read_text(), Loader=yaml.BaseLoader
    )["jobs"]
    sign = jobs["sign"]
    assert sign["needs"] == "build" and sign["environment"] == "windows-signing"
    assert sign["if"] == "inputs.release_tag"
    uploads = [s for s in sign["steps"] if s.get("uses", "").startswith("actions/upload-artifact")]
    # Each backend's signing replaces that backend's built package with the signed one.
    assert {s["with"]["name"] for s in uploads if s["with"].get("overwrite") == "true"} == {
        "package-windows-x64-${{ matrix.backend }}",
    }
    assert set(jobs["check"]["needs"]) == {"build", "sign"}


def test_the_tag_and_commit_must_be_the_packages(inputs):
    with pytest.raises(ValueError, match="release version and tag commit"):
        prepare(inputs, tag="261109.251")
    # A tag of the old form names no release now.
    with pytest.raises(ValueError, match="<yymmdd>.<build>"):
        prepare(inputs, tag="v0.1.3")
    with pytest.raises(ValueError, match="tag commit"):
        prepare(inputs, revision="3" * 40)


def test_release_notes_put_highlights_and_installation_before_the_changes(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## 261118.294 - 2026-11-18\n\nSigned packages.\n\n"
        "## 0.1.4 - 2026-11-10\n\nOlder.\n"
    )
    changes = "## What's Changed\n* ci: one release (#1)\n"
    notes = release.release_notes(tmp_path, "261118.294", "wici-ai/inferssd", changes)
    base = "https://github.com/wici-ai/inferssd/releases/download/261118.294"
    assert notes.startswith("Signed packages.\n\n### Install or upgrade\n")
    assert f"curl -fsSL {base}/install.sh | sh" in notes
    assert f"irm {base}/install.ps1 | iex" in notes
    assert notes.endswith(changes) and "Older." not in notes
    # A release without a section of its own has the installation and the changes alone.
    plain = release.release_notes(tmp_path, "261119.301", "wici-ai/inferssd", changes)
    assert plain.startswith("### Install or upgrade\n") and plain.endswith(changes)


def test_release_notes_name_pull_requests_and_credit_every_contributor(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    pull = "https://github.com/wici-ai/inferssd/pull"
    changes = (
        "## What's Changed\n"
        f"* engine: one thing by @Chikati in {pull}/164\n"
        f"* model: another by @Bi666666 in {pull}/292\n"
        f"* docs: a third by @Chikati in {pull}/310\n"
        f"* ci: bump by @dependabot[bot] in {pull}/311\n"
        "* an entry GitHub may write otherwise\n"
        "\n## New Contributors\n"
        f"* @Bi666666 made their first contribution in {pull}/292\n"
        "\n**Full Changelog**: https://github.com/wici-ai/inferssd/compare/v0.1.4...v0.1.5\n"
    )
    notes = release.release_notes(tmp_path, "261119.301", "wici-ai/inferssd", changes)
    changed = notes[notes.index("## What's Changed") :]
    assert changed == (
        "## What's Changed\n"
        "* engine: one thing (#164)\n"
        "* model: another (#292)\n"
        "* docs: a third (#310)\n"
        "* ci: bump (#311)\n"
        "* an entry GitHub may write otherwise\n"
        "\n## Contributors\n\n"
        "@Chikati, @Bi666666\n"
        "\n**Full Changelog**: https://github.com/wici-ai/inferssd/compare/v0.1.4...v0.1.5\n"
    )


def test_every_published_package_is_a_release_of_main():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.load(
        (ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(workflow["on"]) == {"workflow_dispatch"}
    # The version is that of main's head, or of the earlier commit of main that revision names;
    # github_release says whether a GitHub release is made, and inherit_prefix_caches carries
    # forward compatible prefix-cache.json entries (skipping exclude_prefix_cache_models).
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "github_release",
        "revision",
        "inherit_prefix_caches",
        "exclude_prefix_cache_models",
        "platforms",
        "fast_check",
        "include_docker",
    }
    assert inputs["github_release"]["type"] == "boolean"
    assert inputs["github_release"]["default"] == "true"
    assert inputs["revision"]["type"] == "string"
    assert inputs["revision"]["default"] == ""
    assert inputs["inherit_prefix_caches"]["type"] == "boolean"
    assert inputs["inherit_prefix_caches"]["default"] == "true"
    assert inputs["exclude_prefix_cache_models"]["type"] == "string"
    assert inputs["exclude_prefix_cache_models"]["default"] == ""
    assert inputs["platforms"]["type"] == "choice"
    assert inputs["platforms"]["default"] == "all"
    assert inputs["fast_check"]["type"] == "boolean"
    assert inputs["fast_check"]["default"] == "false"
    assert inputs["include_docker"]["type"] == "boolean"
    assert inputs["include_docker"]["default"] == "true"
    jobs = workflow["jobs"]
    release_with = {
        "source_ref": "${{ needs.validate.outputs.revision }}",
        "release_tag": "${{ needs.validate.outputs.tag }}",
    }
    assert jobs["macos"]["uses"] == "./.github/workflows/package-macos.yml"
    assert jobs["macos"]["with"] == {**release_with, "fast_check": "${{ inputs.fast_check }}"}
    # Each Windows package in a call of its own, so one does not wait for the other.
    for backend in ("vulkan", "cuda"):
        call = jobs[f"windows-{backend}"]
        assert call["uses"] == "./.github/workflows/package-windows.yml"
        assert call["with"] == {**release_with, "backends": f'["{backend}"]'}
    # Every secret the Windows package workflow reads is declared, required and passed by name: a
    # reusable workflow's job reads an environment secret only when its caller passes it, and an
    # unpassed one is an empty string, which once left the signing job without its credential.
    windows_text = (ROOT / ".github/workflows/package-windows.yml").read_text()
    windows = yaml.load(windows_text, Loader=yaml.BaseLoader)
    declared = windows["on"]["workflow_call"]["secrets"]
    assert set(re.findall(r"secrets\.([A-Z_]+)", windows_text)) == set(declared)
    signing = {"ES_USERNAME", "ES_PASSWORD", "ES_CREDENTIAL_ID", "ES_TOTP_SECRET"}
    assert set(declared) == {"APP_VERSIONING_TOKEN"} | signing
    assert all(entry["required"] == "true" for entry in declared.values())
    for backend in ("vulkan", "cuda"):
        assert jobs[f"windows-{backend}"]["secrets"] == {
            name: f"${{{{ secrets.{name} }}}}" for name in declared
        }
    version = next(s for s in jobs["validate"]["steps"] if s.get("id") == "version")
    assert version["env"] == {
        "REVISION": "${{ inputs.revision }}",
        "GITHUB_RELEASE": "${{ inputs.github_release }}",
        "PLATFORMS": "${{ inputs.platforms }}",
    }
    choice = version["run"]
    assert "refs/heads/main" in choice
    # The commit named must be main's head or in its history.
    assert 'git merge-base --is-ancestor "$revision" HEAD' in choice
    assert '--date=format-local:%y%m%d "$revision").$(git rev-list --count "$revision")' in choice
    # A version that is already a tag stops the run before anything is built or published.
    assert 'git rev-parse -q --verify "refs/tags/$tag"' in choice
    # Each package reaches the CDN and its package list once its own package checks pass, not
    # when the slowest does.
    published = {
        "publish-macos": ("macos", "package-macos", "dist/macos"),
        "publish-windows-vulkan": (
            "windows-vulkan",
            "package-windows-x64-vulkan",
            "dist/windows-vulkan",
        ),
        "publish-windows-cuda": ("windows-cuda", "package-windows-x64-cuda", "dist/windows-cuda"),
    }
    for job, (package, artifact, dist) in published.items():
        assert jobs[job]["runs-on"] == "ubuntu-24.04"
        assert set(jobs[job]["needs"]) == {"validate", package}
        steps = jobs[job]["steps"]
        assert any(s.get("with", {}).get("name") == artifact for s in steps)
        run = next(s["run"] for s in steps if "Publish the" in s.get("name", ""))
        assert run.rstrip().endswith(f"scripts/publish-package.py {dist}")
    # Published releases carry forward compatible prefix caches in prefix-cache.json.
    reg_prefix = jobs["register-prefix-caches"]
    assert set(reg_prefix["needs"]) == {"validate", *published}
    assert "inputs.inherit_prefix_caches" in reg_prefix["if"]
    reg_run = next(
        s["run"] for s in reg_prefix["steps"] if "prefix-cache.json" in s.get("name", "")
    )
    assert "scripts/publish-prefix-caches.py" in reg_run
    assert "--register-engine" in reg_run and "--from-engine auto" in reg_run
    # The GitHub release comes last, once every package is published, and only when asked for with
    # all platforms.
    release = jobs["release"]
    assert release["runs-on"] == "ubuntu-24.04"
    assert release["if"] == "inputs.github_release && inputs.platforms == 'all'"
    assert set(release["needs"]) == {"validate", *(p for p, _, _ in published.values()), *published}
    preparation = next(s["run"] for s in release["steps"] if "Prepare both" in s.get("name", ""))
    assert "--signed-install-ps1 dist/install-windows/install.ps1" in preparation
    publication = next(
        s["run"] for s in release["steps"] if "Publish the release" in s.get("name", "")
    )
    assert "--draft --target" in publication and "--draft=false --latest" in publication
    assert "its release and assets will not be replaced" in publication
    assert "publish-package.py" not in yaml.dump(release)
    # The Windows package workflow packages the backends it is given, each signed on its own, one
    # signing at a time; the Vulkan package's signing also signs the pinned installer, once a run.
    backends = windows["on"]["workflow_call"]["inputs"]["backends"]
    assert backends["required"] == "false" and backends["default"] == '["vulkan", "cuda"]'
    every = """${{ fromJSON(inputs.backends || '["vulkan", "cuda"]') }}"""
    for job in ("build", "sign", "check"):
        assert windows["jobs"][job]["strategy"]["matrix"]["backend"] == every
    assert "inputs.backends" in windows["concurrency"]["group"]
    assert windows["jobs"]["check"]["strategy"]["matrix"]["phase"] == ["Relocate", "Install"]
    # Package builds route CUDA and Vulkan to dedicated build runners when configured,
    # falling back to the larger hosted runner; checks keep using windows-2025.
    build_on = windows["jobs"]["build"]["runs-on"]
    assert build_on == (
        "${{ matrix.backend == 'cuda' && (vars.CHELASERVER_WINDOWS_CUDA_BUILD_RUNNER"
        " || vars.CHELASERVER_WINDOWS_BUILD_RUNNER || 'release-packaging-runner-windows')"
        " || (vars.CHELASERVER_WINDOWS_VULKAN_BUILD_RUNNER || vars.CHELASERVER_WINDOWS_BUILD_RUNNER"
        " || 'release-packaging-runner-windows') }}"
    )
    win_build_step = next(
        s for s in windows["jobs"]["build"]["steps"] if "relocatable engine" in s.get("name", "")
    )
    assert "CHELASERVER_CUDA_COMPILER_LAUNCHER" not in win_build_step["env"]
    win_check_step = next(
        s
        for s in windows["jobs"]["check"]["steps"]
        if "without developer tools" in s.get("name", "")
    )
    assert "Parameters.ContainsKey('Phase')" in win_check_step["run"]
    assert windows["jobs"]["sign"]["runs-on"] == (
        "${{ vars.CHELASERVER_WINDOWS_SIGN_RUNNER || 'windows-2025' }}"
    )
    assert windows["jobs"]["check"]["runs-on"] == "windows-2025"
    sign = windows["jobs"]["sign"]
    assert sign["concurrency"] == {"group": "windows-signing", "cancel-in-progress": "false"}
    installer = [
        s
        for s in sign["steps"]
        if "install" in (s.get("name", "") + str(s.get("with", {}))).lower()
    ]
    assert installer and all(s["if"] == "matrix.backend == 'vulkan'" for s in installer)
    # The package workflows build and check; only Release publishes. Packages are built only for a
    # release and by hand: no pull request or merge builds one.
    for name in ("macos", "windows"):
        package_workflow = yaml.load(
            (ROOT / f".github/workflows/package-{name}.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        assert set(package_workflow["on"]) == {"workflow_call", "workflow_dispatch"}
        assert "publish" not in package_workflow["jobs"]
        dispatch_inputs = (package_workflow["on"]["workflow_dispatch"] or {}).get("inputs") or {}
        assert set(dispatch_inputs) <= {"backends", "fast_check"}
        # Release calls via workflow_call inherit github.event_name == 'workflow_dispatch' from
        # release.yml, so inline fast_check must gate on inputs.release_tag instead.
        check_if = package_workflow["jobs"]["check"]["if"]
        assert "inputs.release_tag" in check_if
        assert "github.event_name" not in check_if
        inline_step = next(
            s for s in package_workflow["jobs"]["build"]["steps"] if "inline" in s.get("name", "")
        )
        assert "!inputs.release_tag" in inline_step["if"]
        assert "github.event_name" not in inline_step["if"]


def test_ci_manifest_partition_covers_inventory_and_isolates_outliers():
    mod_spec = importlib.util.spec_from_file_location(
        "run_ci_manifest", ROOT / "scripts/chelaserver/run-ci-manifest.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    tests = [
        {"name": "test-kv-cache-grow-deepseek41"},
        {"name": "test-kv-cache-grow-qwen35moe"},
        {"name": "test-dsv41-engram-layouts"},
        *({"name": f"case_{i}"} for i in range(12)),
    ]
    shards = [mod.partition(tests, s, 8) for s in range(1, 9)]
    assert [t["name"] for t in shards[0]] == ["test-kv-cache-grow-deepseek41"]
    seen = [t["name"] for group in shards for t in group]
    assert len(seen) == len(tests) and set(seen) == {t["name"] for t in tests}
    assert mod.estimate("test-dsv41-engram-layouts") < mod.estimate("test-kv-cache-grow-qwen35moe")
    with pytest.raises(SystemExit):
        mod.partition([{"name": "dup"}, {"name": "dup"}], 1, 1)


def test_native_build_directory_hashes_cmakelists_and_configure_flags():
    text = (ROOT / ".github/actions/native-build-directory/action.yml").read_text(encoding="utf-8")
    assert "CMakeLists.txt" in text
    assert "engine/**/CMakeLists.txt" in text
    assert "engine/ggml/cmake/**" in text
    assert "engine/ggml/src/ggml-cpu/cmake/**" in text
    assert "configure-flags:" in text
    assert "$CONFIGURE_FLAGS" in text
    win_cache = (ROOT / ".github/actions/windows-compiler-cache/action.yml").read_text(
        encoding="utf-8"
    )
    assert "SCCACHE_SERVER_PORT=" in win_cache


def test_ci_macos_shards_stay_within_org_concurrency_budget():
    yaml = pytest.importorskip("yaml")
    ci = yaml.load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    shards = ci["jobs"]["macos"]["strategy"]["matrix"]["shard"]
    assert 1 <= len(shards) <= 4
    assert "CHELASERVER_MACOS_HEAVY_TEST_RUNNER" in ci["jobs"]["macos"]["runs-on"]
    assert "needs" not in ci["jobs"]["macos"]
    assert ci["jobs"]["cpu-unit-shard"]["needs"] == "linux-build"
    assert len(ci["jobs"]["cpu-unit-shard"]["strategy"]["matrix"]["shard"]) == 8
    assert ci["jobs"]["windows"]["needs"] == "windows-build"
    assert len(ci["jobs"]["windows"]["strategy"]["matrix"]["shard"]) == 8
    assert "cpu-smoke" not in ci["jobs"]
    assert "CHELASERVER_WINDOWS_SSD_RUNNER" not in ci["jobs"]["windows-framework"]["runs-on"]
    assert ci["jobs"]["linux-build"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/ci-native-build.yml",
        "main",
    ]
    assert ci["jobs"]["windows-build"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/ci-native-build.yml",
        "main",
    ]
    cuda = yaml.load(
        (ROOT / ".github/workflows/cuda.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert cuda["jobs"]["accelerator"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/accelerator-build.yml",
        "main",
    ]


def test_ci_manifest_relativizes_partitions_and_executes(tmp_path):
    mod_spec = importlib.util.spec_from_file_location(
        "run_ci_manifest", ROOT / "scripts/chelaserver/run-ci-manifest.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    build_dir = tmp_path / "b"
    src_dir = tmp_path / "s"
    (build_dir / "bin").mkdir(parents=True)
    src_dir.mkdir(parents=True)
    ok_script = src_dir / "ok.py"
    ok_script.write_text("import sys; print('ok', sys.argv[1])\n", encoding="utf-8")

    rel_cmd = mod._relativize(
        str(build_dir / "bin" / "test-a"),
        mod._path_variants(build_dir),
        mod._path_variants(src_dir),
    )
    assert rel_cmd == "@BUILD@/bin/test-a"

    manifest = tmp_path / "ci-tests-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "tests": [
                    {
                        "name": "portable_a",
                        "command": ["@PYTHON@", "@SRC@/ok.py", "a"],
                        "labels": ["ci"],
                        "working_directory": "@BUILD@/engine/tests",
                        "environment": [],
                        "timeout": 30,
                        "skip_return_code": 77,
                    },
                    {
                        "name": "device_b",
                        "command": ["@PYTHON@", "@SRC@/ok.py", "b"],
                        "labels": ["ci", "device", "envelope"],
                        "working_directory": "@BUILD@/engine/tests",
                        "environment": [],
                        "timeout": 30,
                        "skip_return_code": 77,
                    },
                ],
                "extra_files": [],
            }
        ),
        encoding="utf-8",
    )
    rc = mod.run_manifest(manifest, build_dir, src_dir, 1, 1, 2, True)
    assert rc == 0
    assert mod._needs_serial({"labels": ["ci"], "command": ["@BUILD@/bin/test-qwen4-dspark"]}, True)
    assert mod._needs_serial(
        {"labels": ["ci"], "run_serial": True, "command": ["@BUILD@/bin/test-graph-lane"]}, False
    )
    assert mod._needs_serial(
        {"name": "ssd_cpu_sink_cache_t2_fixed0", "labels": ["ci", "device", "cgroup"]}, False
    )
    assert mod._needs_serial({"name": "ssd_cpu_prefill", "labels": ["ci", "device"]}, False)
    assert mod._needs_serial(
        {"name": "ssd_cpu_sink_early_cache", "labels": ["ci", "device", "envelope"]}, False
    )
    assert not mod._needs_serial(
        {"name": "ssd_cpu_sink_activation_t16_d8_ready0", "labels": ["ci", "device", "envelope"]},
        True,
    )
    assert mod._needs_serial(
        {
            "name": "ssd_cpu_sink_swiglu_workspace_q8_0_model_ready",
            "labels": ["ci", "device"],
        },
        False,
    )
    assert not mod._needs_serial(
        {"name": "ssd_cpu_sink_swiglu_q2", "labels": ["ci", "device"]}, True
    )
    assert not mod._needs_serial(
        {"labels": ["ci"], "command": ["@BUILD@/bin/test-qwen4-tokenizer"]}, True
    )
    assert mod._evaluate_outcome(
        {"pass_regex": ["absent[.]gguf: "]}, 1, "absent.gguf: missing"
    ) == (True, False)
    assert mod._evaluate_outcome(
        {"pass_regex": ["ok"], "fail_regex": ["unexpected backend"]}, 0, "ok unexpected backend"
    ) == (False, False)
    assert mod._evaluate_outcome({"will_fail": True}, 1, "err") == (True, False)
    (build_dir / "build.ninja").write_text(
        "build test-alpha: phony bin/test-alpha\n"
        "build test-beta: phony bin/test-beta\n"
        "build chelaserver: phony bin/chelaserver\n",
        encoding="utf-8",
    )
    (build_dir / "CTestTestfile.cmake").write_text(
        f'add_test([=[beta]=] "{build_dir.as_posix()}/bin/test-beta" "--flag")\n',
        encoding="utf-8",
    )
    tgt_tests = [
        {"name": "alpha", "command": [f"{build_dir.as_posix()}/bin/test-alpha"], "properties": []},
        {"name": "beta", "properties": []},
        {"name": "server_x", "command": ["python3", "x.py"], "properties": []},
    ]
    assert mod._targets_for_tests(build_dir, tgt_tests, 1, 1) == [
        "chelaserver",
        "test-alpha",
        "test-beta",
    ]
