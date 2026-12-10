# Precompiled Windows engine package

`Package Windows` builds the engine on GitHub's Windows runner. Users install the resulting ZIP;
their computers do not need Python, Git, Visual Studio, CMake, Ninja or the Vulkan SDK.
The desktop application consumes the same package through `scripts/install.ps1`.

The packages target Windows 10 and later x64 and AVX2-capable CPUs. The installer refuses no
Windows build by its number: it runs the installed programs, and where Windows cannot start them
because it lacks a function or library they import, it says so and keeps the working installation.
Windows 10 has no `IoRing`; the engine reads expert weights with overlapped `ReadFile` there. The
package list's `minimum_windows` (10.0.10240, Windows 10's first build) is for older installers,
which refuse a build below it. There is one package for each GPU backend the launch's table names
on Windows:

- `windows-x64-cuda`, for NVIDIA GPUs: the CUDA backend with the GPU expert tier and the GPU
  memory probe, NVIDIA's CUDA runtime and cuBLAS libraries, built for Maxwell to Blackwell GPUs as
  ggml-cuda builds by default (real code for Ampere, Ada and Blackwell, PTX for the others). A GPU
  it has real code for (`native_compute_capabilities`) needs an NVIDIA driver no older than
  `minimum_nvidia_driver_native`, the oldest driver of the same CUDA major version (CUDA minor
  version compatibility); any other GPU needs `minimum_nvidia_driver`, the driver of the CUDA
  toolkit it is built with, which compiles the PTX. The installer reads each GPU's compute
  capability with the driver's `nvidia-smi`; where it cannot, it asks for `minimum_nvidia_driver`.
  The driver's `nvcuda.dll` is loaded on first use, so the package also starts, on the CPU,
  where no NVIDIA driver is.
- `windows-x64-vulkan`, for every other machine: the Vulkan backend and loader, with CPU fallback when
  no usable GPU driver is present.

A GPU vendor's normal graphics driver is needed for GPU execution; the Vulkan SDK and the CUDA
toolkit are CI build dependencies only. The installer installs the CUDA package where an NVIDIA
GPU's driver is new enough, else the Vulkan package. `chela-server --version --json` says which is
installed, in `capabilities.gpu_backends` (`["CUDA"]` or `["Vulkan"]`), so an updater reads that
package's list, `latest-windows-cuda.json` or `latest-windows-vulkan.json`.

An archive has one directory, `chelaserver-<version>-windows-x64-vulkan` (or `-cuda`), named by the
build's version, `<yymmdd>.<build>` (a package built outside a release is never published),
containing:

- `bin/chela-server.exe`: a relocatable native console entry point, forwarding arguments, standard
  handles and exit status to the package's own Python.
- `bin/chelaserver.exe`, CPU/SSD probes (and the GPU memory probe with CUDA), engine DLLs,
  the Vulkan loader or the CUDA runtime, and Visual C++ runtimes.
- `python/`: pinned python-build-standalone CPython3.12 with the framework and hash-pinned Hub
  client dependencies. No package installation happens on the user's machine.
- `engine-resources.json`: paths relative to the package, including templates and probes.
- `templates/` and `licenses/`.

Beside the ZIP is an `chelaserver-package 1` JSON listing with its size, SHA-256, `backend`,
Windows/CPU minimum (and NVIDIA driver minimum for CUDA), and the same build identity fields as
the macOS package. Published bytes are immutable.

## Build and verify

Every published package is a release's. **Actions > Release**, run by hand on `main`, takes
the version of main's head (or of the earlier commit its `revision` input names),
`<yymmdd>.<build>`, and calls the reusable Windows and macOS package
workflows at that commit with the release's tag, which is the version (see
[the macOS package](macos-package.md#releases)). It calls this workflow once per backend
(`backends`), so each Windows package is built, signed, checked and published on its own: the
Vulkan package reaches its package list while the CUDA one still builds. One package is signed at
a time; a file both packages carry, signed with the first, comes from the signed-file store for the
second, and the Vulkan package's signing also signs the pinned `install.ps1`. Once all three
packages are published, its release job prepares one GitHub release containing the three archives
(macOS, Windows Vulkan, Windows CUDA), their manifests and `install.sh`/`install.ps1`, and
publishes it, which tags the commit. With `github_release`
off, the same signed packages only update the package lists, with no GitHub release or tag (see
[the macOS package](macos-package.md#releases)). There is no separate Windows-only version or
prerelease channel. Publishing requires `APP_VERSIONING_TOKEN`.

A release's Windows installer pins its default package URLs to that release's
`latest-windows-vulkan.json` and `latest-windows-cuda.json`; it cannot silently install a newer
version. The asset preparation step rejects packages with a different version, tag, name,
revision, build, label or checksum. Existing published releases are never overwritten. A draft
remains private until all assets and every package list are ready.

**Package Windows** also runs by hand on any branch, building and checking without signing or
publishing; run it for a change to how the packages are built. Pull requests and merges to `main`
build no package. A run produces
`package-windows-x64-vulkan` and `package-windows-x64-cuda` Actions artifacts. GitHub's runner has
no GPU, so the CUDA package's check also shows that it starts without an NVIDIA driver.

For a local build, enter an x64 Visual Studio tools environment, install the Vulkan SDK, and run:

```powershell
scripts/package-windows.ps1 -OutputDirectory dist
scripts/check-package-windows.ps1 -Archive dist/chelaserver-<version>-windows-x64-vulkan.zip
```

For the CUDA package, install the CUDA toolkit instead (`scripts/install-cuda-redist.ps1` puts
NVIDIA's redistributable parts in a directory; set `CUDA_PATH` to it), enter the Visual Studio
tools environment with the host compiler that toolkit supports (`vcvars64.bat -vcvars_ver=14.44`
for CUDA 12.9), and pass `-Backend cuda`; its archive ends in `-windows-x64-cuda.zip`.

The check extracts under a different path containing spaces and removes developer tools from
PATH. It audits PE imports, loads the packaged Python's native dependencies, checks CLI/schema
and CPU execution, and starts/stops an owned local
HTTP fixture through the packaged Windows guardian/job runtime. It then installs the ZIP using
the normal installer and verifies the installed command. No model weights are downloaded by
these packaging checks, and they do not claim GPU/model quality or throughput validation.

## Signing

Every published Windows package is signed: each PE image in it (executables, DLLs, Python
extension modules) and each PowerShell script carries a valid, timestamped Authenticode
signature, which Windows' Smart App Control and App Control policies check on every machine. A
file its vendor ships signed keeps that signature: Microsoft's Visual C++ runtime, the Python
Software Foundation's Tcl/Tk, LunarG's Vulkan loader. Every other file is signed with WiCi AI's
code-signing certificate: the engine's own binaries, and the third-party files their projects
ship unsigned, such as python-build-standalone's CPython, the Hub client's extension modules and
NVIDIA's CUDA runtime and cuBLAS redistributables. The pinned `install.ps1` of a release is
signed the same way.

Only releases sign. A release's **sign** job unpacks both packages, signs them in one pass through SSL.com eSigner
(`scripts/package-windows-sign.ps1`, `scripts/sign-windows.ps1`), packs them again and updates
their listings' size and SHA-256; the check then runs on those signed bytes, which are the ones
published. Each newly signed file is also stored under the SHA-256 of its unsigned bytes, so a
later release reuses it instead of signing it again: a release signs the files that changed,
mostly the engine's own, and a third-party file again only when its pinned version changes.

The job runs in the `windows-signing` environment, limited to `main`, which
holds the eSigner credential (`ES_USERNAME`, `ES_PASSWORD`, `ES_CREDENTIAL_ID`, `ES_TOTP_SECRET`)
and the variable `WINDOWS_SIGNING_THUMBPRINT`, the SHA-1 thumbprint every WiCi AI signature must
come from; `APP_VERSIONING_TOKEN` stores the signed files.

The main app installer is built separately in `wici-ai/wici-infer`; this repository publishes the
precompiled engine it downloads.
