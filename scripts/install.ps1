# SPDX-License-Identifier: Apache-2.0
# Usage: irm https://raw.githubusercontent.com/BDmajora/Chela-Server/main/scripts/install.ps1 | iex
# Install the precompiled Windows package without developer tools. A source build is an
# explicit developer option; either path keeps the working installation until checks pass.

# The release workflow replaces this with the tag it publishes.
$DefaultRef = 'main'
# Lists of prebuilt packages. Chela Server publishes none, so the installer builds from source
# unless CHELASERVER_PACKAGES names a list.
$VulkanPackages = ''
$CudaPackages = ''

function Install-ChelaServer {
    param([string[]] $Arguments = @())
    $ErrorActionPreference = 'Stop'

    if ($Arguments -contains '--help') {
        @'
Install Chela Server for Windows x64 (Windows 10 or later).
The default installation downloads a precompiled engine and its own Python runtime.
No Git, Python, compiler, Visual Studio or Vulkan SDK is needed. With an NVIDIA GPU
whose driver is new enough it installs the CUDA package; otherwise the Vulkan package,
which uses other GPUs through their drivers and also runs on the CPU.

Environment:
  CHELASERVER_HOME         Installation and model root (default: %LOCALAPPDATA%\chelaserver)
  CHELASERVER_BIN_DIR      Command directory (default: %LOCALAPPDATA%\chelaserver\bin)
  CHELASERVER_PACKAGES     Prebuilt package list (default: the CUDA or Vulkan list, by GPU)
  CHELASERVER_FROM_SOURCE  Build from source instead (any value, developer tools required)
  CHELASERVER_REF          Explicit branch/tag to build from source
  CHELASERVER_REPO         Git repository for an explicit source build
  CHELASERVER_JOBS         Source-build parallelism (default: 4)
  CHELASERVER_VCVARS       Source build's vcvars64.bat, if not discovered

No administrator rights are used. Models, settings and previous releases are preserved.
'@ | Write-Output
        return
    }
    if ($Arguments.Count) { throw 'chelaserver: unknown argument; use --help.' }
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'chelaserver: Windows x64 is required.' }

    # cmd reads a batch file in the console's code page, the OEM one unless a user changed it.
    function Write-Batch([string] $Path, [string[]] $Lines) {
        $oem = [Text.Encoding]::GetEncoding([Globalization.CultureInfo]::CurrentCulture.TextInfo.OEMCodePage)
        [IO.File]::WriteAllLines($Path, $Lines, $oem)
    }

    $installHome = if ($env:CHELASERVER_HOME) { $env:CHELASERVER_HOME } else { Join-Path $env:LOCALAPPDATA 'chelaserver' }
    $binDir = if ($env:CHELASERVER_BIN_DIR) { $env:CHELASERVER_BIN_DIR } else { Join-Path $env:LOCALAPPDATA 'chelaserver\bin' }
    if (-not [IO.Path]::IsPathRooted($installHome)) { throw 'chelaserver: CHELASERVER_HOME must be an absolute path.' }
    if (-not [IO.Path]::IsPathRooted($binDir)) { throw 'chelaserver: CHELASERVER_BIN_DIR must be an absolute path.' }
    $installHome = [IO.Path]::GetFullPath($installHome).TrimEnd('\', '/')
    $binDir = [IO.Path]::GetFullPath($binDir).TrimEnd('\', '/')
    if ($installHome -match '^[a-zA-Z]:$') { $installHome += '\' }
    if ($binDir -match '^[a-zA-Z]:$') { $binDir += '\' }
    $releases = Join-Path $installHome 'releases'

    function Remove-Stage([string] $Path) {
        $absolute = [IO.Path]::GetFullPath($Path)
        if ([IO.Path]::GetDirectoryName($absolute) -ne $releases -or
            [IO.Path]::GetFileName($absolute) -notmatch '^(package|source)\.[a-zA-Z0-9]+$') {
            throw 'chelaserver: refusing to clean a path outside the release staging directory.'
        }
        if (Test-Path -LiteralPath $absolute) {
            if ((Get-Item -LiteralPath $absolute -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw 'chelaserver: refusing to recursively clean a reparse point.'
            }
            Remove-Item -LiteralPath $absolute -Recurse -Force
        }
    }

    function Remove-Link([string] $Path) {
        if (Test-Path -LiteralPath $Path) {
            if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($Path)) -ne $installHome -or
                -not ((Get-Item -LiteralPath $Path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw 'chelaserver: the installation pointer is not a junction.'
            }
            # Non-recursive deletion removes the junction, never the release it names.
            [IO.Directory]::Delete($Path)
        }
    }

    function Publish-Release([string] $Package, [string] $Command, [string] $Resources) {
        [IO.Directory]::CreateDirectory($binDir) | Out-Null
        $id = [Guid]::NewGuid().ToString('N')
        $current = Join-Path $installHome 'current'
        $pending = Join-Path $installHome ('.current-' + $id)
        $previous = Join-Path $installHome ('.previous-' + $id)
        $wrapper = Join-Path $binDir 'chela-server.cmd'
        $pendingCommand = Join-Path $binDir ('.chelaserver-' + $id + '.cmd')
        $previousCommand = Join-Path $binDir ('.previous-' + $id + '.cmd')
        $moved = $false; $published = $false; $commandPublished = $false; $finished = $false
        Write-Batch $pendingCommand @(
            '@echo off',
            "if not defined CHELASERVER_HOME set `"CHELASERVER_HOME=$installHome`"",
            "if not defined CHELASERVER_RESOURCES set `"CHELASERVER_RESOURCES=$Resources`"",
            "`"$Command`" %*"
        )
        New-Item -ItemType Junction -Path $pending -Value $Package | Out-Null
        try {
            if (Test-Path -LiteralPath $current) {
                if (-not ((Get-Item -LiteralPath $current -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw 'chelaserver: current is not an installation junction; it was left unchanged.'
                }
                [IO.Directory]::Move($current, $previous)
                $moved = $true
            }
            [IO.Directory]::Move($pending, $current)
            $published = $true
            if (Test-Path -LiteralPath $wrapper) {
                [IO.File]::Replace($pendingCommand, $wrapper, $previousCommand)
            } else {
                [IO.File]::Move($pendingCommand, $wrapper)
            }
            $commandPublished = $true
            $finished = $true
        } catch {
            $failure = $_
            if ($published) { Remove-Link $current }
            if ($moved) { [IO.Directory]::Move($previous, $current) }
            if ($commandPublished -and (Test-Path -LiteralPath $previousCommand)) {
                [IO.File]::Replace($previousCommand, $wrapper, $null)
            }
            throw $failure
        } finally {
            Remove-Link $pending
            if ($finished) { Remove-Link $previous }
            foreach ($file in @($pendingCommand, $previousCommand)) {
                if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force }
            }
        }
    }

    function Download-File([string] $Address, [string] $Destination) {
        $uri = [Uri]$Address
        if (-not $uri.IsAbsoluteUri -or $uri.UserInfo -or $uri.Fragment -or
            ($uri.Scheme -ne 'https' -and -not ($uri.IsFile -and $env:CHELASERVER_PACKAGES) -and
             -not ($uri.Scheme -eq 'http' -and $uri.Host -in @('127.0.0.1', 'localhost', '[::1]')))) {
            throw 'chelaserver: package URLs require HTTPS (or a local test package list).'
        }
        if ($uri.IsFile) { Copy-Item -LiteralPath $uri.LocalPath -Destination $Destination; return }
        # A package is hundreds of MB, and a slow or proxied link can stall or drop part way: each retry
        # asks for the rest (an HTTP range) and appends it, so the download goes on from where it
        # stopped. The caller checks the size and hash. The system proxy applies, as it does to
        # Invoke-WebRequest. curl, which Windows 10 1803 and later carry, keeps a wide receive window on
        # a link with a long round trip, where .NET's client slows to a crawl; .NET is the fallback.
        if (Test-Path -LiteralPath $Destination) { Remove-Item -LiteralPath $Destination -Force }
        $curl = Join-Path ([Environment]::SystemDirectory) 'curl.exe'
        $proxy = [Net.WebRequest]::GetSystemWebProxy().GetProxy($uri)
        $failures = 0
        while ($true) {
            try {
                if (Test-Path -LiteralPath $curl) {
                    $arguments = @('--fail', '--location', '--silent', '--show-error', '--connect-timeout', '30',
                        '--speed-limit', '1024', '--speed-time', '60', '--continue-at', '-', '--output', $Destination)
                    if ($proxy -and $proxy.AbsoluteUri -ne $uri.AbsoluteUri) { $arguments += @('--proxy', $proxy.AbsoluteUri) }
                    $ErrorActionPreference = 'Continue'
                    $answer = (& $curl @arguments $uri.AbsoluteUri 2>&1 | Out-String).Trim()
                    $ErrorActionPreference = 'Stop'
                    if ($LASTEXITCODE -eq 0) { return }
                    throw "curl exited with $LASTEXITCODE`: $answer"
                }
                $have = $(if (Test-Path -LiteralPath $Destination) { (Get-Item -LiteralPath $Destination).Length } else { 0 })
                $request = [Net.HttpWebRequest]::Create($uri)
                $request.Timeout = 60000
                $request.ReadWriteTimeout = 60000
                if ($have -gt 0) { $request.AddRange([long]$have) }
                $response = $request.GetResponse()
                try {
                    if ($have -gt 0 -and $response.StatusCode -ne [Net.HttpStatusCode]::PartialContent) { $have = 0 }
                    $total = $(if ($response.StatusCode -eq [Net.HttpStatusCode]::PartialContent -and
                        [string]$response.Headers['Content-Range'] -match '/([0-9]+)$') { [long]$Matches[1] }
                        elseif ($response.ContentLength -ge 0) { $have + $response.ContentLength } else { -1 })
                    $mode = $(if ($have -gt 0) { [IO.FileMode]::Append } else { [IO.FileMode]::Create })
                    $file = [IO.File]::Open($Destination, $mode, [IO.FileAccess]::Write)
                    try { $response.GetResponseStream().CopyTo($file) } finally { $file.Dispose() }
                } finally { $response.Dispose() }
                if ($total -lt 0 -or (Get-Item -LiteralPath $Destination).Length -ge $total) { return }
                throw "the connection closed after $((Get-Item -LiteralPath $Destination).Length) of $total bytes"
            } catch {
                $ErrorActionPreference = 'Stop'
                $failures++
                if ($failures -ge 8) { throw }
                Write-Host "The download stopped ($($_.Exception.Message.Trim())); resuming."
                Start-Sleep -Seconds ([Math]::Min(30, 3 * $failures))
            }
        }
    }

    # The NVIDIA driver version of this machine's NVIDIA GPU, or $null. PCI vendor 10DE is the CUDA
    # row of the backend table the launch reads (chelaserver.machine.identity.PCI_BACKENDS).
    function Get-NvidiaDriver {
        foreach ($adapter in @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)) {
            if ([string]$adapter.PNPDeviceID -match '^PCI\\VEN_10DE&' -and
                [string]$adapter.DriverVersion -match '^[0-9]+\.[0-9]+\.([0-9]+)\.([0-9]+)$') {
                # Windows writes NVIDIA's driver 591.91 as 32.0.15.9191: its last five digits.
                $digits = $Matches[1] + $Matches[2].PadLeft(4, '0')
                $digits = $digits.Substring($digits.Length - 5)
                return [Version]($digits.Substring(0, 3) + '.' + $digits.Substring(3))
            }
        }
        return $null
    }

    # The compute capabilities ("8.9") of this machine's NVIDIA GPUs, as the driver's nvidia-smi
    # reports them, or none where it cannot tell.
    function Get-NvidiaComputeCapabilities {
        $smi = Join-Path ([Environment]::SystemDirectory) 'nvidia-smi.exe'
        if (-not (Test-Path -LiteralPath $smi)) { return @() }
        # An older driver's nvidia-smi has no compute_cap field and fails: then nothing is known.
        $ErrorActionPreference = 'Continue'
        $lines = @(& $smi --query-gpu=compute_cap --format=csv,noheader 2>$null)
        if ($LASTEXITCODE -ne 0) { return @() }
        return @($lines | ForEach-Object { ([string]$_).Trim() } | Where-Object { $_ -match '^[0-9]+\.[0-9]+$' })
    }

    # The driver the CUDA package needs on this machine. A driver of the package's CUDA major version
    # runs the code it has for a GPU (CUDA minor version compatibility); a GPU it has only PTX for needs
    # the toolkit's own driver, which compiles that PTX.
    function Get-RequiredNvidiaDriver($Package) {
        $gpus = Get-NvidiaComputeCapabilities
        $native = @($Package.native_compute_capabilities | Where-Object { $null -ne $_ })
        if ($null -ne $Package.minimum_nvidia_driver_native -and $gpus.Count -and
                -not @($gpus | Where-Object { $native -notcontains $_ }).Count) {
            return [Version]$Package.minimum_nvidia_driver_native
        }
        return [Version]$Package.minimum_nvidia_driver
    }

    # A package list, checked before anything reads it.
    function Get-PackageList([string] $Address, [string] $Destination) {
        try { Download-File $Address $Destination }
        catch { throw "chelaserver: cannot download the Windows package list. No source build was started. $($_.Exception.Message)" }
        $package = Get-Content -LiteralPath $Destination -Raw | ConvertFrom-Json
        $backend = [string]$package.backend
        $suffix = @{ vulkan = 'windows-x64-vulkan'; cuda = 'windows-x64-cuda' }[$backend]
        if ($package.schema -ne 'chelaserver-package 1' -or $package.platform -ne 'windows-x64' -or -not $suffix) {
            throw 'chelaserver: unsupported Windows package list.'
        }
        if ($package.name -notmatch ('^chelaserver-[a-zA-Z0-9.-]+-' + $suffix + '$') -or
            $package.file -ne ($package.name + '.zip') -or $package.sha256 -notmatch '^[a-fA-F0-9]{64}$' -or
            ($package.size -isnot [int] -and $package.size -isnot [long]) -or [long]$package.size -lt 1 -or
            ($package.build -isnot [int] -and $package.build -isnot [long]) -or [long]$package.build -lt 1 -or
            $package.revision -notmatch '^[a-fA-F0-9]{40}$' -or
            ($backend -eq 'cuda' -and [string]$package.minimum_nvidia_driver -notmatch '^[0-9]+\.[0-9]+$') -or
            ($null -ne $package.minimum_nvidia_driver_native -and
                [string]$package.minimum_nvidia_driver_native -notmatch '^[0-9]+\.[0-9]+$') -or
            ($null -ne $package.native_compute_capabilities -and
                @($package.native_compute_capabilities | Where-Object { [string]$_ -notmatch '^[0-9]+\.[0-9]+$' }).Count)) {
            throw 'chelaserver: invalid Windows package metadata.'
        }
        return $package
    }

    # Throws $Failure when the packaged program that just ran failed, or the reason when Windows could not
    # start it: the loader ends a program that imports a function or library Windows lacks with 0xC0000139
    # or 0xC0000135.
    function Assert-Ran([string] $Failure) {
        if ($LASTEXITCODE -in @(-1073741511, -1073741515)) {
            throw ("chelaserver: Windows $([Environment]::OSVersion.Version.ToString(3)) lacks a system function " +
                'or library this package needs.')
        }
        if ($LASTEXITCODE) { throw $Failure }
    }

    function Install-Package {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Directory]::CreateDirectory($releases) | Out-Null
        # Keep the installed path short enough for Windows PowerShell 5 / .NET Framework.
        $release = Join-Path $releases ('package.' + [Guid]::NewGuid().ToString('N').Substring(0,12))
        [IO.Directory]::CreateDirectory($release) | Out-Null
        $complete = $false
        try {
            $listing = Join-Path $release 'latest.json'
            if ($env:CHELASERVER_PACKAGES) {
                $package = Get-PackageList $env:CHELASERVER_PACKAGES $listing
            } else {
                # An NVIDIA GPU runs the CUDA package once its driver runs the package's code for it.
                $driver = Get-NvidiaDriver
                $package = if ($driver) { Get-PackageList $CudaPackages $listing }
                $required = if ($package) { Get-RequiredNvidiaDriver $package }
                if ($package -and $driver -lt $required) {
                    Write-Output ("chelaserver: the CUDA package needs NVIDIA driver $required or later here " +
                        "and this machine has $driver; installing the Vulkan package. Update the driver and run " +
                        'this installer again to use CUDA.')
                    $package = $null
                }
                if (-not $package) { $package = Get-PackageList $VulkanPackages $listing }
            }
            # No Windows build is refused by its number: the packaged programs run below, and one Windows
            # cannot start fails the installation with the reason (Assert-Ran).
            $backend = [string]$package.backend
            Write-Output "Downloading Chela Server $($package.version), $backend ($([math]::Ceiling($package.size / 1000000)) MB)."
            $archive = Join-Path $release 'package.zip'
            Download-File $package.url $archive
            $hash = [Security.Cryptography.SHA256]::Create()
            $stream = [IO.File]::OpenRead($archive)
            try { $digest = [BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-', '') }
            finally { $hash.Dispose(); $stream.Dispose() }
            if ((Get-Item -LiteralPath $archive).Length -ne [long]$package.size -or
                $digest -ne $package.sha256) {
                throw 'chelaserver: the package download does not match its size and checksum.'
            }
            $zip = [IO.Compression.ZipFile]::OpenRead($archive)
            try {
                function Entry-Path($entry) {
                    $relative = $entry.FullName.Replace('/', '\')
                    $link = (($entry.ExternalAttributes -shr 16) -band 61440) -eq 40960
                    if ($relative.Contains(':') -or $link -or
                        -not $relative.StartsWith($package.name + '\', [StringComparison]::Ordinal)) {
                        throw 'chelaserver: unsafe path in the Windows package.'
                    }
                    $relative = $relative.Substring($package.name.Length + 1)
                    if (!$relative -and !$entry.Length) { return $null }
                    # The archive's validated single top folder is not duplicated on disk.
                    $target = [IO.Path]::GetFullPath((Join-Path $release $relative))
                    if (!$target.StartsWith($release + '\', [StringComparison]::OrdinalIgnoreCase)) {
                        throw 'chelaserver: unsafe path in the Windows package.'
                    }
                    return $target
                }
                foreach ($entry in $zip.Entries) { [void](Entry-Path $entry) }
                Write-Output "Unpacking Chela Server $($package.version)."
                foreach ($entry in $zip.Entries) {
                    $target = Entry-Path $entry
                    if (!$target) { continue }
                    if ($entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\')) {
                        [IO.Directory]::CreateDirectory($target) | Out-Null
                    } else {
                        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
                        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target)
                    }
                }
            } finally { $zip.Dispose() }
            $root = $release
            $command = Join-Path $root 'bin\chela-server.exe'
            $server = Join-Path $root 'bin\chelaserver.exe'
            $resources = Join-Path $root 'engine-resources.json'
            foreach ($file in @($command, $server, $resources, (Join-Path $root 'python\python.exe'))) {
                if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw 'chelaserver: the package is incomplete.' }
            }
            $oldResources = $env:CHELASERVER_RESOURCES
            # Windows reports a program it cannot start in a dialog that waits for a click, unless the error
            # mode, which the programs started here inherit, says not to (SEM_FAILCRITICALERRORS).
            $errorMode = $null
            try {
                if (-not ('Chela Server.ErrorMode' -as [type])) {
                    Add-Type -Namespace Chela Server -Name ErrorMode -MemberDefinition (
                        '[DllImport("kernel32.dll")] public static extern uint SetErrorMode(uint mode);')
                }
                $errorMode = [Chela Server.ErrorMode]::SetErrorMode(1)
                [void][Chela Server.ErrorMode]::SetErrorMode($errorMode -bor 1)
            } catch { $errorMode = $null } # where PowerShell cannot compile it, the dialog shows
            try {
                $env:CHELASERVER_RESOURCES = $resources
                $version = & $command --version --json
                Assert-Ran 'chelaserver: the packaged command does not run.'
                $version = $version | ConvertFrom-Json
                if ($version.build -ne $package.build -or $version.revision -ne $package.revision) {
                    throw 'chelaserver: the command version differs from its package list.'
                }
                & $command cli --help | Out-Null
                Assert-Ran 'chelaserver: the packaged chat command does not run.'
                & $command serve --help | Out-Null
                Assert-Ran 'chelaserver: the packaged server command does not run.'
                & $server --ssd-schema | Out-Null
                Assert-Ran 'chelaserver: the native engine or its runtime libraries do not run.'
            } finally {
                if ($null -ne $errorMode) { [void][Chela Server.ErrorMode]::SetErrorMode($errorMode) }
                if ($null -eq $oldResources) { Remove-Item Env:CHELASERVER_RESOURCES -ErrorAction SilentlyContinue }
                else { $env:CHELASERVER_RESOURCES = $oldResources }
            }
            Remove-Item -LiteralPath $archive, $listing -Force
            # The verified package remains available even if publishing the pointer fails.
            $complete = $true
            Publish-Release $root $command $resources
            Write-Output "Installed: $binDir\chela-server.cmd"
            if (($env:PATH -split ';') -notcontains $binDir) {
                Write-Output 'Add this directory to your terminal PATH:'
                Write-Output "  `$env:PATH = '$binDir;' + `$env:PATH"
            }
        } finally {
            if (-not $complete) { Remove-Stage $release }
        }
    }

    if (-not $env:CHELASERVER_FROM_SOURCE -and -not $env:CHELASERVER_REF -and ($env:CHELASERVER_PACKAGES -or $CudaPackages)) {
        Install-Package
        return
    }

    function Require([string] $Name) {
        if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
            throw "chelaserver: install $Name first. See docs/quickstart.md."
        }
    }
    Require git

    # The Microsoft Store's python.exe only opens the Store, so it must also run a program.
    $python = $null
    foreach ($candidate in @(@('python'), @('py', '-3'), @('python3'))) {
        if (Get-Command $candidate[0] -ErrorAction SilentlyContinue) {
            $rest = @($candidate | Select-Object -Skip 1)
            & $candidate[0] @rest -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>$null
            if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
        }
    }
    if (-not $python) { throw 'chelaserver: Python >=3.9 is required.' }

    $llvm = $null
    if (Get-Command clang -ErrorAction SilentlyContinue) {
        $llvm = Split-Path (Get-Command clang).Source
    } elseif (Test-Path "$env:ProgramFiles\LLVM\bin\clang.exe") {
        $llvm = "$env:ProgramFiles\LLVM\bin"
    } else {
        throw 'chelaserver: install LLVM clang first. See docs/quickstart.md.'
    }

    $vcvars = $env:CHELASERVER_VCVARS
    if (-not $vcvars) {
        $where = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $where) {
            $found = & $where -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($found) { $vcvars = Join-Path $found 'VC\Auxiliary\Build\vcvars64.bat' }
        }
    }
    if (-not $vcvars -or -not (Test-Path $vcvars)) {
        throw 'chelaserver: install the Visual Studio C++ build tools, or set CHELASERVER_VCVARS to vcvars64.bat.'
    }

    $jobs = if ($env:CHELASERVER_JOBS) { $env:CHELASERVER_JOBS } else { '4' }
    if ($jobs -notmatch '^[1-9][0-9]*$') { throw 'chelaserver: CHELASERVER_JOBS must be a positive integer.' }
    $ref = if ($env:CHELASERVER_REF) { $env:CHELASERVER_REF } else { $DefaultRef }
    $repository = if ($env:CHELASERVER_REPO) { $env:CHELASERVER_REPO } else { 'https://github.com/BDmajora/Chela-Server.git' }

    New-Item -ItemType Directory -Force (Join-Path $installHome 'releases'), $binDir | Out-Null
    $release = Join-Path $installHome ('releases\source.' + [IO.Path]::GetRandomFileName().Split('.')[0])
    New-Item -ItemType Directory $release | Out-Null
    $complete = $false
    try {
        $source = Join-Path $release 'source'
        # Keep the history for engine-resources.py's build number, without old file contents.
        & git clone --filter=blob:none --single-branch --branch $ref $repository $source
        if ($LASTEXITCODE) { throw 'chelaserver: git clone failed.' }
        $rest = @($python | Select-Object -Skip 1)
        # The GPU backend for this machine's GPUs, by the table the launch reads: CUDA for an NVIDIA
        # GPU, Vulkan for the others.
        $env:PYTHONPATH = Join-Path $source 'framework\src'
        $backend = & $python[0] @rest -m chelaserver.machine.backend
        $found = $LASTEXITCODE
        Remove-Item Env:PYTHONPATH
        if ($found) { throw 'chelaserver: reading the GPUs failed.' }
        $preset = 'windows-llvm'
        $vulkan = ''
        $targets = 'chelaserver chelaserver-cpuprobe chelaserver-ssdprobe'
        if ($backend -eq 'CUDA') {
            if (-not $env:CUDA_PATH -or -not (Test-Path -LiteralPath (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
                throw 'chelaserver: an NVIDIA GPU was found: install the CUDA toolkit (it sets CUDA_PATH).'
            }
            $preset = 'windows-cuda'
            $targets += ' chelaserver-memprobe'
        } elseif ($backend -ne 'CPU') {
            if ($env:VULKAN_SDK) { $vulkan = ' -DGGML_VULKAN=ON' }
            else { Write-Output 'chelaserver: a GPU was found; install the Vulkan SDK to use it.' }
        }
        $kind = if ($vulkan) { "$preset, Vulkan" } else { $preset }
        Write-Output "Building Chela Server ($kind). This may take several minutes."
        & $python[0] @rest -m venv (Join-Path $release 'venv')
        if ($LASTEXITCODE) { throw 'chelaserver: creating the Python environment failed.' }
        $scripts = Join-Path $release 'venv\Scripts'
        $py = Join-Path $scripts 'python.exe'
        & $py -m pip install --upgrade pip
        if ($LASTEXITCODE) { throw 'chelaserver: updating pip failed.' }
        & $py -m pip install 'cmake>=3.24,<5' ninja "$source\framework[hf]"
        if ($LASTEXITCODE) { throw 'chelaserver: installing the framework failed.' }

        $build = Join-Path $release 'build.bat'
        # A batch file: only cmd can keep vcvars64.bat's environment for the commands after it.
        Write-Batch $build @(
            '@echo off',
            "call `"$vcvars`" > nul || exit /b 1",
            "set `"PATH=$scripts;$llvm;%VULKAN_SDK%\Bin;%CUDA_PATH%\bin;%PATH%`"",
            "cd /d `"$source`" || exit /b 1",
            "cmake --preset $preset$vulkan || exit /b 1",
            "cmake --build build-$preset --parallel $jobs --target $targets || exit /b 1"
        )
        & cmd /c $build
        if ($LASTEXITCODE) { throw 'chelaserver: building the engine failed.' }
        $resources = Join-Path $release 'engine-resources.json'
        & $py (Join-Path $source 'scripts\engine-resources.py') --build (Join-Path $source "build-$preset") --output $resources
        if ($LASTEXITCODE) { throw 'chelaserver: describing the engine failed.' }
        $chelaserver = Join-Path $scripts 'chela-server.exe'
        & $chela-server cli --help | Out-Null
        if ($LASTEXITCODE) { throw 'chelaserver: the installed command does not run.' }
        & $chela-server serve --help | Out-Null
        if ($LASTEXITCODE) { throw 'chelaserver: the installed command does not run.' }
        # Everything below may publish a pointer to this fully verified release.
        # Retain it even if publishing the command fails halfway through.
        $complete = $true

        Publish-Release $release $chelaserver $resources
    } finally {
        if (-not $complete) { Remove-Stage $release }
    }

    Write-Output ''
    Write-Output "Installed: $binDir\chela-server.cmd"
    if (($env:PATH -split ';') -notcontains $binDir) {
        Write-Output 'Add this directory to your PATH (run now, and add it to your user environment):'
        Write-Output "  `$env:PATH = '$binDir;' + `$env:PATH"
    }
    @'

Download and chat (first launch downloads hundreds of GB):
  chela-server cli -hf unsloth/Qwen3.8-Flash-Next-GGUF

Start the OpenAI-compatible API:
  chela-server serve -hf unsloth/Qwen3.8-Flash-Next-GGUF
'@ | Write-Output
}

Install-ChelaServer -Arguments $args
