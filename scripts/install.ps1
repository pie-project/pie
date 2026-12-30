# pie installer - served at https://pie-project.org/install.ps1
#
#   irm https://pie-project.org/install.ps1 | iex
#   $env:PIE_VERSION = "0.7.0"; irm https://pie-project.org/install.ps1 | iex
#
# Environment overrides:
#   PIE_VERSION       Release tag (default: the latest release).
#   PIE_FLAVOR        cuda (native CUDA, needs an NVIDIA GPU; default) or vulkan
#                     (any Vulkan 1.2 device).
#   PIE_INSTALL_DIR   Install location for Pie binaries (default: %LOCALAPPDATA%\Pie\bin).
#   PIE_REPO          GitHub owner/name (default: pie-project/pie).
#   PIE_DOWNLOAD_BASE Override the asset base URL (default: GitHub releases).
#   PIE_NO_PATH       Do not add PIE_INSTALL_DIR to the user PATH when set.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0

function Write-Heading($Message) {
    Write-Host ""
    Write-Host $Message -ForegroundColor White
}

function Write-Detail($Message) {
    Write-Host "  $Message" -ForegroundColor DarkGray
}

function Write-Step($Message) {
    Write-Host "==> $Message" -ForegroundColor White
}

function Write-Ok($Message) {
    Write-Host "success: $Message" -ForegroundColor Green
}

function Write-Warn($Message) {
    Write-Host "warning: $Message" -ForegroundColor Yellow
}

function Stop-WithError($Message) {
    Write-Host "error: $Message" -ForegroundColor Red
    exit 1
}

function Get-EnvOrDefault($Name, $Default) {
    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ([string]::IsNullOrWhiteSpace($value)) {
        return $Default
    }
    return $value
}

function Test-PathEntry($PathValue, $Entry) {
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        return $false
    }
    foreach ($part in ($PathValue -split ";")) {
        if ($part.TrimEnd("\") -ieq $Entry.TrimEnd("\")) {
            return $true
        }
    }
    return $false
}

function Add-UserPath($Entry) {
    if ([Environment]::GetEnvironmentVariable("PIE_NO_PATH", "Process")) {
        Write-Warn "$Entry was not added to PATH because PIE_NO_PATH is set."
        if (-not (Test-PathEntry $env:Path $Entry)) {
            $env:Path = "$Entry;$env:Path"
        }
        return
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Test-PathEntry $userPath $Entry)) {
        if ([string]::IsNullOrWhiteSpace($userPath)) {
            $newPath = $Entry
        } else {
            $newPath = "$userPath;$Entry"
        }
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Warn "$Entry was added to your user PATH. Open a new terminal to use pie from PATH."
    }

    if (-not (Test-PathEntry $env:Path $Entry)) {
        $env:Path = "$Entry;$env:Path"
    }
}

function Save-Url($Url, $OutFile) {
    $command = Get-Command Invoke-WebRequest
    $params = @{
        Uri = $Url
        OutFile = $OutFile
    }
    if ($command.Parameters.ContainsKey("UseBasicParsing")) {
        $params.UseBasicParsing = $true
    }

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            Invoke-WebRequest @params
            return
        } catch {
            if ($attempt -eq 3) {
                throw
            }
            Start-Sleep -Seconds (2 * $attempt)
        }
    }
}

function Get-AssetName($Flavor) {
    switch ($Flavor.ToLowerInvariant()) {
        "cuda" {
            return "pie-x86_64-windows-cuda.zip"
        }
        "vulkan" {
            return "pie-x86_64-windows-vulkan.zip"
        }
        default {
            Stop-WithError "no '$Flavor' build for windows/x86_64. Published Windows builds are 'cuda' (native CUDA; requires an NVIDIA GPU) and 'vulkan' (any Vulkan 1.2 device)."
        }
    }
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {
    # Best effort for older Windows PowerShell hosts.
}

if ($env:OS -ne "Windows_NT") {
    Stop-WithError "install.ps1 only supports native Windows. On Linux/macOS, use install.sh."
}

$machineArch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($machineArch -notin @("AMD64", "x86_64")) {
    Stop-WithError "unsupported architecture: $machineArch. This script installs the x86_64 builds; the ARM64 one is pie-aarch64-windows-vulkan.zip among the release's assets."
}

$repo = Get-EnvOrDefault "PIE_REPO" "pie-project/pie"
# Unset, the latest release: GitHub redirects `releases/latest/download/` to it.
$version = Get-EnvOrDefault "PIE_VERSION" "latest"
$installDir = Get-EnvOrDefault "PIE_INSTALL_DIR" (Join-Path $env:LOCALAPPDATA "Pie\bin")
$releasePath = if ($version -eq "latest") { "latest/download" } else { "download/$version" }
$downloadBase = Get-EnvOrDefault "PIE_DOWNLOAD_BASE" "https://github.com/$repo/releases/$releasePath"
$flavor = Get-EnvOrDefault "PIE_FLAVOR" "cuda"
$asset = Get-AssetName $flavor
$url = "$downloadBase/$asset"

Write-Heading "Installing Pie"
Write-Detail "Version:  $version"
Write-Detail "Platform: windows/x86_64"
Write-Detail "Flavor:   $flavor"
Write-Detail "Target:   $(Join-Path $installDir "pie.exe")"
if ($env:PIE_VERBOSE) {
    Write-Detail "Asset:    $url"
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("pie-install-" + [Guid]::NewGuid().ToString("N"))
$archive = Join-Path $tmp $asset
$extractDir = Join-Path $tmp "extract"

try {
    New-Item -ItemType Directory -Force -Path $tmp, $extractDir | Out-Null

    Write-Step "Downloading release archive"
    try {
        Save-Url $url $archive
    } catch {
        Stop-WithError "download failed for $url. Check PIE_VERSION=$version and PIE_FLAVOR=$flavor, then try again."
    }

    Write-Step "Extracting archive"
    try {
        Expand-Archive -Path $archive -DestinationPath $extractDir -Force
    } catch {
        Stop-WithError "downloaded file is not a valid zip archive: $url"
    }

    $sourceExe = Get-ChildItem -Path $extractDir -Filter "pie.exe" -File -Recurse | Select-Object -First 1
    if (-not $sourceExe) {
        Stop-WithError "archive did not contain a pie.exe binary"
    }

    Write-Step "Installing binaries"
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    $installedBins = @()
    foreach ($binName in @("pie.exe", "pie-server.exe", "pie-worker.exe", "pie-controller.exe", "pie-gateway.exe", "pie-pool.exe", "ztensor.exe", "pie-tune.exe", "pie-doctor.exe")) {
        $candidate = Get-ChildItem -Path $extractDir -Filter $binName -File -Recurse | Select-Object -First 1
        if ($candidate) {
            Copy-Item -Force -Path $candidate.FullName -Destination (Join-Path $installDir $binName)
            $installedBins += $binName
        }
    }

    Add-UserPath $installDir

    Write-Ok "Installed $($installedBins -join ', ') to $installDir"

    # What pie loads at run time lives in `<prefix>\share\pie\` adjacent to
    # `<prefix>\bin\` so Pie remains 100% stateless.
    $prefixDir = Split-Path -Parent $installDir
    $shareDir = Join-Path $prefixDir "share\pie"

    # In the binary archive: the scheduling policies and the drivers
    # (`<name>.wasm`), the models (`<entry>.poem` and the `lib\` they load), and
    # the importers `ztensor import` reads a release by (`<family>.poem`).
    foreach ($kind in @("policies", "drivers", "models", "importers")) {
        Write-Step "Installing $kind"
        $kindSrc = Join-Path $extractDir "share\pie\$kind"
        $kindDir = Join-Path $shareDir $kind
        if (Test-Path $kindSrc) {
            New-Item -ItemType Directory -Force -Path $kindDir | Out-Null
            Copy-Item -Force -Recurse -Path (Join-Path $kindSrc "*") -Destination $kindDir
            Write-Ok "$kind were installed to $kindDir"
        } elseif ($kind -eq "importers") {
            Write-Detail "The archive carries no importers"
        } elseif ($kind -eq "policies") {
            Write-Warn "the archive carries no policies; pie-server needs $(Join-Path $kindDir "default.wasm") (or [runtime] worker_policy naming a .wasm path)"
        } else {
            Write-Detail "The archive carries no ${kind}: this release has them in its binaries"
        }
    }

    # Python and JavaScript inferlets run under a language component per
    # language. Each archive extracts into `<prefix>\share\pie\languages\`.
    Write-Step "Installing Python and JavaScript support"
    foreach ($language in @("python", "javascript")) {
        $langArchive = Join-Path $tmp "pie-language-$language.tar.gz"
        $langUrl = "$downloadBase/pie-language-$language.tar.gz"
        try {
            Save-Url $langUrl $langArchive
            New-Item -ItemType Directory -Force -Path $shareDir | Out-Null
            & tar -C $shareDir -xzf $langArchive
            if ($LASTEXITCODE -ne 0) { throw "tar exited with $LASTEXITCODE" }
            Write-Ok "$language support was installed to $(Join-Path $shareDir "languages")"
        } catch {
            Write-Warn "no pie-language-$language.tar.gz for this release ($langUrl); $language inferlets need $language.wasm in $(Join-Path $shareDir "languages") (or [runtime] languages_dir in config.toml)"
        }
    }

    Write-Heading "Next steps"
    Write-Detail "pie --version"
    Write-Detail "pie-doctor"
    Write-Detail "ztensor import --arch <family>.poem -a size=... .\checkpoint -o .\model.zt"
    Write-Detail "pie-server --arch <family>.poem -a size=... --weights .\model.zt --driver chatml.wasm"
} finally {
    if (Test-Path $tmp) {
        Remove-Item -Recurse -Force $tmp
    }
}
