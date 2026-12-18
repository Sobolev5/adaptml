[CmdletBinding()]
param(
    [string]$Destination = "",
    [string]$CacheDirectory = "",
    [string]$AssetDirectory = "",
    [switch]$KeepInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Destination) {
    $Destination = Join-Path $Root "dist\AdaptML"
}
if (-not $CacheDirectory) {
    $CacheDirectory = Join-Path $Root ".local\agent-bootstrap"
}
$ProvidedAssets = -not [string]::IsNullOrWhiteSpace($AssetDirectory)
if ($ProvidedAssets) {
    $CacheDirectory = $AssetDirectory
}

function Resolve-FullPath([string]$Path) {
    return [System.IO.Path]::GetFullPath(
        [System.IO.Path]::Combine((Get-Location).Path, $Path)
    )
}

$Destination = Resolve-FullPath $Destination
$CacheDirectory = Resolve-FullPath $CacheDirectory
$Python = Join-Path $Destination "runtime\Scripts\python.exe"
$Model = Join-Path $Destination "models\SmolLM2-135M-Instruct"
$InstalledHarness = Join-Path $Destination "tools\agent_harness.py"
$RequiredFiles = @(
    (Join-Path $Destination "AdaptML.exe"),
    $Python,
    (Join-Path $Model "config.json"),
    $InstalledHarness,
    (Join-Path $Destination "examples\smart-home-commands.jsonl")
)

if (Test-Path -LiteralPath $Python -PathType Leaf) {
    foreach ($Path in $RequiredFiles) {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            throw "Existing destination is incomplete; missing $Path. Choose another -Destination."
        }
    }
    Write-Host "AdaptML is already prepared: $Destination" -ForegroundColor Green
    [pscustomobject]@{
        destination = $Destination
        python = $Python
        model = $Model
        already_installed = $true
    } | ConvertTo-Json -Compress
    exit 0
}
if (Test-Path -LiteralPath $Destination) {
    throw "Destination exists but does not contain a complete AdaptML runtime: $Destination. Choose another -Destination."
}
if (-not [Environment]::Is64BitOperatingSystem) {
    throw "The AdaptML Windows installer requires 64-bit Windows."
}

$BaseUrl = "https://github.com/Sobolev5/adaptml/releases/download/v0.1.0"
$InstallerName = "AdaptML-Setup-0.1.0.exe"
$InstallerLength = 3589571595
$InstallerHash = "1BD7044B3F8A2B44BE0788DA8AA113EA8B2DBABF8CC0F459476A5F8221E2F5BD"
$PartSpecs = @(
    @{
        Name = "$InstallerName.part1"
        Length = 1800000000
        Hash = "DBA2EAB3E1117E087DCA5A6B45E9FDDD51C6A8F34B5A3D69DF1B3FC10FC048CC"
    }
    @{
        Name = "$InstallerName.part2"
        Length = 1789571595
        Hash = "1048F1D53DDA4F76B85EFCE83ABFE5EDF99D6E97B17E18CD7994EC8B46BD66FA"
    }
)

function Test-File([string]$Path, [long]$Length, [string]$Hash) {
    $Item = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($Item.Length -ne $Length) {
        return $false
    }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Hash
}

function Download-File([string]$Url, [string]$Path) {
    Write-Host "Downloading $Url"
    try {
        & curl.exe --location --fail --silent --show-error --retry 3 --retry-delay 5 --output $Path $Url
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe exited with code $LASTEXITCODE"
        }
    }
    catch {
        if (Test-Path -LiteralPath $Path) {
            Remove-Item -LiteralPath $Path -Force
        }
        throw
    }
}

New-Item -ItemType Directory -Path $CacheDirectory -Force | Out-Null
$DownloadedParts = @()
$PartPaths = @()
foreach ($Spec in $PartSpecs) {
    $Path = Join-Path $CacheDirectory $Spec.Name
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        if (-not (Test-File $Path $Spec.Length $Spec.Hash)) {
            if ($ProvidedAssets) {
                throw "Provided asset has the wrong size or SHA-256: $Path"
            }
            Remove-Item -LiteralPath $Path -Force
        }
    }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        Download-File "$BaseUrl/$($Spec.Name)" $Path
        if (-not (Test-File $Path $Spec.Length $Spec.Hash)) {
            throw "Downloaded asset has the wrong size or SHA-256: $Path"
        }
        $DownloadedParts += $Path
    }
    else {
        Write-Host "Verified cached asset: $($Spec.Name)" -ForegroundColor Green
    }
    $PartPaths += $Path
}

$Installer = Join-Path $CacheDirectory $InstallerName
$CreatedInstaller = $false
if (Test-Path -LiteralPath $Installer -PathType Leaf) {
    if (-not (Test-File $Installer $InstallerLength $InstallerHash)) {
        if ($ProvidedAssets) {
            throw "Provided installer has the wrong size or SHA-256: $Installer"
        }
        Remove-Item -LiteralPath $Installer -Force
    }
}
if (-not (Test-Path -LiteralPath $Installer -PathType Leaf)) {
    Write-Host "Joining verified installer parts"
    try {
        $Output = [System.IO.File]::Open($Installer, [System.IO.FileMode]::CreateNew)
        try {
            foreach ($Part in $PartPaths) {
                $Source = [System.IO.File]::OpenRead($Part)
                try {
                    $Source.CopyTo($Output)
                }
                finally {
                    $Source.Dispose()
                }
            }
        }
        finally {
            $Output.Dispose()
        }
        $CreatedInstaller = $true
        if (-not (Test-File $Installer $InstallerLength $InstallerHash)) {
            throw "Joined installer has the wrong size or SHA-256."
        }
    }
    catch {
        if (Test-Path -LiteralPath $Installer) {
            Remove-Item -LiteralPath $Installer -Force
        }
        throw
    }
}
else {
    Write-Host "Verified cached installer: $InstallerName" -ForegroundColor Green
}

$InstallLog = Join-Path $CacheDirectory "install.log"
Write-Host "Installing AdaptML to $Destination"
$Arguments = @(
    "/SP-",
    "/VERYSILENT",
    "/SUPPRESSMSGBOXES",
    "/NORESTART",
    "/NOICONS",
    "/DIR=`"$Destination`"",
    "/LOG=`"$InstallLog`""
)
$Process = Start-Process -FilePath $Installer -ArgumentList $Arguments -Wait -PassThru
if ($Process.ExitCode -ne 0) {
    throw "AdaptML installer exited with code $($Process.ExitCode). See $InstallLog"
}

foreach ($Path in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Installation completed without required file: $Path"
    }
}

& $Python -I $InstalledHarness --help | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "The installed Python harness did not start successfully."
}

if (-not $KeepInstaller) {
    if ($CreatedInstaller) {
        Remove-Item -LiteralPath $Installer -Force
    }
    foreach ($Path in $DownloadedParts) {
        Remove-Item -LiteralPath $Path -Force
    }
}

Write-Host "AdaptML agent environment is ready." -ForegroundColor Green
[pscustomobject]@{
    destination = $Destination
    python = $Python
    model = $Model
    already_installed = $false
} | ConvertTo-Json -Compress
