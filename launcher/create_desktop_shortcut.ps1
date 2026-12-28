param(
    [string]$ShortcutPath = "",
    [switch]$SkipSync
)

$ErrorActionPreference = "Stop"

$LauncherDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $LauncherDir
$LauncherBat = Join-Path $LauncherDir "launch_app.bat"
$IconPath = Join-Path $LauncherDir "app_icon.ico"

if (-not (Test-Path $LauncherBat)) {
    throw "Launcher script not found at '$LauncherBat'."
}

function Find-UvExecutable {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $candidates = @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:LOCALAPPDATA "uv\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }
    return $null
}

function Add-DirToPath {
    param([string]$Dir)
    if (-not $Dir -or -not (Test-Path $Dir)) {
        return
    }
    $sessionParts = ($env:Path -split ";") | Where-Object { $_ }
    if ($sessionParts -notcontains $Dir) {
        $env:Path = "$Dir;$env:Path"
    }
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $userParts = @()
    if ($userPath) {
        $userParts = ($userPath -split ";") | Where-Object { $_ }
    }
    if ($userParts -notcontains $Dir) {
        $newUserPath = if ($userPath) { "$Dir;$userPath" } else { $Dir }
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    }
}

$UvExe = Find-UvExecutable
if (-not $UvExe) {
    Write-Output "uv was not found. Installing uv..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
        Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    } catch {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            Write-Output "Falling back to winget to install astral-sh.uv..."
            & $winget.Source install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to install uv via winget (exit code $LASTEXITCODE)."
            }
        } else {
            throw "Failed to install uv: $($_.Exception.Message)"
        }
    }

    $UvExe = Find-UvExecutable
    if (-not $UvExe) {
        throw "uv installation completed, but uv.exe could not be located."
    }
}

Add-DirToPath -Dir (Split-Path -Parent $UvExe)
Write-Output "Using uv: $UvExe"

if (-not $SkipSync) {
    Push-Location $ProjectRoot
    try {
        Write-Output "Syncing Python environment and dependencies with uv sync..."
        & $UvExe sync
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync failed with exit code $LASTEXITCODE."
        }
    } finally {
        Pop-Location
    }
}

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Write-Warning "No .env file found in '$ProjectRoot'. Add GOOGLE_API_KEY or GEMINI_API_KEY before running queries."
}
if (-not (Test-Path (Join-Path $ProjectRoot "archive\shop-product-catalog.csv"))) {
    Write-Warning "Catalog file not found at '$ProjectRoot\archive\shop-product-catalog.csv'."
}

if ([string]::IsNullOrWhiteSpace($ShortcutPath)) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    if ([string]::IsNullOrWhiteSpace($DesktopDir)) {
        $DesktopDir = Join-Path $env:USERPROFILE "Desktop"
    }
    if (-not (Test-Path $DesktopDir)) {
        throw "Could not locate Desktop folder at '$DesktopDir'."
    }
    $ShortcutPath = Join-Path $DesktopDir "Retail Store AI Assistant.lnk"
} else {
    $ParentDir = Split-Path -Parent $ShortcutPath
    if ($ParentDir -and -not (Test-Path $ParentDir)) {
        New-Item -ItemType Directory -Force -Path $ParentDir | Out-Null
    }
}

$WScriptShell = New-Object -ComObject WScript.Shell
$Shortcut = $WScriptShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $LauncherBat
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description = "Launch Retail Store AI Assistant"
if (Test-Path $IconPath) {
    $Shortcut.IconLocation = "$IconPath,0"
}
$Shortcut.Save()

Write-Output "Created desktop shortcut: $ShortcutPath"
