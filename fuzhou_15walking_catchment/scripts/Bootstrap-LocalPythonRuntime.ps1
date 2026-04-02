[CmdletBinding()]
param(
    [string]$PythonVersion = "3.14.3"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtimeRoot = Join-Path $projectRoot ".runtime"
$pythonRoot = Join-Path $runtimeRoot "python"
$downloadsRoot = Join-Path $runtimeRoot "downloads"
$venvRoot = Join-Path $projectRoot ".venv"
$wheelhouseRoot = Join-Path $projectRoot ".wheelhouse"
$cacheRoot = Join-Path $projectRoot ".cache"
$pipCacheRoot = Join-Path $cacheRoot "pip"
$tmpRoot = Join-Path $cacheRoot "tmp"
$matplotlibCacheRoot = Join-Path $cacheRoot "matplotlib"
$jupyterRoot = Join-Path $projectRoot ".jupyter"
$requirementsIn = Join-Path $projectRoot "requirements.in"
$requirementsLock = Join-Path $projectRoot "requirements.lock.txt"
$packageFile = Join-Path $downloadsRoot ("python-{0}.nupkg" -f $PythonVersion)
$packageZip = Join-Path $downloadsRoot ("python-{0}.zip" -f $PythonVersion)
$packageUrl = "https://www.nuget.org/api/v2/package/python/$PythonVersion"
$runtimePython = Join-Path $pythonRoot "tools\python.exe"
$venvPython = Join-Path $venvRoot "Scripts\python.exe"
$venvPip = Join-Path $venvRoot "Scripts\pip.exe"
$venvCfg = Join-Path $venvRoot "pyvenv.cfg"
$kernelName = "fuzhou_15walking_catchment"
$kernelDisplayName = "Python (.venv) fuzhou_15walking_catchment"

foreach ($path in @($runtimeRoot, $downloadsRoot, $wheelhouseRoot, $cacheRoot, $pipCacheRoot, $tmpRoot, $matplotlibCacheRoot, $jupyterRoot)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

$env:PYTHONNOUSERSITE = "1"
$env:PIP_CACHE_DIR = $pipCacheRoot
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_NO_INPUT = "1"
$env:TMP = $tmpRoot
$env:TEMP = $tmpRoot
$env:MPLCONFIGDIR = $matplotlibCacheRoot
$env:JUPYTER_CONFIG_DIR = (Join-Path $jupyterRoot "config")
$env:JUPYTER_DATA_DIR = (Join-Path $jupyterRoot "data")
$env:JUPYTER_PATH = (Join-Path $jupyterRoot "share\jupyter")
$env:IPYTHONDIR = (Join-Path $jupyterRoot "ipython")

foreach ($path in @($env:JUPYTER_CONFIG_DIR, $env:JUPYTER_DATA_DIR, $env:JUPYTER_PATH, $env:IPYTHONDIR)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

if (-not (Test-Path -LiteralPath $packageFile)) {
    Write-Host "Downloading CPython NuGet package $PythonVersion ..."
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri $packageUrl -OutFile $packageFile
}

$installedVersion = $null
if (Test-Path -LiteralPath $runtimePython) {
    $installedVersion = (& $runtimePython --version) -replace '^Python\s+', ''
}

if ($installedVersion -ne $PythonVersion) {
    if (Test-Path -LiteralPath $pythonRoot) {
        Remove-Item -LiteralPath $pythonRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $pythonRoot | Out-Null
    Copy-Item -LiteralPath $packageFile -Destination $packageZip -Force
    Expand-Archive -LiteralPath $packageZip -DestinationPath $pythonRoot -Force
}

if (-not (Test-Path -LiteralPath $runtimePython)) {
    throw "Runtime python not found at $runtimePython"
}

& $runtimePython -m ensurepip --upgrade

$recreateVenv = $false
if (-not (Test-Path -LiteralPath $venvPython)) {
    $recreateVenv = $true
} elseif (Test-Path -LiteralPath $venvCfg) {
    $cfgText = Get-Content -Raw -LiteralPath $venvCfg
    if ($cfgText -notmatch [regex]::Escape((Join-Path $pythonRoot "tools"))) {
        $recreateVenv = $true
    }
}

if ($recreateVenv -and (Test-Path -LiteralPath $venvRoot)) {
    Remove-Item -LiteralPath $venvRoot -Recurse -Force
}

if ($recreateVenv) {
    & $runtimePython -m venv $venvRoot
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "Virtual environment python not found at $venvPython"
}

Write-Host "Downloading wheels into $wheelhouseRoot ..."
& $venvPython -m pip download --only-binary=:all: --dest $wheelhouseRoot -r $requirementsIn

Write-Host "Installing packages from local wheelhouse ..."
& $venvPython -m pip install --no-index --find-links $wheelhouseRoot -r $requirementsIn

Write-Host "Writing lock file ..."
& $venvPython -m pip freeze --all | Set-Content -LiteralPath $requirementsLock -Encoding ascii

Write-Host "Installing local Jupyter kernel ..."
& $venvPython -m ipykernel install --prefix $jupyterRoot --name $kernelName --display-name $kernelDisplayName

Write-Host "Bootstrap complete."
Write-Host "Runtime: $runtimePython"
Write-Host "Venv:    $venvPython"
