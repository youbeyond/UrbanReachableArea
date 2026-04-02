$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtimeRoot = Join-Path $projectRoot ".runtime\python"
$venvRoot = Join-Path $projectRoot ".venv"
$activateScript = Join-Path $venvRoot "Scripts\Activate.ps1"

if (-not (Test-Path -LiteralPath $activateScript)) {
    throw "Virtual environment is missing. Run .\scripts\Bootstrap-LocalPythonRuntime.ps1 first."
}

$env:PYTHONNOUSERSITE = "1"
$env:PIP_CACHE_DIR = (Join-Path $projectRoot ".cache\pip")
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_NO_INPUT = "1"
$env:TMP = (Join-Path $projectRoot ".cache\tmp")
$env:TEMP = $env:TMP
$env:MPLCONFIGDIR = (Join-Path $projectRoot ".cache\matplotlib")
$env:JUPYTER_CONFIG_DIR = (Join-Path $projectRoot ".jupyter\config")
$env:JUPYTER_DATA_DIR = (Join-Path $projectRoot ".jupyter\data")
$env:JUPYTER_PATH = (Join-Path $projectRoot ".jupyter\share\jupyter")
$env:IPYTHONDIR = (Join-Path $projectRoot ".jupyter\ipython")

foreach ($path in @(
    $env:PIP_CACHE_DIR,
    $env:TMP,
    $env:MPLCONFIGDIR,
    $env:JUPYTER_CONFIG_DIR,
    $env:JUPYTER_DATA_DIR,
    $env:JUPYTER_PATH,
    $env:IPYTHONDIR
)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

$env:PATH = (Join-Path $runtimeRoot "tools") + ";" + (Join-Path $venvRoot "Scripts") + ";" + $env:PATH
. $activateScript

Write-Host "Activated local project Python."
Write-Host "Python: $(Join-Path $venvRoot 'Scripts\python.exe')"
Write-Host "Jupyter prefix: $(Join-Path $projectRoot '.jupyter')"
Write-Host "Tip: dot-source this script, e.g. . .\scripts\Activate-ProjectPython.ps1"
