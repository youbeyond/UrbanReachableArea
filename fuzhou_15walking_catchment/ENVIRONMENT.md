# Project Environment

For broader project operating rules and new-thread onboarding, read `AGENTS.md` first. This file stays focused on environment-specific rules.

This project uses one workspace-local Python runtime and one workspace-local virtual environment only:

- Local CPython runtime: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python`
- Runtime executable: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`
- Project virtual environment: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`
- Venv executable: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv\Scripts\python.exe`

## Required rule

All Python code, tests, notebooks, and scripts for this project must run in the local runtime or the local `.venv`.

Do not rely on:

- global `conda`
- a global Python install
- a different virtual environment

Do not use the legacy conda environment for new work:

- Legacy environment: `F:\GlobalReachableArea\fuzhou_15walking_catchment\env\py314_fuzhou_15walking_catchment`

## Bootstrap

Create or rebuild the local runtime and `.venv` with:

```powershell
.\scripts\Bootstrap-LocalPythonRuntime.ps1
```

This script will:

- download the official CPython 3.14 x64 NuGet package into `.runtime`
- create `.venv` from `.runtime\python\tools\python.exe`
- download wheels into `.wheelhouse`
- install packages from `.wheelhouse`
- generate `requirements.lock.txt`
- install a project-local Jupyter kernel into `.jupyter`

## Activation

Dot-source the activation script so the current PowerShell session inherits the project-local cache and Jupyter paths:

```powershell
. .\scripts\Activate-ProjectPython.ps1
```

After activation, run Python with:

```powershell
python your_script.py
```

## Dependency manifests

- Direct dependencies: `F:\GlobalReachableArea\fuzhou_15walking_catchment\requirements.in`
- Locked environment snapshot: `F:\GlobalReachableArea\fuzhou_15walking_catchment\requirements.lock.txt`
- Legacy conda reference only: `F:\GlobalReachableArea\fuzhou_15walking_catchment\environment_py314_fuzhou_15walking_catchment.yml`

## Validation

Validate the local runtime and `.venv` with:

```powershell
.\.venv\Scripts\python.exe .\scripts\Validate-LocalPythonEnv.py
```

The validation report is written to:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\work\local_python_env_validation_report.json`

## Notebook rule

If a notebook is used in this project, attach it to the project-local kernel installed under `.jupyter`.
