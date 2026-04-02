# AGENTS.md

## Project Identity

- Project: `city_23 / Fuzhou 15-minute walking catchment`
- Workspace root: `F:\GlobalReachableArea\fuzhou_15walking_catchment`
- Current recommended method: `patchwise_profile_clustering`
- Locked time-cost assumption: `15 min = 900 cost units`

Current recommended core outputs:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_clusters.json`
- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_clusters_map.png`
- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_partitions.tif`

## Mandatory Startup Sequence

Start every new thread from:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment`

Read these files first, in this order:

1. `AGENTS.md`
2. `context/NEXT_THREAD_START.md`
3. `context/PROJECT_CONTEXT.md`
4. `context/DECISIONS_LOG.md`
5. `ENVIRONMENT.md`
6. `docs/README_city23_package.md`

If a new thread does not explicitly mention this startup sequence, follow it anyway before making environment or workflow decisions.

## Environment Rules

Use only the workspace-local Python environment:

- Virtual environment: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`
- Python executable: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv\Scripts\python.exe`
- Runtime source for rebuilding the venv: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`

Never use:

- global `conda`
- a global Python install
- another venv
- the deleted legacy conda workflow

All Python scripts, tests, notebooks, validation runs, and one-off commands must run from the project-local `.venv`.

## Daily Run Workflow

Bootstrap the local runtime and `.venv` when the environment is missing or needs a clean rebuild:

```powershell
.\scripts\Bootstrap-LocalPythonRuntime.ps1
```

Activate the project environment in PowerShell:

```powershell
. .\scripts\Activate-ProjectPython.ps1
```

After activation, run project commands with:

```powershell
python your_script.py
```

Use the project-local Jupyter setup under:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\.jupyter`

If notebooks are used, attach them to the local kernel installed by the bootstrap script.

## Dependency Management Workflow

When adding or updating Python packages, always use the workspace-local package workflow.

1. Edit direct dependencies in `requirements.in`
2. Download wheels into `.\.wheelhouse`
3. Install from `.\.wheelhouse`
4. Refresh `requirements.lock.txt`
5. Re-run validation

Recommended command sequence after activation:

```powershell
python -m pip download --only-binary=:all: --dest .\.wheelhouse -r .\requirements.in
python -m pip install --no-index --find-links .\.wheelhouse -r .\requirements.in
python -m pip freeze --all > .\requirements.lock.txt
python .\scripts\Validate-LocalPythonEnv.py
```

Do not install packages outside this workflow.

## Validation Workflow

Validate the local runtime and `.venv` with:

```powershell
.\.venv\Scripts\python.exe .\scripts\Validate-LocalPythonEnv.py
```

Validation report:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\work\local_python_env_validation_report.json`

Treat validation failures as blockers before:

- deleting environment artifacts
- handing work off to another thread
- claiming the environment is healthy

## Canonical Inputs And Outputs

Canonical raster inputs:

- Resistance raster: `F:\GlobalReachableArea\fuzhou_15walking_catchment\inputs\city_23.tif`
- Population raster: `F:\GlobalReachableArea\fuzhou_15walking_catchment\inputs\worldpop_city_23.tif`

Boundary input:

- `F:\GlobalReachableArea\urban_boundary\urban_boundary_merge.shp`

Keep using these canonical names in scripts, docs, and new work unless there is an intentional repo-wide migration.

## Workspace Conventions

Main folders:

- `inputs`: canonical input rasters
- `methods`: historical and active method implementations
- `checkpoints`: cross-method reusable intermediate results
- `docs`: method/package documentation
- `context`: current thread-start and project rules
- `work`: transient working outputs and validation reports
- `outputs`: workspace-level outputs if needed
- `.runtime`, `.venv`, `.wheelhouse`, `.cache`, `.jupyter`: local runtime and environment state

Method-level conventions:

- method scripts live under each method's `scripts`
- main results live under each method's `outputs/core`
- derived results live under each method's `outputs/derived`

## Do-Not-Do Rules

Do not:

- recreate a Conda-based workflow for this project
- run Python from outside `.\.venv`
- install packages directly from a random shell without updating `requirements.in`
- skip `.wheelhouse` when changing dependencies
- rename canonical inputs without updating scripts and docs consistently
- delete validation artifacts while debugging environment issues
- assume a relative `10 min = 600` style convention has changed; the locked assumption remains `15 min = 900 cost units`

## New-Thread Prompt Template

Use this template when starting future threads:

`This is the project F:\GlobalReachableArea\fuzhou_15walking_catchment. Please read AGENTS.md, context/NEXT_THREAD_START.md, context/PROJECT_CONTEXT.md, context/DECISIONS_LOG.md, ENVIRONMENT.md, and docs/README_city23_package.md first. All Python code, tests, notebooks, and scripts in this project must use F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv, created from F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe. The current recommended main method is patchwise_profile_clustering. My task for this thread is: ...`

## Quick Checks For A New Thread

Before doing substantial work, confirm:

- current directory is `F:\GlobalReachableArea\fuzhou_15walking_catchment`
- `.\.venv\Scripts\python.exe` exists
- canonical input names are present in `inputs`
- the task is consistent with the recommended method and locked assumptions

If environment health is uncertain, run validation before proceeding.
