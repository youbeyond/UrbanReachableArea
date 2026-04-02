# New Thread Start

Start every new thread from this project directory:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment`

Read these files first:

1. `AGENTS.md`
2. `context/NEXT_THREAD_START.md`
3. `context/PROJECT_CONTEXT.md`
4. `context/DECISIONS_LOG.md`
5. `ENVIRONMENT.md`
6. `docs/README_city23_package.md`

Default environment:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`

Local runtime:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`

Execution rule:

- bootstrap once with `.\scripts\Bootstrap-LocalPythonRuntime.ps1`
- activate PowerShell with `. .\scripts\Activate-ProjectPython.ps1`
- run Python only from the project-local `.venv`

Current recommended main method:

- `patchwise_profile_clustering`

Standard prompt template for a new thread:

`This is the project F:\GlobalReachableArea\fuzhou_15walking_catchment. Please read AGENTS.md, context/NEXT_THREAD_START.md, context/PROJECT_CONTEXT.md, context/DECISIONS_LOG.md, ENVIRONMENT.md, and docs/README_city23_package.md first. All Python code, tests, notebooks, and scripts in this project must use F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv, created from F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe. The current recommended main method is patchwise_profile_clustering. My task for this thread is: ...`
