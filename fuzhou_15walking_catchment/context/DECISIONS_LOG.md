# Decisions Log

## Locked decisions

1. The new project directory is:
   `F:\GlobalReachableArea\fuzhou_15walking_catchment`

2. All Python operations in this project must use:
   `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`

3. The workspace-local runtime for creating that environment is:
   `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`

4. The legacy conda environment:
   `F:\GlobalReachableArea\fuzhou_15walking_catchment\env\py314_fuzhou_15walking_catchment`
   should not be used directly for new project work and should be deleted only after the local runtime and `.venv` validate successfully.

5. Historical `city_23` methods, inputs, checkpoints, and outputs have been migrated into:
   `F:\GlobalReachableArea\fuzhou_15walking_catchment`
   and all future work should continue inside this project.

6. Population-weighted results are not treated as an independent method version.
   They are treated as derived results attached to a method.

7. The current recommended main method is:
   `patchwise_profile_clustering`

8. `shape medoid` outputs belong to the derived-results layer of:
   `fullpoint_radial_clustering`

9. The main time-cost assumption remains:
   `15 min = 900 cost units`
