# Project Context

## Project

`city_23 / Fuzhou 15-minute walking catchment` analysis and clustering.

## Working directory

`F:\GlobalReachableArea\fuzhou_15walking_catchment`

## Environment

- Use only: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.venv`
- Bootstrap runtime from: `F:\GlobalReachableArea\fuzhou_15walking_catchment\.runtime\python\tools\python.exe`
- See also: `ENVIRONMENT.md`

## Current recommended method

Current recommended main method:

- `patchwise_profile_clustering`

Current recommended result files inside this project:

- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_clusters.json`
- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_clusters_map.png`
- `F:\GlobalReachableArea\fuzhou_15walking_catchment\methods\patchwise_profile_clustering\outputs\core\city_23_patchwise_profile_partitions.tif`

## Key inputs

- Resistance raster: `F:\GlobalReachableArea\fuzhou_15walking_catchment\inputs\city_23.tif`
- Population raster: `F:\GlobalReachableArea\fuzhou_15walking_catchment\inputs\worldpop_city_23.tif`
- Boundary shapefile: `F:\GlobalReachableArea\urban_boundary\urban_boundary_merge.shp`

## Key assumption

Use:

- `15 min = 900 cost units`

This follows the earlier notebook convention that treated:

- `10 min = 600`

## Goal in this new project

This project already contains the historical `city_23` methods, inputs, checkpoints, and result outputs.

Use this project as the single workspace for continuing `city_23` accessibility-shape analysis, clustering, visualization, and future refinements.
