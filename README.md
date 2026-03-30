# UrbanReachableArea

Version: `v0.1.0`

This repository contains the code used to explore population-weighted urban reachability patterns, using `city_23` as the working example in the current snapshot.

## Included files

- `Mannual_calc_green_ratio2.ipynb`: exploratory notebook used during the analysis workflow.
- `find_unmatched_merged_files.py`: checks which merged city files are missing from the filtered city list spreadsheet.
- `compute_city23_population_weighted_shape.py`: estimates the average 15-minute reachable shape using population-weighted sampling.
- `classify_city23_accessibility_shapes.py`: clusters sampled reachable shapes by their morphology.
- `classify_city23_boundary_spatial_partitions.py`: combines morphology and spatial position to partition reachable-shape regions within the city boundary.
- `environment_py314_green_ratio.yml`: reproducible Conda environment definition for the scripts in this repository.
- `VERSION`: repository snapshot version for this public release.

## Data intentionally excluded from Git

This public repository excludes local environments, large raster files, shapefiles, spreadsheets, derived figures, and analysis outputs. The code expects those inputs to exist locally when you run the scripts.

Required local inputs for the current example:

- `results_2021_filtered.xlsx`
- `merged_files/city_23.tif`
- `city_23.tif`
- `urban_boundary/urban_boundary_merge.shp` and its companion shapefile sidecars

## Environment

```powershell
conda env create -f environment_py314_green_ratio.yml
conda activate py314_green_ratio
```

## Example usage

```powershell
python find_unmatched_merged_files.py
python compute_city23_population_weighted_shape.py
python classify_city23_accessibility_shapes.py
python classify_city23_boundary_spatial_partitions.py
```

## Notes

- The scripts now resolve paths relative to the repository root, so the project can be moved without editing absolute paths.
- The notebook still contains Colab-specific cells and Drive paths from exploratory work; update those cells before running it outside the original environment.
- No open-source license file has been added in this snapshot.
