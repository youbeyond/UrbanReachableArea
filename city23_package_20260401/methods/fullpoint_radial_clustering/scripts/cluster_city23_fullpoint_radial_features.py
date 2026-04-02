from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"

CITY_ID = 23
MAX_COST = 900.0
RNG_SEED = 23
N_RADIAL_BINS = 72
SPATIAL_FEATURE_WEIGHT = 1.35
CLUSTER_CANDIDATES = (2, 3, 4, 5)
MIN_CLUSTER_SHARE = 0.04
SILHOUETTE_SUBSAMPLE = 20000
MAJORITY_SMOOTH_ITERS = 2
MAJORITY_WINDOW = 1
MINORITY_NEIGHBOR_FRACTION = 0.56

FEATURES_NPZ = ROOT / "city_23_fullpoint_radial_features.npz"
CLUSTER_STAGE_JSON = ROOT / "city_23_fullpoint_radial_cluster_stage.json"
PARTITION_TIF = ROOT / "city_23_fullpoint_radial_partitions.tif"


def choose_best_k(features_scaled: np.ndarray, rng: np.random.Generator) -> tuple[int, list[dict[str, float | int]]]:
    n = features_scaled.shape[0]
    subset_n = min(SILHOUETTE_SUBSAMPLE, n)
    subset_idx = rng.choice(n, size=subset_n, replace=False)
    subset = features_scaled[subset_idx]

    candidates: list[dict[str, float | int]] = []
    best_k = CLUSTER_CANDIDATES[0]
    best_score = -np.inf

    for k in CLUSTER_CANDIDATES:
        with threadpool_limits(limits=1):
            model = MiniBatchKMeans(
                n_clusters=k,
                random_state=RNG_SEED,
                batch_size=8192,
                n_init=20,
                reassignment_ratio=0.01,
            )
            labels = model.fit_predict(subset)

        counts = np.bincount(labels, minlength=k)
        min_share = float(counts.min() / subset_n)
        score = float(silhouette_score(subset, labels)) if k > 1 else float("nan")
        candidates.append({"k": k, "silhouette": score, "min_cluster_share": min_share})

        if min_share >= MIN_CLUSTER_SHARE and score > best_score:
            best_score = score
            best_k = k

    return best_k, candidates


def majority_smooth_labels(
    label_raster: np.ndarray,
    valid_mask: np.ndarray,
    n_clusters: int,
    iterations: int,
    window_radius: int,
    min_fraction: float,
) -> np.ndarray:
    rows, cols = np.where(valid_mask)
    current = label_raster.copy()

    for _ in range(iterations):
        updated = current.copy()
        for r, c in zip(rows, cols):
            r0 = max(0, r - window_radius)
            r1 = min(current.shape[0], r + window_radius + 1)
            c0 = max(0, c - window_radius)
            c1 = min(current.shape[1], c + window_radius + 1)

            local_valid = valid_mask[r0:r1, c0:c1]
            local_labels = current[r0:r1, c0:c1][local_valid]
            local_labels = local_labels[local_labels >= 0]
            if local_labels.size == 0:
                continue

            counts = np.bincount(local_labels, minlength=n_clusters)
            best_label = int(np.argmax(counts))
            best_count = int(counts[best_label])

            if best_label != int(current[r, c]) and best_count / local_labels.size >= min_fraction:
                updated[r, c] = best_label
        current = updated

    return current


def extents_from_mask(mask: np.ndarray, transform) -> tuple[float, float, float, float]:
    rows, cols = np.where(mask)
    rmin = int(rows.min())
    rmax = int(rows.max())
    cmin = int(cols.min())
    cmax = int(cols.max())
    left = transform.c + cmin * transform.a
    right = transform.c + (cmax + 1) * transform.a
    top = transform.f + rmin * transform.e
    bottom = transform.f + (rmax + 1) * transform.e
    return left, right, bottom, top


def main() -> None:
    if not FEATURES_NPZ.exists():
        raise RuntimeError(f"Feature checkpoint not found: {FEATURES_NPZ}")

    rng = np.random.default_rng(RNG_SEED)

    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_shape = src.shape
        raster_profile = src.profile.copy()

    boundary = gpd.read_file(BOUNDARY_PATH)
    boundary_city = boundary[boundary["ORIG_FID"] == CITY_ID].copy()
    if boundary_city.empty:
        raise RuntimeError(f"Boundary for ORIG_FID={CITY_ID} not found.")
    if boundary_city.crs != raster_crs:
        boundary_city = boundary_city.to_crs(raster_crs)
    city_geom = boundary_city.iloc[0].geometry

    city_mask = rasterize(
        [(city_geom, 1)],
        out_shape=raster_shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    ).astype(bool)

    valid_mask = city_mask & np.isfinite(resistance)
    origin_rows, origin_cols = np.where(valid_mask)
    n_points = origin_rows.size
    if n_points == 0:
        raise RuntimeError("No valid resistance cells inside the city boundary.")

    data = np.load(FEATURES_NPZ)
    saved_points = int(data["n_points"])
    if saved_points != n_points:
        raise RuntimeError(
            f"Feature checkpoint size mismatch: saved {saved_points}, current boundary mask {n_points}."
        )

    area_m2 = data["area_m2"].astype(np.float32)
    eq_radius_m = data["eq_radius_m"].astype(np.float32)
    radial_var = data["radial_var"].astype(np.float32)
    axis_ratio = data["axis_ratio"].astype(np.float32)
    orient_cos2 = data["orient_cos2"].astype(np.float32)
    orient_sin2 = data["orient_sin2"].astype(np.float32)
    centroid_x_norm = data["centroid_x_norm"].astype(np.float32)
    centroid_y_norm = data["centroid_y_norm"].astype(np.float32)
    sector_var = data["sector_var"].astype(np.float32)
    reach_cells = data["reach_cells"].astype(np.int32)

    origin_x = transform.c + (origin_cols + 0.5) * transform.a
    origin_y = transform.f + (origin_rows + 0.5) * transform.e
    x_norm = (origin_x - origin_x.min()) / max(origin_x.max() - origin_x.min(), 1e-9)
    y_norm = (origin_y - origin_y.min()) / max(origin_y.max() - origin_y.min(), 1e-9)

    feature_matrix = np.column_stack(
        [
            np.log(np.maximum(area_m2, 1.0)),
            np.log1p(np.maximum(radial_var, 0.0)),
            axis_ratio,
            orient_cos2,
            orient_sin2,
            centroid_x_norm,
            centroid_y_norm,
            sector_var,
            x_norm * SPATIAL_FEATURE_WEIGHT,
            y_norm * SPATIAL_FEATURE_WEIGHT,
        ]
    ).astype(np.float32)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(feature_matrix)

    best_k, candidates = choose_best_k(features_scaled, rng)

    with threadpool_limits(limits=1):
        cluster_model = MiniBatchKMeans(
            n_clusters=best_k,
            random_state=RNG_SEED,
            batch_size=8192,
            n_init=20,
            reassignment_ratio=0.01,
        )
        initial_labels = cluster_model.fit_predict(features_scaled)

    label_raster = np.full(raster_shape, -1, dtype=np.int16)
    label_raster[origin_rows, origin_cols] = initial_labels.astype(np.int16)
    smoothed_raster = majority_smooth_labels(
        label_raster,
        valid_mask,
        best_k,
        MAJORITY_SMOOTH_ITERS,
        MAJORITY_WINDOW,
        MINORITY_NEIGHBOR_FRACTION,
    )
    final_labels = smoothed_raster[origin_rows, origin_cols].astype(np.int16)

    counts = np.bincount(final_labels, minlength=best_k)
    order = np.argsort(counts)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    remapped_labels = np.array([remap[int(v)] for v in final_labels], dtype=np.int16)
    remapped_raster = np.full(raster_shape, -1, dtype=np.int16)
    remapped_raster[origin_rows, origin_cols] = remapped_labels

    profile = raster_profile.copy()
    profile.update(dtype="int16", count=1, nodata=-1, compress="lzw")
    with rasterio.open(PARTITION_TIF, "w", **profile) as dst:
        dst.write(remapped_raster, 1)

    remapped_n = len(order)
    remapped_counts = np.bincount(remapped_labels, minlength=remapped_n)

    cluster_results = []
    for cluster_id in range(remapped_n):
        member_idx = np.where(remapped_labels == cluster_id)[0]
        cluster_features = features_scaled[member_idx]
        centroid = cluster_features.mean(axis=0)
        dist = np.sum((cluster_features - centroid) ** 2, axis=1)
        medoid_local = int(np.argmin(dist))
        medoid_idx = int(member_idx[medoid_local])
        medoid_row = int(origin_rows[medoid_idx])
        medoid_col = int(origin_cols[medoid_idx])
        medoid_x = float(origin_x[medoid_idx])
        medoid_y = float(origin_y[medoid_idx])

        cluster_mask = remapped_labels == cluster_id
        mean_radial_var = float(np.mean(radial_var[cluster_mask]))
        mean_radial_std_km = math.sqrt(max(mean_radial_var, 0.0)) / 1000.0
        mean_eq_radius_km = float(np.mean(eq_radius_m[cluster_mask]) / 1000.0)
        mean_axis_ratio = float(np.mean(axis_ratio[cluster_mask]))
        mean_sector_var = float(np.mean(sector_var[cluster_mask]))
        mean_reach_cells = float(np.mean(reach_cells[cluster_mask]))

        cluster_cell_mask = remapped_raster == cluster_id
        left, right, bottom, top = extents_from_mask(cluster_cell_mask, transform)
        width_m = right - left
        height_m = top - bottom

        orientation_deg = math.degrees(
            0.5
            * math.atan2(
                float(np.mean(orient_sin2[cluster_mask])),
                float(np.mean(orient_cos2[cluster_mask])),
            )
        )

        cluster_results.append(
            {
                "cluster_id": cluster_id,
                "cell_count": int(remapped_counts[cluster_id]),
                "cell_share": float(remapped_counts[cluster_id] / n_points),
                "mean_equivalent_radius_km": mean_eq_radius_km,
                "mean_radial_variance_m2": mean_radial_var,
                "mean_radial_std_km": mean_radial_std_km,
                "mean_axis_ratio": mean_axis_ratio,
                "mean_sector_var": mean_sector_var,
                "mean_reach_cells": mean_reach_cells,
                "mean_orientation_deg": orientation_deg,
                "bbox_width_km": width_m / 1000.0,
                "bbox_height_km": height_m / 1000.0,
                "medoid_idx": medoid_idx,
                "medoid_row": medoid_row,
                "medoid_col": medoid_col,
                "medoid_x": medoid_x,
                "medoid_y": medoid_y,
                "medoid_area_km2": float(area_m2[medoid_idx] / 1e6),
                "medoid_eq_radius_km": float(eq_radius_m[medoid_idx] / 1000.0),
                "medoid_radial_variance_m2": float(radial_var[medoid_idx]),
                "medoid_radial_std_km": math.sqrt(max(float(radial_var[medoid_idx]), 0.0)) / 1000.0,
                "medoid_axis_ratio": float(axis_ratio[medoid_idx]),
            }
        )

    summary = {
        "city_id": CITY_ID,
        "assumption": "15 min was represented as 900 cost units, following the notebook's 10 min = 600 setting.",
        "feature_definition": {
            "replaced_compactness_with": "Radial uniformity variance(r(theta))",
            "radial_bins": N_RADIAL_BINS,
            "note": "r(theta) was approximated from the farthest reachable cell in each angular bin around the origin.",
        },
        "full_point_processing": {
            "valid_origin_count_inside_boundary": int(n_points),
            "max_cost": MAX_COST,
            "features_loaded_from": str(FEATURES_NPZ),
        },
        "clustering": {
            "method": "MiniBatchKMeans on streaming-extracted shape features plus origin coordinates, followed by raster majority smoothing",
            "spatial_feature_weight": SPATIAL_FEATURE_WEIGHT,
            "candidate_k_results": candidates,
            "selected_k": int(remapped_n),
            "majority_smoothing_iterations": MAJORITY_SMOOTH_ITERS,
            "majority_window_radius": MAJORITY_WINDOW,
            "minority_neighbor_fraction": MINORITY_NEIGHBOR_FRACTION,
        },
        "outputs": {
            "cluster_stage_json": str(CLUSTER_STAGE_JSON),
            "partition_tif": str(PARTITION_TIF),
        },
        "clusters": cluster_results,
    }

    CLUSTER_STAGE_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved cluster summary: {CLUSTER_STAGE_JSON}")
    print(f"Saved labels:          {PARTITION_TIF}")


if __name__ == "__main__":
    main()
