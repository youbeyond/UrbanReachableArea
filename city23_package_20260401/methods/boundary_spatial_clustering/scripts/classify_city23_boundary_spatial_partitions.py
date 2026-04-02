from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.preprocessing import StandardScaler

from compute_city23_population_weighted_shape import (
    MAX_COST,
    POPULATION_PATH,
    RESISTANCE_PATH,
    RNG_SEED,
    dijkstra_window_heap,
    raster_perimeter_edges,
)


ROOT = Path(__file__).resolve().parent
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"

OUTPUT_JSON = ROOT / "city_23_boundary_spatial_clusters.json"
OUTPUT_PNG = ROOT / "city_23_boundary_spatial_clusters_map.png"
OUTPUT_CSV = ROOT / "city_23_boundary_spatial_cluster_samples.csv"
OUTPUT_TIF = ROOT / "city_23_boundary_spatial_cluster_partitions.tif"

CITY_ID = 23
GRID_SIZE = 12
N_SAMPLES = 6000
MIN_SAMPLES_PER_STRATUM = 18
SPATIAL_FEATURE_WEIGHT = 1.75
SPATIAL_CONNECTIVITY_NEIGHBORS = 20
PREDICT_NEIGHBORS = 25
K_CANDIDATES = (2, 3, 4, 5)
SECTOR_LABELS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
CLUSTER_COLORS = ["#d73027", "#4575b4", "#1a9850", "#984ea3", "#ff7f00"]


def cell_center_xy(transform, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (rows + 0.5) * transform.e
    return x.astype(np.float64), y.astype(np.float64)


def build_coordinate_grids(kernel_size: int, pixel_size: float) -> tuple[np.ndarray, ...]:
    center = kernel_size // 2
    yy, xx = np.indices((kernel_size, kernel_size))
    x = (xx - center) * pixel_size
    y = (yy - center) * pixel_size
    theta = (np.arctan2(y, x) + 2 * math.pi) % (2 * math.pi)
    sectors = np.floor(((theta + math.pi / 8) % (2 * math.pi)) / (math.pi / 4)).astype(np.int16)
    return x, y, sectors


def weighted_shape_summary(
    weights: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sectors: np.ndarray,
    pixel_area_m2: float,
) -> dict[str, float | list[float]]:
    total = float(weights.sum())
    if total <= 0:
        return {
            "area_m2": 0.0,
            "equivalent_radius_m": 0.0,
            "axis_ratio": 1.0,
            "orientation_deg": 0.0,
            "orientation_cos2": 1.0,
            "orientation_sin2": 0.0,
            "centroid_x_m": 0.0,
            "centroid_y_m": 0.0,
            "centroid_offset_norm": 0.0,
            "sector_shares": [0.0] * 8,
        }

    area_m2 = total * pixel_area_m2
    equivalent_radius_m = math.sqrt(area_m2 / math.pi)

    centroid_x = float((weights * x).sum() / total)
    centroid_y = float((weights * y).sum() / total)
    x0 = x - centroid_x
    y0 = y - centroid_y
    cov_xx = float((weights * x0 * x0).sum() / total)
    cov_xy = float((weights * x0 * y0).sum() / total)
    cov_yy = float((weights * y0 * y0).sum() / total)
    cov = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    major = math.sqrt(max(float(vals[0]), 0.0))
    minor = math.sqrt(max(float(vals[1]), 0.0))
    axis_ratio = major / minor if minor > 0 else 1.0
    orientation_rad = math.atan2(vecs[1, 0], vecs[0, 0])
    orientation_deg = math.degrees(orientation_rad)

    flat_sectors = sectors.ravel()
    flat_weights = weights.ravel()
    sector_sums = np.bincount(flat_sectors, weights=flat_weights, minlength=8)
    sector_shares = (sector_sums / total).tolist()

    return {
        "area_m2": area_m2,
        "equivalent_radius_m": equivalent_radius_m,
        "axis_ratio": axis_ratio,
        "orientation_deg": orientation_deg,
        "orientation_cos2": math.cos(2.0 * orientation_rad),
        "orientation_sin2": math.sin(2.0 * orientation_rad),
        "centroid_x_m": centroid_x,
        "centroid_y_m": centroid_y,
        "centroid_offset_norm": math.hypot(centroid_x, centroid_y) / max(equivalent_radius_m, 1e-9),
        "sector_shares": sector_shares,
    }


def classify_cluster_name(
    axis_ratio: float,
    centroid_offset_norm: float,
    compactness: float,
    sector_shares: list[float],
) -> str:
    top_idx = int(np.argmax(sector_shares))
    top_share = sector_shares[top_idx]
    ew = sector_shares[0] + sector_shares[4]
    nesw = sector_shares[1] + sector_shares[5]
    ns = sector_shares[2] + sector_shares[6]
    nwse = sector_shares[3] + sector_shares[7]
    pair_scores = {
        "east_west_corridor": ew,
        "northeast_southwest_corridor": nesw,
        "north_south_corridor": ns,
        "northwest_southeast_corridor": nwse,
    }
    pair_name, pair_score = max(pair_scores.items(), key=lambda item: item[1])

    if axis_ratio < 1.10 and centroid_offset_norm < 0.10 and top_share < 0.18:
        return "balanced_round"
    if axis_ratio > 1.18 and pair_score > 0.32:
        return pair_name
    if compactness < 0.22:
        return f"{SECTOR_LABELS[top_idx].lower()}_biased_irregular"
    return f"{SECTOR_LABELS[top_idx].lower()}_biased"


def apportion_quotas(pop_sums: np.ndarray, total: int, base_per_stratum: int) -> np.ndarray:
    n = len(pop_sums)
    if n == 0:
        return np.array([], dtype=np.int32)

    base = min(base_per_stratum, total // n) if n > 0 else 0
    quotas = np.full(n, base, dtype=np.int32)
    remaining = total - int(quotas.sum())
    if remaining <= 0:
        quotas[: total - quotas.sum()] += 1
        return quotas

    exact = pop_sums / pop_sums.sum() * remaining
    floor = np.floor(exact).astype(np.int32)
    quotas += floor
    leftover = total - int(quotas.sum())
    if leftover > 0:
        order = np.argsort(exact - floor)[::-1]
        quotas[order[:leftover]] += 1
    return quotas


def stratified_population_sampling(
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    n_samples: int,
    grid_size: int,
    min_samples_per_stratum: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_bins = np.linspace(rows.min(), rows.max() + 1, grid_size + 1, dtype=int)
    c_bins = np.linspace(cols.min(), cols.max() + 1, grid_size + 1, dtype=int)

    strata_indices: list[np.ndarray] = []
    strata_pop_sums: list[float] = []
    stratum_ids: list[int] = []
    for i in range(grid_size):
        rsel = (rows >= r_bins[i]) & (rows < r_bins[i + 1])
        for j in range(grid_size):
            sel = rsel & (cols >= c_bins[j]) & (cols < c_bins[j + 1])
            idx = np.where(sel)[0]
            if idx.size == 0:
                continue
            strata_indices.append(idx)
            strata_pop_sums.append(float(weights[idx].sum()))
            stratum_ids.append(i * grid_size + j)

    pop_sums = np.array(strata_pop_sums, dtype=np.float64)
    quotas = apportion_quotas(pop_sums, n_samples, min_samples_per_stratum)

    sample_indices = []
    sample_design_weights = []
    sample_strata = []
    for stratum_idx, idx, quota, pop_sum in zip(stratum_ids, strata_indices, quotas, pop_sums):
        if quota <= 0:
            continue
        probs = weights[idx] / weights[idx].sum()
        chosen_local = rng.choice(idx, size=int(quota), replace=True, p=probs)
        design_weight = pop_sum / float(quota)
        sample_indices.append(chosen_local)
        sample_design_weights.append(np.full(int(quota), design_weight, dtype=np.float64))
        sample_strata.append(np.full(int(quota), stratum_idx, dtype=np.int32))

    return (
        np.concatenate(sample_indices),
        np.concatenate(sample_design_weights),
        np.concatenate(sample_strata),
    )


def extract_contour_segments(prob_map: np.ndarray, level: float, extent: list[float]) -> list[np.ndarray]:
    fig, ax = plt.subplots()
    cs = ax.contour(prob_map, levels=[level], origin="lower", extent=extent)
    segments = [seg.copy() for seg in cs.allsegs[0] if len(seg) >= 3]
    plt.close(fig)
    return segments


def contour_bbox(segments: list[np.ndarray]) -> tuple[float, float]:
    if not segments:
        return 0.0, 0.0
    arr = np.vstack(segments)
    return float(np.ptp(arr[:, 0])), float(np.ptp(arr[:, 1]))


def plot_scaled_segments(ax, segments: list[np.ndarray], center_x: float, center_y: float, scale: float, **kwargs) -> None:
    for seg in segments:
        xs = center_x + seg[:, 0] * scale
        ys = center_y + seg[:, 1] * scale
        ax.plot(xs, ys, **kwargs)


def main() -> None:
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_shape = src.shape
        raster_bounds = src.bounds
        raster_profile = src.profile.copy()

    with rasterio.open(POPULATION_PATH) as src:
        population = src.read(1).astype(np.float32)

    boundary = gpd.read_file(BOUNDARY_PATH)
    boundary_city = boundary[boundary["ORIG_FID"] == CITY_ID].copy()
    if boundary_city.empty:
        raise RuntimeError(f"Boundary for ORIG_FID={CITY_ID} not found.")
    if boundary_city.crs != raster_crs:
        boundary_city = boundary_city.to_crs(raster_crs)
    boundary_geom = boundary_city.iloc[0].geometry

    city_mask = rasterize(
        [(boundary_geom, 1)],
        out_shape=raster_shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    ).astype(bool)

    valid_origin_mask = city_mask & np.isfinite(resistance) & np.isfinite(population) & (population > 0)
    origin_rows, origin_cols = np.where(valid_origin_mask)
    if origin_rows.size == 0:
        raise RuntimeError("No valid origin cells inside the city boundary.")
    origin_pop = population[valid_origin_mask].astype(np.float64)
    origin_x, origin_y = cell_center_xy(transform, origin_rows, origin_cols)

    pixel_size = abs(transform.a)
    pixel_area_m2 = abs(transform.a * transform.e)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1
    rel_x, rel_y, rel_sectors = build_coordinate_grids(kernel_size, pixel_size)

    rng = np.random.default_rng(RNG_SEED)
    sample_origin_idx, sample_design_weights, sample_strata = stratified_population_sampling(
        origin_rows,
        origin_cols,
        origin_pop,
        N_SAMPLES,
        GRID_SIZE,
        MIN_SAMPLES_PER_STRATUM,
        rng,
    )

    sample_rows = origin_rows[sample_origin_idx]
    sample_cols = origin_cols[sample_origin_idx]
    sample_pop = origin_pop[sample_origin_idx]
    sample_x = origin_x[sample_origin_idx]
    sample_y = origin_y[sample_origin_idx]

    mask_stack = np.zeros((N_SAMPLES, kernel_size, kernel_size), dtype=np.uint8)
    area_m2 = np.zeros(N_SAMPLES, dtype=np.float64)
    perimeter_m = np.zeros(N_SAMPLES, dtype=np.float64)
    compactness_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    axis_ratio_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    orientation_deg_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    orientation_cos2_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    orientation_sin2_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    centroid_x_norm_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    centroid_y_norm_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    sector_shares_arr = np.zeros((N_SAMPLES, 8), dtype=np.float64)

    for i in range(N_SAMPLES):
        r = int(sample_rows[i])
        c = int(sample_cols[i])
        r0 = max(0, r - radius_cells)
        r1 = min(resistance.shape[0], r + radius_cells + 1)
        c0 = max(0, c - radius_cells)
        c1 = min(resistance.shape[1], c + radius_cells + 1)

        local_res = resistance[r0:r1, c0:c1]
        reachable = dijkstra_window_heap(local_res, r - r0, c - c0, MAX_COST)

        rr, cc = np.where(reachable == 1)
        rr_global = rr + r0 - r + radius_cells
        cc_global = cc + c0 - c + radius_cells
        mask_stack[i, rr_global, cc_global] = 1

        summary = weighted_shape_summary(mask_stack[i].astype(np.float64), rel_x, rel_y, rel_sectors, pixel_area_m2)
        perimeter = raster_perimeter_edges(mask_stack[i]) * pixel_size
        compactness = (4.0 * math.pi * summary["area_m2"]) / (perimeter * perimeter) if perimeter > 0 else 0.0

        area_m2[i] = float(summary["area_m2"])
        perimeter_m[i] = perimeter
        compactness_arr[i] = compactness
        axis_ratio_arr[i] = float(summary["axis_ratio"])
        orientation_deg_arr[i] = float(summary["orientation_deg"])
        orientation_cos2_arr[i] = float(summary["orientation_cos2"])
        orientation_sin2_arr[i] = float(summary["orientation_sin2"])
        eq_radius = max(float(summary["equivalent_radius_m"]), 1e-9)
        centroid_x_norm_arr[i] = float(summary["centroid_x_m"]) / eq_radius
        centroid_y_norm_arr[i] = float(summary["centroid_y_m"]) / eq_radius
        sector_shares_arr[i] = np.array(summary["sector_shares"], dtype=np.float64)

    sample_x_norm = (sample_x - sample_x.min()) / max(sample_x.max() - sample_x.min(), 1e-9)
    sample_y_norm = (sample_y - sample_y.min()) / max(sample_y.max() - sample_y.min(), 1e-9)

    feature_matrix = np.column_stack(
        [
            np.log(area_m2),
            compactness_arr,
            axis_ratio_arr,
            orientation_cos2_arr,
            orientation_sin2_arr,
            centroid_x_norm_arr,
            centroid_y_norm_arr,
            sector_shares_arr,
            sample_x_norm * SPATIAL_FEATURE_WEIGHT,
            sample_y_norm * SPATIAL_FEATURE_WEIGHT,
        ]
    )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_matrix)
    spatial_xy = np.column_stack([sample_x, sample_y])
    connectivity = kneighbors_graph(
        spatial_xy,
        n_neighbors=SPATIAL_CONNECTIVITY_NEIGHBORS,
        mode="connectivity",
        include_self=False,
    )

    candidate_scores: list[dict[str, float | int]] = []
    best = None
    best_labels = None
    for k in K_CANDIDATES:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=connectivity)
        labels = model.fit_predict(scaled_features)
        counts = np.bincount(labels, minlength=k)
        min_share = float(counts.min() / N_SAMPLES)
        if min_share < 0.06:
            continue
        score = float(
            silhouette_score(
                scaled_features,
                labels,
                sample_size=min(2000, N_SAMPLES),
                random_state=RNG_SEED,
            )
        )
        candidate_scores.append({"k": k, "silhouette": score, "min_cluster_share": min_share})
        if best is None or score > best["silhouette"]:
            best = {"k": k, "silhouette": score, "min_cluster_share": min_share}
            best_labels = labels

    if best_labels is None:
        fallback_k = 3
        model = AgglomerativeClustering(n_clusters=fallback_k, linkage="ward", connectivity=connectivity)
        best_labels = model.fit_predict(scaled_features)
        best = {"k": fallback_k, "silhouette": float("nan"), "min_cluster_share": float(np.bincount(best_labels).min() / N_SAMPLES)}

    counts = np.bincount(best_labels)
    order = np.argsort(counts)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in best_labels], dtype=np.int32)
    n_clusters = len(order)

    knn = KNeighborsClassifier(n_neighbors=PREDICT_NEIGHBORS, weights="distance")
    knn.fit(spatial_xy, labels)
    full_xy = np.column_stack([origin_x, origin_y])
    full_labels = knn.predict(full_xy)

    partition_raster = np.full(raster_shape, -1, dtype=np.int16)
    partition_raster[origin_rows, origin_cols] = full_labels.astype(np.int16)

    profile = raster_profile
    profile.update(dtype="int16", count=1, nodata=-1, compress="lzw")
    with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
        dst.write(partition_raster, 1)

    sample_weight_total = float(sample_design_weights.sum())
    cluster_results = []
    for cluster_id in range(n_clusters):
        sample_member_idx = np.where(labels == cluster_id)[0]
        full_member_idx = np.where(full_labels == cluster_id)[0]

        sample_member_weights = sample_design_weights[sample_member_idx]
        cluster_masks = mask_stack[sample_member_idx].astype(np.float64)
        weighted_prob_map = np.tensordot(sample_member_weights, cluster_masks, axes=(0, 0)) / sample_member_weights.sum()

        cluster_mean_area_m2 = float(np.average(area_m2[sample_member_idx], weights=sample_member_weights))
        cluster_mean_perimeter_m = float(np.average(perimeter_m[sample_member_idx], weights=sample_member_weights))
        cluster_mean_compactness = float(np.average(compactness_arr[sample_member_idx], weights=sample_member_weights))
        compactness_from_mean = (4.0 * math.pi * cluster_mean_area_m2) / (cluster_mean_perimeter_m * cluster_mean_perimeter_m)

        prob_summary = weighted_shape_summary(weighted_prob_map, rel_x, rel_y, rel_sectors, pixel_area_m2)
        cluster_name = classify_cluster_name(
            axis_ratio=float(prob_summary["axis_ratio"]),
            centroid_offset_norm=float(prob_summary["centroid_offset_norm"]),
            compactness=cluster_mean_compactness,
            sector_shares=[float(v) for v in prob_summary["sector_shares"]],
        )

        full_pop_sum = float(origin_pop[full_member_idx].sum())
        full_x_cluster = origin_x[full_member_idx]
        full_y_cluster = origin_y[full_member_idx]
        full_w_cluster = origin_pop[full_member_idx]
        centroid_x = float(np.average(full_x_cluster, weights=full_w_cluster))
        centroid_y = float(np.average(full_y_cluster, weights=full_w_cluster))

        region_width = float(full_x_cluster.max() - full_x_cluster.min()) if full_member_idx.size else 0.0
        region_height = float(full_y_cluster.max() - full_y_cluster.min()) if full_member_idx.size else 0.0

        cluster_results.append(
            {
                "cluster_id": cluster_id,
                "name": cluster_name,
                "sample_count": int(sample_member_idx.size),
                "sample_design_weight_share": float(sample_member_weights.sum() / sample_weight_total),
                "full_origin_cell_count": int(full_member_idx.size),
                "full_population_share": float(full_pop_sum / origin_pop.sum()),
                "full_population_sum": full_pop_sum,
                "partition_centroid_x": centroid_x,
                "partition_centroid_y": centroid_y,
                "partition_region_width_m": region_width,
                "partition_region_height_m": region_height,
                "mean_area_km2": cluster_mean_area_m2 / 1e6,
                "mean_perimeter_km": cluster_mean_perimeter_m / 1000.0,
                "mean_compactness": cluster_mean_compactness,
                "compactness_from_mean_A_P": compactness_from_mean,
                "equivalent_radius_km": math.sqrt(cluster_mean_area_m2 / math.pi) / 1000.0,
                "axis_ratio": float(prob_summary["axis_ratio"]),
                "orientation_deg": float(prob_summary["orientation_deg"]),
                "centroid_offset_norm": float(prob_summary["centroid_offset_norm"]),
                "sector_shares": [float(v) for v in prob_summary["sector_shares"]],
                "prob_map": weighted_prob_map,
            }
        )

    result = {
        "city_id": CITY_ID,
        "assumption": "15 min was represented as 900 cost units, following the notebook's 10 min = 600 setting.",
        "sampling": {
            "method": "boundary-constrained, spatially stratified, population-weighted sampling with replacement",
            "samples": N_SAMPLES,
            "grid_size": GRID_SIZE,
            "min_samples_per_stratum": MIN_SAMPLES_PER_STRATUM,
            "rng_seed": RNG_SEED,
            "valid_origin_count_inside_boundary": int(origin_rows.size),
        },
        "clustering": {
            "method": "Agglomerative clustering on morphology plus normalized origin coordinates, with spatial kNN connectivity",
            "spatial_feature_weight": SPATIAL_FEATURE_WEIGHT,
            "spatial_connectivity_neighbors": SPATIAL_CONNECTIVITY_NEIGHBORS,
            "candidates": candidate_scores,
            "selected_k": int(best["k"]),
            "selected_silhouette": None if math.isnan(float(best["silhouette"])) else float(best["silhouette"]),
        },
        "outputs": {
            "json": str(OUTPUT_JSON),
            "csv": str(OUTPUT_CSV),
            "png": str(OUTPUT_PNG),
            "partition_tif": str(OUTPUT_TIF),
        },
        "clusters": [
            {
                key: value
                for key, value in cluster.items()
                if key != "prob_map"
            }
            for cluster in cluster_results
        ],
    }
    OUTPUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_index",
                "origin_row",
                "origin_col",
                "origin_x",
                "origin_y",
                "population_value",
                "stratum_id",
                "design_weight",
                "cluster_id",
                "area_km2",
                "perimeter_km",
                "compactness",
                "axis_ratio",
                "orientation_deg",
            ]
        )
        for i in range(N_SAMPLES):
            writer.writerow(
                [
                    i,
                    int(sample_rows[i]),
                    int(sample_cols[i]),
                    float(sample_x[i]),
                    float(sample_y[i]),
                    float(sample_pop[i]),
                    int(sample_strata[i]),
                    float(sample_design_weights[i]),
                    int(labels[i]),
                    area_m2[i] / 1e6,
                    perimeter_m[i] / 1000.0,
                    compactness_arr[i],
                    axis_ratio_arr[i],
                    orientation_deg_arr[i],
                ]
            )

    city_boundary_outline = gpd.GeoSeries([boundary_geom], crs=raster_crs)
    masked_partition = np.ma.masked_where(partition_raster < 0, partition_raster)
    cmap = ListedColormap(CLUSTER_COLORS[:n_clusters])

    fig, ax = plt.subplots(figsize=(11, 10), dpi=220)
    ax.imshow(
        masked_partition,
        origin="upper",
        cmap=cmap,
        extent=[raster_bounds.left, raster_bounds.right, raster_bounds.bottom, raster_bounds.top],
        interpolation="nearest",
        alpha=0.68,
    )
    city_boundary_outline.boundary.plot(ax=ax, color="black", linewidth=1.2)

    for cluster in cluster_results:
        cluster_id = int(cluster["cluster_id"])
        color = CLUSTER_COLORS[cluster_id]
        prob_map = cluster["prob_map"]
        prob_max = float(prob_map.max())
        primary_level = 0.5 if prob_max >= 0.5 else max(0.35, prob_max * 0.75)
        secondary_level = 0.25 if prob_max >= 0.25 else None

        extent_km = [
            -radius_cells * pixel_size / 1000.0,
            radius_cells * pixel_size / 1000.0,
            -radius_cells * pixel_size / 1000.0,
            radius_cells * pixel_size / 1000.0,
        ]
        primary_segments = extract_contour_segments(prob_map, primary_level, extent_km)
        secondary_segments = extract_contour_segments(prob_map, secondary_level, extent_km) if secondary_level else []

        shape_w_km, shape_h_km = contour_bbox(primary_segments if primary_segments else secondary_segments)
        region_w_km = cluster["partition_region_width_m"] / 1000.0
        region_h_km = cluster["partition_region_height_m"] / 1000.0
        if shape_w_km <= 0 or shape_h_km <= 0:
            scale = 1.0
        else:
            scale = 0.35 * min(region_w_km / shape_w_km, region_h_km / shape_h_km)
            scale = float(np.clip(scale, 1.8, 5.5))

        center_x = float(cluster["partition_centroid_x"])
        center_y = float(cluster["partition_centroid_y"])
        if secondary_segments:
            plot_scaled_segments(
                ax,
                secondary_segments,
                center_x,
                center_y,
                scale * 1000.0,
                color=color,
                linewidth=1.0,
                linestyle="--",
                alpha=0.95,
            )
        if primary_segments:
            plot_scaled_segments(
                ax,
                primary_segments,
                center_x,
                center_y,
                scale * 1000.0,
                color="black",
                linewidth=1.6,
                alpha=0.95,
            )
            plot_scaled_segments(
                ax,
                primary_segments,
                center_x,
                center_y,
                scale * 1000.0,
                color=color,
                linewidth=0.9,
                alpha=0.95,
            )

        ax.scatter([center_x], [center_y], s=18, color="white", edgecolor="black", linewidth=0.6, zorder=5)
        ax.text(
            center_x,
            center_y,
            f" {cluster_id + 1}",
            color="black",
            fontsize=9,
            weight="bold",
            va="center",
            ha="left",
            zorder=6,
        )

    x_pad = (raster_bounds.right - raster_bounds.left) * 0.02
    y_pad = (raster_bounds.top - raster_bounds.bottom) * 0.02
    ax.set_xlim(raster_bounds.left - x_pad, raster_bounds.right + x_pad)
    ax.set_ylim(raster_bounds.bottom - y_pad, raster_bounds.top + y_pad)
    ax.set_title(
        "Fuzhou (city_23) boundary-constrained 15-min accessibility regions\n"
        "Clusters use morphology plus origin location; contours are enlarged representative high-probability shapes",
        fontsize=12,
    )
    ax.set_xlabel(f"Easting ({raster_crs})")
    ax.set_ylabel(f"Northing ({raster_crs})")

    handles = []
    labels_text = []
    for cluster in cluster_results:
        cluster_id = int(cluster["cluster_id"])
        handles.append(plt.Line2D([0], [0], color=CLUSTER_COLORS[cluster_id], linewidth=6))
        labels_text.append(
            f"{cluster_id + 1} {cluster['name']}: "
            f"pop={cluster['full_population_share']:.1%}, "
            f"C={cluster['compactness_from_mean_A_P']:.2f}, "
            f"r={cluster['equivalent_radius_km']:.2f} km"
        )
    ax.legend(handles, labels_text, loc="lower left", fontsize=8, frameon=True, title="Spatial-morphology clusters")
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nSaved JSON: {OUTPUT_JSON}")
    print(f"Saved CSV:  {OUTPUT_CSV}")
    print(f"Saved TIFF: {OUTPUT_TIF}")
    print(f"Saved PNG:  {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
