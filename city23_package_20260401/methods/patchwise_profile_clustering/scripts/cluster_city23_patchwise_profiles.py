from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from compute_city23_population_weighted_shape import dijkstra_window_heap


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"
FEATURES_NPZ = ROOT / "city_23_fullpoint_profile_features.npz"

CITY_ID = 23
MAX_COST = 900.0
AREA_WEIGHT = 1.8
COORD_WEIGHT = 0.35
PATCH_BLOCK_SIZE = 20
PATCH_MIN_CELLS = 6
PROFILE_PCA_COMPONENTS = 4
CLUSTER_CANDIDATES = (2, 3, 4, 5)
MIN_CLUSTER_SHARE = 0.08
SILHOUETTE_SUBSAMPLE = 4000
PATCH_SMOOTH_ITERS = 2
PATCH_SMOOTH_THRESHOLD = 0.62
CLUSTER_COLORS = ["#cf3c2c", "#3569b8", "#1d9154", "#8c56c5", "#ef8a23", "#4db7b3"]

OUTPUT_JSON = ROOT / "city_23_patchwise_profile_clusters.json"
OUTPUT_TIF = ROOT / "city_23_patchwise_profile_partitions.tif"
OUTPUT_PNG = ROOT / "city_23_patchwise_profile_clusters_map.png"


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
                random_state=CITY_ID,
                batch_size=2048,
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


def label_components(local_valid: np.ndarray, start_patch_id: int) -> tuple[np.ndarray, int]:
    labels = np.full(local_valid.shape, -1, dtype=np.int32)
    next_id = start_patch_id
    rows, cols = local_valid.shape
    for r in range(rows):
        for c in range(cols):
            if not local_valid[r, c] or labels[r, c] >= 0:
                continue
            q = deque([(r, c)])
            labels[r, c] = next_id
            while q:
                rr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr = rr + dr
                    nc = cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and local_valid[nr, nc] and labels[nr, nc] < 0:
                        labels[nr, nc] = next_id
                        q.append((nr, nc))
            next_id += 1
    return labels, next_id


def build_patches(valid_mask: np.ndarray) -> tuple[np.ndarray, int]:
    rows, cols = valid_mask.shape
    patch_raster = np.full(valid_mask.shape, -1, dtype=np.int32)
    next_patch_id = 0
    for r0 in range(0, rows, PATCH_BLOCK_SIZE):
        for c0 in range(0, cols, PATCH_BLOCK_SIZE):
            r1 = min(rows, r0 + PATCH_BLOCK_SIZE)
            c1 = min(cols, c0 + PATCH_BLOCK_SIZE)
            local_valid = valid_mask[r0:r1, c0:c1]
            if not local_valid.any():
                continue
            local_labels, next_patch_id = label_components(local_valid, next_patch_id)
            patch_raster[r0:r1, c0:c1][local_labels >= 0] = local_labels[local_labels >= 0]

    patch_sizes = np.bincount(patch_raster[patch_raster >= 0])
    small_ids = np.where(patch_sizes < PATCH_MIN_CELLS)[0]
    if small_ids.size > 0:
        small_set = set(int(v) for v in small_ids)
        rows_idx, cols_idx = np.where(np.isin(patch_raster, small_ids))
        for r, c in zip(rows_idx, cols_idx):
            current = int(patch_raster[r, c])
            if current not in small_set:
                continue
            neighbor_counts: dict[int, int] = {}
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr = r + dr
                nc = c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    other = int(patch_raster[nr, nc])
                    if other >= 0 and other != current and other not in small_set:
                        neighbor_counts[other] = neighbor_counts.get(other, 0) + 1
            if neighbor_counts:
                patch_raster[r, c] = max(neighbor_counts, key=neighbor_counts.get)

    unique_ids = np.unique(patch_raster[patch_raster >= 0])
    remap = {int(old): new for new, old in enumerate(unique_ids)}
    rows_idx, cols_idx = np.where(patch_raster >= 0)
    for r, c in zip(rows_idx, cols_idx):
        patch_raster[r, c] = remap[int(patch_raster[r, c])]
    return patch_raster, len(unique_ids)


def build_patch_adjacency(patch_raster: np.ndarray, n_patches: int) -> list[set[int]]:
    neighbors = [set() for _ in range(n_patches)]
    rows, cols = patch_raster.shape
    for r in range(rows):
        for c in range(cols):
            pid = int(patch_raster[r, c])
            if pid < 0:
                continue
            if r + 1 < rows:
                qid = int(patch_raster[r + 1, c])
                if qid >= 0 and qid != pid:
                    neighbors[pid].add(qid)
                    neighbors[qid].add(pid)
            if c + 1 < cols:
                qid = int(patch_raster[r, c + 1])
                if qid >= 0 and qid != pid:
                    neighbors[pid].add(qid)
                    neighbors[qid].add(pid)
    return neighbors


def smooth_patch_labels(labels: np.ndarray, neighbors: list[set[int]]) -> np.ndarray:
    current = labels.copy()
    n_clusters = int(current.max()) + 1
    for _ in range(PATCH_SMOOTH_ITERS):
        updated = current.copy()
        for pid, nb in enumerate(neighbors):
            if not nb:
                continue
            arr = np.array([current[n] for n in nb], dtype=np.int16)
            counts = np.bincount(arr, minlength=n_clusters)
            best = int(np.argmax(counts))
            if best != int(current[pid]) and counts[best] / arr.size >= PATCH_SMOOTH_THRESHOLD:
                updated[pid] = best
        current = updated
    return current


def contour_segments(mask: np.ndarray, pixel_size_m: float) -> list[np.ndarray]:
    half_w = mask.shape[1] * pixel_size_m / 2.0
    half_h = mask.shape[0] * pixel_size_m / 2.0
    extent = [-half_w, half_w, -half_h, half_h]
    fig, ax = plt.subplots()
    cs = ax.contour(mask.astype(float), levels=[0.5], origin="lower", extent=extent)
    segs = [seg.copy() for seg in cs.allsegs[0] if len(seg) >= 3]
    plt.close(fig)
    return segs


def plot_segments_scaled(ax, segments: list[np.ndarray], center_x: float, center_y: float, scale: float, **kwargs) -> None:
    for seg in segments:
        ax.plot(center_x + seg[:, 0] * scale, center_y + seg[:, 1] * scale, **kwargs)


def main() -> None:
    rng = np.random.default_rng(CITY_ID)
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_shape = src.shape
        raster_bounds = src.bounds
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
        raise RuntimeError("No valid origins inside the city boundary.")

    data = np.load(FEATURES_NPZ)
    if int(data["n_points"]) != n_points:
        raise RuntimeError("Profile feature checkpoint does not match current city mask.")

    patch_raster, n_patches = build_patches(valid_mask)
    point_patch_ids = patch_raster[origin_rows, origin_cols]

    area_m2 = data["area_m2"].astype(np.float32)
    eq_radius_m = data["eq_radius_m"].astype(np.float32)
    radial_var = data["radial_var"].astype(np.float32)
    axis_ratio = data["axis_ratio"].astype(np.float32)
    orient_cos2 = data["orient_cos2"].astype(np.float32)
    orient_sin2 = data["orient_sin2"].astype(np.float32)
    centroid_x_norm = data["centroid_x_norm"].astype(np.float32)
    centroid_y_norm = data["centroid_y_norm"].astype(np.float32)
    sector_var = data["sector_var"].astype(np.float32)
    radial_profile_norm = data["radial_profile_norm"].astype(np.float32)
    origin_x = transform.c + (origin_cols + 0.5) * transform.a
    origin_y = transform.f + (origin_rows + 0.5) * transform.e

    patch_size = np.bincount(point_patch_ids, minlength=n_patches).astype(np.int32)
    patch_area = np.bincount(point_patch_ids, weights=np.log(np.maximum(area_m2, 1.0)), minlength=n_patches) / np.maximum(patch_size, 1)
    patch_eq_radius = np.bincount(point_patch_ids, weights=eq_radius_m, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_radial_var = np.bincount(point_patch_ids, weights=radial_var, minlength=n_patches) / np.maximum(patch_size, 1)
    axis_cap = max(float(np.quantile(axis_ratio[np.isfinite(axis_ratio)], 0.98)), 1.0)
    axis_clamped_all = np.maximum(np.minimum(axis_ratio, axis_cap), 1.0)
    axis_soft_all = np.log1p(axis_clamped_all - 1.0)
    patch_axis_soft = np.bincount(point_patch_ids, weights=axis_soft_all, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_orient_cos2 = np.bincount(point_patch_ids, weights=orient_cos2, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_orient_sin2 = np.bincount(point_patch_ids, weights=orient_sin2, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_centroid_x = np.bincount(point_patch_ids, weights=centroid_x_norm, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_centroid_y = np.bincount(point_patch_ids, weights=centroid_y_norm, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_sector_var = np.bincount(point_patch_ids, weights=sector_var, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_x = np.bincount(point_patch_ids, weights=origin_x, minlength=n_patches) / np.maximum(patch_size, 1)
    patch_y = np.bincount(point_patch_ids, weights=origin_y, minlength=n_patches) / np.maximum(patch_size, 1)

    patch_profiles = np.zeros((n_patches, radial_profile_norm.shape[1]), dtype=np.float32)
    for b in range(radial_profile_norm.shape[1]):
        patch_profiles[:, b] = np.bincount(point_patch_ids, weights=radial_profile_norm[:, b], minlength=n_patches) / np.maximum(patch_size, 1)

    profile_pca = PCA(n_components=PROFILE_PCA_COMPONENTS, random_state=CITY_ID)
    profile_components = profile_pca.fit_transform(patch_profiles)
    patch_x_norm = (patch_x - patch_x.min()) / max(patch_x.max() - patch_x.min(), 1e-9)
    patch_y_norm = (patch_y - patch_y.min()) / max(patch_y.max() - patch_y.min(), 1e-9)

    feature_matrix = np.column_stack(
        [
            patch_area * AREA_WEIGHT,
            np.log1p(np.maximum(patch_radial_var, 0.0)),
            patch_axis_soft,
            patch_orient_cos2,
            patch_orient_sin2,
            patch_centroid_x,
            patch_centroid_y,
            patch_sector_var,
            profile_components,
            patch_x_norm * COORD_WEIGHT,
            patch_y_norm * COORD_WEIGHT,
        ]
    ).astype(np.float32)
    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(feature_matrix)
    best_k, candidates = choose_best_k(features_scaled, rng)
    with threadpool_limits(limits=1):
        cluster_model = MiniBatchKMeans(
            n_clusters=best_k,
            random_state=CITY_ID,
            batch_size=2048,
            n_init=20,
            reassignment_ratio=0.01,
        )
        patch_labels = cluster_model.fit_predict(features_scaled)

    neighbors = build_patch_adjacency(patch_raster, n_patches)
    patch_labels = smooth_patch_labels(patch_labels.astype(np.int16), neighbors)
    counts = np.bincount(patch_labels, minlength=best_k)
    order = np.argsort(counts)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    patch_labels = np.array([remap[int(v)] for v in patch_labels], dtype=np.int16)

    out_raster = np.full(raster_shape, -1, dtype=np.int16)
    rows_idx, cols_idx = np.where(patch_raster >= 0)
    for r, c in zip(rows_idx, cols_idx):
        out_raster[r, c] = patch_labels[int(patch_raster[r, c])]

    profile = raster_profile.copy()
    profile.update(dtype="int16", count=1, nodata=-1, compress="lzw")
    with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
        dst.write(out_raster, 1)

    pixel_size_m = abs(transform.a)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1
    padded = np.pad(resistance, radius_cells, mode="constant", constant_values=np.nan)
    city_outline = gpd.GeoSeries([city_geom], crs=raster_crs)
    n_clusters = len(order)
    point_labels = patch_labels[point_patch_ids]
    cluster_results = []
    medoid_shapes = []

    for cluster_id in range(n_clusters):
        member_patch_idx = np.where(patch_labels == cluster_id)[0]
        member_point_idx = np.where(point_labels == cluster_id)[0]
        cluster_point_features = np.column_stack(
            [
                np.log(np.maximum(area_m2[member_point_idx], 1.0)) * AREA_WEIGHT,
                radial_profile_norm[member_point_idx, :],
                np.log1p(np.maximum(radial_var[member_point_idx], 0.0)),
                np.log1p(np.maximum(np.minimum(axis_ratio[member_point_idx], axis_cap), 1.0) - 1.0),
                orient_cos2[member_point_idx],
                orient_sin2[member_point_idx],
                centroid_x_norm[member_point_idx],
                centroid_y_norm[member_point_idx],
                sector_var[member_point_idx],
            ]
        ).astype(np.float32)
        centroid = cluster_point_features.mean(axis=0)
        dist = np.sum((cluster_point_features - centroid) ** 2, axis=1)
        medoid_idx = int(member_point_idx[int(np.argmin(dist))])
        medoid_row = int(origin_rows[medoid_idx])
        medoid_col = int(origin_cols[medoid_idx])
        medoid_x = float(origin_x[medoid_idx])
        medoid_y = float(origin_y[medoid_idx])
        medoid_window = padded[medoid_row : medoid_row + kernel_size, medoid_col : medoid_col + kernel_size]
        medoid_mask = dijkstra_window_heap(medoid_window, radius_cells, radius_cells, MAX_COST)
        medoid_segments = contour_segments(medoid_mask, pixel_size_m)

        cluster_cell_mask = out_raster == cluster_id
        rr, cc = np.where(cluster_cell_mask)
        left = transform.c + int(cc.min()) * transform.a
        right = transform.c + (int(cc.max()) + 1) * transform.a
        top = transform.f + int(rr.min()) * transform.e
        bottom = transform.f + (int(rr.max()) + 1) * transform.e
        width_m = right - left
        height_m = top - bottom

        cluster_results.append(
            {
                "cluster_id": cluster_id,
                "patch_count": int(member_patch_idx.size),
                "cell_count": int(member_point_idx.size),
                "cell_share": float(member_point_idx.size / n_points),
                "mean_equivalent_radius_km": float(np.mean(patch_eq_radius[member_patch_idx]) / 1000.0),
                "mean_radial_std_km": math.sqrt(max(float(np.mean(patch_radial_var[member_patch_idx])), 0.0)) / 1000.0,
                "shape_medoid_row": medoid_row,
                "shape_medoid_col": medoid_col,
                "shape_medoid_x": medoid_x,
                "shape_medoid_y": medoid_y,
                "shape_medoid_eq_radius_km": float(eq_radius_m[medoid_idx] / 1000.0),
                "shape_medoid_radial_std_km": math.sqrt(max(float(radial_var[medoid_idx]), 0.0)) / 1000.0,
                "shape_medoid_axis_ratio": float(axis_ratio[medoid_idx]),
                "bbox_width_km": width_m / 1000.0,
                "bbox_height_km": height_m / 1000.0,
            }
        )
        medoid_shapes.append((cluster_id, medoid_x, medoid_y, medoid_segments, width_m, height_m))

    cmap = ListedColormap(CLUSTER_COLORS[:n_clusters])
    masked = np.ma.masked_where(out_raster < 0, out_raster)
    fig, ax = plt.subplots(figsize=(11, 10), dpi=220)
    ax.imshow(masked, origin="upper", cmap=cmap, extent=[raster_bounds.left, raster_bounds.right, raster_bounds.bottom, raster_bounds.top], interpolation="nearest", alpha=0.70)
    city_outline.boundary.plot(ax=ax, color="black", linewidth=1.2)
    for cluster_id, cx, cy, segments, width_m, height_m in medoid_shapes:
        color = CLUSTER_COLORS[cluster_id]
        if segments:
            seg_arr = np.vstack(segments)
            base_w = float(np.ptp(seg_arr[:, 0]))
            base_h = float(np.ptp(seg_arr[:, 1]))
            if base_w > 0.0 and base_h > 0.0:
                scale = 0.28 * min(width_m / base_w, height_m / base_h)
                scale = float(np.clip(scale, 1.8, 4.8))
            else:
                scale = 2.5
            plot_segments_scaled(ax, segments, cx, cy, scale, color="black", linewidth=1.4, alpha=0.95)
            plot_segments_scaled(ax, segments, cx, cy, scale, color=color, linewidth=0.9, alpha=0.95)
        ax.scatter([cx], [cy], s=18, color="white", edgecolor="black", linewidth=0.7, zorder=5)
        ax.text(cx, cy, f" {cluster_id + 1}", fontsize=9, weight="bold", va="center", ha="left", zorder=6)

    ax.set_xlim(raster_bounds.left - 500, raster_bounds.right + 500)
    ax.set_ylim(raster_bounds.bottom - 500, raster_bounds.top + 500)
    ax.set_title("Fuzhou (city_23) patchwise profile-based clusters\nContiguous small patches first, then clustered using weighted area + normalized radial profile", fontsize=12)
    ax.set_xlabel(f"Easting ({raster_crs})")
    ax.set_ylabel(f"Northing ({raster_crs})")
    handles = []
    labels = []
    for cluster in cluster_results:
        cid = int(cluster["cluster_id"])
        handles.append(plt.Line2D([0], [0], color=CLUSTER_COLORS[cid], linewidth=6))
        labels.append(f"{cid + 1}: share={cluster['cell_share']:.1%}, r={cluster['mean_equivalent_radius_km']:.2f} km, sqrt(var(r))={cluster['mean_radial_std_km']:.2f} km")
    ax.legend(handles, labels, loc="lower left", fontsize=8, frameon=True, title="Patchwise clusters")
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "city_id": CITY_ID,
        "method_summary": "Contiguous small patches were built first, then clustered using weighted area, normalized radial profiles, softened axis ratio, and light coordinate regularization.",
        "feature_changes": {
            "area_weight": AREA_WEIGHT,
            "normalized_radial_profile": "72-bin profile normalized by mean radial reach, reduced with PCA",
            "axis_ratio_treatment": "Direct axis_ratio replaced by log1p(min(axis_ratio, q98)-1) to downweight extremes",
        },
        "patching": {
            "patch_block_size_cells": PATCH_BLOCK_SIZE,
            "patch_min_cells": PATCH_MIN_CELLS,
            "patch_count": int(n_patches),
        },
        "clustering": {
            "candidate_k_results": candidates,
            "selected_k": int(n_clusters),
            "profile_pca_components": PROFILE_PCA_COMPONENTS,
            "patch_smoothing_iterations": PATCH_SMOOTH_ITERS,
            "patch_smoothing_threshold": PATCH_SMOOTH_THRESHOLD,
        },
        "outputs": {
            "summary_json": str(OUTPUT_JSON),
            "partition_tif": str(OUTPUT_TIF),
            "map_png": str(OUTPUT_PNG),
        },
        "clusters": cluster_results,
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
