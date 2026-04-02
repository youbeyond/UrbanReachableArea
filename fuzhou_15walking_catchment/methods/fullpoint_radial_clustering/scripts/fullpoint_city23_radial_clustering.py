from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from compute_city23_population_weighted_shape import dijkstra_window_heap

try:
    from numba import njit
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("numba is required for this script") from exc


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"

CITY_ID = 23
MAX_COST = 900.0
RNG_SEED = 23
N_RADIAL_BINS = 72
N_SECTORS = 8
SPATIAL_FEATURE_WEIGHT = 1.35
CLUSTER_CANDIDATES = (2, 3, 4, 5)
MIN_CLUSTER_SHARE = 0.04
SILHOUETTE_SUBSAMPLE = 20000
MAJORITY_SMOOTH_ITERS = 2
MAJORITY_WINDOW = 1
MINORITY_NEIGHBOR_FRACTION = 0.56
CLUSTER_COLORS = ["#cf3c2c", "#3569b8", "#1d9154", "#8c56c5", "#ef8a23", "#4db7b3"]

FEATURES_NPZ = ROOT / "city_23_fullpoint_radial_features.npz"
SUMMARY_JSON = ROOT / "city_23_fullpoint_radial_clusters.json"
PARTITION_TIF = ROOT / "city_23_fullpoint_radial_partitions.tif"
MAP_PNG = ROOT / "city_23_fullpoint_radial_medoids_map.png"


@njit
def _heap_push(heap_d, heap_i, heap_n, dist, idx):
    i = heap_n
    heap_d[i] = dist
    heap_i[i] = idx
    heap_n += 1

    while i > 0:
        parent = (i - 1) // 2
        if heap_d[parent] <= heap_d[i]:
            break
        tmp_d = heap_d[parent]
        tmp_i = heap_i[parent]
        heap_d[parent] = heap_d[i]
        heap_i[parent] = heap_i[i]
        heap_d[i] = tmp_d
        heap_i[i] = tmp_i
        i = parent

    return heap_n


@njit
def _heap_pop(heap_d, heap_i, heap_n):
    if heap_n == 0:
        return -1.0, -1, heap_n

    root_d = heap_d[0]
    root_i = heap_i[0]

    heap_n -= 1
    heap_d[0] = heap_d[heap_n]
    heap_i[0] = heap_i[heap_n]

    i = 0
    while True:
        left = 2 * i + 1
        right = 2 * i + 2
        smallest = i

        if left < heap_n and heap_d[left] < heap_d[smallest]:
            smallest = left
        if right < heap_n and heap_d[right] < heap_d[smallest]:
            smallest = right
        if smallest == i:
            break

        tmp_d = heap_d[i]
        tmp_i = heap_i[i]
        heap_d[i] = heap_d[smallest]
        heap_i[i] = heap_i[smallest]
        heap_d[smallest] = tmp_d
        heap_i[smallest] = tmp_i
        i = smallest

    return root_d, root_i, heap_n


@njit
def _fill_radial_gaps(radial_max):
    n = len(radial_max)
    out = radial_max.copy()

    nonzero = 0
    total = 0.0
    for i in range(n):
        if out[i] > 0:
            nonzero += 1
            total += out[i]

    if nonzero == 0:
        return out

    fallback = total / nonzero
    for i in range(n):
        if out[i] > 0:
            continue

        left_val = -1.0
        right_val = -1.0
        for step in range(1, n + 1):
            li = (i - step + n) % n
            ri = (i + step) % n
            if left_val < 0.0 and out[li] > 0:
                left_val = out[li]
            if right_val < 0.0 and out[ri] > 0:
                right_val = out[ri]
            if left_val >= 0.0 and right_val >= 0.0:
                break

        if left_val >= 0.0 and right_val >= 0.0:
            out[i] = 0.5 * (left_val + right_val)
        elif left_val >= 0.0:
            out[i] = left_val
        elif right_val >= 0.0:
            out[i] = right_val
        else:
            out[i] = fallback

    return out


@njit
def dijkstra_shape_features(
    restr,
    start_r,
    start_c,
    max_cost,
    pixel_area_m2,
    rel_x,
    rel_y,
    rel_dist,
    radial_bins,
    sector_bins,
    n_radial_bins,
):
    rows, cols = restr.shape
    n = rows * cols

    visited = np.zeros((rows, cols), dtype=np.uint8)
    g_score = np.full((rows, cols), np.inf, dtype=np.float32)

    cap = n * 8
    heap_d = np.empty(cap, dtype=np.float32)
    heap_i = np.empty(cap, dtype=np.int32)
    heap_n = 0

    g_score[start_r, start_c] = 0.0
    start_idx = start_r * cols + start_c
    heap_n = _heap_push(heap_d, heap_i, heap_n, 0.0, start_idx)

    count = 0
    sum_x = 0.0
    sum_y = 0.0
    sum_xx = 0.0
    sum_xy = 0.0
    sum_yy = 0.0
    sector_counts = np.zeros(N_SECTORS, dtype=np.float64)
    radial_max = np.zeros(n_radial_bins, dtype=np.float64)

    drs = np.array((-1, 1, 0, 0), dtype=np.int32)
    dcs = np.array((0, 0, -1, 1), dtype=np.int32)

    while heap_n > 0:
        dist, idx, heap_n = _heap_pop(heap_d, heap_i, heap_n)
        if idx < 0:
            break

        r = idx // cols
        c = idx - r * cols

        if visited[r, c] == 1:
            continue
        if dist > g_score[r, c]:
            continue
        if dist > max_cost:
            continue

        visited[r, c] = 1
        count += 1

        x = rel_x[r, c]
        y = rel_y[r, c]
        sum_x += x
        sum_y += y
        sum_xx += x * x
        sum_xy += x * y
        sum_yy += y * y

        sector_counts[sector_bins[r, c]] += 1.0
        rb = radial_bins[r, c]
        rd = rel_dist[r, c]
        if rd > radial_max[rb]:
            radial_max[rb] = rd

        for k in range(4):
            nr = r + drs[k]
            nc = c + dcs[k]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            if np.isnan(restr[nr, nc]):
                continue
            nd = dist + restr[nr, nc]
            if nd < g_score[nr, nc] and nd <= max_cost:
                g_score[nr, nc] = nd
                nidx = nr * cols + nc
                if heap_n < cap:
                    heap_n = _heap_push(heap_d, heap_i, heap_n, nd, nidx)

    if count == 0:
        return 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0

    area_m2 = count * pixel_area_m2
    equivalent_radius_m = math.sqrt(area_m2 / math.pi)

    mean_x = sum_x / count
    mean_y = sum_y / count
    cov_xx = sum_xx / count - mean_x * mean_x
    cov_xy = sum_xy / count - mean_x * mean_y
    cov_yy = sum_yy / count - mean_y * mean_y

    trace = cov_xx + cov_yy
    det_term = (cov_xx - cov_yy) * (cov_xx - cov_yy) + 4.0 * cov_xy * cov_xy
    det_term = math.sqrt(max(det_term, 0.0))
    eig1 = 0.5 * (trace + det_term)
    eig2 = 0.5 * (trace - det_term)
    major = math.sqrt(max(eig1, 0.0))
    minor = math.sqrt(max(eig2, 1e-12))
    axis_ratio = major / minor if minor > 0.0 else 1.0

    orient = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    orient_cos2 = math.cos(2.0 * orient)
    orient_sin2 = math.sin(2.0 * orient)

    centroid_offset_norm = math.sqrt(mean_x * mean_x + mean_y * mean_y) / max(equivalent_radius_m, 1e-9)

    radial_filled = _fill_radial_gaps(radial_max)
    radial_mean = 0.0
    for i in range(n_radial_bins):
        radial_mean += radial_filled[i]
    radial_mean /= n_radial_bins

    radial_var = 0.0
    for i in range(n_radial_bins):
        diff = radial_filled[i] - radial_mean
        radial_var += diff * diff
    radial_var /= n_radial_bins

    sector_var = 0.0
    sector_mean = 1.0 / N_SECTORS
    for i in range(N_SECTORS):
        share = sector_counts[i] / count
        diff = share - sector_mean
        sector_var += diff * diff

    return (
        area_m2,
        equivalent_radius_m,
        radial_var,
        axis_ratio,
        orient_cos2,
        orient_sin2,
        mean_x / max(equivalent_radius_m, 1e-9),
        mean_y / max(equivalent_radius_m, 1e-9),
        sector_var,
        count,
    )


@njit
def majority_smooth_labels(label_raster, valid_mask, n_clusters, iterations, window_radius, min_fraction):
    current = label_raster.copy()
    rows, cols = current.shape

    for _ in range(iterations):
        updated = current.copy()
        for r in range(rows):
            for c in range(cols):
                if not valid_mask[r, c]:
                    continue

                counts = np.zeros(n_clusters, dtype=np.int32)
                total = 0
                for dr in range(-window_radius, window_radius + 1):
                    rr = r + dr
                    if rr < 0 or rr >= rows:
                        continue
                    for dc in range(-window_radius, window_radius + 1):
                        cc = c + dc
                        if cc < 0 or cc >= cols:
                            continue
                        if not valid_mask[rr, cc]:
                            continue
                        lab = current[rr, cc]
                        if lab < 0:
                            continue
                        counts[lab] += 1
                        total += 1

                if total == 0:
                    continue

                best_label = current[r, c]
                best_count = counts[best_label]
                for lab in range(n_clusters):
                    if counts[lab] > best_count:
                        best_label = lab
                        best_count = counts[lab]

                if best_label != current[r, c] and best_count / total >= min_fraction:
                    updated[r, c] = best_label
        current = updated

    return current


def choose_best_k(features_scaled: np.ndarray, rng: np.random.Generator) -> tuple[int, list[dict[str, float | int]]]:
    n = features_scaled.shape[0]
    subset_n = min(SILHOUETTE_SUBSAMPLE, n)
    subset_idx = rng.choice(n, size=subset_n, replace=False)
    subset = features_scaled[subset_idx]

    candidates = []
    best_k = CLUSTER_CANDIDATES[0]
    best_score = -np.inf
    for k in CLUSTER_CANDIDATES:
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
    rng = np.random.default_rng(RNG_SEED)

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
        raise RuntimeError("No valid resistance cells inside the city boundary.")

    pixel_area_m2 = abs(transform.a * transform.e)
    pixel_size_m = abs(transform.a)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1

    yy, xx = np.indices((kernel_size, kernel_size))
    rel_x = ((xx - radius_cells) * pixel_size_m).astype(np.float32)
    rel_y = ((yy - radius_cells) * pixel_size_m).astype(np.float32)
    rel_dist = np.sqrt(rel_x * rel_x + rel_y * rel_y).astype(np.float32)
    rel_theta = (np.arctan2(rel_y, rel_x) + 2.0 * math.pi) % (2.0 * math.pi)
    radial_bins = np.floor(rel_theta / (2.0 * math.pi / N_RADIAL_BINS)).astype(np.int16)
    sector_bins = np.floor(rel_theta / (2.0 * math.pi / N_SECTORS)).astype(np.int16)

    if FEATURES_NPZ.exists():
        data = np.load(FEATURES_NPZ)
        if int(data["n_points"]) == n_points:
            area_m2 = data["area_m2"]
            eq_radius_m = data["eq_radius_m"]
            radial_var = data["radial_var"]
            axis_ratio = data["axis_ratio"]
            orient_cos2 = data["orient_cos2"]
            orient_sin2 = data["orient_sin2"]
            centroid_x_norm = data["centroid_x_norm"]
            centroid_y_norm = data["centroid_y_norm"]
            sector_var = data["sector_var"]
            reach_cells = data["reach_cells"]
        else:
            FEATURES_NPZ.unlink()

    if not FEATURES_NPZ.exists():
        padded = np.pad(resistance, radius_cells, mode="constant", constant_values=np.nan)

        area_m2 = np.empty(n_points, dtype=np.float32)
        eq_radius_m = np.empty(n_points, dtype=np.float32)
        radial_var = np.empty(n_points, dtype=np.float32)
        axis_ratio = np.empty(n_points, dtype=np.float32)
        orient_cos2 = np.empty(n_points, dtype=np.float32)
        orient_sin2 = np.empty(n_points, dtype=np.float32)
        centroid_x_norm = np.empty(n_points, dtype=np.float32)
        centroid_y_norm = np.empty(n_points, dtype=np.float32)
        sector_var = np.empty(n_points, dtype=np.float32)
        reach_cells = np.empty(n_points, dtype=np.int32)

        for i, (r, c) in enumerate(zip(origin_rows, origin_cols)):
            window = padded[r : r + kernel_size, c : c + kernel_size]
            (
                area_m2[i],
                eq_radius_m[i],
                radial_var[i],
                axis_ratio[i],
                orient_cos2[i],
                orient_sin2[i],
                centroid_x_norm[i],
                centroid_y_norm[i],
                sector_var[i],
                reach_cells[i],
            ) = dijkstra_shape_features(
                window,
                radius_cells,
                radius_cells,
                MAX_COST,
                pixel_area_m2,
                rel_x,
                rel_y,
                rel_dist,
                radial_bins,
                sector_bins,
                N_RADIAL_BINS,
            )

            if (i + 1) % 25000 == 0:
                print(f"Processed {i + 1}/{n_points} origins...")

        np.savez_compressed(
            FEATURES_NPZ,
            n_points=n_points,
            area_m2=area_m2,
            eq_radius_m=eq_radius_m,
            radial_var=radial_var,
            axis_ratio=axis_ratio,
            orient_cos2=orient_cos2,
            orient_sin2=orient_sin2,
            centroid_x_norm=centroid_x_norm,
            centroid_y_norm=centroid_y_norm,
            sector_var=sector_var,
            reach_cells=reach_cells,
        )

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
    medoid_shapes = []
    padded = np.pad(resistance, radius_cells, mode="constant", constant_values=np.nan)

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

        medoid_window = padded[medoid_row : medoid_row + kernel_size, medoid_col : medoid_col + kernel_size]
        medoid_mask = dijkstra_window_heap(medoid_window, radius_cells, radius_cells, MAX_COST)
        medoid_segments = contour_segments(medoid_mask, pixel_size_m)

        cluster_mask = remapped_labels == cluster_id
        mean_radial_var = float(np.mean(radial_var[cluster_mask]))
        mean_radial_std_km = math.sqrt(max(mean_radial_var, 0.0)) / 1000.0
        mean_eq_radius_km = float(np.mean(eq_radius_m[cluster_mask]) / 1000.0)
        mean_axis_ratio = float(np.mean(axis_ratio[cluster_mask]))
        mean_sector_var = float(np.mean(sector_var[cluster_mask]))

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
                "mean_orientation_deg": orientation_deg,
                "bbox_width_km": width_m / 1000.0,
                "bbox_height_km": height_m / 1000.0,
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
        medoid_shapes.append((cluster_id, medoid_x, medoid_y, medoid_segments, width_m, height_m))

    city_outline = gpd.GeoSeries([city_geom], crs=raster_crs)
    cmap = ListedColormap(CLUSTER_COLORS[:remapped_n])
    masked_labels = np.ma.masked_where(remapped_raster < 0, remapped_raster)

    fig, ax = plt.subplots(figsize=(11, 10), dpi=220)
    ax.imshow(
        masked_labels,
        origin="upper",
        cmap=cmap,
        extent=[raster_bounds.left, raster_bounds.right, raster_bounds.bottom, raster_bounds.top],
        interpolation="nearest",
        alpha=0.68,
    )
    city_outline.boundary.plot(ax=ax, color="black", linewidth=1.2)

    for cluster_id, cx, cy, segments, width_m, height_m in medoid_shapes:
        color = CLUSTER_COLORS[cluster_id]
        if segments:
            seg_arr = np.vstack(segments)
            base_w = float(np.ptp(seg_arr[:, 0]))
            base_h = float(np.ptp(seg_arr[:, 1]))
            if base_w > 0.0 and base_h > 0.0:
                scale = 0.32 * min(width_m / base_w, height_m / base_h)
                scale = float(np.clip(scale, 1.8, 5.5))
            else:
                scale = 2.5
            plot_segments_scaled(ax, segments, cx, cy, scale, color="black", linewidth=1.5, alpha=0.95)
            plot_segments_scaled(ax, segments, cx, cy, scale, color=color, linewidth=0.9, alpha=0.95)

        ax.scatter([cx], [cy], s=18, color="white", edgecolor="black", linewidth=0.7, zorder=5)
        ax.text(cx, cy, f" {cluster_id + 1}", fontsize=9, weight="bold", va="center", ha="left", zorder=6)

    ax.set_xlim(raster_bounds.left - 500, raster_bounds.right + 500)
    ax.set_ylim(raster_bounds.bottom - 500, raster_bounds.top + 500)
    ax.set_title(
        "Fuzhou (city_23) full-point 15-min accessibility clusters\n"
        "All valid origins inside the city boundary; medoid reachable shapes are enlarged for display",
        fontsize=12,
    )
    ax.set_xlabel(f"Easting ({raster_crs})")
    ax.set_ylabel(f"Northing ({raster_crs})")

    legend_handles = []
    legend_labels = []
    for cluster in cluster_results:
        cid = int(cluster["cluster_id"])
        legend_handles.append(plt.Line2D([0], [0], color=CLUSTER_COLORS[cid], linewidth=6))
        legend_labels.append(
            f"{cid + 1}: share={cluster['cell_share']:.1%}, "
            f"r={cluster['mean_equivalent_radius_km']:.2f} km, "
            f"sqrt(var(r))={cluster['mean_radial_std_km']:.2f} km"
        )
    ax.legend(legend_handles, legend_labels, loc="lower left", fontsize=8, frameon=True, title="Clusters")
    fig.tight_layout()
    fig.savefig(MAP_PNG, bbox_inches="tight")
    plt.close(fig)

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
            "pixel_size_m": pixel_size_m,
            "kernel_radius_cells": radius_cells,
            "features_saved_to": str(FEATURES_NPZ),
        },
        "clustering": {
            "method": "MiniBatchKMeans on streaming-extracted shape features plus origin coordinates, followed by raster majority smoothing",
            "spatial_feature_weight": SPATIAL_FEATURE_WEIGHT,
            "candidate_k_results": candidates,
            "selected_k": int(remapped_n),
            "majority_smoothing_iterations": MAJORITY_SMOOTH_ITERS,
            "majority_window_radius": MAJORITY_WINDOW,
        },
        "outputs": {
            "summary_json": str(SUMMARY_JSON),
            "partition_tif": str(PARTITION_TIF),
            "map_png": str(MAP_PNG),
        },
        "clusters": cluster_results,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved features: {FEATURES_NPZ}")
    print(f"Saved summary:  {SUMMARY_JSON}")
    print(f"Saved labels:   {PARTITION_TIF}")
    print(f"Saved map:      {MAP_PNG}")


if __name__ == "__main__":
    main()
