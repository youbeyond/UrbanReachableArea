from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

try:
    from numba import njit
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("numba is required for this script") from exc


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"
OUTPUT_NPZ = ROOT / "city_23_fullpoint_profile_features.npz"

CITY_ID = 23
MAX_COST = 900.0
N_RADIAL_BINS = 72
N_SECTORS = 8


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
def dijkstra_shape_profile(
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
        if dist > g_score[r, c] or dist > max_cost:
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

    profile_norm = np.zeros(n_radial_bins, dtype=np.float32)
    if count == 0:
        return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, profile_norm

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
    radial_filled = _fill_radial_gaps(radial_max)
    radial_mean = 0.0
    for i in range(n_radial_bins):
        radial_mean += radial_filled[i]
    radial_mean /= n_radial_bins
    radial_var = 0.0
    denom = radial_mean if radial_mean > 1e-9 else equivalent_radius_m
    denom = max(denom, 1e-9)
    for i in range(n_radial_bins):
        diff = radial_filled[i] - radial_mean
        radial_var += diff * diff
        profile_norm[i] = radial_filled[i] / denom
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
        profile_norm,
    )


def main() -> None:
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_shape = src.shape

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

    if OUTPUT_NPZ.exists():
        data = np.load(OUTPUT_NPZ)
        if int(data["n_points"]) == n_points and "radial_profile_norm" in data.files:
            print(f"Existing profile checkpoint is valid: {OUTPUT_NPZ}")
            return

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
    radial_profile_norm = np.empty((n_points, N_RADIAL_BINS), dtype=np.float16)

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
            profile_norm,
        ) = dijkstra_shape_profile(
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
        radial_profile_norm[i, :] = profile_norm.astype(np.float16)
        if (i + 1) % 25000 == 0:
            print(f"Processed {i + 1}/{n_points} origins...")

    np.savez_compressed(
        OUTPUT_NPZ,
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
        radial_profile_norm=radial_profile_norm,
    )
    print(f"Saved profile checkpoint: {OUTPUT_NPZ}")


if __name__ == "__main__":
    main()
