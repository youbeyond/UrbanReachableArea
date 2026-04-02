from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from numba import njit


ROOT = Path(__file__).resolve().parent
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"
POPULATION_PATH = ROOT / "city_23.tif"
OUTPUT_JSON = ROOT / "city_23_population_weighted_15min_shape.json"
OUTPUT_PNG = ROOT / "city_23_population_weighted_15min_shape.png"

MAX_COST = 900.0  # 15 min, assuming the notebook's 10 min = 600 rule
N_SAMPLES = 1200
RNG_SEED = 23


@njit
def dijkstra_window_heap(restr: np.ndarray, start_r: int, start_c: int, max_cost: float) -> np.ndarray:
    rows, cols = restr.shape
    n = rows * cols

    reachable = np.zeros((rows, cols), dtype=np.uint8)
    visited = np.zeros((rows, cols), dtype=np.uint8)
    g_score = np.full((rows, cols), np.inf, dtype=np.float32)

    cap = n * 8
    heap_d = np.empty(cap, dtype=np.float32)
    heap_i = np.empty(cap, dtype=np.int32)
    heap_n = 0

    heap_d[0] = 0.0
    heap_i[0] = start_r * cols + start_c
    heap_n = 1
    g_score[start_r, start_c] = 0.0

    drs = np.array((-1, 1, 0, 0), dtype=np.int32)
    dcs = np.array((0, 0, -1, 1), dtype=np.int32)

    while heap_n > 0:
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

        r = root_i // cols
        c = root_i - r * cols

        if visited[r, c] == 1:
            continue
        if root_d > g_score[r, c] or root_d > max_cost:
            continue

        visited[r, c] = 1
        reachable[r, c] = 1

        for k in range(4):
            nr = r + drs[k]
            nc = c + dcs[k]
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            if np.isnan(restr[nr, nc]):
                continue
            nd = root_d + restr[nr, nc]
            if nd < g_score[nr, nc] and nd <= max_cost:
                g_score[nr, nc] = nd
                idx = nr * cols + nc
                j = heap_n
                heap_d[j] = nd
                heap_i[j] = idx
                heap_n += 1
                while j > 0:
                    parent = (j - 1) // 2
                    if heap_d[parent] <= heap_d[j]:
                        break
                    tmp_d = heap_d[parent]
                    tmp_i = heap_i[parent]
                    heap_d[parent] = heap_d[j]
                    heap_i[parent] = heap_i[j]
                    heap_d[j] = tmp_d
                    heap_i[j] = tmp_i
                    j = parent

    return reachable


@njit
def raster_perimeter_edges(mask: np.ndarray) -> int:
    rows, cols = mask.shape
    edges = 0
    for r in range(rows):
        for c in range(cols):
            if mask[r, c] == 0:
                continue
            if r == 0 or mask[r - 1, c] == 0:
                edges += 1
            if r == rows - 1 or mask[r + 1, c] == 0:
                edges += 1
            if c == 0 or mask[r, c - 1] == 0:
                edges += 1
            if c == cols - 1 or mask[r, c + 1] == 0:
                edges += 1
    return edges


def describe_shape(prob_map: np.ndarray, pixel_size: float) -> dict[str, float | str]:
    center = prob_map.shape[0] // 2
    yy, xx = np.indices(prob_map.shape)
    x = (xx - center) * pixel_size
    y = (yy - center) * pixel_size
    w = prob_map
    mass = float(w.sum())
    if mass == 0:
        return {"description": "no reachable area"}

    mx = float((w * x).sum() / mass)
    my = float((w * y).sum() / mass)
    x0 = x - mx
    y0 = y - my
    cov_xx = float((w * x0 * x0).sum() / mass)
    cov_xy = float((w * x0 * y0).sum() / mass)
    cov_yy = float((w * y0 * y0).sum() / mass)
    cov = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    major = math.sqrt(max(vals[0], 0.0))
    minor = math.sqrt(max(vals[1], 0.0))
    axis_ratio = major / minor if minor > 0 else float("inf")
    angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))

    if axis_ratio < 1.1:
        desc = "approximately round"
    elif 45 <= abs(angle) <= 135:
        desc = "slightly elongated north-south"
    else:
        desc = "slightly elongated east-west"

    return {
        "description": desc,
        "axis_ratio": axis_ratio,
        "major_std_m": major,
        "minor_std_m": minor,
        "orientation_deg": angle,
    }


def main() -> None:
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform

    with rasterio.open(POPULATION_PATH) as src:
        population = src.read(1).astype(np.float32)

    valid = np.isfinite(resistance) & np.isfinite(population)
    pop_positive = valid & (population > 0)
    if not pop_positive.any():
        raise RuntimeError("No positive-population valid cells found.")

    pixel_size = abs(transform.a)
    pixel_area_m2 = abs(transform.a * transform.e)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1

    origin_rows, origin_cols = np.where(pop_positive)
    origin_weights = population[pop_positive].astype(np.float64)
    origin_probs = origin_weights / origin_weights.sum()

    rng = np.random.default_rng(RNG_SEED)
    sample_idx = rng.choice(len(origin_rows), size=N_SAMPLES, replace=True, p=origin_probs)

    centered_occ_sum = np.zeros((kernel_size, kernel_size), dtype=np.float64)
    areas = np.zeros(N_SAMPLES, dtype=np.float64)
    perimeters = np.zeros(N_SAMPLES, dtype=np.float64)
    compactness_values = np.zeros(N_SAMPLES, dtype=np.float64)

    for i, idx in enumerate(sample_idx):
        r = int(origin_rows[idx])
        c = int(origin_cols[idx])

        r0 = max(0, r - radius_cells)
        r1 = min(resistance.shape[0], r + radius_cells + 1)
        c0 = max(0, c - radius_cells)
        c1 = min(resistance.shape[1], c + radius_cells + 1)

        local_res = resistance[r0:r1, c0:c1]
        local_sr = r - r0
        local_sc = c - c0

        reachable = dijkstra_window_heap(local_res, local_sr, local_sc, MAX_COST)
        reach_n = int(reachable.sum())
        area = reach_n * pixel_area_m2
        perimeter = raster_perimeter_edges(reachable) * pixel_size
        compactness = (4.0 * math.pi * area) / (perimeter * perimeter) if perimeter > 0 else float("nan")

        areas[i] = area
        perimeters[i] = perimeter
        compactness_values[i] = compactness

        rr, cc = np.where(reachable == 1)
        rr_global = rr + r0 - r + radius_cells
        cc_global = cc + c0 - c + radius_cells
        centered_occ_sum[rr_global, cc_global] += 1.0

    prob_map = centered_occ_sum / N_SAMPLES

    extent_km = np.array(
        [
            -radius_cells * pixel_size / 1000.0,
            radius_cells * pixel_size / 1000.0,
            -radius_cells * pixel_size / 1000.0,
            radius_cells * pixel_size / 1000.0,
        ]
    )

    mean_area = float(areas.mean())
    mean_perimeter = float(perimeters.mean())
    derived_compactness = (4.0 * math.pi * mean_area) / (mean_perimeter * mean_perimeter)
    equivalent_radius = math.sqrt(mean_area / math.pi)

    result = {
        "city_id": 23,
        "assumption": "Used 15 min = 900 cost units, based on the notebook's 10 min = 600.",
        "sampling": {
            "method": "population-weighted Monte Carlo over origin cells with replacement",
            "samples": N_SAMPLES,
            "rng_seed": RNG_SEED,
        },
        "raster": {
            "pixel_size_m": pixel_size,
            "pixel_area_m2": pixel_area_m2,
            "min_positive_step_cost": min_step_cost,
            "radius_cells_for_local_window": radius_cells,
        },
        "metrics": {
            "mean_area_m2": mean_area,
            "mean_area_km2": mean_area / 1e6,
            "mean_perimeter_m": mean_perimeter,
            "compactness_from_mean_A_P": derived_compactness,
            "mean_individual_compactness": float(np.nanmean(compactness_values)),
            "equivalent_radius_m": equivalent_radius,
            "equivalent_radius_km": equivalent_radius / 1000.0,
        },
        "shape_summary": describe_shape(prob_map, pixel_size),
        "outputs": {
            "json": str(OUTPUT_JSON),
            "png": str(OUTPUT_PNG),
        },
    }

    OUTPUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6), dpi=220)
    im = ax.imshow(
        prob_map,
        origin="lower",
        cmap="YlOrRd",
        extent=extent_km,
        vmin=0.0,
        vmax=float(prob_map.max()) if float(prob_map.max()) > 0 else 1.0,
    )
    levels = [0.1, 0.25, 0.5, 0.75]
    valid_levels = [lv for lv in levels if lv < float(prob_map.max())]
    if valid_levels:
        ax.contour(
            prob_map,
            levels=valid_levels,
            colors="black",
            linewidths=0.8,
            origin="lower",
            extent=extent_km,
        )
    ax.scatter([0], [0], c="royalblue", s=18, marker="x")
    ax.set_title("City 23 population-weighted mean 15-min reachable shape")
    ax.set_xlabel("East-West offset from origin (km)")
    ax.set_ylabel("North-South offset from origin (km)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("Reachability probability")
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
