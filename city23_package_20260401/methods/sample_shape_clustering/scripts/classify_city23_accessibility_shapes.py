from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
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
OUTPUT_JSON = ROOT / "city_23_15min_shape_clusters.json"
OUTPUT_PNG = ROOT / "city_23_15min_shape_clusters.png"
OUTPUT_CSV = ROOT / "city_23_15min_shape_cluster_assignments.csv"

N_SAMPLES = 8000
K_CANDIDATES = (2, 3, 4, 5, 6)
SECTOR_LABELS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")


def build_coordinate_grids(kernel_size: int, pixel_size: float) -> tuple[np.ndarray, ...]:
    center = kernel_size // 2
    yy, xx = np.indices((kernel_size, kernel_size))
    x = (xx - center) * pixel_size
    y = (yy - center) * pixel_size
    dist = np.sqrt(x * x + y * y)
    theta = (np.arctan2(y, x) + 2 * math.pi) % (2 * math.pi)
    sectors = np.floor(((theta + math.pi / 8) % (2 * math.pi)) / (math.pi / 4)).astype(np.int16)
    return x, y, dist, sectors


def weighted_shape_summary(
    weights: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dist: np.ndarray,
    sectors: np.ndarray,
    pixel_area_m2: float,
) -> dict[str, float | list[float]]:
    total = float(weights.sum())
    if total <= 0:
        return {
            "area_m2": 0.0,
            "perimeter_m": 0.0,
            "compactness": 0.0,
            "equivalent_radius_m": 0.0,
            "centroid_x_m": 0.0,
            "centroid_y_m": 0.0,
            "centroid_offset_norm": 0.0,
            "axis_ratio": 1.0,
            "orientation_deg": 0.0,
            "sector_shares": [0.0] * 8,
        }

    area_m2 = total * pixel_area_m2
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
    orientation_deg = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))

    flat_sectors = sectors.ravel()
    flat_weights = weights.ravel()
    sector_sums = np.bincount(flat_sectors, weights=flat_weights, minlength=8)
    sector_shares = (sector_sums / total).tolist()

    equivalent_radius_m = math.sqrt(area_m2 / math.pi)
    centroid_offset_norm = math.hypot(centroid_x, centroid_y) / max(equivalent_radius_m, 1e-9)

    return {
        "area_m2": area_m2,
        "equivalent_radius_m": equivalent_radius_m,
        "centroid_x_m": centroid_x,
        "centroid_y_m": centroid_y,
        "centroid_offset_norm": centroid_offset_norm,
        "axis_ratio": axis_ratio,
        "orientation_deg": orientation_deg,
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

    if axis_ratio < 1.12 and centroid_offset_norm < 0.10 and top_share < 0.18:
        return "balanced_round"
    if axis_ratio > 1.20 and pair_score > 0.30:
        return pair_name
    if compactness < 0.22:
        return f"{SECTOR_LABELS[top_idx].lower()}_biased_irregular"
    return f"{SECTOR_LABELS[top_idx].lower()}_biased"


def main() -> None:
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform

    with rasterio.open(POPULATION_PATH) as src:
        population = src.read(1).astype(np.float32)

    valid = np.isfinite(resistance) & np.isfinite(population)
    pop_positive = valid & (population > 0)
    if not pop_positive.any():
        raise RuntimeError("No positive-population cells found.")

    pixel_size = abs(transform.a)
    pixel_area_m2 = abs(transform.a * transform.e)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1

    x, y, dist, sectors = build_coordinate_grids(kernel_size, pixel_size)

    origin_rows, origin_cols = np.where(pop_positive)
    origin_weights = population[pop_positive].astype(np.float64)
    origin_probs = origin_weights / origin_weights.sum()

    rng = np.random.default_rng(RNG_SEED)
    sample_idx = rng.choice(len(origin_rows), size=N_SAMPLES, replace=True, p=origin_probs)

    mask_stack = np.zeros((N_SAMPLES, kernel_size, kernel_size), dtype=np.uint8)
    sample_rows = np.zeros(N_SAMPLES, dtype=np.int32)
    sample_cols = np.zeros(N_SAMPLES, dtype=np.int32)
    areas_m2 = np.zeros(N_SAMPLES, dtype=np.float64)
    perimeters_m = np.zeros(N_SAMPLES, dtype=np.float64)
    compactness_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    axis_ratio_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    orientation_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    centroid_x_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    centroid_y_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    centroid_offset_norm_arr = np.zeros(N_SAMPLES, dtype=np.float64)
    sector_share_arr = np.zeros((N_SAMPLES, 8), dtype=np.float64)

    for i, idx in enumerate(sample_idx):
        r = int(origin_rows[idx])
        c = int(origin_cols[idx])
        sample_rows[i] = r
        sample_cols[i] = c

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

        mask = mask_stack[i].astype(np.float64)
        summary = weighted_shape_summary(mask, x, y, dist, sectors, pixel_area_m2)
        perimeter = raster_perimeter_edges(mask_stack[i]) * pixel_size
        compactness = (4.0 * math.pi * summary["area_m2"]) / (perimeter * perimeter) if perimeter > 0 else 0.0

        areas_m2[i] = float(summary["area_m2"])
        perimeters_m[i] = perimeter
        compactness_arr[i] = compactness
        axis_ratio_arr[i] = float(summary["axis_ratio"])
        orientation_arr[i] = float(summary["orientation_deg"])
        centroid_x_arr[i] = float(summary["centroid_x_m"])
        centroid_y_arr[i] = float(summary["centroid_y_m"])
        centroid_offset_norm_arr[i] = float(summary["centroid_offset_norm"])
        sector_share_arr[i] = np.array(summary["sector_shares"], dtype=np.float64)

    feature_matrix = np.column_stack(
        [
            np.log(areas_m2),
            compactness_arr,
            axis_ratio_arr,
            centroid_x_arr / np.maximum(np.sqrt(areas_m2 / math.pi), 1e-9),
            centroid_y_arr / np.maximum(np.sqrt(areas_m2 / math.pi), 1e-9),
            sector_share_arr,
        ]
    )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_matrix)

    candidate_scores: list[dict[str, float | int]] = []
    best = None
    best_labels = None
    for k in K_CANDIDATES:
        model = KMeans(n_clusters=k, n_init=20, random_state=RNG_SEED)
        labels = model.fit_predict(scaled_features)
        counts = np.bincount(labels, minlength=k)
        min_share = float(counts.min() / N_SAMPLES)
        if min_share < 0.05:
            continue
        score = float(silhouette_score(scaled_features, labels))
        candidate_scores.append({"k": k, "silhouette": score, "min_cluster_share": min_share})
        if best is None or score > best["silhouette"]:
            best = {"k": k, "silhouette": score, "min_cluster_share": min_share}
            best_labels = labels

    if best_labels is None:
        fallback_k = 4
        model = KMeans(n_clusters=fallback_k, n_init=20, random_state=RNG_SEED)
        best_labels = model.fit_predict(scaled_features)
        best = {"k": fallback_k, "silhouette": float(silhouette_score(scaled_features, best_labels))}

    counts = np.bincount(best_labels)
    order = np.argsort(counts)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in best_labels], dtype=np.int32)

    cluster_results = []
    for cluster_id in range(len(order)):
        member_idx = np.where(labels == cluster_id)[0]
        cluster_masks = mask_stack[member_idx].astype(np.float64)
        prob_map = cluster_masks.mean(axis=0)
        prob_summary = weighted_shape_summary(prob_map, x, y, dist, sectors, pixel_area_m2)
        mean_perimeter = float(perimeters_m[member_idx].mean())
        mean_area = float(areas_m2[member_idx].mean())
        mean_compactness = float(compactness_arr[member_idx].mean())
        compactness_from_mean = (4.0 * math.pi * mean_area) / (mean_perimeter * mean_perimeter)
        cluster_name = classify_cluster_name(
            axis_ratio=float(prob_summary["axis_ratio"]),
            centroid_offset_norm=float(prob_summary["centroid_offset_norm"]),
            compactness=mean_compactness,
            sector_shares=[float(v) for v in prob_summary["sector_shares"]],
        )

        cluster_results.append(
            {
                "cluster_id": cluster_id,
                "name": cluster_name,
                "sample_count": int(member_idx.size),
                "population_share_estimate": float(member_idx.size / N_SAMPLES),
                "mean_area_km2": mean_area / 1e6,
                "mean_perimeter_km": mean_perimeter / 1000.0,
                "mean_compactness": mean_compactness,
                "compactness_from_mean_A_P": compactness_from_mean,
                "equivalent_radius_km": math.sqrt(mean_area / math.pi) / 1000.0,
                "axis_ratio": float(prob_summary["axis_ratio"]),
                "orientation_deg": float(prob_summary["orientation_deg"]),
                "centroid_offset_norm": float(prob_summary["centroid_offset_norm"]),
                "sector_shares": [float(v) for v in prob_summary["sector_shares"]],
                "prob_map": prob_map,
            }
        )

    result = {
        "city_id": 23,
        "assumption": "15 min was represented as 900 cost units, following the notebook's 10 min = 600 setting.",
        "sampling": {
            "method": "population-weighted Monte Carlo over origin cells with replacement",
            "samples": N_SAMPLES,
            "rng_seed": RNG_SEED,
        },
        "cluster_selection": {
            "candidates": candidate_scores,
            "selected_k": int(best["k"]),
            "selected_silhouette": float(best["silhouette"]),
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
    OUTPUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_index",
                "origin_row",
                "origin_col",
                "cluster_id",
                "area_km2",
                "perimeter_km",
                "compactness",
                "axis_ratio",
                "orientation_deg",
                "centroid_x_m",
                "centroid_y_m",
                "centroid_offset_norm",
            ]
        )
        for i in range(N_SAMPLES):
            writer.writerow(
                [
                    i,
                    int(sample_rows[i]),
                    int(sample_cols[i]),
                    int(labels[i]),
                    areas_m2[i] / 1e6,
                    perimeters_m[i] / 1000.0,
                    compactness_arr[i],
                    axis_ratio_arr[i],
                    orientation_arr[i],
                    centroid_x_arr[i],
                    centroid_y_arr[i],
                    centroid_offset_norm_arr[i],
                ]
            )

    n_clusters = len(cluster_results)
    ncols = min(3, n_clusters)
    nrows = int(math.ceil(n_clusters / ncols))
    extent = [
        -radius_cells * pixel_size / 1000.0,
        radius_cells * pixel_size / 1000.0,
        -radius_cells * pixel_size / 1000.0,
        radius_cells * pixel_size / 1000.0,
    ]

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5.0 * nrows), dpi=220)
    axes = np.atleast_1d(axes).ravel()
    vmax = max(float(cluster["prob_map"].max()) for cluster in cluster_results)
    for ax, cluster in zip(axes, cluster_results):
        im = ax.imshow(
            cluster["prob_map"],
            origin="lower",
            cmap="YlOrRd",
            extent=extent,
            vmin=0.0,
            vmax=vmax if vmax > 0 else 1.0,
        )
        levels = [0.1, 0.25, 0.5, 0.75]
        valid_levels = [lv for lv in levels if lv < float(cluster["prob_map"].max())]
        if valid_levels:
            ax.contour(
                cluster["prob_map"],
                levels=valid_levels,
                colors="black",
                linewidths=0.8,
                origin="lower",
                extent=extent,
            )
        ax.scatter([0], [0], c="royalblue", s=18, marker="x")
        ax.set_title(
            f"Cluster {cluster['cluster_id'] + 1}: {cluster['name']}\n"
            f"share={cluster['population_share_estimate']:.1%}, "
            f"C={cluster['compactness_from_mean_A_P']:.2f}, "
            f"r={cluster['equivalent_radius_km']:.2f} km"
        )
        ax.set_xlabel("East-West offset (km)")
        ax.set_ylabel("North-South offset (km)")

    for ax in axes[n_clusters:]:
        ax.axis("off")

    fig.suptitle("City 23 15-min reachable shapes clustered before averaging", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    cbar = fig.colorbar(im, ax=axes[:n_clusters], shrink=0.88)
    cbar.set_label("Reachability probability within cluster")
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(result, indent=2))
    print(f"\nSaved JSON: {OUTPUT_JSON}")
    print(f"Saved CSV:  {OUTPUT_CSV}")
    print(f"Saved PNG:  {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
