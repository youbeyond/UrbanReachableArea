from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio

from compute_city23_population_weighted_shape import dijkstra_window_heap


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"

CITY_ID = 23
MAX_COST = 900.0
CLUSTER_COLORS = ["#cf3c2c", "#3569b8", "#1d9154", "#8c56c5", "#ef8a23", "#4db7b3"]

CLUSTER_STAGE_JSON = ROOT / "city_23_fullpoint_radial_cluster_stage.json"
SUMMARY_JSON = ROOT / "city_23_fullpoint_radial_clusters.json"
PARTITION_TIF = ROOT / "city_23_fullpoint_radial_partitions.tif"
MAP_PNG = ROOT / "city_23_fullpoint_radial_medoids_map.png"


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
    if not CLUSTER_STAGE_JSON.exists():
        raise RuntimeError(f"Cluster stage summary not found: {CLUSTER_STAGE_JSON}")
    if not PARTITION_TIF.exists():
        raise RuntimeError(f"Partition raster not found: {PARTITION_TIF}")

    summary = json.loads(CLUSTER_STAGE_JSON.read_text(encoding="utf-8"))

    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_bounds = src.bounds

    with rasterio.open(PARTITION_TIF) as src:
        partition = src.read(1)

    boundary = gpd.read_file(BOUNDARY_PATH)
    boundary_city = boundary[boundary["ORIG_FID"] == CITY_ID].copy()
    if boundary_city.empty:
        raise RuntimeError(f"Boundary for ORIG_FID={CITY_ID} not found.")
    if boundary_city.crs != raster_crs:
        boundary_city = boundary_city.to_crs(raster_crs)
    city_geom = boundary_city.iloc[0].geometry

    pixel_size_m = abs(transform.a)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1
    padded = np.pad(resistance, radius_cells, mode="constant", constant_values=np.nan)

    medoid_shapes = []
    for cluster in summary["clusters"]:
        cluster_id = int(cluster["cluster_id"])
        medoid_row = int(cluster["medoid_row"])
        medoid_col = int(cluster["medoid_col"])
        medoid_x = float(cluster["medoid_x"])
        medoid_y = float(cluster["medoid_y"])
        width_m = float(cluster["bbox_width_km"]) * 1000.0
        height_m = float(cluster["bbox_height_km"]) * 1000.0

        medoid_window = padded[medoid_row : medoid_row + kernel_size, medoid_col : medoid_col + kernel_size]
        medoid_mask = dijkstra_window_heap(medoid_window, radius_cells, radius_cells, MAX_COST)
        medoid_segments = contour_segments(medoid_mask, pixel_size_m)
        medoid_shapes.append((cluster_id, medoid_x, medoid_y, medoid_segments, width_m, height_m))

    city_outline = gpd.GeoSeries([city_geom], crs=raster_crs)
    n_clusters = len(summary["clusters"])
    cmap = ListedColormap(CLUSTER_COLORS[:n_clusters])
    masked_labels = np.ma.masked_where(partition < 0, partition)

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
    for cluster in summary["clusters"]:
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

    summary["outputs"]["summary_json"] = str(SUMMARY_JSON)
    summary["outputs"]["map_png"] = str(MAP_PNG)
    summary["visualization"] = {
        "display_note": "Each medoid reachable shape was enlarged for readability while remaining centered on its geographic medoid origin.",
        "color_count": n_clusters,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved final summary: {SUMMARY_JSON}")
    print(f"Saved map:           {MAP_PNG}")


if __name__ == "__main__":
    main()
