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

from compute_city23_population_weighted_shape import dijkstra_window_heap


ROOT = Path(r"F:\GlobalReachableArea")
BOUNDARY_PATH = ROOT / "urban_boundary" / "urban_boundary_merge.shp"
RESISTANCE_PATH = ROOT / "merged_files" / "city_23.tif"
FEATURES_NPZ = ROOT / "city_23_fullpoint_radial_features.npz"
PARTITION_TIF = ROOT / "city_23_fullpoint_radial_partitions.tif"

CITY_ID = 23
MAX_COST = 900.0
CLUSTER_COLORS = ["#cf3c2c", "#3569b8", "#1d9154", "#8c56c5", "#ef8a23", "#4db7b3"]

KMEANS_SHAPE_MEDOID_PNG = ROOT / "city_23_minibatchkmeans_shape_medoids_map.png"
FULLCITY_SHAPE_MEDOID_PNG = ROOT / "city_23_fullcity_shape_medoid_map.png"
SUMMARY_JSON = ROOT / "city_23_shape_medoid_comparison.json"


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


def build_boundary_mask(resistance: np.ndarray, transform, raster_crs, raster_shape) -> tuple[np.ndarray, object]:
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
    return valid_mask, city_geom


def shape_feature_matrix(data: np.lib.npyio.NpzFile) -> np.ndarray:
    area_m2 = data["area_m2"].astype(np.float32)
    radial_var = data["radial_var"].astype(np.float32)
    axis_ratio = data["axis_ratio"].astype(np.float32)
    orient_cos2 = data["orient_cos2"].astype(np.float32)
    orient_sin2 = data["orient_sin2"].astype(np.float32)
    centroid_x_norm = data["centroid_x_norm"].astype(np.float32)
    centroid_y_norm = data["centroid_y_norm"].astype(np.float32)
    sector_var = data["sector_var"].astype(np.float32)

    return np.column_stack(
        [
            np.log(np.maximum(area_m2, 1.0)),
            np.log1p(np.maximum(radial_var, 0.0)),
            axis_ratio,
            orient_cos2,
            orient_sin2,
            centroid_x_norm,
            centroid_y_norm,
            sector_var,
        ]
    ).astype(np.float32)


def select_medoid(member_idx: np.ndarray, features: np.ndarray) -> int:
    member_features = features[member_idx]
    centroid = member_features.mean(axis=0)
    dist = np.sum((member_features - centroid) ** 2, axis=1)
    return int(member_idx[int(np.argmin(dist))])


def make_shape_segments(
    padded: np.ndarray,
    row: int,
    col: int,
    radius_cells: int,
    kernel_size: int,
    pixel_size_m: float,
) -> list[np.ndarray]:
    window = padded[row : row + kernel_size, col : col + kernel_size]
    mask = dijkstra_window_heap(window, radius_cells, radius_cells, MAX_COST)
    return contour_segments(mask, pixel_size_m)


def main() -> None:
    with rasterio.open(RESISTANCE_PATH) as src:
        resistance = src.read(1).astype(np.float32)
        transform = src.transform
        raster_crs = src.crs
        raster_shape = src.shape
        raster_bounds = src.bounds

    valid_mask, city_geom = build_boundary_mask(resistance, transform, raster_crs, raster_shape)
    origin_rows, origin_cols = np.where(valid_mask)
    n_points = origin_rows.size
    if n_points == 0:
        raise RuntimeError("No valid origins inside the city boundary.")

    data = np.load(FEATURES_NPZ)
    if int(data["n_points"]) != n_points:
        raise RuntimeError("Feature checkpoint does not match current boundary mask.")

    features = shape_feature_matrix(data)
    eq_radius_m = data["eq_radius_m"].astype(np.float32)
    radial_var = data["radial_var"].astype(np.float32)
    axis_ratio = data["axis_ratio"].astype(np.float32)

    origin_x = transform.c + (origin_cols + 0.5) * transform.a
    origin_y = transform.f + (origin_rows + 0.5) * transform.e

    with rasterio.open(PARTITION_TIF) as src:
        partition = src.read(1)
    labels = partition[origin_rows, origin_cols].astype(np.int16)
    n_clusters = int(labels.max()) + 1

    pixel_size_m = abs(transform.a)
    min_step_cost = float(np.nanmin(resistance[np.isfinite(resistance) & (resistance > 0)]))
    radius_cells = int(math.ceil(MAX_COST / min_step_cost)) + 2
    kernel_size = radius_cells * 2 + 1
    padded = np.pad(resistance, radius_cells, mode="constant", constant_values=np.nan)

    city_outline = gpd.GeoSeries([city_geom], crs=raster_crs)

    shape_medoid_clusters = []
    for cluster_id in range(n_clusters):
        member_idx = np.where(labels == cluster_id)[0]
        medoid_idx = select_medoid(member_idx, features)
        medoid_row = int(origin_rows[medoid_idx])
        medoid_col = int(origin_cols[medoid_idx])
        medoid_x = float(origin_x[medoid_idx])
        medoid_y = float(origin_y[medoid_idx])
        segments = make_shape_segments(padded, medoid_row, medoid_col, radius_cells, kernel_size, pixel_size_m)

        cluster_mask = partition == cluster_id
        rows, cols = np.where(cluster_mask)
        left = transform.c + int(cols.min()) * transform.a
        right = transform.c + (int(cols.max()) + 1) * transform.a
        top = transform.f + int(rows.min()) * transform.e
        bottom = transform.f + (int(rows.max()) + 1) * transform.e
        width_m = right - left
        height_m = top - bottom

        shape_medoid_clusters.append(
            {
                "cluster_id": cluster_id,
                "cell_count": int(member_idx.size),
                "cell_share": float(member_idx.size / n_points),
                "shape_medoid_idx": medoid_idx,
                "shape_medoid_row": medoid_row,
                "shape_medoid_col": medoid_col,
                "shape_medoid_x": medoid_x,
                "shape_medoid_y": medoid_y,
                "shape_medoid_eq_radius_km": float(eq_radius_m[medoid_idx] / 1000.0),
                "shape_medoid_radial_std_km": math.sqrt(max(float(radial_var[medoid_idx]), 0.0)) / 1000.0,
                "shape_medoid_axis_ratio": float(axis_ratio[medoid_idx]),
                "bbox_width_km": width_m / 1000.0,
                "bbox_height_km": height_m / 1000.0,
                "_segments": segments,
            }
        )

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

    for cluster in shape_medoid_clusters:
        cid = int(cluster["cluster_id"])
        color = CLUSTER_COLORS[cid]
        segments = cluster["_segments"]
        if segments:
            seg_arr = np.vstack(segments)
            base_w = float(np.ptp(seg_arr[:, 0]))
            base_h = float(np.ptp(seg_arr[:, 1]))
            if base_w > 0.0 and base_h > 0.0:
                scale = 0.32 * min(cluster["bbox_width_km"] * 1000.0 / base_w, cluster["bbox_height_km"] * 1000.0 / base_h)
                scale = float(np.clip(scale, 1.8, 5.5))
            else:
                scale = 2.5
            plot_segments_scaled(ax, segments, cluster["shape_medoid_x"], cluster["shape_medoid_y"], scale, color="black", linewidth=1.5, alpha=0.95)
            plot_segments_scaled(ax, segments, cluster["shape_medoid_x"], cluster["shape_medoid_y"], scale, color=color, linewidth=0.9, alpha=0.95)
        ax.scatter([cluster["shape_medoid_x"]], [cluster["shape_medoid_y"]], s=18, color="white", edgecolor="black", linewidth=0.7, zorder=5)
        ax.text(cluster["shape_medoid_x"], cluster["shape_medoid_y"], f" {cid + 1}", fontsize=9, weight="bold", va="center", ha="left", zorder=6)

    ax.set_xlim(raster_bounds.left - 500, raster_bounds.right + 500)
    ax.set_ylim(raster_bounds.bottom - 500, raster_bounds.top + 500)
    ax.set_title(
        "Fuzhou (city_23) MiniBatchKMeans shape medoids\n"
        "Cluster map is unchanged; medoids are selected using shape-only features",
        fontsize=12,
    )
    ax.set_xlabel(f"Easting ({raster_crs})")
    ax.set_ylabel(f"Northing ({raster_crs})")
    legend_handles = []
    legend_labels = []
    for cluster in shape_medoid_clusters:
        cid = int(cluster["cluster_id"])
        legend_handles.append(plt.Line2D([0], [0], color=CLUSTER_COLORS[cid], linewidth=6))
        legend_labels.append(
            f"{cid + 1}: share={cluster['cell_share']:.1%}, "
            f"shape r={cluster['shape_medoid_eq_radius_km']:.2f} km, "
            f"shape sqrt(var(r))={cluster['shape_medoid_radial_std_km']:.2f} km"
        )
    ax.legend(legend_handles, legend_labels, loc="lower left", fontsize=8, frameon=True, title="Shape medoids")
    fig.tight_layout()
    fig.savefig(KMEANS_SHAPE_MEDOID_PNG, bbox_inches="tight")
    plt.close(fig)

    fullcity_idx = select_medoid(np.arange(n_points, dtype=np.int32), features)
    fullcity_row = int(origin_rows[fullcity_idx])
    fullcity_col = int(origin_cols[fullcity_idx])
    fullcity_x = float(origin_x[fullcity_idx])
    fullcity_y = float(origin_y[fullcity_idx])
    fullcity_segments = make_shape_segments(padded, fullcity_row, fullcity_col, radius_cells, kernel_size, pixel_size_m)

    fig, ax = plt.subplots(figsize=(11, 10), dpi=220)
    city_outline.boundary.plot(ax=ax, color="black", linewidth=1.3)
    city_outline.plot(ax=ax, color="#dce8f5", alpha=0.35, edgecolor="none")
    if fullcity_segments:
        seg_arr = np.vstack(fullcity_segments)
        base_w = float(np.ptp(seg_arr[:, 0]))
        base_h = float(np.ptp(seg_arr[:, 1]))
        city_w = raster_bounds.right - raster_bounds.left
        city_h = raster_bounds.top - raster_bounds.bottom
        if base_w > 0.0 and base_h > 0.0:
            scale = 0.22 * min(city_w / base_w, city_h / base_h)
            scale = float(np.clip(scale, 4.0, 8.0))
        else:
            scale = 5.0
        plot_segments_scaled(ax, fullcity_segments, fullcity_x, fullcity_y, scale, color="black", linewidth=1.8, alpha=0.95)
        plot_segments_scaled(ax, fullcity_segments, fullcity_x, fullcity_y, scale, color="#d24b2a", linewidth=1.0, alpha=0.95)
    ax.scatter([fullcity_x], [fullcity_y], s=22, color="white", edgecolor="black", linewidth=0.8, zorder=5)
    ax.text(fullcity_x, fullcity_y, " Global", fontsize=10, weight="bold", va="center", ha="left", zorder=6)
    ax.set_xlim(raster_bounds.left - 500, raster_bounds.right + 500)
    ax.set_ylim(raster_bounds.bottom - 500, raster_bounds.top + 500)
    ax.set_title(
        "Fuzhou (city_23) full-city shape medoid\n"
        "One representative reachable shape selected from all valid origins using shape-only features",
        fontsize=12,
    )
    ax.set_xlabel(f"Easting ({raster_crs})")
    ax.set_ylabel(f"Northing ({raster_crs})")
    legend_handle = plt.Line2D([0], [0], color="#d24b2a", linewidth=6)
    legend_label = (
        f"full-city shape medoid: r={float(eq_radius_m[fullcity_idx] / 1000.0):.2f} km, "
        f"sqrt(var(r))={math.sqrt(max(float(radial_var[fullcity_idx]), 0.0)) / 1000.0:.2f} km"
    )
    ax.legend([legend_handle], [legend_label], loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(FULLCITY_SHAPE_MEDOID_PNG, bbox_inches="tight")
    plt.close(fig)

    for cluster in shape_medoid_clusters:
        cluster.pop("_segments")

    summary = {
        "city_id": CITY_ID,
        "shape_medoid_definition": "Nearest real origin to the centroid in shape-only feature space, excluding origin coordinates.",
        "feature_components_for_shape_medoid": [
            "log(area)",
            "log1p(radial_variance)",
            "axis_ratio",
            "orientation_cos2",
            "orientation_sin2",
            "centroid_x_norm",
            "centroid_y_norm",
            "sector_variance",
        ],
        "outputs": {
            "minibatchkmeans_shape_medoids_map": str(KMEANS_SHAPE_MEDOID_PNG),
            "fullcity_shape_medoid_map": str(FULLCITY_SHAPE_MEDOID_PNG),
            "summary_json": str(SUMMARY_JSON),
        },
        "minibatchkmeans_shape_medoids": shape_medoid_clusters,
        "fullcity_shape_medoid": {
            "shape_medoid_idx": int(fullcity_idx),
            "shape_medoid_row": fullcity_row,
            "shape_medoid_col": fullcity_col,
            "shape_medoid_x": fullcity_x,
            "shape_medoid_y": fullcity_y,
            "shape_medoid_eq_radius_km": float(eq_radius_m[fullcity_idx] / 1000.0),
            "shape_medoid_radial_std_km": math.sqrt(max(float(radial_var[fullcity_idx]), 0.0)) / 1000.0,
            "shape_medoid_axis_ratio": float(axis_ratio[fullcity_idx]),
        },
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
