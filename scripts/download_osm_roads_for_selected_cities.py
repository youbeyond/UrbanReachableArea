from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import requests
from rasterio.warp import transform_bounds
from shapely.geometry import LineString


ROOT = Path(__file__).resolve().parents[1]
SELECTION_CSV = ROOT / "output" / "city_selection" / "selected_representative_cities_balanced_85.csv"
MERGED_DIR = ROOT / "merged_files"
OUTPUT_DIR = ROOT / "output" / "osm_roads_selected_cities"
SUMMARY_PATH = OUTPUT_DIR / "download_summary.csv"
OSM_MAP_API = "https://api.openstreetmap.org/api/0.6/map"
REQUEST_TIMEOUT = 180
PAUSE_SECONDS = 1.0
MAX_TILE_SIZE_DEG = 0.08
MIN_TILE_SIZE_DEG = 0.005
MAX_RETRIES = 6


def bbox_from_tif(tif_path: Path) -> tuple[float, float, float, float]:
    with rasterio.open(tif_path) as src:
        left, bottom, right, top = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
    return left, bottom, right, top


def split_bbox(west: float, south: float, east: float, north: float, max_tile_size_deg: float = MAX_TILE_SIZE_DEG) -> list[tuple[float, float, float, float]]:
    lon_steps = max(1, int((east - west) / max_tile_size_deg) + 1)
    lat_steps = max(1, int((north - south) / max_tile_size_deg) + 1)
    lon_edges = [west + (east - west) * i / lon_steps for i in range(lon_steps + 1)]
    lat_edges = [south + (north - south) * j / lat_steps for j in range(lat_steps + 1)]
    return [(lon_edges[i], lat_edges[j], lon_edges[i + 1], lat_edges[j + 1]) for i in range(lon_steps) for j in range(lat_steps)]


def fetch_tile_xml(west: float, south: float, east: float, north: float) -> bytes:
    params = {"bbox": f"{west:.7f},{south:.7f},{east:.7f},{north:.7f}"}
    for attempt in range(MAX_RETRIES):
        response = requests.get(OSM_MAP_API, params=params, timeout=REQUEST_TIMEOUT)
        if response.status_code == 400 and "too many nodes" in response.text.lower():
            raise ValueError("too_many_nodes")
        if response.status_code in {429, 509} or response.status_code >= 500:
            wait_seconds = min(60, 5 * (attempt + 1))
            time.sleep(wait_seconds)
            continue
        response.raise_for_status()
        return response.content
    raise RuntimeError(f"Tile request failed after retries: {params['bbox']}")


def fetch_bbox_xmls(west: float, south: float, east: float, north: float) -> list[bytes]:
    xml_docs = []
    stack = split_bbox(west, south, east, north)
    while stack:
        tile_west, tile_south, tile_east, tile_north = stack.pop(0)
        try:
            xml_docs.append(fetch_tile_xml(tile_west, tile_south, tile_east, tile_north))
            time.sleep(PAUSE_SECONDS)
        except ValueError as exc:
            if str(exc) != "too_many_nodes":
                raise
            if max(tile_east - tile_west, tile_north - tile_south) <= MIN_TILE_SIZE_DEG:
                raise RuntimeError(f"Tile still exceeds node limit at minimum size: {(tile_west, tile_south, tile_east, tile_north)}")
            mid_x = (tile_west + tile_east) / 2
            mid_y = (tile_south + tile_north) / 2
            stack = [
                (tile_west, tile_south, mid_x, mid_y),
                (mid_x, tile_south, tile_east, mid_y),
                (tile_west, mid_y, mid_x, tile_north),
                (mid_x, mid_y, tile_east, tile_north),
            ] + stack
    return xml_docs


def xml_docs_to_gdf(xml_docs: list[bytes], city_id: str, study_city: str, country: str) -> gpd.GeoDataFrame:
    nodes: dict[str, tuple[float, float]] = {}
    way_records: dict[str, dict] = {}

    for xml_doc in xml_docs:
        root = ET.fromstring(xml_doc)
        for node in root.findall("node"):
            nodes[node.attrib["id"]] = (float(node.attrib["lon"]), float(node.attrib["lat"]))

        for way in root.findall("way"):
            tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
            if "highway" not in tags:
                continue
            way_id = way.attrib["id"]
            if way_id in way_records:
                continue
            node_refs = [nd.attrib["ref"] for nd in way.findall("nd")]
            coords = [nodes[node_id] for node_id in node_refs if node_id in nodes]
            if len(coords) < 2:
                continue
            way_records[way_id] = {
                "city_id": city_id,
                "study_city": study_city,
                "country": country,
                "osm_way_id": way_id,
                "highway": tags.get("highway", ""),
                "name": tags.get("name", ""),
                "oneway": tags.get("oneway", ""),
                "lanes": tags.get("lanes", ""),
                "maxspeed": tags.get("maxspeed", ""),
                "geometry": LineString(coords),
            }

    records = list(way_records.values())
    if not records:
        return gpd.GeoDataFrame(
            columns=["city_id", "study_city", "country", "osm_way_id", "highway", "name", "oneway", "lanes", "maxspeed", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(SELECTION_CSV, dtype={"city_id": str})
    selection["tif_path"] = selection["city_id"].map(lambda city_id: str(MERGED_DIR / f"city_{city_id}.tif"))
    selection["bbox_area_hint"] = selection["city_id"].map(
        lambda city_id: _bbox_area_hint(MERGED_DIR / f"city_{city_id}.tif")
    )
    selection = selection.sort_values(["bbox_area_hint", "city_id"]).reset_index(drop=True)
    summary_rows = []

    for idx, row in selection.iterrows():
        city_id = row["city_id"]
        tif_path = MERGED_DIR / f"city_{city_id}.tif"
        output_geojson = OUTPUT_DIR / f"city_{city_id}_roads.geojson"

        if not tif_path.exists():
            summary_rows.append({"city_id": city_id, "study_city": row["study_city"], "status": "missing_tif", "road_count": 0})
            pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
            continue

        if output_geojson.exists():
            try:
                gdf_existing = gpd.read_file(output_geojson)
                summary_rows.append({"city_id": city_id, "study_city": row["study_city"], "status": "exists", "road_count": len(gdf_existing)})
            except Exception:  # noqa: BLE001
                summary_rows.append({"city_id": city_id, "study_city": row["study_city"], "status": "exists_unreadable", "road_count": -1})
            pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
            continue

        west, south, east, north = bbox_from_tif(tif_path)
        try:
            xml_docs = fetch_bbox_xmls(west, south, east, north)
            gdf = xml_docs_to_gdf(xml_docs, city_id, row["study_city"], row["country"])
            gdf.to_file(output_geojson, driver="GeoJSON")
            summary_rows.append({"city_id": city_id, "study_city": row["study_city"], "status": "downloaded", "road_count": len(gdf)})
        except Exception as exc:  # noqa: BLE001
            summary_rows.append({"city_id": city_id, "study_city": row["study_city"], "status": f"error: {exc}", "road_count": 0})

        print(f"[{idx + 1}/{len(selection)}] city_{city_id} {row['study_city']}")
        pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

    pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"Saved summary: {SUMMARY_PATH}")


def _bbox_area_hint(tif_path: Path) -> float:
    if not tif_path.exists():
        return float("inf")
    west, south, east, north = bbox_from_tif(tif_path)
    return max(east - west, 0) * max(north - south, 0)


if __name__ == "__main__":
    main()
