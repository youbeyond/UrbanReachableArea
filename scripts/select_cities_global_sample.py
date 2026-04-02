from __future__ import annotations

import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = ROOT / "results_2021_filtered.xlsx"
WORLD_PATH = (
    ROOT
    / "py314_green_ratio"
    / "Lib"
    / "site-packages"
    / "pyogrio"
    / "tests"
    / "fixtures"
    / "naturalearth_lowres"
    / "naturalearth_lowres.shp"
)
OUTPUT_DIR = ROOT / "output" / "city_selection"
CSV_PATH = OUTPUT_DIR / "selected_72_cities.csv"
PNG_PATH = OUTPUT_DIR / "selected_72_cities_map.png"
SUMMARY_PATH = OUTPUT_DIR / "selection_summary.txt"

NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "docrel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
INCOME_ORDER = [
    "Low income",
    "Lower middle income",
    "Upper middle income",
    "High income",
]
MIN_DISTANCE_KM = 450.0
TARGET_N = 72
TARGET_INCOME_MIN = {
    "Low income": 10,
    "Lower middle income": 20,
    "Upper middle income": 20,
    "High income": 20,
}
TARGET_COUNTRY_MIN = {
    "United States of America": 3,
    "China": 3,
}
CITY_ALIAS = {
    ("Madagascar", "Analamanga"): "Antananarivo",
    ("Democratic Republic of the Congo", "Makala"): "Kinshasa",
    ("South Africa", "Elsiesriver"): "Cape Town",
    ("Senegal", "Pikine"): "Dakar",
    ("Ethiopia", "Kirkos"): "Addis Ababa",
    ("Egypt", "Al Khalifa"): "Cairo",
    ("Nigeria", "Alimosho"): "Lagos",
    ("Turkey", "Bagcilar"): "Istanbul",
    ("Mongolia", "Bayangol"): "Ulaanbaatar",
    ("Japan", "Suginamiku"): "Tokyo",
    ("Indonesia", "Kota Adm. Jakarta Timur"): "Jakarta",
    ("India", "South East"): "Delhi",
    ("Philippines", "National"): "Manila",
    ("Thailand", "Ratthewi"): "Bangkok",
    ("Greece", "Attikis"): "Athens",
    ("United Kingdom", "Greater Manchest"): "Manchester",
    ("Panama", "San Miguelito"): "Panama City",
    ("Cuba", "Diez De Octubre"): "Havana",
    ("Barbados", "Saint Michael"): "Bridgetown",
    ("Guatemala", "Guatemala"): "Guatemala City",
    ("Mexico", "Gustavo A. Madero"): "Mexico City",
    ("Australia", "Stonnington"): "Melbourne",
    ("Australia", "Parramatta"): "Sydney",
    ("Bolivia", "Andres Ibañez"): "Santa Cruz de la Sierra",
    ("Argentina", "Tres de Febrero"): "Buenos Aires",
    ("Sweden", "Solna"): "Stockholm",
}
CITY_ID_ALIAS = {
    "16": "Beijing",
    "186": "Shanghai",
    "201": "Taoyuan",
    "248": "Melbourne",
    "252": "Sydney",
    "254": "Brisbane",
    "308": "Ouagadougou",
    "349": "Cairo",
    "352": "Addis Ababa",
    "395": "Berlin",
    "402": "Port-au-Prince",
    "419": "Delhi",
    "490": "Kingston",
    "526": "Nairobi",
    "537": "Beirut",
    "544": "Antananarivo",
    "556": "Bamako",
    "570": "Lagos",
    "582": "Karachi",
    "593": "Manila",
    "603": "Porto",
    "688": "Damascus",
    "690": "Dar es Salaam",
    "712": "Kampala",
    "734": "London",
    "757": "Ho Chi Minh City",
    "777": "Los Angeles",
    "834": "Chicago",
    "914": "New York",
    "968": "Houston",
    "970": "Dallas",
    "1001": "Seattle",
    "1230": "Vientiane",
    "1286": "Paramaribo",
}


def parse_xlsx(path: Path) -> pd.DataFrame:
    def cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
        cell_type = cell.attrib.get("t")
        value_node = cell.find(f"{{{NS['main']}}}v")
        if cell_type == "s" and value_node is not None and value_node.text is not None:
            return shared_strings[int(value_node.text)]
        if cell_type == "inlineStr":
            text_node = cell.find(f"{{{NS['main']}}}is/{{{NS['main']}}}t")
            return text_node.text if text_node is not None and text_node.text is not None else ""
        return value_node.text if value_node is not None and value_node.text is not None else ""

    with zipfile.ZipFile(path) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", NS):
                shared_strings.append("".join((t.text or "") for t in si.iterfind(".//main:t", NS)))

        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall("rel:Relationship", NS)}
        sheet = workbook.find("main:sheets/main:sheet", NS)
        if sheet is None:
            raise ValueError("Workbook does not contain any sheets.")
        rel_id = sheet.attrib[f"{{{NS['docrel']}}}id"]
        target = "xl/" + rel_map[rel_id].lstrip("/")
        worksheet = ET.fromstring(zf.read(target))
        rows = worksheet.find("main:sheetData", NS).findall("main:row", NS)

        headers_by_col: dict[str, str] = {}
        ordered_cols: list[str] = []
        records: list[dict[str, str]] = []

        for row_index, row in enumerate(rows):
            cell_map: dict[str, str] = {}
            for cell in row.findall("main:c", NS):
                ref = cell.attrib.get("r", "")
                match = re.match(r"([A-Z]+)", ref)
                if not match:
                    continue
                col = match.group(1)
                cell_map[col] = cell_value(cell, shared_strings)

            if row_index == 0:
                headers_by_col = dict(cell_map)
                ordered_cols = sorted(headers_by_col, key=lambda value: (len(value), value))
                continue

            record = {headers_by_col[col]: cell_map.get(col, "") for col in ordered_cols}
            records.append(record)

    return pd.DataFrame(records)


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    radius_km = 6371.0088
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def canonical_city_name(row: pd.Series) -> str:
    raw_name = str(row.get("name", "")).strip()
    if raw_name and raw_name.lower() != "name unknown":
        return raw_name
    return str(row.get("city_name", "")).strip()


def normalize_label(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def clean_city_candidate(value: str) -> str:
    value = normalize_label(value)
    if not value:
        return ""
    value = re.sub(r"\s*\((?:C|A|R|City|Municipality|Region)\)\s*$", "", value).strip()
    value = value.replace("City of ", "").strip()
    value = re.sub(r"\s*\(City\)\s*$", "", value).strip()
    return value


def candidate_penalty(value: str) -> int:
    lower = value.lower()
    penalty = 0
    generic_phrases = [
        "name unknown",
        "administrative unit not available",
        "area without administration",
        "district",
        "county",
        "division",
        "region",
        "municipality",
        "metropolitan",
        "township",
        "province",
        "regional",
        "city council",
        "capital region",
        "metropolitan city",
    ]
    for phrase in generic_phrases:
        if phrase in lower:
            penalty += 3
    if lower in {"national", "south east", "north", "south", "east", "west"}:
        penalty += 5
    if any(token in lower.split() for token in ["east", "west", "north", "south", "central", "greater"]):
        penalty += 2
    return penalty


def study_city_name(row: pd.Series) -> str:
    city_id = str(row.get("city_id", "")).strip()
    if city_id in CITY_ID_ALIAS:
        return CITY_ID_ALIAS[city_id]

    base = normalize_label(canonical_city_name(row))
    country = normalize_label(str(row.get("country", "")))
    alias = CITY_ALIAS.get((country, base))
    if alias:
        return alias

    candidates = [
        clean_city_candidate(str(row.get("name", ""))),
        clean_city_candidate(str(row.get("city_name", ""))),
        clean_city_candidate(str(row.get("adm_name", ""))),
    ]
    candidates = [candidate for candidate in candidates if candidate]
    if not candidates:
        return base

    scored = sorted(
        ((candidate_penalty(candidate), len(candidate), idx, candidate) for idx, candidate in enumerate(candidates)),
        key=lambda item: (item[0], item[1], item[2]),
    )
    return scored[0][3]


def assign_continents(df: pd.DataFrame) -> pd.DataFrame:
    world = gpd.read_file(WORLD_PATH)[["continent", "name", "geometry"]].rename(columns={"name": "country_shape"})
    points = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, world, how="left", predicate="within")

    missing_mask = joined["continent"].isna()
    if missing_mask.any():
        world_metric = world.to_crs("EPSG:3857")
        missing_metric = gpd.GeoDataFrame(
            joined.loc[missing_mask].drop(columns=["index_right", "continent", "country_shape"], errors="ignore"),
            geometry=gpd.points_from_xy(joined.loc[missing_mask, "longitude"], joined.loc[missing_mask, "latitude"]),
            crs="EPSG:4326",
        ).to_crs("EPSG:3857")
        nearest = gpd.sjoin_nearest(
            missing_metric,
            world_metric,
            how="left",
            distance_col="distance_m",
        )
        joined.loc[missing_mask, "continent"] = nearest["continent"].values
        joined.loc[missing_mask, "country_shape"] = nearest["country_shape"].values

    joined["continent"] = joined["continent"].fillna("Unknown")
    joined["country_shape"] = joined["country_shape"].fillna("")
    return pd.DataFrame(joined.drop(columns="geometry"))


def build_quotas(df: pd.DataFrame, target_n: int) -> dict[str, int]:
    counts = df["continent"].value_counts()
    continents = list(counts.index)
    raw = {continent: math.sqrt(counts[continent]) for continent in continents}
    total = sum(raw.values())
    quotas = {continent: max(5, int(math.floor(target_n * raw_value / total))) for continent, raw_value in raw.items()}

    while sum(quotas.values()) > target_n:
        reducible = [c for c in continents if quotas[c] > 5]
        if not reducible:
            break
        target = max(reducible, key=lambda c: quotas[c] - target_n * raw[c] / total)
        quotas[target] -= 1

    while sum(quotas.values()) < target_n:
        target = min(continents, key=lambda c: quotas[c] / raw[c])
        quotas[target] += 1

    return quotas


def min_distance_to_selected(candidate: pd.Series, selected: list[pd.Series]) -> float:
    if not selected:
        return float("inf")
    return min(
        haversine_km(candidate["longitude"], candidate["latitude"], chosen["longitude"], chosen["latitude"])
        for chosen in selected
    )


def choose_seed_for_income(candidates: pd.DataFrame, selected: list[pd.Series], continent_slots: dict[str, int]) -> int:
    best_idx = -1
    best_score = -1.0
    for idx, row in candidates.iterrows():
        if continent_slots.get(row["continent"], 0) <= 0:
            continue
        distance = min_distance_to_selected(row, selected)
        if distance < MIN_DISTANCE_KM:
            continue
        population_score = math.log1p(row["total_population"])
        continent_bonus = 1.0 / (1 + sum(chosen["continent"] == row["continent"] for chosen in selected))
        score = population_score + 0.8 * continent_bonus
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def choose_next_city(
    candidates: pd.DataFrame,
    selected: list[pd.Series],
    continent_slots: dict[str, int],
    income_needs: dict[str, int] | None = None,
    country_needs: dict[str, int] | None = None,
) -> int:
    if candidates.empty:
        return -1

    income_counts = pd.Series([row["Income_group"] for row in selected]).value_counts() if selected else pd.Series(dtype=int)
    country_counts = pd.Series([row["country"] for row in selected]).value_counts() if selected else pd.Series(dtype=int)
    best_idx = -1
    best_score = -1.0
    for idx, row in candidates.iterrows():
        if continent_slots.get(row["continent"], 0) <= 0:
            continue
        distance = min_distance_to_selected(row, selected)
        if distance < MIN_DISTANCE_KM:
            continue

        pop_score = math.log1p(row["total_population"])
        pop_score = pop_score / 20.0
        distance_score = min(distance, 6000.0) / 6000.0
        income_bonus = 1.0 / (1 + income_counts.get(row["Income_group"], 0))
        country_bonus = 0.25 if all(row["country"] != chosen["country"] for chosen in selected) else 0.0
        if income_needs:
            income_bonus += 1.8 if income_counts.get(row["Income_group"], 0) < income_needs.get(row["Income_group"], 0) else 0.0
        if country_needs:
            country_bonus += 2.0 if country_counts.get(row["country"], 0) < country_needs.get(row["country"], 0) else 0.0
        score = 0.45 * pop_score + 0.30 * distance_score + 0.20 * income_bonus + country_bonus
        if score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def select_cities(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["display_name"] = df.apply(canonical_city_name, axis=1)
    df["study_city"] = df.apply(study_city_name, axis=1)
    df = df[
        df["Income_group"].isin(INCOME_ORDER)
        & df["continent"].ne("Unknown")
        & df["display_name"].ne("")
        & df["study_city"].ne("")
        & df["longitude"].notna()
        & df["latitude"].notna()
        & df["total_population"].notna()
    ].copy()

    df = df.sort_values(["total_population", "Composite_Index_norm"], ascending=[False, False]).reset_index(drop=True)

    continent_slots = build_quotas(df, TARGET_N)
    selected: list[pd.Series] = []
    selected_keys: set[tuple[str, str]] = set()
    income_counts: dict[str, int] = {group: 0 for group in INCOME_ORDER}
    country_counts: dict[str, int] = {country: 0 for country in TARGET_COUNTRY_MIN}

    def add_row(row: pd.Series) -> None:
        selected.append(row)
        selected_keys.add((row["study_city"], row["country"]))
        continent_slots[row["continent"]] -= 1
        income_counts[row["Income_group"]] = income_counts.get(row["Income_group"], 0) + 1
        if row["country"] in country_counts:
            country_counts[row["country"]] += 1

    scarcity_order = sorted(INCOME_ORDER, key=lambda group: len(df[df["Income_group"] == group]))
    for income_group in scarcity_order:
        subset = df[df["Income_group"] == income_group]
        chosen_idx = choose_seed_for_income(subset, selected, continent_slots)
        if chosen_idx == -1:
            continue
        row = df.loc[chosen_idx]
        key = (row["study_city"], row["country"])
        if key in selected_keys:
            continue
        add_row(row)

    for country, target_min in TARGET_COUNTRY_MIN.items():
        while country_counts.get(country, 0) < target_min:
            remaining = df[
                df["country"].eq(country)
                & ~df.apply(lambda row: (row["study_city"], row["country"]) in selected_keys, axis=1)
                & df["continent"].map(continent_slots).fillna(0).gt(0)
            ]
            chosen_idx = choose_next_city(remaining, selected, continent_slots, TARGET_INCOME_MIN, TARGET_COUNTRY_MIN)
            if chosen_idx == -1:
                break
            add_row(df.loc[chosen_idx])

    for income_group, target_min in TARGET_INCOME_MIN.items():
        while income_counts.get(income_group, 0) < target_min:
            remaining = df[
                df["Income_group"].eq(income_group)
                & ~df.apply(lambda row: (row["study_city"], row["country"]) in selected_keys, axis=1)
                & df["continent"].map(continent_slots).fillna(0).gt(0)
            ]
            chosen_idx = choose_next_city(remaining, selected, continent_slots, TARGET_INCOME_MIN, TARGET_COUNTRY_MIN)
            if chosen_idx == -1:
                break
            add_row(df.loc[chosen_idx])

    while len(selected) < TARGET_N:
        remaining = df[
            ~df.apply(lambda row: (row["study_city"], row["country"]) in selected_keys, axis=1)
            & df["continent"].map(continent_slots).fillna(0).gt(0)
        ]
        chosen_idx = choose_next_city(remaining, selected, continent_slots, TARGET_INCOME_MIN, TARGET_COUNTRY_MIN)
        if chosen_idx == -1:
            if MIN_DISTANCE_KM <= 250:
                break
            raise RuntimeError("Selection stalled before reaching target size.")
        row = df.loc[chosen_idx]
        add_row(row)

    result = pd.DataFrame(selected).copy()
    result["nearest_selected_km"] = [
        min(
            [
                haversine_km(row["longitude"], row["latitude"], other["longitude"], other["latitude"])
                for j, other in result.iterrows()
                if j != i
            ]
            or [float("inf")]
        )
        for i, row in result.iterrows()
    ]
    result["selection_rank"] = range(1, len(result) + 1)
    for (country, display_name), alias in CITY_ALIAS.items():
        mask = result["country"].astype(str).str.contains(re.escape(country), regex=True) & result[
            "display_name"
        ].astype(str).str.contains(re.escape(display_name), regex=True)
        result.loc[mask, "study_city"] = alias
    return result.sort_values(["continent", "total_population"], ascending=[True, False]).reset_index(drop=True)


def draw_map(selected: pd.DataFrame) -> None:
    world = gpd.read_file(WORLD_PATH)
    fig, ax = plt.subplots(figsize=(16, 8), dpi=220)
    ax.set_facecolor("#f4f7fb")
    world.plot(ax=ax, color="#e6ebf2", edgecolor="#8fa1b3", linewidth=0.4)

    palette = {
        "Low income": "#b23a48",
        "Lower middle income": "#e28f2d",
        "Upper middle income": "#2b7a78",
        "High income": "#275dad",
    }

    for income_group in INCOME_ORDER:
        subset = selected[selected["Income_group"] == income_group]
        ax.scatter(
            subset["longitude"],
            subset["latitude"],
            s=16 + 36 * (subset["total_population"].rank(pct=True)),
            c=palette[income_group],
            label=income_group,
            alpha=0.9,
            edgecolors="#102030",
            linewidths=0.25,
            zorder=3,
        )

    top_labels = selected.nlargest(18, "total_population")
    for _, row in top_labels.iterrows():
        ax.text(
            row["longitude"] + 2.0,
            row["latitude"] + 1.2,
            row["study_city"],
            fontsize=7,
            color="#1b1f24",
            zorder=4,
        )

    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xticks(range(-150, 181, 30))
    ax.set_yticks(range(-60, 91, 15))
    ax.grid(color="#c7d3df", linewidth=0.4, alpha=0.7)
    ax.set_title(f"Selected {TARGET_N} Cities from results_2021_filtered.xlsx", fontsize=16, pad=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Income group", loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(PNG_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = parse_xlsx(XLSX_PATH)
    for column in ["longitude", "latitude", "total_population", "Composite_Index_norm"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["Income_group"] = df["Income_group"].astype(str).str.strip()
    df["country"] = df["country"].astype(str).str.strip()
    df["city_name"] = df["city_name"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()

    enriched = assign_continents(df)
    selected = select_cities(enriched)
    selected[
        [
            "selection_rank",
            "study_city",
            "display_name",
            "city_name",
            "country",
            "continent",
            "Income_group",
            "total_population",
            "longitude",
            "latitude",
            "nearest_selected_km",
            "city_id",
            "Composite_Index_norm",
        ]
    ].to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    draw_map(selected)

    summary_lines = [
        f"Selected cities: {len(selected)}",
        f"Minimum distance threshold: {MIN_DISTANCE_KM:.0f} km",
        f"Target sample size: {TARGET_N}",
        "",
        "By continent:",
        selected["continent"].value_counts().sort_index().to_string(),
        "",
        "By income group:",
        selected["Income_group"].value_counts().reindex(INCOME_ORDER).fillna(0).astype(int).to_string(),
    ]
    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nSaved CSV: {CSV_PATH}")
    print(f"Saved map: {PNG_PATH}")


if __name__ == "__main__":
    main()
