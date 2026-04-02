from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.select_cities_global_sample import assign_continents, parse_xlsx


OUTPUT_DIR = ROOT / "output" / "city_selection"
CSV_PATH = OUTPUT_DIR / "selected_representative_cities_balanced_85.csv"
PNG_PATH = OUTPUT_DIR / "selected_representative_cities_balanced_85_map.png"
SUMMARY_PATH = OUTPUT_DIR / "selected_representative_cities_balanced_85_summary.txt"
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


CITY_ID_ALIAS = {
    "2": "Auckland",
    "3": "Abidjan",
    "16": "Beijing",
    "38": "Dongguan",
    "152": "Xi'an",
    "186": "Shanghai",
    "195": "Chengdu",
    "234": "Algiers",
    "237": "Luanda",
    "239": "Buenos Aires",
    "247": "Adelaide",
    "248": "Melbourne",
    "252": "Sydney",
    "254": "Brisbane",
    "256": "Vienna",
    "260": "Dhaka",
    "283": "Rio de Janeiro",
    "286": "Sao Paulo",
    "308": "Ouagadougou",
    "315": "Montreal",
    "318": "Toronto",
    "329": "Vancouver",
    "330": "Santiago",
    "332": "Bogota",
    "343": "Kinshasa",
    "346": "Quito",
    "347": "Guayaquil",
    "348": "Alexandria",
    "349": "Cairo",
    "352": "Addis Ababa",
    "373": "Paris",
    "395": "Berlin",
    "399": "Athens",
    "396": "Accra",
    "407": "Mumbai",
    "419": "Delhi",
    "423": "Bangalore",
    "438": "Kolkata",
    "443": "Jakarta",
    "444": "Bandung",
    "448": "Surabaya",
    "454": "Tehran",
    "474": "Milan",
    "480": "Rome",
    "498": "Osaka",
    "510": "Tokyo",
    "515": "Amman",
    "526": "Nairobi",
    "529": "Seoul",
    "537": "Beirut",
    "549": "Kuala Lumpur",
    "556": "Bamako",
    "561": "Casablanca",
    "567": "Amsterdam",
    "570": "Lagos",
    "582": "Karachi",
    "587": "Lahore",
    "590": "Asuncion",
    "592": "Lima",
    "593": "Manila",
    "600": "Warsaw",
    "606": "Lisbon",
    "610": "Bucharest",
    "611": "Saint Petersburg",
    "614": "Moscow",
    "651": "Riyadh",
    "656": "Singapore",
    "659": "Johannesburg",
    "663": "Cape Town",
    "666": "Barcelona",
    "669": "Madrid",
    "684": "Khartoum",
    "688": "Damascus",
    "690": "Dar es Salaam",
    "691": "Bangkok",
    "697": "Tunis",
    "700": "Istanbul",
    "712": "Kampala",
    "734": "London",
    "755": "Hanoi",
    "757": "Ho Chi Minh City",
    "309": "Yangon",
    "771": "Phoenix",
    "777": "Los Angeles",
    "798": "Miami",
    "834": "Chicago",
    "914": "New York",
    "936": "Philadelphia",
    "968": "Houston",
    "1014": "Mexico City",
    "1017": "Monterrey",
    "1023": "Guadalajara",
    "1172": "N'Djamena",
    "1313": "Dubai",
    "1316": "Sana'a",
}

REPRESENTATIVE_CITY_IDS = [
    "349",
    "348",
    "561",
    "234",
    "697",
    "570",
    "659",
    "663",
    "526",
    "352",
    "308",
    "690",
    "3",
    "343",
    "556",
    "684",
    "688",
    "712",
    "1172",
    "1316",
    "651",
    "1313",
    "454",
    "700",
    "656",
    "549",
    "443",
    "448",
    "593",
    "691",
    "757",
    "755",
    "260",
    "582",
    "587",
    "537",
    "515",
    "309",
    "396",
    "237",
    "419",
    "407",
    "438",
    "16",
    "186",
    "195",
    "152",
    "510",
    "498",
    "529",
    "734",
    "373",
    "480",
    "474",
    "669",
    "666",
    "395",
    "614",
    "611",
    "600",
    "610",
    "567",
    "399",
    "606",
    "914",
    "777",
    "834",
    "968",
    "798",
    "771",
    "318",
    "315",
    "1014",
    "286",
    "283",
    "332",
    "592",
    "330",
    "239",
    "346",
    "347",
    "590",
    "252",
    "248",
    "2",
]


def draw_map(selected: pd.DataFrame) -> None:
    import geopandas as gpd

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

    for income_group, color in palette.items():
        subset = selected[selected["Income_group"] == income_group]
        ax.scatter(
            subset["longitude"],
            subset["latitude"],
            s=20 + 36 * subset["total_population"].rank(pct=True),
            c=color,
            label=income_group,
            alpha=0.9,
            edgecolors="#102030",
            linewidths=0.25,
            zorder=3,
        )

    top_labels = selected.nlargest(24, "total_population")
    for _, row in top_labels.iterrows():
        ax.text(row["longitude"] + 1.8, row["latitude"] + 1.0, row["study_city"], fontsize=7, color="#1b1f24")

    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xticks(range(-150, 181, 30))
    ax.set_yticks(range(-60, 91, 15))
    ax.grid(color="#c7d3df", linewidth=0.4, alpha=0.7)
    ax.set_title("Representative Cities Selected from results_2021_filtered.xlsx", fontsize=16, pad=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(title="Income group", loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(PNG_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = parse_xlsx(ROOT / "results_2021_filtered.xlsx")
    for column in ["longitude", "latitude", "total_population", "Composite_Index_norm"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ["city_id", "country", "city_name", "name", "adm_name", "Income_group"]:
        df[column] = df[column].astype(str).str.strip()

    enriched = assign_continents(df)
    selected = enriched[enriched["city_id"].isin(REPRESENTATIVE_CITY_IDS)].copy()
    selected["study_city"] = selected["city_id"].map(CITY_ID_ALIAS)
    selected["selection_note"] = "Representative-city curated selection"
    selected["selection_rank"] = selected["city_id"].map({city_id: i + 1 for i, city_id in enumerate(REPRESENTATIVE_CITY_IDS)})
    selected = selected.sort_values("selection_rank").reset_index(drop=True)

    selected[
        [
            "selection_rank",
            "city_id",
            "study_city",
            "country",
            "continent",
            "Income_group",
            "total_population",
            "longitude",
            "latitude",
            "name",
            "city_name",
            "adm_name",
            "selection_note",
        ]
    ].to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    draw_map(selected)

    summary_lines = [
        f"Selected cities: {len(selected)}",
        "Selection mode: representative-city curated list",
        "",
        "By continent:",
        selected["continent"].value_counts().sort_index().to_string(),
        "",
        "By income group:",
        selected["Income_group"].value_counts().sort_index().to_string(),
        "",
        "By country (top 20):",
        selected["country"].value_counts().head(20).to_string(),
    ]
    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nSaved CSV: {CSV_PATH}")
    print(f"Saved map: {PNG_PATH}")


if __name__ == "__main__":
    main()
