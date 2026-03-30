from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
XLSX_PATH = ROOT / "results_2021_filtered.xlsx"
MERGED_DIR = ROOT / "merged_files"
OUTPUT_TXT = ROOT / "merged_files_not_in_city_id.txt"

NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def col_letters(ref: str) -> str:
    match = re.match(r"([A-Z]+)", ref)
    return match.group(1) if match else ""


def read_city_ids_from_xlsx(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as zf:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        first_sheet = workbook.find("main:sheets/main:sheet", NS)
        rel_id = first_sheet.attrib[
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        ]

        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = None
        for rel in rels:
            if rel.attrib.get("Id") == rel_id:
                target = rel.attrib.get("Target")
                break
        if not target:
            raise RuntimeError("Could not resolve first worksheet target")
        sheet_path = "xl/" + target.removeprefix("/")
        if sheet_path == "xl/worksheets/sheet1.xml" or not target.startswith("worksheets/"):
            sheet_path = "xl/" + target.removeprefix("xl/").removeprefix("/")

        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall("main:si", NS):
                texts = [t.text or "" for t in si.iterfind(".//main:t", NS)]
                shared_strings.append("".join(texts))

        sheet = ET.fromstring(zf.read(sheet_path))
        rows: list[dict[str, str]] = []
        for row in sheet.findall(".//main:sheetData/main:row", NS):
            row_data: dict[str, str] = {}
            for cell in row.findall("main:c", NS):
                ref = cell.attrib.get("r", "")
                col = col_letters(ref)
                cell_type = cell.attrib.get("t")
                value = ""
                if cell_type == "inlineStr":
                    t = cell.find("main:is/main:t", NS)
                    value = t.text if t is not None else ""
                else:
                    v = cell.find("main:v", NS)
                    if v is not None and v.text is not None:
                        value = v.text
                        if cell_type == "s":
                            value = shared_strings[int(value)]
                row_data[col] = value
            rows.append(row_data)

    header = rows[0]
    city_col = next((col for col, name in header.items() if str(name).strip() == "city_id"), None)
    if not city_col:
        raise RuntimeError("Column 'city_id' not found")

    city_ids: set[str] = set()
    for row in rows[1:]:
        raw = str(row.get(city_col, "")).strip()
        if not raw:
            continue
        try:
            city_ids.add(str(int(float(raw))))
        except ValueError:
            city_ids.add(raw)
    return city_ids


def main() -> None:
    city_ids = read_city_ids_from_xlsx(XLSX_PATH)

    unmatched: list[str] = []
    unparsable: list[str] = []
    for file_path in sorted(MERGED_DIR.iterdir()):
        if not file_path.is_file():
            continue
        match = re.fullmatch(r"city_(\d+)", file_path.stem)
        if not match:
            unparsable.append(file_path.name)
            continue
        city_num = match.group(1)
        if city_num not in city_ids:
            unmatched.append(file_path.name)

    lines = [
        f"Excel city_id count: {len(city_ids)}",
        f"Merged file count: {sum(1 for p in MERGED_DIR.iterdir() if p.is_file())}",
        f"Unmatched file count: {len(unmatched)}",
        f"Unparsable filename count: {len(unparsable)}",
        "",
        "[Files not in city_id]",
        *unmatched,
    ]
    if unparsable:
        lines.extend(["", "[Files with unexpected filename format]", *unparsable])

    OUTPUT_TXT.write_text("\n".join(lines), encoding="utf-8")

    print(f"UNMATCHED_COUNT={len(unmatched)}")
    print(f"UNPARSABLE_COUNT={len(unparsable)}")
    print("UNMATCHED_SAMPLE=")
    for name in unmatched[:20]:
        print(name)
    print(f"OUTPUT={OUTPUT_TXT}")


if __name__ == "__main__":
    main()
