"""Build the V3 nutrition catalog from reviewed record/portion selections."""

import csv
import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from food_assistant.nutrition.catalog import NUTRIENTS, PORTIONS, identity, read_csv, write_csv
from food_assistant.nutrition.prepare import SOURCES, fndds_records, sr_records

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/nutrition"
OUTPUT = BASE / "v3"
CENT = Decimal("0.01")
POUTINE_URL = (
    "https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/"
    "nutrient-data/table-12-mixed-dishes-nutrient-value-some-common-foods-2008.html"
)


def measures(archive, dataset, selected):
    with zipfile.ZipFile(archive) as source:
        if dataset == "fndds":
            name = next(n for n in source.namelist() if n.endswith(".json"))
            return {
                (str(food["fdcId"]), str(item["id"])): (
                    Decimal(str(item["gramWeight"])),
                    item["portionDescription"],
                )
                for food in json.loads(source.read(name))["SurveyFoods"]
                if str(food["fdcId"]) in selected
                for item in food["foodPortions"]
                if item["gramWeight"] > 0
            }

        def read(name):
            member = next(n for n in source.namelist() if n.endswith("/" + name))
            with source.open(member) as stream:
                return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))

        units = {row["id"]: row["name"] for row in read("measure_unit.csv")}
        return {
            (row["fdc_id"], row["id"]): (
                Decimal(row["gram_weight"]),
                " ".join(
                    cell
                    for cell in (
                        row["amount"],
                        units[row["measure_unit_id"]],
                        row["modifier"],
                        row["portion_description"],
                    )
                    if cell and cell != "undetermined"
                ),
            )
            for row in read("food_portion.csv")
            if row["fdc_id"] in selected and row["gram_weight"]
        }


def q(value):
    return str(Decimal(value).quantize(CENT, rounding=ROUND_HALF_UP))


def build():
    old_profiles = read_csv(BASE / "source_catalog.csv")
    old_mappings = read_csv(BASE / "curated_mapping.csv")
    old_keys = {row["dataset_key"] for row in old_mappings}
    catalog = json.loads((ROOT / "staging/label_catalog_v3.json").read_text(encoding="utf-8"))
    keys = {row["class_key"] for row in catalog["labels"]}
    choices = {}
    for line in (ROOT / "configs/nutrition_v3_usda.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, record, portions, *extra = line.split("|")
        factors, note = (extra + ["", ""])[:2]
        ids = portions.split(",")
        if key in choices or key in old_keys or key not in keys or len(ids) not in (1, 3):
            raise ValueError(f"Invalid or duplicate selection: {key}")
        factors = factors or ("0.5,1,1.5" if len(ids) == 1 else "1,1,1")
        choices[key] = record, ids * 3 if len(ids) == 1 else ids, factors.split(","), note
    timestamp = datetime.now(UTC).isoformat()
    profiles, mappings, evidence = list(old_profiles), list(old_mappings), []
    sources = {}

    def add(key, source, record, name, nutrients, references, factors, note, uri):
        if key not in keys or any(existing["dataset_key"] == key for existing in mappings):
            raise ValueError(f"Unexpected or duplicate food class: {key}")
        weights = [
            weight * Decimal(factor)
            for (weight, _), factor in zip(
                references,
                factors,
                strict=True,
            )
        ]
        if not 0 < weights[0] < weights[1] < weights[2]:
            raise ValueError(f"Invalid increasing portions: {key}")
        note = note or "Tham chiếu cho biến thể ghi ở tên nguồn. Công thức thực tế có thể khác."
        notes = {
            "match_note": note,
            "portion_basis": "source_measure_scaled",
            "portion_note": "Khẩu phần tham khảo quy đổi từ đơn vị của nguồn, theo thứ tự "
            "Nhỏ/Vừa/Lớn: "
            + ", ".join(
                f"{factor} × {desc} ({weight:g} g)"
                for (weight, desc), factor in zip(
                    references,
                    factors,
                    strict=True,
                )
            )
            + ". Có thể nhập gram thực tế.",
        }
        if all(not description for _, description in references):
            notes["portion_basis"] = "design_assumption"
            notes["portion_note"] = (
                "Khẩu phần Nhỏ/Vừa/Lớn là quy ước của ứng dụng: "
                + "/".join(q(weight) for weight in weights)
                + " g. Có thể nhập gram thực tế."
            )
        values = {field: q(nutrients[field]) for field in NUTRIENTS}
        if Decimal(values["kcal_per_100g"]) <= 0 or any(Decimal(x) < 0 for x in values.values()):
            raise ValueError(f"Invalid nutrients: {key}")
        row = {
            "source_name": source["name"],
            "source_version": source["version"],
            "source_record_id": record,
            "name": name,
            "provenance_url": uri,
            "retrieved_at": timestamp,
            "mapping_note": json.dumps(notes, ensure_ascii=False),
            "reviewed": "true",
            "display_name_vi": "",
            **values,
            **dict(zip(PORTIONS, map(q, weights), strict=True)),
        }
        if any(identity(previous) == identity(row) for previous in profiles):
            raise ValueError(f"Repeated source identity: {key}")
        profiles.append(row)
        mappings.append(
            {
                "dataset_key": key,
                "source_name": source["name"],
                "source_record_id": record,
                "is_default": "true",
                "confidence_note": note,
                "source_version": source["version"],
            }
        )
        evidence.append({"class_key": key, **row, "notes": notes})

    for dataset, source in SOURCES.items():
        selected = {
            record
            for record, *_ in choices.values()
            if record.startswith("27") == (dataset == "fndds")
        }
        archive = ROOT / "data/raw" / source["file"]
        results = (fndds_records if dataset == "fndds" else sr_records)(archive, selected)
        portions = measures(archive, dataset, selected)
        with archive.open("rb") as handle:
            sources[dataset] = {
                "url": source["url"],
                "archive_sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
            }
        for key, (record, ids, factors, note) in choices.items():
            if record in selected:
                food = results[record]
                add(
                    key,
                    source,
                    record,
                    food["description"],
                    food["nutrients"],
                    [portions[record, item] for item in ids],
                    factors,
                    note,
                    f"https://fdc.nal.usda.gov/food-details/{record}/nutrients",
                )
                evidence[-1]["source_portion_ids"] = ids
    # Health Canada's published Table 12 values are per 165 g. Convert to per 100 g.
    serving = Decimal("165")
    add(
        "poutine",
        {"name": "Health Canada", "version": "Nutrient Value of Some Common Foods 2008"},
        "6772",
        "Poutine",
        {k: Decimal(n) * 100 / serving for k, n in zip(NUTRIENTS, (380, 13, 25, 26), strict=True)},
        [(serving, "250 mL")] * 3,
        ["0.5", "1", "1.5"],
        "Poutine theo Health Canada. Dữ liệu công bố cho 165 g được quy đổi về 100 g.",
        POUTINE_URL,
    )
    sources["health_canada"] = {"url": POUTINE_URL, "poutine_serving_g": 165}
    # Verified transcriptions of public tables and labels, with their original units.
    external = ROOT / "configs/nutrition_v3_external.txt"
    for line in external.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        (
            key,
            publisher,
            version,
            record,
            name,
            url,
            basis,
            kcal,
            protein,
            carbs,
            fat,
            grams,
            factors,
            description,
            note,
        ) = line.split("|")
        raw = dict(zip(NUTRIENTS, (kcal, protein, carbs, fat), strict=True))
        add(
            key,
            {"name": publisher, "version": version},
            record,
            name,
            {field: Decimal(amount) * 100 / Decimal(basis) for field, amount in raw.items()},
            [(Decimal(grams), description)] * 3,
            factors.split(","),
            note,
            url,
        )
        evidence[-1]["source_nutrient_basis_grams"] = basis
        evidence[-1]["source_nutrient_values"] = raw
    sources["ciqual"] = {
        "url": "https://doi.org/10.57745/RDMHWY",
        "xlsx_sha256": "5555c572fa3735991298d832d0427788fa69a11b4fd20a5d580d58942369fbb0",
    }
    sources["cofid"] = {
        "url": "https://www.gov.uk/government/publications/composition-of-foods-integrated-dataset-cofid",
        "xlsx_sha256": "436e9445ef2adb2a75f3d7edd51302de3adad25385f9795fc94ba58bd030e97d",
    }
    covered = {entry["dataset_key"] for entry in mappings}
    report = {
        "source_archives": sources,
        "preserved": sorted(old_keys),
        "covered": sorted(covered),
        "missing": sorted(keys - covered),
        "added": sorted(evidence, key=lambda entry: entry["class_key"]),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "source_catalog.csv", profiles)
    write_csv(OUTPUT / "curated_mapping.csv", mappings)
    (OUTPUT / "coverage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    report = build()
    print(
        json.dumps(
            {
                "covered": len(report["covered"]),
                "added": len(report["added"]),
                "missing": report["missing"],
            }
        )
    )
