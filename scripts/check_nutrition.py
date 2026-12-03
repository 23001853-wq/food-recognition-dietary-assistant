"""Read-only HTTP verification of sourced food/portion calculations; no AI evaluation."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal

import httpx

from food_assistant.config import PROJECT_ROOT, Settings
from food_assistant.nutrition.catalog import NUTRIENTS, identity, read_csv


def check(base_url, foods, *, v3=False):
    root = PROJECT_ROOT / "data/nutrition"
    if v3:
        root /= "v3"
    references = {identity(row): row for row in read_csv(root / "source_catalog.csv")}
    mappings = {
        row["dataset_key"]: row
        for row in read_csv(root / "curated_mapping.csv")
        if row["is_default"] == "true"
    }
    results = []
    with httpx.Client(base_url=base_url, timeout=15) as client:
        response = client.get("/api/v1/foods")
        response.raise_for_status()
        ids = {row["dataset_key"]: row["id"] for row in response.json()}
        if v3 and set(ids) != set(mappings):
            raise ValueError("The V3 API food labels differ from the curated catalog")
        for key in foods or sorted(mappings):
            profile = references[identity(mappings[key])]
            for portion in ("small", "medium", "large", "custom"):
                grams = (
                    Decimal("123.45")
                    if portion == "custom"
                    else Decimal(profile[portion + "_grams"])
                )
                params = {
                    "portion": portion,
                    **({"grams": str(grams)} if portion == "custom" else {}),
                }
                response = client.get(f"/api/v1/nutrition/{ids[key]}", params=params)
                response.raise_for_status()
                value = response.json()
                expected = {
                    output: (Decimal(profile[field]) * grams / 100).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    for field, output in zip(
                        NUTRIENTS,
                        ("estimated_kcal", "protein_g", "carbohydrate_g", "fat_g"),
                        strict=True,
                    )
                    if profile[field]
                }
                if (
                    value.get("status") != "available"
                    or value.get("source_record_id") != profile["source_record_id"]
                    or value.get("source_version") != profile["source_version"]
                    or Decimal(str(value.get("grams"))) != grams
                    or value.get("source") != profile["provenance_url"]
                    or any(
                        value.get(field) is None or Decimal(value[field]) != amount
                        for field, amount in expected.items()
                    )
                ):
                    raise ValueError(
                        f"{key}/{portion}: API differs from curated catalog. "
                        "Apply seed_nutrition.py and restart the updated backend; "
                        "an existing alternative default mapping is preserved, not replaced."
                    )
                results.append(
                    {
                        "food": key,
                        "portion": portion,
                        "grams": str(grams),
                        "kcal": str(expected["estimated_kcal"]),
                        "fdc_id": value["source_record_id"],
                    }
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=Settings().api_base_url)
    parser.add_argument("--foods", nargs="+")
    parser.add_argument(
        "--v3", action="store_true", help="Verify all 101 labels against the V3 catalog"
    )
    args = parser.parse_args()
    foods = args.foods or (None if args.v3 else ["hamburger", "ice_cream", "pizza"])
    results = check(args.base_url, foods, v3=args.v3)
    if args.v3:
        print(f"PASS: {len({row['food'] for row in results})} foods, {len(results)} portion checks")
    else:
        print(json.dumps(results, indent=2))
