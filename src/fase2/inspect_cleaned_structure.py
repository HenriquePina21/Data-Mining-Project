
import json
from pathlib import Path

import ijson

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "events_England_cleaned.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "results"
    / "cleaned_structure_analysis.txt"
)


def describe_value(value):
    """Show the type and keys of an enriched field."""
    if isinstance(value, dict):
        return {
            "type": "dict",
            "keys": list(value.keys()),
            "value": value
        }

    if isinstance(value, list):
        return {
            "type": "list",
            "length": len(value),
            "first_item": value[0] if value else None
        }

    return {
        "type": type(value).__name__,
        "value": value
    }


fields_to_inspect = [
    "id",
    "event",
    "subEvent",
    "player",
    "team",
    "match",
    "tags",
    "positions",
    "eventSec",
    "matchPeriod"
]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(INPUT_FILE, "rb") as file:
    events = ijson.items(file, "item")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

        report.write("===== CLEANED DATASET STRUCTURE =====\n\n")

        for index, event in enumerate(events):

            if index >= 3:
                break

            report.write(
                f"\n===== EVENT {index + 1} =====\n"
            )

            for field in fields_to_inspect:
                value = event.get(field)

                report.write(f"\n--- {field} ---\n")

                report.write(
                    json.dumps(
                        describe_value(value),
                        indent=4,
                        ensure_ascii=False,
                        default=str
                    )
                )

                report.write("\n")

print(f"Structure analysis saved: {OUTPUT_FILE}")
