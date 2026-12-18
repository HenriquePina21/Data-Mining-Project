
import json
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
DICTIONARIES_DIR = BASE_DIR / "data" / "dictionaries"
RESULTS_DIR = BASE_DIR / "results"

DICTIONARIES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(value):
    """Decode escaped Unicode while preserving original characters."""
    if not isinstance(value, str):
        return value

    return re.sub(
        r"\\u([0-9a-fA-F]{4})",
        lambda match: chr(int(match.group(1), 16)),
        value
    )


def clean_area(area):
    if not isinstance(area, dict):
        return None

    return {
        "id": area.get("id"),
        "name": clean_text(area.get("name")),
        "alpha2code": area.get("alpha2code"),
        "alpha3code": area.get("alpha3code")
    }


# Load competitions
with open(
    RAW_DIR / "competitions.json",
    "r",
    encoding="utf-8"
) as file:
    competitions = json.load(file)


# Build dictionary
dictionary = {}

formats = Counter()
types = Counter()
missing_areas = 0

for competition in competitions:

    competition_id = str(competition["wyId"])

    area = clean_area(competition.get("area"))

    if not area or not area.get("name"):
        missing_areas += 1

    info = {
        "id": competition["wyId"],
        "name": clean_text(competition.get("name")),
        "format": clean_text(competition.get("format")),
        "type": clean_text(competition.get("type")),
        "area": area
    }

    dictionary[competition_id] = info

    formats[info["format"]] += 1
    types[info["type"]] += 1


# Save JSON
output_file = (
    DICTIONARIES_DIR / "competitions_dictionary.json"
)

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )


# Create report
report_file = (
    RESULTS_DIR / "competitions_dictionary_analysis.txt"
)

with open(report_file, "w", encoding="utf-8") as report:

    report.write(
        "===== COMPETITIONS DICTIONARY =====\n\n"
    )

    report.write(
        f"Total competitions: {len(dictionary)}\n"
    )

    report.write(
        f"Missing/empty area names: {missing_areas}\n"
    )

    report.write("\n===== FORMATS =====\n")

    for name, count in formats.most_common():
        report.write(f"{name}: {count}\n")

    report.write("\n===== TYPES =====\n")

    for name, count in types.most_common():
        report.write(f"{name}: {count}\n")

    report.write("\n===== COMPETITIONS =====\n")

    for competition_id, info in sorted(
        dictionary.items(),
        key=lambda item: item[1]["name"].casefold()
    ):
        area = info["area"] or {}

        report.write(
            f"{competition_id} | "
            f"{info['name']} | "
            f"{info['format']} | "
            f"{info['type']} | "
            f"{area.get('name')}\n"
        )


print(f"Total competitions: {len(dictionary)}")
print(f"Dictionary saved: {output_file}")
print(f"Report saved: {report_file}")
