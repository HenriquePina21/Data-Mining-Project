
import json
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = RAW_DIR / "competitions.json"
OUTPUT_FILE = RESULTS_DIR / "competitions_analysis.txt"


def get_type(value):
    if value is None:
        return "null"
    return type(value).__name__


def is_missing(value):
    return (
        value is None
        or isinstance(value, str)
        and value.strip().lower() in ("", "null")
    )


def inspect_fields(value, prefix, fields):
    """Inspect nested fields recursively."""

    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key

            fields[path][get_type(item)] += 1
            inspect_fields(item, path, fields)

    elif isinstance(value, list):
        for item in value:
            path = f"{prefix}[]"

            fields[path][get_type(item)] += 1
            inspect_fields(item, path, fields)


with open(INPUT_FILE, "r", encoding="utf-8") as file:
    competitions = json.load(file)

if not isinstance(competitions, list):
    raise ValueError("Expected a list of competitions.")

field_presence = Counter()
missing_values = Counter()
field_types = defaultdict(Counter)
nested_fields = defaultdict(Counter)

ids = []
names = Counter()

for competition in competitions:

    for key, value in competition.items():
        field_presence[key] += 1
        field_types[key][get_type(value)] += 1

        if is_missing(value):
            missing_values[key] += 1

    inspect_fields(competition, "", nested_fields)

    if "wyId" in competition:
        ids.append(competition["wyId"])

    if "name" in competition:
        names[competition["name"]] += 1


with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

    report.write("===== COMPETITIONS EXPLORATION =====\n\n")
    report.write(f"Total competitions: {len(competitions)}\n")

    if competitions:
        report.write("\n===== FIRST COMPETITION =====\n")

        report.write(
            json.dumps(
                competitions[0],
                indent=4,
                ensure_ascii=False
            )
        )

        report.write("\n")

    report.write("\n===== TOP-LEVEL FIELDS =====\n")

    for field in sorted(field_presence):
        absent = len(competitions) - field_presence[field]

        report.write(
            f"{field} | "
            f"Present: {field_presence[field]}/{len(competitions)} | "
            f"Absent: {absent} | "
            f"Null/empty: {missing_values[field]} | "
            f"Types: {dict(field_types[field])}\n"
        )

    report.write("\n===== NESTED FIELD STRUCTURE =====\n")

    for field in sorted(nested_fields):
        report.write(
            f"{field}: {dict(nested_fields[field])}\n"
        )

    report.write("\n===== IDENTIFIERS =====\n")

    report.write(f"Records with wyId: {len(ids)}\n")
    report.write(f"Unique IDs: {len(set(ids))}\n")
    report.write(
        f"Duplicate IDs: {len(ids) - len(set(ids))}\n"
    )

    report.write("\n===== COMPETITION NAMES =====\n")

    for name, count in names.most_common():
        report.write(f"{name}: {count}\n")

    report.write("\n===== ALL COMPETITIONS =====\n")

    for competition in competitions:
        report.write(
            json.dumps(
                competition,
                ensure_ascii=False
            )
        )
        report.write("\n")


print(f"Total competitions: {len(competitions)}")
print(f"Analysis saved: {OUTPUT_FILE}")
