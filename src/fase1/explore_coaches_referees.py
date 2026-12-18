
import json
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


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
    """Inspect nested dictionaries and lists recursively."""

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


def explore_file(filename, output_name):

    input_file = RAW_DIR / filename
    output_file = RESULTS_DIR / output_name

    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            f"Expected a list in {filename}, got {type(data).__name__}"
        )

    field_presence = Counter()
    missing_values = Counter()
    field_types = defaultdict(Counter)
    nested_fields = defaultdict(Counter)

    all_ids = []

    for record in data:

        if not isinstance(record, dict):
            continue

        for key, value in record.items():
            field_presence[key] += 1
            field_types[key][get_type(value)] += 1

            if is_missing(value):
                missing_values[key] += 1

        inspect_fields(record, "", nested_fields)

        # Wyscout normally uses wyId for entity identifiers.
        if "wyId" in record:
            all_ids.append(record["wyId"])

    with open(output_file, "w", encoding="utf-8") as report:

        report.write(f"===== {filename.upper()} EXPLORATION =====\n\n")
        report.write(f"Total records: {len(data)}\n")

        if data:
            report.write("\n===== FIRST RECORD =====\n")
            report.write(
                json.dumps(
                    data[0],
                    indent=4,
                    ensure_ascii=False
                )
            )
            report.write("\n")

        report.write("\n===== TOP-LEVEL FIELDS =====\n")

        for field in sorted(field_presence):
            absent = len(data) - field_presence[field]

            report.write(
                f"{field} | "
                f"Present: {field_presence[field]}/{len(data)} | "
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

        if all_ids:
            unique_ids = len(set(all_ids))

            report.write(f"Records with wyId: {len(all_ids)}\n")
            report.write(f"Unique IDs: {unique_ids}\n")
            report.write(
                f"Duplicate IDs: {len(all_ids) - unique_ids}\n"
            )
        else:
            report.write("No wyId field found.\n")

    print(f"Analysed: {filename}")
    print(f"Report saved: {output_file}")


explore_file(
    "coaches.json",
    "coaches_analysis.txt"
)

explore_file(
    "referees_recovered.json",
    "referees_analysis.txt"
)
