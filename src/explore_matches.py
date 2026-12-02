
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

MATCHES_DIR = BASE_DIR / "data" / "raw" / "matches"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "matches_analysis.txt"


def describe_fields(data, prefix=""):
    """Identify fields and Python types recursively."""
    fields = {}

    if not isinstance(data, dict):
        return fields

    for key, value in data.items():
        field_name = f"{prefix}.{key}" if prefix else key

        fields[field_name] = type(value).__name__

        if isinstance(value, dict):
            fields.update(describe_fields(value, field_name))

        elif isinstance(value, list) and value:
            fields[f"{field_name}[]"] = type(value[0]).__name__

            if isinstance(value[0], dict):
                fields.update(
                    describe_fields(value[0], f"{field_name}[]")
                )

    return fields


def analyse_matches(matches):
    """Analyse the structure of a collection of matches."""
    field_counts = Counter()
    null_counts = Counter()
    field_types = {}

    for match in matches:
        for key, value in match.items():
            field_counts[key] += 1
            field_types.setdefault(key, set()).add(
                type(value).__name__
            )

            if value is None or value == "":
                null_counts[key] += 1

    return field_counts, null_counts, field_types


with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

    report.write("===== WYSCOUT MATCHES EXPLORATION =====\n\n")

    files = sorted(MATCHES_DIR.glob("matches_*.json"))

    if not files:
        raise FileNotFoundError(
            f"No matches_*.json files found in {MATCHES_DIR}"
        )

    total_matches = 0

    for path in files:

        with open(path, encoding="utf-8") as file:
            matches = json.load(file)

        report.write(f"\n{'=' * 60}\n")
        report.write(f"FILE: {path.name}\n")
        report.write(f"{'=' * 60}\n")

        report.write(f"Total matches: {len(matches)}\n")
        total_matches += len(matches)

        if not matches:
            continue

        # Complete example
        report.write("\n===== FIRST MATCH =====\n")
        report.write(
            json.dumps(
                matches[0],
                indent=4,
                ensure_ascii=False
            )
        )
        report.write("\n")

        # Fields and their types
        report.write("\n===== FIELD STRUCTURE =====\n")

        fields = describe_fields(matches[0])

        for name, field_type in fields.items():
            report.write(f"{name}: {field_type}\n")

        # Field analysis
        counts, nulls, types = analyse_matches(matches)

        report.write("\n===== FIELD COVERAGE =====\n")

        for field in sorted(counts):
            report.write(
                f"{field} | "
                f"Present: {counts[field]}/{len(matches)} | "
                f"Missing/empty: {nulls[field]} | "
                f"Types: {', '.join(sorted(types[field]))}\n"
            )

        # Unique IDs
        match_ids = [
            match.get("wyId")
            for match in matches
        ]

        duplicates = len(match_ids) - len(set(match_ids))

        report.write("\n===== MATCH IDENTIFIERS =====\n")
        report.write(f"Unique IDs: {len(set(match_ids))}\n")
        report.write(f"Duplicate IDs: {duplicates}\n")

    report.write("\n===== OVERALL SUMMARY =====\n")
    report.write(f"Total competitions/files: {len(files)}\n")
    report.write(f"Total matches: {total_matches}\n")


print(f"Match exploration saved to: {OUTPUT_FILE}")
