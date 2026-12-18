
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = RAW_DIR / "referees.json"
OUTPUT_FILE = RAW_DIR / "referees_recovered.json"
REPORT_FILE = RESULTS_DIR / "referees_recovery.txt"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    content = file.read()

decoder = json.JSONDecoder()
records = []

position = 0

# Skip initial whitespace and opening array
while position < len(content) and content[position].isspace():
    position += 1

if position >= len(content) or content[position] != "[":
    raise ValueError("Expected a JSON array.")

position += 1

while position < len(content):
    while position < len(content) and (
        content[position].isspace() or content[position] == ","
    ):
        position += 1

    if position >= len(content) or content[position] == "]":
        break

    try:
        record, end = decoder.raw_decode(content, position)

        if not isinstance(record, dict):
            raise ValueError("Expected referee object.")

        records.append(record)
        position = end

    except json.JSONDecodeError:
        break

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(records, file, indent=4, ensure_ascii=False)

with open(REPORT_FILE, "w", encoding="utf-8") as report:
    report.write("===== REFEREES RECOVERY =====\n")
    report.write(f"Original file: {INPUT_FILE.name}\n")
    report.write(f"Recovered records: {len(records)}\n")
    report.write(f"Stopped at character: {position}\n")
    report.write(
        f"Characters remaining: {len(content) - position}\n"
    )
    report.write(
        "Note: Complete records beyond the damaged point "
        "cannot be established from this file.\n"
    )

print(f"Recovered referees: {len(records)}")
print(f"Recovered JSON: {OUTPUT_FILE}")
print(f"Report: {REPORT_FILE}")
