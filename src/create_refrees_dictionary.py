
import json
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
DICT_DIR = BASE_DIR / "data" / "dictionaries"
RESULTS_DIR = BASE_DIR / "results"

DICT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(value):
    if not isinstance(value, str):
        return value

    return re.sub(
        r"\\u([0-9a-fA-F]{4})",
        lambda match: chr(int(match.group(1), 16)),
        value
    )


def area_info(area):
    if not isinstance(area, dict):
        return None

    return {
        "id": area.get("id"),
        "name": clean_text(area.get("name")),
        "alpha2code": area.get("alpha2code"),
        "alpha3code": area.get("alpha3code")
    }


with open(RAW_DIR / "referees_recovered.json", encoding="utf-8") as file:
    referees = json.load(file)

dictionary = {}
missing_dates = 0
missing_nationalities = 0
countries = Counter()

for referee in referees:
    referee_id = str(referee["wyId"])

    full_name = " ".join(
        clean_text(referee.get(field, ""))
        for field in ("firstName", "middleName", "lastName")
        if referee.get(field)
    )

    nationality = area_info(referee.get("passportArea"))

    if referee.get("birthDate") is None:
        missing_dates += 1

    if not nationality or not nationality["name"]:
        missing_nationalities += 1
    else:
        countries[nationality["name"]] += 1

    dictionary[referee_id] = {
        "id": referee["wyId"],
        "name": full_name,
        "short_name": clean_text(referee.get("shortName")),
        "first_name": clean_text(referee.get("firstName")),
        "middle_name": clean_text(referee.get("middleName")),
        "last_name": clean_text(referee.get("lastName")),
        "birth_date": referee.get("birthDate"),
        "birth_area": area_info(referee.get("birthArea")),
        "passport_area": nationality
    }

output = DICT_DIR / "referees_dictionary.json"

with open(output, "w", encoding="utf-8") as file:
    json.dump(dictionary, file, indent=4, ensure_ascii=False)

report_path = RESULTS_DIR / "referees_dictionary_analysis.txt"

with open(report_path, "w", encoding="utf-8") as report:
    report.write("===== REFEREES DICTIONARY =====\n\n")
    report.write(f"Recovered referees: {len(dictionary)}\n")
    report.write(f"Missing birth dates: {missing_dates}\n")
    report.write(f"Missing nationalities: {missing_nationalities}\n")

    report.write("\n===== COUNTRIES =====\n")
    for country, count in countries.most_common():
        report.write(f"{country}: {count}\n")

    report.write("\n===== REFEREES =====\n")
    for referee_id, info in sorted(dictionary.items()):
        country = (
            info["passport_area"]["name"]
            if info["passport_area"] else None
        )

        report.write(
            f"{referee_id} | {info['name']} | {country}\n"
        )

print(f"Referees dictionary saved: {output}")
print(f"Report saved: {report_path}")
