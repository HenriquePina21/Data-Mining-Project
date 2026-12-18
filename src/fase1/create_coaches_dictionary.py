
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


with open(RAW_DIR / "coaches.json", encoding="utf-8") as file:
    coaches = json.load(file)

with open(DICT_DIR / "teams_dictionary.json", encoding="utf-8") as file:
    teams_dictionary = json.load(file)

dictionary = {}
unknown_teams = Counter()
missing_dates = 0

for coach in coaches:
    coach_id = str(coach["wyId"])
    team_id = coach.get("currentTeamId")

    team = None

    if team_id not in (None, 0):
        team_data = teams_dictionary.get(str(team_id))

        if team_data is not None:
            team = {
                "id": team_id,
                "name": clean_text(team_data.get("name"))
            }
        else:
            unknown_teams[str(team_id)] += 1
            team = {
                "id": team_id,
                "name": None
            }

    full_name = " ".join(
        clean_text(coach.get(field, ""))
        for field in ("firstName", "middleName", "lastName")
        if coach.get(field)
    )

    if coach.get("birthDate") is None:
        missing_dates += 1

    dictionary[coach_id] = {
        "id": coach["wyId"],
        "name": full_name,
        "short_name": clean_text(coach.get("shortName")),
        "first_name": clean_text(coach.get("firstName")),
        "middle_name": clean_text(coach.get("middleName")),
        "last_name": clean_text(coach.get("lastName")),
        "birth_date": coach.get("birthDate"),
        "birth_area": area_info(coach.get("birthArea")),
        "passport_area": area_info(coach.get("passportArea")),
        "current_team_id": team_id,
        "current_team": team
    }

output = DICT_DIR / "coaches_dictionary.json"

with open(output, "w", encoding="utf-8") as file:
    json.dump(dictionary, file, indent=4, ensure_ascii=False)

report_path = RESULTS_DIR / "coaches_dictionary_analysis.txt"

with open(report_path, "w", encoding="utf-8") as report:
    report.write("===== COACHES DICTIONARY =====\n\n")
    report.write(f"Total coaches: {len(dictionary)}\n")
    report.write(f"Missing birth dates: {missing_dates}\n")
    report.write(f"Unknown team references: {sum(unknown_teams.values())}\n")

    report.write("\n===== UNKNOWN TEAMS =====\n")
    for team_id, count in unknown_teams.most_common():
        report.write(f"{team_id}: {count}\n")

    report.write("\n===== COACHES =====\n")
    for coach_id, info in sorted(dictionary.items()):
        team_name = (
            info["current_team"]["name"]
            if info["current_team"] else None
        )

        report.write(
            f"{coach_id} | {info['name']} | "
            f"{info['passport_area']['name'] if info['passport_area'] else None} | "
            f"{team_name}\n"
        )

print(f"Coaches dictionary saved: {output}")
print(f"Report saved: {report_path}")
