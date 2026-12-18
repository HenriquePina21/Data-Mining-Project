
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
    """
    Convert escaped Unicode characters into readable text.

    Example:
        Mili\\u0107 -> Milić
        Atl\\u00e9tico -> Atlético
    """
    if not isinstance(value, str):
        return value

    def replace_unicode(match):
        return chr(int(match.group(1), 16))

    previous = None

    while previous != value:
        previous = value
        value = re.sub(
            r"\\u([0-9a-fA-F]{4})",
            replace_unicode,
            value
        )

    return value


# Load original teams
with open(RAW_DIR / "teams.json", "r", encoding="utf-8") as file:
    teams = json.load(file)


# Build teams dictionary
teams_dictionary = {}

for team in teams:
    team_id = str(team["wyId"])

    area = team.get("area") or {}

    teams_dictionary[team_id] = {
        "name": clean_text(team.get("name") or "UNKNOWN"),
        "country": clean_text(area.get("name") or "UNKNOWN"),
        "type": clean_text(team.get("type") or "UNKNOWN")
    }


# Save dictionary
output_file = DICTIONARIES_DIR / "teams_dictionary.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        teams_dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )


# Statistics
countries = Counter(
    team["country"]
    for team in teams_dictionary.values()
)

types = Counter(
    team["type"]
    for team in teams_dictionary.values()
)


# Create analysis report
report_file = RESULTS_DIR / "teams_dictionary_analysis.txt"

with open(report_file, "w", encoding="utf-8") as file:

    file.write("===== TEAMS DICTIONARY =====\n\n")
    file.write(f"Total teams: {len(teams_dictionary)}\n")

    file.write("\n===== TEAM TYPES =====\n")

    for team_type, count in types.most_common():
        file.write(f"{team_type}: {count}\n")

    file.write("\n===== COUNTRIES =====\n")

    for country, count in countries.most_common():
        file.write(f"{country}: {count}\n")

    file.write("\n===== TEAMS =====\n")

    for team_id, info in sorted(
        teams_dictionary.items(),
        key=lambda item: item[1]["name"].casefold()
    ):
        file.write(
            f"{team_id} | "
            f"{info['name']} | "
            f"{info['country']} | "
            f"{info['type']}\n"
        )


print(f"Dictionary saved: {output_file}")
print(f"Report saved: {report_file}")
