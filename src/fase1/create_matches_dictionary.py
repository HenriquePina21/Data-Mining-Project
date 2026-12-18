
import json
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
MATCHES_DIR = RAW_DIR / "matches"
DICTIONARIES_DIR = BASE_DIR / "data" / "dictionaries"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

DICTIONARIES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TEXT / UNICODE
# --------------------------------------------------

def clean_text(value):
    if not isinstance(value, str):
        return value

    return re.sub(
        r"\\u([0-9a-fA-F]{4})",
        lambda match: chr(int(match.group(1), 16)),
        value
    )


def clean_data(value):
    """Preserve structure and decode escaped Unicode."""

    if isinstance(value, str):
        return clean_text(value)

    if isinstance(value, list):
        return [clean_data(item) for item in value]

    if isinstance(value, dict):
        return {
            key: clean_data(item)
            for key, item in value.items()
        }

    return value


# --------------------------------------------------
# LOAD DICTIONARIES
# --------------------------------------------------

def load_dictionary(filename):
    paths = [
        DICTIONARIES_DIR / filename,
        PROCESSED_DIR / filename
    ]

    for path in paths:
        if path.exists():
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)

    raise FileNotFoundError(
        f"Dictionary not found: {filename}"
    )


teams = load_dictionary("teams_dictionary.json")
players = load_dictionary("players_dictionary.json")
coaches = load_dictionary("coaches_dictionary.json")
referees = load_dictionary("referees_dictionary.json")
competitions = load_dictionary("competitions_dictionary.json")


DICTIONARIES = {
    "teams": teams,
    "players": players,
    "coaches": coaches,
    "referees": referees,
    "competitions": competitions
}

unknown_ids = {
    name: Counter()
    for name in DICTIONARIES
}

resolved_counts = Counter()


# --------------------------------------------------
# ID RESOLUTION
# --------------------------------------------------

def resolve_id(category, identifier):
    """
    Resolve an ID using an existing dictionary.
    Keep unknown IDs visible without inventing values.
    """

    if identifier is None:
        return None

    # In Wyscout, zero commonly represents no entity.
    if identifier == 0 or identifier == "0":
        return None

    key = str(identifier)
    item = DICTIONARIES[category].get(key)

    if item is None:
        unknown_ids[category][key] += 1

        return {
            "id": identifier,
            "name": None,
            "resolved": False
        }

    resolved_counts[category] += 1

    if isinstance(item, dict):
        result = clean_data(item.copy())
        result["id"] = identifier
        result["resolved"] = True
        return result

    return {
        "id": identifier,
        "name": clean_text(str(item)),
        "resolved": True
    }


# --------------------------------------------------
# PLAYERS / FORMATIONS
# --------------------------------------------------

def enrich_player(record):
    result = clean_data(record.copy())

    result["playerInfo"] = resolve_id(
        "players",
        record.get("playerId")
    )

    return result


def enrich_formation(formation):

    if not isinstance(formation, dict):
        return clean_data(formation)

    result = clean_data(formation.copy())

    for group in ("lineup", "bench"):
        records = formation.get(group)

        if isinstance(records, list):
            result[group] = [
                enrich_player(record)
                for record in records
            ]

    substitutions = formation.get("substitutions")

    if isinstance(substitutions, list):
        result["substitutions"] = []

        for substitution in substitutions:
            entry = clean_data(substitution.copy())

            entry["playerInInfo"] = resolve_id(
                "players",
                substitution.get("playerIn")
            )

            entry["playerOutInfo"] = resolve_id(
                "players",
                substitution.get("playerOut")
            )

            result["substitutions"].append(entry)

    return result


# --------------------------------------------------
# TEAMS
# --------------------------------------------------

def enrich_team(team_data):

    result = clean_data(team_data.copy())

    result["teamInfo"] = resolve_id(
        "teams",
        team_data.get("teamId")
    )

    result["coachInfo"] = resolve_id(
        "coaches",
        team_data.get("coachId")
    )

    result["formation"] = enrich_formation(
        team_data.get("formation")
    )

    return result


# --------------------------------------------------
# REFEREES
# --------------------------------------------------

def enrich_referees(referee_list):

    if not isinstance(referee_list, list):
        return clean_data(referee_list)

    result = []

    for referee in referee_list:
        entry = clean_data(referee.copy())

        entry["refereeInfo"] = resolve_id(
            "referees",
            referee.get("refereeId")
        )

        result.append(entry)

    return result


# --------------------------------------------------
# MATCHES
# --------------------------------------------------

def enrich_match(match, source_file):

    result = clean_data(match.copy())

    result["sourceFile"] = source_file

    result["competitionInfo"] = resolve_id(
        "competitions",
        match.get("competitionId")
    )

    # Process both teams
    teams_data = match.get("teamsData") or {}

    enriched_teams = {}
    home_team = None
    away_team = None

    for team_key, team_data in teams_data.items():

        entry = enrich_team(team_data)
        enriched_teams[str(team_key)] = entry

        if team_data.get("side") == "home":
            home_team = entry["teamInfo"]

        elif team_data.get("side") == "away":
            away_team = entry["teamInfo"]

    result["teamsData"] = enriched_teams
    result["homeTeam"] = home_team
    result["awayTeam"] = away_team

    # Resolve winner
    winner_id = match.get("winner")

    if winner_id == 0:
        result["winnerInfo"] = {
            "id": 0,
            "name": "Draw",
            "resolved": True
        }
    else:
        result["winnerInfo"] = resolve_id(
            "teams",
            winner_id
        )

    # Resolve referees
    result["referees"] = enrich_referees(
        match.get("referees", [])
    )

    return result


# --------------------------------------------------
# BUILD MATCHES DICTIONARY
# --------------------------------------------------

files = sorted(MATCHES_DIR.glob("matches_*.json"))

if not files:
    raise FileNotFoundError(
        f"No matches_*.json files found in {MATCHES_DIR}"
    )

matches_dictionary = {}

competition_counts = Counter()
duplicate_match_ids = []

for path in files:

    print(f"Processing: {path.name}")

    with open(path, "r", encoding="utf-8") as file:
        matches = json.load(file)

    competition_counts[path.stem] += len(matches)

    for match in matches:

        match_id = str(match["wyId"])

        if match_id in matches_dictionary:
            duplicate_match_ids.append(match_id)
            continue

        matches_dictionary[match_id] = enrich_match(
            match,
            path.name
        )


# --------------------------------------------------
# SAVE JSON
# --------------------------------------------------

output_file = DICTIONARIES_DIR / "matches_dictionary.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        matches_dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )


# --------------------------------------------------
# REPORT
# --------------------------------------------------

report_file = RESULTS_DIR / "matches_dictionary_analysis.txt"

with open(report_file, "w", encoding="utf-8") as report:

    report.write("===== MATCHES DICTIONARY =====\n\n")

    report.write(
        f"Total matches: {len(matches_dictionary)}\n"
    )

    report.write(
        f"Duplicate match IDs: {len(duplicate_match_ids)}\n"
    )

    report.write("\n===== MATCHES BY FILE =====\n")

    for name, count in competition_counts.items():
        report.write(f"{name}: {count}\n")

    report.write("\n===== RESOLVED REFERENCES =====\n")

    for category in DICTIONARIES:
        report.write(
            f"{category}: {resolved_counts[category]}\n"
        )

    report.write("\n===== UNKNOWN REFERENCES =====\n")

    for category, missing in unknown_ids.items():

        report.write(f"\n--- {category.upper()} ---\n")

        report.write(
            f"Unique unknown IDs: {len(missing)}\n"
        )

        report.write(
            f"Total unresolved references: {sum(missing.values())}\n"
        )

        for identifier, count in missing.most_common():
            report.write(
                f"{identifier}: {count}\n"
            )

    report.write("\n===== DUPLICATE MATCH IDS =====\n")

    for match_id in duplicate_match_ids:
        report.write(f"{match_id}\n")

    report.write("\n===== MATCH EXAMPLE =====\n")

    if matches_dictionary:
        example = next(iter(matches_dictionary.values()))

        summary = {
            "wyId": example.get("wyId"),
            "label": example.get("label"),
            "dateutc": example.get("dateutc"),
            "competitionInfo": example.get("competitionInfo"),
            "homeTeam": example.get("homeTeam"),
            "awayTeam": example.get("awayTeam"),
            "winnerInfo": example.get("winnerInfo"),
            "venue": example.get("venue"),
            "referees": example.get("referees")
        }

        report.write(
            json.dumps(
                summary,
                indent=4,
                ensure_ascii=False
            )
        )


print("\n===== COMPLETED =====")
print(f"Matches: {len(matches_dictionary)}")
print(f"Dictionary: {output_file}")
print(f"Report: {report_file}")
