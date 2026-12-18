
import json
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
DICT_DIR = BASE_DIR / "data" / "dictionaries"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# UNICODE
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

def load_dictionary(*filenames):
    for filename in filenames:
        for directory in (DICT_DIR, PROCESSED_DIR):
            path = directory / filename

            if path.is_file():
                with open(path, encoding="utf-8") as file:
                    data = json.load(file)

                if not isinstance(data, dict):
                    raise ValueError(
                        f"Invalid dictionary structure: {path}"
                    )

                print(f"Loaded: {path.name}")
                return data

    raise FileNotFoundError(
        f"Dictionary not found: {filenames}"
    )


players = load_dictionary("players_dictionary.json")
teams = load_dictionary("teams_dictionary.json")
matches = load_dictionary("matches_dictionary.json")
events_dictionary = load_dictionary("events_dictionary.json")

tags_dictionary = load_dictionary(
    "tags_dictionary.json",
    "wyscout_dictionary.json"
)

# Support a dictionary containing a nested tags mapping.
if "tags" in tags_dictionary and isinstance(
    tags_dictionary["tags"], dict
):
    tags_dictionary = tags_dictionary["tags"]


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

resolved = Counter()
unknown = {
    category: Counter()
    for category in (
        "players", "teams", "matches",
        "events", "subevents", "tags"
    )
}

missing_player_ids = 0
event_types = Counter()
file_counts = Counter()


# --------------------------------------------------
# LOOKUP HELPERS
# --------------------------------------------------

def find_entry(dictionary, identifier):
    if identifier is None or identifier == "":
        return None

    return dictionary.get(str(identifier))


def get_name(entry):
    if isinstance(entry, dict):
        return clean_text(
            entry.get("name") or entry.get("description")
        )

    if isinstance(entry, str):
        return clean_text(entry)

    return None


def resolve_entity(category, dictionary, identifier):
    if identifier is None or identifier == "":
        return None

    entry = find_entry(dictionary, identifier)

    if entry is None:
        unknown[category][str(identifier)] += 1
        return {
            "id": identifier,
            "name": None,
            "resolved": False
        }

    resolved[category] += 1

    if isinstance(entry, dict):
        result = clean_data(entry)
        result["id"] = identifier
        result["resolved"] = True
        return result

    return {
        "id": identifier,
        "name": clean_text(str(entry)),
        "resolved": True
    }


# --------------------------------------------------
# MATCH INFORMATION
# --------------------------------------------------

def match_summary(match_id):
    entry = find_entry(matches, match_id)

    if entry is None:
        unknown["matches"][str(match_id)] += 1

        return {
            "id": match_id,
            "name": None,
            "resolved": False
        }

    resolved["matches"] += 1

    competition = entry.get("competitionInfo") or {}
    home = entry.get("homeTeam") or {}
    away = entry.get("awayTeam") or {}

    return {
        "id": match_id,
        "name": clean_text(entry.get("label")),
        "date_utc": entry.get("dateutc"),
        "competition_id": entry.get("competitionId"),
        "competition_name": clean_text(
            competition.get("name")
        ),
        "home_team": clean_text(home.get("name")),
        "away_team": clean_text(away.get("name")),
        "resolved": True
    }


# --------------------------------------------------
# EVENT / SUBEVENT INFORMATION
# --------------------------------------------------

def event_information(event):
    event_id = event.get("eventId")
    subevent_id = event.get("subEventId")

    parent = find_entry(events_dictionary, event_id)

    if parent is None:
        unknown["events"][str(event_id)] += 1
        event_info = {
            "id": event_id,
            "name": clean_text(event.get("eventName")),
            "resolved": False
        }

        subevents = {}
    else:
        resolved["events"] += 1

        event_info = {
            "id": event_id,
            "name": get_name(parent),
            "resolved": True
        }

        subevents = (
            parent.get("subevents", {})
            if isinstance(parent, dict) else {}
        )

    # Empty subevent identifiers are preserved.
    if subevent_id is None or subevent_id == "":
        subevent_info = {
            "id": subevent_id,
            "name": clean_text(event.get("subEventName")),
            "resolved": False
        }
    else:
        subevent = find_entry(subevents, subevent_id)

        if subevent is None:
            unknown["subevents"][
                f"{event_id}:{subevent_id}"
            ] += 1

            subevent_info = {
                "id": subevent_id,
                "name": clean_text(event.get("subEventName")),
                "resolved": False
            }
        else:
            resolved["subevents"] += 1

            subevent_info = {
                "id": subevent_id,
                "name": get_name(subevent),
                "resolved": True
            }

    return event_info, subevent_info


# --------------------------------------------------
# TAGS
# --------------------------------------------------

def enrich_tags(tag_list):
    if not isinstance(tag_list, list):
        return clean_data(tag_list)

    result = []

    for tag in tag_list:
        if not isinstance(tag, dict):
            result.append(tag)
            continue

        tag_id = tag.get("id")
        entry = find_entry(tags_dictionary, tag_id)

        enriched = clean_data(tag.copy())

        if entry is None:
            unknown["tags"][str(tag_id)] += 1

            enriched["name"] = None
            enriched["resolved"] = False
        else:
            resolved["tags"] += 1

            enriched["name"] = get_name(entry)
            enriched["resolved"] = True

        result.append(enriched)

    return result


# --------------------------------------------------
# ENRICH EVENT
# --------------------------------------------------

def enrich_event(event):
    global missing_player_ids

    result = clean_data(event.copy())

    player_id = event.get("playerId")

    # Zero commonly indicates no identified player.
    if player_id is None or player_id == 0:
        missing_player_ids += 1
        result["playerInfo"] = None
    else:
        result["playerInfo"] = resolve_entity(
            "players", players, player_id
        )

    result["teamInfo"] = resolve_entity(
        "teams", teams, event.get("teamId")
    )

    result["matchInfo"] = match_summary(
        event.get("matchId")
    )

    event_info, subevent_info = event_information(event)

    result["eventInfo"] = event_info
    result["subEventInfo"] = subevent_info

    result["tags"] = enrich_tags(event.get("tags", []))

    event_types[event.get("eventName", "UNKNOWN")] += 1

    return result


# --------------------------------------------------
# FIND EVENT FILES
# --------------------------------------------------

event_files = sorted(
    path for directory in (
        RAW_DIR / "events",
        RAW_DIR
    )
    for path in directory.glob("events_*.json")
)

if not event_files:
    raise FileNotFoundError(
        "No events_*.json files found in data/raw or data/raw/events"
    )


# --------------------------------------------------
# PROCESS EACH FILE
# --------------------------------------------------

for path in event_files:
    print(f"\nProcessing: {path.name}")

    with open(path, "r", encoding="utf-8") as file:
        original_events = json.load(file)

    output_file = (
        PROCESSED_DIR / f"{path.stem}_readable.json"
    )

    with open(output_file, "w", encoding="utf-8") as output:
        output.write("[\n")

        for index, event in enumerate(original_events):
            enriched = enrich_event(event)

            if index > 0:
                output.write(",\n")

            json.dump(
                enriched,
                output,
                ensure_ascii=False
            )

            if (index + 1) % 100000 == 0:
                print(f"  {index + 1:,} events processed")

        output.write("\n]\n")

    file_counts[path.name] = len(original_events)

    print(f"Saved: {output_file.name}")

    del original_events


# --------------------------------------------------
# REPORT
# --------------------------------------------------

report_file = RESULTS_DIR / "readable_events_analysis.txt"

with open(report_file, "w", encoding="utf-8") as report:
    report.write("===== READABLE EVENTS REPORT =====\n\n")

    report.write(
        f"Total events: {sum(file_counts.values())}\n"
    )
    report.write(
        f"Events without player ID: {missing_player_ids}\n"
    )

    report.write("\n===== EVENTS BY FILE =====\n")
    for filename, count in file_counts.items():
        report.write(f"{filename}: {count}\n")

    report.write("\n===== EVENT TYPES =====\n")
    for name, count in event_types.most_common():
        report.write(f"{name}: {count}\n")

    report.write("\n===== RESOLVED REFERENCES =====\n")
    for category, count in resolved.items():
        report.write(f"{category}: {count}\n")

    report.write("\n===== UNKNOWN REFERENCES =====\n")

    for category, missing in unknown.items():
        report.write(f"\n--- {category.upper()} ---\n")

        report.write(
            f"Unique unknown IDs: {len(missing)}\n"
        )
        report.write(
            f"Total unresolved references: "
            f"{sum(missing.values())}\n"
        )

        for identifier, count in missing.most_common():
            report.write(f"{identifier}: {count}\n")


print("\n===== COMPLETED =====")
print(f"Total events: {sum(file_counts.values()):,}")
print(f"Report: {report_file}")
