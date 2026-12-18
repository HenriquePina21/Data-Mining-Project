
import json
import re
from pathlib import Path
from collections import Counter

import ijson


# --------------------------------------------------
# DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEANED_DIR = PROCESSED_DIR / "cleaned"
RESULTS_DIR = BASE_DIR / "results"

CLEANED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# UNICODE
# --------------------------------------------------

UNICODE_PATTERN = re.compile(r"\\u([0-9a-fA-F]{4})")


def clean_text(value):
    if not isinstance(value, str):
        return value

    return UNICODE_PATTERN.sub(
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
            clean_text(key): clean_data(item)
            for key, item in value.items()
        }

    return value


# --------------------------------------------------
# ENTITY CLEANING
# --------------------------------------------------

def clean_entity(identifier, information):
    """
    Replace a numeric ID and its Info field
    with a single readable object.

    Original identifiers are preserved.
    """

    if isinstance(information, dict):
        entity = clean_data(information.copy())

        if identifier is not None:
            entity["id"] = identifier

        if "resolved" not in entity:
            entity["resolved"] = bool(entity.get("name"))

        return entity

    if identifier is None:
        return None

    return {
        "id": identifier,
        "name": None,
        "resolved": False
    }


# --------------------------------------------------
# EVENT AND SUBEVENT
# --------------------------------------------------

def clean_event_type(event, prefix, info_field):

    identifier = event.get(f"{prefix}Id")
    name = event.get(f"{prefix}Name")
    information = event.get(info_field)

    result = clean_entity(identifier, information)

    if result is None:
        return {
            "id": identifier,
            "name": clean_text(name),
            "resolved": False
        }

    if not result.get("name") and name:
        result["name"] = clean_text(name)

    return result


# --------------------------------------------------
# TAGS
# --------------------------------------------------

def clean_tags(tags):
    if not isinstance(tags, list):
        return clean_data(tags)

    cleaned = []

    for tag in tags:
        if not isinstance(tag, dict):
            cleaned.append(clean_data(tag))
            continue

        cleaned.append(clean_data(tag))

    return cleaned


# --------------------------------------------------
# CLEAN A SINGLE EVENT
# --------------------------------------------------

def clean_event(event):

    # Main event identifier
    result = {
        "id": event.get("id")
    }

    # Event and subevent
    result["event"] = clean_event_type(
        event,
        "event",
        "eventInfo"
    )

    result["subEvent"] = clean_event_type(
        event,
        "subEvent",
        "subEventInfo"
    )

    # Tags
    result["tags"] = clean_tags(
        event.get("tags", [])
    )

    # Player
    result["player"] = clean_entity(
        event.get("playerId"),
        event.get("playerInfo")
    )

    # Team
    result["team"] = clean_entity(
        event.get("teamId"),
        event.get("teamInfo")
    )

    # Match
    result["match"] = clean_entity(
        event.get("matchId"),
        event.get("matchInfo")
    )

    # Preserve original event data
    result["positions"] = clean_data(
        event.get("positions")
    )

    result["matchPeriod"] = event.get(
        "matchPeriod"
    )

    result["eventSec"] = event.get(
        "eventSec"
    )

    # Preserve any unexpected additional fields
    removed_fields = {
        "id",
        "eventId", "eventName", "eventInfo",
        "subEventId", "subEventName", "subEventInfo",
        "playerId", "playerInfo",
        "teamId", "teamInfo",
        "matchId", "matchInfo",
        "tags", "positions",
        "matchPeriod", "eventSec"
    }

    for key, value in event.items():
        if key not in removed_fields:
            result[key] = clean_data(value)

    return result


# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

file_counts = Counter()
unresolved = Counter()
event_types = Counter()


def register_statistics(event):

    for category, key in (
        ("players", "player"),
        ("teams", "team"),
        ("matches", "match"),
        ("events", "event"),
        ("subevents", "subEvent")
    ):
        info = event.get(key)

        if info is not None and not info.get("resolved"):
            unresolved[category] += 1

    for tag in event.get("tags", []):
        if isinstance(tag, dict) and not tag.get("resolved"):
            unresolved["tags"] += 1

    event_info = event.get("event") or {}
    event_types[event_info.get("name") or "UNKNOWN"] += 1


# --------------------------------------------------
# FIND READABLE DATASETS
# --------------------------------------------------

files = sorted(
    PROCESSED_DIR.glob("events_*_readable.json")
)

if not files:
    raise FileNotFoundError(
        "No events_*_readable.json files found "
        "in data/processed"
    )


# --------------------------------------------------
# CLEAN EACH DATASET
# --------------------------------------------------

for input_file in files:

    output_file = CLEANED_DIR / (
        input_file.stem.replace(
            "_readable", "_cleaned"
        ) + ".json"
    )

    temporary_file = output_file.with_suffix(".json.tmp")

    print(f"\nCleaning: {input_file.name}")

    count = 0

    try:
        with open(input_file, "rb") as source, \
             open(
                 temporary_file,
                 "w",
                 encoding="utf-8"
             ) as target:

            target.write("[\n")

            for original_event in ijson.items(
                source, "item", use_float=True
            ):

                cleaned_event = clean_event(
                    original_event
                )

                register_statistics(cleaned_event)

                if count > 0:
                    target.write(",\n")

                json.dump(
                    cleaned_event,
                    target,
                    ensure_ascii=False,
                    separators=(",", ":")
                )

                count += 1

                if count % 100000 == 0:
                    print(
                        f"  {count:,} events cleaned"
                    )

            target.write("\n]\n")

        temporary_file.replace(output_file)

    except Exception:
        temporary_file.unlink(missing_ok=True)
        raise

    file_counts[input_file.name] = count

    print(f"\n===== {input_file.name} =====")
    print(f"Total de eventos encontrados: {count:,}")
    print(f"Total de eventos limpos: {count:,}")
    print(f"Ficheiro guardado: {output_file.name}")
    print("=" * 50)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

REPORT_FILE = (
    RESULTS_DIR / "cleaned_readable_dataset_analysis.txt"
)

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write(
        "===== CLEANED READABLE DATASET =====\n\n"
    )

    report.write(
        f"Total events: {sum(file_counts.values())}\n"
    )

    report.write("\n===== EVENTS BY FILE =====\n")

    for filename, count in file_counts.items():
        report.write(f"{filename}: {count}\n")

    report.write("\n===== EVENT TYPES =====\n")

    for name, count in event_types.most_common():
        report.write(f"{name}: {count}\n")

    report.write("\n===== UNRESOLVED REFERENCES =====\n")

    for category in (
        "players",
        "teams",
        "matches",
        "events",
        "subevents",
        "tags"
    ):
        report.write(
            f"{category}: {unresolved[category]}\n"
        )


print("\n========== RESUMO FINAL ==========")

for filename, count in file_counts.items():
    print(f"{filename}: {count:,} eventos")

total_events = sum(file_counts.values())

print("----------------------------------")
print(f"TOTAL DE EVENTOS: {total_events:,}")
print(f"TOTAL DE FICHEIROS: {len(file_counts)}")
print(f"Relatório: {REPORT_FILE}")
print("==================================")
