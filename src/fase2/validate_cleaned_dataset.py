
import json
from pathlib import Path
from collections import Counter, defaultdict
from decimal import Decimal

import ijson


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
CLEANED_DIR = BASE_DIR / "data" / "processed" / "cleaned"
DICT_DIR = BASE_DIR / "data" / "dictionaries"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = RESULTS_DIR / "dataset_validation.txt"


# ==================================================
# HELPERS
# ==================================================

def read_json_array(path):
    with open(path, "rb") as file:
        yield from ijson.items(file, "item")


def load_ids(filename):
    with open(DICT_DIR / filename, encoding="utf-8") as file:
        return set(json.load(file).keys())


def missing(value):
    return (
        value is None
        or isinstance(value, str)
        and value.strip().lower() in ("", "null", "none")
    )


def get_info(event, field):
    value = event.get(field)
    return value if isinstance(value, dict) else {}


def get_id(event, field):
    return get_info(event, field).get("id")


def get_name(event, field):
    return get_info(event, field).get("name")


def get_original_path(filename):
    original_name = filename.replace(
        "_cleaned.json", ".json"
    )

    for path in (
        RAW_DIR / "events" / original_name,
        RAW_DIR / original_name
    ):
        if path.exists():
            return path

    return None


def write_counter(report, counter):
    if not counter:
        report.write("None\n")
    else:
        for key, count in counter.most_common():
            report.write(f"{key}: {count}\n")


# ==================================================
# REFERENCE DICTIONARIES
# ==================================================

print("Loading dictionaries...")

player_ids = load_ids("players_dictionary.json")
team_ids = load_ids("teams_dictionary.json")

match_ids = set()

for path in sorted((RAW_DIR / "matches").glob("matches_*.json")):
    for match in read_json_array(path):
        match_ids.add(str(match["wyId"]))

print(f"Known players: {len(player_ids)}")
print(f"Known teams: {len(team_ids)}")
print(f"Known matches: {len(match_ids)}")


# ==================================================
# STATISTICS
# ==================================================

total_events = 0
events_by_file = Counter()
original_counts = {}

seen_event_ids = set()
duplicate_ids = 0

missing_ids = Counter()
unknown_references = defaultdict(Counter)
unresolved_flags = Counter()

event_types = Counter()
subevent_types = Counter()
competition_counts = Counter()
period_counts = Counter()

shot_types = Counter()
goals_by_shot_type = Counter()

positions_total = 0
invalid_positions = []
events_without_positions = 0

invalid_event_times = 0
negative_event_times = 0

field_presence = Counter()
field_types = defaultdict(Counter)
null_fields = Counter()

invalid_records = 0


# ==================================================
# VALIDATE CLEANED EVENTS
# ==================================================

files = sorted(CLEANED_DIR.glob("events_*_cleaned.json"))

if not files:
    raise FileNotFoundError(
        f"No cleaned JSON files found in {CLEANED_DIR}"
    )

for path in files:
    print(f"\nValidating {path.name}")

    file_count = 0

    for record in read_json_array(path):

        if not isinstance(record, dict):
            invalid_records += 1
            continue

        total_events += 1
        file_count += 1

        # ------------------------------------------
        # FIELD STRUCTURE
        # ------------------------------------------

        for key, value in record.items():
            field_presence[key] += 1
            field_types[key][type(value).__name__] += 1

            if missing(value):
                null_fields[key] += 1

        # ------------------------------------------
        # EVENT IDENTIFIER
        # ------------------------------------------

        event_id = record.get("id")

        if missing(event_id):
            missing_ids["event_id"] += 1
        elif event_id in seen_event_ids:
            duplicate_ids += 1
        else:
            seen_event_ids.add(event_id)

        # ------------------------------------------
        # ENTITY REFERENCES
        # ------------------------------------------

        references = {
            "player": player_ids,
            "team": team_ids,
            "match": match_ids
        }

        for field, known_ids in references.items():
            info = get_info(record, field)
            identifier = info.get("id")

            if missing(identifier) or str(identifier) == "0":
                missing_ids[field] += 1
                continue

            if str(identifier) not in known_ids:
                unknown_references[field][str(identifier)] += 1

            if info.get("resolved") is False:
                unresolved_flags[field] += 1

            if not info.get("name"):
                missing_ids[f"{field}_name"] += 1

        # ------------------------------------------
        # EVENT / SUBEVENT
        # ------------------------------------------

        event_info = get_info(record, "event")
        subevent_info = get_info(record, "subEvent")

        event_name = event_info.get("name") or "UNKNOWN"
        subevent_name = subevent_info.get("name") or "UNKNOWN"

        event_types[event_name] += 1
        subevent_types[subevent_name] += 1

        for field, info in (
            ("event", event_info),
            ("subEvent", subevent_info)
        ):
            if missing(info.get("id")):
                missing_ids[f"{field}_id"] += 1

            if info.get("resolved") is False:
                unresolved_flags[field] += 1

        # ------------------------------------------
        # COMPETITIONS AND PERIODS
        # ------------------------------------------

        match_info = get_info(record, "match")

        competition = (
            match_info.get("competition_name") or "UNKNOWN"
        )

        competition_counts[competition] += 1

        period_counts[
            record.get("matchPeriod", "UNKNOWN")
        ] += 1

        # ------------------------------------------
        # SHOT ATTEMPTS
        # ------------------------------------------

        is_shot = (
            event_info.get("id") == 10
            or subevent_name in (
                "Shot",
                "Free kick shot",
                "Penalty"
            )
        )

        if is_shot:
            shot_types[subevent_name] += 1

            tags = record.get("tags", [])

            if isinstance(tags, list):
                is_goal = any(
                    isinstance(tag, dict)
                    and str(tag.get("id")) == "101"
                    for tag in tags
                )

                if is_goal:
                    goals_by_shot_type[subevent_name] += 1

        # ------------------------------------------
        # TIME
        # ------------------------------------------

        event_sec = record.get("eventSec")

        if (
            not isinstance(event_sec, (int, float, Decimal))
            or isinstance(event_sec, bool)
            or not Decimal(str(event_sec)).is_finite()
        ):
            invalid_event_times += 1

        elif event_sec < 0:
            negative_event_times += 1

        # ------------------------------------------
        # POSITIONS
        # ------------------------------------------

        positions = record.get("positions")

        if not isinstance(positions, list) or not positions:
            events_without_positions += 1
        else:
            for position in positions:
                positions_total += 1

                valid = False

                if isinstance(position, dict):
                    x = position.get("x")
                    y = position.get("y")

                    valid = (
                        isinstance(x, (int, float, Decimal))
                        and not isinstance(x, bool)
                        and isinstance(y, (int, float, Decimal))
                        and not isinstance(y, bool)
                        and 0 <= x <= 100
                        and 0 <= y <= 100
                    )

                if not valid:
                    invalid_positions.append({
                        "event_id": event_id,
                        "position": position
                    })

        if file_count % 100000 == 0:
            print(f"  {file_count:,} events")

    events_by_file[path.name] = file_count

    original_path = get_original_path(path.name)

    if original_path:
        original_counts[path.name] = sum(
            1 for _ in read_json_array(original_path)
        )
    else:
        original_counts[path.name] = None

    print(f"Completed: {file_count:,} events")


# ==================================================
# GENERATE REPORT
# ==================================================

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write("===== DATASET VALIDATION V2 =====\n\n")
    report.write(f"Total events: {total_events}\n")
    report.write(f"Invalid records: {invalid_records}\n")

    report.write("\n===== ORIGINAL VS CLEANED =====\n")

    for filename, cleaned in events_by_file.items():
        original = original_counts[filename]

        difference = (
            cleaned - original
            if original is not None
            else "UNKNOWN"
        )

        report.write(
            f"{filename} | Original: {original} | "
            f"Cleaned: {cleaned} | Difference: {difference}\n"
        )

    report.write("\n===== EVENT IDENTIFIERS =====\n")
    report.write(f"Unique IDs: {len(seen_event_ids)}\n")
    report.write(f"Duplicates: {duplicate_ids}\n")

    report.write("\n===== MISSING IDENTIFIERS / NAMES =====\n")
    write_counter(report, missing_ids)

    report.write("\n===== UNRESOLVED FLAGS =====\n")
    write_counter(report, unresolved_flags)

    for category, values in unknown_references.items():
        report.write(
            f"\n===== UNKNOWN {category.upper()} IDS =====\n"
        )
        report.write(f"Unique IDs: {len(values)}\n")
        report.write(
            f"Total references: {sum(values.values())}\n"
        )
        write_counter(report, values)

    report.write("\n===== EVENTS BY COMPETITION =====\n")
    write_counter(report, competition_counts)

    report.write("\n===== EVENT TYPES =====\n")
    write_counter(report, event_types)

    report.write("\n===== SUBEVENT TYPES =====\n")
    write_counter(report, subevent_types)

    report.write("\n===== SHOT ATTEMPTS =====\n")
    write_counter(report, shot_types)

    total_shots = sum(shot_types.values())
    total_goals = sum(goals_by_shot_type.values())

    report.write(f"Total shots: {total_shots}\n")
    report.write(f"Total goals tagged: {total_goals}\n")

    if total_shots:
        report.write(
            f"Goal percentage: "
            f"{100 * total_goals / total_shots:.2f}%\n"
        )

    report.write("\n===== GOALS BY SHOT TYPE =====\n")
    write_counter(report, goals_by_shot_type)

    report.write("\n===== MATCH PERIODS =====\n")
    write_counter(report, period_counts)

    report.write("\n===== POSITION QUALITY =====\n")
    report.write(f"Total positions: {positions_total}\n")
    report.write(
        f"Invalid positions: {len(invalid_positions)}\n"
    )
    report.write(
        f"Events without positions: {events_without_positions}\n"
    )

    report.write("\n===== INVALID POSITION EXAMPLES =====\n")
    for item in invalid_positions[:30]:
        report.write(
            json.dumps(item, ensure_ascii=False, default=str)
            + "\n"
        )

    report.write("\n===== TIME QUALITY =====\n")
    report.write(
        f"Invalid eventSec: {invalid_event_times}\n"
    )
    report.write(
        f"Negative eventSec: {negative_event_times}\n"
    )

    report.write("\n===== FIELD COVERAGE =====\n")

    for field in sorted(field_presence):
        report.write(
            f"{field} | "
            f"Present: {field_presence[field]}/{total_events} | "
            f"Missing/empty: {null_fields[field]} | "
            f"Types: {dict(field_types[field])}\n"
        )


print("\n===== VALIDATION COMPLETED =====")
print(f"Total events: {total_events:,}")
print(f"Duplicate IDs: {duplicate_ids}")
print(f"Invalid positions: {len(invalid_positions)}")
print(f"Total shot attempts: {sum(shot_types.values()):,}")
print(f"Report: {REPORT_FILE}")
