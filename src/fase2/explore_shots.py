
from pathlib import Path
from collections import Counter, defaultdict
from decimal import Decimal
import ijson

BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = BASE_DIR / "data" / "processed" / "cleaned"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "shots_exploration.txt"

SHOT_NAMES = {"Shot", "Free kick shot", "Penalty"}

shots_by_competition = Counter()
goals_by_competition = Counter()

shots_by_type = Counter()
goals_by_type = Counter()

shots_by_period = Counter()
goals_by_period = Counter()

shots_by_position = Counter()
goals_by_position = Counter()

shots_by_file = Counter()

missing_players = Counter()
missing_positions = Counter()
invalid_positions = Counter()
unresolved_references = Counter()

shots_by_match = Counter()
shot_examples = []

total_shots = 0
total_goals = 0


def read_events(path):
    with open(path, "rb") as file:
        yield from ijson.items(file, "item")


def get_info(record, field):
    value = record.get(field)
    return value if isinstance(value, dict) else {}


def is_valid_coordinate(position):
    if not isinstance(position, dict):
        return False

    x = position.get("x")
    y = position.get("y")

    number_types = (int, float, Decimal)

    return (
        isinstance(x, number_types)
        and not isinstance(x, bool)
        and isinstance(y, number_types)
        and not isinstance(y, bool)
        and 0 <= x <= 100
        and 0 <= y <= 100
    )


files = sorted(CLEANED_DIR.glob("events_*_cleaned.json"))

if not files:
    raise FileNotFoundError(
        f"No cleaned events found in: {CLEANED_DIR}"
    )


for path in files:
    print(f"Analysing: {path.name}")

    for record in read_events(path):
        event_info = get_info(record, "event")
        subevent_info = get_info(record, "subEvent")

        event_name = event_info.get("name")
        subevent_name = subevent_info.get("name")

        # Include normal shots, direct free kicks
        # and penalties.
        is_shot = (
            event_info.get("id") == 10
            or subevent_name in SHOT_NAMES
        )

        if not is_shot:
            continue

        total_shots += 1
        shots_by_file[path.name] += 1

        match = get_info(record, "match")
        player = get_info(record, "player")

        competition = (
            match.get("competition_name") or "UNKNOWN"
        )

        match_id = match.get("id")
        period = record.get("matchPeriod") or "UNKNOWN"
        shot_type = subevent_name or "UNKNOWN"
        position_name = player.get("position") or "UNKNOWN"

        tags = record.get("tags", [])

        tag_ids = set()

        if isinstance(tags, list):
            tag_ids = {
                str(tag["id"])
                for tag in tags
                if isinstance(tag, dict)
                and tag.get("id") is not None
            }

        is_goal = "101" in tag_ids

        shots_by_competition[competition] += 1
        shots_by_type[shot_type] += 1
        shots_by_period[period] += 1
        shots_by_position[position_name] += 1

        if match_id is not None:
            shots_by_match[str(match_id)] += 1

        if is_goal:
            total_goals += 1

            goals_by_competition[competition] += 1
            goals_by_type[shot_type] += 1
            goals_by_period[period] += 1
            goals_by_position[position_name] += 1

        # Player quality
        if player.get("id") in (None, 0, "0"):
            missing_players["missing_player_id"] += 1

        elif player.get("resolved") is False:
            unresolved_references["player"] += 1

        # Match / team quality
        if match.get("resolved") is False:
            unresolved_references["match"] += 1

        team = get_info(record, "team")

        if team.get("resolved") is False:
            unresolved_references["team"] += 1

        # Position quality: use only the first
        # coordinate, without transforming it.
        positions = record.get("positions")

        if not isinstance(positions, list) or not positions:
            missing_positions["no_position"] += 1

        elif not is_valid_coordinate(positions[0]):
            invalid_positions[shot_type] += 1

        # Save a small sample for inspection
        if len(shot_examples) < 15:
            first_position = (
                positions[0]
                if isinstance(positions, list) and positions
                else None
            )

            shot_examples.append({
                "event_id": record.get("id"),
                "match_id": match_id,
                "competition": competition,
                "player": player.get("name"),
                "team": team.get("name"),
                "type": shot_type,
                "period": period,
                "position": first_position,
                "goal": is_goal
            })

    print(f"  Shots: {shots_by_file[path.name]:,}")


def write_conversion_table(report, title, shots, goals):
    report.write(f"\n===== {title} =====\n")
    report.write(
        f"{'Category':35} {'Shots':>10} "
        f"{'Goals':>10} {'Conversion':>12}\n"
    )

    for category, count in shots.most_common():
        goal_count = goals[category]
        rate = 100 * goal_count / count if count else 0

        report.write(
            f"{str(category)[:35]:35} "
            f"{count:>10} "
            f"{goal_count:>10} "
            f"{rate:>11.2f}%\n"
        )


with open(OUTPUT_FILE, "w", encoding="utf-8") as report:

    report.write("===== SHOTS EXPLORATORY ANALYSIS =====\n\n")
    report.write(f"Total shots: {total_shots}\n")
    report.write(f"Total goals: {total_goals}\n")

    conversion = (
        100 * total_goals / total_shots
        if total_shots else 0
    )

    report.write(
        f"Overall conversion: {conversion:.2f}%\n"
    )

    write_conversion_table(
        report,
        "SHOTS BY COMPETITION",
        shots_by_competition,
        goals_by_competition
    )

    write_conversion_table(
        report,
        "SHOTS BY TYPE",
        shots_by_type,
        goals_by_type
    )

    write_conversion_table(
        report,
        "SHOTS BY MATCH PERIOD",
        shots_by_period,
        goals_by_period
    )

    write_conversion_table(
        report,
        "SHOTS BY PLAYER POSITION",
        shots_by_position,
        goals_by_position
    )

    report.write("\n===== SHOTS BY FILE =====\n")
    for filename, count in shots_by_file.items():
        report.write(f"{filename}: {count}\n")

    report.write("\n===== DATA QUALITY =====\n")
    report.write(
        f"Missing player IDs: "
        f"{sum(missing_players.values())}\n"
    )
    report.write(
        f"Missing shot positions: "
        f"{sum(missing_positions.values())}\n"
    )
    report.write(
        f"Invalid first positions: "
        f"{sum(invalid_positions.values())}\n"
    )

    report.write("\nUnresolved references:\n")
    for category, count in unresolved_references.items():
        report.write(f"{category}: {count}\n")

    report.write("\nInvalid positions by shot type:\n")
    for category, count in invalid_positions.items():
        report.write(f"{category}: {count}\n")

    report.write("\n===== MATCH STATISTICS =====\n")
    report.write(
        f"Matches containing shots: {len(shots_by_match)}\n"
    )

    if shots_by_match:
        report.write(
            f"Average shots per match: "
            f"{sum(shots_by_match.values()) / len(shots_by_match):.2f}\n"
        )

    report.write("\n===== FIRST 15 SHOT EXAMPLES =====\n")

    for shot in shot_examples:
        report.write(
            f"\nEvent: {shot['event_id']}\n"
            f"Match: {shot['match_id']}\n"
            f"Competition: {shot['competition']}\n"
            f"Player: {shot['player']}\n"
            f"Team: {shot['team']}\n"
            f"Type: {shot['type']}\n"
            f"Period: {shot['period']}\n"
            f"Position: {shot['position']}\n"
            f"Goal: {shot['goal']}\n"
        )

print("\n===== EXPLORATION COMPLETED =====")
print(f"Shots: {total_shots:,}")
print(f"Goals: {total_goals:,}")
print(f"Report: {OUTPUT_FILE}")
