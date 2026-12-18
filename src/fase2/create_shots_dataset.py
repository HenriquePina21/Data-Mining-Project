
import json
import math
from collections import Counter
from pathlib import Path

import ijson


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "events_England_cleaned.json"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "shots"
OUTPUT_FILE = OUTPUT_DIR / "premier_league_shots.json"

REPORT_FILE = (
    BASE_DIR / "results" / "premier_league_shots_report.txt"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ==================================================
# FIELD DIMENSIONS IN METRES
# ==================================================

FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0
GOAL_WIDTH = 7.32

GOAL_X = FIELD_LENGTH
GOAL_Y = FIELD_WIDTH / 2

LEFT_POST_Y = GOAL_Y - GOAL_WIDTH / 2
RIGHT_POST_Y = GOAL_Y + GOAL_WIDTH / 2

SHOT_NAMES = {"Shot", "Free kick shot", "Penalty"}


# ==================================================
# HELPERS
# ==================================================

def get_info(record, field):
    value = record.get(field)
    return value if isinstance(value, dict) else {}


def is_shot(record):
    event = get_info(record, "event")
    subevent = get_info(record, "subEvent")

    return (
        event.get("id") == 10
        or subevent.get("name") in SHOT_NAMES
    )


def is_goal(record):
    tags = record.get("tags") or []

    return any(
        isinstance(tag, dict)
        and str(tag.get("id")) == "101"
        for tag in tags
    )


def valid_coordinate(x, y):
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and isinstance(y, (int, float))
        and not isinstance(y, bool)
        and math.isfinite(x)
        and math.isfinite(y)
        and 0 <= x <= 100
        and 0 <= y <= 100
    )


def calculate_spatial_features(x, y):
    """
    Wyscout coordinates:
        x: 0 to 100, attacking towards x=100
        y: 0 to 100, width of pitch

    Returns:
        Distance to goal centre, in metres
        Angle between goalposts, in degrees
    """

    shot_x = x / 100 * FIELD_LENGTH
    shot_y = y / 100 * FIELD_WIDTH

    # Distance to goal centre
    dx = GOAL_X - shot_x
    dy = GOAL_Y - shot_y

    distance = math.hypot(dx, dy)

    # Vectors from shot position to each goalpost
    v1_x = GOAL_X - shot_x
    v1_y = LEFT_POST_Y - shot_y

    v2_x = GOAL_X - shot_x
    v2_y = RIGHT_POST_Y - shot_y

    # Angle between the vectors, using cross/dot products
    cross = abs(v1_x * v2_y - v1_y * v2_x)
    dot = v1_x * v2_x + v1_y * v2_y

    if (v1_x == 0 and v1_y == 0) or (
        v2_x == 0 and v2_y == 0
    ):
        angle = None
    else:
        angle = math.degrees(math.atan2(cross, dot))

    return (
        round(distance, 4),
        round(angle, 4) if angle is not None else None
    )


def coordinate_status(x, y, shot_type):
    """
    Mark observations for later review.
    Never alter the original coordinates.
    """

    if not valid_coordinate(x, y):
        return "invalid"

    if shot_type == "Penalty" and (
        x < 85 or x > 95 or abs(y - 50) > 5
    ):
        return "atypical_penalty"

    if x < 50:
        return "long_range_or_orientation_check"

    return "standard"


# ==================================================
# STATISTICS
# ==================================================

stats = Counter()

shots_by_type = Counter()
goals_by_type = Counter()

coordinate_flags = Counter()

distance_values = []
angle_values = []

seen_ids = set()
duplicate_ids = 0


# ==================================================
# PROCESS PREMIER LEAGUE EVENTS
# ==================================================

print("Creating Premier League shots dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

with open(INPUT_FILE, "rb") as source, open(
    OUTPUT_FILE, "w", encoding="utf-8"
) as destination:

    destination.write("[\n")

    first = True

    for record in ijson.items(source, "item", use_float=True):

        stats["events_read"] += 1

        if not is_shot(record):
            continue

        event_id = record.get("id")
        match = get_info(record, "match")
        player = get_info(record, "player")
        team = get_info(record, "team")
        subevent = get_info(record, "subEvent")

        shot_type = subevent.get("name") or "UNKNOWN"
        goal = is_goal(record)
        period = record.get("matchPeriod")

        positions = record.get("positions") or []
        first_position = positions[0] if positions else {}

        if not isinstance(first_position, dict):
            first_position = {}

        x = first_position.get("x")
        y = first_position.get("y")

        status = coordinate_status(x, y, shot_type)

        if valid_coordinate(x, y):
            distance, angle = calculate_spatial_features(
                x, y
            )
            distance_values.append(distance)

            if angle is not None:
                angle_values.append(angle)
        else:
            distance = None
            angle = None

        # Period P corresponds to penalty shootouts,
        # which will not be used in the main xG sample.
        is_shootout = period == "P"

        # This is a flag, not a deletion.
        eligible_for_baseline = (
            not is_shootout
            and distance is not None
            and angle is not None
        )

        shot = {
            "event_id": event_id,

            "match_id": match.get("id"),
            "player_id": player.get("id"),
            "team_id": team.get("id"),

            "competition": match.get("competition_name"),
            "shot_type": shot_type,
            "match_period": period,
            "event_sec": record.get("eventSec"),

            "features": {
                "x": x,
                "y": y,
                "distance_to_goal_m": distance,
                "shot_angle_deg": angle
            },

            "target": {
                "is_goal": int(goal)
            },

            "quality": {
                "coordinate_status": status,
                "is_penalty_shootout": is_shootout,
                "eligible_for_baseline": eligible_for_baseline
            },

            # Full original enriched record retained.
            # Do not use this object directly as model X:
            # it includes outcome-related tags.
            "source_event": record
        }

        if not first:
            destination.write(",\n")

        json.dump(
            shot,
            destination,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":")
        )

        first = False

        stats["total_shots"] += 1
        stats["total_goals"] += int(goal)
        stats["eligible_for_baseline"] += int(
            eligible_for_baseline
        )
        stats["shootout_shots"] += int(is_shootout)
        stats["missing_player_ids"] += int(
            player.get("id") in (None, 0)
        )
        stats["invalid_coordinates"] += int(
            status == "invalid"
        )

        shots_by_type[shot_type] += 1
        goals_by_type[shot_type] += int(goal)
        coordinate_flags[status] += 1

        if event_id in seen_ids:
            duplicate_ids += 1
        else:
            seen_ids.add(event_id)

    destination.write("\n]\n")


# ==================================================
# VALIDATION REPORT
# ==================================================

with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write(
        "===== PREMIER LEAGUE SHOTS DATASET =====\n\n"
    )

    report.write(
        f"Events read: {stats['events_read']}\n"
    )
    report.write(
        f"Total shots: {stats['total_shots']}\n"
    )
    report.write(
        f"Total goals: {stats['total_goals']}\n"
    )

    if stats["total_shots"]:
        conversion = (
            100 * stats["total_goals"]
            / stats["total_shots"]
        )
        report.write(
            f"Conversion rate: {conversion:.2f}%\n"
        )

    report.write(
        f"Duplicate shot IDs: {duplicate_ids}\n"
    )
    report.write(
        f"Missing player IDs: "
        f"{stats['missing_player_ids']}\n"
    )
    report.write(
        f"Invalid coordinates: "
        f"{stats['invalid_coordinates']}\n"
    )
    report.write(
        f"Shootout attempts: {stats['shootout_shots']}\n"
    )
    report.write(
        f"Eligible for baseline: "
        f"{stats['eligible_for_baseline']}\n"
    )

    report.write("\n===== SHOT TYPES =====\n")

    for name, count in shots_by_type.most_common():
        goals = goals_by_type[name]
        rate = 100 * goals / count

        report.write(
            f"{name}: {count} shots, "
            f"{goals} goals, {rate:.2f}%\n"
        )

    report.write("\n===== COORDINATE QUALITY =====\n")

    for status, count in coordinate_flags.items():
        report.write(f"{status}: {count}\n")

    report.write("\n===== SPATIAL FEATURES =====\n")

    if distance_values:
        report.write(
            f"Minimum distance: {min(distance_values):.2f} m\n"
        )
        report.write(
            f"Maximum distance: {max(distance_values):.2f} m\n"
        )
        report.write(
            f"Average distance: "
            f"{sum(distance_values) / len(distance_values):.2f} m\n"
        )

    if angle_values:
        report.write(
            f"Minimum angle: {min(angle_values):.2f} degrees\n"
        )
        report.write(
            f"Maximum angle: {max(angle_values):.2f} degrees\n"
        )
        report.write(
            f"Average angle: "
            f"{sum(angle_values) / len(angle_values):.2f} degrees\n"
        )


print("\n===== COMPLETED =====")
print(f"Events read: {stats['events_read']:,}")
print(f"Shots: {stats['total_shots']:,}")
print(f"Goals: {stats['total_goals']:,}")
print(f"Duplicate IDs: {duplicate_ids}")
print(f"Dataset: {OUTPUT_FILE}")
print(f"Report: {REPORT_FILE}")
