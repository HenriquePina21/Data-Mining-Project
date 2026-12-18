
"""
Create Multi-League training dataset for xG models.

Domestic leagues:
- England (official training split)
- France
- Germany
- Italy
- Spain

Only matches starting on or before the official
Premier League training cutoff are included.

Run:
    python src/fase3/splits/expanded_training_dataset.py
"""

import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ijson


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

CLEANED_DIR = (
    BASE_DIR / "data" / "processed" / "cleaned"
)

MODEL_DIR = (
    BASE_DIR / "data" / "processed" / "modeling"
)

PL_TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
PL_TEST_FILE = MODEL_DIR / "premier_league_test.csv"

SPLIT_METADATA_FILE = (
    MODEL_DIR / "premier_league_split_metadata.json"
)

OUTPUT_FILE = MODEL_DIR / "multileague_train.csv"
REPORT_FILE = MODEL_DIR / "multileague_train_report.txt"
METADATA_FILE = MODEL_DIR / "multileague_train_metadata.json"

OTHER_LEAGUES = [
    "France",
    "Germany",
    "Italy",
    "Spain",
]

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

CSV_COLUMNS = [
    "event_id",
    "match_id",
    "match_date_utc",
    "player_id",
    "team_id",
    "competition",
    "shot_type",
    "match_period",
    "distance_to_goal_m",
    "shot_angle_deg",
    "is_goal",
]


# ============================================================
# DATE
# ============================================================

def parse_date(value):
    if not value:
        raise ValueError("Missing match date")

    date = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)

    return date.astimezone(timezone.utc)


# ============================================================
# SHOT GEOMETRY
# ============================================================

def calculate_geometry(x, y):
    """
    Wyscout coordinates:
        x: 0-100 towards opponent goal
        y: 0-100 across pitch

    Opponent goal centre:
        (105m, 34m)
    """

    x_m = float(x) / 100.0 * PITCH_LENGTH
    y_m = float(y) / 100.0 * PITCH_WIDTH

    goal_x = PITCH_LENGTH
    goal_y = PITCH_WIDTH / 2.0

    dx = goal_x - x_m
    dy = goal_y - y_m

    distance = math.hypot(dx, dy)

    half_goal = GOAL_WIDTH / 2.0

    # Vectors from shot position to the two posts.
    ax = dx
    ay = goal_y - half_goal - y_m

    bx = dx
    by = goal_y + half_goal - y_m

    cross = ax * by - ay * bx
    dot = ax * bx + ay * by

    angle = math.degrees(
        math.atan2(abs(cross), dot)
    )

    return distance, angle


# ============================================================
# EVENT CLASSIFICATION
# ============================================================

def get_name(value):
    if isinstance(value, dict):
        return str(value.get("name") or "")

    return str(value or "")


def classify_shot(event):
    event_name = get_name(
        event.get("event")
    ).strip().lower()

    subevent_name = get_name(
        event.get("subEvent")
    ).strip().lower()

    if subevent_name == "penalty":
        return "Penalty"

    if event_name == "shot":
        return "Shot"

    if subevent_name == "free kick shot":
        return "Free kick shot"

    return None


def is_goal_event(event):
    """
    Wyscout goal tag: ID 101.
    Cleaned data may also contain tag name 'Goal'.
    """

    for tag in event.get("tags") or []:
        if isinstance(tag, dict):
            tag_id = tag.get("id")
            tag_name = str(
                tag.get("name") or ""
            ).strip().lower()

            if str(tag_id) == "101":
                return 1

            if tag_name == "goal":
                return 1

        elif str(tag) == "101":
            return 1

    return 0


def get_id(value):
    if isinstance(value, dict):
        return value.get("id")

    return value


# ============================================================
# READ OFFICIAL PREMIER LEAGUE TRAIN
# ============================================================

def read_premier_league_train():
    if not PL_TRAIN_FILE.is_file():
        raise FileNotFoundError(PL_TRAIN_FILE)

    records = []

    with PL_TRAIN_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "match_date_utc": row["match_date_utc"],
                "player_id": row["player_id"],
                "team_id": row["team_id"],
                "competition": "England",
                "shot_type": row["shot_type"],
                "match_period": row["match_period"],
                "distance_to_goal_m": float(
                    row["distance_to_goal_m"]
                ),
                "shot_angle_deg": float(
                    row["shot_angle_deg"]
                ),
                "is_goal": int(row["is_goal"]),
            })

    return records


def read_test_event_ids():
    with PL_TEST_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return {
            int(row["event_id"])
            for row in csv.DictReader(file)
        }


# ============================================================
# READ OTHER LEAGUES
# ============================================================

def read_league(league, cutoff):
    path = (
        CLEANED_DIR
        / f"events_{league}_cleaned.json"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []
    excluded = Counter()
    match_dates = {}

    print(f"\nReading {league}...")

    with path.open("rb") as file:
        for event in ijson.items(
            file,
            "item",
            use_float=True
        ):
            shot_type = classify_shot(event)

            if shot_type is None:
                continue

            if shot_type == "Penalty":
                excluded["penalty"] += 1
                continue

            period = event.get("matchPeriod")

            if period == "P":
                excluded["shootout"] += 1
                continue

            match = event.get("match") or {}
            match_id = get_id(match)

            if match_id is None:
                excluded["missing_match"] += 1
                continue

            date_value = (
                match.get("date_utc")
                if isinstance(match, dict)
                else None
            )

            if not date_value:
                raise ValueError(
                    f"Missing kickoff date: "
                    f"{league}, match {match_id}"
                )

            date = parse_date(date_value)

            if (
                match_id in match_dates
                and match_dates[match_id] != date
            ):
                raise ValueError(
                    f"Inconsistent match date: {match_id}"
                )

            match_dates[match_id] = date

            if date > cutoff:
                excluded["after_cutoff"] += 1
                continue

            positions = event.get("positions") or []

            if not positions:
                excluded["missing_position"] += 1
                continue

            position = positions[0]

            if not isinstance(position, dict):
                excluded["invalid_position"] += 1
                continue

            x = position.get("x")
            y = position.get("y")

            if x is None or y is None:
                excluded["missing_coordinates"] += 1
                continue

            x = float(x)
            y = float(y)

            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and 0 <= x <= 100
                and 0 <= y <= 100
            ):
                excluded["invalid_coordinates"] += 1
                continue

            distance, angle = calculate_geometry(x, y)

            event_id = event.get("id")

            if event_id is None:
                excluded["missing_event_id"] += 1
                continue

            records.append({
                "event_id": int(event_id),
                "match_id": int(match_id),
                "match_date_utc": date.isoformat(),
                "player_id": get_id(event.get("player")),
                "team_id": get_id(event.get("team")),
                "competition": league,
                "shot_type": shot_type,
                "match_period": period,
                "distance_to_goal_m": distance,
                "shot_angle_deg": angle,
                "is_goal": is_goal_event(event),
            })

    print(f"Included shots: {len(records)}")
    print(f"Goals: {sum(r['is_goal'] for r in records)}")
    print(f"Excluded: {dict(excluded)}")

    return records, excluded


# ============================================================
# SAVE DATA
# ============================================================

def write_csv(records):
    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        writer.writeheader()
        writer.writerows(records)


# ============================================================
# MAIN
# ============================================================

def main():
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not SPLIT_METADATA_FILE.is_file():
        raise FileNotFoundError(
            SPLIT_METADATA_FILE
        )

    metadata = json.loads(
        SPLIT_METADATA_FILE.read_text(
            encoding="utf-8"
        )
    )

    cutoff = parse_date(
        metadata["last_train_kickoff_utc"]
    )

    first_test = parse_date(
        metadata["first_test_kickoff_utc"]
    )

    if cutoff >= first_test:
        raise ValueError(
            "Invalid official temporal split"
        )

    print("===== MULTILEAGUE DATASET =====")
    print(f"Training cutoff: {cutoff.isoformat()}")

    england = read_premier_league_train()

    if len(england) != metadata["train_shots"]:
        raise ValueError(
            "Official Premier League train count mismatch"
        )

    if any(
        parse_date(r["match_date_utc"]) > cutoff
        for r in england
    ):
        raise ValueError(
            "Premier League train contains future matches"
        )

    test_ids = read_test_event_ids()

    all_records = list(england)

    exclusions = {}
    seen_ids = {
        record["event_id"]
        for record in england
    }

    if len(seen_ids) != len(england):
        raise ValueError(
            "Duplicate events in English training data"
        )

    for league in OTHER_LEAGUES:
        records, excluded = read_league(
            league,
            cutoff
        )

        exclusions[league] = dict(excluded)

        for record in records:
            event_id = record["event_id"]

            if event_id in seen_ids:
                raise ValueError(
                    f"Duplicate event ID: {event_id}"
                )

            if event_id in test_ids:
                raise ValueError(
                    f"Test leakage: event {event_id}"
                )

            seen_ids.add(event_id)
            all_records.append(record)

    all_records.sort(
        key=lambda r: (
            r["match_date_utc"],
            r["match_id"],
            r["event_id"]
        )
    )

    counts = Counter(
        r["competition"] for r in all_records
    )

    goals = Counter()

    for record in all_records:
        goals[record["competition"]] += (
            record["is_goal"]
        )

    report = [
        "===== MULTILEAGUE TRAIN DATASET =====",
        "",
        f"Cutoff UTC: {cutoff.isoformat()}",
        f"Total shots: {len(all_records)}",
        f"Total goals: {sum(goals.values())}",
        "",
        "===== BY LEAGUE =====",
    ]

    for league in ["England"] + OTHER_LEAGUES:
        n = counts[league]
        g = goals[league]

        rate = g / n if n else 0.0

        report.append(
            f"{league}: {n} shots, "
            f"{g} goals, "
            f"conversion={rate:.4%}"
        )

    report.extend([
        "",
        "===== EXCLUSIONS =====",
    ])

    for league, values in exclusions.items():
        report.append(
            f"{league}: {values}"
        )

    write_csv(all_records)

    REPORT_FILE.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    output_metadata = {
        "dataset": "Multileague domestic training",
        "cutoff_utc": cutoff.isoformat(),
        "total_shots": len(all_records),
        "total_goals": sum(goals.values()),
        "shots_by_league": dict(counts),
        "goals_by_league": dict(goals),
        "excluded": exclusions,
        "official_test_shots": metadata["test_shots"],
    }

    METADATA_FILE.write_text(
        json.dumps(
            output_metadata,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    print("\n".join(report))
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
