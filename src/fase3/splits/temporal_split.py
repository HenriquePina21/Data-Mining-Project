"""Create the fixed chronological 75/25 Premier League split by shot count.

Run from the project root: python src/fase3/splits/temporal_split.py
Does not train a model. Matches with identical kickoff times stay together.
"""

import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ijson

BASE_DIR = Path(__file__).resolve().parents[3]
INPUT_FILE = BASE_DIR / "data" / "processed" / "shots" / "premier_league_shots.json"
MODEL_DIR = BASE_DIR / "data" / "processed" / "modeling"
TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"
PENALTIES_FILE = MODEL_DIR / "premier_league_penalties.csv"
SPLIT_METADATA_FILE = MODEL_DIR / "premier_league_split_metadata.json"
TRAIN_RATIO = 0.75
CSV_COLUMNS = [
    "event_id", "match_id", "match_date_utc", "player_id", "team_id",
    "shot_type", "match_period", "distance_to_goal_m", "shot_angle_deg",
    "coordinate_status", "is_goal",
]


def parse_date(shot):
    match = (shot.get("source_event") or {}).get("match") or {}
    value = match.get("date_utc")
    if not value:
        raise ValueError(f"Match date missing for match {shot.get('match_id')}")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] for key in CSV_COLUMNS})


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(INPUT_FILE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    penalties = []
    match_dates = {}
    excluded = Counter()
    seen_event_ids = set()

    print("Reading shots from Premier League...")
    with INPUT_FILE.open("rb") as file:
        for shot in ijson.items(file, "item", use_float=True):
            event_id = shot.get("event_id")
            if event_id in seen_event_ids:
                raise ValueError(f"Duplicated shot event ID: {event_id}")
            seen_event_ids.add(event_id)

            shot_type = shot.get("shot_type")
            match_period = shot.get("match_period")
            features = shot.get("features") or {}
            target = (shot.get("target") or {}).get("is_goal")
            match_id = shot.get("match_id")
            if match_id is None or target not in (0, 1):
                raise ValueError(f"Missing match/invalid target: event {event_id}")

            date = parse_date(shot)
            if match_id in match_dates and match_dates[match_id] != date:
                raise ValueError(f"Different kickoff dates for match {match_id}")
            match_dates[match_id] = date

            row = {
                "event_id": event_id,
                "match_id": match_id,
                "match_date_utc": date.isoformat(),
                "player_id": shot.get("player_id"),
                "team_id": shot.get("team_id"),
                "shot_type": shot_type,
                "match_period": match_period,
                "distance_to_goal_m": features.get("distance_to_goal_m"),
                "shot_angle_deg": features.get("shot_angle_deg"),
                "coordinate_status": (shot.get("quality") or {}).get("coordinate_status"),
                "is_goal": int(target),
            }
            if shot_type == "Penalty":
                penalties.append(row)
                excluded["penalty"] += 1
                continue
            if match_period == "P":
                excluded["shootout_non_penalty"] += 1
                continue

            distance = row["distance_to_goal_m"]
            angle = row["shot_angle_deg"]
            if distance is None or angle is None:
                excluded["missing_spatial_features"] += 1
                continue
            if not (math.isfinite(float(distance)) and math.isfinite(float(angle))):
                excluded["nonfinite_spatial_features"] += 1
                continue
            records.append(row)

    if not records:
        raise ValueError("No valid non-penalty shots found")

    counts = Counter(row["match_id"] for row in records)
    ordered_matches = sorted(counts, key=lambda match_id: (match_dates[match_id], match_id))
    cumulative = [0]
    for match_id in ordered_matches:
        cumulative.append(cumulative[-1] + counts[match_id])

    valid_boundaries = [
        i for i in range(1, len(ordered_matches))
        if match_dates[ordered_matches[i - 1]] < match_dates[ordered_matches[i]]
    ]
    if not valid_boundaries:
        raise ValueError("Cannot find a strictly temporal train/test boundary")

    target_count = len(records) * TRAIN_RATIO
    split_index = min(valid_boundaries, key=lambda i: (abs(cumulative[i] - target_count), i))
    train_ids = set(ordered_matches[:split_index])
    test_ids = set(ordered_matches[split_index:])
    assert train_ids.isdisjoint(test_ids)
    last_train = max(match_dates[mid] for mid in train_ids)
    first_test = min(match_dates[mid] for mid in test_ids)
    assert last_train < first_test

    train = sorted(
        (row for row in records if row["match_id"] in train_ids),
        key=lambda r: (r["match_date_utc"], r["match_id"], r["event_id"]),
    )
    test = sorted(
        (row for row in records if row["match_id"] in test_ids),
        key=lambda r: (r["match_date_utc"], r["match_id"], r["event_id"]),
    )
    if len(train) + len(test) != len(records):
        raise AssertionError("Some observations were lost in the split")
    if not ({r['match_id'] for r in train}.isdisjoint({r['match_id'] for r in test})):
        raise AssertionError("Match leakage detected")

    metadata = {
        "dataset": "Premier League 2017/18 (non-penalty shots)",
        "split_description": "~75/25 by SHOT COUNT, chronological, entire matches kept together",
        "train_ratio_target": TRAIN_RATIO,
        "total_shots": len(records),
        "total_goals": sum(r["is_goal"] for r in records),
        "train_shots": len(train),
        "test_shots": len(test),
        "train_matches": len(train_ids),
        "test_matches": len(test_ids),
        "train_goals": sum(r["is_goal"] for r in train),
        "test_goals": sum(r["is_goal"] for r in test),
        "last_train_kickoff_utc": last_train.isoformat(),
        "first_test_kickoff_utc": first_test.isoformat(),
        "penalties": len(penalties),
        "excluded": dict(excluded),
        "train_match_ids": sorted(train_ids),
        "test_match_ids": sorted(test_ids),
    }

    write_csv(TRAIN_FILE, train)
    write_csv(TEST_FILE, test)
    write_csv(PENALTIES_FILE, penalties)
    SPLIT_METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Train: {len(train)} shots / {len(train_ids)} matches / {metadata['train_goals']} goals")
    print(f"Test: {len(test)} shots / {len(test_ids)} matches / {metadata['test_goals']} goals")
    print(f"Last train kickoff (UTC): {last_train.isoformat()}")
    print(f"First test kickoff (UTC): {first_test.isoformat()}")
    print(f"Penalties stored separately: {len(penalties)}")
    print(f"Split metadata: {SPLIT_METADATA_FILE}")


if __name__ == "__main__":
    main()
