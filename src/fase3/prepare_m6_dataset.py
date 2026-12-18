
"""
M6 - ETAPA 1
Criar dataset de remates para o modelo hierárquico espacial.

Ficheiro:
    src/fase3/prepare_m6_dataset.py

Execução:
    python src/fase3/prepare_m6_dataset.py

Outputs:
    data/processed/m6/m6_train.csv
    data/processed/m6/m6_test.csv
    results/m6/dataset_diagnostics.json

Regras:
- Preserva o split oficial Premier League.
- Outras competições: apenas jogos anteriores ao teste.
- Exclui penáltis.
- Identifica pé dominante, não dominante e cabeça/outra.
- Preserva lateralidade espacial.
- Bloqueia a avaliação se faltarem eventos do teste oficial.
"""

import argparse
import csv
import json
import math

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import ijson


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data" / "raw"
MODEL = ROOT / "data" / "processed" / "modeling"
OUTPUT = ROOT / "data" / "processed" / "m6"
REPORTS = ROOT / "results" / "m6"

COMPETITIONS = (
    "England",
    "France",
    "Germany",
    "Italy",
    "Spain",
    "European_Championship",
    "World_Cup",
)

GOAL_WIDTH = 7.32

COLUMNS = [
    "event_id",
    "match_id",
    "match_date_utc",
    "competition",
    "player_id",
    "player_name",
    "preferred_foot",
    "shot_foot",
    "finish_type",
    "is_weak_foot",
    "x_m",
    "y_m",
    "lateral_y_m",
    "distance_to_goal_m",
    "shot_angle_deg",
    "foot_lateral_interaction",
    "match_period",
    "is_goal",
    "split",
]


# ============================================================
# FILES
# ============================================================

def read_json_array(path):
    with path.open("rb") as stream:
        yield from ijson.items(
            stream,
            "item",
            use_float=True,
        )


def find_json(kind, competition=None):
    if competition:
        filename = f"{kind}_{competition}.json"
    else:
        filename = f"{kind}.json"

    candidates = [
        RAW / filename,
        RAW / kind / filename,
        ROOT / "data/processed/cleaned" / filename,
        ROOT / "data/processed/cleaned"
        / filename.replace(".json", "_cleaned.json"),
    ]

    return next(
        (p for p in candidates if p.is_file()),
        None,
    )


def parse_date(value):
    if not value:
        raise ValueError("Missing match date")

    date = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if date.tzinfo is None:
        date = date.replace(
            tzinfo=timezone.utc
        )

    return date.astimezone(
        timezone.utc
    )


def read_official_split(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        rows = list(
            csv.DictReader(stream)
        )

    result = {
        int(row["event_id"]): row
        for row in rows
    }

    if len(result) != len(rows):
        raise ValueError(
            f"Duplicate events in {path}"
        )

    return result


# ============================================================
# BODY PART
# ============================================================

def identify_shot_foot(tags):
    ids = {
        int(tag["id"])
        for tag in tags
        if isinstance(tag, dict)
        and "id" in tag
    }

    mapping = {
        401: "left",
        402: "right",
        403: "head_or_other",
    }

    selected = [
        mapping[tag_id]
        for tag_id in mapping
        if tag_id in ids
    ]

    if len(selected) != 1:
        return None

    return selected[0]


def identify_finish_type(preferred_foot, shot_foot):
    if shot_foot == "head_or_other":
        return "head_or_other"

    if preferred_foot == "both":
        return "dominant_foot"

    if shot_foot == preferred_foot:
        return "dominant_foot"

    return "weak_foot"


# ============================================================
# GEOMETRY
# ============================================================

def calculate_geometry(positions):
    if not positions:
        return None

    first = positions[0]

    if not isinstance(first, dict):
        return None

    try:
        x = float(first["x"])
        y = float(first["y"])
    except (ValueError, TypeError, KeyError):
        return None

    if not all([
        math.isfinite(x),
        math.isfinite(y),
        0 <= x <= 100,
        0 <= y <= 100,
    ]):
        return None

    # Wyscout normalized coordinates.
    x_m = x * 1.05
    y_m = y * 0.68

    goal_x = 105.0
    goal_y = 34.0

    dx = max(goal_x - x_m, 0.00001)
    lateral = y_m - goal_y

    distance = math.hypot(
        dx,
        lateral,
    )

    angle = math.degrees(
        math.atan2(
            GOAL_WIDTH * dx,
            dx**2
            + lateral**2
            - (GOAL_WIDTH / 2)**2,
        )
    )

    if angle < 0:
        angle += 180

    return {
        "x_m": round(x_m, 5),
        "y_m": round(y_m, 5),
        "lateral_y_m": round(lateral, 5),
        "distance_to_goal_m": round(
            distance, 5
        ),
        "shot_angle_deg": round(
            angle, 5
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Diagnostic only. Allows incomplete "
            "official split; not suitable for evaluation."
        ),
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # PLAYERS
    # --------------------------------------------------------

    players_path = find_json("players")

    if players_path is None:
        raise FileNotFoundError(
            "players.json not found"
        )

    players = {}

    for player in read_json_array(
        players_path
    ):
        player_id = player.get("wyId")

        if player_id is not None:
            players[int(player_id)] = player

    print(
        f"Players loaded: {len(players)}"
    )

    # --------------------------------------------------------
    # OFFICIAL SPLIT
    # --------------------------------------------------------

    official_train = read_official_split(
        MODEL / "premier_league_train.csv"
    )

    official_test = read_official_split(
        MODEL / "premier_league_test.csv"
    )

    train_ids = set(official_train)
    test_ids = set(official_test)

    if train_ids & test_ids:
        raise ValueError(
            "Official train/test event overlap"
        )

    cutoff = min(
        parse_date(
            row["match_date_utc"]
        )
        for row in official_test.values()
    )

    last_train = max(
        parse_date(
            row["match_date_utc"]
        )
        for row in official_train.values()
    )

    if last_train >= cutoff:
        raise ValueError(
            "Invalid official chronological split"
        )

    print(
        f"Official train: {len(train_ids)}"
    )

    print(
        f"Official test: {len(test_ids)}"
    )

    print(
        f"Test starts: {cutoff.isoformat()}"
    )

    official_ids = train_ids | test_ids

    # --------------------------------------------------------
    # COMPETITIONS
    # --------------------------------------------------------

    output = []
    observed_official = set()
    seen_events = set()

    counters = Counter()
    input_files = []

    for competition in COMPETITIONS:
        events_path = find_json(
            "events",
            competition,
        )

        matches_path = find_json(
            "matches",
            competition,
        )

        if events_path is None or matches_path is None:
            if competition in COMPETITIONS[:5]:
                raise FileNotFoundError(
                    f"Missing required files for "
                    f"{competition}: "
                    f"{events_path}, {matches_path}"
                )

            counters[
                f"optional_missing_{competition}"
            ] += 1

            continue

        input_files.append({
            "competition": competition,
            "events": str(
                events_path.relative_to(ROOT)
            ),
            "matches": str(
                matches_path.relative_to(ROOT)
            ),
        })

        match_dates = {}

        for match in read_json_array(
            matches_path
        ):
            match_id = int(
                match["wyId"]
            )

            match_dates[match_id] = (
                parse_date(
                    match["dateutc"]
                )
            )

        print(
            f"\nReading {competition}: "
            f"{len(match_dates)} matches"
        )

        for event in read_json_array(
            events_path
        ):
            event_name = event.get(
                "subEventName", ""
            )

            is_shot = (
                event.get("eventId") == 10
                or event_name == "Free kick shot"
            )

            if not is_shot:
                continue

            event_id = int(
                event["id"]
            )

            if event_id in seen_events:
                raise ValueError(
                    f"Duplicate event: {event_id}"
                )

            seen_events.add(
                event_id
            )

            if event_id in official_ids:
                observed_official.add(
                    event_id
                )

            elif competition == "England":
                counters[
                    "england_not_official_split"
                ] += 1

                continue

            match_id = int(
                event["matchId"]
            )

            if match_id not in match_dates:
                counters[
                    "missing_match_date"
                ] += 1

                continue

            match_date = match_dates[
                match_id
            ]

            # ------------------------------------------------
            # TEMPORAL SPLIT
            # ------------------------------------------------

            if event_id in test_ids:
                split = "test"

            elif event_id in train_ids:
                split = "train"

            elif match_date < cutoff:
                split = "train"

            else:
                counters[
                    "after_test_cutoff"
                ] += 1

                continue

            # ------------------------------------------------
            # EXCLUSIONS
            # ------------------------------------------------

            if (
                event.get("matchPeriod") == "P"
                or "penalty" in event_name.lower()
            ):
                counters[
                    "penalty_or_shootout"
                ] += 1

                continue

            tags = event.get(
                "tags"
            ) or []

            shot_foot = identify_shot_foot(
                tags
            )

            if shot_foot is None:
                counters[
                    "unknown_shot_body_part"
                ] += 1

                continue

            player_id = int(
                event.get("playerId") or 0
            )

            player = players.get(
                player_id,
                {},
            )

            preferred_foot = str(
                player.get("foot") or ""
            ).lower().strip()

            if preferred_foot not in ("left", "right", "both"):
                counters["unknown_preferred_foot"] += 1
                continue

            geometry = calculate_geometry(
                event.get("positions")
            )

            if geometry is None:
                counters[
                    "invalid_position"
                ] += 1

                continue

            # ------------------------------------------------
            # TARGET
            # ------------------------------------------------

            tag_ids = {
                int(tag["id"])
                for tag in tags
                if isinstance(tag, dict)
                and "id" in tag
            }

            event_goal = int(
                101 in tag_ids
            )

            if event_id in official_ids:
                source = (
                    official_train.get(event_id)
                    or official_test[event_id]
                )

                is_goal = int(
                    source["is_goal"]
                )

                if int(source["match_id"]) != match_id:
                    raise ValueError(
                        f"Match mismatch: {event_id}"
                    )

                if is_goal != event_goal:
                    raise ValueError(
                        f"Goal label mismatch: {event_id}"
                    )

            else:
                is_goal = event_goal

            # ------------------------------------------------
            # FINISH TYPE
            # ------------------------------------------------

            finish_type = identify_finish_type(
                preferred_foot,
                shot_foot,
            )

            # Signed interaction.
            # Its coefficient must be learned.
            foot_sign = {
                "right": 1,
                "left": -1,
                "head_or_other": 0,
            }[shot_foot]

            interaction = (
                geometry["lateral_y_m"]
                * foot_sign
            )

            # ------------------------------------------------
            # RECORD
            # ------------------------------------------------

            row = {
                "event_id": event_id,
                "match_id": match_id,
                "match_date_utc": (
                    match_date.isoformat()
                ),
                "competition": competition,
                "player_id": player_id,
                "player_name": player.get(
                    "shortName", ""
                ),
                "preferred_foot": preferred_foot,
                "shot_foot": shot_foot,
                "finish_type": finish_type,
                "is_weak_foot": int(
                    finish_type == "weak_foot"
                ),
                **geometry,
                "foot_lateral_interaction": round(
                    interaction, 5
                ),
                "match_period": event.get(
                    "matchPeriod", ""
                ),
                "is_goal": is_goal,
                "split": split,
            }

            output.append(row)

            counters[
                f"{competition}_{split}"
            ] += 1

    # --------------------------------------------------------
    # DATA INTEGRITY
    # --------------------------------------------------------

    missing_events = (
        official_ids - observed_official
    )

    if missing_events:
        raise ValueError(
            f"{len(missing_events)} official events "
            f"not found in Wyscout. Examples: "
            f"{sorted(missing_events)[:10]}"
        )

    preserved_official = {
        row["event_id"]
        for row in output
        if row["competition"] == "England"
    }

    excluded_official = (
        official_ids - preserved_official
    )

    if excluded_official and not args.allow_partial:
        raise ValueError(
            f"{len(excluded_official)} official shots "
            f"were excluded due to missing or invalid "
            f"attributes. Examples: "
            f"{sorted(excluded_official)[:10]}. "
            f"Use --allow-partial for diagnostics only."
        )

    output.sort(
        key=lambda row: (
            row["match_date_utc"],
            row["match_id"],
            row["event_id"],
        )
    )

    if len(output) != len({
        row["event_id"]
        for row in output
    }):
        raise ValueError(
            "Duplicate output events"
        )

    for row in output:
        if (
            row["split"] == "train"
            and parse_date(
                row["match_date_utc"]
            ) >= cutoff
        ):
            raise ValueError(
                "Temporal leakage detected"
            )

    train_matches = {
        row["match_id"]
        for row in output
        if row["split"] == "train"
    }

    test_matches = {
        row["match_id"]
        for row in output
        if row["split"] == "test"
    }

    if train_matches & test_matches:
        raise ValueError(
            "Train/test match overlap"
        )

    # --------------------------------------------------------
    # SAVE DATASETS
    # --------------------------------------------------------

    for split in (
        "train",
        "test",
    ):
        destination = (
            OUTPUT / f"m6_{split}.csv"
        )

        with destination.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=COLUMNS,
            )

            writer.writeheader()

            writer.writerows(
                row
                for row in output
                if row["split"] == split
            )

    # --------------------------------------------------------
    # DIAGNOSTICS
    # --------------------------------------------------------

    diagnostics = {
        "cutoff_utc": cutoff.isoformat(),
        "players_in_dictionary": len(
            players
        ),
        "input_files": input_files,
        "train_shots": sum(
            row["split"] == "train"
            for row in output
        ),
        "test_shots": sum(
            row["split"] == "test"
            for row in output
        ),
        "official_train_expected": len(
            official_train
        ),
        "official_test_expected": len(
            official_test
        ),
        "official_shots_excluded": len(
            excluded_official
        ),
        "finish_types": dict(
            Counter(
                row["finish_type"]
                for row in output
            )
        ),
        "competition_splits": dict(
            Counter(
                f"{row['competition']}/{row['split']}"
                for row in output
            )
        ),
        "exclusions": dict(
            counters
        ),
    }

    destination = (
        REPORTS / "dataset_diagnostics.json"
    )

    destination.write_text(
        json.dumps(
            diagnostics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n===== M6 DATASET DIAGNOSTICS ====="
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in diagnostics.items()
                if key != "input_files"
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nDataset preparation completed."
    )

    print(
        f"Train: {OUTPUT / 'm6_train.csv'}"
    )

    print(
        f"Test:  {OUTPUT / 'm6_test.csv'}"
    )

    print(
        f"Report: {destination}"
    )


if __name__ == "__main__":
    main()
