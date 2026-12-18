
"""
PLAYER XG CASE STUDY

Select:
    1. Player with most non-penalty shots in training.
    2. Player with most non-penalty shots in full season.

Evaluate M0, M0.1, M1 and M1.1 on the selected
players' official Premier League test shots.

Includes:
    - Full-season, training and test shot counts
    - Actual goals vs accumulated expected goals
    - Predictive 95% goal interval (Poisson-binomial)
    - Per-shot prediction comparison
    - Individual model Brier and Log Loss

Does not modify existing models or datasets.

Run:
    python src/fase3/compare_player_xg.py
"""

import csv
from collections import Counter
from pathlib import Path

import ijson
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "data" / "processed" / "modeling"
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "player_analysis"

TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"

SHOTS_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "shots"
    / "premier_league_shots.json"
)

MODEL_FILES = {
    "M0": RESULTS_DIR / "m0_predictions.csv",
    "M0.1": RESULTS_DIR / "m01_multileague_predictions.csv",
    "M1": RESULTS_DIR / "m1_predictions.csv",
    "M1.1": RESULTS_DIR / "m11_multileague_predictions.csv",
}

REPORT_FILE = OUTPUT_DIR / "player_xg_report.txt"
SUMMARY_FILE = OUTPUT_DIR / "player_xg_summary.csv"
SHOTS_OUTPUT_FILE = OUTPUT_DIR / "player_xg_shots.csv"

MODEL_ORDER = ["M0", "M0.1", "M1", "M1.1"]


# ============================================================
# READ SHOT DATASETS
# ============================================================

def read_shots(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "event_id",
            "match_id",
            "player_id",
            "is_goal",
            "distance_to_goal_m",
            "shot_angle_deg",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

        for row in reader:
            player_value = row["player_id"]

            player_id = (
                int(player_value)
                if player_value not in ("", "None", "null")
                else None
            )

            record = {
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "player_id": player_id,
                "is_goal": int(row["is_goal"]),
                "distance": float(row["distance_to_goal_m"]),
                "angle": float(row["shot_angle_deg"]),
                "date": row.get("match_date_utc", ""),
            }

            if record["is_goal"] not in (0, 1):
                raise ValueError("Invalid goal target")

            if not np.isfinite([
                record["distance"],
                record["angle"],
            ]).all():
                raise ValueError("Invalid geometry")

            records.append(record)

    if not records:
        raise ValueError(f"No records found: {path}")

    ids = [row["event_id"] for row in records]

    if len(ids) != len(set(ids)):
        raise ValueError(
            f"Duplicate shot IDs in {path.name}"
        )

    return records


# ============================================================
# READ MODEL PREDICTIONS
# ============================================================

def read_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    predictions = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        probability_column = next(
            (
                column
                for column in [
                    "predicted_xg",
                    "probability",
                    "predicted_probability",
                    "xg_m0",
                    "xg_m1",
                ]
                if column in columns
            ),
            None,
        )

        if probability_column is None:
            raise ValueError(
                f"No prediction column in {path.name}"
            )

        required = {"event_id", "match_id", "is_goal"}

        if not required.issubset(columns):
            raise ValueError(
                f"Missing event metadata in {path.name}"
            )

        for row in reader:
            event_id = int(row["event_id"])
            probability = float(row[probability_column])

            if event_id in predictions:
                raise ValueError(
                    f"Duplicate prediction event: {event_id}"
                )

            if (
                not np.isfinite(probability)
                or not 0 <= probability <= 1
            ):
                raise ValueError(
                    f"Invalid probability: {event_id}"
                )

            predictions[event_id] = {
                "match_id": int(row["match_id"]),
                "is_goal": int(row["is_goal"]),
                "xg": probability,
            }

    return predictions


# ============================================================
# PLAYER SELECTION
# ============================================================

def shot_counts(records):
    return Counter(
        row["player_id"]
        for row in records
        if row["player_id"] is not None
    )


def select_leader(records):
    counts = shot_counts(records)

    if not counts:
        raise ValueError(
            "No valid player IDs found"
        )

    # Highest shot count, deterministic tie break.
    player_id = min(
        counts,
        key=lambda pid: (-counts[pid], pid)
    )

    return player_id, counts[player_id]


def player_records(records, player_id):
    return [
        row for row in records
        if row["player_id"] == player_id
    ]


# ============================================================
# OPTIONAL PLAYER NAMES FROM SOURCE DATASET
# ============================================================

def resolve_player_names(player_ids):
    """
    Uses already processed Premier League shot JSON.

    If unavailable, the analysis still works using
    player IDs.
    """

    names = {
        player_id: f"Player {player_id}"
        for player_id in player_ids
    }

    if not SHOTS_FILE.is_file():
        return names

    remaining = set(player_ids)

    with SHOTS_FILE.open("rb") as file:
        for shot in ijson.items(
            file,
            "item",
            use_float=True
        ):
            player_id = shot.get("player_id")

            if player_id not in remaining:
                continue

            source = shot.get("source_event") or {}
            player = source.get("player") or {}

            if isinstance(player, dict):
                name = player.get("name")

                if name:
                    names[player_id] = str(name)
                    remaining.remove(player_id)

            if not remaining:
                break

    return names


# ============================================================
# PREDICTIVE GOAL DISTRIBUTION
# ============================================================

def poisson_binomial_distribution(probabilities):
    """
    Exact distribution of the number of goals
    from independent Bernoulli shots with
    probabilities p1, p2, ..., pn.

    No simulation required.
    """

    distribution = np.array([1.0])

    for probability in probabilities:
        distribution = np.convolve(
            distribution,
            [1 - probability, probability]
        )

    distribution /= distribution.sum()

    return distribution


def predictive_interval(probabilities, confidence=0.95):
    distribution = poisson_binomial_distribution(
        probabilities
    )

    cdf = np.cumsum(distribution)

    alpha = 1 - confidence

    lower = int(
        np.searchsorted(
            cdf,
            alpha / 2,
            side="left"
        )
    )

    upper = int(
        np.searchsorted(
            cdf,
            1 - alpha / 2,
            side="left"
        )
    )

    return lower, upper


def goal_tail_probability(probabilities, goals):
    """
    Probability of scoring at least 'goals',
    conditional on model probabilities.

    Descriptive, not a significance test.
    """

    distribution = poisson_binomial_distribution(
        probabilities
    )

    if goals <= 0:
        return 1.0

    if goals >= len(distribution):
        return 0.0

    return float(distribution[goals:].sum())


# ============================================================
# INDIVIDUAL MODEL EVALUATION
# ============================================================

def evaluate_player_model(records, probabilities):
    y = np.asarray([
        row["is_goal"]
        for row in records
    ], dtype=int)

    p = np.asarray(
        probabilities,
        dtype=float
    )

    if len(y) == 0:
        return None

    actual_goals = int(y.sum())
    expected_goals = float(p.sum())

    lower, upper = predictive_interval(p)

    variance = float(
        np.sum(p * (1 - p))
    )

    return {
        "shots": len(y),
        "actual_goals": actual_goals,
        "expected_goals": expected_goals,
        "goals_minus_xg": actual_goals - expected_goals,
        "mean_xg": float(p.mean()),
        "conversion": float(y.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),
        "goal_variance": variance,
        "goal_sd": float(np.sqrt(variance)),
        "pi95_lower": lower,
        "pi95_upper": upper,
        "within_pi95": lower <= actual_goals <= upper,
        "probability_at_least_actual": (
            goal_tail_probability(p, actual_goals)
        ),
    }


# ============================================================
# VALIDATION
# ============================================================

def validate_test_predictions(test, predictions):
    reference = {
        row["event_id"]: row
        for row in test
    }

    test_ids = set(reference)

    for name, model_predictions in predictions.items():
        if set(model_predictions) != test_ids:
            raise ValueError(
                f"{name} has different test event IDs"
            )

        for event_id, row in reference.items():
            prediction = model_predictions[event_id]

            if (
                prediction["match_id"] != row["match_id"]
                or prediction["is_goal"] != row["is_goal"]
            ):
                raise ValueError(
                    f"{name}: mismatch for event {event_id}"
                )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Reading training shots...")
    train = read_shots(TRAIN_FILE)

    print("Reading test shots...")
    test = read_shots(TEST_FILE)

    train_ids = {row["event_id"] for row in train}
    test_ids = {row["event_id"] for row in test}

    if train_ids & test_ids:
        raise ValueError("Train/test shot leakage")

    train_matches = {row["match_id"] for row in train}
    test_matches = {row["match_id"] for row in test}

    if train_matches & test_matches:
        raise ValueError("Train/test match leakage")

    full_season = train + test

    print("Selecting players...")

    train_leader, train_leader_shots = (
        select_leader(train)
    )

    season_leader, season_leader_shots = (
        select_leader(full_season)
    )

    selected_players = list(
        dict.fromkeys([
            train_leader,
            season_leader,
        ])
    )

    names = resolve_player_names(
        selected_players
    )

    print("Loading model predictions...")

    predictions = {
        name: read_predictions(path)
        for name, path in MODEL_FILES.items()
    }

    validate_test_predictions(
        test,
        predictions
    )

    report = [
        "===== PLAYER XG CASE STUDY =====",
        "",
        "Dataset: Premier League 2017/18",
        "Non-penalty shots only",
        "",
        "===== PLAYER SELECTION =====",
        "",
        f"Training leader: {names[train_leader]}",
        f"Player ID: {train_leader}",
        f"Training shots: {train_leader_shots}",
        "",
        f"Full-season leader: {names[season_leader]}",
        f"Player ID: {season_leader}",
        f"Full-season shots: {season_leader_shots}",
        "",
        f"Same player: {train_leader == season_leader}",
    ]

    summary_rows = []
    shot_rows = []

    for player_id in selected_players:
        name = names[player_id]

        player_train = player_records(
            train, player_id
        )

        player_test = player_records(
            test, player_id
        )

        player_full = player_records(
            full_season, player_id
        )

        train_goals = sum(
            row["is_goal"]
            for row in player_train
        )

        test_goals = sum(
            row["is_goal"]
            for row in player_test
        )

        full_goals = sum(
            row["is_goal"]
            for row in player_full
        )

        report.extend([
            "",
            "=" * 58,
            f"PLAYER: {name}",
            "=" * 58,
            "",
            f"Player ID: {player_id}",
            f"Full-season shots: {len(player_full)}",
            f"Full-season goals: {full_goals}",
            f"Training shots: {len(player_train)}",
            f"Training goals: {train_goals}",
            f"Test shots: {len(player_test)}",
            f"Test goals: {test_goals}",
        ])

        if not player_test:
            report.extend([
                "",
                "No test shots for this player.",
                "Independent model evaluation unavailable.",
            ])
            continue

        report.extend([
            "",
            "===== MODEL COMPARISON ON TEST SHOTS =====",
        ])

        for model_name in MODEL_ORDER:
            probabilities = [
                predictions[model_name][row["event_id"]]["xg"]
                for row in player_test
            ]

            result = evaluate_player_model(
                player_test,
                probabilities
            )

            report.extend([
                "",
                f"--- {model_name} ---",
                f"Test shots: {result['shots']}",
                f"Actual goals: {result['actual_goals']}",
                f"Expected goals: {result['expected_goals']:.4f}",
                f"Goals - xG: {result['goals_minus_xg']:+.4f}",
                f"Mean xG: {result['mean_xg']:.4%}",
                f"Conversion: {result['conversion']:.4%}",
                f"Brier: {result['brier']:.6f}",
                f"Log Loss: {result['log_loss']:.6f}",
                f"Goal SD: {result['goal_sd']:.4f}",
                "95% predictive goal interval: "
                f"[{result['pi95_lower']}, "
                f"{result['pi95_upper']}]",
                f"Actual goals inside interval: "
                f"{result['within_pi95']}",
                f"P(goals >= actual | model): "
                f"{result['probability_at_least_actual']:.6f}",
            ])

            summary_rows.append({
                "player_id": player_id,
                "player_name": name,
                "model": model_name,
                "full_season_shots": len(player_full),
                "full_season_goals": full_goals,
                "train_shots": len(player_train),
                "train_goals": train_goals,
                "test_shots": len(player_test),
                "test_goals": test_goals,
                **result,
            })

        for row in player_test:
            event_id = row["event_id"]

            shot_rows.append({
                "player_id": player_id,
                "player_name": name,
                "event_id": event_id,
                "match_id": row["match_id"],
                "match_date_utc": row["date"],
                "is_goal": row["is_goal"],
                "distance_to_goal_m": row["distance"],
                "shot_angle_deg": row["angle"],
                "xg_m0": predictions["M0"][event_id]["xg"],
                "xg_m01": predictions["M0.1"][event_id]["xg"],
                "xg_m1": predictions["M1"][event_id]["xg"],
                "xg_m11": predictions["M1.1"][event_id]["xg"],
            })

    report.extend([
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. Players are selected using shot volume,",
        "   not goals or model prediction errors.",
        "2. Full-season leader selection is retrospective.",
        "3. Independent evaluation uses test shots only.",
        "4. Models were not trained or recalibrated here.",
        "5. Predictive intervals assume conditionally",
        "   independent goals given individual xG values.",
        "6. Small player samples have high uncertainty.",
        "7. Goals - xG does not directly measure",
        "   intrinsic finishing ability.",
        "8. This is a case study, not validation",
        "   across the entire player population.",
    ])

    REPORT_FILE.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    if summary_rows:
        with SUMMARY_FILE.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(summary_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(summary_rows)

    if shot_rows:
        with SHOTS_OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(shot_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(shot_rows)

    print("\n".join(report))

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(SUMMARY_FILE)
    print(SHOTS_OUTPUT_FILE)


if __name__ == "__main__":
    main()
