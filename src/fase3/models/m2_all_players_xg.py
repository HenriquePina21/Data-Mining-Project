
"""
M2 - PERSONALIZED XG FOR ALL PLAYERS

Research question:
Does a player's historical finishing performance improve
the expected-goals prediction of future shots?

Baseline:
    M1 - Geometric xG (distance + angle)

Personalization:
    logit(M2) = logit(M1) + player_delta

Player deltas are estimated from historical goals and
historical geometric xG, with L2 regularization.

Methodology:
    1. Tune one global regularization strength using
       chronological validation inside official TRAIN.
    2. Fit M1 on the complete official TRAIN.
    3. Estimate a delta for every player using TRAIN only.
    4. Predict all official TEST shots.
    5. Report results globally AND separately by player.

Unseen players receive delta = 0 (M1 prediction).

Run:
    python src/fase3/models/m2_all_players_xg.py
"""

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = BASE_DIR / "data" / "processed" / "modeling"
RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = RESULTS_DIR / "m2_all_players"

TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"
M1_FILE = RESULTS_DIR / "m1_predictions.csv"

REPORT_FILE = OUTPUT_DIR / "m2_report.txt"
METRICS_FILE = OUTPUT_DIR / "m2_metrics.json"
PLAYER_FILE = OUTPUT_DIR / "m2_players.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "m2_predictions.csv"
VALIDATION_FILE = OUTPUT_DIR / "m2_validation.csv"

# Internal chronological split of official TRAIN.
VALIDATION_TRAIN_RATIO = 0.75

# One lambda is selected globally, not per player.
# None = no personalization.
LAMBDAS = [
    None,
    200.0,
    100.0,
    50.0,
    25.0,
    10.0,
    5.0,
    1.0,
    0.0,
]

EPSILON = 1e-12
RANDOM_SEED = 42

BOOTSTRAP_ITERATIONS = 3000


# ============================================================
# DATA LOADING
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def parse_player_id(value):
    if value in (None, "", "None", "null"):
        return None

    return int(value)


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "event_id",
            "match_id",
            "match_date_utc",
            "player_id",
            "distance_to_goal_m",
            "shot_angle_deg",
            "is_goal",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "date": parse_date(row["match_date_utc"]),
                "player_id": parse_player_id(row["player_id"]),
                "distance": float(row["distance_to_goal_m"]),
                "angle": float(row["shot_angle_deg"]),
                "is_goal": int(row["is_goal"]),
            })

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    event_ids = [r["event_id"] for r in records]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError(f"Duplicate events: {path}")

    for record in records:
        if record["is_goal"] not in (0, 1):
            raise ValueError("Invalid goal target")

        if not np.isfinite([
            record["distance"],
            record["angle"],
        ]).all():
            raise ValueError("Invalid geometric features")

    return sorted(
        records,
        key=lambda r: (
            r["date"],
            r["match_id"],
            r["event_id"],
        ),
    )


def load_m1_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    predictions = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        probability_column = next(
            (
                col
                for col in (
                    "predicted_xg",
                    "xg_m1",
                    "probability",
                    "predicted_probability",
                )
                if col in columns
            ),
            None,
        )

        if probability_column is None:
            raise ValueError(
                "No probability column in M1 predictions"
            )

        for row in reader:
            event_id = int(row["event_id"])

            if event_id in predictions:
                raise ValueError("Duplicate M1 prediction")

            probability = float(row[probability_column])

            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid M1 probability")

            predictions[event_id] = {
                "match_id": int(row["match_id"]),
                "is_goal": int(row["is_goal"]),
                "xg": probability,
            }

    return predictions


# ============================================================
# GEOMETRIC MODEL
# ============================================================

def arrays(records):
    X = np.asarray([
        [r["distance"], r["angle"]]
        for r in records
    ], dtype=float)

    y = np.asarray([
        r["is_goal"]
        for r in records
    ], dtype=int)

    return X, y


def train_m1(records):
    X, y = arrays(records)

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training set needs goals and non-goals"
        )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    model.fit(X, y)

    return model


def predict_m1(model, records):
    X, _ = arrays(records)

    return model.predict_proba(X)[:, 1]


# ============================================================
# PLAYER PERSONALIZATION
# ============================================================

def sigmoid(values):
    values = np.asarray(values, dtype=float)

    return np.exp(-np.logaddexp(0.0, -values))


def logit(probabilities):
    p = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    return np.log(p) - np.log1p(-p)


def adjust_probability(probabilities, delta):
    return sigmoid(logit(probabilities) + delta)


def estimate_delta(y, baseline_xg, regularization):
    """
    Estimate one player-specific log-odds correction.

    Minimize negative log-likelihood plus:
        lambda * delta^2 / 2

    None = no personalization.
    """

    if regularization is None:
        return 0.0

    y = np.asarray(y, dtype=float)
    p = np.asarray(baseline_xg, dtype=float)

    if len(y) == 0:
        return 0.0

    offsets = logit(p)
    delta = 0.0

    for _ in range(100):
        adjusted = sigmoid(offsets + delta)

        gradient = (
            np.sum(adjusted - y)
            + regularization * delta
        )

        hessian = (
            np.sum(adjusted * (1 - adjusted))
            + regularization
        )

        if hessian <= 0:
            break

        update = float(np.clip(
            gradient / hessian,
            -2.0,
            2.0,
        ))

        delta -= update

        if abs(update) < 1e-10:
            break

    return float(delta)


def build_player_histories(records, probabilities):
    histories = defaultdict(
        lambda: {
            "goals": [],
            "xg": [],
            "shots": 0,
        }
    )

    for record, probability in zip(records, probabilities):
        player_id = record["player_id"]

        if player_id is None:
            continue

        history = histories[player_id]
        history["goals"].append(record["is_goal"])
        history["xg"].append(float(probability))
        history["shots"] += 1

    return histories


def estimate_all_deltas(histories, regularization):
    deltas = {}

    for player_id, history in histories.items():
        deltas[player_id] = estimate_delta(
            history["goals"],
            history["xg"],
            regularization,
        )

    return deltas


def personalized_predictions(records, base_xg, deltas):
    corrections = np.asarray([
        deltas.get(r["player_id"], 0.0)
        for r in records
    ], dtype=float)

    return adjust_probability(base_xg, corrections)


# ============================================================
# TEMPORAL VALIDATION INSIDE TRAIN
# ============================================================

def internal_split(records):
    """
    Approximately 75/25 by shot count.

    Boundaries are between distinct kickoff dates.
    Matches with the same kickoff stay together.
    """

    match_dates = {}
    counts = defaultdict(int)

    for record in records:
        match_id = record["match_id"]
        date = record["date"]

        if (
            match_id in match_dates
            and match_dates[match_id] != date
        ):
            raise ValueError("Inconsistent match date")

        match_dates[match_id] = date
        counts[match_id] += 1

    ordered_matches = sorted(
        counts,
        key=lambda mid: (
            match_dates[mid],
            mid,
        ),
    )

    cumulative = [0]

    for mid in ordered_matches:
        cumulative.append(
            cumulative[-1] + counts[mid]
        )

    boundaries = [
        i
        for i in range(1, len(ordered_matches))
        if (
            match_dates[ordered_matches[i - 1]]
            < match_dates[ordered_matches[i]]
        )
    ]

    if not boundaries:
        raise ValueError("No internal split boundary")

    target = len(records) * VALIDATION_TRAIN_RATIO

    index = min(
        boundaries,
        key=lambda i: (
            abs(cumulative[i] - target),
            i,
        ),
    )

    train_ids = set(ordered_matches[:index])
    validation_ids = set(ordered_matches[index:])

    train = [
        r for r in records
        if r["match_id"] in train_ids
    ]

    validation = [
        r for r in records
        if r["match_id"] in validation_ids
    ]

    last_train = max(
        match_dates[mid]
        for mid in train_ids
    )

    first_validation = min(
        match_dates[mid]
        for mid in validation_ids
    )

    if last_train >= first_validation:
        raise ValueError("Internal temporal leakage")

    return train, validation, last_train, first_validation


def tune_regularization(train):
    internal_train, validation, last_date, first_date = (
        internal_split(train)
    )

    print(
        f"Internal train: {len(internal_train)} shots"
    )
    print(
        f"Internal validation: {len(validation)} shots"
    )

    baseline = train_m1(internal_train)

    history_xg = predict_m1(
        baseline,
        internal_train,
    )

    validation_xg = predict_m1(
        baseline,
        validation,
    )

    _, y_validation = arrays(validation)

    histories = build_player_histories(
        internal_train,
        history_xg,
    )

    validation_results = []

    for regularization in LAMBDAS:
        deltas = estimate_all_deltas(
            histories,
            regularization,
        )

        probabilities = personalized_predictions(
            validation,
            validation_xg,
            deltas,
        )

        brier = float(
            brier_score_loss(
                y_validation,
                probabilities,
            )
        )

        loss = float(
            log_loss(
                y_validation,
                probabilities,
                labels=[0, 1],
            )
        )

        validation_results.append({
            "lambda": regularization,
            "brier": brier,
            "log_loss": loss,
            "expected_goals": float(
                probabilities.sum()
            ),
            "actual_goals": int(
                y_validation.sum()
            ),
        })

    # Select one lambda using all validation shots.
    # Brier is the pre-specified selection metric.
    # Numerical ties favour stronger shrinkage.
    best = min(
        validation_results,
        key=lambda row: (
            round(row["brier"], 10),
            (
                float("inf")
                if row["lambda"] is None
                else row["lambda"]
            ) * -1,
        ),
    )

    return {
        "best_lambda": best["lambda"],
        "train_shots": len(internal_train),
        "validation_shots": len(validation),
        "last_train_date": last_date.isoformat(),
        "first_validation_date": first_date.isoformat(),
        "results": validation_results,
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y, probabilities):
    result = {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "expected_goals": float(
            probabilities.sum()
        ),
        "brier": float(
            brier_score_loss(y, probabilities)
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1],
            )
        ),
    }

    result["auc"] = (
        float(roc_auc_score(y, probabilities))
        if len(np.unique(y)) == 2
        else None
    )

    return result


def paired_bootstrap(match_ids, y, p1, p2):
    """
    Difference M2 - M1, clustered by complete match.
    Negative Brier/Log Loss difference favours M2.
    """

    differences = {
        "brier": (y - p2) ** 2 - (y - p1) ** 2,
        "log_loss": (
            -y * np.log(np.clip(p2, EPSILON, 1 - EPSILON))
            -(1 - y) * np.log1p(-np.clip(p2, EPSILON, 1 - EPSILON))
            +y * np.log(np.clip(p1, EPSILON, 1 - EPSILON))
            +(1 - y) * np.log1p(-np.clip(p1, EPSILON, 1 - EPSILON))
        ),
    }

    matches = sorted(set(match_ids))
    indices_by_match = {
        mid: np.flatnonzero(match_ids == mid)
        for mid in matches
    }

    rng = np.random.default_rng(RANDOM_SEED)
    output = {}

    for metric, diff in differences.items():
        # Sum of differences and shot count for each match.
        matrix = np.asarray([
            [
                float(diff[indices_by_match[mid]].sum()),
                len(indices_by_match[mid]),
            ]
            for mid in matches
        ], dtype=float)

        simulations = []

        for _ in range(BOOTSTRAP_ITERATIONS):
            indices = rng.integers(
                0,
                len(matches),
                len(matches),
            )

            sample = matrix[indices].sum(axis=0)

            simulations.append(
                sample[0] / sample[1]
            )

        low, high = np.percentile(
            simulations,
            [2.5, 97.5],
        )

        output[metric] = {
            "difference": float(diff.mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
        }

    return output


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_predictions(test, p1, p2, histories, deltas):
    with PREDICTIONS_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "event_id",
            "match_id",
            "player_id",
            "is_goal",
            "historical_shots",
            "historical_goals",
            "player_delta",
            "xg_m1",
            "xg_m2",
        ])

        for record, baseline, personalized in zip(
            test, p1, p2
        ):
            pid = record["player_id"]

            history = histories.get(pid)

            writer.writerow([
                record["event_id"],
                record["match_id"],
                pid,
                record["is_goal"],
                history["shots"] if history else 0,
                sum(history["goals"]) if history else 0,
                f"{deltas.get(pid, 0.0):.8f}",
                f"{baseline:.8f}",
                f"{personalized:.8f}",
            ])


def save_player_results(test, p1, p2, histories, deltas):
    groups = defaultdict(list)

    for i, record in enumerate(test):
        groups[record["player_id"]].append(i)

    results = []

    for player_id, indices in groups.items():
        y = np.asarray([
            test[i]["is_goal"]
            for i in indices
        ], dtype=int)

        values_m1 = p1[indices]
        values_m2 = p2[indices]

        m1 = evaluate(y, values_m1)
        m2 = evaluate(y, values_m2)

        history = histories.get(player_id)

        historical_shots = (
            history["shots"]
            if history else 0
        )

        historical_goals = (
            sum(history["goals"])
            if history else 0
        )

        historical_xg = (
            sum(history["xg"])
            if history else 0.0
        )

        results.append({
            "player_id": player_id,
            "historical_shots": historical_shots,
            "historical_goals": historical_goals,
            "historical_xg": historical_xg,
            "historical_goals_minus_xg": (
                historical_goals - historical_xg
            ),
            "delta": deltas.get(player_id, 0.0),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m1_xg": m1["expected_goals"],
            "m2_xg": m2["expected_goals"],
            "m1_goals_minus_xg": (
                y.sum() - m1["expected_goals"]
            ),
            "m2_goals_minus_xg": (
                y.sum() - m2["expected_goals"]
            ),
            "m1_brier": m1["brier"],
            "m2_brier": m2["brier"],
            "brier_difference": (
                m2["brier"] - m1["brier"]
            ),
            "m1_log_loss": m1["log_loss"],
            "m2_log_loss": m2["log_loss"],
            "log_loss_difference": (
                m2["log_loss"] - m1["log_loss"]
            ),
        })

    results.sort(
        key=lambda r: (
            -r["test_shots"],
            r["player_id"] if r["player_id"] is not None else -1,
        )
    )

    fields = list(results[0])

    with PLAYER_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(results)

    return results


def save_validation(results):
    with VALIDATION_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0]),
        )

        writer.writeheader()
        writer.writerows(results)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M2 ALL PLAYERS =====")

    train = load_dataset(TRAIN_FILE)
    test = load_dataset(TEST_FILE)

    train_ids = {r["event_id"] for r in train}
    test_ids = {r["event_id"] for r in test}

    if train_ids & test_ids:
        raise ValueError("Train/test event leakage")

    train_matches = {r["match_id"] for r in train}
    test_matches = {r["match_id"] for r in test}

    if train_matches & test_matches:
        raise ValueError("Train/test match leakage")

    if max(r["date"] for r in train) >= min(
        r["date"] for r in test
    ):
        raise ValueError("Train/test temporal leakage")

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nSelecting global regularization...")

    tuning = tune_regularization(train)
    best_lambda = tuning["best_lambda"]

    print(f"Selected lambda: {best_lambda}")

    save_validation(tuning["results"])

    # --------------------------------------------------------
    # FIT OFFICIAL M1
    # --------------------------------------------------------

    print("\nTraining geometric baseline...")

    model = train_m1(train)

    historical_xg = predict_m1(model, train)
    reconstructed_test_xg = predict_m1(model, test)

    # --------------------------------------------------------
    # VERIFY ORIGINAL M1
    # --------------------------------------------------------

    saved_m1 = load_m1_predictions(M1_FILE)

    if set(saved_m1) != test_ids:
        raise ValueError(
            "M1 predictions do not match test set"
        )

    test_xg = []

    for record, calculated in zip(
        test,
        reconstructed_test_xg,
    ):
        saved = saved_m1[record["event_id"]]

        if (
            saved["match_id"] != record["match_id"]
            or saved["is_goal"] != record["is_goal"]
        ):
            raise ValueError("M1 event mismatch")

        if abs(calculated - saved["xg"]) > 1e-5:
            raise ValueError(
                "Reconstructed M1 differs from original"
            )

        test_xg.append(saved["xg"])

    test_xg = np.asarray(
        test_xg,
        dtype=float,
    )

    # --------------------------------------------------------
    # BUILD INDIVIDUAL HISTORIES
    # --------------------------------------------------------

    histories = build_player_histories(
        train,
        historical_xg,
    )

    deltas = estimate_all_deltas(
        histories,
        best_lambda,
    )

    # --------------------------------------------------------
    # PREDICT ALL TEST SHOTS
    # --------------------------------------------------------

    predictions_m2 = personalized_predictions(
        test,
        test_xg,
        deltas,
    )

    _, y_test = arrays(test)

    m1_metrics = evaluate(
        y_test,
        test_xg,
    )

    m2_metrics = evaluate(
        y_test,
        predictions_m2,
    )

    match_ids = np.asarray([
        r["match_id"]
        for r in test
    ])

    bootstrap = paired_bootstrap(
        match_ids,
        y_test,
        test_xg,
        predictions_m2,
    )

    # --------------------------------------------------------
    # PLAYER RESULTS
    # --------------------------------------------------------

    player_results = save_player_results(
        test,
        test_xg,
        predictions_m2,
        histories,
        deltas,
    )

    save_predictions(
        test,
        test_xg,
        predictions_m2,
        histories,
        deltas,
    )

    total_players = len(player_results)

    players_with_history = sum(
        r["historical_shots"] > 0
        for r in player_results
    )

    players_without_history = (
        total_players - players_with_history
    )

    improved_brier = sum(
        r["brier_difference"] < -1e-10
        for r in player_results
    )

    worsened_brier = sum(
        r["brier_difference"] > 1e-10
        for r in player_results
    )

    # --------------------------------------------------------
    # METRICS JSON
    # --------------------------------------------------------

    results = {
        "model": "M2 Personalized xG - All Players",
        "train_shots": len(train),
        "test_shots": len(test),
        "test_players": total_players,
        "players_with_history": players_with_history,
        "players_without_history": players_without_history,
        "global_regularization": best_lambda,
        "internal_validation": tuning,
        "m1": m1_metrics,
        "m2": m2_metrics,
        "paired_bootstrap": bootstrap,
        "players_improved_brier": improved_brier,
        "players_worsened_brier": worsened_brier,
    }

    METRICS_FILE.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = [
        "===== M2 PERSONALIZED XG - ALL PLAYERS =====",
        "",
        f"Training shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Test players: {total_players}",
        f"Players with history: {players_with_history}",
        f"Players without history: {players_without_history}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal train shots: {tuning['train_shots']}",
        f"Internal validation shots: "
        f"{tuning['validation_shots']}",
        f"Last internal training kickoff: "
        f"{tuning['last_train_date']}",
        f"First internal validation kickoff: "
        f"{tuning['first_validation_date']}",
        "",
        "Lambda | Brier | Log Loss",
    ]

    for item in tuning["results"]:
        label = (
            "None"
            if item["lambda"] is None
            else str(item["lambda"])
        )

        lines.append(
            f"{label:8} | "
            f"{item['brier']:.6f} | "
            f"{item['log_loss']:.6f}"
        )

    lines.extend([
        "",
        f"Selected lambda: {best_lambda}",
        "",
        "===== GLOBAL TEST PERFORMANCE =====",
        "",
        "M1 GEOMETRIC",
        f"Brier: {m1_metrics['brier']:.6f}",
        f"Log Loss: {m1_metrics['log_loss']:.6f}",
        f"ROC AUC: {m1_metrics['auc']:.6f}",
        f"Expected goals: "
        f"{m1_metrics['expected_goals']:.3f}",
        "",
        "M2 PERSONALIZED",
        f"Brier: {m2_metrics['brier']:.6f}",
        f"Log Loss: {m2_metrics['log_loss']:.6f}",
        f"ROC AUC: {m2_metrics['auc']:.6f}",
        f"Expected goals: "
        f"{m2_metrics['expected_goals']:.3f}",
        "",
        f"Actual goals: {m2_metrics['goals']}",
        "",
        "===== PAIRED DIFFERENCES M2 - M1 =====",
        "",
        f"Brier: "
        f"{bootstrap['brier']['difference']:+.8f}",
        f"95% CI: "
        f"[{bootstrap['brier']['ci95_low']:+.8f}, "
        f"{bootstrap['brier']['ci95_high']:+.8f}]",
        "",
        f"Log Loss: "
        f"{bootstrap['log_loss']['difference']:+.8f}",
        f"95% CI: "
        f"[{bootstrap['log_loss']['ci95_low']:+.8f}, "
        f"{bootstrap['log_loss']['ci95_high']:+.8f}]",
        "",
        "===== PLAYER SUMMARY =====",
        "",
        f"Players with improved Brier: {improved_brier}",
        f"Players with worsened Brier: {worsened_brier}",
        "",
        "TOP 20 PLAYERS BY TEST SHOTS",
        "",
        "Player ID | History | Test shots | Goals "
        "| M1 xG | M2 xG | Brier difference",
    ])

    for row in player_results[:20]:
        lines.append(
            f"{str(row['player_id']):>9} | "
            f"{row['historical_shots']:>7} | "
            f"{row['test_shots']:>10} | "
            f"{row['test_goals']:>5} | "
            f"{row['m1_xg']:>6.3f} | "
            f"{row['m2_xg']:>6.3f} | "
            f"{row['brier_difference']:+.6f}"
        )

    lines.extend([
        "",
        "===== NOTES =====",
        "",
        "1. All official TEST shots are evaluated.",
        "2. Each player receives an individual correction.",
        "3. Players without history use M1.",
        "4. One global lambda is selected internally.",
        "5. Test outcomes are never used for correction.",
        "6. Player history is frozen at test cutoff.",
        "7. Historical training xG is in-sample.",
        "8. Player-level estimates can be noisy.",
        "9. Global confidence intervals are clustered",
        "   by match, not by player.",
        "10. Do not tune on official test results.",
    ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(METRICS_FILE)
    print(PLAYER_FILE)
    print(PREDICTIONS_FILE)
    print(VALIDATION_FILE)


if __name__ == "__main__":
    main()
