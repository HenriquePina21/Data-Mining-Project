
"""
M2 - PLAYER HISTORICAL XG

Research question:
Does a player's previous finishing performance improve
the expected-goals prediction of his future shots?

Baseline:
    M1 - Geometric xG (distance + angle)

Personalization:
    Historical player-specific log-odds correction,
    estimated from previous goals and baseline xG.

Methodology:
    1. Select the most active player using TRAIN only.
    2. Split the official TRAIN chronologically again.
    3. Tune the correction strength on internal validation.
    4. Refit M1 on the complete official TRAIN.
    5. Estimate the player's correction using TRAIN only.
    6. Evaluate on the untouched official TEST.

The player's test goals are NEVER used to update
his historical correction.

Run:
    python src/fase3/models/m2_player_history_xg.py
"""

import csv
import json
from collections import Counter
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

OUTPUT_DIR = RESULTS_DIR / "player_history"

TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"

M1_PREDICTIONS_FILE = RESULTS_DIR / "m1_predictions.csv"

REPORT_FILE = OUTPUT_DIR / "m2_player_history_report.txt"
METRICS_FILE = OUTPUT_DIR / "m2_player_history_metrics.json"
PREDICTIONS_FILE = OUTPUT_DIR / "m2_player_history_predictions.csv"
VALIDATION_FILE = OUTPUT_DIR / "m2_validation_results.csv"

# Internal validation:
# Use approximately the last 30% of the selected
# player's official training shots.
INTERNAL_TRAIN_RATIO = 0.70

# Lambda penalizes the player's log-odds correction.
# Higher lambda means stronger shrinkage to the M1.
# None means no personalization (M1 only).
LAMBDA_VALUES = [
    None,
    200.0,
    100.0,
    50.0,
    25.0,
    10.0,
    5.0,
    0.0,
]

EPSILON = 1e-12
MAX_NEWTON_ITERATIONS = 100
NEWTON_TOLERANCE = 1e-10


# ============================================================
# READ DATA
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            player_value = row.get("player_id")

            player_id = (
                int(player_value)
                if player_value not in (
                    None, "", "None", "null"
                )
                else None
            )

            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "date": parse_date(
                    row["match_date_utc"]
                ),
                "player_id": player_id,
                "distance": float(
                    row["distance_to_goal_m"]
                ),
                "angle": float(
                    row["shot_angle_deg"]
                ),
                "is_goal": int(row["is_goal"]),
            })

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    event_ids = [r["event_id"] for r in records]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Duplicate event IDs")

    for record in records:
        if record["is_goal"] not in (0, 1):
            raise ValueError("Invalid goal target")

        if not np.isfinite([
            record["distance"],
            record["angle"],
        ]).all():
            raise ValueError("Invalid spatial features")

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
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        probability_column = next(
            (
                name
                for name in (
                    "predicted_xg",
                    "xg_m1",
                    "probability",
                    "predicted_probability",
                )
                if name in columns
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
                raise ValueError(
                    f"Duplicated M1 prediction: {event_id}"
                )

            predictions[event_id] = {
                "match_id": int(row["match_id"]),
                "is_goal": int(row["is_goal"]),
                "xg": float(row[probability_column]),
            }

    return predictions


# ============================================================
# PLAYER SELECTION
# ============================================================

def select_player(train):
    """
    Player selected by number of official TRAIN shots.
    Test outcomes are not consulted.
    """

    counts = Counter(
        row["player_id"]
        for row in train
        if row["player_id"] is not None
    )

    return min(
        counts,
        key=lambda player_id: (
            -counts[player_id],
            player_id,
        ),
    )


def get_player_shots(records, player_id):
    return [
        row
        for row in records
        if row["player_id"] == player_id
    ]


# ============================================================
# GEOMETRIC MODEL
# ============================================================

def extract_arrays(records):
    X = np.asarray([
        [r["distance"], r["angle"]]
        for r in records
    ], dtype=float)

    y = np.asarray([
        r["is_goal"]
        for r in records
    ], dtype=int)

    return X, y


def train_geometric_model(records):
    X, y = extract_arrays(records)

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Training dataset needs both classes"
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


def geometric_predictions(model, records):
    X, _ = extract_arrays(records)

    return model.predict_proba(X)[:, 1]


# ============================================================
# PLAYER HISTORICAL CORRECTION
# ============================================================

def sigmoid(values):
    values = np.asarray(values, dtype=float)

    return np.exp(
        -np.logaddexp(0.0, -values)
    )


def logit(probabilities):
    p = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    return np.log(p) - np.log1p(-p)


def adjust_probabilities(probabilities, delta):
    """
    Personalized xG:

        logit(p_personalized)
            = logit(p_geometric) + delta

    delta > 0:
        Higher estimated finishing probability.

    delta < 0:
        Lower estimated finishing probability.
    """

    return sigmoid(
        logit(probabilities) + delta
    )


def estimate_player_delta(
    historical_goals,
    historical_xg,
    regularization,
):
    """
    Estimate one player-specific intercept correction.

    Minimize:
        historical negative log-likelihood
        + lambda * delta^2 / 2

    This is logistic regression with a fixed offset
    logit(historical_xg) and an L2-regularized
    player-specific intercept.

    Only historical player outcomes are used.
    """

    if regularization is None:
        return 0.0

    y = np.asarray(
        historical_goals,
        dtype=float,
    )

    p = np.asarray(
        historical_xg,
        dtype=float,
    )

    if len(y) == 0:
        return 0.0

    if regularization < 0:
        raise ValueError(
            "Regularization must be non-negative"
        )

    offsets = logit(p)

    delta = 0.0

    for _ in range(MAX_NEWTON_ITERATIONS):
        adjusted = sigmoid(
            offsets + delta
        )

        gradient = (
            np.sum(adjusted - y)
            + regularization * delta
        )

        hessian = (
            np.sum(
                adjusted * (1 - adjusted)
            )
            + regularization
        )

        if hessian <= 0:
            break

        update = gradient / hessian

        # Prevent excessively large Newton steps,
        # particularly for near-perfect conversion.
        update = float(
            np.clip(update, -2.0, 2.0)
        )

        delta -= update

        if abs(update) < NEWTON_TOLERANCE:
            break

    return float(delta)


# ============================================================
# INTERNAL CHRONOLOGICAL VALIDATION
# ============================================================

def internal_temporal_split(train, player_id):
    """
    Choose a boundary based on the selected player's
    training shot count.

    The boundary always separates different kickoff
    timestamps, keeping complete matches together.

    All league shots before the boundary are used
    to fit the internal geometric model.
    """

    player_shots = get_player_shots(
        train, player_id
    )

    if len(player_shots) < 20:
        raise ValueError(
            "Too few player shots for internal validation"
        )

    dates = sorted({
        shot["date"]
        for shot in player_shots
    })

    candidates = []

    target = (
        len(player_shots)
        * INTERNAL_TRAIN_RATIO
    )

    for boundary in dates[1:]:
        before = sum(
            shot["date"] < boundary
            for shot in player_shots
        )

        after = (
            len(player_shots) - before
        )

        if before >= 10 and after >= 5:
            candidates.append((
                abs(before - target),
                boundary,
            ))

    if not candidates:
        raise ValueError(
            "No valid internal validation boundary"
        )

    boundary = min(candidates)[1]

    internal_train = [
        shot for shot in train
        if shot["date"] < boundary
    ]

    internal_validation = [
        shot for shot in train
        if shot["date"] >= boundary
    ]

    player_internal_train = get_player_shots(
        internal_train,
        player_id,
    )

    player_internal_validation = get_player_shots(
        internal_validation,
        player_id,
    )

    if not player_internal_validation:
        raise ValueError(
            "No player validation shots"
        )

    return (
        internal_train,
        player_internal_train,
        player_internal_validation,
        boundary,
    )


def evaluate(y, probabilities):
    result = {
        "shots": int(len(y)),
        "actual_goals": int(y.sum()),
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

    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(
            roc_auc_score(y, probabilities)
        )
    else:
        result["roc_auc"] = None

    return result


def tune_regularization(train, player_id):
    (
        internal_train,
        history,
        validation,
        boundary,
    ) = internal_temporal_split(
        train,
        player_id,
    )

    print(
        f"Internal validation cutoff: "
        f"{boundary.isoformat()}"
    )

    print(
        f"Player history: {len(history)} shots"
    )

    print(
        f"Player validation: {len(validation)} shots"
    )

    baseline = train_geometric_model(
        internal_train
    )

    historical_xg = geometric_predictions(
        baseline,
        history,
    )

    historical_goals = np.asarray([
        row["is_goal"]
        for row in history
    ])

    validation_xg = geometric_predictions(
        baseline,
        validation,
    )

    validation_goals = np.asarray([
        row["is_goal"]
        for row in validation
    ])

    results = []

    for regularization in LAMBDA_VALUES:
        delta = estimate_player_delta(
            historical_goals,
            historical_xg,
            regularization,
        )

        probabilities = adjust_probabilities(
            validation_xg,
            delta,
        )

        metrics = evaluate(
            validation_goals,
            probabilities,
        )

        results.append({
            "lambda": regularization,
            "delta": delta,
            "odds_multiplier": float(np.exp(delta)),
            **metrics,
        })

    # Select by Brier Score.
    # A numerical tie favours stronger shrinkage,
    # including no personalized correction.
    best = min(
        results,
        key=lambda row: (
            round(row["brier"], 10),
            abs(row["delta"]),
        ),
    )

    return {
        "boundary": boundary.isoformat(),
        "internal_train_shots": len(internal_train),
        "player_history_shots": len(history),
        "player_validation_shots": len(validation),
        "history_goals": int(
            historical_goals.sum()
        ),
        "validation_goals": int(
            validation_goals.sum()
        ),
        "validation_results": results,
        "best_lambda": best["lambda"],
        "best_validation_brier": best["brier"],
    }


# ============================================================
# PREDICTIVE GOAL INTERVAL
# ============================================================

def poisson_binomial_distribution(probabilities):
    """
    Exact distribution for the sum of independent
    Bernoulli outcomes with unequal probabilities.
    """

    distribution = np.array([1.0])

    for probability in probabilities:
        distribution = np.convolve(
            distribution,
            [1 - probability, probability]
        )

    return distribution / distribution.sum()


def predictive_interval(probabilities):
    distribution = poisson_binomial_distribution(
        probabilities
    )

    cdf = np.cumsum(distribution)

    lower = int(
        np.searchsorted(cdf, 0.025)
    )

    upper = int(
        np.searchsorted(cdf, 0.975)
    )

    return lower, upper


# ============================================================
# OUTPUT
# ============================================================

def write_validation_results(rows):
    columns = [
        "lambda",
        "delta",
        "odds_multiplier",
        "shots",
        "actual_goals",
        "expected_goals",
        "brier",
        "log_loss",
        "roc_auc",
    ]

    with VALIDATION_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)


def write_predictions(
    player_id,
    records,
    baseline_probabilities,
    personalized_probabilities,
):
    with PREDICTIONS_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "event_id",
            "match_id",
            "player_id",
            "is_goal",
            "distance_to_goal_m",
            "shot_angle_deg",
            "xg_m1",
            "xg_m2",
            "xg_difference",
        ])

        for record, p1, p2 in zip(
            records,
            baseline_probabilities,
            personalized_probabilities,
        ):
            writer.writerow([
                record["event_id"],
                record["match_id"],
                player_id,
                record["is_goal"],
                record["distance"],
                record["angle"],
                f"{p1:.8f}",
                f"{p2:.8f}",
                f"{p2 - p1:+.8f}",
            ])


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M2 PLAYER HISTORICAL XG =====")

    train = load_dataset(TRAIN_FILE)
    test = load_dataset(TEST_FILE)

    train_ids = {
        row["event_id"] for row in train
    }

    test_ids = {
        row["event_id"] for row in test
    }

    if train_ids & test_ids:
        raise ValueError(
            "Train/test event leakage"
        )

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError(
            "Train/test match leakage"
        )

    player_id = select_player(train)

    player_train = get_player_shots(
        train, player_id
    )

    player_test = get_player_shots(
        test, player_id
    )

    if not player_test:
        raise ValueError(
            "Selected player has no test shots"
        )

    print(f"Selected player ID: {player_id}")
    print(f"Training shots: {len(player_train)}")
    print(f"Test shots: {len(player_test)}")

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nSelecting historical regularization...")

    tuning = tune_regularization(
        train,
        player_id,
    )

    best_lambda = tuning["best_lambda"]

    print(f"Selected lambda: {best_lambda}")

    write_validation_results(
        tuning["validation_results"]
    )

    # --------------------------------------------------------
    # FULL OFFICIAL TRAINING
    # --------------------------------------------------------

    print("\nFitting geometric baseline...")

    geometric_model = train_geometric_model(
        train
    )

    train_player_xg = geometric_predictions(
        geometric_model,
        player_train,
    )

    test_player_xg = geometric_predictions(
        geometric_model,
        player_test,
    )

    # --------------------------------------------------------
    # VERIFY SAME ORIGINAL M1
    # --------------------------------------------------------

    official_m1 = load_m1_predictions(
        M1_PREDICTIONS_FILE
    )

    if set(official_m1) != test_ids:
        raise ValueError(
            "Official M1 predictions do not match test"
        )

    maximum_error = 0.0

    for record, probability in zip(
        player_test,
        test_player_xg,
    ):
        saved = official_m1[record["event_id"]]

        if (
            saved["match_id"] != record["match_id"]
            or saved["is_goal"] != record["is_goal"]
        ):
            raise ValueError(
                "Original M1 test event mismatch"
            )

        maximum_error = max(
            maximum_error,
            abs(probability - saved["xg"]),
        )

    if maximum_error > 1e-5:
        raise ValueError(
            "Reconstructed M1 differs from original. "
            f"Maximum error: {maximum_error}"
        )

    # --------------------------------------------------------
    # HISTORICAL PLAYER CORRECTION
    # --------------------------------------------------------

    train_player_y = np.asarray([
        row["is_goal"]
        for row in player_train
    ])

    delta = estimate_player_delta(
        train_player_y,
        train_player_xg,
        best_lambda,
    )

    personalized_xg = adjust_probabilities(
        test_player_xg,
        delta,
    )

    test_y = np.asarray([
        row["is_goal"]
        for row in player_test
    ])

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    m1_metrics = evaluate(
        test_y,
        test_player_xg,
    )

    m2_metrics = evaluate(
        test_y,
        personalized_xg,
    )

    m1_interval = predictive_interval(
        test_player_xg
    )

    m2_interval = predictive_interval(
        personalized_xg
    )

    history = {
        "shots": len(player_train),
        "goals": int(train_player_y.sum()),
        "geometric_xg": float(
            train_player_xg.sum()
        ),
        "goals_minus_xg": float(
            train_player_y.sum()
            - train_player_xg.sum()
        ),
        "delta": delta,
        "odds_multiplier": float(
            np.exp(delta)
        ),
    }

    results = {
        "model": "M2 Player Historical xG",
        "player_id": player_id,
        "train_shots": len(train),
        "test_shots": len(test),
        "selected_player_train_shots": len(player_train),
        "selected_player_test_shots": len(player_test),
        "tuning": tuning,
        "player_history": history,
        "m1": {
            **m1_metrics,
            "pi95": list(m1_interval),
        },
        "m2": {
            **m2_metrics,
            "pi95": list(m2_interval),
        },
        "differences_m2_minus_m1": {
            "brier": (
                m2_metrics["brier"]
                - m1_metrics["brier"]
            ),
            "log_loss": (
                m2_metrics["log_loss"]
                - m1_metrics["log_loss"]
            ),
            "expected_goals": (
                m2_metrics["expected_goals"]
                - m1_metrics["expected_goals"]
            ),
        },
    }

    METRICS_FILE.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    write_predictions(
        player_id,
        player_test,
        test_player_xg,
        personalized_xg,
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    lines = [
        "===== M2 PLAYER HISTORICAL XG =====",
        "",
        f"Player ID: {player_id}",
        "Selection: most training shots",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Cutoff: {tuning['boundary']}",
        f"Historical player shots: "
        f"{tuning['player_history_shots']}",
        f"Validation player shots: "
        f"{tuning['player_validation_shots']}",
        f"Historical player goals: "
        f"{tuning['history_goals']}",
        f"Validation player goals: "
        f"{tuning['validation_goals']}",
        "",
        "Lambda | Delta | Brier | Log Loss",
    ]

    for item in tuning["validation_results"]:
        label = (
            "None (M1)"
            if item["lambda"] is None
            else str(item["lambda"])
        )

        lines.append(
            f"{label:12} | "
            f"{item['delta']:+.5f} | "
            f"{item['brier']:.6f} | "
            f"{item['log_loss']:.6f}"
        )

    lines.extend([
        "",
        f"Selected lambda: {best_lambda}",
        "",
        "===== PLAYER HISTORICAL PERFORMANCE =====",
        "",
        f"Previous shots: {history['shots']}",
        f"Previous goals: {history['goals']}",
        f"Previous geometric xG: "
        f"{history['geometric_xg']:.4f}",
        f"Previous goals - xG: "
        f"{history['goals_minus_xg']:+.4f}",
        "",
        f"Historical log-odds correction: "
        f"{delta:+.6f}",
        f"Odds multiplier: "
        f"{history['odds_multiplier']:.6f}",
        "",
        "===== OFFICIAL TEST =====",
        "",
        f"Player test shots: {len(player_test)}",
        f"Actual goals: {int(test_y.sum())}",
        "",
        "--- M1 GEOMETRIC ---",
        f"Expected goals: "
        f"{m1_metrics['expected_goals']:.4f}",
        f"Brier: {m1_metrics['brier']:.6f}",
        f"Log Loss: {m1_metrics['log_loss']:.6f}",
        f"95% predictive goal interval: {m1_interval}",
        "",
        "--- M2 PLAYER HISTORICAL ---",
        f"Expected goals: "
        f"{m2_metrics['expected_goals']:.4f}",
        f"Brier: {m2_metrics['brier']:.6f}",
        f"Log Loss: {m2_metrics['log_loss']:.6f}",
        f"95% predictive goal interval: {m2_interval}",
        "",
        "===== DIFFERENCE M2 - M1 =====",
        "",
        f"Brier: "
        f"{results['differences_m2_minus_m1']['brier']:+.6f}",
        f"Log Loss: "
        f"{results['differences_m2_minus_m1']['log_loss']:+.6f}",
        f"Expected goals: "
        f"{results['differences_m2_minus_m1']['expected_goals']:+.4f}",
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. Player selection uses official TRAIN only.",
        "2. Lambda is selected using internal time validation.",
        "3. Official TEST goals are not used in training.",
        "4. Player history is frozen at the test boundary.",
        "5. A lambda of None means no player correction.",
        "6. Historical training xG is in-sample.",
        "7. Goal intervals assume conditional independence.",
        "8. Results for one player are exploratory.",
        "9. Do not retune on official TEST results.",
    ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(METRICS_FILE)
    print(PREDICTIONS_FILE)
    print(VALIDATION_FILE)


if __name__ == "__main__":
    main()
