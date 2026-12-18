
"""
M1.1 - Geometric xG trained on multiple leagues.

Features:
    distance_to_goal_m
    shot_angle_deg

Algorithm:
    StandardScaler + LogisticRegression

Train:
    multileague_train.csv

Test:
    premier_league_test.csv (official 75/25)

Run:
    python src/fase3/models/m11_geometric_multileague.py
"""

import csv
import json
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
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    BASE_DIR / "data" / "processed" / "modeling"
)

RESULTS_DIR = BASE_DIR / "results"

TRAIN_FILE = MODEL_DIR / "multileague_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"

METRICS_FILE = (
    RESULTS_DIR / "m11_multileague_metrics.json"
)

PREDICTIONS_FILE = (
    RESULTS_DIR / "m11_multileague_predictions.csv"
)

REPORT_FILE = (
    RESULTS_DIR / "m11_multileague_report.txt"
)


# ============================================================
# LOAD DATA
# ============================================================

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
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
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

    return records


def get_arrays(records):
    X = np.asarray([
        [r["distance"], r["angle"]]
        for r in records
    ], dtype=float)

    y = np.asarray([
        r["is_goal"]
        for r in records
    ], dtype=int)

    if not np.isfinite(X).all():
        raise ValueError(
            "Features contain NaN or infinity"
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Dataset must contain goals and misses"
        )

    return X, y


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y, probabilities):
    return {
        "brier": float(
            brier_score_loss(
                y,
                probabilities
            )
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1]
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y,
                probabilities
            )
        ),
        "predicted_goals": float(
            probabilities.sum()
        ),
        "actual_goals": int(y.sum()),
    }


def calculate_ece(y, probabilities):
    bins = [
        0.00,
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.60,
        1.00,
    ]

    ece = 0.0

    for i in range(len(bins) - 1):
        lower = bins[i]
        upper = bins[i + 1]

        if i == len(bins) - 2:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        if not mask.any():
            continue

        observed = float(y[mask].mean())
        predicted = float(probabilities[mask].mean())

        ece += (
            mask.sum() / len(y)
            * abs(observed - predicted)
        )

    return float(ece)


# ============================================================
# HIGH XG DIAGNOSTIC
# ============================================================

def analyze_high_xg(y, probabilities):
    mask = (
        (probabilities >= 0.30)
        & (probabilities < 0.60)
    )

    observed = y[mask]
    predicted = probabilities[mask]

    if len(observed) == 0:
        return {
            "shots": 0,
            "goals": 0,
            "mean_xg": None,
            "conversion": None,
            "residual_pp": None,
        }

    conversion = float(observed.mean())
    mean_xg = float(predicted.mean())

    return {
        "shots": int(len(observed)),
        "goals": int(observed.sum()),
        "mean_xg": mean_xg,
        "conversion": conversion,
        "residual_pp": float(
            100 * (conversion - mean_xg)
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading Multi-League training data...")
    train = load_dataset(TRAIN_FILE)

    print("Loading official Premier League test...")
    test = load_dataset(TEST_FILE)

    train_ids = {
        record["event_id"] for record in train
    }

    test_ids = {
        record["event_id"] for record in test
    }

    if train_ids & test_ids:
        raise ValueError(
            "Data leakage detected"
        )

    X_train, y_train = get_arrays(train)
    X_test, y_test = get_arrays(test)

    print(f"Training shots: {len(train)}")
    print(f"Test shots: {len(test)}")

    # Same algorithm and parameters as original M1.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    model.fit(
        X_train,
        y_train
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = calculate_metrics(
        y_test,
        probabilities
    )

    ece = calculate_ece(
        y_test,
        probabilities
    )

    high_xg = analyze_high_xg(
        y_test,
        probabilities
    )

    # Original-unit logistic regression coefficients.
    scaler = model.named_steps[
        "standardscaler"
    ]

    regression = model.named_steps[
        "logisticregression"
    ]

    coefficients = (
        regression.coef_[0] / scaler.scale_
    )

    intercept = (
        regression.intercept_[0]
        - np.dot(coefficients, scaler.mean_)
    )

    result = {
        "model": "M1.1 Geometric Multi-League",
        "training_dataset": "Multileague",
        "test_dataset": "Premier League 2017/18",
        "features": [
            "distance_to_goal_m",
            "shot_angle_deg",
        ],
        "train_shots": len(train),
        "test_shots": len(test),
        "train_goals": int(y_train.sum()),
        "test_goals": int(y_test.sum()),
        **metrics,
        "ece": ece,
        "coefficients": {
            "intercept": float(intercept),
            "distance": float(coefficients[0]),
            "angle": float(coefficients[1]),
        },
        "high_xg_030_060": high_xg,
    }

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    with PREDICTIONS_FILE.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "event_id",
            "match_id",
            "is_goal",
            "distance_to_goal_m",
            "shot_angle_deg",
            "predicted_xg",
        ])

        for record, probability in zip(
            test,
            probabilities
        ):
            writer.writerow([
                record["event_id"],
                record["match_id"],
                record["is_goal"],
                record["distance"],
                record["angle"],
                f"{probability:.8f}",
            ])

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    METRICS_FILE.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    lines = [
        "===== M1.1 GEOMETRIC MULTILEAGUE XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Training goals: {int(y_train.sum())}",
        f"Test shots: {len(test)}",
        f"Test goals: {int(y_test.sum())}",
        "",
        "===== TEST METRICS =====",
        "",
        f"Brier: {metrics['brier']:.6f}",
        f"Log Loss: {metrics['log_loss']:.6f}",
        f"ROC AUC: {metrics['roc_auc']:.6f}",
        f"ECE: {ece:.6f}",
        f"Predicted goals: "
        f"{metrics['predicted_goals']:.3f}",
        f"Actual goals: "
        f"{metrics['actual_goals']}",
        "",
        "===== COEFFICIENTS =====",
        "",
        f"Intercept: {intercept:.6f}",
        f"Distance: {coefficients[0]:.6f}",
        f"Angle: {coefficients[1]:.6f}",
        "",
        "===== HIGH XG (0.30-0.60) =====",
        "",
        f"Shots: {high_xg['shots']}",
        f"Goals: {high_xg['goals']}",
    ]

    if high_xg["shots"]:
        lines.extend([
            f"Mean xG: "
            f"{high_xg['mean_xg']:.4%}",
            f"Real conversion: "
            f"{high_xg['conversion']:.4%}",
            f"Calibration residual: "
            f"{high_xg['residual_pp']:+.4f} pp",
        ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\n".join(lines))
    print(f"\nMetrics: {METRICS_FILE}")
    print(f"Predictions: {PREDICTIONS_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
