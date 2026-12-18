
"""
M0.1 - Constant xG model trained on multiple leagues.

Train: multileague_train.csv
Test:  official premier_league_test.csv

Run:
    python src/fase3/models/m01_constant_multileague.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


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
    RESULTS_DIR / "m01_multileague_metrics.json"
)

PREDICTIONS_FILE = (
    RESULTS_DIR / "m01_multileague_predictions.csv"
)


# ============================================================
# DATA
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
    X = np.array([
        [r["distance"], r["angle"]]
        for r in records
    ], dtype=float)

    y = np.array([
        r["is_goal"] for r in records
    ], dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Invalid spatial features")

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Dataset must contain both classes"
        )

    return X, y


# ============================================================
# MAIN
# ============================================================

def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train = load_dataset(TRAIN_FILE)
    test = load_dataset(TEST_FILE)

    if (
        {r["event_id"] for r in train}
        & {r["event_id"] for r in test}
    ):
        raise ValueError("Train/test event leakage")

    X_train, y_train = get_arrays(train)
    X_test, y_test = get_arrays(test)

    model = DummyClassifier(
        strategy="prior"
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    metrics = {
        "model": "M0.1 Constant Multi-League",
        "training_dataset": "Multileague",
        "test_dataset": "Premier League 2017/18",
        "train_shots": len(train),
        "test_shots": len(test),
        "train_goals": int(y_train.sum()),
        "test_goals": int(y_test.sum()),
        "brier": float(
            brier_score_loss(
                y_test,
                probabilities
            )
        ),
        "log_loss": float(
            log_loss(
                y_test,
                probabilities,
                labels=[0, 1]
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        ),
        "predicted_goals": float(
            probabilities.sum()
        ),
        "actual_goals": int(y_test.sum()),
        "constant_xg": float(
            probabilities[0]
        ),
    }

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
            test, probabilities
        ):
            writer.writerow([
                record["event_id"],
                record["match_id"],
                record["is_goal"],
                record["distance"],
                record["angle"],
                f"{probability:.8f}",
            ])

    METRICS_FILE.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    print("\n===== M0.1 CONSTANT MULTILEAGUE =====")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nMetrics: {METRICS_FILE}")
    print(f"Predictions: {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
