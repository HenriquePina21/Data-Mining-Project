
"""
M6 - GLOBAL SPATIAL FINISHING XG

Stage 2 of M6.

Global probability models:
    M6-A: geometry + finish type
    M6-B: geometry + finish type + lateral/foot information

No player-specific corrections in this stage.

Training:
    All eligible competitions in m6_train.csv.

Validation:
    Chronological match-level split inside training.
    Select configuration by validation Brier Score.

Official test:
    Evaluate only AFTER selecting the configuration.
    Uses m6_test.csv (eligible subset of official PL test).

Outputs:
    results/m6/global_metrics.json
    results/m6/global_report.txt
    results/m6/global_validation_predictions.csv
    results/m6/global_test_predictions.csv
    results/m6/m6_global_model.joblib

Run:
    python src/fase3/models/m6_global_xg.py
"""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data/processed/m6"
OUTPUT_DIR = ROOT / "results/m6"

TRAIN_FILE = DATA_DIR / "m6_train.csv"
TEST_FILE = DATA_DIR / "m6_test.csv"

OFFICIAL_TEST = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_test.csv"
)

MODEL_FILE = (
    OUTPUT_DIR / "m6_global_model.joblib"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

VALIDATION_RATIO = 0.20

FINISH_TYPES = (
    "dominant_foot",
    "weak_foot",
    "head_or_other",
)

SHOT_FEET = (
    "left",
    "right",
    "head_or_other",
)

MODEL_TYPES = (
    "M6-A",
    "M6-B",
)

PARAMETER_GRID = [
    {
        "max_leaf_nodes": 7,
        "max_iter": 150,
        "learning_rate": 0.05,
        "min_samples_leaf": 100,
        "l2_regularization": 10.0,
    },
    {
        "max_leaf_nodes": 15,
        "max_iter": 200,
        "learning_rate": 0.05,
        "min_samples_leaf": 100,
        "l2_regularization": 10.0,
    },
    {
        "max_leaf_nodes": 15,
        "max_iter": 250,
        "learning_rate": 0.035,
        "min_samples_leaf": 150,
        "l2_regularization": 30.0,
    },
    {
        "max_leaf_nodes": 25,
        "max_iter": 200,
        "learning_rate": 0.035,
        "min_samples_leaf": 150,
        "l2_regularization": 30.0,
    },
]


# ============================================================
# INPUT
# ============================================================

def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}"
        )

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        reader = csv.DictReader(stream)

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "match_date_utc": row[
                    "match_date_utc"
                ],
                "competition": row["competition"],
                "player_id": int(row["player_id"]),
                "player_name": row.get(
                    "player_name", ""
                ),
                "preferred_foot": row[
                    "preferred_foot"
                ],
                "shot_foot": row["shot_foot"],
                "finish_type": row["finish_type"],
                "x_m": float(row["x_m"]),
                "y_m": float(row["y_m"]),
                "lateral_y_m": float(
                    row["lateral_y_m"]
                ),
                "distance_to_goal_m": float(
                    row["distance_to_goal_m"]
                ),
                "shot_angle_deg": float(
                    row["shot_angle_deg"]
                ),
                "foot_lateral_interaction": float(
                    row["foot_lateral_interaction"]
                ),
                "is_goal": int(row["is_goal"]),
                "split": row["split"],
            })

    if not records:
        raise ValueError(
            f"Empty dataset: {path}"
        )

    return records


def parse_date(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


def validate_data(train, test):
    if (
        any(row["split"] != "train" for row in train)
        or any(row["split"] != "test" for row in test)
    ):
        raise ValueError(
            "Invalid dataset split labels."
        )

    train_ids = {
        row["event_id"]
        for row in train
    }

    test_ids = {
        row["event_id"]
        for row in test
    }

    if (
        len(train_ids) != len(train)
        or len(test_ids) != len(test)
    ):
        raise ValueError(
            "Duplicate events detected."
        )

    if train_ids & test_ids:
        raise ValueError(
            "Train/test event leakage."
        )

    train_matches = {
        row["match_id"]
        for row in train
    }

    test_matches = {
        row["match_id"]
        for row in test
    }

    if train_matches & test_matches:
        raise ValueError(
            "Train/test match leakage."
        )

    train_end = max(
        parse_date(
            row["match_date_utc"]
        )
        for row in train
    )

    test_start = min(
        parse_date(
            row["match_date_utc"]
        )
        for row in test
    )

    if train_end >= test_start:
        raise ValueError(
            "Train overlaps the official test period."
        )

    if not OFFICIAL_TEST.exists():
        raise FileNotFoundError(
            OFFICIAL_TEST
        )

    with OFFICIAL_TEST.open(
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        official = {
            int(row["event_id"]): row
            for row in csv.DictReader(stream)
        }

    if not test_ids.issubset(official):
        raise ValueError(
            "M6 test contains events outside "
            "the official Premier League test."
        )

    for row in test:
        original = official[row["event_id"]]

        if (
            row["match_id"]
            != int(original["match_id"])
        ):
            raise ValueError(
                "Official match ID mismatch."
            )

        if (
            row["is_goal"]
            != int(original["is_goal"])
        ):
            raise ValueError(
                "Official target mismatch."
            )

    for row in train + test:
        if row["finish_type"] not in FINISH_TYPES:
            raise ValueError(
                f"Invalid finish type: "
                f"{row['finish_type']}"
            )

        if row["shot_foot"] not in SHOT_FEET:
            raise ValueError(
                f"Invalid shot foot: "
                f"{row['shot_foot']}"
            )

        if row["preferred_foot"] not in (
            "left",
            "right",
            "both",
        ):
            raise ValueError(
                "Unknown preferred foot in "
                "training/test data."
            )

        if row["is_goal"] not in (0, 1):
            raise ValueError(
                "Invalid target."
            )

        if row["shot_foot"] == "head_or_other":
            expected = "head_or_other"

        elif row["preferred_foot"] == "both":
            expected = "dominant_foot"

        elif (
            row["preferred_foot"]
            == row["shot_foot"]
        ):
            expected = "dominant_foot"

        else:
            expected = "weak_foot"

        if row["finish_type"] != expected:
            raise ValueError(
                f"Incorrect foot classification "
                f"for event {row['event_id']}"
            )

        features = [
            row["distance_to_goal_m"],
            row["shot_angle_deg"],
            row["x_m"],
            row["y_m"],
            row["lateral_y_m"],
            row["foot_lateral_interaction"],
        ]

        if not np.isfinite(features).all():
            raise ValueError(
                f"Nonfinite geometry for "
                f"event {row['event_id']}"
            )

    return {
        "train_end": train_end.isoformat(),
        "test_start": test_start.isoformat(),
        "official_test_size": len(official),
        "eligible_test_size": len(test),
        "excluded_test_shots": (
            len(official) - len(test)
        ),
    }


# ============================================================
# FEATURES
# ============================================================

def one_hot(value, categories):
    return [
        float(value == category)
        for category in categories
    ]


def feature_names(model_type):
    common = [
        "distance_to_goal_m",
        "shot_angle_deg",
        "finish_dominant",
        "finish_weak",
        "finish_head_or_other",
    ]

    if model_type == "M6-A":
        return common

    return common + [
        "x_m",
        "y_m",
        "lateral_y_m",
        "absolute_lateral_m",
        "foot_lateral_interaction",
        "shot_left",
        "shot_right",
        "shot_head_or_other",
    ]


def make_features(records, model_type):
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"Unknown model: {model_type}"
        )

    result = []

    for row in records:
        features = [
            row["distance_to_goal_m"],
            row["shot_angle_deg"],
            *one_hot(
                row["finish_type"],
                FINISH_TYPES,
            ),
        ]

        if model_type == "M6-B":
            lateral = row["lateral_y_m"]

            features.extend([
                row["x_m"],
                row["y_m"],
                lateral,
                abs(lateral),
                row["foot_lateral_interaction"],
                *one_hot(
                    row["shot_foot"],
                    SHOT_FEET,
                ),
            ])

        result.append(features)

    X = np.asarray(
        result,
        dtype=np.float64,
    )

    if (
        not np.isfinite(X).all()
        or X.shape[1] != len(
            feature_names(model_type)
        )
    ):
        raise ValueError(
            "Invalid feature matrix."
        )

    return X


def get_target(records):
    return np.asarray(
        [
            row["is_goal"]
            for row in records
        ],
        dtype=np.int64,
    )


# ============================================================
# CHRONOLOGICAL VALIDATION
# ============================================================

def chronological_split(records):
    """
    Validation is separated by match and date.

    Matches with the same kickoff timestamp
    cannot be divided across the boundary.
    """

    matches = {}

    for row in records:
        match_id = row["match_id"]
        date = parse_date(
            row["match_date_utc"]
        )

        if match_id in matches:
            if matches[match_id] != date:
                raise ValueError(
                    "Inconsistent match dates."
                )
        else:
            matches[match_id] = date

    ordered_dates = sorted(
        set(matches.values())
    )

    total = len(records)

    counts = Counter(
        parse_date(
            row["match_date_utc"]
        )
        for row in records
    )

    target_train_size = int(
        total * (
            1.0 - VALIDATION_RATIO
        )
    )

    cumulative = 0
    best_boundary = None
    best_distance = float("inf")

    for date in ordered_dates[:-1]:
        cumulative += counts[date]

        distance = abs(
            cumulative - target_train_size
        )

        if distance < best_distance:
            best_distance = distance
            best_boundary = date

    if best_boundary is None:
        raise ValueError(
            "Not enough distinct dates."
        )

    internal_train = [
        row
        for row in records
        if parse_date(
            row["match_date_utc"]
        ) <= best_boundary
    ]

    validation = [
        row
        for row in records
        if parse_date(
            row["match_date_utc"]
        ) > best_boundary
    ]

    if not internal_train or not validation:
        raise ValueError(
            "Empty validation split."
        )

    if (
        max(
            parse_date(row["match_date_utc"])
            for row in internal_train
        )
        >= min(
            parse_date(row["match_date_utc"])
            for row in validation
        )
    ):
        raise ValueError(
            "Invalid chronological split."
        )

    return (
        internal_train,
        validation,
        best_boundary,
    )


# ============================================================
# MODEL
# ============================================================

def create_model(parameters):
    return HistGradientBoostingClassifier(
        loss="log_loss",
        max_leaf_nodes=parameters[
            "max_leaf_nodes"
        ],
        max_iter=parameters[
            "max_iter"
        ],
        learning_rate=parameters[
            "learning_rate"
        ],
        min_samples_leaf=parameters[
            "min_samples_leaf"
        ],
        l2_regularization=parameters[
            "l2_regularization"
        ],
        early_stopping=False,
        random_state=SEED,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y, probabilities):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    p = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if (
        len(y) != len(p)
        or len(y) == 0
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Invalid predictions."
        )

    p = np.clip(
        p,
        1e-12,
        1.0 - 1e-12,
    )

    return {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "brier": float(
            brier_score_loss(y, p)
        ),
        "log_loss": float(
            log_loss(
                y,
                p,
                labels=[0, 1],
            )
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


def calibration_by_finish_type(
    records,
    probabilities,
):
    rows = []

    for finish_type in FINISH_TYPES:
        indices = [
            i
            for i, row in enumerate(records)
            if row["finish_type"] == finish_type
        ]

        if not indices:
            continue

        y = get_target(
            [records[i] for i in indices]
        )

        p = probabilities[indices]

        rows.append({
            "finish_type": finish_type,
            **evaluate(y, p),
        })

    return rows


# ============================================================
# VALIDATION SEARCH
# ============================================================

def run_validation(
    internal_train,
    validation,
):
    y_train = get_target(
        internal_train
    )

    y_valid = get_target(
        validation
    )

    results = []

    prediction_cache = {}

    for model_type in MODEL_TYPES:
        X_train = make_features(
            internal_train,
            model_type,
        )

        X_valid = make_features(
            validation,
            model_type,
        )

        for index, parameters in enumerate(
            PARAMETER_GRID
        ):
            model = create_model(
                parameters
            )

            model.fit(
                X_train,
                y_train,
            )

            predictions = (
                model.predict_proba(
                    X_valid
                )[:, 1]
            )

            metrics = evaluate(
                y_valid,
                predictions,
            )

            record = {
                "model": model_type,
                "configuration": index + 1,
                "parameters": parameters,
                "metrics": metrics,
            }

            results.append(record)

            prediction_cache[
                (model_type, index + 1)
            ] = predictions

            print(
                f"{model_type} "
                f"config={index + 1} "
                f"Brier={metrics['brier']:.6f} "
                f"LogLoss={metrics['log_loss']:.6f} "
                f"AUC={metrics['auc']:.6f}"
            )

    best_by_type = {}

    for model_type in MODEL_TYPES:
        best_by_type[model_type] = min(
            (
                result
                for result in results
                if result["model"] == model_type
            ),
            key=lambda result: (
                result["metrics"]["brier"],
                result["metrics"]["log_loss"],
            ),
        )

    selected = min(
        (
            best_by_type["M6-A"],
            best_by_type["M6-B"],
        ),
        key=lambda result: (
            round(
                result["metrics"]["brier"],
                10,
            ),
            0 if result["model"] == "M6-A" else 1,
            result["metrics"]["log_loss"],
        ),
    )

    return (
        results,
        best_by_type,
        selected,
        prediction_cache,
    )


# ============================================================
# OUTPUT HELPERS
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def prediction_rows(records, predictions):
    output = []

    for row, p in zip(
        records,
        predictions,
    ):
        output.append({
            "event_id": row["event_id"],
            "match_id": row["match_id"],
            "match_date_utc": row[
                "match_date_utc"
            ],
            "competition": row["competition"],
            "player_id": row["player_id"],
            "player_name": row["player_name"],
            "preferred_foot": row[
                "preferred_foot"
            ],
            "shot_foot": row["shot_foot"],
            "finish_type": row["finish_type"],
            "x_m": row["x_m"],
            "y_m": row["y_m"],
            "is_goal": row["is_goal"],
            "m6_global_xg": float(p),
        })

    return output


def format_metrics(name, metrics):
    return (
        f"{name:18} "
        f"Brier={metrics['brier']:.6f} "
        f"LogLoss={metrics['log_loss']:.6f} "
        f"AUC={metrics['auc']:.6f} "
        f"xG={metrics['xg']:.2f} "
        f"Goals={metrics['goals']}"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== M6 GLOBAL XG ====="
    )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    train = load_csv(
        TRAIN_FILE
    )

    test = load_csv(
        TEST_FILE
    )

    integrity = validate_data(
        train,
        test,
    )

    print(
        f"\nGlobal training shots: {len(train)}"
    )

    print(
        f"Eligible official test shots: {len(test)}"
    )

    print(
        "Official test exclusions:",
        integrity["excluded_test_shots"],
    )

    print(
        "Training competitions:",
        dict(
            Counter(
                row["competition"]
                for row in train
            )
        ),
    )

    # --------------------------------------------------------
    # CHRONOLOGICAL VALIDATION
    # --------------------------------------------------------

    (
        internal_train,
        validation,
        validation_boundary,
    ) = chronological_split(
        train
    )

    print(
        "\n===== INTERNAL VALIDATION ====="
    )

    print(
        f"Internal training: {len(internal_train)}"
    )

    print(
        f"Validation: {len(validation)}"
    )

    print(
        f"Boundary: {validation_boundary.isoformat()}"
    )

    (
        validation_results,
        best_by_type,
        selected,
        prediction_cache,
    ) = run_validation(
        internal_train,
        validation,
    )

    print(
        "\n===== SELECTED CONFIGURATION ====="
    )

    print(
        "Selected model:",
        selected["model"],
    )

    print(
        "Parameters:",
        selected["parameters"],
    )

    print(
        format_metrics(
            "Validation",
            selected["metrics"],
        )
    )

    selected_key = (
        selected["model"],
        selected["configuration"],
    )

    validation_predictions = (
        prediction_cache[selected_key]
    )

    save_csv(
        OUTPUT_DIR
        / "global_validation_predictions.csv",
        prediction_rows(
            validation,
            validation_predictions,
        ),
    )

    # --------------------------------------------------------
    # REFIT ON FULL TRAINING
    # --------------------------------------------------------

    print(
        "\n===== FINAL GLOBAL TRAINING ====="
    )

    final_model = create_model(
        selected["parameters"]
    )

    X_train = make_features(
        train,
        selected["model"],
    )

    y_train = get_target(
        train
    )

    final_model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # OFFICIAL TEST (ONE FINAL EVALUATION)
    # --------------------------------------------------------

    X_test = make_features(
        test,
        selected["model"],
    )

    y_test = get_target(
        test
    )

    test_predictions = (
        final_model.predict_proba(
            X_test
        )[:, 1]
    )

    test_metrics = evaluate(
        y_test,
        test_predictions,
    )

    print(
        format_metrics(
            "Official test",
            test_metrics,
        )
    )

    save_csv(
        OUTPUT_DIR
        / "global_test_predictions.csv",
        prediction_rows(
            test,
            test_predictions,
        ),
    )

    calibration = calibration_by_finish_type(
        test,
        test_predictions,
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    artifact = {
        "model": final_model,
        "model_type": selected["model"],
        "features": feature_names(
            selected["model"]
        ),
        "parameters": selected["parameters"],
        "finish_types": FINISH_TYPES,
        "shot_feet": SHOT_FEET,
        "training_shots": len(train),
        "validation_boundary": (
            validation_boundary.isoformat()
        ),
        "test_start": integrity["test_start"],
    }

    joblib.dump(
        artifact,
        MODEL_FILE,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    report_data = {
        "model": "M6 Global Spatial xG",
        "integrity": integrity,
        "train_shots": len(train),
        "validation_shots": len(validation),
        "test_shots": len(test),
        "validation_boundary": (
            validation_boundary.isoformat()
        ),
        "all_validation_results": (
            validation_results
        ),
        "best_by_type": best_by_type,
        "selected_configuration": selected,
        "official_test": test_metrics,
        "test_calibration_by_finish_type": (
            calibration
        ),
    }

    (
        OUTPUT_DIR / "global_metrics.json"
    ).write_text(
        json.dumps(
            report_data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # HUMAN REPORT
    # --------------------------------------------------------

    lines = [
        "===== M6 GLOBAL SPATIAL XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Validation shots: {len(validation)}",
        f"Official test shots: {len(test)}",
        f"Official test exclusions: "
        f"{integrity['excluded_test_shots']}",
        "",
        "===== VALIDATION =====",
    ]

    for model_type in MODEL_TYPES:
        best = best_by_type[model_type]

        lines.append(
            format_metrics(
                model_type,
                best["metrics"],
            )
        )

        lines.append(
            f"  Parameters: {best['parameters']}"
        )

    lines.extend([
        "",
        f"Selected: {selected['model']}",
        "",
        "===== OFFICIAL TEST =====",
        format_metrics(
            selected["model"],
            test_metrics,
        ),
        "",
        "===== BODY-PART CALIBRATION =====",
    ])

    for row in calibration:
        lines.append(
            format_metrics(
                row["finish_type"],
                row,
            )
        )

    lines.extend([
        "",
        "===== INTERPRETATION =====",
        "",
        "M6-A uses distance, angle and finish type.",
        "M6-B additionally uses signed lateral",
        "position, coordinates and physical foot.",
        "",
        "The selected model minimizes validation",
        "Brier, not official test Brier.",
        "",
        "This model is global, not personalized.",
        "Player-specific effects belong to",
        "M6 Hierarchical (next stage).",
        "",
        "The official test is restricted to players",
        "with known left/right/both foot.",
        "",
        "For comparisons against M5, predictions",
        "must be aligned by event_id.",
    ])

    report = "\n".join(
        lines
    )

    (
        OUTPUT_DIR / "global_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + report
    )

    print(
        "\n===== GENERATED FILES ====="
    )

    for path in sorted(
        OUTPUT_DIR.glob("global_*")
    ):
        print(
            path.relative_to(ROOT)
        )

    print(
        MODEL_FILE.relative_to(ROOT)
    )


if __name__ == "__main__":
    main()
