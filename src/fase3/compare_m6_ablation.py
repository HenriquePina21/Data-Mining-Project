
"""
M6 ABLATION STUDY
=================

Compare four M6 variants with FIXED parameters:

1. M6-Global
2. M6-Player
3. M6-Player-Type
4. M6-H (player + type + spatial)

Reuses the trained M6-H artifact.
Does NOT retrain or select hyperparameters on test.

Features:
- Identical test events for all four models
- Brier, Log Loss, AUC, total xG
- Match-paired bootstrap confidence intervals
- Test calibration by finish type
- Spatial correction reliability analysis
- Player-level diagnostic summary
- Previously recorded validation scores

Run:
    python src/fase3/compare_m6_ablation.py

Outputs:
    results/m6/ablation/
        ablation_predictions.csv
        ablation_metrics.json
        ablation_report.txt
        ablation_bootstrap.csv
        ablation_by_finish_type.csv
        ablation_spatial_reliability.csv
        ablation_players.csv
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "src/fase3/models"

sys.path.insert(0, str(MODELS_DIR))

from m6_global_xg import (
    load_csv,
    make_features,
    get_target,
    evaluate,
)

from m6_hierarchical_xg import (
    predict_hierarchical,
)

DATA_DIR = ROOT / "data/processed/m6"

RESULTS_DIR = ROOT / "results/m6"
HIERARCHICAL_DIR = RESULTS_DIR / "hierarchical"
OUTPUT_DIR = RESULTS_DIR / "ablation"

TEST_FILE = DATA_DIR / "m6_test.csv"

HIERARCHICAL_MODEL_FILE = (
    HIERARCHICAL_DIR / "m6_h_model.joblib"
)

HIERARCHICAL_METRICS_FILE = (
    HIERARCHICAL_DIR / "m6_h_metrics.json"
)

HIERARCHICAL_PREDICTIONS_FILE = (
    HIERARCHICAL_DIR
    / "m6_h_test_predictions.csv"
)

VALIDATION_FILE = (
    HIERARCHICAL_DIR / "m6_h_validation.csv"
)

SEED = 42
BOOTSTRAP_ITERATIONS = 5000

MODEL_NAMES = (
    "M6-Global",
    "M6-Player",
    "M6-Player-Type",
    "M6-H",
)

COMPARISONS = (
    ("M6-Global", "M6-Player"),
    ("M6-Player", "M6-Player-Type"),
    ("M6-Player-Type", "M6-H"),
    ("M6-Global", "M6-H"),
)

FINISH_TYPES = (
    "dominant_foot",
    "weak_foot",
    "head_or_other",
)


# ============================================================
# FILE UTILITIES
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


# ============================================================
# PREDICTION VALIDATION
# ============================================================

def validate_probabilities(p, label):
    p = np.asarray(
        p,
        dtype=float,
    )

    if not np.isfinite(p).all():
        raise ValueError(
            f"{label}: nonfinite predictions."
        )

    if np.any((p < 0) | (p > 1)):
        raise ValueError(
            f"{label}: predictions outside [0,1]."
        )

    return p


def check_saved_predictions(
    records,
    baseline,
    selected,
):
    """
    Verify that our reconstructed predictions
    match the saved M6-H official test output.

    This protects against accidentally comparing
    artifacts from different training runs.
    """

    rows = read_csv(
        HIERARCHICAL_PREDICTIONS_FILE
    )

    saved = {}

    for row in rows:
        event_id = int(
            row["event_id"]
        )

        if event_id in saved:
            raise ValueError(
                "Duplicate saved event ID."
            )

        saved[event_id] = row

    expected_ids = {
        row["event_id"]
        for row in records
    }

    if set(saved) != expected_ids:
        raise ValueError(
            "Saved predictions do not match "
            "the current M6 test events."
        )

    max_global_difference = 0.0
    max_selected_difference = 0.0

    for row, p_global, p_selected in zip(
        records,
        baseline,
        selected,
    ):
        event_id = row["event_id"]

        previous = saved[event_id]

        if (
            int(previous["is_goal"])
            != row["is_goal"]
        ):
            raise ValueError(
                f"Goal mismatch: {event_id}"
            )

        global_difference = abs(
            p_global
            - float(
                previous["xg_m6_global"]
            )
        )

        selected_difference = abs(
            p_selected
            - float(
                previous["xg_m6_selected"]
            )
        )

        max_global_difference = max(
            max_global_difference,
            global_difference,
        )

        max_selected_difference = max(
            max_selected_difference,
            selected_difference,
        )

    tolerance = 1e-9

    if (
        max_global_difference > tolerance
        or max_selected_difference > tolerance
    ):
        raise ValueError(
            "Predictions differ from saved "
            "M6-H output. Check model versions."
        )

    print(
        "Saved predictions verified."
    )


# ============================================================
# METRICS
# ============================================================

def safe_auc(y, p):
    if len(np.unique(y)) < 2:
        return None

    return float(
        roc_auc_score(y, p)
    )


def metrics_for(y, p):
    y = np.asarray(
        y,
        dtype=int,
    )

    p = validate_probabilities(
        p,
        "metrics",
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
                np.clip(
                    p,
                    1e-12,
                    1 - 1e-12,
                ),
                labels=[0, 1],
            )
        ),
        "auc": safe_auc(y, p),
    }


# ============================================================
# MATCH-PAIRED BOOTSTRAP
# ============================================================

def bootstrap_comparison(
    records,
    y,
    p_reference,
    p_candidate,
):
    """
    Comparison:
        candidate - reference

    Negative loss difference favors candidate.

    Resample entire matches, not individual
    shots, to retain within-match dependence.
    """

    y = np.asarray(
        y,
        dtype=int,
    )

    p0 = validate_probabilities(
        p_reference,
        "reference",
    )

    p1 = validate_probabilities(
        p_candidate,
        "candidate",
    )

    eps = 1e-12

    p0_safe = np.clip(
        p0, eps, 1 - eps
    )

    p1_safe = np.clip(
        p1, eps, 1 - eps
    )

    brier_delta = (
        (y - p1) ** 2
        - (y - p0) ** 2
    )

    log0 = (
        -y * np.log(p0_safe)
        - (1 - y) * np.log1p(
            -p0_safe
        )
    )

    log1 = (
        -y * np.log(p1_safe)
        - (1 - y) * np.log1p(
            -p1_safe
        )
    )

    log_delta = log1 - log0

    groups = defaultdict(list)

    for i, record in enumerate(records):
        groups[
            record["match_id"]
        ].append(i)

    match_rows = np.asarray(
        [
            [
                len(indices),
                brier_delta[
                    indices
                ].sum(),
                log_delta[
                    indices
                ].sum(),
            ]
            for _, indices in sorted(
                groups.items()
            )
        ],
        dtype=float,
    )

    rng = np.random.default_rng(
        SEED
    )

    count = len(match_rows)

    sampled_indices = rng.integers(
        0,
        count,
        size=(
            BOOTSTRAP_ITERATIONS,
            count,
        ),
    )

    sampled = match_rows[
        sampled_indices
    ].sum(axis=1)

    bootstrap_brier = (
        sampled[:, 1]
        / sampled[:, 0]
    )

    bootstrap_log = (
        sampled[:, 2]
        / sampled[:, 0]
    )

    brier_ci = np.percentile(
        bootstrap_brier,
        [2.5, 97.5],
    )

    log_ci = np.percentile(
        bootstrap_log,
        [2.5, 97.5],
    )

    return {
        "matches": count,
        "shots": int(len(y)),
        "iterations": (
            BOOTSTRAP_ITERATIONS
        ),
        "delta_brier": float(
            brier_delta.mean()
        ),
        "brier_ci95_lower": float(
            brier_ci[0]
        ),
        "brier_ci95_upper": float(
            brier_ci[1]
        ),
        "delta_log_loss": float(
            log_delta.mean()
        ),
        "log_loss_ci95_lower": float(
            log_ci[0]
        ),
        "log_loss_ci95_upper": float(
            log_ci[1]
        ),
    }


# ============================================================
# FIXED-CONFIGURATION ABLATION
# ============================================================

def construct_predictions(
    artifact,
    records,
):
    """
    All stages reuse EXACTLY the same learned
    player, type and spatial offsets.

    This isolates the incremental effect of
    including each correction term.
    """

    global_model = artifact[
        "global_model"
    ]

    model_type = artifact[
        "global_model_type"
    ]

    player_offsets = artifact[
        "player_offsets"
    ]

    type_offsets = artifact[
        "type_offsets"
    ]

    spatial = artifact[
        "spatial_histories"
    ]

    selected = artifact[
        "selected"
    ]

    if selected["name"] != "M6-H":
        raise ValueError(
            "Ablation requires an M6-H "
            "spatial model to have been selected."
        )

    parameters = selected[
        "parameters"
    ]

    bandwidth = parameters[
        "bandwidth_m"
    ]

    local_lambda = parameters[
        "local_lambda"
    ]

    baseline = (
        global_model.predict_proba(
            make_features(
                records,
                model_type,
            )
        )[:, 1]
    )

    p_player, _ = predict_hierarchical(
        records,
        baseline,
        player_offsets,
    )

    p_type, _ = predict_hierarchical(
        records,
        baseline,
        player_offsets,
        type_offsets,
    )

    p_spatial, details = (
        predict_hierarchical(
            records,
            baseline,
            player_offsets,
            type_offsets,
            spatial,
            bandwidth,
            local_lambda,
        )
    )

    predictions = {
        "M6-Global": baseline,
        "M6-Player": p_player,
        "M6-Player-Type": p_type,
        "M6-H": p_spatial,
    }

    for name in MODEL_NAMES:
        predictions[name] = (
            validate_probabilities(
                predictions[name],
                name,
            )
        )

    return predictions, details


# ============================================================
# FINISH TYPE ANALYSIS
# ============================================================

def by_finish_type(
    records,
    y,
    predictions,
):
    result = []

    for finish_type in FINISH_TYPES:
        indices = np.asarray(
            [
                i
                for i, row in enumerate(
                    records
                )
                if row["finish_type"]
                == finish_type
            ],
            dtype=int,
        )

        if len(indices) == 0:
            continue

        for name in MODEL_NAMES:
            metrics = metrics_for(
                y[indices],
                predictions[name][indices],
            )

            result.append({
                "finish_type": finish_type,
                "model": name,
                **metrics,
            })

    return result


# ============================================================
# SPATIAL RELIABILITY
# ============================================================

def reliability_bucket(
    effective_shots,
):
    if effective_shots <= 0:
        return "0"

    if effective_shots < 1:
        return "(0,1)"

    if effective_shots < 3:
        return "[1,3)"

    if effective_shots < 10:
        return "[3,10)"

    return "10+"


def spatial_reliability(
    records,
    y,
    predictions,
    details,
):
    buckets = defaultdict(list)

    for i, info in enumerate(details):
        bucket = reliability_bucket(
            info[
                "effective_local_shots"
            ]
        )

        buckets[bucket].append(i)

    result = []

    for bucket in (
        "0",
        "(0,1)",
        "[1,3)",
        "[3,10)",
        "10+",
    ):
        indices = np.asarray(
            buckets.get(
                bucket,
                [],
            ),
            dtype=int,
        )

        if len(indices) == 0:
            continue

        local_deltas = np.asarray(
            [
                details[i][
                    "local_delta"
                ]
                for i in indices
            ],
            dtype=float,
        )

        global_metrics = metrics_for(
            y[indices],
            predictions[
                "M6-Global"
            ][indices],
        )

        type_metrics = metrics_for(
            y[indices],
            predictions[
                "M6-Player-Type"
            ][indices],
        )

        spatial_metrics = metrics_for(
            y[indices],
            predictions[
                "M6-H"
            ][indices],
        )

        result.append({
            "effective_shots_bucket": bucket,
            "shots": int(len(indices)),
            "goals": int(
                y[indices].sum()
            ),
            "mean_abs_local_delta": float(
                np.abs(
                    local_deltas
                ).mean()
            ),
            "max_abs_local_delta": float(
                np.abs(
                    local_deltas
                ).max()
            ),
            "global_brier": (
                global_metrics["brier"]
            ),
            "player_type_brier": (
                type_metrics["brier"]
            ),
            "spatial_brier": (
                spatial_metrics["brier"]
            ),
            "delta_brier_spatial_vs_type": (
                spatial_metrics["brier"]
                - type_metrics["brier"]
            ),
        })

    return result


# ============================================================
# PLAYER-LEVEL ANALYSIS
# ============================================================

def analyze_players(
    records,
    y,
    predictions,
    details,
):
    groups = defaultdict(list)
    names = {}

    for i, row in enumerate(records):
        player_id = row["player_id"]

        groups[player_id].append(
            i
        )

        names[player_id] = row[
            "player_name"
        ]

    result = []

    for player_id, indices in groups.items():
        indices = np.asarray(
            indices,
            dtype=int,
        )

        p_global = predictions[
            "M6-Global"
        ][indices]

        p_type = predictions[
            "M6-Player-Type"
        ][indices]

        p_h = predictions[
            "M6-H"
        ][indices]

        y_player = y[indices]

        local = np.asarray(
            [
                details[i][
                    "local_delta"
                ]
                for i in indices
            ]
        )

        effective = np.asarray(
            [
                details[i][
                    "effective_local_shots"
                ]
                for i in indices
            ]
        )

        result.append({
            "player_id": player_id,
            "player_name": names[
                player_id
            ],
            "test_shots": int(
                len(indices)
            ),
            "test_goals": int(
                y_player.sum()
            ),
            "global_xg": float(
                p_global.sum()
            ),
            "player_type_xg": float(
                p_type.sum()
            ),
            "hierarchical_xg": float(
                p_h.sum()
            ),
            "global_brier": float(
                np.mean(
                    (
                        y_player
                        - p_global
                    ) ** 2
                )
            ),
            "hierarchical_brier": float(
                np.mean(
                    (
                        y_player
                        - p_h
                    ) ** 2
                )
            ),
            "mean_abs_local_delta": float(
                np.abs(local).mean()
            ),
            "mean_effective_local_shots": float(
                effective.mean()
            ),
        })

    result.sort(
        key=lambda row: (
            -row["test_shots"],
            row["player_name"],
        )
    )

    return result


# ============================================================
# VALIDATION SCORE REFERENCE
# ============================================================

def load_validation_reference(
    selected_parameters,
):
    """
    Reuse existing validation results.

    These are the stage-wise validation
    scores previously recorded by M6-H.

    We do not retrain or tune again.
    """

    rows = read_csv(
        VALIDATION_FILE
    )

    expected_parameters = {
        "M6-Global": {},
        "M6-Player": {
            "global_lambda": (
                selected_parameters[
                    "global_lambda"
                ]
            ),
        },
        "M6-Player-Type": {
            "global_lambda": (
                selected_parameters[
                    "global_lambda"
                ]
            ),
            "type_lambda": (
                selected_parameters[
                    "type_lambda"
                ]
            ),
        },
        "M6-H": (
            selected_parameters
        ),
    }

    results = {}

    for name in MODEL_NAMES:
        expected = (
            expected_parameters[name]
        )

        matches = []

        for row in rows:
            if row["name"] != name:
                continue

            valid = True

            for parameter in (
                "global_lambda",
                "type_lambda",
                "bandwidth_m",
                "local_lambda",
            ):
                value = row.get(
                    parameter,
                    "",
                )

                if parameter in expected:
                    if (
                        not value
                        or not np.isclose(
                            float(value),
                            float(
                                expected[
                                    parameter
                                ]
                            ),
                        )
                    ):
                        valid = False
                        break

                elif value:
                    valid = False
                    break

            if valid:
                matches.append(row)

        if len(matches) != 1:
            raise ValueError(
                "Cannot uniquely identify "
                f"validation result for {name}."
            )

        match = matches[0]

        results[name] = {
            "brier": float(
                match["brier"]
            ),
            "log_loss": float(
                match["log_loss"]
            ),
            "auc": (
                float(match["auc"])
                if match.get("auc")
                else None
            ),
        }

    return results


# ============================================================
# REPORT FORMATTING
# ============================================================

def metric_line(name, metrics):
    auc = (
        f"{metrics['auc']:.6f}"
        if metrics["auc"] is not None
        else "N/A"
    )

    return (
        f"{name:17} "
        f"Brier={metrics['brier']:.6f} "
        f"LogLoss={metrics['log_loss']:.6f} "
        f"AUC={auc} "
        f"xG={metrics['xg']:.3f}"
    )


def bootstrap_line(row):
    return (
        f"{row['reference']} -> "
        f"{row['candidate']}\n"
        f"  Brier delta: "
        f"{row['delta_brier']:+.8f}\n"
        f"  Brier CI95: "
        f"[{row['brier_ci95_lower']:+.8f}, "
        f"{row['brier_ci95_upper']:+.8f}]\n"
        f"  LogLoss delta: "
        f"{row['delta_log_loss']:+.8f}\n"
        f"  LogLoss CI95: "
        f"[{row['log_loss_ci95_lower']:+.8f}, "
        f"{row['log_loss_ci95_upper']:+.8f}]"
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
        "===== M6 ABLATION STUDY ====="
    )

    records = load_csv(
        TEST_FILE
    )

    y = get_target(
        records
    )

    if len({
        row["event_id"]
        for row in records
    }) != len(records):
        raise ValueError(
            "Duplicate test event IDs."
        )

    artifact = joblib.load(
        HIERARCHICAL_MODEL_FILE
    )

    selected = artifact[
        "selected"
    ]

    parameters = selected[
        "parameters"
    ]

    print(
        "\nFixed configuration:"
    )

    print(
        json.dumps(
            parameters,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # CONSTRUCT ALL FOUR STAGES
    # --------------------------------------------------------

    predictions, details = (
        construct_predictions(
            artifact,
            records,
        )
    )

    check_saved_predictions(
        records,
        predictions[
            "M6-Global"
        ],
        predictions[
            "M6-H"
        ],
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    print(
        "\n===== OFFICIAL TEST ====="
    )

    metrics = {}

    for name in MODEL_NAMES:
        metrics[name] = metrics_for(
            y,
            predictions[name],
        )

        print(
            metric_line(
                name,
                metrics[name],
            )
        )

    # --------------------------------------------------------
    # VALIDATION REFERENCE
    # --------------------------------------------------------

    validation = (
        load_validation_reference(
            parameters
        )
    )

    print(
        "\n===== PREVIOUS VALIDATION ====="
    )

    for name in MODEL_NAMES:
        print(
            f"{name:17} "
            f"Brier="
            f"{validation[name]['brier']:.6f} "
            f"LogLoss="
            f"{validation[name]['log_loss']:.6f}"
        )

    # --------------------------------------------------------
    # BOOTSTRAP
    # --------------------------------------------------------

    print(
        "\n===== MATCH-PAIRED BOOTSTRAP ====="
    )

    bootstrap_rows = []

    for reference, candidate in COMPARISONS:
        comparison = (
            bootstrap_comparison(
                records,
                y,
                predictions[reference],
                predictions[candidate],
            )
        )

        comparison = {
            "reference": reference,
            "candidate": candidate,
            **comparison,
        }

        bootstrap_rows.append(
            comparison
        )

        print(
            bootstrap_line(
                comparison
            )
        )

    save_csv(
        OUTPUT_DIR
        / "ablation_bootstrap.csv",
        bootstrap_rows,
    )

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    prediction_rows = []

    for i, record in enumerate(records):
        info = details[i]

        prediction_rows.append({
            "event_id": record[
                "event_id"
            ],
            "match_id": record[
                "match_id"
            ],
            "player_id": record[
                "player_id"
            ],
            "player_name": record[
                "player_name"
            ],
            "preferred_foot": record[
                "preferred_foot"
            ],
            "shot_foot": record[
                "shot_foot"
            ],
            "finish_type": record[
                "finish_type"
            ],
            "x_m": record[
                "x_m"
            ],
            "y_m": record[
                "y_m"
            ],
            "is_goal": int(
                y[i]
            ),
            "xg_global": float(
                predictions[
                    "M6-Global"
                ][i]
            ),
            "xg_player": float(
                predictions[
                    "M6-Player"
                ][i]
            ),
            "xg_player_type": float(
                predictions[
                    "M6-Player-Type"
                ][i]
            ),
            "xg_hierarchical": float(
                predictions[
                    "M6-H"
                ][i]
            ),
            "global_delta": float(
                info[
                    "global_delta"
                ]
            ),
            "type_delta": float(
                info[
                    "type_delta"
                ]
            ),
            "local_delta": float(
                info[
                    "local_delta"
                ]
            ),
            "effective_local_shots": float(
                info[
                    "effective_local_shots"
                ]
            ),
            "nearby_historical_shots": int(
                info[
                    "nearby_historical_shots"
                ]
            ),
        })

    save_csv(
        OUTPUT_DIR
        / "ablation_predictions.csv",
        prediction_rows,
    )

    # --------------------------------------------------------
    # FINISH TYPE CALIBRATION
    # --------------------------------------------------------

    finish_type_rows = by_finish_type(
        records,
        y,
        predictions,
    )

    save_csv(
        OUTPUT_DIR
        / "ablation_by_finish_type.csv",
        finish_type_rows,
    )

    # --------------------------------------------------------
    # SPATIAL RELIABILITY
    # --------------------------------------------------------

    reliability_rows = (
        spatial_reliability(
            records,
            y,
            predictions,
            details,
        )
    )

    save_csv(
        OUTPUT_DIR
        / "ablation_spatial_reliability.csv",
        reliability_rows,
    )

    # --------------------------------------------------------
    # PLAYER DIAGNOSTICS
    # --------------------------------------------------------

    player_rows = analyze_players(
        records,
        y,
        predictions,
        details,
    )

    save_csv(
        OUTPUT_DIR
        / "ablation_players.csv",
        player_rows,
    )

    # --------------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------------

    absolute_local_deltas = (
        np.asarray(
            [
                abs(
                    detail[
                        "local_delta"
                    ]
                )
                for detail in details
            ],
            dtype=float,
        )
    )

    effective_shots = np.asarray(
        [
            detail[
                "effective_local_shots"
            ]
            for detail in details
        ],
        dtype=float,
    )

    reliability_summary = {
        "mean_abs_local_delta": float(
            absolute_local_deltas.mean()
        ),
        "median_abs_local_delta": float(
            np.median(
                absolute_local_deltas
            )
        ),
        "maximum_abs_local_delta": float(
            absolute_local_deltas.max()
        ),
        "mean_effective_local_shots": float(
            effective_shots.mean()
        ),
        "median_effective_local_shots": float(
            np.median(
                effective_shots
            )
        ),
        "fraction_without_local_history": float(
            np.mean(
                effective_shots == 0
            )
        ),
        "fraction_under_3_effective_shots": float(
            np.mean(
                effective_shots < 3
            )
        ),
    }

    report_data = {
        "study": "M6 Hierarchical Ablation",
        "selection_policy": (
            "Fixed validation-selected configuration. "
            "No test-set tuning."
        ),
        "fixed_parameters": parameters,
        "test_shots": len(records),
        "test_goals": int(
            y.sum()
        ),
        "validation_reference": validation,
        "test_metrics": metrics,
        "bootstrap": bootstrap_rows,
        "spatial_reliability_summary": (
            reliability_summary
        ),
        "spatial_reliability": (
            reliability_rows
        ),
        "by_finish_type": (
            finish_type_rows
        ),
    }

    save_json(
        OUTPUT_DIR
        / "ablation_metrics.json",
        report_data,
    )

    # --------------------------------------------------------
    # HUMAN-READABLE REPORT
    # --------------------------------------------------------

    lines = [
        "===== M6 ABLATION STUDY =====",
        "",
        f"Test shots: {len(records)}",
        f"Test goals: {int(y.sum())}",
        "",
        "===== FIXED CONFIGURATION =====",
        json.dumps(
            parameters,
            ensure_ascii=False,
        ),
        "",
        "===== INTERNAL VALIDATION =====",
    ]

    for name in MODEL_NAMES:
        item = validation[name]

        lines.append(
            f"{name:17} "
            f"Brier={item['brier']:.6f} "
            f"LogLoss={item['log_loss']:.6f}"
        )

    lines.extend([
        "",
        "===== OFFICIAL TEST =====",
    ])

    for name in MODEL_NAMES:
        lines.append(
            metric_line(
                name,
                metrics[name],
            )
        )

    lines.extend([
        "",
        "===== MATCH-PAIRED BOOTSTRAP =====",
        "",
        "Delta = candidate - reference",
        "Negative loss difference favors candidate.",
        "",
    ])

    for row in bootstrap_rows:
        lines.append(
            bootstrap_line(row)
        )
        lines.append("")

    lines.extend([
        "===== SPATIAL RELIABILITY =====",
        "",
        (
            "Mean absolute local log-odds correction: "
            f"{reliability_summary['mean_abs_local_delta']:.6f}"
        ),
        (
            "Median absolute local correction: "
            f"{reliability_summary['median_abs_local_delta']:.6f}"
        ),
        (
            "Mean effective local shots: "
            f"{reliability_summary['mean_effective_local_shots']:.2f}"
        ),
        (
            "Median effective local shots: "
            f"{reliability_summary['median_effective_local_shots']:.2f}"
        ),
        (
            "No local history: "
            f"{100 * reliability_summary['fraction_without_local_history']:.2f}%"
        ),
        (
            "Under 3 effective local shots: "
            f"{100 * reliability_summary['fraction_under_3_effective_shots']:.2f}%"
        ),
        "",
        "===== RELIABILITY BUCKETS =====",
    ])

    for row in reliability_rows:
        lines.append(
            f"{row['effective_shots_bucket']:8} "
            f"shots={row['shots']:4} "
            f"local_vs_type_Brier="
            f"{row['delta_brier_spatial_vs_type']:+.7f}"
        )

    lines.extend([
        "",
        "===== INTERPRETATION NOTES =====",
        "",
        "All stages use the same test shots.",
        "All correction strengths are held fixed.",
        "The same previously fitted offsets are reused.",
        "",
        "The spatial reliability statistic measures",
        "the effective number of weighted neighbors.",
        "It is not the number of independent goals",
        "or a formal confidence interval.",
        "",
        "Spatial results are conditioned on the",
        "global/player/type offset estimation.",
        "This is an incremental ablation, not a",
        "fully independent model selection study.",
        "",
        "Multiple comparisons are exploratory.",
        "Do not retune the model using test results.",
    ])

    report = "\n".join(
        lines
    )

    (
        OUTPUT_DIR
        / "ablation_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + report
    )

    print(
        "\n===== OUTPUT FILES ====="
    )

    for path in sorted(
        OUTPUT_DIR.iterdir()
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
