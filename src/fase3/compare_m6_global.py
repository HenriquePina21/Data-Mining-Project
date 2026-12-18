
"""
M6 - GLOBAL MODEL DIAGNOSTICS

1. Compare M5 vs M6 on exactly the same official test shots.
2. Use match-paired bootstrap confidence intervals.
3. Check spatial symmetry/asymmetry.
4. Check whether dominant/weak-foot scenarios behave differently.
5. Produce diagnostic reports without retraining or tuning.

Run:
    python src/fase3/compare_m6_global.py

Optional:
    python src/fase3/compare_m6_global.py --m5-predictions results/m5_body_part/m5_predictions.csv

Outputs:
    results/m6/diagnostics/
        aligned_predictions.csv
        paired_bootstrap.json
        lateral_symmetry.csv
        finish_type_scenarios.csv
        diagnostic_report.txt
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "src/fase3/models"),
)

from m6_global_xg import make_features


RESULTS = ROOT / "results/m6"
OUTPUT = RESULTS / "diagnostics"

M6_MODEL = RESULTS / "m6_global_model.joblib"
M6_PREDICTIONS = RESULTS / "global_test_predictions.csv"

PREFERRED_M5 = (
    ROOT / "results/m5_body_part/m5_predictions.csv"
)

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

SEED = 42
BOOTSTRAP_ITERATIONS = 3000

PROBABILITY_COLUMNS = (
    "xg_m5",
    "m5_xg",
    "m5_probability",
    "predicted_xg",
    "predicted_probability",
    "xg",
    "probability",
    "p_goal",
)

GOAL_COLUMNS = (
    "is_goal",
    "goal",
    "target",
)


# ============================================================
# FILE HELPERS
# ============================================================

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = list(rows[0])

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


def find_m5_predictions(requested):
    if requested:
        path = Path(requested)

        if not path.is_absolute():
            path = ROOT / path

        if not path.is_file():
            raise FileNotFoundError(path)

        return path

    if PREFERRED_M5.is_file():
        return PREFERRED_M5

    candidates = sorted(
        ROOT.glob(
            "results/m5*/**/*predictions*.csv"
        )
    )

    for path in candidates:
        try:
            rows = read_csv(path)

            if rows and any(
                column in rows[0]
                for column in PROBABILITY_COLUMNS
            ):
                return path
        except (OSError, ValueError):
            continue

    raise FileNotFoundError(
        "M5 predictions not found. "
        "Use --m5-predictions PATH."
    )


def detect_column(rows, candidates):
    if not rows:
        raise ValueError("Empty CSV")

    headers = set(rows[0])

    for column in candidates:
        if column in headers:
            return column

    raise ValueError(
        "No compatible column found. "
        f"Available columns: {sorted(headers)}"
    )


def validate_probabilities(values):
    values = np.asarray(values, dtype=float)

    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
    ):
        raise ValueError(
            "Invalid probability values"
        )

    return values


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y, probabilities):
    y = np.asarray(y, dtype=int)
    p = validate_probabilities(probabilities)

    clipped = np.clip(
        p,
        1e-12,
        1 - 1e-12,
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
                clipped,
                labels=[0, 1],
            )
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


def bootstrap_by_match(
    rows,
    y,
    p_m5,
    p_m6,
):
    """
    Delta = M6 - M5.

    Negative loss difference favors M6.
    Resample entire matches rather than shots.
    """

    groups = defaultdict(list)

    for index, row in enumerate(rows):
        groups[int(row["match_id"])].append(
            index
        )

    eps = 1e-12

    p5 = np.clip(
        p_m5,
        eps,
        1 - eps,
    )

    p6 = np.clip(
        p_m6,
        eps,
        1 - eps,
    )

    delta_brier = (
        (y - p_m6) ** 2
        - (y - p_m5) ** 2
    )

    delta_log = (
        -y * np.log(p6)
        - (1 - y) * np.log1p(-p6)
        + y * np.log(p5)
        + (1 - y) * np.log1p(-p5)
    )

    match_summaries = np.asarray([
        [
            len(indices),
            float(delta_brier[indices].sum()),
            float(delta_log[indices].sum()),
        ]
        for _, indices in sorted(groups.items())
    ], dtype=float)

    rng = np.random.default_rng(SEED)

    samples = rng.integers(
        0,
        len(match_summaries),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(match_summaries),
        ),
    )

    sums = match_summaries[
        samples
    ].sum(axis=1)

    bootstrap_brier = sums[:, 1] / sums[:, 0]
    bootstrap_log = sums[:, 2] / sums[:, 0]

    return {
        "comparison": "M6 minus M5",
        "matches": len(groups),
        "iterations": BOOTSTRAP_ITERATIONS,
        "delta_brier": float(
            delta_brier.mean()
        ),
        "brier_ci95": [
            float(np.percentile(
                bootstrap_brier, 2.5
            )),
            float(np.percentile(
                bootstrap_brier, 97.5
            )),
        ],
        "delta_log_loss": float(
            delta_log.mean()
        ),
        "log_loss_ci95": [
            float(np.percentile(
                bootstrap_log, 2.5
            )),
            float(np.percentile(
                bootstrap_log, 97.5
            )),
        ],
    }


# ============================================================
# ALIGNED M5/M6 PREDICTIONS
# ============================================================

def align_predictions(m5_path):
    m5_rows = read_csv(m5_path)
    m6_rows = read_csv(M6_PREDICTIONS)

    probability_column = detect_column(
        m5_rows,
        PROBABILITY_COLUMNS,
    )

    goal_column = detect_column(
        m5_rows,
        GOAL_COLUMNS,
    )

    m5 = {}

    for row in m5_rows:
        event_id = int(row["event_id"])

        if event_id in m5:
            raise ValueError(
                f"Duplicate M5 event: {event_id}"
            )

        m5[event_id] = row

    aligned = []

    for row in m6_rows:
        event_id = int(row["event_id"])

        if event_id not in m5:
            raise ValueError(
                f"M6 event absent from M5: {event_id}"
            )

        original = m5[event_id]

        goal_m5 = int(
            float(original[goal_column])
        )

        goal_m6 = int(
            row["is_goal"]
        )

        if goal_m5 != goal_m6:
            raise ValueError(
                f"Goal mismatch: {event_id}"
            )

        if (
            "match_id" in original
            and original["match_id"]
            and int(original["match_id"])
            != int(row["match_id"])
        ):
            raise ValueError(
                f"Match mismatch: {event_id}"
            )

        aligned.append({
            "event_id": event_id,
            "match_id": int(row["match_id"]),
            "player_id": int(row["player_id"]),
            "player_name": row["player_name"],
            "finish_type": row["finish_type"],
            "shot_foot": row["shot_foot"],
            "is_goal": goal_m6,
            "xg_m5": float(
                original[probability_column]
            ),
            "xg_m6": float(
                row["m6_global_xg"]
            ),
        })

    if len({
        row["event_id"]
        for row in aligned
    }) != len(aligned):
        raise ValueError(
            "Duplicate M6 test events"
        )

    print(
        f"M5 source: {m5_path}"
    )

    print(
        f"M5 probability column: "
        f"{probability_column}"
    )

    print(
        f"Aligned events: {len(aligned)}"
    )

    return aligned


# ============================================================
# SYNTHETIC SCENARIOS
# ============================================================

def geometry(x, y):
    dx = max(
        PITCH_LENGTH - x,
        1e-5,
    )

    lateral = y - PITCH_WIDTH / 2

    distance = math.hypot(
        dx,
        lateral,
    )

    denominator = (
        dx**2
        + lateral**2
        - (GOAL_WIDTH / 2)**2
    )

    angle = math.degrees(
        math.atan2(
            GOAL_WIDTH * dx,
            denominator,
        )
    )

    if angle < 0:
        angle += 180

    return {
        "x_m": float(x),
        "y_m": float(y),
        "lateral_y_m": float(lateral),
        "distance_to_goal_m": distance,
        "shot_angle_deg": angle,
    }


def create_scenario(
    x,
    y,
    preferred_foot,
    shot_foot,
):
    if shot_foot == "head_or_other":
        finish_type = "head_or_other"

    elif preferred_foot == "both":
        finish_type = "dominant_foot"

    elif preferred_foot == shot_foot:
        finish_type = "dominant_foot"

    else:
        finish_type = "weak_foot"

    position = geometry(x, y)

    sign = {
        "right": 1.0,
        "left": -1.0,
        "head_or_other": 0.0,
    }[shot_foot]

    return {
        **position,
        "preferred_foot": preferred_foot,
        "shot_foot": shot_foot,
        "finish_type": finish_type,
        "foot_lateral_interaction": (
            position["lateral_y_m"] * sign
        ),
    }


def predict_scenarios(
    artifact,
    scenarios,
):
    model = artifact["model"]
    model_type = artifact["model_type"]

    features = make_features(
        scenarios,
        model_type,
    )

    return validate_probabilities(
        model.predict_proba(features)[:, 1]
    )


# ============================================================
# LATERAL SYMMETRY
# ============================================================

def lateral_diagnostics(artifact):
    """
    Tests:
    - same physical foot at mirrored positions;
    - mirrored physical feet and mirrored position.

    Does not assume which coordinate side is
    physically left or right until orientation
    is explicitly checked.
    """

    rows = []

    for x in (70.0, 80.0, 90.0, 97.0):
        for offset in (5.0, 12.0, 20.0):
            y_low = 34.0 - offset
            y_high = 34.0 + offset

            scenarios = [
                create_scenario(
                    x, y_low, "right", "right"
                ),
                create_scenario(
                    x, y_high, "right", "right"
                ),
                create_scenario(
                    x, y_low, "left", "left"
                ),
                create_scenario(
                    x, y_high, "left", "left"
                ),
                create_scenario(
                    x, y_low, "right", "left"
                ),
                create_scenario(
                    x, y_high, "right", "left"
                ),
                create_scenario(
                    x, y_low, "left", "right"
                ),
                create_scenario(
                    x, y_high, "left", "right"
                ),
            ]

            p = predict_scenarios(
                artifact,
                scenarios,
            )

            rows.append({
                "x_m": x,
                "offset_from_center_m": offset,
                "right_dominant_y_low": float(p[0]),
                "right_dominant_y_high": float(p[1]),
                "left_dominant_y_low": float(p[2]),
                "left_dominant_y_high": float(p[3]),
                "right_weak_y_low": float(p[4]),
                "right_weak_y_high": float(p[5]),
                "left_weak_y_low": float(p[6]),
                "left_weak_y_high": float(p[7]),
                "right_dominant_lateral_delta_pp": (
                    float((p[0] - p[1]) * 100)
                ),
                "left_dominant_lateral_delta_pp": (
                    float((p[2] - p[3]) * 100)
                ),
                "mirrored_dominant_delta_pp": (
                    float((p[0] - p[3]) * 100)
                ),
                "mirrored_weak_delta_pp": (
                    float((p[4] - p[7]) * 100)
                ),
            })

    return rows


# ============================================================
# DOMINANT / WEAK / HEAD SCENARIOS
# ============================================================

def finish_type_diagnostics(artifact):
    rows = []

    for x in (75.0, 85.0, 95.0):
        for y in (18.0, 34.0, 50.0):
            for preferred in (
                "right",
                "left",
                "both",
            ):
                scenarios = []

                for shot_foot in (
                    "left",
                    "right",
                    "head_or_other",
                ):
                    scenarios.append(
                        create_scenario(
                            x,
                            y,
                            preferred,
                            shot_foot,
                        )
                    )

                probabilities = predict_scenarios(
                    artifact,
                    scenarios,
                )

                for scenario, probability in zip(
                    scenarios,
                    probabilities,
                ):
                    rows.append({
                        "x_m": x,
                        "y_m": y,
                        "preferred_foot": preferred,
                        "shot_foot": scenario[
                            "shot_foot"
                        ],
                        "finish_type": scenario[
                            "finish_type"
                        ],
                        "probability": float(
                            probability
                        ),
                        "probability_pct": float(
                            probability * 100
                        ),
                    })

    return rows


# ============================================================
# REPORT
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--m5-predictions",
        default=None,
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== M6 GLOBAL DIAGNOSTICS ====="
    )

    m5_path = find_m5_predictions(
        args.m5_predictions
    )

    aligned = align_predictions(
        m5_path
    )

    y = np.asarray(
        [row["is_goal"] for row in aligned],
        dtype=int,
    )

    p5 = validate_probabilities([
        row["xg_m5"]
        for row in aligned
    ])

    p6 = validate_probabilities([
        row["xg_m6"]
        for row in aligned
    ])

    m5_metrics = evaluate(
        y,
        p5,
    )

    m6_metrics = evaluate(
        y,
        p6,
    )

    bootstrap = bootstrap_by_match(
        aligned,
        y,
        p5,
        p6,
    )

    write_csv(
        OUTPUT / "aligned_predictions.csv",
        aligned,
    )

    # --------------------------------------------------------
    # LOAD M6
    # --------------------------------------------------------

    artifact = joblib.load(
        M6_MODEL
    )

    if artifact["model_type"] != "M6-B":
        print(
            "Warning: selected global model is "
            f"{artifact['model_type']}, not M6-B."
        )

    lateral = lateral_diagnostics(
        artifact
    )

    finish = finish_type_diagnostics(
        artifact
    )

    write_csv(
        OUTPUT / "lateral_symmetry.csv",
        lateral,
    )

    write_csv(
        OUTPUT / "finish_type_scenarios.csv",
        finish,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    absolute_differences = [
        abs(row["right_dominant_lateral_delta_pp"])
        for row in lateral
    ] + [
        abs(row["left_dominant_lateral_delta_pp"])
        for row in lateral
    ]

    mean_lateral_difference = float(
        np.mean(absolute_differences)
    )

    summary = {
        "m5_source": str(m5_path),
        "model_type": artifact["model_type"],
        "same_test_events": len(aligned),
        "m5": m5_metrics,
        "m6": m6_metrics,
        "paired_bootstrap": bootstrap,
        "mean_absolute_lateral_difference_pp": (
            mean_lateral_difference
        ),
        "lateral_scenarios": len(lateral),
        "finish_type_scenarios": len(finish),
    }

    (
        OUTPUT / "paired_bootstrap.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== M6 GLOBAL DIAGNOSTICS =====",
        "",
        f"Model: {artifact['model_type']}",
        f"Identical test events: {len(aligned)}",
        f"Actual goals: {int(y.sum())}",
        "",
        "===== ALIGNED M5 VS M6 =====",
        "",
        (
            f"M5: Brier={m5_metrics['brier']:.6f} "
            f"LogLoss={m5_metrics['log_loss']:.6f} "
            f"AUC={m5_metrics['auc']:.6f} "
            f"xG={m5_metrics['xg']:.3f}"
        ),
        (
            f"M6: Brier={m6_metrics['brier']:.6f} "
            f"LogLoss={m6_metrics['log_loss']:.6f} "
            f"AUC={m6_metrics['auc']:.6f} "
            f"xG={m6_metrics['xg']:.3f}"
        ),
        "",
        "===== MATCH-PAIRED BOOTSTRAP =====",
        "",
        (
            f"Delta Brier (M6-M5): "
            f"{bootstrap['delta_brier']:+.8f}"
        ),
        (
            f"Brier CI95: "
            f"{bootstrap['brier_ci95']}"
        ),
        (
            f"Delta Log Loss (M6-M5): "
            f"{bootstrap['delta_log_loss']:+.8f}"
        ),
        (
            f"Log Loss CI95: "
            f"{bootstrap['log_loss_ci95']}"
        ),
        "",
        "Negative differences favor M6.",
        "",
        "===== LATERAL SYMMETRY =====",
        "",
        (
            "Mean absolute mirrored-position "
            "difference (percentage points): "
            f"{mean_lateral_difference:.4f}"
        ),
        "",
        "This measures variation, NOT evidence",
        "that a particular side is preferable.",
        "Check the sign and consistency of",
        "the differences in lateral_symmetry.csv.",
        "",
        "===== NEXT STAGE =====",
        "",
        "Construct chronological out-of-fold",
        "M6 global predictions and then fit",
        "player/finish-type spatial corrections.",
    ]

    report = "\n".join(lines)

    (
        OUTPUT / "diagnostic_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)

    print(
        "\nGenerated results in:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
