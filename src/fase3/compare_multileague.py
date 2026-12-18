
"""
Compare M0, M0.1, M1 and M1.1 on the SAME Premier League test shots.

Comparisons:
    M0   vs M0.1  - Impact of Multi-League data (constant model)
    M1   vs M1.1  - Impact of Multi-League data (geometric model)
    M0   vs M1    - Impact of geometry (Premier League only)
    M0.1 vs M1.1  - Impact of geometry (Multi-League)

Includes:
    - Brier Score
    - Log Loss
    - ROC AUC
    - ECE
    - Paired bootstrap by match
    - Fixed high-xG group selected by original M1
    - Per-shot prediction differences

Does not train models or modify existing results.

Run:
    python src/fase3/compare_multileague.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = RESULTS_DIR / "multileague_comparison"

MODEL_FILES = {
    "M0": RESULTS_DIR / "m0_predictions.csv",
    "M0.1": RESULTS_DIR / "m01_multileague_predictions.csv",
    "M1": RESULTS_DIR / "m1_predictions.csv",
    "M1.1": RESULTS_DIR / "m11_multileague_predictions.csv",
}

MODEL_NAMES = list(MODEL_FILES)

COMPARISONS = [
    ("M0", "M0.1"),
    ("M1", "M1.1"),
    ("M0", "M1"),
    ("M0.1", "M1.1"),
]

CALIBRATION_BINS = [
    0.00, 0.05, 0.10, 0.20,
    0.30, 0.40, 0.60, 1.00,
]

HIGH_XG_MIN = 0.30
HIGH_XG_MAX = 0.60

BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_SEED = 42

EPSILON = 1e-15


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions(model_name, path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing predictions for {model_name}: {path}"
        )

    records = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        required = {
            "event_id",
            "match_id",
            "is_goal",
        }

        missing = required - columns

        if missing:
            raise ValueError(
                f"{model_name}: missing columns {missing}"
            )

        probability_column = next(
            (
                name
                for name in (
                    "predicted_xg",
                    f"xg_{model_name.lower()}",
                    "xg_m0",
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
                f"{model_name}: probability column not found. "
                f"Available columns: {sorted(columns)}"
            )

        for row in reader:
            event_id = int(row["event_id"])
            match_id = int(row["match_id"])
            target = int(row["is_goal"])
            probability = float(
                row[probability_column]
            )

            if event_id in records:
                raise ValueError(
                    f"{model_name}: duplicate event {event_id}"
                )

            if target not in (0, 1):
                raise ValueError(
                    f"{model_name}: invalid target {event_id}"
                )

            if (
                not np.isfinite(probability)
                or not 0 <= probability <= 1
            ):
                raise ValueError(
                    f"{model_name}: invalid probability "
                    f"for event {event_id}"
                )

            records[event_id] = {
                "match_id": match_id,
                "is_goal": target,
                "probability": probability,
            }

    if not records:
        raise ValueError(
            f"{model_name}: empty predictions file"
        )

    print(
        f"{model_name}: loaded {len(records)} predictions"
    )

    return records


# ============================================================
# ALIGN SAME TEST OBSERVATIONS
# ============================================================

def align_predictions(datasets):
    reference = datasets["M1"]

    reference_ids = set(reference)

    for name, records in datasets.items():
        ids = set(records)

        if ids != reference_ids:
            missing = reference_ids - ids
            extra = ids - reference_ids

            raise ValueError(
                f"{name}: different test observations. "
                f"Missing={len(missing)}, Extra={len(extra)}"
            )

        for event_id in reference_ids:
            ref = reference[event_id]
            current = records[event_id]

            if (
                ref["match_id"] != current["match_id"]
                or ref["is_goal"] != current["is_goal"]
            ):
                raise ValueError(
                    f"{name}: inconsistent event {event_id}"
                )

    event_ids = sorted(reference_ids)

    match_ids = np.asarray([
        reference[eid]["match_id"]
        for eid in event_ids
    ], dtype=np.int64)

    targets = np.asarray([
        reference[eid]["is_goal"]
        for eid in event_ids
    ], dtype=int)

    predictions = {
        name: np.asarray(
            [
                records[eid]["probability"]
                for eid in event_ids
            ],
            dtype=float,
        )
        for name, records in datasets.items()
    }

    return event_ids, match_ids, targets, predictions


# ============================================================
# CALIBRATION
# ============================================================

def expected_calibration_error(y, p):
    ece = 0.0

    for index in range(
        len(CALIBRATION_BINS) - 1
    ):
        lower = CALIBRATION_BINS[index]
        upper = CALIBRATION_BINS[index + 1]

        if index == len(CALIBRATION_BINS) - 2:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        observed = float(y[mask].mean())
        predicted = float(p[mask].mean())

        ece += (
            count / len(y)
            * abs(observed - predicted)
        )

    return float(ece)


# ============================================================
# OVERALL METRICS
# ============================================================

def calculate_metrics(y, p):
    return {
        "n": int(len(y)),
        "actual_goals": int(y.sum()),
        "predicted_goals": float(p.sum()),
        "mean_xg": float(p.mean()),
        "conversion": float(y.mean()),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
        "ece": expected_calibration_error(y, p),
        "residual_pp": float(
            100 * (y.mean() - p.mean())
        ),
    }


# ============================================================
# INDIVIDUAL SHOT ERRORS
# ============================================================

def brier_errors(y, p):
    return (y - p) ** 2


def log_loss_errors(y, p):
    clipped = np.clip(
        p,
        EPSILON,
        1 - EPSILON,
    )

    return -(
        y * np.log(clipped)
        + (1 - y) * np.log1p(-clipped)
    )


# ============================================================
# PAIRED CLUSTER BOOTSTRAP
# ============================================================

def paired_bootstrap(
    match_ids,
    errors_a,
    errors_b,
    seed,
):
    """
    Positive difference means B is worse than A.

    Delta:
        mean(error_B) - mean(error_A)

    Resample entire matches, not individual shots.
    Both models use exactly the same sampled matches.
    """

    differences = errors_b - errors_a

    group_stats = defaultdict(
        lambda: [0.0, 0]
    )

    for match_id, difference in zip(
        match_ids,
        differences,
    ):
        stats = group_stats[int(match_id)]
        stats[0] += float(difference)
        stats[1] += 1

    matrix = np.asarray(
        list(group_stats.values()),
        dtype=float,
    )

    if len(matrix) < 2:
        return None

    rng = np.random.default_rng(seed)

    n_matches = len(matrix)

    bootstrap_results = np.empty(
        BOOTSTRAP_ITERATIONS
    )

    for iteration in range(
        BOOTSTRAP_ITERATIONS
    ):
        indices = rng.integers(
            0,
            n_matches,
            size=n_matches,
        )

        sampled = matrix[indices].sum(
            axis=0
        )

        bootstrap_results[iteration] = (
            sampled[0] / sampled[1]
        )

    observed = float(
        np.mean(differences)
    )

    low, high = np.percentile(
        bootstrap_results,
        [2.5, 97.5],
    )

    return {
        "delta": observed,
        "ci_low": float(low),
        "ci_high": float(high),
    }


# ============================================================
# PAIRED MODEL COMPARISON
# ============================================================

def compare_pair(
    name_a,
    name_b,
    y,
    match_ids,
    predictions,
    seed,
):
    p_a = predictions[name_a]
    p_b = predictions[name_b]

    brier = paired_bootstrap(
        match_ids,
        brier_errors(y, p_a),
        brier_errors(y, p_b),
        seed,
    )

    loss = paired_bootstrap(
        match_ids,
        log_loss_errors(y, p_a),
        log_loss_errors(y, p_b),
        seed + 100,
    )

    prediction_shift = p_b - p_a

    return {
        "model_a": name_a,
        "model_b": name_b,
        "mean_prediction_shift": float(
            prediction_shift.mean()
        ),
        "mean_absolute_prediction_shift": float(
            np.abs(prediction_shift).mean()
        ),
        "shots_higher_in_b": int(
            np.sum(prediction_shift > 1e-8)
        ),
        "shots_lower_in_b": int(
            np.sum(prediction_shift < -1e-8)
        ),
        "brier_delta": brier["delta"],
        "brier_ci_low": brier["ci_low"],
        "brier_ci_high": brier["ci_high"],
        "log_loss_delta": loss["delta"],
        "log_loss_ci_low": loss["ci_low"],
        "log_loss_ci_high": loss["ci_high"],
    }


# ============================================================
# FIXED HIGH-XG GROUP
# ============================================================

def fixed_high_xg_analysis(
    y,
    predictions,
):
    """
    Define the group ONCE using original M1.

    Compare all models on the same event IDs.

    Warning:
    This group was chosen after inspecting original
    test calibration, so results are exploratory.
    """

    original_m1 = predictions["M1"]

    mask = (
        (original_m1 >= HIGH_XG_MIN)
        & (original_m1 < HIGH_XG_MAX)
    )

    if not np.any(mask):
        raise ValueError(
            "No shots in M1 high-xG group"
        )

    selected_y = y[mask]

    results = {}

    for name, p in predictions.items():
        selected_p = p[mask]

        actual_goals = int(
            selected_y.sum()
        )

        expected_goals = float(
            selected_p.sum()
        )

        results[name] = {
            "shots": int(len(selected_y)),
            "actual_goals": actual_goals,
            "expected_goals": expected_goals,
            "conversion": float(
                selected_y.mean()
            ),
            "mean_xg": float(
                selected_p.mean()
            ),
            "residual_pp": float(
                100 * (
                    selected_y.mean()
                    - selected_p.mean()
                )
            ),
            "brier": float(
                brier_score_loss(
                    selected_y,
                    selected_p,
                )
            ),
            "log_loss": float(
                log_loss(
                    selected_y,
                    selected_p,
                    labels=[0, 1],
                )
            ),
        }

    return mask, results


# ============================================================
# SAVE PER-SHOT COMPARISON
# ============================================================

def save_shot_comparison(
    event_ids,
    match_ids,
    y,
    predictions,
    high_mask,
):
    path = (
        OUTPUT_DIR
        / "multileague_shot_comparison.csv"
    )

    columns = [
        "event_id",
        "match_id",
        "is_goal",
        "m0_xg",
        "m01_xg",
        "m1_xg",
        "m11_xg",
        "m11_minus_m1",
        "m11_minus_m1_brier",
        "m11_minus_m1_log_loss",
        "high_xg_by_m1",
    ]

    brier_delta = (
        brier_errors(y, predictions["M1.1"])
        - brier_errors(y, predictions["M1"])
    )

    loss_delta = (
        log_loss_errors(y, predictions["M1.1"])
        - log_loss_errors(y, predictions["M1"])
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(columns)

        for i, event_id in enumerate(event_ids):
            writer.writerow([
                event_id,
                int(match_ids[i]),
                int(y[i]),
                f"{predictions['M0'][i]:.8f}",
                f"{predictions['M0.1'][i]:.8f}",
                f"{predictions['M1'][i]:.8f}",
                f"{predictions['M1.1'][i]:.8f}",
                f"{predictions['M1.1'][i] - predictions['M1'][i]:.8f}",
                f"{brier_delta[i]:.8f}",
                f"{loss_delta[i]:.8f}",
                int(high_mask[i]),
            ])

    return path


# ============================================================
# SAVE METRICS CSV
# ============================================================

def save_metrics_csv(metrics):
    path = (
        OUTPUT_DIR
        / "multileague_model_metrics.csv"
    )

    columns = [
        "model",
        "shots",
        "goals",
        "predicted_goals",
        "brier",
        "log_loss",
        "auc",
        "ece",
        "residual_pp",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(columns)

        for name, values in metrics.items():
            writer.writerow([
                name,
                values["n"],
                values["actual_goals"],
                f"{values['predicted_goals']:.6f}",
                f"{values['brier']:.8f}",
                f"{values['log_loss']:.8f}",
                (
                    f"{values['auc']:.8f}"
                    if values["auc"] is not None
                    else ""
                ),
                f"{values['ece']:.8f}",
                f"{values['residual_pp']:+.6f}",
            ])

    return path


# ============================================================
# REPORT
# ============================================================

def save_report(
    metrics,
    comparisons,
    high_results,
    n_matches,
):
    path = (
        OUTPUT_DIR
        / "multileague_comparison_report.txt"
    )

    lines = [
        "===== MULTILEAGUE MODEL COMPARISON =====",
        "",
        "Models: M0, M0.1, M1, M1.1",
        "Test: Premier League 2017/18",
        "Penalties: excluded",
        "",
        f"Test shots: {metrics['M1']['n']}",
        f"Test matches: {n_matches}",
        f"Observed goals: {metrics['M1']['actual_goals']}",
        "",
        "===== OVERALL MODEL METRICS =====",
    ]

    for name, m in metrics.items():
        lines.extend([
            "",
            f"--- {name} ---",
            f"Brier: {m['brier']:.6f}",
            f"Log Loss: {m['log_loss']:.6f}",
            f"ROC AUC: {m['auc']:.6f}",
            f"ECE: {m['ece']:.6f}",
            f"Predicted goals: {m['predicted_goals']:.3f}",
            f"Actual goals: {m['actual_goals']}",
            f"Residual: {m['residual_pp']:+.3f} pp",
        ])

    lines.extend([
        "",
        "===== PAIRED MODEL COMPARISONS =====",
        "",
        "Delta = error(model B) - error(model A)",
        "Negative delta means model B improves.",
        "95% CIs use paired bootstrap by match.",
    ])

    for result in comparisons:
        name_a = result["model_a"]
        name_b = result["model_b"]

        lines.extend([
            "",
            f"--- {name_a} vs {name_b} ---",
            f"Mean prediction shift (B-A): "
            f"{result['mean_prediction_shift']:+.6f}",
            f"Mean absolute prediction shift: "
            f"{result['mean_absolute_prediction_shift']:.6f}",
            f"Shots with higher prediction in B: "
            f"{result['shots_higher_in_b']}",
            f"Shots with lower prediction in B: "
            f"{result['shots_lower_in_b']}",
            "",
            f"Brier delta: "
            f"{result['brier_delta']:+.8f}",
            f"Brier 95% CI: "
            f"[{result['brier_ci_low']:+.8f}, "
            f"{result['brier_ci_high']:+.8f}]",
            "",
            f"Log Loss delta: "
            f"{result['log_loss_delta']:+.8f}",
            f"Log Loss 95% CI: "
            f"[{result['log_loss_ci_low']:+.8f}, "
            f"{result['log_loss_ci_high']:+.8f}]",
        ])

    lines.extend([
        "",
        "===== FIXED HIGH-XG GROUP =====",
        "",
        "Group: shots with original M1 xG in [0.30, 0.60)",
        "The SAME events are evaluated by all models.",
        "",
    ])

    for name, result in high_results.items():
        lines.extend([
            f"--- {name} ---",
            f"Shots: {result['shots']}",
            f"Actual goals: {result['actual_goals']}",
            f"Expected goals: {result['expected_goals']:.3f}",
            f"Observed conversion: {result['conversion']:.4%}",
            f"Mean predicted xG: {result['mean_xg']:.4%}",
            f"Calibration residual: "
            f"{result['residual_pp']:+.3f} pp",
            f"Brier: {result['brier']:.6f}",
            f"Log Loss: {result['log_loss']:.6f}",
            "",
        ])

    m1 = high_results["M1"]
    m11 = high_results["M1.1"]

    lines.extend([
        "===== M1.1 VS M1: FIXED HIGH-XG GROUP =====",
        "",
        "Difference in predicted goals (M1.1 - M1): "
        f"{m11['expected_goals'] - m1['expected_goals']:+.3f}",
        "Difference in calibration residual (M1.1 - M1): "
        f"{m11['residual_pp'] - m1['residual_pp']:+.3f} pp",
        "Difference in Brier (M1.1 - M1): "
        f"{m11['brier'] - m1['brier']:+.6f}",
        "Difference in Log Loss (M1.1 - M1): "
        f"{m11['log_loss'] - m1['log_loss']:+.6f}",
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. All models use identical test event IDs.",
        "2. The Multi-League models only change training data.",
        "3. Bootstrap resamples complete matches.",
        "4. Confidence intervals including zero do not",
        "   establish a meaningful performance difference.",
        "5. ECE depends on the selected probability bins.",
        "6. The high-xG group was identified after test",
        "   inspection; conclusions are exploratory.",
        "7. Differences do not prove causation.",
        "8. Do not select or tune models based repeatedly",
        "   on the held-out test results.",
    ])

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return path


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== MULTILEAGUE COMPARISON =====")

    datasets = {
        name: load_predictions(name, path)
        for name, path in MODEL_FILES.items()
    }

    (
        event_ids,
        match_ids,
        y,
        predictions,
    ) = align_predictions(datasets)

    n_matches = len(set(match_ids.tolist()))

    print(
        f"\nValidated: {len(event_ids)} identical shots"
    )
    print(f"Matches: {n_matches}")
    print(f"Observed goals: {int(y.sum())}")

    # --------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------

    metrics = {
        name: calculate_metrics(
            y,
            predictions[name],
        )
        for name in MODEL_NAMES
    }

    # --------------------------------------------
    # PAIRED COMPARISONS
    # --------------------------------------------

    comparisons = []

    for index, (name_a, name_b) in enumerate(
        COMPARISONS
    ):
        print(
            f"Comparing {name_a} vs {name_b}..."
        )

        result = compare_pair(
            name_a,
            name_b,
            y,
            match_ids,
            predictions,
            BOOTSTRAP_SEED + index * 1000,
        )

        comparisons.append(result)

    # --------------------------------------------
    # FIXED HIGH-XG GROUP
    # --------------------------------------------

    high_mask, high_results = (
        fixed_high_xg_analysis(
            y,
            predictions,
        )
    )

    # --------------------------------------------
    # OUTPUT
    # --------------------------------------------

    metrics_path = save_metrics_csv(metrics)

    shots_path = save_shot_comparison(
        event_ids,
        match_ids,
        y,
        predictions,
        high_mask,
    )

    report_path = save_report(
        metrics,
        comparisons,
        high_results,
        n_matches,
    )

    # --------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------

    print("\n===== OVERALL METRICS =====")

    for name, m in metrics.items():
        print(
            f"{name:5} | "
            f"Brier={m['brier']:.6f} | "
            f"LogLoss={m['log_loss']:.6f} | "
            f"AUC={m['auc']:.6f} | "
            f"ECE={m['ece']:.6f}"
        )

    print("\n===== FIXED HIGH-XG GROUP =====")

    for name, result in high_results.items():
        print(
            f"{name:5} | "
            f"Shots={result['shots']} | "
            f"Expected={result['expected_goals']:.2f} | "
            f"Actual={result['actual_goals']} | "
            f"Residual={result['residual_pp']:+.2f} pp"
        )

    print("\n===== FILES =====")
    print(f"Report: {report_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Shot comparison: {shots_path}")


if __name__ == "__main__":
    main()
