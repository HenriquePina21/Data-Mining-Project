
"""
M7 - CART: COMPARATIVE ANALYSIS

Analyses:
1. ROC curves: M6-Global vs M7-CART.
2. Calibration curves and tables.
3. Paired bootstrap by match (cluster bootstrap).
4. Permutation feature importance for M7.
5. Train/test-independent comparison report.

Run from repository root:
    python src/fase3/analyze_m7_decision_tree.py

Outputs:
    results/m7/analysis/
"""

import csv
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "src/fase3/models"
sys.path.insert(0, str(MODELS_DIR))

from m6_global_xg import (
    TEST_FILE,
    load_csv,
    make_features,
    feature_names,
)

M6_FILE = ROOT / "results/m6/global_test_predictions.csv"
M7_FILE = ROOT / "results/m7/m7_test_predictions.csv"
M7_MODEL_FILE = ROOT / "results/m7/m7_model.joblib"
OUTPUT = ROOT / "results/m7/analysis"

SEED = 42
BOOTSTRAP_ITERATIONS = 2000
PERMUTATION_REPEATS = 20
CALIBRATION_BINS = 10

EPSILON = 1e-12


# ============================================================
# FILE UTILITIES
# ============================================================

def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def save_csv(filename, rows, columns=None):
    if not rows:
        return

    if columns is None:
        columns = list(rows[0])

    with (OUTPUT / filename).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )
        writer.writeheader()
        writer.writerows(rows)


def save_json(filename, data):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


# ============================================================
# DATA ALIGNMENT
# ============================================================

def index_predictions(path, probability_column):
    rows = read_csv(path)
    indexed = {}

    for row in rows:
        event_id = int(row["event_id"])

        if event_id in indexed:
            raise ValueError(
                f"Duplicate event_id in {path}: {event_id}"
            )

        indexed[event_id] = {
            "match_id": int(row["match_id"]),
            "is_goal": int(row["is_goal"]),
            "probability": float(
                row[probability_column]
            ),
        }

    return indexed


def load_comparison():
    """
    Align M6 and M7 using the official M6 test order.
    Never compare predictions using CSV row position.
    """

    test = load_csv(TEST_FILE)

    m6 = index_predictions(
        M6_FILE,
        "m6_global_xg",
    )

    m7 = index_predictions(
        M7_FILE,
        "m7_cart_xg",
    )

    test_ids = [row["event_id"] for row in test]

    if len(set(test_ids)) != len(test_ids):
        raise ValueError(
            "Duplicated IDs in official test."
        )

    if set(test_ids) != set(m6):
        raise ValueError(
            "M6 predictions do not match official test."
        )

    if set(test_ids) != set(m7):
        raise ValueError(
            "M7 predictions do not match official test."
        )

    y = []
    p6 = []
    p7 = []
    matches = []

    for row in test:
        event_id = row["event_id"]

        a = m6[event_id]
        b = m7[event_id]

        if not (
            row["match_id"]
            == a["match_id"]
            == b["match_id"]
        ):
            raise ValueError(
                f"Match mismatch: {event_id}"
            )

        if not (
            row["is_goal"]
            == a["is_goal"]
            == b["is_goal"]
        ):
            raise ValueError(
                f"Target mismatch: {event_id}"
            )

        y.append(row["is_goal"])
        p6.append(a["probability"])
        p7.append(b["probability"])
        matches.append(row["match_id"])

    y = np.asarray(y, dtype=int)
    p6 = np.asarray(p6, dtype=float)
    p7 = np.asarray(p7, dtype=float)
    matches = np.asarray(matches)

    for name, probabilities in (
        ("M6", p6),
        ("M7", p7),
    ):
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
        ):
            raise ValueError(
                f"Invalid {name} probabilities."
            )

    return test, y, p6, p7, matches


# ============================================================
# METRICS
# ============================================================

def metrics(y, probabilities):
    p = np.clip(
        probabilities,
        EPSILON,
        1.0 - EPSILON,
    )

    return {
        "brier": float(
            brier_score_loss(y, p)
        ),
        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
    }


def comparison_differences(a, b):
    """
    M7 minus M6.

    Positive Brier / Log Loss => M7 worse.
    Negative AUC => M7 worse.
    """

    return {
        key: b[key] - a[key]
        for key in ("brier", "log_loss", "auc")
    }


# ============================================================
# ROC CURVES
# ============================================================

def plot_roc(y, p6, p7):
    fig, axis = plt.subplots(figsize=(8, 6))

    for name, probabilities in (
        ("M6-Global", p6),
        ("M7-CART", p7),
    ):
        fpr, tpr, _ = roc_curve(
            y,
            probabilities,
        )

        auc = roc_auc_score(
            y,
            probabilities,
        )

        axis.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC={auc:.4f})",
        )

    axis.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random classifier",
    )

    axis.set(
        title="ROC - M6 Global vs M7 CART",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    axis.grid(alpha=0.25)
    axis.legend()

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "roc_m6_vs_m7.png",
        dpi=200,
    )
    plt.close(fig)


# ============================================================
# CALIBRATION
# ============================================================

def calibration_table(y, p, model_name):
    """
    Equal-width bins in [0, 1].

    Empty bins are omitted from the curve,
    but predictions are never removed from metrics.
    """

    edges = np.linspace(
        0.0,
        1.0,
        CALIBRATION_BINS + 1,
    )

    bin_ids = np.clip(
        np.searchsorted(
            edges,
            p,
            side="right",
        ) - 1,
        0,
        CALIBRATION_BINS - 1,
    )

    results = []

    for index in range(CALIBRATION_BINS):
        mask = bin_ids == index
        count = int(mask.sum())

        if count == 0:
            continue

        results.append({
            "model": model_name,
            "bin": index + 1,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "shots": count,
            "goals": int(y[mask].sum()),
            "mean_xg": float(p[mask].mean()),
            "goal_rate": float(y[mask].mean()),
        })

    return results


def plot_calibration(calibration_rows):
    fig, axis = plt.subplots(figsize=(8, 6))

    for name in ("M6-Global", "M7-CART"):
        rows = [
            row
            for row in calibration_rows
            if row["model"] == name
        ]

        axis.plot(
            [row["mean_xg"] for row in rows],
            [row["goal_rate"] for row in rows],
            "o-",
            linewidth=2,
            label=name,
        )

    axis.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Perfect calibration",
    )

    axis.set(
        title="Calibration - M6 vs M7",
        xlabel="Mean predicted xG",
        ylabel="Observed goal frequency",
        xlim=(0, 1),
        ylim=(0, 1),
    )

    axis.legend()
    axis.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "calibration_m6_vs_m7.png",
        dpi=200,
    )
    plt.close(fig)


# ============================================================
# PAIRED CLUSTER BOOTSTRAP
# ============================================================

def bootstrap_comparison(y, p6, p7, matches):
    """
    Resample entire matches with replacement.

    Both models are evaluated on exactly
    the same sampled shots in each repetition.

    Models are not retrained.
    """

    rng = np.random.default_rng(SEED)

    unique_matches = np.unique(matches)

    match_indices = [
        np.flatnonzero(matches == match_id)
        for match_id in unique_matches
    ]

    number_matches = len(unique_matches)

    observed_6 = metrics(y, p6)
    observed_7 = metrics(y, p7)

    observed = comparison_differences(
        observed_6,
        observed_7,
    )

    samples = []

    for iteration in range(BOOTSTRAP_ITERATIONS):
        drawn_matches = rng.integers(
            0,
            number_matches,
            size=number_matches,
        )

        indices = np.concatenate([
            match_indices[index]
            for index in drawn_matches
        ])

        sampled_y = y[indices]

        # AUC is undefined with only one class.
        if len(np.unique(sampled_y)) < 2:
            continue

        sampled_m6 = metrics(
            sampled_y,
            p6[indices],
        )

        sampled_m7 = metrics(
            sampled_y,
            p7[indices],
        )

        differences = comparison_differences(
            sampled_m6,
            sampled_m7,
        )

        samples.append({
            "iteration": iteration + 1,
            "sampled_shots": int(len(indices)),
            "brier_difference": differences["brier"],
            "log_loss_difference": differences["log_loss"],
            "auc_difference": differences["auc"],
        })

    if not samples:
        raise ValueError(
            "Bootstrap produced no valid samples."
        )

    summary = {}

    for metric in ("brier", "log_loss", "auc"):
        values = np.asarray(
            [
                row[f"{metric}_difference"]
                for row in samples
            ],
            dtype=float,
        )

        lower, upper = np.quantile(
            values,
            [0.025, 0.975],
        )

        summary[metric] = {
            "observed_m7_minus_m6": observed[metric],
            "ci_95_lower": float(lower),
            "ci_95_upper": float(upper),
            "interval_includes_zero": bool(
                lower <= 0 <= upper
            ),
        }

    return samples, summary, number_matches


def plot_bootstrap(samples, summary):
    fig, axis = plt.subplots(figsize=(8, 6))

    values = np.asarray([
        row["brier_difference"]
        for row in samples
    ])

    axis.hist(
        values,
        bins=35,
        edgecolor="black",
        alpha=0.75,
    )

    axis.axvline(
        0,
        linestyle="--",
        color="black",
        label="No difference",
    )

    observed = summary["brier"][
        "observed_m7_minus_m6"
    ]

    axis.axvline(
        observed,
        linestyle="-",
        color="red",
        label="Observed difference",
    )

    axis.set(
        title="Paired match bootstrap - Brier",
        xlabel="Brier(M7) - Brier(M6)",
        ylabel="Bootstrap frequency",
    )

    axis.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT / "bootstrap_brier_difference.png",
        dpi=200,
    )
    plt.close(fig)


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

def analyse_permutation_importance(test, y):
    """
    Diagnostic only.

    Uses the frozen official-test predictions
    and the already trained CART model.

    No hyperparameter selection or model fitting.
    """

    artifact = joblib.load(M7_MODEL_FILE)

    model = artifact["model"]

    scheme = artifact.get(
        "input_feature_scheme",
        "M6-B",
    )

    X = make_features(test, scheme)

    names = feature_names(scheme)

    if (
        len(names) != X.shape[1]
        or X.shape[1] != model.n_features_in_
    ):
        raise ValueError(
            "M7 feature scheme does not match model."
        )

    if "features" in artifact:
        if list(artifact["features"]) != names:
            raise ValueError(
                "Saved feature names do not match."
            )

    result = permutation_importance(
        estimator=model,
        X=X,
        y=y,
        scoring="neg_brier_score",
        n_repeats=PERMUTATION_REPEATS,
        random_state=SEED,
        n_jobs=1,
    )

    rows = []

    for index, name in enumerate(names):
        rows.append({
            "feature": name,
            "mean_brier_increase": float(
                result.importances_mean[index]
            ),
            "std": float(
                result.importances_std[index]
            ),
        })

    rows.sort(
        key=lambda row: row["mean_brier_increase"],
        reverse=True,
    )

    save_csv(
        "permutation_importance.csv",
        rows,
    )

    fig, axis = plt.subplots(figsize=(10, 7))

    ordered = list(reversed(rows))

    axis.barh(
        [row["feature"] for row in ordered],
        [
            row["mean_brier_increase"]
            for row in ordered
        ],
        xerr=[
            row["std"]
            for row in ordered
        ],
        capsize=3,
    )

    axis.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    axis.set(
        title="M7 - Permutation Importance",
        xlabel="Increase in Brier Score",
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "permutation_importance.png",
        dpi=200,
    )
    plt.close(fig)

    return rows


# ============================================================
# FINAL REPORT
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M7 COMPARATIVE ANALYSIS =====")

    test, y, p6, p7, matches = load_comparison()

    m6_metrics = metrics(y, p6)
    m7_metrics = metrics(y, p7)

    print(
        f"Official test: {len(y)} shots"
    )
    print(
        f"Goals: {int(y.sum())}"
    )
    print(
        f"Matches: {len(np.unique(matches))}"
    )

    # 1. ROC
    print("\n[1/4] ROC curves")
    plot_roc(y, p6, p7)

    # 2. Calibration
    print("[2/4] Calibration")

    calibration = (
        calibration_table(y, p6, "M6-Global")
        + calibration_table(y, p7, "M7-CART")
    )

    save_csv(
        "calibration_table.csv",
        calibration,
    )

    plot_calibration(calibration)

    # 3. Bootstrap
    print("[3/4] Match-level paired bootstrap")

    (
        bootstrap_samples,
        bootstrap_summary,
        number_matches,
    ) = bootstrap_comparison(
        y,
        p6,
        p7,
        matches,
    )

    save_csv(
        "bootstrap_samples.csv",
        bootstrap_samples,
    )

    save_csv(
        "bootstrap_summary.csv",
        [
            {
                "metric": metric,
                **values,
            }
            for metric, values
            in bootstrap_summary.items()
        ],
    )

    plot_bootstrap(
        bootstrap_samples,
        bootstrap_summary,
    )

    # 4. Permutation importance
    print("[4/4] Permutation importance")

    importance = analyse_permutation_importance(
        test,
        y,
    )

    # Final structured report
    report = {
        "experiment": "M7 CART vs M6 Global",
        "seed": SEED,
        "test_shots": len(y),
        "test_goals": int(y.sum()),
        "test_matches": number_matches,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "valid_bootstrap_iterations": len(
            bootstrap_samples
        ),
        "permutation_repeats": PERMUTATION_REPEATS,
        "m6_metrics": m6_metrics,
        "m7_metrics": m7_metrics,
        "difference_m7_minus_m6":
            comparison_differences(
                m6_metrics,
                m7_metrics,
            ),
        "bootstrap_summary": bootstrap_summary,
        "permutation_importance": importance,
        "methodology_notes": [
            "M6 and M7 use the same official test events.",
            "Predictions are aligned by event_id.",
            "Bootstrap resamples entire matches.",
            "Bootstrap confidence intervals are percentile intervals.",
            "Models are kept fixed during bootstrap.",
            "Permutation importance is computed on the official test.",
            "Test-based importance is exploratory, not model selection.",
            "Correlated features can distort permutation importance.",
            "No new model training was performed.",
        ],
    }

    save_json(
        "comparative_analysis.json",
        report,
    )

    # Human-readable report
    lines = [
        "===== M7 vs M6 - ADVANCED ANALYSIS =====",
        "",
        f"Official test shots: {len(y)}",
        f"Official test goals: {int(y.sum())}",
        f"Matches: {number_matches}",
        f"Seed: {SEED}",
        "",
        "===== ORIGINAL METRICS =====",
    ]

    for name, result in (
        ("M6-Global", m6_metrics),
        ("M7-CART", m7_metrics),
    ):
        lines.extend([
            name,
            f"  Brier:    {result['brier']:.6f}",
            f"  Log Loss: {result['log_loss']:.6f}",
            f"  AUC:      {result['auc']:.6f}",
            f"  xG:       {result['xg']:.2f}",
        ])

    lines.extend([
        "",
        "===== PAIRED MATCH BOOTSTRAP =====",
        f"Requested iterations: {BOOTSTRAP_ITERATIONS}",
        f"Valid iterations: {len(bootstrap_samples)}",
        "",
        "Differences are M7 minus M6.",
    ])

    for metric, result in bootstrap_summary.items():
        lines.extend([
            "",
            metric.upper(),
            (
                "  Observed difference: "
                f"{result['observed_m7_minus_m6']:+.6f}"
            ),
            (
                "  95% CI: "
                f"[{result['ci_95_lower']:+.6f}, "
                f"{result['ci_95_upper']:+.6f}]"
            ),
            (
                "  Contains zero: "
                f"{result['interval_includes_zero']}"
            ),
        ])

    lines.extend([
        "",
        "===== PERMUTATION IMPORTANCE =====",
        "Positive values indicate that permuting",
        "the feature increases Brier Score.",
        "",
    ])

    for row in importance:
        lines.append(
            f"{row['feature']}: "
            f"{row['mean_brier_increase']:+.6f} "
            f"(std={row['std']:.6f})"
        )

    lines.extend([
        "",
        "===== LIMITATIONS =====",
        "Bootstrap intervals condition on frozen models.",
        "They do not quantify uncertainty from retraining.",
        "Match clustering accounts for within-match dependence.",
        "This is a post-hoc comparison on an existing test set.",
        "Permutation importance is exploratory.",
        "Correlated predictors may affect importance rankings.",
        "Confidence intervals do not establish causal effects.",
    ])

    text = "\n".join(lines)

    (
        OUTPUT / "analysis_report.txt"
    ).write_text(
        text + "\n",
        encoding="utf-8",
    )

    print("\n" + text)
    print("\n===== ANALYSIS COMPLETE =====")


if __name__ == "__main__":
    main()
