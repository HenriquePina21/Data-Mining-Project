
"""
EXPERIMENT B - TEMPORAL SPLIT SENSITIVITY

Compare chronological 70/30, 75/25 and 80/20 splits
for the Premier League 2017/18 geometric xG model.

- Split by cumulative number of non-penalty shots.
- Keep entire matches together.
- Keep matches with identical kickoff times together.
- Train the same M1 logistic regression for each split.
- Evaluate calibration and high-xG conversion.
- Do not overwrite the official 75/25 datasets or results.

Run from project root:
    python src/fase3/compare_temporal_splits.py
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

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "data" / "processed" / "modeling"

TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"

RESULTS_DIR = (
    BASE_DIR / "results" / "split_sensitivity"
)

SPLIT_RATIOS = [0.70, 0.75, 0.80]

HIGH_XG_MIN = 0.30
HIGH_XG_MAX = 0.60

CALIBRATION_BINS = [
    0.00,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.60,
    1.00,
]

SIMULATIONS = 20000
RANDOM_SEED = 42

CSV_COLUMNS = [
    "event_id",
    "match_id",
    "match_date_utc",
    "distance_to_goal_m",
    "shot_angle_deg",
    "is_goal",
]


# ============================================================
# DATA LOADING
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        missing = (
            set(CSV_COLUMNS)
            - set(reader.fieldnames or [])
        )

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "date": parse_date(
                    row["match_date_utc"]
                ),
                "distance": float(
                    row["distance_to_goal_m"]
                ),
                "angle": float(
                    row["shot_angle_deg"]
                ),
                "is_goal": int(row["is_goal"]),
            })

    return records


def load_all_shots():
    print("Loading official 75/25 datasets...")

    train = load_csv(TRAIN_FILE)
    test = load_csv(TEST_FILE)

    records = train + test

    if not records:
        raise ValueError("No shots found")

    event_ids = [r["event_id"] for r in records]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Duplicate event IDs")

    match_dates = {}

    for record in records:
        match_id = record["match_id"]
        date = record["date"]

        if (
            match_id in match_dates
            and match_dates[match_id] != date
        ):
            raise ValueError(
                f"Inconsistent date for match {match_id}"
            )

        match_dates[match_id] = date

        if record["is_goal"] not in (0, 1):
            raise ValueError("Invalid goal target")

        if not np.isfinite([
            record["distance"],
            record["angle"],
        ]).all():
            raise ValueError(
                "Invalid spatial features"
            )

    records.sort(
        key=lambda r: (
            r["date"],
            r["match_id"],
            r["event_id"],
        )
    )

    print(f"Total shots: {len(records)}")
    print(f"Total matches: {len(match_dates)}")
    print(f"Total goals: {sum(r['is_goal'] for r in records)}")

    return records, train, test


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def temporal_split(records, ratio):
    """
    Choose the closest cumulative shot-count boundary.

    The boundary must be between different kickoff
    timestamps. No match can appear in both datasets.
    """

    counts = Counter(
        r["match_id"] for r in records
    )

    match_dates = {}

    for record in records:
        match_dates[record["match_id"]] = record["date"]

    ordered_matches = sorted(
        counts,
        key=lambda mid: (
            match_dates[mid],
            mid,
        ),
    )

    cumulative = [0]

    for match_id in ordered_matches:
        cumulative.append(
            cumulative[-1] + counts[match_id]
        )

    valid_boundaries = [
        i
        for i in range(1, len(ordered_matches))
        if (
            match_dates[ordered_matches[i - 1]]
            < match_dates[ordered_matches[i]]
        )
    ]

    if not valid_boundaries:
        raise ValueError(
            "No valid chronological boundary"
        )

    target = len(records) * ratio

    split_index = min(
        valid_boundaries,
        key=lambda i: (
            abs(cumulative[i] - target),
            i,
        ),
    )

    train_ids = set(
        ordered_matches[:split_index]
    )

    test_ids = set(
        ordered_matches[split_index:]
    )

    train = [
        r for r in records
        if r["match_id"] in train_ids
    ]

    test = [
        r for r in records
        if r["match_id"] in test_ids
    ]

    if train_ids & test_ids:
        raise AssertionError(
            "Match leakage detected"
        )

    last_train = max(
        match_dates[mid] for mid in train_ids
    )

    first_test = min(
        match_dates[mid] for mid in test_ids
    )

    if last_train >= first_test:
        raise AssertionError(
            "Temporal leakage detected"
        )

    if len(train) + len(test) != len(records):
        raise AssertionError(
            "Lost observations"
        )

    return {
        "train": train,
        "test": test,
        "train_matches": len(train_ids),
        "test_matches": len(test_ids),
        "last_train": last_train,
        "first_test": first_test,
        "actual_train_ratio": len(train) / len(records),
    }


# ============================================================
# MODEL M1
# ============================================================

def extract_arrays(records):
    X = np.asarray([
        [
            r["distance"],
            r["angle"],
        ]
        for r in records
    ], dtype=float)

    y = np.asarray([
        r["is_goal"]
        for r in records
    ], dtype=int)

    return X, y


def train_m1(train):
    X_train, y_train = extract_arrays(train)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    model.fit(X_train, y_train)

    return model


def get_predictions(model, records):
    X, y = extract_arrays(records)

    probabilities = model.predict_proba(X)[:, 1]

    return y, probabilities


# ============================================================
# METRICS
# ============================================================

def calculate_ece(y, probabilities):
    """
    Expected Calibration Error using fixed bins.

    This is descriptive and depends on bin boundaries.
    """

    total = len(y)
    ece = 0.0

    for i in range(len(CALIBRATION_BINS) - 1):
        lower = CALIBRATION_BINS[i]
        upper = CALIBRATION_BINS[i + 1]

        if i == len(CALIBRATION_BINS) - 2:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        if not np.any(mask):
            continue

        observed = float(np.mean(y[mask]))
        predicted = float(np.mean(probabilities[mask]))

        ece += (
            np.sum(mask) / total
            * abs(observed - predicted)
        )

    return float(ece)


def evaluate(y, probabilities):
    if len(np.unique(y)) != 2:
        raise ValueError(
            "Test set must contain goals and misses"
        )

    return {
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
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "ece": calculate_ece(y, probabilities),
        "predicted_goals": float(
            probabilities.sum()
        ),
        "actual_goals": int(y.sum()),
        "observed_rate": float(y.mean()),
        "predicted_rate": float(
            probabilities.mean()
        ),
    }


# ============================================================
# HIGH XG ANALYSIS
# ============================================================

def high_xg_summary(y, probabilities):
    mask = (
        (probabilities >= HIGH_XG_MIN)
        & (probabilities < HIGH_XG_MAX)
    )

    selected_y = y[mask]
    selected_p = probabilities[mask]

    count = len(selected_y)

    if count == 0:
        return {
            "count": 0,
            "goals": 0,
            "conversion": None,
            "mean_xg": None,
            "residual_pp": None,
        }

    conversion = float(selected_y.mean())
    mean_xg = float(selected_p.mean())

    return {
        "count": count,
        "goals": int(selected_y.sum()),
        "conversion": conversion,
        "mean_xg": mean_xg,
        "residual_pp": 100 * (
            conversion - mean_xg
        ),
    }


# ============================================================
# MONTE CARLO CALIBRATION CHECK
# ============================================================

def simulate_high_xg(y, probabilities, seed):
    """
    Under the null hypothesis, each shot's goal
    outcome follows Bernoulli(p_i).

    Uses a Monte Carlo Poisson-binomial approximation
    to assess the observed high-xG goal total.

    This assumes conditional independence of shots;
    it is a diagnostic, not definitive proof.
    """

    mask = (
        (probabilities >= HIGH_XG_MIN)
        & (probabilities < HIGH_XG_MAX)
    )

    y_group = y[mask]
    p_group = probabilities[mask]

    if len(y_group) == 0:
        return None

    actual_goals = int(y_group.sum())
    expected_goals = float(p_group.sum())

    variance = float(
        np.sum(p_group * (1 - p_group))
    )

    sd = float(np.sqrt(variance))

    rng = np.random.default_rng(seed)

    # Simulate the number of goals under the
    # individual probabilities predicted by M1.
    simulated_goals = np.zeros(
        SIMULATIONS,
        dtype=int,
    )

    for probability in p_group:
        simulated_goals += (
            rng.random(SIMULATIONS) < probability
        )

    observed_deviation = abs(
        actual_goals - expected_goals
    )

    simulated_deviation = np.abs(
        simulated_goals - expected_goals
    )

    # Add-one correction for Monte Carlo p-values.
    extreme = int(np.sum(
        simulated_deviation >= observed_deviation
    ))

    p_value = (
        (extreme + 1)
        / (SIMULATIONS + 1)
    )

    return {
        "expected_goals": expected_goals,
        "actual_goals": actual_goals,
        "difference_goals": (
            actual_goals - expected_goals
        ),
        "standard_deviation": sd,
        "z_approx": (
            (actual_goals - expected_goals) / sd
            if sd > 0 else None
        ),
        "p_value_two_sided": float(p_value),
        "simulated_goals_ci95": [
            int(np.percentile(simulated_goals, 2.5)),
            int(np.percentile(simulated_goals, 97.5)),
        ],
    }


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment(records, ratio):
    split = temporal_split(records, ratio)

    train = split["train"]
    test = split["test"]

    model = train_m1(train)

    y_train, p_train = get_predictions(
        model, train
    )

    y_test, p_test = get_predictions(
        model, test
    )

    metrics = evaluate(
        y_test,
        p_test,
    )

    high_train = high_xg_summary(
        y_train,
        p_train,
    )

    high_test = high_xg_summary(
        y_test,
        p_test,
    )

    high_test_simulation = simulate_high_xg(
        y_test,
        p_test,
        RANDOM_SEED + int(ratio * 100),
    )

    difference_pp = None

    if (
        high_train["conversion"] is not None
        and high_test["conversion"] is not None
    ):
        difference_pp = 100 * (
            high_test["conversion"]
            - high_train["conversion"]
        )

    return {
        "split": f"{int(ratio * 100)}/{int((1-ratio)*100)}",
        "target_train_ratio": ratio,
        "actual_train_ratio": split["actual_train_ratio"],
        "train_shots": len(train),
        "test_shots": len(test),
        "train_matches": split["train_matches"],
        "test_matches": split["test_matches"],
        "train_goals": int(y_train.sum()),
        "test_goals": int(y_test.sum()),
        "last_train_kickoff": split["last_train"].isoformat(),
        "first_test_kickoff": split["first_test"].isoformat(),
        "metrics": metrics,
        "high_xg_train": high_train,
        "high_xg_test": high_test,
        "high_xg_conversion_difference_pp": difference_pp,
        "high_xg_simulation": high_test_simulation,
    }


# ============================================================
# SAVE COMPARISON
# ============================================================

def save_csv(results):
    path = RESULTS_DIR / "split_comparison.csv"

    fields = [
        "split",
        "train_shots",
        "test_shots",
        "train_matches",
        "test_matches",
        "brier",
        "log_loss",
        "roc_auc",
        "ece",
        "high_xg_train_n",
        "high_xg_test_n",
        "high_xg_train_conversion",
        "high_xg_test_conversion",
        "high_xg_difference_pp",
        "high_xg_test_residual_pp",
        "high_xg_expected_goals",
        "high_xg_actual_goals",
        "high_xg_p_value",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for result in results:
            metrics = result["metrics"]
            train = result["high_xg_train"]
            test = result["high_xg_test"]
            simulation = result["high_xg_simulation"]

            writer.writerow({
                "split": result["split"],
                "train_shots": result["train_shots"],
                "test_shots": result["test_shots"],
                "train_matches": result["train_matches"],
                "test_matches": result["test_matches"],
                "brier": metrics["brier"],
                "log_loss": metrics["log_loss"],
                "roc_auc": metrics["roc_auc"],
                "ece": metrics["ece"],
                "high_xg_train_n": train["count"],
                "high_xg_test_n": test["count"],
                "high_xg_train_conversion": train["conversion"],
                "high_xg_test_conversion": test["conversion"],
                "high_xg_difference_pp": (
                    result["high_xg_conversion_difference_pp"]
                ),
                "high_xg_test_residual_pp": test["residual_pp"],
                "high_xg_expected_goals": (
                    simulation["expected_goals"]
                    if simulation else None
                ),
                "high_xg_actual_goals": (
                    simulation["actual_goals"]
                    if simulation else None
                ),
                "high_xg_p_value": (
                    simulation["p_value_two_sided"]
                    if simulation else None
                ),
            })

    return path


def save_report(results):
    path = RESULTS_DIR / "split_sensitivity_report.txt"

    lines = [
        "===== PREMIER LEAGUE XG SPLIT SENSITIVITY =====",
        "",
        "Model: M1 Logistic Regression",
        "Features: distance + angle",
        "Dataset: Premier League 2017/18",
        "Penalties: excluded",
        "",
        "Splits: 70/30, 75/25, 80/20",
        "Chronological, by shot count, whole matches.",
        "",
        "IMPORTANT: These test periods overlap.",
        "Comparisons are descriptive sensitivity checks.",
        "Do not select a final split based on best scores.",
    ]

    for result in results:
        metrics = result["metrics"]
        train = result["high_xg_train"]
        test = result["high_xg_test"]
        simulation = result["high_xg_simulation"]

        lines.extend([
            "",
            "=" * 58,
            f"SPLIT {result['split']}",
            "=" * 58,
            "",
            f"Train shots: {result['train_shots']}",
            f"Test shots: {result['test_shots']}",
            f"Train matches: {result['train_matches']}",
            f"Test matches: {result['test_matches']}",
            f"Train goals: {result['train_goals']}",
            f"Test goals: {result['test_goals']}",
            f"Actual train ratio: "
            f"{result['actual_train_ratio']:.2%}",
            "",
            f"Last train kickoff: "
            f"{result['last_train_kickoff']}",
            f"First test kickoff: "
            f"{result['first_test_kickoff']}",
            "",
            "--- OVERALL METRICS ---",
            "",
            f"Brier: {metrics['brier']:.6f}",
            f"Log Loss: {metrics['log_loss']:.6f}",
            f"ROC AUC: {metrics['roc_auc']:.6f}",
            f"ECE: {metrics['ece']:.6f}",
            f"Predicted goals: "
            f"{metrics['predicted_goals']:.3f}",
            f"Actual goals: {metrics['actual_goals']}",
            "",
            "--- HIGH XG (0.30-0.60) ---",
            "",
            f"Train shots: {train['count']}",
            f"Train goals: {train['goals']}",
            f"Test shots: {test['count']}",
            f"Test goals: {test['goals']}",
        ])

        if train["conversion"] is not None:
            lines.append(
                f"Train conversion: "
                f"{train['conversion']:.2%}"
            )

            lines.append(
                f"Train mean xG: "
                f"{train['mean_xg']:.2%}"
            )

        if test["conversion"] is not None:
            lines.append(
                f"Test conversion: "
                f"{test['conversion']:.2%}"
            )

            lines.append(
                f"Test mean xG: "
                f"{test['mean_xg']:.2%}"
            )

            lines.append(
                f"Test calibration residual: "
                f"{test['residual_pp']:+.2f} pp"
            )

        difference = result[
            "high_xg_conversion_difference_pp"
        ]

        if difference is not None:
            lines.append(
                f"Train/test conversion difference: "
                f"{difference:+.2f} pp"
            )

        if simulation:
            lines.extend([
                "",
                "--- HIGH XG SIMULATION ---",
                "",
                "Null hypothesis: calibrated individual",
                "M1 probabilities with independent shots.",
                "",
                f"Expected goals: "
                f"{simulation['expected_goals']:.3f}",
                f"Actual goals: "
                f"{simulation['actual_goals']}",
                f"Goal difference: "
                f"{simulation['difference_goals']:+.3f}",
                f"SD: "
                f"{simulation['standard_deviation']:.3f}",
                f"Approximate z-score: "
                f"{simulation['z_approx']:.3f}",
                f"Monte Carlo two-sided p-value: "
                f"{simulation['p_value_two_sided']:.5f}",
                f"Simulated 95% goal interval: "
                f"{simulation['simulated_goals_ci95']}",
            ])

    lines.extend([
        "",
        "=" * 58,
        "INTERPRETATION NOTES",
        "=" * 58,
        "",
        "1. High-xG train predictions are in-sample.",
        "2. High-xG groups are defined by each fitted model.",
        "3. Small groups have high statistical uncertainty.",
        "4. Simulation assumes independent shot outcomes",
        "   and treats fitted probabilities as fixed.",
        "5. P-values are exploratory, not causal evidence.",
        "6. Nested test periods are not independent.",
        "7. Keep the official 75/25 test as reference.",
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
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records, official_train, official_test = (
        load_all_shots()
    )

    results = []

    for ratio in SPLIT_RATIOS:
        print(
            f"\nRunning {int(ratio * 100)}/"
            f"{int((1 - ratio) * 100)}..."
        )

        result = run_experiment(records, ratio)
        results.append(result)

        # Verify exact reproduction of official 75/25 split.
        if ratio == 0.75:
            official_train_ids = {
                r["event_id"] for r in official_train
            }

            official_test_ids = {
                r["event_id"] for r in official_test
            }

            calculated = temporal_split(
                records, ratio
            )

            calculated_train_ids = {
                r["event_id"]
                for r in calculated["train"]
            }

            calculated_test_ids = {
                r["event_id"]
                for r in calculated["test"]
            }

            if (
                calculated_train_ids != official_train_ids
                or calculated_test_ids != official_test_ids
            ):
                raise ValueError(
                    "75/25 split does not match official files"
                )

        metrics = result["metrics"]
        high = result["high_xg_test"]

        print(
            f"Train: {result['train_shots']} | "
            f"Test: {result['test_shots']}"
        )

        print(
            f"Brier: {metrics['brier']:.6f} | "
            f"AUC: {metrics['roc_auc']:.6f}"
        )

        print(
            f"High xG test: {high['count']} shots | "
            f"Residual: {high['residual_pp']:+.2f} pp"
            if high["residual_pp"] is not None
            else "High xG test: no observations"
        )

    csv_path = save_csv(results)
    report_path = save_report(results)

    json_path = (
        RESULTS_DIR / "split_sensitivity_results.json"
    )

    json_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n===== EXPERIMENT COMPLETED =====")
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
