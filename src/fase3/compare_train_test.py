
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "data" / "processed" / "modeling"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_FILE = MODEL_DIR / "premier_league_train.csv"
TEST_FILE = MODEL_DIR / "premier_league_test.csv"
M1_PREDICTIONS_FILE = RESULTS_DIR / "m1_predictions.csv"

REPORT_FILE = RESULTS_DIR / "xg_train_test_diagnostic.txt"
GROUPS_FILE = RESULTS_DIR / "xg_train_test_groups.csv"

XG_BINS = [0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 1.01]

DISTANCE_BINS = [0, 5, 10, 15, 20, 25, 30, 40, np.inf]

ANGLE_BINS = [0, 10, 20, 30, 40, 60, 90, 181]

BOOTSTRAP_ITERATIONS = 3000
RANDOM_SEED = 42

# Difference is always TEST conversion minus TRAIN conversion.
# These boundaries define the groups, not spatial zones of the field.


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "event_id",
            "match_id",
            "is_goal",
            "distance_to_goal_m",
            "shot_angle_deg",
        }

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Missing columns in {path}")

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "is_goal": int(row["is_goal"]),
                "distance": float(row["distance_to_goal_m"]),
                "angle": float(row["shot_angle_deg"]),
            })

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    event_ids = [r["event_id"] for r in records]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError(f"Duplicate event IDs in {path}")

    for record in records:
        if record["is_goal"] not in (0, 1):
            raise ValueError("Invalid goal target")

        if not np.isfinite([
            record["distance"], record["angle"]
        ]).all():
            raise ValueError("Invalid spatial features")

    return records


def load_m1_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    predictions = {}

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        probability_column = next(
            (
                col for col in (
                    "predicted_xg",
                    "xg_m1",
                    "probability",
                    "predicted_probability",
                )
                if col in columns
            ),
            None,
        )

        if "event_id" not in columns or probability_column is None:
            raise ValueError(
                f"Invalid predictions CSV columns: {sorted(columns)}"
            )

        for row in reader:
            event_id = int(row["event_id"])
            probability = float(row[probability_column])

            if event_id in predictions:
                raise ValueError("Duplicate prediction event ID")

            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid predicted probability")

            predictions[event_id] = probability

    return predictions


# ============================================================
# MODEL
# ============================================================

def fit_geometric_model(train):
    X = np.array([
        [r["distance"], r["angle"]]
        for r in train
    ])

    y = np.array([r["is_goal"] for r in train])

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    )

    model.fit(X, y)

    return model


def predict_records(model, records):
    X = np.array([
        [r["distance"], r["angle"]]
        for r in records
    ])

    return model.predict_proba(X)[:, 1]


# ============================================================
# GROUPING AND SUMMARY
# ============================================================

def bin_index(value, boundaries):
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= value < boundaries[i + 1]:
            return i

    return None


def bin_label(index, boundaries):
    lower = boundaries[index]
    upper = boundaries[index + 1]

    if np.isinf(upper):
        return f"{lower:g}+"

    if upper > 1 and upper == 1.01:
        upper = 1.0

    return f"{lower:g}-{upper:g}"


def grouped_records(records, feature, boundaries):
    groups = defaultdict(list)

    for record in records:
        index = bin_index(record[feature], boundaries)

        if index is not None:
            groups[index].append(record)

    return groups


def summarize(records):
    if not records:
        return None

    actual = np.array([r["is_goal"] for r in records])
    predicted = np.array([r["xg"] for r in records])

    return {
        "n": len(records),
        "goals": int(actual.sum()),
        "conversion": float(actual.mean()),
        "predicted": float(predicted.mean()),
        "residual": float((actual - predicted).mean()),
    }


# ============================================================
# CLUSTER BOOTSTRAP BY MATCH
# ============================================================

def bootstrap_difference(train, test, iterations, seed):
    """
    Resample entire matches within each sample.

    This preserves the fact that shots from the same
    match are not completely independent.

    Returns a 95% percentile interval for:
        conversion_test - conversion_train
    """

    if not train or not test:
        return None

    rng = np.random.default_rng(seed)

    def match_statistics(records):
        matches = defaultdict(lambda: [0, 0])

        for record in records:
            entry = matches[record["match_id"]]
            entry[0] += record["is_goal"]
            entry[1] += 1

        return np.array(list(matches.values()), dtype=float)

    train_stats = match_statistics(train)
    test_stats = match_statistics(test)

    differences = np.empty(iterations)

    for i in range(iterations):
        train_indices = rng.integers(
            0, len(train_stats), len(train_stats)
        )

        test_indices = rng.integers(
            0, len(test_stats), len(test_stats)
        )

        sampled_train = train_stats[train_indices].sum(axis=0)
        sampled_test = test_stats[test_indices].sum(axis=0)

        train_rate = sampled_train[0] / sampled_train[1]
        test_rate = sampled_test[0] / sampled_test[1]

        differences[i] = test_rate - train_rate

    return (
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5)),
    )


# ============================================================
# COMPARISON
# ============================================================

def compare_groups(
    name,
    train,
    test,
    feature,
    boundaries,
):
    train_groups = grouped_records(
        train, feature, boundaries
    )

    test_groups = grouped_records(
        test, feature, boundaries
    )

    results = []

    for i in range(len(boundaries) - 1):
        train_group = train_groups.get(i, [])
        test_group = test_groups.get(i, [])

        a = summarize(train_group)
        b = summarize(test_group)

        if a is None or b is None:
            continue

        difference = b["conversion"] - a["conversion"]

        ci = bootstrap_difference(
            train_group,
            test_group,
            BOOTSTRAP_ITERATIONS,
            RANDOM_SEED + i,
        )

        results.append({
            "analysis": name,
            "group": bin_label(i, boundaries),
            "train_n": a["n"],
            "train_goals": a["goals"],
            "train_conversion": a["conversion"],
            "train_predicted": a["predicted"],
            "train_residual": a["residual"],
            "test_n": b["n"],
            "test_goals": b["goals"],
            "test_conversion": b["conversion"],
            "test_predicted": b["predicted"],
            "test_residual": b["residual"],
            "difference": difference,
            "ci_low": ci[0],
            "ci_high": ci[1],
        })

    return results


def format_percent(value):
    return f"{100 * value:.2f}%"


def format_signed_pp(value):
    return f"{100 * value:+.2f} pp"


def write_section(lines, title, rows):
    lines.append("")
    lines.append(f"===== {title} =====")
    lines.append("")

    for row in rows:
        lines.append(f"Group: {row['group']}")

        lines.append(
            f"  Train: {row['train_n']} shots, "
            f"{row['train_goals']} goals, "
            f"conversion={format_percent(row['train_conversion'])}, "
            f"mean_xG={format_percent(row['train_predicted'])}"
        )

        lines.append(
            f"  Test:  {row['test_n']} shots, "
            f"{row['test_goals']} goals, "
            f"conversion={format_percent(row['test_conversion'])}, "
            f"mean_xG={format_percent(row['test_predicted'])}"
        )

        lines.append(
            f"  Conversion difference (test - train): "
            f"{format_signed_pp(row['difference'])}"
        )

        lines.append(
            "  Bootstrap 95% CI: "
            f"[{format_signed_pp(row['ci_low'])}, "
            f"{format_signed_pp(row['ci_high'])}]"
        )

        lines.append(
            f"  Test calibration residual (observed - predicted): "
            f"{format_signed_pp(row['test_residual'])}"
        )

        lines.append("")


# ============================================================
# MAIN
# ============================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training data...")
    train = load_dataset(TRAIN_FILE)

    print("Loading test data...")
    test = load_dataset(TEST_FILE)

    train_ids = {r["event_id"] for r in train}
    test_ids = {r["event_id"] for r in test}

    if train_ids & test_ids:
        raise ValueError("Overlapping train/test event IDs")

    train_matches = {r["match_id"] for r in train}
    test_matches = {r["match_id"] for r in test}

    if train_matches & test_matches:
        raise ValueError("Overlapping train/test matches")

    print("Reconstructing geometric M1...")
    model = fit_geometric_model(train)

    train_probabilities = predict_records(model, train)
    reconstructed_test = predict_records(model, test)

    # Verify that the reconstructed model matches the
    # predictions from the independently executed M1.
    saved_predictions = load_m1_predictions(
        M1_PREDICTIONS_FILE
    )

    if set(saved_predictions) != test_ids:
        raise ValueError(
            "Saved M1 predictions do not match test event IDs"
        )

    maximum_error = max(
        abs(prob - saved_predictions[record["event_id"]])
        for record, prob in zip(test, reconstructed_test)
    )

    if maximum_error > 1e-5:
        raise ValueError(
            "Reconstructed M1 differs from the saved model. "
            f"Maximum difference: {maximum_error:.8f}"
        )

    for record, probability in zip(
        train, train_probabilities
    ):
        record["xg"] = float(probability)

    for record in test:
        record["xg"] = saved_predictions[record["event_id"]]

    print("Comparing xG groups...")

    xg_results = compare_groups(
        "XG",
        train,
        test,
        "xg",
        XG_BINS,
    )

    print("Comparing distance groups...")

    distance_results = compare_groups(
        "DISTANCE",
        train,
        test,
        "distance",
        DISTANCE_BINS,
    )

    print("Comparing angle groups...")

    angle_results = compare_groups(
        "ANGLE",
        train,
        test,
        "angle",
        ANGLE_BINS,
    )

    all_results = (
        xg_results
        + distance_results
        + angle_results
    )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    with GROUPS_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_results)

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    train_summary = summarize(train)
    test_summary = summarize(test)

    lines = [
        "===== PREMIER LEAGUE TRAIN/TEST DIAGNOSTIC =====",
        "",
        "Dataset: Premier League 2017/18",
        "Model: M1 geometric xG (distance + angle)",
        "Split: chronological ~75/25",
        "",
        f"Train shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Train matches: {len(train_matches)}",
        f"Test matches: {len(test_matches)}",
        "",
        f"Train goals: {train_summary['goals']}",
        f"Test goals: {test_summary['goals']}",
        "",
        "===== OVERALL CONVERSION =====",
        "",
        f"Train conversion: "
        f"{format_percent(train_summary['conversion'])}",
        f"Test conversion: "
        f"{format_percent(test_summary['conversion'])}",
        "",
        f"Train mean xG: "
        f"{format_percent(train_summary['predicted'])}",
        f"Test mean xG: "
        f"{format_percent(test_summary['predicted'])}",
        "",
        f"Train residual (observed - predicted): "
        f"{format_signed_pp(train_summary['residual'])}",
        f"Test residual (observed - predicted): "
        f"{format_signed_pp(test_summary['residual'])}",
        "",
        "NOTE: Training predictions are in-sample.",
        "They are used only for diagnostics, not independent evaluation.",
        "",
        "Bootstrap intervals resample complete matches.",
        "Intervals that include zero are compatible with",
        "no conversion difference at this uncertainty level.",
        "They do not prove equality or a variance-only cause.",
    ]

    write_section(
        lines,
        "CONVERSION BY XG",
        xg_results,
    )

    write_section(
        lines,
        "CONVERSION BY DISTANCE (METRES)",
        distance_results,
    )

    write_section(
        lines,
        "CONVERSION BY ANGLE (DEGREES)",
        angle_results,
    )

    # --------------------------------------------------------
    # TARGETED DIAGNOSTIC: HIGH XG
    # --------------------------------------------------------

    train_high = [
        r for r in train
        if 0.30 <= r["xg"] < 0.60
    ]

    test_high = [
        r for r in test
        if 0.30 <= r["xg"] < 0.60
    ]

    lines.append("")
    lines.append("===== HIGH XG DIAGNOSTIC (0.30-0.60) =====")
    lines.append("")

    if train_high and test_high:
        a = summarize(train_high)
        b = summarize(test_high)

        ci = bootstrap_difference(
            train_high,
            test_high,
            BOOTSTRAP_ITERATIONS,
            RANDOM_SEED + 100,
        )

        lines.extend([
            f"Train shots: {a['n']}",
            f"Train goals: {a['goals']}",
            f"Train conversion: {format_percent(a['conversion'])}",
            f"Train mean xG: {format_percent(a['predicted'])}",
            "",
            f"Test shots: {b['n']}",
            f"Test goals: {b['goals']}",
            f"Test conversion: {format_percent(b['conversion'])}",
            f"Test mean xG: {format_percent(b['predicted'])}",
            "",
            "Conversion difference (test - train): "
            f"{format_signed_pp(b['conversion'] - a['conversion'])}",
            "Bootstrap 95% CI: "
            f"[{format_signed_pp(ci[0])}, "
            f"{format_signed_pp(ci[1])}]",
            "",
            "Test calibration residual: "
            f"{format_signed_pp(b['residual'])}",
        ])
    else:
        lines.append(
            "Not enough observations for this comparison."
        )

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n===== DIAGNOSTIC COMPLETED =====")
    print(f"Train: {len(train)} shots")
    print(f"Test:  {len(test)} shots")
    print(f"Report: {REPORT_FILE}")
    print(f"Groups: {GROUPS_FILE}")


if __name__ == "__main__":
    main()
