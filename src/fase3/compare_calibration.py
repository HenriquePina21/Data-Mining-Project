
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

M0_FILE = RESULTS_DIR / "m0_predictions.csv"
M1_FILE = RESULTS_DIR / "m1_predictions.csv"

REPORT_FILE = RESULTS_DIR / "xg_calibration_report.txt"
BINS_FILE = RESULTS_DIR / "xg_calibration_bins.csv"
DISTANCE_FILE = RESULTS_DIR / "xg_calibration_by_distance.csv"
PLOT_FILE = RESULTS_DIR / "xg_calibration_curve.png"


# ==================================================
# CONFIGURATION
# ==================================================

# Probability bins for calibration.
PROBABILITY_BINS = [
    0.00,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.60,
    1.00,
]

# Distance intervals, in metres.
DISTANCE_BINS = [
    (0, 5),
    (5, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30),
    (30, 40),
    (40, float("inf")),
]


# ==================================================
# READ PREDICTIONS
# ==================================================

def read_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Predictions file not found: {path}"
        )

    records = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {path}")

        required = {"event_id", "match_id", "is_goal"}

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

        # Support independent model prediction files.
        probability_column = None

        for candidate in (
            "predicted_xg",
            "xg_m0",
            "xg_m1",
            "probability",
            "predicted_probability",
        ):
            if candidate in reader.fieldnames:
                probability_column = candidate
                break

        if probability_column is None:
            raise ValueError(
                f"No probability column found in {path.name}. "
                f"Available columns: {reader.fieldnames}"
            )

        for row in reader:
            event_id = int(row["event_id"])

            if event_id in records:
                raise ValueError(
                    f"Duplicate event ID {event_id} in {path.name}"
                )

            probability = float(row[probability_column])

            if (
                not math.isfinite(probability)
                or not 0 <= probability <= 1
            ):
                raise ValueError(
                    f"Invalid probability for event {event_id}"
                )

            target = int(row["is_goal"])

            if target not in (0, 1):
                raise ValueError(
                    f"Invalid target for event {event_id}"
                )

            records[event_id] = {
                "event_id": event_id,
                "match_id": int(row["match_id"]),
                "is_goal": target,
                "probability": probability,
                "distance": (
                    float(row["distance_to_goal_m"])
                    if row.get("distance_to_goal_m")
                    not in (None, "")
                    else None
                ),
            }

    return records


print("Reading M0 predictions...")
m0 = read_predictions(M0_FILE)

print("Reading M1 predictions...")
m1 = read_predictions(M1_FILE)


# ==================================================
# VALIDATE SAME TEST SET
# ==================================================

if set(m0) != set(m1):
    raise ValueError(
        "M0 and M1 were evaluated on different event IDs."
    )

event_ids = sorted(m0)

for event_id in event_ids:
    left = m0[event_id]
    right = m1[event_id]

    if (
        left["match_id"] != right["match_id"]
        or left["is_goal"] != right["is_goal"]
    ):
        raise ValueError(
            f"Inconsistent test data for event {event_id}"
        )


y_true = np.asarray(
    [m0[event_id]["is_goal"] for event_id in event_ids],
    dtype=int,
)

p_m0 = np.asarray(
    [m0[event_id]["probability"] for event_id in event_ids],
    dtype=float,
)

p_m1 = np.asarray(
    [m1[event_id]["probability"] for event_id in event_ids],
    dtype=float,
)

distances = np.asarray(
    [
        (
            m1[event_id]["distance"]
            if m1[event_id]["distance"] is not None
            else (
                m0[event_id]["distance"]
                if m0[event_id]["distance"] is not None
                else np.nan
            )
        )
        for event_id in event_ids
    ],
    dtype=float,
)

if not np.isfinite(distances).all():
    raise ValueError(
        "Some test shots have missing or invalid distances."
    )

print(f"Validated test shots: {len(event_ids):,}")


# ==================================================
# EVALUATION METRICS
# ==================================================

def evaluate(y, probabilities):
    return {
        "brier": brier_score_loss(y, probabilities),
        "log_loss": log_loss(
            y,
            probabilities,
            labels=[0, 1]
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "mean_prediction": float(np.mean(probabilities)),
        "observed_rate": float(np.mean(y)),
        "total_xg": float(np.sum(probabilities)),
        "actual_goals": int(np.sum(y)),
    }


metrics_m0 = evaluate(y_true, p_m0)
metrics_m1 = evaluate(y_true, p_m1)


# ==================================================
# PROBABILITY CALIBRATION
# ==================================================

def get_bin_index(value, boundaries):
    """
    Bins are left-inclusive, right-exclusive,
    except for the final bin, which includes 1.
    """

    for index in range(len(boundaries) - 1):
        lower = boundaries[index]
        upper = boundaries[index + 1]

        if lower <= value < upper:
            return index

        if index == len(boundaries) - 2 and value == upper:
            return index

    raise ValueError(f"Value outside bins: {value}")


def calculate_calibration(y, probabilities):
    groups = defaultdict(list)

    for outcome, probability in zip(y, probabilities):
        index = get_bin_index(
            float(probability),
            PROBABILITY_BINS
        )

        groups[index].append(
            (int(outcome), float(probability))
        )

    rows = []
    total = len(y)

    ece = 0.0

    for index in range(len(PROBABILITY_BINS) - 1):

        lower = PROBABILITY_BINS[index]
        upper = PROBABILITY_BINS[index + 1]

        observations = groups[index]

        if not observations:
            rows.append({
                "bin": f"{lower:.2f}-{upper:.2f}",
                "count": 0,
                "goals": 0,
                "mean_predicted": None,
                "observed_rate": None,
                "absolute_error": None,
            })
            continue

        values_y = np.asarray(
            [item[0] for item in observations]
        )

        values_p = np.asarray(
            [item[1] for item in observations]
        )

        mean_predicted = float(np.mean(values_p))
        observed_rate = float(np.mean(values_y))
        error = abs(mean_predicted - observed_rate)

        ece += len(observations) / total * error

        rows.append({
            "bin": f"{lower:.2f}-{upper:.2f}",
            "count": len(observations),
            "goals": int(values_y.sum()),
            "mean_predicted": mean_predicted,
            "observed_rate": observed_rate,
            "absolute_error": error,
        })

    return rows, ece


calibration_m0, ece_m0 = calculate_calibration(
    y_true, p_m0
)

calibration_m1, ece_m1 = calculate_calibration(
    y_true, p_m1
)


# ==================================================
# CALIBRATION BY DISTANCE
# ==================================================

def calculate_distance_analysis(
    y,
    probabilities,
    distances
):
    rows = []

    for lower, upper in DISTANCE_BINS:

        mask = (
            (distances >= lower)
            & (distances < upper)
        )

        y_group = y[mask]
        p_group = probabilities[mask]

        if len(y_group) == 0:
            continue

        observed_rate = float(np.mean(y_group))
        predicted_rate = float(np.mean(p_group))

        # AUC is undefined when only one class is present.
        auc = (
            roc_auc_score(y_group, p_group)
            if len(np.unique(y_group)) == 2
            else None
        )

        rows.append({
            "distance_range": (
                f"{lower}-{upper}"
                if math.isfinite(upper)
                else f"{lower}+"
            ),
            "count": len(y_group),
            "goals": int(y_group.sum()),
            "observed_rate": observed_rate,
            "mean_predicted": predicted_rate,
            "brier": brier_score_loss(
                y_group,
                p_group
            ),
            "roc_auc": auc,
        })

    return rows


distance_m0 = calculate_distance_analysis(
    y_true, p_m0, distances
)

distance_m1 = calculate_distance_analysis(
    y_true, p_m1, distances
)


# ==================================================
# SAVE CSV — CALIBRATION BINS
# ==================================================

with BINS_FILE.open(
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "model",
        "probability_bin",
        "count",
        "goals",
        "mean_predicted",
        "observed_rate",
        "absolute_error",
    ])

    for model_name, rows in (
        ("M0", calibration_m0),
        ("M1", calibration_m1),
    ):
        for row in rows:
            writer.writerow([
                model_name,
                row["bin"],
                row["count"],
                row["goals"],
                row["mean_predicted"],
                row["observed_rate"],
                row["absolute_error"],
            ])


# ==================================================
# SAVE CSV — DISTANCE ANALYSIS
# ==================================================

with DISTANCE_FILE.open(
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "model",
        "distance_range_m",
        "count",
        "goals",
        "observed_rate",
        "mean_predicted",
        "brier",
        "roc_auc",
    ])

    for model_name, rows in (
        ("M0", distance_m0),
        ("M1", distance_m1),
    ):
        for row in rows:
            writer.writerow([
                model_name,
                row["distance_range"],
                row["count"],
                row["goals"],
                row["observed_rate"],
                row["mean_predicted"],
                row["brier"],
                row["roc_auc"],
            ])


# ==================================================
# CALIBRATION PLOT
# ==================================================

fig, ax = plt.subplots(figsize=(8, 7))

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Perfect calibration"
)

for model_name, rows in (
    ("M0", calibration_m0),
    ("M1", calibration_m1),
):
    valid_rows = [
        row for row in rows
        if row["count"] > 0
    ]

    x = [
        row["mean_predicted"]
        for row in valid_rows
    ]

    y = [
        row["observed_rate"]
        for row in valid_rows
    ]

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=f"{model_name} (ECE={ece_m0:.4f})"
        if model_name == "M0"
        else f"{model_name} (ECE={ece_m1:.4f})"
    )

ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed goal frequency")
ax.set_title("Premier League xG — Calibration")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(PLOT_FILE, dpi=200)
plt.close(fig)


# ==================================================
# TEXT REPORT
# ==================================================

def format_number(value, decimals=6):
    if value is None:
        return "N/A"

    return f"{value:.{decimals}f}"


with REPORT_FILE.open(
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "===== PREMIER LEAGUE XG CALIBRATION =====\n\n"
    )

    report.write(
        f"Test observations: {len(y_true)}\n"
    )
    report.write(
        f"Observed goals: {int(y_true.sum())}\n"
    )
    report.write(
        f"Observed goal rate: {np.mean(y_true):.6f}\n"
    )

    report.write("\n===== OVERALL METRICS =====\n")

    for name, metrics, ece in (
        ("M0", metrics_m0, ece_m0),
        ("M1", metrics_m1, ece_m1),
    ):
        report.write(f"\n{name}\n")

        for key, value in metrics.items():
            report.write(
                f"{key}: {value:.6f}\n"
            )

        report.write(f"ECE: {ece:.6f}\n")

    report.write(
        "\n===== PROBABILITY CALIBRATION =====\n"
    )

    for name, rows in (
        ("M0", calibration_m0),
        ("M1", calibration_m1),
    ):
        report.write(f"\n{name}\n")

        report.write(
            f"{'Bin':12}"
            f"{'Shots':>8}"
            f"{'Goals':>8}"
            f"{'Predicted':>12}"
            f"{'Observed':>12}"
            f"{'Abs.Error':>12}\n"
        )

        for row in rows:
            report.write(
                f"{row['bin']:12}"
                f"{row['count']:>8}"
                f"{row['goals']:>8}"
                f"{format_number(row['mean_predicted']):>12}"
                f"{format_number(row['observed_rate']):>12}"
                f"{format_number(row['absolute_error']):>12}\n"
            )

    report.write("\n===== CALIBRATION BY DISTANCE =====\n")

    for name, rows in (
        ("M0", distance_m0),
        ("M1", distance_m1),
    ):
        report.write(f"\n{name}\n")

        report.write(
            f"{'Distance':12}"
            f"{'Shots':>8}"
            f"{'Goals':>8}"
            f"{'Predicted':>12}"
            f"{'Observed':>12}"
            f"{'Brier':>12}"
            f"{'AUC':>12}\n"
        )

        for row in rows:
            report.write(
                f"{row['distance_range']:12}"
                f"{row['count']:>8}"
                f"{row['goals']:>8}"
                f"{format_number(row['mean_predicted']):>12}"
                f"{format_number(row['observed_rate']):>12}"
                f"{format_number(row['brier']):>12}"
                f"{format_number(row['roc_auc']):>12}\n"
            )


# ==================================================
# FINAL OUTPUT
# ==================================================

print("\n===== CALIBRATION COMPLETED =====")
print(f"Test shots: {len(y_true):,}")
print(f"Observed goals: {int(y_true.sum())}")

print(f"\nM0 ECE: {ece_m0:.6f}")
print(f"M1 ECE: {ece_m1:.6f}")

print(f"\nReport: {REPORT_FILE}")
print(f"Bins CSV: {BINS_FILE}")
print(f"Distance CSV: {DISTANCE_FILE}")
print(f"Calibration plot: {PLOT_FILE}")
