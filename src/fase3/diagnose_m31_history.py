
"""
DIAGNOSIS - M3.1 LOCAL PLAYER HISTORY

Investigates:
1. How much relevant local history each shot has.
2. Whether effective_n represents useful nearby history.
3. Whether M3.1 helps when more local history exists.
4. Whether large corrections occur with weak evidence.
5. Which players and shots contribute most to errors.

Uses existing predictions only. No model training.

Input:
    results/m31_spatial_coordinates/m31_predictions.csv

Outputs:
    results/m31_diagnostics/
        m31_diagnostic_report.txt
        m31_local_history_groups.csv
        m31_player_diagnostics.csv
        m31_extreme_corrections.csv
        m31_shot_diagnostics.csv

Run:
    python src/fase3/diagnose_m31_history.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "results"
    / "m31_spatial_coordinates"
    / "m31_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "m31_diagnostics"
)

REPORT_FILE = OUTPUT_DIR / "m31_diagnostic_report.txt"
GROUPS_FILE = OUTPUT_DIR / "m31_local_history_groups.csv"
PLAYERS_FILE = OUTPUT_DIR / "m31_player_diagnostics.csv"
EXTREMES_FILE = OUTPUT_DIR / "m31_extreme_corrections.csv"
SHOTS_FILE = OUTPUT_DIR / "m31_shot_diagnostics.csv"

EXPECTED_SHOTS = 2216
EPS = 1e-12

# Sum of Gaussian weights, expressed as approximately
# equivalent shots at the current location.
LOCAL_WEIGHT_BINS = [
    "0",
    "(0,0.5)",
    "[0.5,2)",
    "[2,5)",
    "5+",
]

# Diagnostic groups, not model parameters.
HISTORY_BINS = [
    "0",
    "1-9",
    "10-29",
    "30-59",
    "60+",
]


# ============================================================
# HELPERS
# ============================================================

def parse_player_id(value):
    if value in ("", "None", "null", None):
        return None

    return int(value)


def local_weight_group(weight):
    if weight <= 1e-12:
        return "0"
    if weight < 0.5:
        return "(0,0.5)"
    if weight < 2:
        return "[0.5,2)"
    if weight < 5:
        return "[2,5)"

    return "5+"


def history_group(count):
    if count == 0:
        return "0"
    if count < 10:
        return "1-9"
    if count < 30:
        return "10-29"
    if count < 60:
        return "30-59"

    return "60+"


def log_loss_vector(y, p):
    p = np.clip(
        p,
        EPS,
        1 - EPS,
    )

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# LOAD AND VALIDATE
# ============================================================

def load_predictions():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    records = []
    event_ids = set()

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "event_id",
            "match_id",
            "player_id",
            "is_goal",
            "historical_shots",
            "local_weight",
            "effective_n",
            "local_goals",
            "local_geometric_xg",
            "normalizer",
            "xg_m1",
            "xg_m2",
            "xg_m31",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for row in reader:
            event_id = int(row["event_id"])

            if event_id in event_ids:
                raise ValueError(
                    f"Duplicate event: {event_id}"
                )

            event_ids.add(event_id)

            record = {
                "event_id": event_id,
                "match_id": int(row["match_id"]),
                "player_id": parse_player_id(
                    row["player_id"]
                ),
                "player_name": row.get(
                    "player_name", ""
                ),
                "date": row.get(
                    "match_date_utc", ""
                ),
                "x_m": (
                    float(row["x_m"])
                    if row.get("x_m") not in ("", None)
                    else None
                ),
                "y_m": (
                    float(row["y_m"])
                    if row.get("y_m") not in ("", None)
                    else None
                ),
                "distance": float(
                    row["distance_to_goal_m"]
                ),
                "angle": float(
                    row["shot_angle_deg"]
                ),
                "goal": int(row["is_goal"]),
                "historical_shots": int(
                    row["historical_shots"]
                ),
                "local_weight": float(
                    row["local_weight"]
                ),
                "effective_n": float(
                    row["effective_n"]
                ),
                "local_goals": float(
                    row["local_goals"]
                ),
                "local_xg": float(
                    row["local_geometric_xg"]
                ),
                "normalizer": float(
                    row["normalizer"]
                ),
                "m1": float(row["xg_m1"]),
                "m2": float(row["xg_m2"]),
                "m31": float(row["xg_m31"]),
            }

            numeric = [
                record["distance"],
                record["angle"],
                record["local_weight"],
                record["effective_n"],
                record["local_goals"],
                record["local_xg"],
                record["normalizer"],
                record["m1"],
                record["m2"],
                record["m31"],
            ]

            if not np.isfinite(numeric).all():
                raise ValueError(
                    f"Non-finite value: {event_id}"
                )

            if record["goal"] not in (0, 1):
                raise ValueError(
                    f"Invalid goal label: {event_id}"
                )

            if any(
                not 0 <= record[name] <= 1
                for name in ("m1", "m2", "m31")
            ):
                raise ValueError(
                    f"Invalid probability: {event_id}"
                )

            if (
                record["historical_shots"] < 0
                or record["local_weight"] < 0
                or record["effective_n"] < 0
                or record["local_goals"] < 0
                or record["local_xg"] < 0
                or record["normalizer"] <= 0
            ):
                raise ValueError(
                    f"Invalid history statistic: {event_id}"
                )

            record["local_group"] = local_weight_group(
                record["local_weight"]
            )

            record["history_group"] = history_group(
                record["historical_shots"]
            )

            record["m31_minus_m1"] = (
                record["m31"] - record["m1"]
            )

            record["m31_minus_m2"] = (
                record["m31"] - record["m2"]
            )

            record["abs_correction"] = abs(
                record["m31_minus_m1"]
            )

            record["brier_diff_m1"] = (
                (record["goal"] - record["m31"]) ** 2
                - (record["goal"] - record["m1"]) ** 2
            )

            record["brier_diff_m2"] = (
                (record["goal"] - record["m31"]) ** 2
                - (record["goal"] - record["m2"]) ** 2
            )

            record["log_loss_diff_m1"] = float(
                log_loss_vector(
                    np.array([record["goal"]]),
                    np.array([record["m31"]]),
                )[0]
                -
                log_loss_vector(
                    np.array([record["goal"]]),
                    np.array([record["m1"]]),
                )[0]
            )

            records.append(record)

    if len(records) != EXPECTED_SHOTS:
        raise ValueError(
            f"Expected {EXPECTED_SHOTS} shots, "
            f"found {len(records)}"
        )

    return records


# ============================================================
# METRICS
# ============================================================

def summarize(records):
    if not records:
        return None

    y = np.asarray([
        r["goal"] for r in records
    ], dtype=float)

    p1 = np.asarray([
        r["m1"] for r in records
    ])

    p2 = np.asarray([
        r["m2"] for r in records
    ])

    p31 = np.asarray([
        r["m31"] for r in records
    ])

    weights = np.asarray([
        r["local_weight"] for r in records
    ])

    effective = np.asarray([
        r["effective_n"] for r in records
    ])

    def brier(p):
        return float(
            np.mean((y - p) ** 2)
        )

    def loss(p):
        return float(
            log_loss_vector(y, p).mean()
        )

    return {
        "shots": len(records),
        "players": len({
            r["player_id"]
            for r in records
        }),
        "goals": int(y.sum()),
        "m1_xg": float(p1.sum()),
        "m2_xg": float(p2.sum()),
        "m31_xg": float(p31.sum()),
        "m1_brier": brier(p1),
        "m2_brier": brier(p2),
        "m31_brier": brier(p31),
        "m31_minus_m1_brier": (
            brier(p31) - brier(p1)
        ),
        "m31_minus_m2_brier": (
            brier(p31) - brier(p2)
        ),
        "m1_log_loss": loss(p1),
        "m2_log_loss": loss(p2),
        "m31_log_loss": loss(p31),
        "m31_minus_m1_log_loss": (
            loss(p31) - loss(p1)
        ),
        "avg_local_weight": float(
            weights.mean()
        ),
        "median_local_weight": float(
            np.median(weights)
        ),
        "avg_effective_n": float(
            effective.mean()
        ),
        "median_effective_n": float(
            np.median(effective)
        ),
        "avg_abs_correction": float(
            np.mean(
                np.abs(p31 - p1)
            )
        ),
    }


# ============================================================
# GROUP DIAGNOSTICS
# ============================================================

def analyze_groups(records, key, order):
    grouped = defaultdict(list)

    for record in records:
        grouped[record[key]].append(record)

    results = []

    for group in order:
        subset = grouped[group]

        if not subset:
            continue

        results.append({
            "group": group,
            **summarize(subset),
            "pct_total_shots": (
                100 * len(subset) / len(records)
            ),
        })

    return results


# ============================================================
# PLAYER DIAGNOSTICS
# ============================================================

def analyze_players(records):
    grouped = defaultdict(list)

    for record in records:
        grouped[
            record["player_id"]
        ].append(record)

    results = []

    for pid, shots in grouped.items():
        summary = summarize(shots)

        names = [
            r["player_name"]
            for r in shots
            if r["player_name"]
        ]

        weight_values = [
            r["local_weight"]
            for r in shots
        ]

        strong_local = sum(
            weight >= 2
            for weight in weight_values
        )

        sparse_local = sum(
            weight < 0.5
            for weight in weight_values
        )

        results.append({
            "player_id": (
                pid if pid is not None else ""
            ),
            "player_name": (
                names[0] if names else ""
            ),
            "historical_shots": max(
                r["historical_shots"]
                for r in shots
            ),
            **summary,
            "shots_with_local_weight_ge_2": strong_local,
            "shots_with_local_weight_lt_0_5": sparse_local,
            "pct_sparse_local": (
                100 * sparse_local / len(shots)
            ),
        })

    results.sort(
        key=lambda r: (
            -r["shots"],
            str(r["player_id"]),
        )
    )

    return results


# ============================================================
# EXTREME CORRECTIONS
# ============================================================

def analyze_extremes(records):
    """
    Rank shots by absolute difference M3.1 - M1.

    This is descriptive diagnosis, not model tuning.
    """

    ordered = sorted(
        records,
        key=lambda r: (
            -r["abs_correction"],
            r["event_id"],
        ),
    )

    output = []

    for record in ordered[:30]:
        output.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": record["player_id"],
            "player_name": record["player_name"],
            "distance_m": record["distance"],
            "angle_deg": record["angle"],
            "historical_shots": record[
                "historical_shots"
            ],
            "local_weight": record["local_weight"],
            "effective_n": record["effective_n"],
            "local_goals": record["local_goals"],
            "local_xg": record["local_xg"],
            "normalizer": record["normalizer"],
            "actual_goal": record["goal"],
            "m1_xg": record["m1"],
            "m31_xg": record["m31"],
            "m31_minus_m1": record["m31_minus_m1"],
            "brier_difference": record[
                "brier_diff_m1"
            ],
        })

    return output


def shot_diagnostic_rows(records):
    return [
        {
            "event_id": r["event_id"],
            "match_id": r["match_id"],
            "player_id": r["player_id"],
            "player_name": r["player_name"],
            "history_group": r["history_group"],
            "local_group": r["local_group"],
            "historical_shots": r["historical_shots"],
            "distance_m": r["distance"],
            "angle_deg": r["angle"],
            "local_weight": r["local_weight"],
            "effective_n": r["effective_n"],
            "local_goals": r["local_goals"],
            "local_geometric_xg": r["local_xg"],
            "normalizer": r["normalizer"],
            "is_goal": r["goal"],
            "m1_xg": r["m1"],
            "m2_xg": r["m2"],
            "m31_xg": r["m31"],
            "m31_minus_m1": r["m31_minus_m1"],
            "brier_difference_m31_m1": r["brier_diff_m1"],
            "brier_difference_m31_m2": r["brier_diff_m2"],
        }
        for r in records
    ]


# ============================================================
# REPORT
# ============================================================

def create_report(
    records,
    local_groups,
    history_groups,
    players,
    extremes,
):
    global_result = summarize(records)

    lines = [
        "===== M3.1 LOCAL HISTORY DIAGNOSIS =====",
        "",
        f"Test shots: {global_result['shots']}",
        f"Players: {global_result['players']}",
        f"Goals: {global_result['goals']}",
        "",
        "===== GLOBAL RESULTS =====",
        "",
        f"M1 Brier: {global_result['m1_brier']:.6f}",
        f"M2 Brier: {global_result['m2_brier']:.6f}",
        f"M3.1 Brier: {global_result['m31_brier']:.6f}",
        "",
        "M3.1 - M1 Brier: "
        f"{global_result['m31_minus_m1_brier']:+.6f}",
        "M3.1 - M2 Brier: "
        f"{global_result['m31_minus_m2_brier']:+.6f}",
        "",
        "===== LOCAL HISTORY AVAILABILITY =====",
        "",
        "Mean local weight: "
        f"{global_result['avg_local_weight']:.4f}",
        "Median local weight: "
        f"{global_result['median_local_weight']:.4f}",
        "Mean effective N: "
        f"{global_result['avg_effective_n']:.4f}",
        "Median effective N: "
        f"{global_result['median_effective_n']:.4f}",
        "",
        "===== RESULTS BY LOCAL WEIGHT =====",
        "",
    ]

    for row in local_groups:
        lines.extend([
            "-" * 52,
            f"LOCAL WEIGHT GROUP: {row['group']}",
            "-" * 52,
            f"Shots: {row['shots']}",
            f"Players: {row['players']}",
            f"Percentage of test: "
            f"{row['pct_total_shots']:.2f}%",
            f"Goals: {row['goals']}",
            f"Mean local weight: "
            f"{row['avg_local_weight']:.4f}",
            f"Median effective N: "
            f"{row['median_effective_n']:.4f}",
            f"Mean absolute correction: "
            f"{row['avg_abs_correction']:.6f}",
            f"M1 Brier: {row['m1_brier']:.6f}",
            f"M3.1 Brier: {row['m31_brier']:.6f}",
            "M3.1 - M1 Brier: "
            f"{row['m31_minus_m1_brier']:+.6f}",
            "M3.1 - M2 Brier: "
            f"{row['m31_minus_m2_brier']:+.6f}",
            "",
        ])

    lines.extend([
        "===== RESULTS BY TOTAL PLAYER HISTORY =====",
        "",
    ])

    for row in history_groups:
        lines.extend([
            f"History {row['group']:>5} | "
            f"Shots {row['shots']:>4} | "
            f"Median local weight "
            f"{row['median_local_weight']:.3f} | "
            f"Median effective N "
            f"{row['median_effective_n']:.2f} | "
            f"Delta Brier "
            f"{row['m31_minus_m1_brier']:+.6f}"
        ])

    lines.extend([
        "",
        "===== TOP 20 PLAYERS BY TEST SHOTS =====",
        "",
        "Player | Train shots | Test shots | "
        "Median local weight | Delta Brier",
    ])

    for row in players[:20]:
        lines.append(
            f"{str(row['player_id']):>7} | "
            f"{row['historical_shots']:>11} | "
            f"{row['shots']:>10} | "
            f"{row['median_local_weight']:>19.3f} | "
            f"{row['m31_minus_m1_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== TOP 10 LARGEST M3.1 CORRECTIONS =====",
        "",
        "Event | Player | Local weight | Effective N | "
        "M1 | M3.1 | Delta | Brier delta",
    ])

    for row in extremes[:10]:
        lines.append(
            f"{row['event_id']} | "
            f"{row['player_id']} | "
            f"{row['local_weight']:.3f} | "
            f"{row['effective_n']:.2f} | "
            f"{row['m1_xg']:.3f} | "
            f"{row['m31_xg']:.3f} | "
            f"{row['m31_minus_m1']:+.3f} | "
            f"{row['brier_difference']:+.4f}"
        )

    lines.extend([
        "",
        "===== INTERPRETATION =====",
        "",
        "Negative Brier difference favors M3.1.",
        "Positive Brier difference favors the baseline.",
        "",
        "Local weight = sum of spatial similarity weights.",
        "It measures the amount of nearby weighted evidence.",
        "",
        "Effective N = sum(weights)^2 / sum(weights^2).",
        "It measures how concentrated the weights are.",
        "",
        "A high effective N with low local weight does",
        "NOT imply many nearby relevant attempts.",
        "",
        "This analysis is exploratory and uses test labels",
        "only to diagnose, not to refit the model.",
    ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Reading M3.1 predictions...")
    records = load_predictions()

    print("Analyzing local history...")
    local_groups = analyze_groups(
        records,
        "local_group",
        LOCAL_WEIGHT_BINS,
    )

    print("Analyzing player history...")
    history_groups = analyze_groups(
        records,
        "history_group",
        HISTORY_BINS,
    )

    print("Analyzing individual players...")
    players = analyze_players(records)

    print("Finding extreme corrections...")
    extremes = analyze_extremes(records)

    # Combine two kinds of groups into a single CSV.
    group_rows = (
        [
            {"analysis_type": "local_weight", **row}
            for row in local_groups
        ]
        +
        [
            {"analysis_type": "total_history", **row}
            for row in history_groups
        ]
    )

    save_csv(GROUPS_FILE, group_rows)
    save_csv(PLAYERS_FILE, players)
    save_csv(EXTREMES_FILE, extremes)
    save_csv(
        SHOTS_FILE,
        shot_diagnostic_rows(records),
    )

    create_report(
        records,
        local_groups,
        history_groups,
        players,
        extremes,
    )

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(GROUPS_FILE)
    print(PLAYERS_FILE)
    print(EXTREMES_FILE)
    print(SHOTS_FILE)


if __name__ == "__main__":
    main()
