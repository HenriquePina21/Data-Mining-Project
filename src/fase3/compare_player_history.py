
"""
M2 - ANALYSIS BY PLAYER HISTORY SIZE

Investigates whether personalized xG (M2) performs
better as the amount of player history increases.

Inputs:
    results/m2_all_players/m2_predictions.csv
    results/m2_all_players/m2_players.csv

Outputs:
    results/player_history_analysis/
        history_analysis_report.txt
        history_group_metrics.csv
        history_player_metrics.csv

Uses the existing official test predictions.
Does not train or modify any model.

Run:
    python src/fase3/compare_player_history.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "results"

INPUT_DIR = RESULTS_DIR / "m2_all_players"
OUTPUT_DIR = RESULTS_DIR / "player_history_analysis"

PREDICTIONS_FILE = INPUT_DIR / "m2_predictions.csv"
PLAYERS_FILE = INPUT_DIR / "m2_players.csv"

REPORT_FILE = OUTPUT_DIR / "history_analysis_report.txt"
GROUPS_FILE = OUTPUT_DIR / "history_group_metrics.csv"
PLAYER_OUTPUT_FILE = OUTPUT_DIR / "history_player_metrics.csv"

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 3000
EPSILON = 1e-12

EXPECTED_TEST_SHOTS = 2216

GROUP_ORDER = [
    "0",
    "1-9",
    "10-29",
    "30-59",
    "60+",
]


# ============================================================
# HELPERS
# ============================================================

def player_key(value):
    """
    Keep a consistent key for missing player IDs.
    """

    if value in (None, "", "None", "null"):
        return None

    return int(value)


def history_group(n):
    if n == 0:
        return "0"
    if n < 10:
        return "1-9"
    if n < 30:
        return "10-29"
    if n < 60:
        return "30-59"

    return "60+"


def binary_log_loss(y, probabilities):
    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    return (
        -y * np.log(probabilities)
        -(1 - y) * np.log1p(-probabilities)
    )


def metric_summary(records):
    y = np.asarray([
        r["is_goal"]
        for r in records
    ], dtype=float)

    m1 = np.asarray([
        r["xg_m1"]
        for r in records
    ], dtype=float)

    m2 = np.asarray([
        r["xg_m2"]
        for r in records
    ], dtype=float)

    if len(y) == 0:
        return None

    brier_m1 = float(np.mean((y - m1) ** 2))
    brier_m2 = float(np.mean((y - m2) ** 2))

    loss_m1 = float(
        np.mean(binary_log_loss(y, m1))
    )

    loss_m2 = float(
        np.mean(binary_log_loss(y, m2))
    )

    return {
        "shots": len(y),
        "goals": int(y.sum()),
        "m1_xg": float(m1.sum()),
        "m2_xg": float(m2.sum()),
        "m1_brier": brier_m1,
        "m2_brier": brier_m2,
        "brier_difference": brier_m2 - brier_m1,
        "m1_log_loss": loss_m1,
        "m2_log_loss": loss_m2,
        "log_loss_difference": loss_m2 - loss_m1,
    }


# ============================================================
# LOAD AND VALIDATE
# ============================================================

def load_predictions():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    records = []
    event_ids = set()

    with PREDICTIONS_FILE.open(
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
            "xg_m1",
            "xg_m2",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing prediction columns: {missing}"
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
                "player_id": player_key(row["player_id"]),
                "is_goal": int(row["is_goal"]),
                "historical_shots": int(
                    row["historical_shots"]
                ),
                "xg_m1": float(row["xg_m1"]),
                "xg_m2": float(row["xg_m2"]),
            }

            if record["is_goal"] not in (0, 1):
                raise ValueError(
                    f"Invalid goal label: {event_id}"
                )

            if record["historical_shots"] < 0:
                raise ValueError(
                    f"Negative history: {event_id}"
                )

            for model in ("xg_m1", "xg_m2"):
                probability = record[model]

                if (
                    not np.isfinite(probability)
                    or not 0 <= probability <= 1
                ):
                    raise ValueError(
                        f"Invalid {model}: {event_id}"
                    )

            record["history_group"] = history_group(
                record["historical_shots"]
            )

            records.append(record)

    if len(records) != EXPECTED_TEST_SHOTS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SHOTS} test shots, "
            f"found {len(records)}"
        )

    return records


def load_player_results():
    if not PLAYERS_FILE.exists():
        raise FileNotFoundError(PLAYERS_FILE)

    players = {}

    with PLAYERS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "player_id",
            "historical_shots",
            "test_shots",
            "test_goals",
            "m1_xg",
            "m2_xg",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing player columns: {missing}"
            )

        for row in reader:
            pid = player_key(row["player_id"])

            if pid in players:
                raise ValueError(
                    f"Duplicate player: {pid}"
                )

            players[pid] = {
                "historical_shots": int(
                    row["historical_shots"]
                ),
                "test_shots": int(row["test_shots"]),
                "test_goals": int(row["test_goals"]),
                "m1_xg": float(row["m1_xg"]),
                "m2_xg": float(row["m2_xg"]),
            }

    return players


def validate_players(records, players):
    groups = defaultdict(list)

    for record in records:
        groups[record["player_id"]].append(record)

    if set(groups) != set(players):
        raise ValueError(
            "Player IDs differ between input files"
        )

    for player_id, shots in groups.items():
        saved = players[player_id]
        calculated = metric_summary(shots)

        if (
            saved["historical_shots"]
            != shots[0]["historical_shots"]
        ):
            raise ValueError(
                f"History mismatch for {player_id}"
            )

        if any(
            r["historical_shots"]
            != saved["historical_shots"]
            for r in shots
        ):
            raise ValueError(
                f"Inconsistent history for {player_id}"
            )

        if (
            saved["test_shots"] != calculated["shots"]
            or saved["test_goals"] != calculated["goals"]
        ):
            raise ValueError(
                f"Shot/goal mismatch for {player_id}"
            )

        for model in ("m1_xg", "m2_xg"):
            if not np.isclose(
                saved[model],
                calculated[model],
                atol=1e-4,
                rtol=0,
            ):
                raise ValueError(
                    f"{model} mismatch for {player_id}"
                )

    return groups


# ============================================================
# BOOTSTRAP BY MATCH
# ============================================================

def bootstrap_by_match(records):
    """
    Paired cluster bootstrap.

    Resamples complete matches within a history group.

    Differences:
        M2 - M1

    Negative values favor M2.
    """

    if not records:
        return None

    by_match = defaultdict(list)

    for record in records:
        by_match[record["match_id"]].append(record)

    match_ids = sorted(by_match)
    matrix = []

    for match_id in match_ids:
        match_records = by_match[match_id]

        y = np.asarray([
            r["is_goal"]
            for r in match_records
        ])

        p1 = np.asarray([
            r["xg_m1"]
            for r in match_records
        ])

        p2 = np.asarray([
            r["xg_m2"]
            for r in match_records
        ])

        brier_difference = (
            (y - p2) ** 2
            - (y - p1) ** 2
        )

        loss_difference = (
            binary_log_loss(y, p2)
            - binary_log_loss(y, p1)
        )

        matrix.append([
            len(y),
            float(brier_difference.sum()),
            float(loss_difference.sum()),
        ])

    matrix = np.asarray(matrix, dtype=float)

    rng = np.random.default_rng(RANDOM_SEED)

    # Reuse the same resampled matches for both metrics.
    samples = rng.integers(
        0,
        len(match_ids),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(match_ids),
        ),
    )

    sampled = matrix[samples].sum(axis=1)

    brier_differences = (
        sampled[:, 1] / sampled[:, 0]
    )

    log_loss_differences = (
        sampled[:, 2] / sampled[:, 0]
    )

    return {
        "matches": len(match_ids),
        "brier_ci_low": float(
            np.percentile(
                brier_differences, 2.5
            )
        ),
        "brier_ci_high": float(
            np.percentile(
                brier_differences, 97.5
            )
        ),
        "log_loss_ci_low": float(
            np.percentile(
                log_loss_differences, 2.5
            )
        ),
        "log_loss_ci_high": float(
            np.percentile(
                log_loss_differences, 97.5
            )
        ),
    }


# ============================================================
# PLAYER-LEVEL ANALYSIS
# ============================================================

def analyze_players(player_shots, player_data):
    results = []

    for player_id, records in player_shots.items():
        summary = metric_summary(records)

        historical_shots = (
            player_data[player_id]["historical_shots"]
        )

        m1_absolute_error = abs(
            summary["goals"] - summary["m1_xg"]
        )

        m2_absolute_error = abs(
            summary["goals"] - summary["m2_xg"]
        )

        results.append({
            "player_id": (
                player_id
                if player_id is not None
                else ""
            ),
            "history_group": history_group(
                historical_shots
            ),
            "historical_shots": historical_shots,
            **summary,
            "m1_absolute_goals_error": m1_absolute_error,
            "m2_absolute_goals_error": m2_absolute_error,
            "absolute_goals_error_difference": (
                m2_absolute_error
                - m1_absolute_error
            ),
            "brier_improved": (
                summary["brier_difference"] < -1e-10
            ),
            "brier_worsened": (
                summary["brier_difference"] > 1e-10
            ),
            "brier_unchanged": (
                abs(summary["brier_difference"]) <= 1e-10
            ),
        })

    results.sort(
        key=lambda r: (
            -r["historical_shots"],
            -r["shots"],
            str(r["player_id"]),
        )
    )

    return results


# ============================================================
# GROUP ANALYSIS
# ============================================================

def analyze_groups(records, player_results):
    grouped_shots = defaultdict(list)
    grouped_players = defaultdict(list)

    for record in records:
        grouped_shots[
            record["history_group"]
        ].append(record)

    for player in player_results:
        grouped_players[
            player["history_group"]
        ].append(player)

    output = []

    for group_name in GROUP_ORDER:
        shots = grouped_shots[group_name]
        players = grouped_players[group_name]

        if not shots:
            continue

        metrics = metric_summary(shots)
        uncertainty = bootstrap_by_match(shots)

        improved = sum(
            p["brier_improved"]
            for p in players
        )

        worsened = sum(
            p["brier_worsened"]
            for p in players
        )

        unchanged = sum(
            p["brier_unchanged"]
            for p in players
        )

        total_players = len(players)

        # Player-level mean:
        # each player has the same weight.
        mean_player_brier_difference = float(
            np.mean([
                p["brier_difference"]
                for p in players
            ])
        )

        mean_player_absolute_error_difference = float(
            np.mean([
                p["absolute_goals_error_difference"]
                for p in players
            ])
        )

        output.append({
            "history_group": group_name,
            "players": total_players,
            "shots": metrics["shots"],
            "matches": uncertainty["matches"],
            "goals": metrics["goals"],
            "m1_xg": metrics["m1_xg"],
            "m2_xg": metrics["m2_xg"],
            "m1_brier": metrics["m1_brier"],
            "m2_brier": metrics["m2_brier"],
            "brier_difference": metrics[
                "brier_difference"
            ],
            "brier_ci_low": uncertainty[
                "brier_ci_low"
            ],
            "brier_ci_high": uncertainty[
                "brier_ci_high"
            ],
            "m1_log_loss": metrics["m1_log_loss"],
            "m2_log_loss": metrics["m2_log_loss"],
            "log_loss_difference": metrics[
                "log_loss_difference"
            ],
            "log_loss_ci_low": uncertainty[
                "log_loss_ci_low"
            ],
            "log_loss_ci_high": uncertainty[
                "log_loss_ci_high"
            ],
            "players_improved": improved,
            "players_worsened": worsened,
            "players_unchanged": unchanged,
            "pct_players_improved": (
                improved / total_players * 100
            ),
            "mean_player_brier_difference": (
                mean_player_brier_difference
            ),
            "mean_player_absolute_error_difference": (
                mean_player_absolute_error_difference
            ),
        })

    return output


# ============================================================
# SAVE FILES
# ============================================================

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
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def create_report(
    records,
    player_results,
    group_results,
):
    global_metrics = metric_summary(records)
    global_ci = bootstrap_by_match(records)

    lines = [
        "===== M2: PLAYER HISTORY ANALYSIS =====",
        "",
        f"Test shots: {len(records)}",
        f"Players: {len(player_results)}",
        f"Actual goals: {global_metrics['goals']}",
        "",
        "===== GLOBAL COMPARISON =====",
        "",
        f"M1 Brier: "
        f"{global_metrics['m1_brier']:.6f}",
        f"M2 Brier: "
        f"{global_metrics['m2_brier']:.6f}",
        f"Difference: "
        f"{global_metrics['brier_difference']:+.6f}",
        "",
        f"M1 Log Loss: "
        f"{global_metrics['m1_log_loss']:.6f}",
        f"M2 Log Loss: "
        f"{global_metrics['m2_log_loss']:.6f}",
        f"Difference: "
        f"{global_metrics['log_loss_difference']:+.6f}",
        "",
        "Brier 95% CI (M2-M1): "
        f"[{global_ci['brier_ci_low']:+.6f}, "
        f"{global_ci['brier_ci_high']:+.6f}]",
        "",
        "===== PERFORMANCE BY HISTORY SIZE =====",
        "",
    ]

    for group in group_results:
        lines.extend([
            "-" * 55,
            f"HISTORY GROUP: {group['history_group']}",
            "-" * 55,
            "",
            f"Players: {group['players']}",
            f"Test shots: {group['shots']}",
            f"Matches: {group['matches']}",
            f"Actual goals: {group['goals']}",
            "",
            f"M1 xG: {group['m1_xg']:.4f}",
            f"M2 xG: {group['m2_xg']:.4f}",
            "",
            f"M1 Brier: {group['m1_brier']:.6f}",
            f"M2 Brier: {group['m2_brier']:.6f}",
            "Brier difference M2-M1: "
            f"{group['brier_difference']:+.6f}",
            "Brier 95% CI: "
            f"[{group['brier_ci_low']:+.6f}, "
            f"{group['brier_ci_high']:+.6f}]",
            "",
            f"M1 Log Loss: "
            f"{group['m1_log_loss']:.6f}",
            f"M2 Log Loss: "
            f"{group['m2_log_loss']:.6f}",
            "Log Loss difference M2-M1: "
            f"{group['log_loss_difference']:+.6f}",
            "Log Loss 95% CI: "
            f"[{group['log_loss_ci_low']:+.6f}, "
            f"{group['log_loss_ci_high']:+.6f}]",
            "",
            "Players improved (Brier): "
            f"{group['players_improved']}",
            "Players worsened (Brier): "
            f"{group['players_worsened']}",
            "Players unchanged (Brier): "
            f"{group['players_unchanged']}",
            "Percentage improved: "
            f"{group['pct_players_improved']:.2f}%",
            "",
            "Mean Brier difference per player: "
            f"{group['mean_player_brier_difference']:+.6f}",
            "Mean absolute goals-error difference "
            "per player: "
            f"{group['mean_player_absolute_error_difference']:+.4f}",
            "",
        ])

    lines.extend([
        "===== INTERPRETATION GUIDE =====",
        "",
        "Negative Brier/Log Loss difference:",
        "    M2 performs better.",
        "",
        "Positive Brier/Log Loss difference:",
        "    M1 performs better.",
        "",
        "Negative absolute goals-error difference:",
        "    M2 is closer to actual goal totals per player.",
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. Group metrics weight each TEST shot equally.",
        "2. Player means weight each player equally.",
        "3. Players can have very different test shot counts.",
        "4. Confidence intervals resample complete matches.",
        "5. History group boundaries are descriptive.",
        "6. Group differences do not prove causation.",
        "7. Sparse groups may have very wide uncertainty.",
        "8. Test outcomes were not used to fit M2.",
        "9. Regularization was selected on TRAIN validation.",
        "10. Do not select a new lambda using this analysis.",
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

    print("Reading M2 test predictions...")

    records = load_predictions()

    print("Reading player results...")

    players = load_player_results()

    player_shots = validate_players(
        records,
        players,
    )

    print("Analyzing players...")

    player_results = analyze_players(
        player_shots,
        players,
    )

    print("Analyzing history groups...")

    group_results = analyze_groups(
        records,
        player_results,
    )

    save_csv(
        GROUPS_FILE,
        group_results,
    )

    save_csv(
        PLAYER_OUTPUT_FILE,
        player_results,
    )

    create_report(
        records,
        player_results,
        group_results,
    )

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(GROUPS_FILE)
    print(PLAYER_OUTPUT_FILE)


if __name__ == "__main__":
    main()
