
"""
SPATIAL PLAYER COMPARISON - M4

Compare two players shooting from the SAME pitch position.

Uses:
  - Official training shots
  - Compact spatial coordinates created by M4
  - Historical chronological OOF xG created by M4
  - Hyperparameters selected by M4 validation

No retraining or tuning of the personalized model.
Only reconstructs M1 from the official training set.

Outputs:
  results/player_zone_comparison/
      player_zone_report.txt
      player_zone_comparison.csv

Examples:
  python src/fase3/compare_player_zones.py

  python src/fase3/compare_player_zones.py --distance 10 --lateral 3

  python src/fase3/compare_player_zones.py --player-b 12345

  python src/fase3/compare_player_zones.py --player-b "C. Wilson"
"""

import argparse
import csv
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(__file__).resolve().parent / "models"

sys.path.insert(0, str(MODELS_DIR))

from m4_local_logistic_xg import (
    read_shots,
    train_m1,
    predict_m1,
    build_histories,
    predict_m4,
)

TRAIN_FILE = (
    ROOT / "data" / "processed"
    / "modeling" / "premier_league_train.csv"
)

SPATIAL_FILE = (
    ROOT / "data" / "processed"
    / "modeling" / "premier_league_spatial_shots.csv"
)

OOF_FILE = (
    ROOT / "results"
    / "m4_local_logistic"
    / "m4_historical_oof.csv"
)

M4_METRICS_FILE = (
    ROOT / "results"
    / "m4_local_logistic"
    / "m4_metrics.json"
)

OUTPUT = (
    ROOT / "results" / "player_zone_comparison"
)

REPORT_FILE = OUTPUT / "player_zone_report.txt"
CSV_FILE = OUTPUT / "player_zone_comparison.csv"

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

KANE_ID = 8717


# ============================================================
# NAME RESOLUTION
# ============================================================

def normalize_name(value):
    value = unicodedata.normalize(
        "NFKD", str(value)
    )

    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )

    return (
        value.lower()
        .replace(".", "")
        .replace("-", " ")
        .strip()
    )


def find_player(query, names, available_ids):
    """
    Player ID, full name, or partial name.

    Ambiguous names must be resolved explicitly.
    Never silently choose between different players.
    """

    query = str(query).strip()

    if query.isdigit():
        pid = int(query)

        if pid not in available_ids:
            raise ValueError(
                f"Player ID {pid} has no training shots."
            )

        return pid

    normalized = normalize_name(query)

    exact = [
        pid
        for pid, name in names.items()
        if normalize_name(name) == normalized
        and pid in available_ids
    ]

    if len(exact) == 1:
        return exact[0]

    candidates = exact if exact else [
        pid
        for pid, name in names.items()
        if normalized in normalize_name(name)
        and pid in available_ids
    ]

    if len(candidates) == 1:
        return candidates[0]

    details = "\n".join(
        f"  {pid}: {names[pid]}"
        for pid in sorted(candidates)
    )

    if not candidates:
        similar = [
            (pid, name)
            for pid, name in names.items()
            if "wilson" in normalize_name(name)
            and pid in available_ids
        ]

        details = "\n".join(
            f"  {pid}: {name}"
            for pid, name in similar
        )

    raise ValueError(
        f"Could not uniquely resolve '{query}'.\n"
        f"Candidates:\n{details or '(none)'}\n"
        "Use --player-b with the correct player ID."
    )


# ============================================================
# READ COMPACT SPATIAL CACHE
# ============================================================

def load_player_names_and_coordinates(train):
    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing spatial cache: {SPATIAL_FILE}\n"
            "Run the existing M4 script first."
        )

    by_event = {
        r["event_id"]: r for r in train
    }

    names_by_player = {}
    recovered_ids = set()

    with SPATIAL_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "event_id", "x_m", "y_m"
        }

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "Spatial cache missing required columns."
            )

        for row in reader:
            eid = int(row["event_id"])

            if eid not in by_event:
                continue

            if eid in recovered_ids:
                raise ValueError(
                    f"Duplicate spatial event: {eid}"
                )

            recovered_ids.add(eid)

            shot = by_event[eid]
            shot["x_m"] = float(row["x_m"])
            shot["y_m"] = float(row["y_m"])

            name = row.get("player_name", "").strip()

            pid = shot["player_id"]

            if pid is not None and name:
                names_by_player.setdefault(pid, name)

    if recovered_ids != set(by_event):
        missing = set(by_event) - recovered_ids

        raise ValueError(
            f"Missing coordinates for {len(missing)} "
            f"training shots. Examples: {sorted(missing)[:5]}"
        )

    for shot in train:
        if not np.isfinite([
            shot["x_m"], shot["y_m"]
        ]).all():
            raise ValueError(
                f"Invalid coordinates: {shot['event_id']}"
            )

    return names_by_player


# ============================================================
# LOAD CHRONOLOGICAL HISTORICAL XG
# ============================================================

def load_historical_oof(train):
    if not OOF_FILE.exists():
        raise FileNotFoundError(
            f"Missing OOF history: {OOF_FILE}\n"
            "Run M4 first."
        )

    saved = {}

    with OOF_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            eid = int(row["event_id"])

            if eid in saved:
                raise ValueError(
                    f"Duplicate historical event: {eid}"
                )

            value = row["geometric_oof_xg"]

            saved[eid] = (
                float(value) if value.strip() else np.nan
            )

    expected = {r["event_id"] for r in train}

    if set(saved) != expected:
        raise ValueError(
            "Historical OOF file does not match training."
        )

    return np.asarray(
        [saved[r["event_id"]] for r in train],
        dtype=float,
    )


# ============================================================
# LOAD M4 CONFIGURATION
# ============================================================

def load_configuration():
    with M4_METRICS_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        metrics = json.load(file)

    config = metrics["selected_configuration"]

    if config["model"] != "M4":
        raise ValueError(
            "M4 validation selected M1, not M4. "
            "Cannot use M4 spatial parameters."
        )

    return (
        float(config["bandwidth_m"]),
        float(config["lambda"]),
    )


# ============================================================
# DEFINE PHYSICAL SHOT POSITION
# ============================================================

def create_shot_position(distance, lateral):
    """
    distance:
        meters from opponent's goal line.

    lateral:
        meters relative to goal center.
        0 = center
        Positive/negative = opposite sides.

    Wyscout orientation:
        opponent goal at x=105, center y=34.
    """

    x = PITCH_LENGTH - distance
    y = PITCH_WIDTH / 2 + lateral

    if not (
        0 < distance <= PITCH_LENGTH
        and 0 <= y <= PITCH_WIDTH
    ):
        raise ValueError(
            "Requested position is outside the pitch."
        )

    # Goalposts are at x = 105.
    y1 = PITCH_WIDTH / 2 - GOAL_WIDTH / 2
    y2 = PITCH_WIDTH / 2 + GOAL_WIDTH / 2

    v1 = np.array([
        PITCH_LENGTH - x,
        y1 - y,
    ])

    v2 = np.array([
        PITCH_LENGTH - x,
        y2 - y,
    ])

    cross = abs(
        v1[0] * v2[1] - v1[1] * v2[0]
    )

    dot = float(np.dot(v1, v2))

    angle = float(np.degrees(
        np.arctan2(cross, dot)
    ))

    # Actual Euclidean distance to goal center.
    geometric_distance = float(
        np.hypot(
            PITCH_LENGTH - x,
            PITCH_WIDTH / 2 - y,
        )
    )

    return {
        "x_m": float(x),
        "y_m": float(y),
        "distance_to_goal_line_m": float(distance),
        "lateral_offset_m": float(lateral),
        "distance": geometric_distance,
        "angle": angle,
    }


# ============================================================
# HISTORY SUPPORT
# ============================================================

def supporting_evidence(history, x, y, bandwidth):
    if history is None or len(history) == 0:
        return {
            "historical_shots": 0,
            "nearby_3m": 0,
            "nearby_5m": 0,
            "nearby_10m": 0,
        }

    distances = np.hypot(
        history[:, 0] - x,
        history[:, 1] - y,
    )

    return {
        "historical_shots": int(len(history)),
        "nearby_3m": int(np.sum(distances <= 3)),
        "nearby_5m": int(np.sum(distances <= 5)),
        "nearby_10m": int(np.sum(distances <= 10)),
    }


def evidence_label(local_weight):
    """
    Descriptive evidence categories only.

    NOT confidence intervals and NOT guarantees.
    """

    if local_weight < 1:
        return "Muito limitada"

    if local_weight < 5:
        return "Limitada"

    return "Mais abundante"


# ============================================================
# COMPARE PLAYERS
# ============================================================

def compare_at_position(
    player_ids,
    player_names,
    position,
    geometric_model,
    histories,
    bandwidth,
    lam,
):
    # Same shot geometry for both players.
    template = {
        "distance": position["distance"],
        "angle": position["angle"],
        "x_m": position["x_m"],
        "y_m": position["y_m"],
        "goal": 0,  # Valor fictício, usado apenas para compatibilidade
    }

    base = float(
        predict_m1(
            geometric_model,
            [template],
        )[0]
    )

    queries = [
        {
            **template,
            "player_id": pid,
        }
        for pid in player_ids
    ]

    base_xg = np.full(
        len(queries),
        base,
        dtype=float,
    )

    probabilities, details = predict_m4(
        queries,
        base_xg,
        histories,
        bandwidth,
        lam,
    )

    output = []

    for i, pid in enumerate(player_ids):
        d = details[i]

        support = supporting_evidence(
            histories.get(pid),
            position["x_m"],
            position["y_m"],
            bandwidth,
        )

        output.append({
            "player_id": pid,
            "player_name": player_names.get(
                pid, str(pid)
            ),
            "x_m": position["x_m"],
            "y_m": position["y_m"],
            "distance_to_goal_line_m": position[
                "distance_to_goal_line_m"
            ],
            "lateral_offset_m": position[
                "lateral_offset_m"
            ],
            "distance_to_goal_center_m": position[
                "distance"
            ],
            "shot_angle_deg": position["angle"],
            "m1_xg": base,
            "m4_xg": float(probabilities[i]),
            "m4_percentage": float(
                100 * probabilities[i]
            ),
            "correction_percentage_points": float(
                100 * (probabilities[i] - base)
            ),
            "delta_log_odds": float(d["delta"]),
            "local_weight": float(d["local_weight"]),
            "effective_n": float(d["effective_n"]),
            "local_goals": float(d["local_goals"]),
            "local_oof_xg": float(d["local_xg"]),
            "evidence": evidence_label(
                d["local_weight"]
            ),
            **support,
        })

    return output


# ============================================================
# REPORT AND CSV
# ============================================================

def save_csv(rows):
    with CSV_FILE.open(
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


def create_report(rows, bandwidth, lam):
    first, second = rows

    difference = (
        first["m4_percentage"]
        - second["m4_percentage"]
    )

    lines = [
        "===== SPATIAL PLAYER COMPARISON =====",
        "",
        "MODEL: M4 LOCAL LOGISTIC XG",
        f"Spatial bandwidth: {bandwidth:.1f} m",
        f"Regularization lambda: {lam:.2f}",
        "",
        "===== SHOT LOCATION =====",
        "",
        "Distance from goal line: "
        f"{first['distance_to_goal_line_m']:.2f} m",
        "Lateral offset from goal center: "
        f"{first['lateral_offset_m']:+.2f} m",
        "Real distance to goal center: "
        f"{first['distance_to_goal_center_m']:.2f} m",
        "Shooting angle: "
        f"{first['shot_angle_deg']:.2f} degrees",
        "",
        "===== GEOMETRIC REFERENCE =====",
        "",
        f"M1 baseline xG: {first['m1_xg']:.4f}",
        "",
        "===== PLAYER PROBABILITIES =====",
        "",
    ]

    for row in rows:
        lines.extend([
            f"PLAYER: {row['player_name']} "
            f"(ID {row['player_id']})",
            "",
            f"M4 probability: "
            f"{row['m4_percentage']:.2f}%",
            f"Correction vs M1: "
            f"{row['correction_percentage_points']:+.2f} pp",
            f"Log-odds correction: "
            f"{row['delta_log_odds']:+.4f}",
            "",
            "LOCAL HISTORY:",
            f"Historical OOF shots: "
            f"{row['historical_shots']}",
            f"Within 3 m: {row['nearby_3m']}",
            f"Within 5 m: {row['nearby_5m']}",
            f"Within 10 m: {row['nearby_10m']}",
            f"Local weight: "
            f"{row['local_weight']:.3f}",
            f"Effective N: "
            f"{row['effective_n']:.2f}",
            f"Weighted goals: "
            f"{row['local_goals']:.3f}",
            f"Weighted geometric OOF xG: "
            f"{row['local_oof_xg']:.3f}",
            f"Historical evidence: {row['evidence']}",
            "",
            "-" * 48,
            "",
        ])

    leader = (
        first if difference > 0 else second
    )

    if abs(difference) < 1e-8:
        conclusion = (
            "Both players have the same estimated "
            "scoring probability at this location."
        )
    else:
        conclusion = (
            f"{leader['player_name']} has a higher "
            "estimated scoring probability at the "
            "selected location."
        )

    lines.extend([
        "===== DIRECT COMPARISON =====",
        "",
        f"{first['player_name']}: "
        f"{first['m4_percentage']:.2f}%",
        f"{second['player_name']}: "
        f"{second['m4_percentage']:.2f}%",
        "",
        "Difference (first - second): "
        f"{difference:+.2f} percentage points",
        "",
        conclusion,
        "",
        "===== IMPORTANT LIMITATIONS =====",
        "",
        "These are conditional model estimates,",
        "not guarantees of scoring or conceding.",
        "",
        "Historical OOF xG is generated chronologically.",
        "The initial OOF warmup shots are excluded.",
        "",
        "Evidence labels are descriptive, not",
        "statistical confidence intervals.",
        "",
        "The model uses pitch geometry and individual",
        "historical finalization, but does not directly",
        "observe goalkeeper position or defensive pressure.",
        "",
        "Results remain exploratory because the official",
        "test set was used in earlier model development.",
    ])

    report = "\n".join(lines)

    REPORT_FILE.write_text(
        report + "\n",
        encoding="utf-8",
    )

    print()
    print(report)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--player-a",
        default=str(KANE_ID),
        help="First player ID or name. Default: Kane.",
    )

    parser.add_argument(
        "--player-b",
        default="C. Wilson",
        help="Second player ID or name.",
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=7.0,
        help="Meters from opponent goal line.",
    )

    parser.add_argument(
        "--lateral",
        type=float,
        default=3.0,
        help=(
            "Meters from goal center along pitch width. "
            "0 means centered."
        ),
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== PLAYER ZONE COMPARATOR =====")

    # Load official training data only.
    train = read_shots(TRAIN_FILE)

    # Reuse spatial cache; do not read huge event JSON.
    player_names = load_player_names_and_coordinates(
        train
    )

    available_ids = {
        r["player_id"]
        for r in train
        if r["player_id"] is not None
    }

    player_a = find_player(
        args.player_a,
        player_names,
        available_ids,
    )

    player_b = find_player(
        args.player_b,
        player_names,
        available_ids,
    )

    if player_a == player_b:
        raise ValueError(
            "Choose two different players."
        )

    print(
        f"Player A: {player_names.get(player_a, player_a)} "
        f"({player_a})"
    )

    print(
        f"Player B: {player_names.get(player_b, player_b)} "
        f"({player_b})"
    )

    bandwidth, lam = load_configuration()

    # Same M1 architecture and training data as before.
    geometric_model = train_m1(train)

    historical_oof = load_historical_oof(
        train
    )

    histories = build_histories(
        train,
        historical_oof,
    )

    position = create_shot_position(
        args.distance,
        args.lateral,
    )

    rows = compare_at_position(
        [player_a, player_b],
        player_names,
        position,
        geometric_model,
        histories,
        bandwidth,
        lam,
    )

    save_csv(rows)

    create_report(
        rows,
        bandwidth,
        lam,
    )

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(CSV_FILE)


if __name__ == "__main__":
    main()
