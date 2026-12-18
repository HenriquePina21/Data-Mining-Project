
"""
M3 - SPATIAL PLAYER XG NORMALIZED BY GEOMETRIC XG

Hypothesis:
A player's finishing history in geometrically similar
situations can improve the prediction of future shots.

M1: distance + angle
M2: global historical correction per player
M3: LOCAL historical correction per player

M3:
    - Gaussian similarity in distance and angle
    - Weighted historical goals
    - Weighted historical M1 xG
    - Shrinkage of local goals / xG ratio
    - Odds adjustment of current M1 probability

Hyperparameters are selected on an internal
chronological validation of the official train set.

The final model evaluates ALL 2216 test shots,
including players without historical shots.

Outputs are separated by player.

Run:
    python src/fase3/models/m3_spatial_player_xg.py
"""

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed" / "modeling"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR = RESULTS_DIR / "m3_spatial_player"

TRAIN_FILE = DATA_DIR / "premier_league_train.csv"
TEST_FILE = DATA_DIR / "premier_league_test.csv"

M1_FILE = RESULTS_DIR / "m1_predictions.csv"

M2_FILE = (
    RESULTS_DIR
    / "m2_all_players"
    / "m2_predictions.csv"
)

REPORT_FILE = OUTPUT_DIR / "m3_report.txt"
METRICS_FILE = OUTPUT_DIR / "m3_metrics.json"
PLAYERS_FILE = OUTPUT_DIR / "m3_players.csv"
SHOTS_FILE = OUTPUT_DIR / "m3_predictions.csv"
VALIDATION_FILE = OUTPUT_DIR / "m3_validation.csv"

# Internal split uses 75% of the official train shots.
INTERNAL_TRAIN_RATIO = 0.75

# Distances in meters; angles in degrees.
DISTANCE_BANDWIDTHS = [5.0, 10.0, 20.0]
ANGLE_BANDWIDTHS = [10.0, 20.0, 40.0]

# Shrinkage toward geometric xG.
ALPHAS = [1.0, 3.0, 10.0]

EPS = 1e-12
RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 2000


# ============================================================
# LOADING
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def player_id(value):
    if value in ("", "None", "null", None):
        return None

    return int(value)


def read_shots(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "event_id", "match_id", "player_id",
            "match_date_utc", "is_goal",
            "distance_to_goal_m", "shot_angle_deg",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{path.name}: missing {missing}"
            )

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "player_id": player_id(row["player_id"]),
                "date": parse_date(row["match_date_utc"]),
                "distance": float(
                    row["distance_to_goal_m"]
                ),
                "angle": float(
                    row["shot_angle_deg"]
                ),
                "goal": int(row["is_goal"]),
            })

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    event_ids = [r["event_id"] for r in records]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Duplicate event IDs")

    for r in records:
        if r["goal"] not in (0, 1):
            raise ValueError("Invalid goal label")

        if not np.isfinite([
            r["distance"], r["angle"]
        ]).all():
            raise ValueError("Invalid geometry")

    return sorted(
        records,
        key=lambda r: (
            r["date"],
            r["match_id"],
            r["event_id"],
        ),
    )


def read_prediction_file(path, probability_columns):
    if not path.exists():
        raise FileNotFoundError(path)

    output = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        probability_col = next(
            (
                c for c in probability_columns
                if c in columns
            ),
            None,
        )

        if probability_col is None:
            raise ValueError(
                f"No prediction column: {path}"
            )

        for row in reader:
            eid = int(row["event_id"])

            if eid in output:
                raise ValueError(
                    f"Duplicate prediction event: {eid}"
                )

            output[eid] = {
                "match_id": int(row["match_id"]),
                "goal": int(row["is_goal"]),
                "probability": float(
                    row[probability_col]
                ),
            }

    return output


def aligned_probabilities(records, predictions):
    reference_ids = {r["event_id"] for r in records}

    if set(predictions) != reference_ids:
        raise ValueError(
            "Predictions and test events do not match"
        )

    values = []

    for r in records:
        saved = predictions[r["event_id"]]

        if (
            saved["match_id"] != r["match_id"]
            or saved["goal"] != r["goal"]
        ):
            raise ValueError(
                f"Prediction mismatch: {r['event_id']}"
            )

        p = saved["probability"]

        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid probability")

        values.append(p)

    return np.asarray(values, dtype=float)


# ============================================================
# GEOMETRIC BASELINE
# ============================================================

def features(records):
    X = np.asarray([
        [r["distance"], r["angle"]]
        for r in records
    ], dtype=float)

    y = np.asarray([
        r["goal"]
        for r in records
    ], dtype=int)

    return X, y


def train_m1(records):
    X, y = features(records)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
    )

    model.fit(X, y)

    return model


def predict_m1(model, records):
    X, _ = features(records)
    return model.predict_proba(X)[:, 1]


# ============================================================
# INTERNAL CHRONOLOGICAL SPLIT
# ============================================================

def internal_split(records):
    match_dates = {}
    match_counts = defaultdict(int)

    for r in records:
        mid = r["match_id"]

        if (
            mid in match_dates
            and match_dates[mid] != r["date"]
        ):
            raise ValueError("Inconsistent match dates")

        match_dates[mid] = r["date"]
        match_counts[mid] += 1

    ordered_matches = sorted(
        match_dates,
        key=lambda mid: (
            match_dates[mid], mid
        ),
    )

    cumulative = 0
    candidates = []
    target = len(records) * INTERNAL_TRAIN_RATIO

    for i, mid in enumerate(ordered_matches[:-1]):
        cumulative += match_counts[mid]

        next_mid = ordered_matches[i + 1]

        if match_dates[mid] < match_dates[next_mid]:
            candidates.append((
                abs(cumulative - target),
                i + 1,
            ))

    if not candidates:
        raise ValueError("No temporal split possible")

    boundary_index = min(candidates)[1]

    train_matches = set(
        ordered_matches[:boundary_index]
    )

    internal_train = [
        r for r in records
        if r["match_id"] in train_matches
    ]

    internal_val = [
        r for r in records
        if r["match_id"] not in train_matches
    ]

    if (
        max(r["date"] for r in internal_train)
        >= min(r["date"] for r in internal_val)
    ):
        raise ValueError("Temporal overlap")

    return internal_train, internal_val


# ============================================================
# SPATIAL PLAYER HISTORY
# ============================================================

def build_history(records, xg):
    """
    Group historical attempts by player.

    Each record contains:
        distance, angle, actual goal, geometric xG.
    """

    grouped = defaultdict(list)

    for r, p in zip(records, xg):
        pid = r["player_id"]

        if pid is None:
            continue

        grouped[pid].append([
            r["distance"],
            r["angle"],
            r["goal"],
            float(p),
        ])

    return {
        pid: np.asarray(values, dtype=float)
        for pid, values in grouped.items()
    }


def calculate_local_statistics(
    records,
    histories,
    distance_bandwidth,
    angle_bandwidth,
):
    """
    For each new shot, calculate:

        local weighted goals
        local weighted expected goals
        local total similarity weight
        historical shot count

    Uses only history from the same player.
    """

    n = len(records)

    local_goals = np.zeros(n, dtype=float)
    local_xg = np.zeros(n, dtype=float)
    local_weight = np.zeros(n, dtype=float)
    history_count = np.zeros(n, dtype=int)

    for index, shot in enumerate(records):
        pid = shot["player_id"]

        history = histories.get(pid)

        if history is None:
            continue

        distance_diff = (
            history[:, 0] - shot["distance"]
        ) / distance_bandwidth

        angle_diff = (
            history[:, 1] - shot["angle"]
        ) / angle_bandwidth

        squared_distance = (
            distance_diff ** 2
            + angle_diff ** 2
        )

        weights = np.exp(
            -0.5 * squared_distance
        )

        local_goals[index] = float(
            np.dot(weights, history[:, 2])
        )

        local_xg[index] = float(
            np.dot(weights, history[:, 3])
        )

        local_weight[index] = float(
            weights.sum()
        )

        history_count[index] = len(history)

    return {
        "local_goals": local_goals,
        "local_xg": local_xg,
        "local_weight": local_weight,
        "history_count": history_count,
    }


def spatial_predictions(base_xg, local, alpha):
    """
    Regularized observed/expected ratio:

        R = (local_goals + alpha)
            / (local_xg + alpha)

    Apply ratio to odds of current geometric xG.
    """

    ratio = (
        local["local_goals"] + alpha
    ) / (
        local["local_xg"] + alpha
    )

    p = np.clip(
        np.asarray(base_xg, dtype=float),
        EPS,
        1 - EPS,
    )

    adjusted = (
        ratio * p
        / (1 - p + ratio * p)
    )

    return np.clip(
        adjusted,
        EPS,
        1 - EPS,
    ), ratio


# ============================================================
# METRICS
# ============================================================

def loss_per_shot(y, p):
    p = np.clip(p, EPS, 1 - EPS)

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    result = {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "brier": float(np.mean((y - p) ** 2)),
        "log_loss": float(
            loss_per_shot(y, p).mean()
        ),
    }

    result["auc"] = (
        float(roc_auc_score(y, p))
        if len(np.unique(y)) == 2
        else None
    )

    return result


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def tune_parameters(train):
    internal_train, validation = internal_split(
        train
    )

    print(
        f"Internal training: {len(internal_train)} shots"
    )
    print(
        f"Internal validation: {len(validation)} shots"
    )

    baseline = train_m1(internal_train)

    historical_xg = predict_m1(
        baseline,
        internal_train,
    )

    validation_xg = predict_m1(
        baseline,
        validation,
    )

    histories = build_history(
        internal_train,
        historical_xg,
    )

    _, y_val = features(validation)

    baseline_metrics = metrics(
        y_val,
        validation_xg,
    )

    results = [{
        "distance_bandwidth": None,
        "angle_bandwidth": None,
        "alpha": None,
        "brier": baseline_metrics["brier"],
        "log_loss": baseline_metrics["log_loss"],
        "xg": baseline_metrics["xg"],
        "goals": baseline_metrics["goals"],
        "model": "M1",
    }]

    for hd in DISTANCE_BANDWIDTHS:
        for ha in ANGLE_BANDWIDTHS:
            local = calculate_local_statistics(
                validation,
                histories,
                hd,
                ha,
            )

            for alpha in ALPHAS:
                predictions, _ = spatial_predictions(
                    validation_xg,
                    local,
                    alpha,
                )

                result = metrics(
                    y_val,
                    predictions,
                )

                results.append({
                    "distance_bandwidth": hd,
                    "angle_bandwidth": ha,
                    "alpha": alpha,
                    "brier": result["brier"],
                    "log_loss": result["log_loss"],
                    "xg": result["xg"],
                    "goals": result["goals"],
                    "model": "M3",
                })

    # The unmodified M1 is also a candidate.
    # This prevents forcing personalization when
    # it does not help in validation.
    best = min(
        results,
        key=lambda row: (
            round(row["brier"], 12),
            row["model"] != "M1",
            row["log_loss"],
        ),
    )

    return {
        "internal_train_shots": len(internal_train),
        "validation_shots": len(validation),
        "last_training_date": max(
            r["date"] for r in internal_train
        ).isoformat(),
        "first_validation_date": min(
            r["date"] for r in validation
        ).isoformat(),
        "best": best,
        "results": results,
    }


# ============================================================
# PAIRED BOOTSTRAP BY MATCH
# ============================================================

def bootstrap_comparison(records, y, p_base, p_new):
    """
    M3 - reference model.

    Negative Brier / Log Loss difference is better.
    Resample entire matches, not individual shots.
    """

    groups = defaultdict(list)

    for index, record in enumerate(records):
        groups[record["match_id"]].append(index)

    brier_diff = (
        (y - p_new) ** 2
        - (y - p_base) ** 2
    )

    loss_diff = (
        loss_per_shot(y, p_new)
        - loss_per_shot(y, p_base)
    )

    match_rows = []

    for match_id in sorted(groups):
        indices = groups[match_id]

        match_rows.append([
            len(indices),
            float(brier_diff[indices].sum()),
            float(loss_diff[indices].sum()),
        ])

    matrix = np.asarray(match_rows, dtype=float)

    rng = np.random.default_rng(RANDOM_SEED)

    samples = rng.integers(
        0,
        len(matrix),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(matrix),
        ),
    )

    sampled = matrix[samples].sum(axis=1)

    delta_brier = (
        sampled[:, 1] / sampled[:, 0]
    )

    delta_loss = (
        sampled[:, 2] / sampled[:, 0]
    )

    return {
        "brier_difference": float(
            brier_diff.mean()
        ),
        "brier_ci95": [
            float(np.percentile(delta_brier, 2.5)),
            float(np.percentile(delta_brier, 97.5)),
        ],
        "log_loss_difference": float(
            loss_diff.mean()
        ),
        "log_loss_ci95": [
            float(np.percentile(delta_loss, 2.5)),
            float(np.percentile(delta_loss, 97.5)),
        ],
    }


# ============================================================
# PER-PLAYER ANALYSIS
# ============================================================

def analyze_players(
    test,
    y,
    p1,
    p2,
    p3,
    local,
    histories,
):
    groups = defaultdict(list)

    for i, record in enumerate(test):
        groups[record["player_id"]].append(i)

    output = []

    for pid, indices in groups.items():
        yy = y[indices]

        m1 = metrics(yy, p1[indices])
        m2 = metrics(yy, p2[indices])
        m3 = metrics(yy, p3[indices])

        history = histories.get(pid)

        history_shots = (
            len(history)
            if history is not None
            else 0
        )

        history_goals = (
            int(history[:, 2].sum())
            if history is not None
            else 0
        )

        history_xg = (
            float(history[:, 3].sum())
            if history is not None
            else 0.0
        )

        output.append({
            "player_id": (
                pid if pid is not None else ""
            ),
            "historical_shots": history_shots,
            "historical_goals": history_goals,
            "historical_xg": history_xg,
            "test_shots": len(indices),
            "test_goals": int(yy.sum()),
            "m1_xg": m1["xg"],
            "m2_xg": m2["xg"],
            "m3_xg": m3["xg"],
            "m1_goals_minus_xg": (
                m1["goals"] - m1["xg"]
            ),
            "m2_goals_minus_xg": (
                m2["goals"] - m2["xg"]
            ),
            "m3_goals_minus_xg": (
                m3["goals"] - m3["xg"]
            ),
            "m1_brier": m1["brier"],
            "m2_brier": m2["brier"],
            "m3_brier": m3["brier"],
            "m3_minus_m1_brier": (
                m3["brier"] - m1["brier"]
            ),
            "m3_minus_m2_brier": (
                m3["brier"] - m2["brier"]
            ),
            "m1_log_loss": m1["log_loss"],
            "m2_log_loss": m2["log_loss"],
            "m3_log_loss": m3["log_loss"],
            "m3_minus_m1_log_loss": (
                m3["log_loss"] - m1["log_loss"]
            ),
            "m3_minus_m2_log_loss": (
                m3["log_loss"] - m2["log_loss"]
            ),
            "avg_local_weight": float(
                local["local_weight"][indices].mean()
            ),
        })

    output.sort(
        key=lambda row: (
            -row["test_shots"],
            str(row["player_id"]),
        )
    )

    return output


# ============================================================
# FILE WRITERS
# ============================================================

def save_csv(path, records):
    if not records:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


def save_predictions(
    test, p1, p2, p3,
    local, ratios,
):
    rows = []

    for i, shot in enumerate(test):
        rows.append({
            "event_id": shot["event_id"],
            "match_id": shot["match_id"],
            "player_id": (
                shot["player_id"]
                if shot["player_id"] is not None
                else ""
            ),
            "match_date_utc": shot[
                "date"
            ].isoformat(),
            "distance_to_goal_m": shot["distance"],
            "shot_angle_deg": shot["angle"],
            "is_goal": shot["goal"],
            "historical_shots": int(
                local["history_count"][i]
            ),
            "local_weight": float(
                local["local_weight"][i]
            ),
            "local_goals": float(
                local["local_goals"][i]
            ),
            "local_geometric_xg": float(
                local["local_xg"][i]
            ),
            "local_normalizer": float(ratios[i]),
            "xg_m1": float(p1[i]),
            "xg_m2": float(p2[i]),
            "xg_m3": float(p3[i]),
        })

    save_csv(SHOTS_FILE, rows)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M3 SPATIAL PLAYER XG =====")

    train = read_shots(TRAIN_FILE)
    test = read_shots(TEST_FILE)

    if (
        {r["event_id"] for r in train}
        & {r["event_id"] for r in test}
    ):
        raise ValueError("Train/test event leakage")

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError("Train/test match leakage")

    if (
        max(r["date"] for r in train)
        >= min(r["date"] for r in test)
    ):
        raise ValueError("Train/test temporal overlap")

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nTuning M3 on internal validation...")

    tuning = tune_parameters(train)
    best = tuning["best"]

    save_csv(
        VALIDATION_FILE,
        tuning["results"],
    )

    print(f"Selected model: {best['model']}")

    if best["model"] == "M3":
        print(
            f"Distance bandwidth: "
            f"{best['distance_bandwidth']} m"
        )

        print(
            f"Angle bandwidth: "
            f"{best['angle_bandwidth']} degrees"
        )

        print(f"Alpha: {best['alpha']}")

    # --------------------------------------------------------
    # OFFICIAL BASELINES
    # --------------------------------------------------------

    print("\nReading official M1 and M2 predictions...")

    m1_saved = read_prediction_file(
        M1_FILE,
        (
            "predicted_xg",
            "xg_m1",
            "probability",
            "predicted_probability",
        ),
    )

    m2_saved = read_prediction_file(
        M2_FILE,
        ("xg_m2",),
    )

    p1 = aligned_probabilities(
        test,
        m1_saved,
    )

    p2 = aligned_probabilities(
        test,
        m2_saved,
    )

    # --------------------------------------------------------
    # REFIT GEOMETRIC MODEL
    # --------------------------------------------------------

    print("\nReconstructing M1 training probabilities...")

    baseline = train_m1(train)

    historical_xg = predict_m1(
        baseline,
        train,
    )

    reconstructed_m1 = predict_m1(
        baseline,
        test,
    )

    max_error = float(
        np.max(np.abs(reconstructed_m1 - p1))
    )

    if max_error > 1e-5:
        raise ValueError(
            "Geometric M1 does not match official M1. "
            f"Maximum difference: {max_error}"
        )

    histories = build_history(
        train,
        historical_xg,
    )

    # --------------------------------------------------------
    # M3 PREDICTIONS
    # --------------------------------------------------------

    print("\nPredicting all official test shots...")

    if best["model"] == "M1":
        # Internal validation found no useful improvement.
        # Keep geometric M1 without personalization.
        p3 = p1.copy()

        local = {
            "local_goals": np.zeros(len(test)),
            "local_xg": np.zeros(len(test)),
            "local_weight": np.zeros(len(test)),
            "history_count": np.asarray([
                len(histories.get(r["player_id"], []))
                for r in test
            ]),
        }

        ratios = np.ones(len(test))

    else:
        local = calculate_local_statistics(
            test,
            histories,
            best["distance_bandwidth"],
            best["angle_bandwidth"],
        )

        p3, ratios = spatial_predictions(
            p1,
            local,
            best["alpha"],
        )

    _, y = features(test)

    # --------------------------------------------------------
    # GLOBAL METRICS
    # --------------------------------------------------------

    m1_metrics = metrics(y, p1)
    m2_metrics = metrics(y, p2)
    m3_metrics = metrics(y, p3)

    vs_m1 = bootstrap_comparison(
        test, y, p1, p3
    )

    vs_m2 = bootstrap_comparison(
        test, y, p2, p3
    )

    # --------------------------------------------------------
    # PLAYER RESULTS
    # --------------------------------------------------------

    players = analyze_players(
        test,
        y,
        p1,
        p2,
        p3,
        local,
        histories,
    )

    save_csv(PLAYERS_FILE, players)

    save_predictions(
        test, p1, p2, p3,
        local, ratios,
    )

    improved_m1 = sum(
        p["m3_minus_m1_brier"] < -1e-10
        for p in players
    )

    worsened_m1 = sum(
        p["m3_minus_m1_brier"] > 1e-10
        for p in players
    )

    improved_m2 = sum(
        p["m3_minus_m2_brier"] < -1e-10
        for p in players
    )

    worsened_m2 = sum(
        p["m3_minus_m2_brier"] > 1e-10
        for p in players
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    output_metrics = {
        "model": "M3 Spatial Player xG",
        "training_shots": len(train),
        "test_shots": len(test),
        "players": len(players),
        "selected_configuration": best,
        "internal_validation": {
            "train_shots": tuning[
                "internal_train_shots"
            ],
            "validation_shots": tuning[
                "validation_shots"
            ],
            "last_training_date": tuning[
                "last_training_date"
            ],
            "first_validation_date": tuning[
                "first_validation_date"
            ],
        },
        "M1": m1_metrics,
        "M2": m2_metrics,
        "M3": m3_metrics,
        "M3_vs_M1": vs_m1,
        "M3_vs_M2": vs_m2,
        "players_improved_vs_M1": improved_m1,
        "players_worsened_vs_M1": worsened_m1,
        "players_improved_vs_M2": improved_m2,
        "players_worsened_vs_M2": worsened_m2,
    }

    METRICS_FILE.write_text(
        json.dumps(
            output_metrics,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    lines = [
        "===== M3 SPATIAL PLAYER XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Players evaluated: {len(players)}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal training shots: "
        f"{tuning['internal_train_shots']}",
        f"Internal validation shots: "
        f"{tuning['validation_shots']}",
        f"Selected model: {best['model']}",
        f"Distance bandwidth: "
        f"{best['distance_bandwidth']}",
        f"Angle bandwidth: "
        f"{best['angle_bandwidth']}",
        f"Alpha: {best['alpha']}",
        f"Validation Brier: {best['brier']:.6f}",
        f"Validation Log Loss: {best['log_loss']:.6f}",
        "",
        "===== GLOBAL TEST PERFORMANCE =====",
        "",
        "Model | Brier | Log Loss | AUC | xG",
    ]

    for name, result in [
        ("M1", m1_metrics),
        ("M2", m2_metrics),
        ("M3", m3_metrics),
    ]:
        lines.append(
            f"{name} | "
            f"{result['brier']:.6f} | "
            f"{result['log_loss']:.6f} | "
            f"{result['auc']:.6f} | "
            f"{result['xg']:.3f}"
        )

    lines.extend([
        "",
        f"Actual goals: {m3_metrics['goals']}",
        "",
        "===== M3 VS M1 =====",
        "",
        f"Brier difference: "
        f"{vs_m1['brier_difference']:+.8f}",
        f"Brier CI 95%: {vs_m1['brier_ci95']}",
        f"Log Loss difference: "
        f"{vs_m1['log_loss_difference']:+.8f}",
        f"Log Loss CI 95%: "
        f"{vs_m1['log_loss_ci95']}",
        "",
        "===== M3 VS M2 =====",
        "",
        f"Brier difference: "
        f"{vs_m2['brier_difference']:+.8f}",
        f"Brier CI 95%: {vs_m2['brier_ci95']}",
        f"Log Loss difference: "
        f"{vs_m2['log_loss_difference']:+.8f}",
        f"Log Loss CI 95%: "
        f"{vs_m2['log_loss_ci95']}",
        "",
        "===== PLAYER SUMMARY =====",
        "",
        f"Players improved vs M1: {improved_m1}",
        f"Players worsened vs M1: {worsened_m1}",
        f"Players improved vs M2: {improved_m2}",
        f"Players worsened vs M2: {worsened_m2}",
        "",
        "TOP 20 PLAYERS BY TEST SHOTS",
        "",
        "Player | History | Shots | Goals | "
        "M1 xG | M2 xG | M3 xG | M3-M1 Brier",
    ])

    for row in players[:20]:
        lines.append(
            f"{str(row['player_id']):>7} | "
            f"{row['historical_shots']:>7} | "
            f"{row['test_shots']:>5} | "
            f"{row['test_goals']:>5} | "
            f"{row['m1_xg']:>5.2f} | "
            f"{row['m2_xg']:>5.2f} | "
            f"{row['m3_xg']:>5.2f} | "
            f"{row['m3_minus_m1_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. All official TEST shots are evaluated.",
        "2. Each player has a spatially varying correction.",
        "3. No fixed pitch zones are used.",
        "4. Historical attempts are weighted by similarity.",
        "5. Local actual goals are normalized by local M1 xG.",
        "6. Alpha shrinks the correction toward M1.",
        "7. Players without history receive M1 predictions.",
        "8. Test outcomes never update player histories.",
        "9. Parameters are tuned on internal TRAIN validation.",
        "10. Training historical xG remains in-sample.",
        "11. Goal/xG is applied as an odds multiplier;",
        "    this is a modeling hypothesis, not an identity.",
        "12. Bootstrap confidence intervals resample matches.",
        "13. Do not select parameters using official TEST.",
    ])

    REPORT_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))

    print("\n===== OUTPUT FILES =====")
    print(REPORT_FILE)
    print(METRICS_FILE)
    print(PLAYERS_FILE)
    print(SHOTS_FILE)
    print(VALIDATION_FILE)


if __name__ == "__main__":
    main()
