
"""
M3.1 - PLAYER SPATIAL XG USING REAL PITCH COORDINATES

Goal:
Estimate a player's scoring probability using their
historical attempts from nearby physical locations,
normalized by geometric expected goals (M1).

Spatial similarity:
    Gaussian kernel in pitch coordinates (meters).

Historical normalization:
    R = (weighted_goals + alpha)
        / (weighted_geometric_xg + alpha)

Prediction:
    odds_M31 = R * odds_M1

Hyperparameters:
    bandwidth = 2, 3, 5 meters
    alpha = 1, 3, 5, 10

Validation:
    Temporal split inside official TRAIN.

Official test:
    Same 2216 shots, separated by player.
    No test labels used to fit or tune M3.1.

Notes:
    - Uses first Wyscout event position.
    - Does not divide the field into fixed zones.
    - Historical geometric xG is in-sample.
    - Test history is frozen at the training cutoff.
    - Original M3 remains unchanged.

Run:
    python src/fase3/models/m31_spatial_coordinates_xg.py
"""

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import ijson
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

TRAIN_FILE = (
    DATA_DIR / "modeling" / "premier_league_train.csv"
)

TEST_FILE = (
    DATA_DIR / "modeling" / "premier_league_test.csv"
)

EVENTS_FILE = (
    DATA_DIR
    / "cleaned"
    / "events_England_cleaned.json"
)

M1_FILE = RESULTS_DIR / "m1_predictions.csv"

M2_FILE = (
    RESULTS_DIR
    / "m2_all_players"
    / "m2_predictions.csv"
)

OUTPUT_DIR = RESULTS_DIR / "m31_spatial_coordinates"

REPORT_FILE = OUTPUT_DIR / "m31_report.txt"
METRICS_FILE = OUTPUT_DIR / "m31_metrics.json"
PLAYERS_FILE = OUTPUT_DIR / "m31_players.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "m31_predictions.csv"
VALIDATION_FILE = OUTPUT_DIR / "m31_validation.csv"

# Wyscout normalized coordinates -> real meters.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

BANDWIDTHS = [2.0, 3.0, 5.0]
ALPHAS = [1.0, 3.0, 5.0, 10.0]

INTERNAL_TRAIN_RATIO = 0.75
EPS = 1e-12
RANDOM_SEED = 42

EXPECTED_TEST_SHOTS = 2216


# ============================================================
# DATA LOADING
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def parse_player_id(value):
    if value in ("", "None", "null", None):
        return None

    return int(value)


def read_dataset(path):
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
            "event_id",
            "match_id",
            "match_date_utc",
            "player_id",
            "is_goal",
            "distance_to_goal_m",
            "shot_angle_deg",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns in {path.name}: {missing}"
            )

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "date": parse_date(row["match_date_utc"]),
                "player_id": parse_player_id(row["player_id"]),
                "goal": int(row["is_goal"]),
                "distance": float(
                    row["distance_to_goal_m"]
                ),
                "angle": float(
                    row["shot_angle_deg"]
                ),
                "x_m": None,
                "y_m": None,
                "player_name": "",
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


# ============================================================
# RECOVER REAL SHOT COORDINATES
# ============================================================

def attach_coordinates(train, test):
    """
    Recover shot coordinates from cleaned Wyscout events.

    Original positions are normalized to [0,100].

    Convert them to meters:
        x_m = x / 100 * 105
        y_m = y / 100 * 68

    Uses the first position of the shot event.

    Missing or invalid positions are kept as None.
    Such shots fall back to M1, rather than being
    excluded from the test set.
    """

    if not EVENTS_FILE.exists():
        raise FileNotFoundError(
            "Cannot recover shot locations. "
            f"Missing: {EVENTS_FILE}"
        )

    records = {
        r["event_id"]: r
        for r in train + test
    }

    remaining = set(records)
    resolved = 0
    invalid_positions = 0

    print("Recovering shot coordinates from Wyscout...")

    with EVENTS_FILE.open("rb") as file:
        for event in ijson.items(
            file,
            "item",
            use_float=True,
        ):
            try:
                eid = int(event["id"])
            except (KeyError, TypeError, ValueError):
                continue

            if eid not in remaining:
                continue

            shot = records[eid]
            remaining.remove(eid)

            positions = event.get("positions") or []

            if not positions:
                invalid_positions += 1
                continue

            position = positions[0]

            try:
                x = float(position["x"])
                y = float(position["y"])
            except (
                TypeError,
                ValueError,
                KeyError,
            ):
                invalid_positions += 1
                continue

            if not (
                np.isfinite(x)
                and np.isfinite(y)
                and 0 <= x <= 100
                and 0 <= y <= 100
            ):
                invalid_positions += 1
                continue

            shot["x_m"] = (
                x / 100.0 * PITCH_LENGTH
            )

            shot["y_m"] = (
                y / 100.0 * PITCH_WIDTH
            )

            player = event.get("player") or {}

            if isinstance(player, dict):
                shot["player_name"] = (
                    player.get("name") or ""
                )

            resolved += 1

            if not remaining:
                break

    print(f"Coordinates recovered: {resolved}")
    print(
        f"Events not found: {len(remaining)}"
    )
    print(
        f"Invalid positions: {invalid_positions}"
    )

    # Compare recovered coordinates with the same
    # distance definition used for the original M1.
    # This is a consistency check, not a reconstruction
    # of coordinates from the geometric variables.
    mismatches = []

    for shot in train + test:
        if shot["x_m"] is None:
            continue

        recalculated = np.hypot(
            PITCH_LENGTH - shot["x_m"],
            PITCH_WIDTH / 2 - shot["y_m"],
        )

        if abs(
            recalculated - shot["distance"]
        ) > 0.15:
            mismatches.append((
                shot["event_id"],
                recalculated,
                shot["distance"],
            ))

    if mismatches:
        raise ValueError(
            "Recovered coordinates disagree with "
            "the existing geometric distance. "
            "Check pitch orientation and source data. "
            f"Example: {mismatches[:3]}"
        )

    return {
        "recovered": resolved,
        "not_found": len(remaining),
        "invalid_positions": invalid_positions,
        "train_with_coordinates": sum(
            r["x_m"] is not None
            for r in train
        ),
        "test_with_coordinates": sum(
            r["x_m"] is not None
            for r in test
        ),
    }


# ============================================================
# EXISTING MODEL PREDICTIONS
# ============================================================

def read_predictions(path, probability_columns):
    if not path.exists():
        raise FileNotFoundError(path)

    predictions = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        probability_column = next(
            (
                col
                for col in probability_columns
                if col in columns
            ),
            None,
        )

        if probability_column is None:
            raise ValueError(
                f"Missing probability column: {path}"
            )

        for row in reader:
            eid = int(row["event_id"])

            if eid in predictions:
                raise ValueError(
                    f"Duplicate prediction: {eid}"
                )

            predictions[eid] = {
                "match_id": int(row["match_id"]),
                "goal": int(row["is_goal"]),
                "xg": float(row[probability_column]),
            }

    return predictions


def aligned_predictions(records, predictions):
    expected_ids = {
        r["event_id"] for r in records
    }

    if set(predictions) != expected_ids:
        raise ValueError(
            "Prediction IDs do not match test IDs"
        )

    values = []

    for record in records:
        saved = predictions[record["event_id"]]

        if (
            saved["match_id"] != record["match_id"]
            or saved["goal"] != record["goal"]
        ):
            raise ValueError(
                f"Prediction mismatch: "
                f"{record['event_id']}"
            )

        probability = saved["xg"]

        if (
            not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                "Invalid predicted probability"
            )

        values.append(probability)

    return np.asarray(values, dtype=float)


# ============================================================
# GEOMETRIC M1 MODEL
# ============================================================

def geometric_arrays(records):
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
    X, y = geometric_arrays(records)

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
    X, _ = geometric_arrays(records)

    return model.predict_proba(X)[:, 1]


# ============================================================
# TEMPORAL VALIDATION
# ============================================================

def internal_temporal_split(records):
    matches = {}

    for record in records:
        mid = record["match_id"]

        if mid not in matches:
            matches[mid] = {
                "date": record["date"],
                "count": 0,
            }

        if matches[mid]["date"] != record["date"]:
            raise ValueError(
                "Inconsistent match kickoff"
            )

        matches[mid]["count"] += 1

    ordered = sorted(
        matches,
        key=lambda mid: (
            matches[mid]["date"],
            mid,
        ),
    )

    target = (
        len(records)
        * INTERNAL_TRAIN_RATIO
    )

    candidates = []
    count = 0

    for index, mid in enumerate(ordered[:-1]):
        count += matches[mid]["count"]

        next_mid = ordered[index + 1]

        if (
            matches[mid]["date"]
            < matches[next_mid]["date"]
        ):
            candidates.append((
                abs(count - target),
                index + 1,
            ))

    if not candidates:
        raise ValueError(
            "No valid chronological split"
        )

    split_index = min(candidates)[1]

    training_matches = set(
        ordered[:split_index]
    )

    internal_train = [
        r for r in records
        if r["match_id"] in training_matches
    ]

    validation = [
        r for r in records
        if r["match_id"] not in training_matches
    ]

    if (
        max(r["date"] for r in internal_train)
        >= min(r["date"] for r in validation)
    ):
        raise ValueError(
            "Invalid chronological split"
        )

    return internal_train, validation


# ============================================================
# PLAYER HISTORY
# ============================================================

def build_player_histories(records, geometric_xg):
    """
    Each player history contains:
        x_m, y_m, goal, geometric_xg

    Players without valid coordinates are excluded
    from local spatial statistics, but their shots
    remain in the official test evaluation.
    """

    grouped = defaultdict(list)

    for record, probability in zip(
        records,
        geometric_xg,
    ):
        pid = record["player_id"]

        if (
            pid is None
            or record["x_m"] is None
            or record["y_m"] is None
        ):
            continue

        grouped[pid].append([
            record["x_m"],
            record["y_m"],
            record["goal"],
            float(probability),
        ])

    return {
        pid: np.asarray(
            values,
            dtype=float,
        )
        for pid, values in grouped.items()
    }


def local_statistics(records, histories, bandwidth):
    """
    Gaussian distance between actual pitch locations:

        w_i = exp(-D_i^2 / (2 * bandwidth^2))

    Local goals:
        sum(w_i * y_i)

    Local geometric xG:
        sum(w_i * p_M1_i)
    """

    n = len(records)

    local_goals = np.zeros(n)
    local_xg = np.zeros(n)
    local_weight = np.zeros(n)
    local_weight_squared = np.zeros(n)

    history_count = np.zeros(
        n, dtype=int
    )

    for index, record in enumerate(records):
        pid = record["player_id"]

        if (
            pid is None
            or record["x_m"] is None
            or record["y_m"] is None
        ):
            continue

        history = histories.get(pid)

        if history is None:
            continue

        dx = (
            history[:, 0] - record["x_m"]
        )

        dy = (
            history[:, 1] - record["y_m"]
        )

        distance_squared = (
            dx ** 2 + dy ** 2
        )

        weights = np.exp(
            -distance_squared
            / (2.0 * bandwidth ** 2)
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

        local_weight_squared[index] = float(
            np.dot(weights, weights)
        )

        history_count[index] = len(history)

    effective_n = np.divide(
        local_weight ** 2,
        local_weight_squared,
        out=np.zeros(n),
        where=local_weight_squared > 1e-12,
    )

    return {
        "local_goals": local_goals,
        "local_xg": local_xg,
        "local_weight": local_weight,
        "effective_n": effective_n,
        "history_count": history_count,
    }


# ============================================================
# NORMALIZATION BY GEOMETRIC XG
# ============================================================

def predict_m31(base_xg, local, alpha):
    """
    M3.1:

        R = (G_local + alpha)
            / (xG_local + alpha)

        p_M31 = R * p_M1 / (1 - p_M1 + R * p_M1)

    Alpha shrinks R toward 1.

    Missing local history:
        G_local = xG_local = 0
        R = 1
        M3.1 = M1
    """

    normalizer = (
        local["local_goals"] + alpha
    ) / (
        local["local_xg"] + alpha
    )

    base = np.clip(
        np.asarray(base_xg, dtype=float),
        EPS,
        1 - EPS,
    )

    personalized = (
        normalizer * base
    ) / (
        1 - base + normalizer * base
    )

    return personalized, normalizer


# ============================================================
# METRICS
# ============================================================

def per_shot_log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    return {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "brier": float(
            np.mean((y - p) ** 2)
        ),
        "log_loss": float(
            np.mean(per_shot_log_loss(y, p))
        ),
    }


# ============================================================
# HYPERPARAMETER VALIDATION
# ============================================================

def tune_parameters(train):
    internal_train, validation = (
        internal_temporal_split(train)
    )

    print(
        f"Internal train: {len(internal_train)}"
    )
    print(
        f"Internal validation: {len(validation)}"
    )

    geometric_model = train_m1(
        internal_train
    )

    history_xg = predict_m1(
        geometric_model,
        internal_train,
    )

    validation_xg = predict_m1(
        geometric_model,
        validation,
    )

    histories = build_player_histories(
        internal_train,
        history_xg,
    )

    _, y_val = geometric_arrays(validation)

    baseline_metrics = metrics(
        y_val,
        validation_xg,
    )

    results = [{
        "model": "M1",
        "bandwidth_m": None,
        "alpha": None,
        "brier": baseline_metrics["brier"],
        "log_loss": baseline_metrics["log_loss"],
        "xg": baseline_metrics["xg"],
        "goals": baseline_metrics["goals"],
    }]

    for bandwidth in BANDWIDTHS:
        local = local_statistics(
            validation,
            histories,
            bandwidth,
        )

        for alpha in ALPHAS:
            predictions, _ = predict_m31(
                validation_xg,
                local,
                alpha,
            )

            result = metrics(
                y_val,
                predictions,
            )

            results.append({
                "model": "M3.1",
                "bandwidth_m": bandwidth,
                "alpha": alpha,
                "brier": result["brier"],
                "log_loss": result["log_loss"],
                "xg": result["xg"],
                "goals": result["goals"],
            })

    # Select by Brier, never by official test results.
    # M1 is a legitimate fallback candidate.
    best = min(
        results,
        key=lambda r: (
            round(r["brier"], 12),
            r["model"] != "M1",
            r["log_loss"],
        ),
    )

    return {
        "train_shots": len(internal_train),
        "validation_shots": len(validation),
        "last_train_date": max(
            r["date"]
            for r in internal_train
        ).isoformat(),
        "first_validation_date": min(
            r["date"]
            for r in validation
        ).isoformat(),
        "best": best,
        "results": results,
    }


# ============================================================
# PLAYER-LEVEL RESULTS
# ============================================================

def analyze_players(test, p1, p2, p31, local):
    groups = defaultdict(list)

    for index, record in enumerate(test):
        groups[
            record["player_id"]
        ].append(index)

    rows = []

    for pid, indices in groups.items():
        y = np.asarray([
            test[i]["goal"]
            for i in indices
        ])

        m1 = metrics(y, p1[indices])
        m2 = metrics(y, p2[indices])
        m31 = metrics(y, p31[indices])

        names = [
            test[i]["player_name"]
            for i in indices
            if test[i]["player_name"]
        ]

        name = names[0] if names else ""

        rows.append({
            "player_id": pid if pid is not None else "",
            "player_name": name,
            "historical_shots": int(
                max(local["history_count"][indices])
            ),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m1_xg": m1["xg"],
            "m2_xg": m2["xg"],
            "m31_xg": m31["xg"],
            "m1_brier": m1["brier"],
            "m2_brier": m2["brier"],
            "m31_brier": m31["brier"],
            "m31_minus_m1_brier": (
                m31["brier"] - m1["brier"]
            ),
            "m31_minus_m2_brier": (
                m31["brier"] - m2["brier"]
            ),
            "m1_log_loss": m1["log_loss"],
            "m2_log_loss": m2["log_loss"],
            "m31_log_loss": m31["log_loss"],
            "average_local_weight": float(
                local["local_weight"][indices].mean()
            ),
            "average_effective_n": float(
                local["effective_n"][indices].mean()
            ),
            "abs_goals_error_m1": abs(
                y.sum() - m1["xg"]
            ),
            "abs_goals_error_m2": abs(
                y.sum() - m2["xg"]
            ),
            "abs_goals_error_m31": abs(
                y.sum() - m31["xg"]
            ),
        })

    rows.sort(
        key=lambda r: (
            -r["test_shots"],
            str(r["player_id"]),
        )
    )

    return rows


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
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_shot_predictions(
    test, p1, p2, p31,
    local, normalizer,
):
    rows = []

    for i, record in enumerate(test):
        rows.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": (
                record["player_id"]
                if record["player_id"] is not None
                else ""
            ),
            "player_name": record["player_name"],
            "match_date_utc": record[
                "date"
            ].isoformat(),
            "x_m": record["x_m"],
            "y_m": record["y_m"],
            "distance_to_goal_m": record["distance"],
            "shot_angle_deg": record["angle"],
            "is_goal": record["goal"],
            "historical_shots": int(
                local["history_count"][i]
            ),
            "local_weight": float(
                local["local_weight"][i]
            ),
            "effective_n": float(
                local["effective_n"][i]
            ),
            "local_goals": float(
                local["local_goals"][i]
            ),
            "local_geometric_xg": float(
                local["local_xg"][i]
            ),
            "normalizer": float(normalizer[i]),
            "xg_m1": float(p1[i]),
            "xg_m2": float(p2[i]),
            "xg_m31": float(p31[i]),
        })

    save_csv(PREDICTIONS_FILE, rows)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M3.1 SPATIAL COORDINATES XG =====")

    train = read_dataset(TRAIN_FILE)
    test = read_dataset(TEST_FILE)

    if len(test) != EXPECTED_TEST_SHOTS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SHOTS} "
            f"test shots, found {len(test)}"
        )

    train_ids = {r["event_id"] for r in train}
    test_ids = {r["event_id"] for r in test}

    if train_ids & test_ids:
        raise ValueError("Train/test event leakage")

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError("Train/test match leakage")

    if max(r["date"] for r in train) >= min(
        r["date"] for r in test
    ):
        raise ValueError("Train/test temporal overlap")

    # Recover exact spatial locations.
    coverage = attach_coordinates(
        train, test
    )

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nSelecting spatial parameters...")

    tuning = tune_parameters(train)
    best = tuning["best"]

    save_csv(
        VALIDATION_FILE,
        tuning["results"],
    )

    print(f"Selected model: {best['model']}")

    if best["model"] == "M3.1":
        print(
            f"Bandwidth: {best['bandwidth_m']} m"
        )
        print(f"Alpha: {best['alpha']}")

    # --------------------------------------------------------
    # OFFICIAL M1 AND M2
    # --------------------------------------------------------

    m1_predictions = read_predictions(
        M1_FILE,
        (
            "predicted_xg",
            "xg_m1",
            "probability",
            "predicted_probability",
        ),
    )

    m2_predictions = read_predictions(
        M2_FILE,
        ("xg_m2",),
    )

    p1 = aligned_predictions(
        test, m1_predictions
    )

    p2 = aligned_predictions(
        test, m2_predictions
    )

    # Reconstruct geometric baseline.
    geometric_model = train_m1(train)

    historical_xg = predict_m1(
        geometric_model,
        train,
    )

    reconstructed_m1 = predict_m1(
        geometric_model,
        test,
    )

    max_error = float(np.max(
        np.abs(reconstructed_m1 - p1)
    ))

    if max_error > 1e-5:
        raise ValueError(
            "Reconstructed M1 does not match "
            f"official M1: {max_error}"
        )

    histories = build_player_histories(
        train,
        historical_xg,
    )

    # --------------------------------------------------------
    # M3.1 PREDICTIONS
    # --------------------------------------------------------

    if best["model"] == "M1":
        p31 = p1.copy()

        local = {
            "local_goals": np.zeros(len(test)),
            "local_xg": np.zeros(len(test)),
            "local_weight": np.zeros(len(test)),
            "effective_n": np.zeros(len(test)),
            "history_count": np.asarray([
                len(histories.get(r["player_id"], []))
                for r in test
            ]),
        }

        normalizer = np.ones(len(test))

    else:
        local = local_statistics(
            test,
            histories,
            best["bandwidth_m"],
        )

        p31, normalizer = predict_m31(
            p1,
            local,
            best["alpha"],
        )

    _, y = geometric_arrays(test)

    m1_metrics = metrics(y, p1)
    m2_metrics = metrics(y, p2)
    m31_metrics = metrics(y, p31)

    # --------------------------------------------------------
    # PLAYER RESULTS
    # --------------------------------------------------------

    players = analyze_players(
        test, p1, p2, p31, local
    )

    save_csv(PLAYERS_FILE, players)

    save_shot_predictions(
        test, p1, p2, p31,
        local, normalizer,
    )

    improved_m1 = sum(
        p["m31_minus_m1_brier"] < -1e-10
        for p in players
    )

    worsened_m1 = sum(
        p["m31_minus_m1_brier"] > 1e-10
        for p in players
    )

    improved_m2 = sum(
        p["m31_minus_m2_brier"] < -1e-10
        for p in players
    )

    worsened_m2 = sum(
        p["m31_minus_m2_brier"] > 1e-10
        for p in players
    )

    output = {
        "model": "M3.1 spatial-coordinate xG",
        "coordinate_coverage": coverage,
        "train_shots": len(train),
        "test_shots": len(test),
        "players": len(players),
        "selected_configuration": best,
        "M1": m1_metrics,
        "M2": m2_metrics,
        "M3.1": m31_metrics,
        "players_improved_vs_m1": improved_m1,
        "players_worsened_vs_m1": worsened_m1,
        "players_improved_vs_m2": improved_m2,
        "players_worsened_vs_m2": worsened_m2,
    }

    METRICS_FILE.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = [
        "===== M3.1 SPATIAL COORDINATES XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Players: {len(players)}",
        "",
        "===== COORDINATE COVERAGE =====",
        "",
        f"Recovered coordinates: "
        f"{coverage['recovered']}",
        f"Training shots with coordinates: "
        f"{coverage['train_with_coordinates']}",
        f"Test shots with coordinates: "
        f"{coverage['test_with_coordinates']}",
        f"Events not found: "
        f"{coverage['not_found']}",
        f"Invalid positions: "
        f"{coverage['invalid_positions']}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal train: {tuning['train_shots']}",
        f"Validation: {tuning['validation_shots']}",
        f"Selected model: {best['model']}",
        f"Selected bandwidth: "
        f"{best['bandwidth_m']}",
        f"Selected alpha: {best['alpha']}",
        f"Validation Brier: "
        f"{best['brier']:.6f}",
        f"Validation Log Loss: "
        f"{best['log_loss']:.6f}",
        "",
        "===== GLOBAL TEST PERFORMANCE =====",
        "",
        "Model | Brier | Log Loss | Expected goals",
    ]

    for name, result in [
        ("M1", m1_metrics),
        ("M2", m2_metrics),
        ("M3.1", m31_metrics),
    ]:
        lines.append(
            f"{name:5} | "
            f"{result['brier']:.6f} | "
            f"{result['log_loss']:.6f} | "
            f"{result['xg']:.3f}"
        )

    lines.extend([
        "",
        f"Actual goals: {m31_metrics['goals']}",
        "",
        "===== PLAYER SUMMARY =====",
        "",
        f"Improved vs M1: {improved_m1}",
        f"Worsened vs M1: {worsened_m1}",
        f"Improved vs M2: {improved_m2}",
        f"Worsened vs M2: {worsened_m2}",
        "",
        "TOP 20 PLAYERS BY TEST SHOTS",
        "",
        "Player | History | Shots | Goals | "
        "M1 xG | M2 xG | M3.1 xG | Brier M3.1-M1",
    ])

    for row in players[:20]:
        lines.append(
            f"{str(row['player_id']):>7} | "
            f"{row['historical_shots']:>7} | "
            f"{row['test_shots']:>5} | "
            f"{row['test_goals']:>5} | "
            f"{row['m1_xg']:>5.2f} | "
            f"{row['m2_xg']:>5.2f} | "
            f"{row['m31_xg']:>7.2f} | "
            f"{row['m31_minus_m1_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. Pitch coordinates are measured in meters.",
        "2. Spatial weights use Euclidean distance.",
        "3. No fixed pitch zones are defined.",
        "4. Local goals are normalized by local M1 xG.",
        "5. All 2216 official test shots are retained.",
        "6. Missing location/history falls back to M1.",
        "7. Hyperparameters use chronological validation.",
        "8. Test outcomes do not influence predictions.",
        "9. Training historical xG remains in-sample.",
        "10. This is exploratory after inspecting",
        "    earlier official test results.",
        "11. M3.1 is not confirmed superior by this test.",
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
    print(PREDICTIONS_FILE)
    print(VALIDATION_FILE)


if __name__ == "__main__":
    main()

