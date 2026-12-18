
"""
M4 - LOCAL LOGISTIC PLAYER XG

Player-specific spatial correction of geometric xG.

M1:
    P(goal | distance, angle)

M4:
    P(goal | distance, angle, player, local history)

Main improvements over M3.1:
    - Local weighted logistic likelihood
    - L2 shrinkage of player corrections
    - Historical geometric xG generated out-of-sample
      using chronological forward folds
    - Same official test set, every shot retained

Internal tuning:
    75/25 temporal split inside the official TRAIN.

Official test:
    Never used to fit or tune parameters.

Run:
    python src/fase3/models/m4_local_logistic_xg.py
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
from sklearn.metrics import roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

TRAIN_FILE = DATA / "modeling" / "premier_league_train.csv"
TEST_FILE = DATA / "modeling" / "premier_league_test.csv"

SPATIAL_CACHE = (
    DATA / "modeling" / "premier_league_spatial_shots.csv"
)

EVENTS_FILE = (
    DATA / "cleaned" / "events_England_cleaned.json"
)

MODEL_FILES = {
    "M1": RESULTS / "m1_predictions.csv",
    "M2": RESULTS / "m2_all_players" / "m2_predictions.csv",
    "M3.1": (
        RESULTS
        / "m31_spatial_coordinates"
        / "m31_predictions.csv"
    ),
}

OUTPUT = RESULTS / "m4_local_logistic"

REPORT_FILE = OUTPUT / "m4_report.txt"
METRICS_FILE = OUTPUT / "m4_metrics.json"
PLAYERS_FILE = OUTPUT / "m4_players.csv"
PREDICTIONS_FILE = OUTPUT / "m4_predictions.csv"
VALIDATION_FILE = OUTPUT / "m4_validation.csv"
HISTORY_FILE = OUTPUT / "m4_historical_oof.csv"

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

BANDWIDTHS = [2.0, 3.0, 5.0]
LAMBDAS = [0.5, 1.0, 3.0, 5.0, 10.0, 20.0]

INTERNAL_TRAIN_RATIO = 0.75
OOF_BLOCKS = 5

EXPECTED_TEST_SHOTS = 2216

EPS = 1e-12
RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 2000


# ============================================================
# GENERIC HELPERS
# ============================================================

def parse_date(value):
    dt = datetime.fromisoformat(
        str(value).replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt.astimezone(timezone.utc)


def parse_player(value):
    if value in ("", "None", "null", None):
        return None

    return int(value)


def sigmoid(z):
    z = np.asarray(z, dtype=float)

    return np.exp(-np.logaddexp(0.0, -z))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# DATASETS
# ============================================================

def read_shots(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            records.append({
                "event_id": int(row["event_id"]),
                "match_id": int(row["match_id"]),
                "date": parse_date(row["match_date_utc"]),
                "player_id": parse_player(row["player_id"]),
                "goal": int(row["is_goal"]),
                "distance": float(row["distance_to_goal_m"]),
                "angle": float(row["shot_angle_deg"]),
                "x_m": None,
                "y_m": None,
                "player_name": "",
            })

    if not records:
        raise ValueError(f"Empty dataset: {path}")

    ids = [r["event_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate event IDs: {path}")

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
# SPATIAL COORDINATES
# ============================================================

def attach_coordinates(train, test):
    """
    Reuse compact spatial cache if complete.

    Otherwise generate it once from the cleaned events.

    The cache is small: only the required shot
    identifiers, names and coordinates.
    """

    all_records = train + test
    by_id = {
        r["event_id"]: r
        for r in all_records
    }

    def read_cache():
        if not SPATIAL_CACHE.exists():
            return False

        cached = {}

        with SPATIAL_CACHE.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)
            cols = set(reader.fieldnames or [])

            if not {"event_id", "x_m", "y_m"}.issubset(cols):
                return False

            for row in reader:
                eid = int(row["event_id"])

                if eid in cached:
                    raise ValueError(
                        f"Duplicate spatial event: {eid}"
                    )

                cached[eid] = row

        if not set(by_id).issubset(cached):
            return False

        for eid, record in by_id.items():
            source = cached[eid]

            record["x_m"] = float(source["x_m"])
            record["y_m"] = float(source["y_m"])
            record["player_name"] = source.get(
                "player_name", ""
            )

        return True

    if read_cache():
        print("Using existing compact spatial dataset.")
    else:
        if not EVENTS_FILE.exists():
            raise FileNotFoundError(
                "Spatial cache is missing/incomplete and "
                "the cleaned events file is unavailable. "
                f"Expected: {SPATIAL_CACHE} "
                f"or {EVENTS_FILE}"
            )

        print("Recovering coordinates from Wyscout...")

        remaining = set(by_id)

        with EVENTS_FILE.open("rb") as file:
            for event in ijson.items(
                file, "item", use_float=True
            ):
                eid = event.get("id")

                if eid is None:
                    continue

                eid = int(eid)

                if eid not in remaining:
                    continue

                positions = event.get("positions") or []

                if not positions:
                    continue

                pos = positions[0]

                try:
                    x = float(pos["x"])
                    y = float(pos["y"])
                except (KeyError, TypeError, ValueError):
                    continue

                if not (
                    np.isfinite(x)
                    and np.isfinite(y)
                    and 0 <= x <= 100
                    and 0 <= y <= 100
                ):
                    continue

                record = by_id[eid]

                record["x_m"] = (
                    x / 100 * PITCH_LENGTH
                )

                record["y_m"] = (
                    y / 100 * PITCH_WIDTH
                )

                player = event.get("player") or {}

                if isinstance(player, dict):
                    record["player_name"] = (
                        player.get("name") or ""
                    )

                remaining.remove(eid)

                if not remaining:
                    break

        if remaining:
            raise ValueError(
                f"Missing coordinates for "
                f"{len(remaining)} shots. "
                f"Examples: {sorted(remaining)[:5]}"
            )

        SPATIAL_CACHE.parent.mkdir(
            parents=True, exist_ok=True
        )

        save_csv(
            SPATIAL_CACHE,
            [
                {
                    "event_id": r["event_id"],
                    "player_name": r["player_name"],
                    "x_m": r["x_m"],
                    "y_m": r["y_m"],
                }
                for r in all_records
            ],
        )

        print(f"Spatial cache saved: {SPATIAL_CACHE}")

    for r in all_records:
        if (
            r["x_m"] is None
            or r["y_m"] is None
            or not np.isfinite([r["x_m"], r["y_m"]]).all()
            or not 0 <= r["x_m"] <= PITCH_LENGTH
            or not 0 <= r["y_m"] <= PITCH_WIDTH
        ):
            raise ValueError(
                f"Invalid coordinates: {r['event_id']}"
            )

        recalculated = np.hypot(
            PITCH_LENGTH - r["x_m"],
            PITCH_WIDTH / 2 - r["y_m"],
        )

        if abs(recalculated - r["distance"]) > 0.15:
            raise ValueError(
                "Spatial coordinates disagree with "
                f"geometric distance: {r['event_id']}"
            )


# ============================================================
# GEOMETRIC MODEL
# ============================================================

def geometry(records):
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
    X, y = geometry(records)

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Geometric training requires both classes"
        )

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
    X, _ = geometry(records)
    return model.predict_proba(X)[:, 1]


# ============================================================
# TEMPORAL SPLITTING
# ============================================================

def date_groups(records):
    grouped = defaultdict(list)

    for index, record in enumerate(records):
        grouped[record["date"]].append(index)

    return [
        (date, grouped[date])
        for date in sorted(grouped)
    ]


def internal_split(records):
    groups = date_groups(records)

    target = len(records) * INTERNAL_TRAIN_RATIO

    cumulative = 0
    candidates = []

    for i, (_, indices) in enumerate(groups[:-1]):
        cumulative += len(indices)

        candidates.append((
            abs(cumulative - target),
            i + 1,
        ))

    if not candidates:
        raise ValueError("Cannot create internal split")

    boundary = min(candidates)[1]

    train_indices = [
        index
        for _, indices in groups[:boundary]
        for index in indices
    ]

    val_indices = [
        index
        for _, indices in groups[boundary:]
        for index in indices
    ]

    internal_train = [
        records[i] for i in train_indices
    ]

    validation = [
        records[i] for i in val_indices
    ]

    assert (
        max(r["date"] for r in internal_train)
        < min(r["date"] for r in validation)
    )

    return internal_train, validation


# ============================================================
# CHRONOLOGICAL OUT-OF-SAMPLE XG
# ============================================================

def historical_oof_xg(records):
    """
    Generate chronological, out-of-sample
    geometric xG for historical shots.

    Split chronological kickoff-date groups into
    five consecutive blocks.

    Block 1 is warmup:
        no OOF predictions available.

    For each subsequent block:
        train M1 on ALL preceding blocks;
        predict shots in the current block.

    All matches sharing a kickoff stay together.

    Warmup shots are excluded from the PERSONAL
    historical correction, but not from M1 training.

    No historical prediction uses its own goal
    or goals from subsequent matches.
    """

    groups = date_groups(records)

    if len(groups) < OOF_BLOCKS:
        raise ValueError(
            "Too few kickoff dates for OOF folds"
        )

    blocks = np.array_split(
        np.arange(len(groups)),
        OOF_BLOCKS,
    )

    probabilities = np.full(
        len(records),
        np.nan,
        dtype=float,
    )

    fold_numbers = np.full(
        len(records),
        -1,
        dtype=int,
    )

    for fold in range(1, OOF_BLOCKS):
        past_indices = [
            i
            for group_index in blocks[:fold]
            for date_index in group_index
            for i in groups[int(date_index)][1]
        ]

        prediction_indices = [
            i
            for date_index in blocks[fold]
            for i in groups[int(date_index)][1]
        ]

        past = [
            records[i] for i in past_indices
        ]

        future = [
            records[i] for i in prediction_indices
        ]

        if not future:
            continue

        assert (
            max(r["date"] for r in past)
            < min(r["date"] for r in future)
        )

        model = train_m1(past)

        predicted = predict_m1(
            model,
            future,
        )

        probabilities[
            prediction_indices
        ] = predicted

        fold_numbers[
            prediction_indices
        ] = fold

    valid = np.isfinite(probabilities)

    return probabilities, fold_numbers, valid


# ============================================================
# BUILD PLAYER HISTORIES
# ============================================================

def build_histories(records, oof_xg):
    """
    Each historical row:
        [x_m, y_m, actual_goal, OOF_geometric_xG]

    Excludes warmup shots without out-of-sample xG.
    """

    grouped = defaultdict(list)

    for record, probability in zip(
        records, oof_xg
    ):
        if not np.isfinite(probability):
            continue

        pid = record["player_id"]

        if pid is None:
            continue

        grouped[pid].append([
            record["x_m"],
            record["y_m"],
            record["goal"],
            float(probability),
        ])

    return {
        pid: np.asarray(
            rows, dtype=float
        )
        for pid, rows in grouped.items()
    }


# ============================================================
# LOCAL LOGISTIC CORRECTION
# ============================================================

def local_delta(y, historical_p, weights, lam):
    """
    Weighted logistic likelihood with offset.

    Minimize:
       sum_i w_i * logloss(y_i, sigmoid(logit(p_i)+delta))
       + (lambda/2) * delta^2

    delta = 0 means no correction to geometric xG.

    The optimization uses Newton's method in one
    dimension; no additional sklearn model needed.
    """

    if (
        len(y) == 0
        or float(weights.sum()) <= 1e-12
    ):
        return 0.0

    offsets = logit(historical_p)
    delta = 0.0

    for _ in range(100):
        p = sigmoid(offsets + delta)

        gradient = (
            np.dot(weights, p - y)
            + lam * delta
        )

        hessian = (
            np.dot(weights, p * (1 - p))
            + lam
        )

        if hessian <= 0:
            return 0.0

        step = float(np.clip(
            gradient / hessian,
            -2.0,
            2.0,
        ))

        delta -= step

        if abs(step) < 1e-10:
            break

    return float(delta)


def predict_m4(
    records,
    baseline_xg,
    histories,
    bandwidth,
    lam,
):
    predictions = np.asarray(
        baseline_xg, dtype=float
    ).copy()

    details = []

    for i, shot in enumerate(records):
        pid = shot["player_id"]
        history = histories.get(pid)

        if history is None:
            details.append({
                "historical_shots": 0,
                "local_weight": 0.0,
                "effective_n": 0.0,
                "local_goals": 0.0,
                "local_xg": 0.0,
                "delta": 0.0,
            })
            continue

        dx = history[:, 0] - shot["x_m"]
        dy = history[:, 1] - shot["y_m"]

        squared_distance = dx ** 2 + dy ** 2

        weights = np.exp(
            -squared_distance
            / (2 * bandwidth ** 2)
        )

        weight_sum = float(weights.sum())
        weight_squared = float(
            np.dot(weights, weights)
        )

        effective_n = (
            weight_sum ** 2 / weight_squared
            if weight_squared > 1e-12
            else 0.0
        )

        delta = local_delta(
            history[:, 2],
            history[:, 3],
            weights,
            lam,
        )

        predictions[i] = float(
            sigmoid(
                logit(baseline_xg[i]) + delta
            )
        )

        details.append({
            "historical_shots": len(history),
            "local_weight": weight_sum,
            "effective_n": effective_n,
            "local_goals": float(
                np.dot(weights, history[:, 2])
            ),
            "local_xg": float(
                np.dot(weights, history[:, 3])
            ),
            "delta": delta,
        })

    return predictions, details


# ============================================================
# EVALUATION
# ============================================================

def log_loss_vector(y, p):
    p = np.clip(p, EPS, 1 - EPS)

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def evaluate(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    return {
        "shots": len(y),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "brier": float(
            np.mean((y - p) ** 2)
        ),
        "log_loss": float(
            log_loss_vector(y, p).mean()
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def tune_parameters(train):
    internal_train, validation = internal_split(
        train
    )

    print(
        f"Internal training shots: {len(internal_train)}"
    )

    print(
        f"Internal validation shots: {len(validation)}"
    )

    oof, _, valid = historical_oof_xg(
        internal_train
    )

    print(
        f"Historical OOF shots: {int(valid.sum())}"
    )

    histories = build_histories(
        internal_train,
        oof,
    )

    base_model = train_m1(internal_train)

    base_validation = predict_m1(
        base_model,
        validation,
    )

    _, y_val = geometry(validation)

    baseline_metrics = evaluate(
        y_val,
        base_validation,
    )

    rows = [{
        "model": "M1",
        "bandwidth_m": None,
        "lambda": None,
        "brier": baseline_metrics["brier"],
        "log_loss": baseline_metrics["log_loss"],
        "xg": baseline_metrics["xg"],
        "goals": baseline_metrics["goals"],
    }]

    for bandwidth in BANDWIDTHS:
        for lam in LAMBDAS:
            predictions, _ = predict_m4(
                validation,
                base_validation,
                histories,
                bandwidth,
                lam,
            )

            result = evaluate(
                y_val, predictions
            )

            rows.append({
                "model": "M4",
                "bandwidth_m": bandwidth,
                "lambda": lam,
                "brier": result["brier"],
                "log_loss": result["log_loss"],
                "xg": result["xg"],
                "goals": result["goals"],
            })

    best = min(
        rows,
        key=lambda r: (
            round(r["brier"], 12),
            r["model"] != "M1",
            r["log_loss"],
        ),
    )

    return {
        "internal_train_shots": len(internal_train),
        "validation_shots": len(validation),
        "historical_oof_shots": int(valid.sum()),
        "last_train_date": max(
            r["date"] for r in internal_train
        ).isoformat(),
        "first_validation_date": min(
            r["date"] for r in validation
        ).isoformat(),
        "best": best,
        "rows": rows,
    }


# ============================================================
# LOAD EXISTING MODEL PREDICTIONS
# ============================================================

def read_model_predictions(path, columns):
    if not path.exists():
        raise FileNotFoundError(path)

    saved = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        column = next(
            (
                c for c in columns
                if c in (reader.fieldnames or [])
            ),
            None,
        )

        if column is None:
            raise ValueError(
                f"Probability column missing: {path}"
            )

        for row in reader:
            eid = int(row["event_id"])

            if eid in saved:
                raise ValueError(
                    f"Duplicate model event: {eid}"
                )

            saved[eid] = {
                "match_id": int(row["match_id"]),
                "goal": int(row["is_goal"]),
                "p": float(row[column]),
            }

    return saved


def aligned_predictions(test, saved):
    if (
        set(saved)
        != {r["event_id"] for r in test}
    ):
        raise ValueError(
            "Model predictions do not match test IDs"
        )

    probabilities = []

    for shot in test:
        row = saved[shot["event_id"]]

        if (
            row["match_id"] != shot["match_id"]
            or row["goal"] != shot["goal"]
        ):
            raise ValueError(
                "Test prediction metadata mismatch"
            )

        p = row["p"]

        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(
                "Invalid model probability"
            )

        probabilities.append(p)

    return np.asarray(
        probabilities, dtype=float
    )


# ============================================================
# BOOTSTRAP BY MATCH
# ============================================================

def paired_bootstrap(records, y, p_base, p_new):
    groups = defaultdict(list)

    for i, record in enumerate(records):
        groups[record["match_id"]].append(i)

    brier_diff = (
        (y - p_new) ** 2
        - (y - p_base) ** 2
    )

    loss_diff = (
        log_loss_vector(y, p_new)
        - log_loss_vector(y, p_base)
    )

    matrix = np.asarray([
        [
            len(indices),
            float(brier_diff[indices].sum()),
            float(loss_diff[indices].sum()),
        ]
        for _, indices in sorted(groups.items())
    ], dtype=float)

    rng = np.random.default_rng(RANDOM_SEED)

    samples = rng.integers(
        0,
        len(matrix),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(matrix),
        ),
    )

    boot = matrix[samples].sum(axis=1)

    delta_brier = boot[:, 1] / boot[:, 0]
    delta_loss = boot[:, 2] / boot[:, 0]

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
# PLAYER REPORTS
# ============================================================

def analyze_players(test, predictions, details):
    grouped = defaultdict(list)

    for i, shot in enumerate(test):
        grouped[shot["player_id"]].append(i)

    output = []

    for pid, indices in grouped.items():
        y = np.asarray([
            test[i]["goal"] for i in indices
        ])

        scores = {
            name: evaluate(y, p[indices])
            for name, p in predictions.items()
        }

        names = [
            test[i]["player_name"]
            for i in indices
            if test[i]["player_name"]
        ]

        output.append({
            "player_id": pid if pid is not None else "",
            "player_name": names[0] if names else "",
            "historical_oof_shots": max(
                details[i]["historical_shots"]
                for i in indices
            ),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m1_xg": scores["M1"]["xg"],
            "m2_xg": scores["M2"]["xg"],
            "m31_xg": scores["M3.1"]["xg"],
            "m4_xg": scores["M4"]["xg"],
            "m1_brier": scores["M1"]["brier"],
            "m2_brier": scores["M2"]["brier"],
            "m31_brier": scores["M3.1"]["brier"],
            "m4_brier": scores["M4"]["brier"],
            "m4_minus_m1_brier": (
                scores["M4"]["brier"]
                - scores["M1"]["brier"]
            ),
            "m4_minus_m2_brier": (
                scores["M4"]["brier"]
                - scores["M2"]["brier"]
            ),
            "m4_minus_m31_brier": (
                scores["M4"]["brier"]
                - scores["M3.1"]["brier"]
            ),
            "m4_log_loss": scores["M4"]["log_loss"],
            "mean_local_weight": float(
                np.mean([
                    details[i]["local_weight"]
                    for i in indices
                ])
            ),
            "mean_effective_n": float(
                np.mean([
                    details[i]["effective_n"]
                    for i in indices
                ])
            ),
            "mean_delta": float(
                np.mean([
                    details[i]["delta"]
                    for i in indices
                ])
            ),
        })

    output.sort(
        key=lambda r: (
            -r["test_shots"],
            str(r["player_id"]),
        )
    )

    return output


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    print("===== M4 LOCAL LOGISTIC PLAYER XG =====")

    train = read_shots(TRAIN_FILE)
    test = read_shots(TEST_FILE)

    if len(test) != EXPECTED_TEST_SHOTS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SHOTS} test shots, "
            f"found {len(test)}"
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

    if (
        max(r["date"] for r in train)
        >= min(r["date"] for r in test)
    ):
        raise ValueError("Train/test temporal overlap")

    # --------------------------------------------------------
    # SPATIAL DATA
    # --------------------------------------------------------

    attach_coordinates(train, test)

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nSelecting M4 parameters...")

    tuning = tune_parameters(train)
    best = tuning["best"]

    save_csv(
        VALIDATION_FILE, tuning["rows"]
    )

    print(f"Selected model: {best['model']}")

    if best["model"] == "M4":
        print(
            f"Bandwidth: {best['bandwidth_m']} m"
        )
        print(f"Lambda: {best['lambda']}")

    # --------------------------------------------------------
    # OFFICIAL BASELINES
    # --------------------------------------------------------

    print("\nLoading official model predictions...")

    p1 = aligned_predictions(
        test,
        read_model_predictions(
            MODEL_FILES["M1"],
            (
                "predicted_xg",
                "xg_m1",
                "probability",
                "predicted_probability",
            ),
        ),
    )

    p2 = aligned_predictions(
        test,
        read_model_predictions(
            MODEL_FILES["M2"],
            ("xg_m2",),
        ),
    )

    p31 = aligned_predictions(
        test,
        read_model_predictions(
            MODEL_FILES["M3.1"],
            ("xg_m31",),
        ),
    )

    # --------------------------------------------------------
    # HISTORICAL OUT-OF-SAMPLE XG
    # --------------------------------------------------------

    print("\nGenerating chronological historical xG...")

    historical_oof, folds, valid = historical_oof_xg(
        train
    )

    print(
        f"Valid historical OOF shots: "
        f"{int(valid.sum())} / {len(train)}"
    )

    save_csv(
        HISTORY_FILE,
        [
            {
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
                "is_goal": shot["goal"],
                "oof_fold": int(folds[i]),
                "geometric_oof_xg": (
                    float(historical_oof[i])
                    if valid[i]
                    else ""
                ),
                "used_for_player_history": bool(valid[i]),
            }
            for i, shot in enumerate(train)
        ],
    )

    histories = build_histories(
        train,
        historical_oof,
    )

    # --------------------------------------------------------
    # FINAL M4
    # --------------------------------------------------------

    final_m1 = train_m1(train)

    reconstructed_m1 = predict_m1(
        final_m1,
        test,
    )

    if np.max(
        np.abs(reconstructed_m1 - p1)
    ) > 1e-5:
        raise ValueError(
            "Reconstructed M1 differs from official M1"
        )

    if best["model"] == "M1":
        p4 = p1.copy()

        details = [
            {
                "historical_shots": len(
                    histories.get(
                        shot["player_id"], []
                    )
                ),
                "local_weight": 0.0,
                "effective_n": 0.0,
                "local_goals": 0.0,
                "local_xg": 0.0,
                "delta": 0.0,
            }
            for shot in test
        ]

    else:
        print("\nPredicting all test shots with M4...")

        p4, details = predict_m4(
            test,
            p1,
            histories,
            best["bandwidth_m"],
            best["lambda"],
        )

    _, y = geometry(test)

    predictions = {
        "M1": p1,
        "M2": p2,
        "M3.1": p31,
        "M4": p4,
    }

    evaluations = {
        name: evaluate(y, values)
        for name, values in predictions.items()
    }

    comparisons = {
        name: paired_bootstrap(
            test, y, values, p4
        )
        for name, values in predictions.items()
        if name != "M4"
    }

    # --------------------------------------------------------
    # PER-SHOT AND PER-PLAYER OUTPUTS
    # --------------------------------------------------------

    shot_rows = []

    for i, shot in enumerate(test):
        shot_rows.append({
            "event_id": shot["event_id"],
            "match_id": shot["match_id"],
            "player_id": (
                shot["player_id"]
                if shot["player_id"] is not None
                else ""
            ),
            "player_name": shot["player_name"],
            "match_date_utc": shot["date"].isoformat(),
            "x_m": shot["x_m"],
            "y_m": shot["y_m"],
            "distance_to_goal_m": shot["distance"],
            "shot_angle_deg": shot["angle"],
            "is_goal": shot["goal"],
            **details[i],
            "xg_m1": p1[i],
            "xg_m2": p2[i],
            "xg_m31": p31[i],
            "xg_m4": p4[i],
        })

    save_csv(
        PREDICTIONS_FILE, shot_rows
    )

    player_rows = analyze_players(
        test, predictions, details
    )

    save_csv(
        PLAYERS_FILE, player_rows
    )

    improved = {
        baseline: sum(
            row[
                {
                    "M1": "m4_minus_m1_brier",
                    "M2": "m4_minus_m2_brier",
                    "M3.1": "m4_minus_m31_brier",
                }[baseline]
            ] < -1e-10
            for row in player_rows
        )
        for baseline in ("M1", "M2", "M3.1")
    }

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    result = {
        "model": "M4 local logistic player xG",
        "train_shots": len(train),
        "test_shots": len(test),
        "players": len(player_rows),
        "selected_configuration": best,
        "internal_validation": {
            "train_shots": tuning["internal_train_shots"],
            "validation_shots": tuning["validation_shots"],
            "historical_oof_shots": tuning[
                "historical_oof_shots"
            ],
        },
        "historical_oof_shots_final": int(valid.sum()),
        "global_metrics": evaluations,
        "comparisons_M4_minus_baseline": comparisons,
        "players_improved": improved,
    }

    METRICS_FILE.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    lines = [
        "===== M4 LOCAL LOGISTIC PLAYER XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Players: {len(player_rows)}",
        "",
        "===== CHRONOLOGICAL HISTORICAL XG =====",
        "",
        f"Available OOF shots: {int(valid.sum())}",
        f"Warmup shots without OOF xG: "
        f"{len(train) - int(valid.sum())}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal train: {tuning['internal_train_shots']}",
        f"Validation: {tuning['validation_shots']}",
        f"Selected model: {best['model']}",
        f"Bandwidth: {best['bandwidth_m']}",
        f"Lambda: {best['lambda']}",
        f"Validation Brier: {best['brier']:.6f}",
        f"Validation Log Loss: {best['log_loss']:.6f}",
        "",
        "===== GLOBAL TEST PERFORMANCE =====",
        "",
        "Model | Brier | Log Loss | AUC | xG",
    ]

    for name, m in evaluations.items():
        lines.append(
            f"{name:4} | "
            f"{m['brier']:.6f} | "
            f"{m['log_loss']:.6f} | "
            f"{m['auc']:.6f} | "
            f"{m['xg']:.3f}"
        )

    lines.extend([
        "",
        f"Actual goals: {int(y.sum())}",
        "",
        "===== M4 VS EXISTING MODELS =====",
    ])

    for name, comp in comparisons.items():
        lines.extend([
            "",
            f"M4 - {name}",
            f"Brier difference: "
            f"{comp['brier_difference']:+.8f}",
            f"Brier CI 95%: {comp['brier_ci95']}",
            f"Log Loss difference: "
            f"{comp['log_loss_difference']:+.8f}",
            f"Log Loss CI 95%: "
            f"{comp['log_loss_ci95']}",
            f"Players improved: {improved[name]}",
        ])

    lines.extend([
        "",
        "===== TOP 20 PLAYERS BY TEST SHOTS =====",
        "",
        "Player | History | Shots | Goals | "
        "M1 xG | M2 xG | M3.1 xG | M4 xG | "
        "M4-M1 Brier",
    ])

    for row in player_rows[:20]:
        lines.append(
            f"{str(row['player_id']):>7} | "
            f"{row['historical_oof_shots']:>7} | "
            f"{row['test_shots']:>5} | "
            f"{row['test_goals']:>5} | "
            f"{row['m1_xg']:>5.2f} | "
            f"{row['m2_xg']:>5.2f} | "
            f"{row['m31_xg']:>7.2f} | "
            f"{row['m4_xg']:>5.2f} | "
            f"{row['m4_minus_m1_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== METHODOLOGICAL NOTES =====",
        "",
        "1. Local similarity uses physical coordinates.",
        "2. No fixed pitch zones are defined.",
        "3. M1 xG normalizes historical shot difficulty.",
        "4. Historical xG uses chronological OOF.",
        "5. Initial warmup shots are not used in",
        "   individual historical corrections.",
        "6. Lambda regularizes local logistic corrections.",
        "7. Players without usable history receive M1.",
        "8. Test outcomes never update player history.",
        "9. Parameters selected within official TRAIN.",
        "10. This is exploratory after inspecting",
        "    earlier official TEST results.",
        "11. Training periods and OOF folds share",
        "    chronological match-kickoff boundaries.",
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
    print(HISTORY_FILE)


if __name__ == "__main__":
    main()
