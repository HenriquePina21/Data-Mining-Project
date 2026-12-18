
"""
M5.1 - HIERARCHICAL BODY-PART PLAYER XG

Baseline:
    M5 = distance + angle + body part

Personalization:
    logit(M5.1) = logit(M5)
                + global_player_offset
                + spatial_player_offset

Historical xG:
    M5 chronological out-of-fold predictions.
    All historical predictions use earlier matches only.

Validation:
    Official train is split chronologically.
    Only internal train produces player histories.
    Parameters selected on internal validation.

Official test:
    M5 vs experimental M5.1 on identical shots.
    Paired bootstrap clustered by match.

Run:
    python src/fase3/models/m51_hierarchical_body_part_xg.py
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from m4_local_logistic_xg import (
    ROOT,
    read_shots,
    internal_split,
)

from m41_hierarchical_xg import (
    fit_global_deltas,
    predict_hierarchical,
)

from m5_body_part_xg import (
    BodyPartXG,
    attach_body_parts,
)


# ============================================================
# PATHS
# ============================================================

TRAIN_FILE = (
    ROOT / "data/processed/modeling"
    / "premier_league_train.csv"
)

TEST_FILE = (
    ROOT / "data/processed/modeling"
    / "premier_league_test.csv"
)

SPATIAL_FILE = (
    ROOT / "data/processed/modeling"
    / "premier_league_spatial_shots.csv"
)

M5_METRICS_FILE = (
    ROOT / "results/m5_body_part"
    / "m5_metrics.json"
)

M5_PREDICTIONS_FILE = (
    ROOT / "results/m5_body_part"
    / "m5_predictions.csv"
)

OUTPUT = (
    ROOT / "results/m51_hierarchical_body_part"
)


# ============================================================
# CONFIGURATION
# ============================================================

GLOBAL_LAMBDAS = [3.0, 10.0, 30.0]
LOCAL_LAMBDAS = [3.0, 10.0, 30.0]
BANDWIDTHS = [3.0, 5.0, 8.0]

# Chronological OOF:
# warmup about 20% of shots, then 4 future blocks.
OOF_WARMUP_FRACTION = 0.20
OOF_FOLDS = 4

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

EPS = 1e-12


# ============================================================
# HELPERS
# ============================================================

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


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8"
    ) as file:
        return json.load(file)


def target(records):
    return np.asarray(
        [r["goal"] for r in records],
        dtype=int,
    )


def logit(p):
    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1 - EPS,
    )

    return np.log(p / (1 - p))


def loss_vector(y, p):
    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1 - EPS,
    )

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def evaluate(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    return {
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "goals_minus_xg": float(
            y.sum() - p.sum()
        ),
        "brier": float(
            np.mean((y - p) ** 2)
        ),
        "log_loss": float(
            loss_vector(y, p).mean()
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


# ============================================================
# LOAD SPATIAL CACHE
# ============================================================

def attach_coordinates(train, test):
    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing spatial cache: {SPATIAL_FILE}"
        )

    records = {
        r["event_id"]: r
        for r in train + test
    }

    found = set()

    with SPATIAL_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            eid = int(row["event_id"])

            if eid not in records:
                continue

            if eid in found:
                raise ValueError(
                    f"Duplicate spatial event: {eid}"
                )

            found.add(eid)

            record = records[eid]

            record["x_m"] = float(row["x_m"])
            record["y_m"] = float(row["y_m"])
            record["player_name"] = row.get(
                "player_name", ""
            )

    if found != set(records):
        raise ValueError(
            f"Missing coordinates for "
            f"{len(set(records) - found)} shots"
        )

    for r in records.values():
        if not (
            np.isfinite(r["x_m"])
            and np.isfinite(r["y_m"])
            and 0 <= r["x_m"] <= 105
            and 0 <= r["y_m"] <= 68
        ):
            raise ValueError(
                f"Invalid coordinates: {r['event_id']}"
            )


# ============================================================
# M5 CONFIGURATION
# ============================================================

def selected_m5_c():
    metadata = read_json(
        M5_METRICS_FILE
    )

    return float(
        metadata["selected_c"]
    )


# ============================================================
# CHRONOLOGICAL M5 OOF
# ============================================================

def chronological_m5_oof(records, c):
    """
    Return M5 predictions for historical shots.

    A shot is predicted only by a model fitted using
    matches occurring strictly before its kickoff.

    All matches sharing the same kickoff stay in
    the same chronological block.

    Warmup records have NaN historical predictions.
    """

    n = len(records)

    if n < 100:
        raise ValueError(
            "Too few shots to construct historical OOF."
        )

    # Group by kickoff to preserve temporal order
    # and avoid splitting simultaneous matches.
    indices_by_date = defaultdict(list)

    for i, record in enumerate(records):
        indices_by_date[
            record["date"]
        ].append(i)

    dates = sorted(
        indices_by_date
    )

    warmup_target = max(
        100,
        int(n * OOF_WARMUP_FRACTION),
    )

    accumulated = 0
    warmup_dates = 0

    for date in dates:
        accumulated += len(
            indices_by_date[date]
        )

        warmup_dates += 1

        if accumulated >= warmup_target:
            break

    if (
        warmup_dates >= len(dates)
        or len(dates) - warmup_dates < OOF_FOLDS
    ):
        raise ValueError(
            "Not enough distinct dates for OOF."
        )

    remaining_dates = dates[
        warmup_dates:
    ]

    folds = np.array_split(
        np.asarray(
            remaining_dates,
            dtype=object,
        ),
        OOF_FOLDS,
    )

    oof = np.full(
        n,
        np.nan,
        dtype=float,
    )

    fold_id = np.full(
        n,
        -1,
        dtype=int,
    )

    fold_report = []

    for k, validation_dates in enumerate(
        folds, start=1
    ):
        validation_dates = list(
            validation_dates
        )

        first_validation_date = min(
            validation_dates
        )

        train_indices = [
            i
            for i, r in enumerate(records)
            if r["date"] < first_validation_date
        ]

        validation_indices = [
            i
            for date in validation_dates
            for i in indices_by_date[date]
        ]

        fold_train = [
            records[i]
            for i in train_indices
        ]

        fold_validation = [
            records[i]
            for i in validation_indices
        ]

        if (
            max(r["date"] for r in fold_train)
            >= min(
                r["date"] for r in fold_validation
            )
        ):
            raise ValueError(
                "Chronological leakage in OOF."
            )

        train_matches = {
            r["match_id"]
            for r in fold_train
        }

        validation_matches = {
            r["match_id"]
            for r in fold_validation
        }

        if train_matches & validation_matches:
            raise ValueError(
                "Match leakage in OOF."
            )

        model = BodyPartXG(c).fit(
            fold_train
        )

        probabilities = model.predict(
            fold_validation
        )

        for i, p in zip(
            validation_indices,
            probabilities,
        ):
            if np.isfinite(oof[i]):
                raise ValueError(
                    "Duplicate OOF prediction."
                )

            oof[i] = float(p)
            fold_id[i] = k

        y = target(
            fold_validation
        )

        metrics = evaluate(
            y, probabilities
        )

        fold_report.append({
            "fold": k,
            "train_shots": len(
                fold_train
            ),
            "validation_shots": len(
                fold_validation
            ),
            "validation_first_date": str(
                first_validation_date
            ),
            "brier": metrics["brier"],
            "log_loss": metrics["log_loss"],
            "goals": metrics["goals"],
            "xg": metrics["xg"],
        })

    if not np.isfinite(oof).any():
        raise ValueError(
            "No valid historical OOF predictions."
        )

    return oof, fold_id, fold_report


# ============================================================
# HISTORICAL PLAYER DATA
# ============================================================

def build_player_histories(records, oof):
    """
    For each player:
        x_m, y_m, is_goal, chronological_M5_xG

    Only records with finite historical OOF xG
    enter the history.
    """

    histories = defaultdict(list)

    for record, p in zip(
        records,
        oof,
    ):
        if not np.isfinite(p):
            continue

        pid = record["player_id"]

        if pid is None:
            continue

        histories[pid].append([
            float(record["x_m"]),
            float(record["y_m"]),
            float(record["goal"]),
            float(p),
        ])

    return {
        pid: np.asarray(
            values,
            dtype=float,
        )
        for pid, values in histories.items()
    }


# ============================================================
# HIERARCHICAL PREDICTION
# ============================================================

def predict_m51(
    records,
    m5_predictions,
    histories,
    global_lambda,
    bandwidth,
    local_lambda,
):
    global_deltas = fit_global_deltas(
        histories,
        global_lambda,
    )

    probabilities, details = predict_hierarchical(
        records,
        m5_predictions,
        histories,
        global_deltas,
        bandwidth,
        local_lambda,
    )

    return (
        np.asarray(
            probabilities,
            dtype=float,
        ),
        details,
        global_deltas,
    )


# ============================================================
# INTERNAL TEMPORAL VALIDATION
# ============================================================

def validate(train, c):
    internal_train, validation = internal_split(
        train
    )

    print(
        f"Internal training: {len(internal_train)}"
    )
    print(
        f"Validation: {len(validation)}"
    )

    if (
        max(r["date"] for r in internal_train)
        >= min(r["date"] for r in validation)
    ):
        raise ValueError(
            "Internal temporal split error."
        )

    # Chronological M5 history is constructed ONLY
    # from internal training shots.
    oof, _, oof_report = chronological_m5_oof(
        internal_train,
        c,
    )

    histories = build_player_histories(
        internal_train,
        oof,
    )

    m5 = BodyPartXG(c).fit(
        internal_train
    )

    baseline = m5.predict(
        validation
    )

    y = target(validation)

    base_metrics = evaluate(
        y, baseline
    )

    rows = [{
        "model": "M5",
        "global_lambda": "",
        "local_lambda": "",
        "bandwidth_m": "",
        **base_metrics,
    }]

    # Reuse global offsets across spatial configurations.
    for global_lambda in GLOBAL_LAMBDAS:
        global_deltas = fit_global_deltas(
            histories,
            global_lambda,
        )

        for bandwidth in BANDWIDTHS:
            for local_lambda in LOCAL_LAMBDAS:

                predictions, _ = predict_hierarchical(
                    validation,
                    baseline,
                    histories,
                    global_deltas,
                    bandwidth,
                    local_lambda,
                )

                metrics = evaluate(
                    y, predictions
                )

                rows.append({
                    "model": "M5.1",
                    "global_lambda": global_lambda,
                    "local_lambda": local_lambda,
                    "bandwidth_m": bandwidth,
                    **metrics,
                })

                print(
                    f"Global={global_lambda:>5.1f} "
                    f"Local={local_lambda:>5.1f} "
                    f"BW={bandwidth:>4.1f}m "
                    f"Brier={metrics['brier']:.6f} "
                    f"LogLoss={metrics['log_loss']:.6f}"
                )

    best_personalized = min(
        (
            row for row in rows
            if row["model"] == "M5.1"
        ),
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    selected = min(
        rows,
        key=lambda r: (
            round(r["brier"], 12),
            r["model"] != "M5",
            r["log_loss"],
        ),
    )

    return {
        "internal_train_shots": len(
            internal_train
        ),
        "validation_shots": len(
            validation
        ),
        "oof_shots": int(
            np.isfinite(oof).sum()
        ),
        "oof_fold_report": oof_report,
        "baseline": rows[0],
        "best_personalized": best_personalized,
        "selected": selected,
        "rows": rows,
    }


# ============================================================
# TEST BOOTSTRAP BY MATCH
# ============================================================

def paired_bootstrap(
    records,
    y,
    baseline,
    candidate,
):
    grouped = defaultdict(list)

    for i, record in enumerate(records):
        grouped[
            record["match_id"]
        ].append(i)

    brier_diff = (
        (y - candidate) ** 2
        - (y - baseline) ** 2
    )

    log_diff = (
        loss_vector(y, candidate)
        - loss_vector(y, baseline)
    )

    match_rows = np.asarray([
        [
            len(indices),
            float(
                brier_diff[indices].sum()
            ),
            float(
                log_diff[indices].sum()
            ),
        ]
        for _, indices in sorted(
            grouped.items()
        )
    ])

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    samples = rng.integers(
        0,
        len(match_rows),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(match_rows),
        ),
    )

    totals = match_rows[
        samples
    ].sum(axis=1)

    delta_brier = (
        totals[:, 1]
        / totals[:, 0]
    )

    delta_log = (
        totals[:, 2]
        / totals[:, 0]
    )

    return {
        "delta_brier": float(
            brier_diff.mean()
        ),
        "brier_ci95": [
            float(np.percentile(
                delta_brier, 2.5
            )),
            float(np.percentile(
                delta_brier, 97.5
            )),
        ],
        "delta_log_loss": float(
            log_diff.mean()
        ),
        "log_loss_ci95": [
            float(np.percentile(
                delta_log, 2.5
            )),
            float(np.percentile(
                delta_log, 97.5
            )),
        ],
        "matches": len(grouped),
    }


# ============================================================
# CHECK AGAINST SAVED OFFICIAL M5
# ============================================================

def verify_m5_predictions(test, predictions):
    """
    Ensure M5 baseline matches the previously
    evaluated and saved official M5 predictions.
    """

    if not M5_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            M5_PREDICTIONS_FILE
        )

    saved = {}

    with M5_PREDICTIONS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            eid = int(row["event_id"])

            if eid in saved:
                raise ValueError(
                    f"Duplicate M5 event: {eid}"
                )

            saved[eid] = float(
                row["xg_m5"]
            )

    expected = {
        r["event_id"]
        for r in test
    }

    if set(saved) != expected:
        raise ValueError(
            "Saved M5 predictions do not match test IDs."
        )

    differences = [
        abs(
            saved[r["event_id"]] - p
        )
        for r, p in zip(
            test, predictions
        )
    ]

    largest = max(
        differences
    )

    print(
        f"Maximum deviation from saved M5: "
        f"{largest:.10f}"
    )

    if largest > 1e-5:
        raise ValueError(
            "Current M5 predictions differ from "
            "the original M5 official test results."
        )


# ============================================================
# CALIBRATION BY BODY PART
# ============================================================

def calibration_by_body_part(
    records,
    p5,
    p51,
):
    rows = []

    for body_part in (
        "right_foot",
        "left_foot",
        "head_or_other",
    ):
        indices = [
            i for i, r in enumerate(records)
            if r["body_part"] == body_part
        ]

        if not indices:
            continue

        y = target([
            records[i] for i in indices
        ])

        for model, p in (
            ("M5", p5),
            ("M5.1", p51),
        ):
            metrics = evaluate(
                y, p[indices]
            )

            rows.append({
                "body_part": body_part,
                "model": model,
                **metrics,
            })

    return rows


# ============================================================
# PLAYER-LEVEL DIAGNOSTICS
# ============================================================

def summarize_players(
    test,
    p5,
    p51,
    details,
):
    grouped = defaultdict(list)

    for i, record in enumerate(test):
        grouped[
            record["player_id"]
        ].append(i)

    rows = []

    for pid, indices in grouped.items():
        subset = [
            test[i]
            for i in indices
        ]

        y = target(
            subset
        )

        names = [
            r.get("player_name", "")
            for r in subset
            if r.get("player_name", "")
        ]

        baseline = evaluate(
            y,
            p5[indices],
        )

        personalized = evaluate(
            y,
            p51[indices],
        )

        rows.append({
            "player_id": (
                pid if pid is not None
                else ""
            ),
            "player_name": (
                names[0] if names
                else ""
            ),
            "historical_oof_shots": max(
                details[i]["historical_oof_shots"]
                for i in indices
            ),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m5_xg": baseline["xg"],
            "m51_xg": personalized["xg"],
            "m5_brier": baseline["brier"],
            "m51_brier": personalized["brier"],
            "delta_brier": (
                personalized["brier"]
                - baseline["brier"]
            ),
            "mean_global_delta": float(
                np.mean([
                    details[i]["global_delta"]
                    for i in indices
                ])
            ),
            "mean_local_delta": float(
                np.mean([
                    details[i]["local_delta"]
                    for i in indices
                ])
            ),
            "mean_local_weight": float(
                np.mean([
                    details[i]["local_weight"]
                    for i in indices
                ])
            ),
        })

    return sorted(
        rows,
        key=lambda r: -r["test_shots"],
    )


# ============================================================
# HISTORICAL OOF REPORT
# ============================================================

def historical_oof_rows(
    train,
    oof,
    fold_ids,
):
    rows = []

    for record, p, fold in zip(
        train,
        oof,
        fold_ids,
    ):
        rows.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": record["player_id"],
            "match_date_utc": str(
                record["date"]
            ),
            "body_part": record["body_part"],
            "is_goal": record["goal"],
            "oof_fold": (
                int(fold)
                if fold >= 0 else ""
            ),
            "m5_oof_xg": (
                float(p)
                if np.isfinite(p)
                else ""
            ),
            "used_for_player_history": int(
                np.isfinite(p)
                and record["player_id"] is not None
            ),
        })

    return rows


# ============================================================
# REPORT
# ============================================================

def generate_report(
    validation,
    train,
    test,
    oof,
    metrics,
    comparison,
    calibration,
    player_rows,
    parameters,
    c,
):
    available = np.isfinite(oof)

    historical_y = target(
        [
            record
            for record, usable in zip(
                train, available
            )
            if usable
        ]
    )

    historical_xg = oof[
        available
    ]

    historical_goals = int(
        historical_y.sum()
    )

    lines = [
        "===== M5.1 HIERARCHICAL BODY-PART XG =====",
        "",
        f"Official train shots: {len(train)}",
        f"Official test shots: {len(test)}",
        f"M5 regularization C: {c}",
        "",
        "===== HISTORICAL CHRONOLOGICAL M5 OOF =====",
        "",
        f"Usable historical shots: "
        f"{int(available.sum())}",
        f"Historical goals: {historical_goals}",
        f"Historical M5 xG: "
        f"{historical_xg.sum():.3f}",
        f"Goals - M5 xG: "
        f"{historical_goals - historical_xg.sum():+.3f}",
        "",
        "===== INTERNAL TEMPORAL VALIDATION =====",
        "",
        f"Internal training shots: "
        f"{validation['internal_train_shots']}",
        f"Validation shots: "
        f"{validation['validation_shots']}",
        f"Usable internal OOF shots: "
        f"{validation['oof_shots']}",
        "",
        "Model | Global lambda | Local lambda | "
        "Bandwidth | Brier | Log Loss",
    ]

    for row in validation["rows"]:
        lines.append(
            f"{row['model']:5} | "
            f"{str(row['global_lambda']):>13} | "
            f"{str(row['local_lambda']):>12} | "
            f"{str(row['bandwidth_m']):>9} | "
            f"{row['brier']:.6f} | "
            f"{row['log_loss']:.6f}"
        )

    lines.extend([
        "",
        f"Selected model: "
        f"{validation['selected']['model']}",
        f"Best experimental M5.1 Brier: "
        f"{parameters['brier']:.6f}",
        f"M5 baseline Brier: "
        f"{validation['baseline']['brier']:.6f}",
        "",
        "Best personalized configuration:",
        f"  Global lambda: "
        f"{parameters['global_lambda']}",
        f"  Local lambda: "
        f"{parameters['local_lambda']}",
        f"  Bandwidth: "
        f"{parameters['bandwidth_m']} m",
        "",
        "===== OFFICIAL TEST =====",
        "",
        "Model | Brier | Log Loss | AUC | xG | Goals",
    ])

    for name, result in metrics.items():
        lines.append(
            f"{name:5} | "
            f"{result['brier']:.6f} | "
            f"{result['log_loss']:.6f} | "
            f"{result['auc']:.6f} | "
            f"{result['xg']:.3f} | "
            f"{result['goals']}"
        )

    lines.extend([
        "",
        "===== PAIRED BOOTSTRAP =====",
        "",
        f"Delta Brier M5.1-M5: "
        f"{comparison['delta_brier']:+.8f}",
        f"Brier CI95: {comparison['brier_ci95']}",
        f"Delta Log Loss M5.1-M5: "
        f"{comparison['delta_log_loss']:+.8f}",
        f"Log Loss CI95: "
        f"{comparison['log_loss_ci95']}",
        "",
        "Negative differences favor M5.1.",
        "",
        "===== TEST CALIBRATION BY BODY PART =====",
        "",
        "Part | Model | Shots | Goals | xG | G-xG",
    ])

    for row in calibration:
        lines.append(
            f"{row['body_part']:15} "
            f"{row['model']:5} "
            f"{row['shots']:5} "
            f"{row['goals']:5} "
            f"{row['xg']:7.2f} "
            f"{row['goals_minus_xg']:+8.2f}"
        )

    lines.extend([
        "",
        "===== PLAYERS WITH MOST TEST SHOTS =====",
        "",
        "Player | History | Shots | Goals | "
        "M5 xG | M5.1 xG | Delta Brier",
    ])

    for row in player_rows[:20]:
        lines.append(
            f"{row['player_name'][:22]:22} "
            f"{row['historical_oof_shots']:>7} "
            f"{row['test_shots']:>5} "
            f"{row['test_goals']:>5} "
            f"{row['m5_xg']:>7.2f} "
            f"{row['m51_xg']:>8.2f} "
            f"{row['delta_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== METHODOLOGY =====",
        "",
        "1. M5 models distance, angle and body part.",
        "2. Historical OOF M5 uses earlier kickoffs only.",
        "3. Global player correction is regularized.",
        "4. Local correction adds spatial evidence.",
        "5. More historical shots do not automatically",
        "   reduce a player's probability.",
        "6. Validation selects between M5 and M5.1.",
        "7. Experimental M5.1 is always evaluated,",
        "   even when M5 wins validation.",
        "8. Test outcomes are not used in training.",
        "9. Historical OOF uses the previously selected",
        "   M5 C value, so this is not fully nested CV.",
        "10. The official test was inspected previously;",
        "    treat this as an exploratory comparison.",
        "11. The model omits goalkeeper/defender context.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "m51_report.txt").write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M5.1 HIERARCHICAL BODY-PART XG =====")

    train = read_shots(
        TRAIN_FILE
    )

    test = read_shots(
        TEST_FILE
    )

    if len(train) != 6585 or len(test) != 2216:
        raise ValueError(
            "Official dataset size mismatch."
        )

    train_ids = {
        r["event_id"] for r in train
    }

    test_ids = {
        r["event_id"] for r in test
    }

    if train_ids & test_ids:
        raise ValueError(
            "Train/test event leakage."
        )

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError(
            "Train/test match leakage."
        )

    if (
        max(r["date"] for r in train)
        >= min(r["date"] for r in test)
    ):
        raise ValueError(
            "Chronological train/test overlap."
        )

    attach_body_parts(
        train,
        test,
    )

    attach_coordinates(
        train,
        test,
    )

    c = selected_m5_c()

    print(
        f"M5 baseline C: {c}"
    )

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\n===== INTERNAL VALIDATION =====")

    validation = validate(
        train,
        c,
    )

    save_csv(
        OUTPUT / "m51_validation.csv",
        validation["rows"],
    )

    parameters = validation[
        "best_personalized"
    ]

    # --------------------------------------------------------
    # FULL HISTORICAL M5 OOF
    # --------------------------------------------------------

    print("\n===== FULL HISTORICAL M5 OOF =====")

    oof, fold_ids, fold_report = (
        chronological_m5_oof(
            train,
            c,
        )
    )

    save_csv(
        OUTPUT / "m51_historical_oof.csv",
        historical_oof_rows(
            train,
            oof,
            fold_ids,
        ),
    )

    save_csv(
        OUTPUT / "m51_oof_folds.csv",
        fold_report,
    )

    histories = build_player_histories(
        train,
        oof,
    )

    print(
        f"Usable historical shots: "
        f"{int(np.isfinite(oof).sum())}"
    )

    print(
        f"Players with historical OOF: "
        f"{len(histories)}"
    )

    # --------------------------------------------------------
    # OFFICIAL M5 BASELINE
    # --------------------------------------------------------

    print("\n===== OFFICIAL TEST =====")

    m5 = BodyPartXG(c).fit(
        train
    )

    p5 = np.asarray(
        m5.predict(test),
        dtype=float,
    )

    verify_m5_predictions(
        test,
        p5,
    )

    # --------------------------------------------------------
    # EXPERIMENTAL M5.1
    # --------------------------------------------------------

    p51, details, global_deltas = (
        predict_m51(
            test,
            p5,
            histories,
            float(
                parameters["global_lambda"]
            ),
            float(
                parameters["bandwidth_m"]
            ),
            float(
                parameters["local_lambda"]
            ),
        )
    )

    if (
        not np.isfinite(p51).all()
        or np.any(p51 < 0)
        or np.any(p51 > 1)
    ):
        raise ValueError(
            "Invalid M5.1 probabilities."
        )

    y = target(test)

    metrics = {
        "M5": evaluate(
            y, p5
        ),
        "M5.1": evaluate(
            y, p51
        ),
    }

    comparison = paired_bootstrap(
        test,
        y,
        p5,
        p51,
    )

    calibration = calibration_by_body_part(
        test,
        p5,
        p51,
    )

    player_rows = summarize_players(
        test,
        p5,
        p51,
        details,
    )

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    rows = []

    for i, record in enumerate(test):
        rows.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": record["player_id"],
            "player_name": record.get(
                "player_name", ""
            ),
            "match_date_utc": str(
                record["date"]
            ),
            "x_m": record["x_m"],
            "y_m": record["y_m"],
            "body_part": record["body_part"],
            "distance_to_goal_m": record["distance"],
            "shot_angle_deg": record["angle"],
            "is_goal": record["goal"],
            "xg_m5": float(p5[i]),
            "xg_m51": float(p51[i]),
            **details[i],
        })

    save_csv(
        OUTPUT / "m51_predictions.csv",
        rows,
    )

    save_csv(
        OUTPUT / "m51_players.csv",
        player_rows,
    )

    save_csv(
        OUTPUT / "m51_body_part_calibration.csv",
        calibration,
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    results = {
        "model": "M5.1 hierarchical body-part xG",
        "m5_c": c,
        "internal_validation": {
            "internal_train_shots": validation[
                "internal_train_shots"
            ],
            "validation_shots": validation[
                "validation_shots"
            ],
            "oof_shots": validation[
                "oof_shots"
            ],
            "baseline": validation[
                "baseline"
            ],
            "best_personalized": parameters,
            "selected": validation[
                "selected"
            ],
        },
        "selected_configuration": {
            "model": validation[
                "selected"
            ]["model"],
            "m5_c": c,
            "global_lambda": float(
                parameters["global_lambda"]
            ),
            "local_lambda": float(
                parameters["local_lambda"]
            ),
            "bandwidth_m": float(
                parameters["bandwidth_m"]
            ),
        },
        "historical_oof": {
            "usable_shots": int(
                np.isfinite(oof).sum()
            ),
            "players": len(histories),
            "folds": fold_report,
        },
        "official_test_metrics": metrics,
        "paired_bootstrap": comparison,
    }

    (OUTPUT / "m51_metrics.json").write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    generate_report(
        validation,
        train,
        test,
        oof,
        metrics,
        comparison,
        calibration,
        player_rows,
        parameters,
        c,
    )

    print("\n===== GENERATED FILES =====")

    for path in sorted(
        OUTPUT.iterdir()
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
