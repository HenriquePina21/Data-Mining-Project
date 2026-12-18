
"""
M4.1 - HIERARCHICAL PLAYER XG

Experimental model:
    logit(p) = logit(M1)
             + global_player_delta
             + local_player_delta(x, y)

Global correction:
    All usable historical shots from the player,
    normalized by chronological OOF geometric xG.

Local correction:
    Additional weighted logistic correction using
    nearby shots, after accounting for the global
    player correction.

Both corrections use L2 regularization.

Methodology:
    - Official chronological train/test maintained
    - Temporal internal validation
    - Historical geometric xG is chronological OOF
    - Hyperparameters never selected on official test
    - Compare same official test shots against M1/M2/M4
    - Missing player history falls back to M1
    - No fixed pitch zones

Run:
    python src/fase3/models/m41_hierarchical_xg.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from m4_local_logistic_xg import (
    ROOT,
    read_shots,
    train_m1,
    predict_m1,
    internal_split,
    historical_oof_xg,
    build_histories,
    logit,
    sigmoid,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

TRAIN_FILE = DATA / "modeling/premier_league_train.csv"
TEST_FILE = DATA / "modeling/premier_league_test.csv"
SPATIAL_FILE = DATA / "modeling/premier_league_spatial_shots.csv"

OOF_FILE = RESULTS / "m4_local_logistic/m4_historical_oof.csv"

BASELINE_FILES = {
    "M1": RESULTS / "m1_predictions.csv",
    "M2": RESULTS / "m2_all_players/m2_predictions.csv",
    "M4": RESULTS / "m4_local_logistic/m4_predictions.csv",
}

OUTPUT = RESULTS / "m41_hierarchical"

BANDWIDTHS = [3.0, 5.0, 8.0]
GLOBAL_LAMBDAS = [3.0, 10.0, 30.0]
LOCAL_LAMBDAS = [1.0, 5.0, 20.0]

EXPECTED_TEST_SHOTS = 2216
EPS = 1e-12
RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 2000


# ============================================================
# FILE HELPERS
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


def attach_spatial_cache(train, test):
    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing spatial cache: {SPATIAL_FILE}. "
            "Run M4 first."
        )

    records = {
        r["event_id"]: r for r in train + test
    }

    found = set()

    with SPATIAL_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            eid = int(row["event_id"])

            if eid not in records:
                continue

            if eid in found:
                raise ValueError(f"Duplicate event: {eid}")

            found.add(eid)
            r = records[eid]

            r["x_m"] = float(row["x_m"])
            r["y_m"] = float(row["y_m"])
            r["player_name"] = row.get(
                "player_name", ""
            )

    if found != set(records):
        raise ValueError(
            f"Missing spatial records: "
            f"{len(set(records) - found)}"
        )

    for r in records.values():
        if not np.isfinite([
            r["x_m"], r["y_m"]
        ]).all():
            raise ValueError(
                f"Invalid coordinates: {r['event_id']}"
            )


def load_final_oof(train):
    if not OOF_FILE.exists():
        raise FileNotFoundError(OOF_FILE)

    values = {}

    with OOF_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            eid = int(row["event_id"])

            if eid in values:
                raise ValueError(
                    f"Duplicate historical event: {eid}"
                )

            raw = row["geometric_oof_xg"]
            values[eid] = (
                float(raw) if raw.strip() else np.nan
            )

    if set(values) != {
        r["event_id"] for r in train
    }:
        raise ValueError(
            "OOF data does not match official train."
        )

    return np.asarray(
        [values[r["event_id"]] for r in train],
        dtype=float,
    )


def load_saved_predictions(test, path, candidates):
    if not path.exists():
        raise FileNotFoundError(path)

    saved = {}

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        column = next(
            (
                c for c in candidates
                if c in (reader.fieldnames or [])
            ),
            None,
        )

        if column is None:
            raise ValueError(
                f"No prediction column in {path}"
            )

        for row in reader:
            eid = int(row["event_id"])

            if eid in saved:
                raise ValueError(
                    f"Duplicate prediction event: {eid}"
                )

            saved[eid] = (
                int(row["match_id"]),
                int(row["is_goal"]),
                float(row[column]),
            )

    expected = {r["event_id"] for r in test}

    if set(saved) != expected:
        raise ValueError(
            f"Prediction IDs do not match test: {path}"
        )

    predictions = []

    for r in test:
        match_id, goal, probability = saved[
            r["event_id"]
        ]

        if (
            match_id != r["match_id"]
            or goal != r["goal"]
        ):
            raise ValueError(
                f"Prediction alignment error: {path}"
            )

        if (
            not np.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                f"Invalid probability: {path}"
            )

        predictions.append(probability)

    return np.asarray(predictions, dtype=float)


# ============================================================
# FIT ONE REGULARIZED LOGISTIC OFFSET
# ============================================================

def fit_offset(y, base_logits, weights, lam):
    """
    Minimize weighted logistic negative log-likelihood
    plus lambda * delta^2 / 2.

    delta=0 means no correction.

    Weights represent relevant evidence, not penalties
    for the total number of shots.
    """

    if lam <= 0:
        raise ValueError("Lambda must be positive")

    if len(y) == 0:
        return 0.0

    if float(np.sum(weights)) < 1e-12:
        return 0.0

    delta = 0.0

    for _ in range(60):
        p = sigmoid(base_logits + delta)

        gradient = (
            np.dot(weights, p - y)
            + lam * delta
        )

        hessian = (
            np.dot(weights, p * (1 - p))
            + lam
        )

        step = float(np.clip(
            gradient / hessian,
            -2.0,
            2.0,
        ))

        delta -= step

        if abs(step) < 1e-9:
            break

    return float(delta)


# ============================================================
# GLOBAL PLAYER CORRECTION
# ============================================================

def fit_global_deltas(histories, global_lambda):
    """
    Fit one correction for each player using ALL
    usable historical OOF shots.

    A player with one converted shot is strongly
    shrunk toward delta=0 because the amount of
    information is small relative to regularization.
    """

    deltas = {}

    for pid, history in histories.items():
        y = history[:, 2]
        historical_xg = history[:, 3]

        deltas[pid] = fit_offset(
            y,
            logit(historical_xg),
            np.ones(len(history)),
            global_lambda,
        )

    return deltas


# ============================================================
# GLOBAL + LOCAL PREDICTION
# ============================================================

def predict_hierarchical(
    records,
    base_predictions,
    histories,
    global_deltas,
    bandwidth,
    local_lambda,
):
    """
    Local correction is fitted on top of the player's
    global offset.

    This avoids treating all global finishing ability
    as if it were an additional local advantage.
    """

    probabilities = np.asarray(
        base_predictions, dtype=float
    ).copy()

    details = []

    for i, shot in enumerate(records):
        pid = shot["player_id"]

        global_delta = float(
            global_deltas.get(pid, 0.0)
        )

        history = histories.get(pid)

        local_delta = 0.0
        local_weight = 0.0
        local_goals = 0.0
        local_xg = 0.0
        effective_n = 0.0
        historical_count = 0

        if history is not None and len(history):
            historical_count = len(history)

            dx = history[:, 0] - shot["x_m"]
            dy = history[:, 1] - shot["y_m"]

            distances_squared = dx ** 2 + dy ** 2

            weights = np.exp(
                -distances_squared
                / (2 * bandwidth ** 2)
            )

            local_weight = float(weights.sum())

            squared_weight_sum = float(
                np.dot(weights, weights)
            )

            if squared_weight_sum > 1e-12:
                effective_n = (
                    local_weight ** 2
                    / squared_weight_sum
                )

            local_goals = float(
                np.dot(weights, history[:, 2])
            )

            local_xg = float(
                np.dot(weights, history[:, 3])
            )

            historical_logits = (
                logit(history[:, 3])
                + global_delta
            )

            local_delta = fit_offset(
                history[:, 2],
                historical_logits,
                weights,
                local_lambda,
            )

        probabilities[i] = float(
            sigmoid(
                logit(base_predictions[i])
                + global_delta
                + local_delta
            )
        )

        details.append({
            "historical_oof_shots": historical_count,
            "local_weight": local_weight,
            "effective_n": effective_n,
            "local_goals": local_goals,
            "local_oof_xg": local_xg,
            "global_delta": global_delta,
            "local_delta": local_delta,
            "total_delta": (
                global_delta + local_delta
            ),
        })

    return probabilities, details


# ============================================================
# METRICS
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
        "shots": int(len(y)),
        "goals": int(y.sum()),
        "xg": float(p.sum()),
        "brier": float(
            np.mean((y - p) ** 2)
        ),
        "log_loss": float(
            np.mean(log_loss_vector(y, p))
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


# ============================================================
# TEMPORAL VALIDATION
# ============================================================

def tune_parameters(train):
    internal_train, validation = internal_split(
        train
    )

    print(
        f"Internal training: {len(internal_train)}"
    )
    print(
        f"Internal validation: {len(validation)}"
    )

    # OOF xG only from internal training dates.
    historical_oof, _, valid = historical_oof_xg(
        internal_train
    )

    histories = build_histories(
        internal_train,
        historical_oof,
    )

    geometric_model = train_m1(
        internal_train
    )

    baseline = predict_m1(
        geometric_model,
        validation,
    )

    y = np.asarray([
        r["goal"] for r in validation
    ], dtype=int)

    base_metrics = evaluate(y, baseline)

    rows = [{
        "model": "M1",
        "bandwidth_m": "",
        "global_lambda": "",
        "local_lambda": "",
        "brier": base_metrics["brier"],
        "log_loss": base_metrics["log_loss"],
        "xg": base_metrics["xg"],
        "goals": base_metrics["goals"],
    }]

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

                result = evaluate(y, predictions)

                rows.append({
                    "model": "M4.1",
                    "bandwidth_m": bandwidth,
                    "global_lambda": global_lambda,
                    "local_lambda": local_lambda,
                    "brier": result["brier"],
                    "log_loss": result["log_loss"],
                    "xg": result["xg"],
                    "goals": result["goals"],
                })

                print(
                    f"Global={global_lambda:>5.1f} "
                    f"Bandwidth={bandwidth:>4.1f} "
                    f"Local={local_lambda:>5.1f} "
                    f"Brier={result['brier']:.6f}"
                )

    # M1 fallback candidate prevents automatic selection
    # of a personalized model that is worse in validation.
    best = min(
        rows,
        key=lambda r: (
            round(r["brier"], 12),
            r["model"] != "M1",
            r["log_loss"],
        ),
    )

    best_personalized = min(
        (r for r in rows if r["model"] == "M4.1"),
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    return {
        "internal_train_shots": len(internal_train),
        "validation_shots": len(validation),
        "valid_internal_oof_shots": int(valid.sum()),
        "baseline": rows[0],
        "best": best,
        "best_personalized": best_personalized,
        "rows": rows,
    }


# ============================================================
# BOOTSTRAP BY MATCH
# ============================================================

def paired_bootstrap(records, y, base, candidate):
    grouped = defaultdict(list)

    for i, r in enumerate(records):
        grouped[r["match_id"]].append(i)

    brier_diff = (
        (y - candidate) ** 2
        - (y - base) ** 2
    )

    log_diff = (
        log_loss_vector(y, candidate)
        - log_loss_vector(y, base)
    )

    match_rows = np.asarray([
        [
            len(indices),
            float(brier_diff[indices].sum()),
            float(log_diff[indices].sum()),
        ]
        for _, indices in sorted(grouped.items())
    ])

    rng = np.random.default_rng(RANDOM_SEED)

    samples = rng.integers(
        0,
        len(match_rows),
        size=(
            BOOTSTRAP_ITERATIONS,
            len(match_rows),
        ),
    )

    totals = match_rows[samples].sum(axis=1)

    delta_brier = totals[:, 1] / totals[:, 0]
    delta_log = totals[:, 2] / totals[:, 0]

    return {
        "delta_brier": float(brier_diff.mean()),
        "brier_ci95": [
            float(np.percentile(delta_brier, 2.5)),
            float(np.percentile(delta_brier, 97.5)),
        ],
        "delta_log_loss": float(log_diff.mean()),
        "log_loss_ci95": [
            float(np.percentile(delta_log, 2.5)),
            float(np.percentile(delta_log, 97.5)),
        ],
    }


# ============================================================
# PER-PLAYER ANALYSIS
# ============================================================

def player_analysis(test, predictions, details):
    grouped = defaultdict(list)

    for i, r in enumerate(test):
        grouped[r["player_id"]].append(i)

    rows = []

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

        rows.append({
            "player_id": (
                pid if pid is not None else ""
            ),
            "player_name": names[0] if names else "",
            "historical_oof_shots": max(
                details[i]["historical_oof_shots"]
                for i in indices
            ),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m1_xg": scores["M1"]["xg"],
            "m2_xg": scores["M2"]["xg"],
            "m4_xg": scores["M4"]["xg"],
            "m41_xg": scores["M4.1"]["xg"],
            "m1_brier": scores["M1"]["brier"],
            "m2_brier": scores["M2"]["brier"],
            "m4_brier": scores["M4"]["brier"],
            "m41_brier": scores["M4.1"]["brier"],
            "m41_minus_m1_brier": (
                scores["M4.1"]["brier"]
                - scores["M1"]["brier"]
            ),
            "m41_minus_m2_brier": (
                scores["M4.1"]["brier"]
                - scores["M2"]["brier"]
            ),
            "m41_minus_m4_brier": (
                scores["M4.1"]["brier"]
                - scores["M4"]["brier"]
            ),
            "average_global_delta": float(
                np.mean([
                    details[i]["global_delta"]
                    for i in indices
                ])
            ),
            "average_local_delta": float(
                np.mean([
                    details[i]["local_delta"]
                    for i in indices
                ])
            ),
            "average_local_weight": float(
                np.mean([
                    details[i]["local_weight"]
                    for i in indices
                ])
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
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M4.1 HIERARCHICAL PLAYER XG =====")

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
        raise ValueError(
            "Train/test chronological overlap"
        )

    attach_spatial_cache(train, test)

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\n===== INTERNAL VALIDATION =====")

    tuning = tune_parameters(train)

    save_csv(
        OUTPUT / "m41_validation.csv",
        tuning["rows"],
    )

    best = tuning["best"]

    print("\nSelected configuration:")
    print(best)

    # --------------------------------------------------------
    # OFFICIAL BASELINES
    # --------------------------------------------------------

    p1 = load_saved_predictions(
        test,
        BASELINE_FILES["M1"],
        (
            "predicted_xg",
            "xg_m1",
            "predicted_probability",
        ),
    )

    p2 = load_saved_predictions(
        test,
        BASELINE_FILES["M2"],
        ("xg_m2",),
    )

    p4 = load_saved_predictions(
        test,
        BASELINE_FILES["M4"],
        ("xg_m4",),
    )

    # Consistency check for geometric M1.
    m1_model = train_m1(train)

    reconstructed_m1 = predict_m1(
        m1_model,
        test,
    )

    if np.max(
        np.abs(reconstructed_m1 - p1)
    ) > 1e-5:
        raise ValueError(
            "Official M1 and reconstructed M1 differ."
        )

    # --------------------------------------------------------
    # HISTORICAL PLAYER DATA
    # --------------------------------------------------------

    final_oof = load_final_oof(train)

    histories = build_histories(
        train,
        final_oof,
    )

    # Even if the fallback M1 wins validation,
    # evaluate the best experimental M4.1 candidate
    # separately, without presenting it as selected.
    parameters = tuning["best_personalized"]

    global_deltas = fit_global_deltas(
        histories,
        float(parameters["global_lambda"]),
    )

    # --------------------------------------------------------
    # FINAL EXPERIMENTAL M4.1
    # --------------------------------------------------------

    p41, details = predict_hierarchical(
        test,
        p1,
        histories,
        global_deltas,
        float(parameters["bandwidth_m"]),
        float(parameters["local_lambda"]),
    )

    y = np.asarray([
        r["goal"] for r in test
    ], dtype=int)

    predictions = {
        "M1": p1,
        "M2": p2,
        "M4": p4,
        "M4.1": p41,
    }

    evaluations = {
        name: evaluate(y, p)
        for name, p in predictions.items()
    }

    comparisons = {
        name: paired_bootstrap(
            test, y, p, p41
        )
        for name, p in predictions.items()
        if name != "M4.1"
    }

    # --------------------------------------------------------
    # OUTPUTS
    # --------------------------------------------------------

    shot_rows = []

    for i, r in enumerate(test):
        shot_rows.append({
            "event_id": r["event_id"],
            "match_id": r["match_id"],
            "player_id": (
                r["player_id"]
                if r["player_id"] is not None
                else ""
            ),
            "player_name": r["player_name"],
            "match_date_utc": r["date"].isoformat(),
            "x_m": r["x_m"],
            "y_m": r["y_m"],
            "distance_to_goal_m": r["distance"],
            "shot_angle_deg": r["angle"],
            "is_goal": r["goal"],
            **details[i],
            "xg_m1": p1[i],
            "xg_m2": p2[i],
            "xg_m4": p4[i],
            "xg_m41": p41[i],
        })

    save_csv(
        OUTPUT / "m41_predictions.csv",
        shot_rows,
    )

    players = player_analysis(
        test,
        predictions,
        details,
    )

    save_csv(
        OUTPUT / "m41_players.csv",
        players,
    )

    improved = {
        name: sum(
            r[f"m41_minus_{name.lower()}_brier"]
            < -1e-10
            for r in players
        )
        for name in ("M1", "M2", "M4")
    }

    result = {
        "model": "M4.1 hierarchical player xG",
        "test_shots": len(test),
        "test_players": len(players),
        "internal_validation": {
            "train_shots": tuning["internal_train_shots"],
            "validation_shots": tuning["validation_shots"],
            "valid_oof_shots": tuning[
                "valid_internal_oof_shots"
            ],
            "baseline": tuning["baseline"],
            "selected": best,
            "best_personalized": parameters,
        },
        "official_test_metrics": evaluations,
        "comparisons_M41_minus_baseline": comparisons,
        "players_improved": improved,
    }

    (OUTPUT / "m41_metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== M4.1 HIERARCHICAL PLAYER XG =====",
        "",
        f"Training shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Players: {len(players)}",
        f"Historical OOF shots: "
        f"{int(np.isfinite(final_oof).sum())}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Selected model: {best['model']}",
        f"Baseline M1 Brier: "
        f"{tuning['baseline']['brier']:.6f}",
        f"Best M4.1 validation Brier: "
        f"{parameters['brier']:.6f}",
        f"Global lambda: "
        f"{parameters['global_lambda']}",
        f"Local lambda: "
        f"{parameters['local_lambda']}",
        f"Spatial bandwidth: "
        f"{parameters['bandwidth_m']} m",
        "",
        "===== OFFICIAL TEST PERFORMANCE =====",
        "",
        "Model  | Brier    | Log Loss | AUC      | xG",
    ]

    for name, m in evaluations.items():
        lines.append(
            f"{name:6} | "
            f"{m['brier']:.6f} | "
            f"{m['log_loss']:.6f} | "
            f"{m['auc']:.6f} | "
            f"{m['xg']:.3f}"
        )

    lines.extend([
        "",
        f"Actual goals: {int(y.sum())}",
        "",
        "===== PAIRED MATCH BOOTSTRAP =====",
        "",
    ])

    for name, c in comparisons.items():
        lines.extend([
            f"M4.1 - {name}:",
            f"  Delta Brier: "
            f"{c['delta_brier']:+.8f}",
            f"  Brier CI95: {c['brier_ci95']}",
            f"  Delta Log Loss: "
            f"{c['delta_log_loss']:+.8f}",
            f"  Log Loss CI95: {c['log_loss_ci95']}",
            f"  Players improved: {improved[name]}",
            "",
        ])

    lines.extend([
        "===== TOP 20 PLAYERS BY TEST SHOTS =====",
        "",
        "Player | History | Shots | Goals | "
        "M1 xG | M2 xG | M4 xG | M4.1 xG | "
        "Delta Brier vs M1",
    ])

    for r in players[:20]:
        lines.append(
            f"{str(r['player_id']):>7} | "
            f"{r['historical_oof_shots']:>7} | "
            f"{r['test_shots']:>5} | "
            f"{r['test_goals']:>5} | "
            f"{r['m1_xg']:>5.2f} | "
            f"{r['m2_xg']:>5.2f} | "
            f"{r['m4_xg']:>5.2f} | "
            f"{r['m41_xg']:>7.2f} | "
            f"{r['m41_minus_m1_brier']:+.6f}"
        )

    lines.extend([
        "",
        "===== METHODOLOGY =====",
        "",
        "1. Geometric M1 remains the reference.",
        "2. Global player correction uses all usable",
        "   historical OOF shots, regardless of location.",
        "3. Local correction adjusts the global",
        "   estimate using spatially nearby shots.",
        "4. Both corrections are regularized.",
        "5. More shots do not automatically reduce xG.",
        "6. One successful shot has limited influence.",
        "7. Test outcomes are never used in fitting.",
        "8. Hyperparameters selected by temporal validation.",
        "9. If validation favors M1, the personalized",
        "   candidate is reported as experimental only.",
        "10. Test comparisons remain exploratory because",
        "    earlier M-model results were already inspected.",
        "11. The model still excludes body-part information.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "m41_report.txt").write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)

    print("\n===== OUTPUT FILES =====")
    for path in sorted(OUTPUT.iterdir()):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
