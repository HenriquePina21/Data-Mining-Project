
"""
M5 ABLATION STUDY

Compare:
    M5   = Geometry + body part
    M5-G = M5 + global player correction
    M5.1 = M5 + global + spatial correction

Also evaluate:
    M5-G matched = M5-G using the same global
                   lambda selected for M5.1.

This isolates the effect of spatial personalization.

Methodology:
    - Official chronological train/test split
    - Internal chronological validation
    - Hyperparameter selection on validation only
    - Same M5 baseline for all variants
    - Chronological M5 OOF player histories
    - Paired bootstrap by match on official test
    - Verification against saved M5/M5.1 predictions

Run:
    python src/fase3/compare_m5_ablation.py

Outputs:
    results/m5_ablation/
        ablation_report.txt
        ablation_metrics.json
        ablation_validation.csv
        ablation_predictions.csv
        ablation_players.csv
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score


# ============================================================
# PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

import sys

sys.path.insert(
    0,
    str(ROOT / "src" / "fase3" / "models"),
)

from m4_local_logistic_xg import (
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

from m51_hierarchical_body_part_xg import (
    attach_coordinates,
    chronological_m5_oof,
    build_player_histories,
    selected_m5_c,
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

M51_OOF_FILE = (
    ROOT / "results/m51_hierarchical_body_part"
    / "m51_historical_oof.csv"
)

M51_METRICS_FILE = (
    ROOT / "results/m51_hierarchical_body_part"
    / "m51_metrics.json"
)

M51_PREDICTIONS_FILE = (
    ROOT / "results/m51_hierarchical_body_part"
    / "m51_predictions.csv"
)

OUTPUT = (
    ROOT / "results/m5_ablation"
)


# ============================================================
# CONFIGURATION
# ============================================================

GLOBAL_LAMBDAS = [
    3.0,
    10.0,
    30.0,
]

LOCAL_LAMBDAS = [
    3.0,
    10.0,
    30.0,
]

BANDWIDTHS = [
    3.0,
    5.0,
    8.0,
]

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

EPS = 1e-12


# ============================================================
# UTILITIES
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


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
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
        1.0 - EPS,
    )

    return np.log(p / (1.0 - p))


def loss_vector(y, p):
    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1.0 - EPS,
    )

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def evaluate(y, probabilities):
    y = np.asarray(y, dtype=int)

    p = np.asarray(
        probabilities,
        dtype=float,
    )

    if (
        len(y) != len(p)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or np.any(p > 1)
    ):
        raise ValueError(
            "Invalid evaluation probabilities."
        )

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
            np.mean(loss_vector(y, p))
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


# ============================================================
# GLOBAL-ONLY MODEL
# ============================================================

def predict_global(
    records,
    baseline,
    global_deltas,
):
    """
    Global-only personalization:

        logit(M5-G) =
            logit(M5) + global_player_offset

    No spatial weighting is used.
    """

    baseline = np.asarray(
        baseline,
        dtype=float,
    )

    corrections = np.asarray([
        global_deltas.get(
            record["player_id"],
            0.0,
        )
        for record in records
    ])

    predictions = expit(
        logit(baseline) + corrections
    )

    return predictions, corrections


# ============================================================
# LOAD SAVED FULL M5 HISTORICAL OOF
# ============================================================

def load_final_oof(train):
    """
    Reuse M5.1's existing chronological OOF file.

    This guarantees that both personalized models
    use exactly the same historical observations.
    """

    if not M51_OOF_FILE.exists():
        raise FileNotFoundError(
            f"{M51_OOF_FILE}\n"
            "Execute M5.1 first."
        )

    saved = {}

    with M51_OOF_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            event_id = int(
                row["event_id"]
            )

            if event_id in saved:
                raise ValueError(
                    f"Duplicate OOF event: {event_id}"
                )

            raw = row["m5_oof_xg"]

            saved[event_id] = (
                float(raw)
                if raw.strip()
                else np.nan
            )

    train_ids = {
        record["event_id"]
        for record in train
    }

    if set(saved) != train_ids:
        raise ValueError(
            "Historical OOF records do not match "
            "official training event IDs."
        )

    oof = np.asarray([
        saved[record["event_id"]]
        for record in train
    ])

    print(
        "Usable full historical OOF shots:",
        np.isfinite(oof).sum(),
    )

    return oof


# ============================================================
# SAVED PREDICTION VERIFICATION
# ============================================================

def verify_saved_predictions(
    test,
    predictions,
    column,
):
    """
    Compare newly reproduced predictions against
    the official saved M5.1 run.

    Never use those saved predictions for fitting.
    """

    if not M51_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            M51_PREDICTIONS_FILE
        )

    saved = {}

    with M51_PREDICTIONS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            event_id = int(
                row["event_id"]
            )

            if event_id in saved:
                raise ValueError(
                    f"Duplicate prediction event: {event_id}"
                )

            saved[event_id] = {
                "match_id": int(row["match_id"]),
                "is_goal": int(row["is_goal"]),
                "probability": float(row[column]),
            }

    expected = {
        r["event_id"]
        for r in test
    }

    if set(saved) != expected:
        raise ValueError(
            "Saved prediction IDs differ from test."
        )

    differences = []

    for record, prediction in zip(
        test,
        predictions,
    ):
        saved_record = saved[
            record["event_id"]
        ]

        if (
            saved_record["match_id"]
            != record["match_id"]
            or saved_record["is_goal"]
            != record["goal"]
        ):
            raise ValueError(
                "Saved predictions are misaligned."
            )

        differences.append(
            abs(
                saved_record["probability"]
                - float(prediction)
            )
        )

    maximum = max(differences)

    print(
        f"Verification {column}: "
        f"max difference = {maximum:.10f}"
    )

    if maximum > 1e-5:
        raise ValueError(
            f"Reconstructed {column} differs from "
            "the saved official predictions."
        )


# ============================================================
# VALIDATION
# ============================================================

def run_validation(train, c):
    internal_train, validation = (
        internal_split(train)
    )

    if (
        max(r["date"] for r in internal_train)
        >= min(r["date"] for r in validation)
    ):
        raise ValueError(
            "Invalid internal chronological split."
        )

    print(
        "Internal training:",
        len(internal_train),
    )

    print(
        "Internal validation:",
        len(validation),
    )

    # Reconstruct the same historical procedure
    # already used by M5.1.
    oof, _, _ = chronological_m5_oof(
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

    rows = [{
        "model": "M5",
        "global_lambda": "",
        "local_lambda": "",
        "bandwidth_m": "",
        **evaluate(y, baseline),
    }]

    # Reuse each fitted global correction for both
    # the global-only and spatial variants.
    for global_lambda in GLOBAL_LAMBDAS:
        global_deltas = fit_global_deltas(
            histories,
            global_lambda,
        )

        # M5-G
        p_global, _ = predict_global(
            validation,
            baseline,
            global_deltas,
        )

        rows.append({
            "model": "M5-G",
            "global_lambda": global_lambda,
            "local_lambda": "",
            "bandwidth_m": "",
            **evaluate(y, p_global),
        })

        # M5.1, with EXACTLY the same global offsets.
        for bandwidth in BANDWIDTHS:
            for local_lambda in LOCAL_LAMBDAS:
                p_spatial, _ = (
                    predict_hierarchical(
                        validation,
                        baseline,
                        histories,
                        global_deltas,
                        bandwidth,
                        local_lambda,
                    )
                )

                rows.append({
                    "model": "M5.1",
                    "global_lambda": global_lambda,
                    "local_lambda": local_lambda,
                    "bandwidth_m": bandwidth,
                    **evaluate(y, p_spatial),
                })

    best_global = min(
        (
            r for r in rows
            if r["model"] == "M5-G"
        ),
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    best_spatial = min(
        (
            r for r in rows
            if r["model"] == "M5.1"
        ),
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    best_overall = min(
        rows,
        key=lambda r: (
            round(r["brier"], 12),
            r["model"] != "M5",
            r["log_loss"],
        ),
    )

    matched_global = next(
        r for r in rows
        if (
            r["model"] == "M5-G"
            and float(r["global_lambda"])
            == float(
                best_spatial["global_lambda"]
            )
        )
    )

    print("\n===== VALIDATION SUMMARY =====")

    for label, result in [
        ("M5", rows[0]),
        ("M5-G", best_global),
        ("M5-G matched", matched_global),
        ("M5.1", best_spatial),
    ]:
        print(
            f"{label:13} "
            f"Brier={result['brier']:.6f} "
            f"LogLoss={result['log_loss']:.6f}"
        )

    print(
        "\nOverall validation winner:",
        best_overall["model"],
    )

    return {
        "internal_train_shots": len(
            internal_train
        ),
        "validation_shots": len(
            validation
        ),
        "internal_oof_shots": int(
            np.isfinite(oof).sum()
        ),
        "m5": rows[0],
        "best_global": best_global,
        "matched_global": matched_global,
        "best_spatial": best_spatial,
        "best_overall": best_overall,
        "rows": rows,
    }


# ============================================================
# PAIRED BOOTSTRAP BY MATCH
# ============================================================

def paired_bootstrap(
    records,
    y,
    reference,
    candidate,
):
    """
    Difference = candidate - reference.

    Negative loss differences favor candidate.
    """

    groups = defaultdict(list)

    for i, record in enumerate(records):
        groups[
            record["match_id"]
        ].append(i)

    delta_brier = (
        (y - candidate) ** 2
        - (y - reference) ** 2
    )

    delta_log = (
        loss_vector(y, candidate)
        - loss_vector(y, reference)
    )

    match_rows = np.asarray([
        [
            len(indices),
            float(
                delta_brier[indices].sum()
            ),
            float(
                delta_log[indices].sum()
            ),
        ]
        for _, indices in sorted(
            groups.items()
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

    bootstrap_brier = (
        totals[:, 1]
        / totals[:, 0]
    )

    bootstrap_log = (
        totals[:, 2]
        / totals[:, 0]
    )

    return {
        "delta_brier": float(
            delta_brier.mean()
        ),
        "brier_ci95": [
            float(np.percentile(
                bootstrap_brier, 2.5
            )),
            float(np.percentile(
                bootstrap_brier, 97.5
            )),
        ],
        "delta_log_loss": float(
            delta_log.mean()
        ),
        "log_loss_ci95": [
            float(np.percentile(
                bootstrap_log, 2.5
            )),
            float(np.percentile(
                bootstrap_log, 97.5
            )),
        ],
        "matches": len(groups),
    }


# ============================================================
# PLAYER-LEVEL DIAGNOSTICS
# ============================================================

def player_diagnostics(
    test,
    predictions,
    histories,
):
    groups = defaultdict(list)

    for i, record in enumerate(test):
        groups[
            record["player_id"]
        ].append(i)

    rows = []

    for pid, indices in groups.items():
        subset = [
            test[i]
            for i in indices
        ]

        y = target(subset)

        names = [
            r.get("player_name", "")
            for r in subset
            if r.get("player_name", "")
        ]

        scores = {
            name: evaluate(
                y,
                probabilities[indices],
            )
            for name, probabilities
            in predictions.items()
        }

        history = histories.get(pid)

        rows.append({
            "player_id": (
                pid if pid is not None
                else ""
            ),
            "player_name": (
                names[0] if names
                else ""
            ),
            "historical_oof_shots": (
                len(history)
                if history is not None
                else 0
            ),
            "test_shots": len(indices),
            "test_goals": int(y.sum()),
            "m5_xg": scores["M5"]["xg"],
            "m5g_xg": scores["M5-G"]["xg"],
            "m5g_matched_xg": scores[
                "M5-G-matched"
            ]["xg"],
            "m51_xg": scores["M5.1"]["xg"],
            "m5_brier": scores["M5"]["brier"],
            "m5g_brier": scores["M5-G"]["brier"],
            "m5g_matched_brier": scores[
                "M5-G-matched"
            ]["brier"],
            "m51_brier": scores["M5.1"]["brier"],
            "m5g_minus_m5_brier": (
                scores["M5-G"]["brier"]
                - scores["M5"]["brier"]
            ),
            "m51_minus_m5g_brier": (
                scores["M5.1"]["brier"]
                - scores["M5-G"]["brier"]
            ),
            "m51_minus_matched_brier": (
                scores["M5.1"]["brier"]
                - scores["M5-G-matched"]["brier"]
            ),
        })

    return sorted(
        rows,
        key=lambda row: (
            -row["test_shots"],
            str(row["player_id"]),
        ),
    )


# ============================================================
# REPORT
# ============================================================

def generate_report(
    validation,
    metrics,
    comparisons,
    players,
    full_oof_count,
    c,
):
    lines = [
        "===== M5 ABLATION STUDY =====",
        "",
        f"M5 regularization C: {c}",
        "",
        "Models:",
        "  M5           geometry + body part",
        "  M5-G         geometry + body part + global",
        "  M5-G-matched global lambda matched to M5.1",
        "  M5.1         geometry + body part + global + local",
        "",
        "===== HISTORICAL OOF =====",
        "",
        f"Usable full training OOF shots: "
        f"{full_oof_count}",
        f"Usable internal OOF shots: "
        f"{validation['internal_oof_shots']}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        "Model          Brier       Log Loss     xG",
    ]

    candidates = [
        ("M5", validation["m5"]),
        ("M5-G", validation["best_global"]),
        (
            "M5-G-matched",
            validation["matched_global"],
        ),
        ("M5.1", validation["best_spatial"]),
    ]

    for name, result in candidates:
        lines.append(
            f"{name:13} "
            f"{result['brier']:.6f}    "
            f"{result['log_loss']:.6f}    "
            f"{result['xg']:.3f}"
        )

    lines.extend([
        "",
        "Selected model in validation: "
        f"{validation['best_overall']['model']}",
        "",
        "Best M5-G global lambda: "
        f"{validation['best_global']['global_lambda']}",
        "",
        "Best M5.1 configuration:",
        f"  Global lambda: "
        f"{validation['best_spatial']['global_lambda']}",
        f"  Local lambda: "
        f"{validation['best_spatial']['local_lambda']}",
        f"  Bandwidth: "
        f"{validation['best_spatial']['bandwidth_m']} m",
        "",
        "===== OFFICIAL TEST =====",
        "",
        "Model          Brier       Log Loss    "
        "AUC        xG",
    ])

    for name, result in metrics.items():
        lines.append(
            f"{name:13} "
            f"{result['brier']:.6f}    "
            f"{result['log_loss']:.6f}    "
            f"{result['auc']:.6f}    "
            f"{result['xg']:.3f}"
        )

    lines.extend([
        "",
        "===== PAIRED MATCH BOOTSTRAP =====",
        "",
    ])

    for label, result in comparisons.items():
        lines.extend([
            label,
            f"  Delta Brier: "
            f"{result['delta_brier']:+.8f}",
            f"  Brier CI95: "
            f"{result['brier_ci95']}",
            f"  Delta Log Loss: "
            f"{result['delta_log_loss']:+.8f}",
            f"  Log Loss CI95: "
            f"{result['log_loss_ci95']}",
            "",
        ])

    lines.extend([
        "Negative differences favor the second model.",
        "",
        "===== TOP 20 PLAYERS BY TEST SHOTS =====",
        "",
        "Player                 Hist  Test  Goals"
        "  M5 xG  M5-G xG  M5.1 xG",
    ])

    for row in players[:20]:
        lines.append(
            f"{row['player_name'][:22]:22} "
            f"{row['historical_oof_shots']:>4} "
            f"{row['test_shots']:>5} "
            f"{row['test_goals']:>5} "
            f"{row['m5_xg']:>7.2f} "
            f"{row['m5g_xg']:>8.2f} "
            f"{row['m51_xg']:>9.2f}"
        )

    lines.extend([
        "",
        "===== INTERPRETATION =====",
        "",
        "1. M5-G vs M5 tests whether global player",
        "   history adds predictive information.",
        "2. M5.1 vs M5-G tests whether spatial",
        "   personalization adds information.",
        "3. M5-G-matched controls for global lambda",
        "   while testing the local correction.",
        "4. All models use the same M5 baseline.",
        "5. All player histories use chronological OOF.",
        "6. Hyperparameters selected without test outcomes.",
        "7. The test was already inspected previously;",
        "   conclusions are exploratory.",
        "8. More shots do not automatically penalize",
        "   players; corrections are regularized.",
        "9. A visual map advantage is not evidence",
        "   of a statistically significant difference.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "ablation_report.txt").write_text(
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

    print("===== M5 ABLATION STUDY =====")

    train = read_shots(TRAIN_FILE)
    test = read_shots(TEST_FILE)

    if len(train) != 6585 or len(test) != 2216:
        raise ValueError(
            "Unexpected official train/test sizes."
        )

    if (
        {r["event_id"] for r in train}
        & {r["event_id"] for r in test}
    ):
        raise ValueError(
            "Event leakage between train/test."
        )

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError(
            "Match leakage between train/test."
        )

    if (
        max(r["date"] for r in train)
        >= min(r["date"] for r in test)
    ):
        raise ValueError(
            "Chronological train/test overlap."
        )

    attach_body_parts(train, test)
    attach_coordinates(train, test)

    c = selected_m5_c()

    print(f"M5 selected C: {c}")

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    validation = run_validation(
        train, c
    )

    save_csv(
        OUTPUT / "ablation_validation.csv",
        validation["rows"],
    )

    # Check that M5.1 validation matches the
    # previous independent M5.1 experiment.
    previous = read_json(
        M51_METRICS_FILE
    )

    previous_config = previous[
        "internal_validation"
    ]["best_personalized"]

    current_config = validation[
        "best_spatial"
    ]

    for key in (
        "global_lambda",
        "local_lambda",
        "bandwidth_m",
    ):
        if float(previous_config[key]) != float(
            current_config[key]
        ):
            raise ValueError(
                f"M5.1 validation mismatch for {key}."
            )

    if abs(
        float(previous_config["brier"])
        - float(current_config["brier"])
    ) > 1e-6:
        raise ValueError(
            "M5.1 validation Brier mismatch."
        )

    # --------------------------------------------------------
    # FULL HISTORICAL OOF
    # --------------------------------------------------------

    full_oof = load_final_oof(
        train
    )

    histories = build_player_histories(
        train,
        full_oof,
    )

    # --------------------------------------------------------
    # SAME OFFICIAL M5 BASELINE FOR EVERY MODEL
    # --------------------------------------------------------

    m5_model = BodyPartXG(c).fit(
        train
    )

    p5 = np.asarray(
        m5_model.predict(test),
        dtype=float,
    )

    verify_saved_predictions(
        test,
        p5,
        "xg_m5",
    )

    # --------------------------------------------------------
    # M5-G: TUNED GLOBAL-ONLY MODEL
    # --------------------------------------------------------

    global_lambda = float(
        validation["best_global"]["global_lambda"]
    )

    global_deltas = fit_global_deltas(
        histories,
        global_lambda,
    )

    p_global, global_corrections = (
        predict_global(
            test,
            p5,
            global_deltas,
        )
    )

    # --------------------------------------------------------
    # MATCHED GLOBAL-ONLY MODEL
    # --------------------------------------------------------

    spatial_parameters = validation[
        "best_spatial"
    ]

    matched_lambda = float(
        spatial_parameters["global_lambda"]
    )

    matched_global_deltas = fit_global_deltas(
        histories,
        matched_lambda,
    )

    p_matched, matched_corrections = (
        predict_global(
            test,
            p5,
            matched_global_deltas,
        )
    )

    # --------------------------------------------------------
    # M5.1 GLOBAL + SPATIAL
    # --------------------------------------------------------

    p_spatial, details = predict_hierarchical(
        test,
        p5,
        histories,
        matched_global_deltas,
        float(
            spatial_parameters["bandwidth_m"]
        ),
        float(
            spatial_parameters["local_lambda"]
        ),
    )

    p_spatial = np.asarray(
        p_spatial,
        dtype=float,
    )

    verify_saved_predictions(
        test,
        p_spatial,
        "xg_m51",
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    y = target(test)

    predictions = {
        "M5": p5,
        "M5-G": p_global,
        "M5-G-matched": p_matched,
        "M5.1": p_spatial,
    }

    metrics = {
        name: evaluate(y, p)
        for name, p in predictions.items()
    }

    comparisons = {
        "M5-G minus M5": paired_bootstrap(
            test,
            y,
            p5,
            p_global,
        ),
        "M5.1 minus M5": paired_bootstrap(
            test,
            y,
            p5,
            p_spatial,
        ),
        "M5.1 minus M5-G": paired_bootstrap(
            test,
            y,
            p_global,
            p_spatial,
        ),
        "M5.1 minus M5-G-matched": paired_bootstrap(
            test,
            y,
            p_matched,
            p_spatial,
        ),
    }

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
            "body_part": record["body_part"],
            "is_goal": record["goal"],
            "xg_m5": float(p5[i]),
            "xg_m5g": float(p_global[i]),
            "xg_m5g_matched": float(
                p_matched[i]
            ),
            "xg_m51": float(p_spatial[i]),
            "global_delta_m5g": float(
                global_corrections[i]
            ),
            "global_delta_matched": float(
                matched_corrections[i]
            ),
            "local_delta_m51": float(
                details[i]["local_delta"]
            ),
            "local_weight_m51": float(
                details[i]["local_weight"]
            ),
        })

    save_csv(
        OUTPUT / "ablation_predictions.csv",
        rows,
    )

    player_rows = player_diagnostics(
        test,
        predictions,
        histories,
    )

    save_csv(
        OUTPUT / "ablation_players.csv",
        player_rows,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    result = {
        "models": [
            "M5",
            "M5-G",
            "M5-G-matched",
            "M5.1",
        ],
        "m5_c": c,
        "internal_validation": {
            key: value
            for key, value in validation.items()
            if key != "rows"
        },
        "official_test_metrics": metrics,
        "paired_bootstrap": comparisons,
        "historical_oof_shots": int(
            np.isfinite(full_oof).sum()
        ),
        "test_shots": len(test),
        "test_matches": len({
            r["match_id"] for r in test
        }),
    }

    (OUTPUT / "ablation_metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    generate_report(
        validation,
        metrics,
        comparisons,
        player_rows,
        int(np.isfinite(full_oof).sum()),
        c,
    )

    print("\n===== GENERATED FILES =====")

    for path in sorted(OUTPUT.iterdir()):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
