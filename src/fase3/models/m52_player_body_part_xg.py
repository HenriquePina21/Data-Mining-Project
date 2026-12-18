
"""
M5.2 - HIERARCHICAL PLAYER + BODY-PART XG

Base model:
    M5 = distance + angle + body part

Personalization:
    logit(M5.2) = logit(M5)
                  + global_player_offset
                  + player_body_part_residual

The body-part residual is regularized towards zero,
so players with little history for one body part
mostly inherit their global player correction.

Models compared:
    M5
    M5-G
    M5.2

Validation:
    Chronological internal train/validation.
    No test labels used to choose parameters.

Historical data:
    Chronological M5 OOF estimates.

Run:
    python src/fase3/models/m52_player_body_part_xg.py

Outputs:
    results/m52_player_body_part/
        m52_report.txt
        m52_metrics.json
        m52_validation.csv
        m52_predictions.csv
        m52_player_offsets.csv
        m52_body_part_calibration.csv
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from m4_local_logistic_xg import (
    ROOT,
    read_shots,
    internal_split,
)

from m5_body_part_xg import (
    BodyPartXG,
    attach_body_parts,
)

from m51_hierarchical_body_part_xg import (
    chronological_m5_oof,
    selected_m5_c,
)


# ============================================================
# PATHS
# ============================================================

TRAIN_FILE = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_train.csv"
)

TEST_FILE = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_test.csv"
)

SPATIAL_FILE = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_spatial_shots.csv"
)

OOF_FILE = (
    ROOT
    / "results/m51_hierarchical_body_part"
    / "m51_historical_oof.csv"
)

M5_PREDICTIONS_FILE = (
    ROOT
    / "results/m5_body_part"
    / "m5_predictions.csv"
)

OUTPUT = (
    ROOT
    / "results/m52_player_body_part"
)


# ============================================================
# CONFIGURATION
# ============================================================

BODY_PARTS = (
    "right_foot",
    "left_foot",
    "head_or_other",
)

GLOBAL_LAMBDAS = [
    3.0,
    10.0,
    30.0,
]

BODY_PART_LAMBDAS = [
    3.0,
    10.0,
    30.0,
    100.0,
]

BOOTSTRAP_ITERATIONS = 2000

RANDOM_SEED = 42

EPS = 1e-12


# ============================================================
# GENERAL HELPERS
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def target(records):
    return np.asarray(
        [record["goal"] for record in records],
        dtype=int,
    )


def logit(probabilities):
    p = np.clip(
        np.asarray(
            probabilities,
            dtype=float,
        ),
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
            loss_vector(y, p).mean()
        ),
        "auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
    }


# ============================================================
# PLAYER NAMES
# ============================================================

def attach_player_names(train, test):
    """
    Player names are used only for reports.
    They never enter the model features.
    """

    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(
            SPATIAL_FILE
        )

    by_event = {
        record["event_id"]: record
        for record in train + test
    }

    with SPATIAL_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            event_id = int(
                row["event_id"]
            )

            if event_id in by_event:
                by_event[event_id][
                    "player_name"
                ] = row.get(
                    "player_name",
                    "",
                ).strip()


# ============================================================
# LOAD CHRONOLOGICAL M5 OOF
# ============================================================

def load_full_m5_oof(train):
    """
    Reuse the official chronological M5 history.

    Values are aligned by event_id rather than
    assuming CSV row order.
    """

    if not OOF_FILE.exists():
        raise FileNotFoundError(
            f"Missing: {OOF_FILE}\n"
            "Execute M5.1 first."
        )

    saved = {}

    with OOF_FILE.open(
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
                    f"Duplicate OOF event: "
                    f"{event_id}"
                )

            raw = row[
                "m5_oof_xg"
            ].strip()

            saved[event_id] = (
                float(raw)
                if raw
                else np.nan
            )

    expected = {
        record["event_id"]
        for record in train
    }

    if set(saved) != expected:
        raise ValueError(
            "M5 OOF event IDs do not match "
            "official training."
        )

    oof = np.asarray([
        saved[record["event_id"]]
        for record in train
    ], dtype=float)

    valid = np.isfinite(oof)

    if np.any(
        (oof[valid] < 0)
        | (oof[valid] > 1)
    ):
        raise ValueError(
            "Invalid M5 OOF probabilities."
        )

    return oof


# ============================================================
# REGULARIZED LOGISTIC OFFSET
# ============================================================

def fit_offset(
    baseline_probabilities,
    outcomes,
    regularization,
):
    """
    Fit an additive log-odds offset delta:

        logit(p_adjusted) = logit(p_base) + delta

    Maximize penalized Bernoulli log likelihood:

        log L(delta) - lambda * delta**2 / 2

    Therefore:

        sum(y - adjusted_p) - lambda*delta = 0

    This uses no player shot-count penalty.
    The penalty only shrinks uncertain offsets.
    """

    p = np.asarray(
        baseline_probabilities,
        dtype=float,
    )

    y = np.asarray(
        outcomes,
        dtype=float,
    )

    if len(p) != len(y):
        raise ValueError(
            "Offset inputs have different lengths."
        )

    if len(p) == 0:
        return 0.0

    if regularization <= 0:
        raise ValueError(
            "Regularization must be positive."
        )

    z = logit(p)

    def gradient(delta):
        adjusted = expit(
            z + delta
        )

        return float(
            np.sum(y - adjusted)
            - regularization * delta
        )

    return float(
        brentq(
            gradient,
            -30.0,
            30.0,
            xtol=1e-12,
        )
    )


# ============================================================
# HISTORICAL GROUPING
# ============================================================

def build_history(records, oof):
    """
    Build player histories from usable M5 OOF shots.

    Structure:
        player_id -> {
            "p": probabilities,
            "y": outcomes,
            "part": body-part labels,
        }
    """

    grouped = defaultdict(
        lambda: {
            "p": [],
            "y": [],
            "part": [],
        }
    )

    for record, probability in zip(
        records,
        oof,
    ):
        if not np.isfinite(probability):
            continue

        player_id = record["player_id"]

        if player_id is None:
            continue

        group = grouped[player_id]

        group["p"].append(
            float(probability)
        )

        group["y"].append(
            int(record["goal"])
        )

        group["part"].append(
            record["body_part"]
        )

    result = {}

    for player_id, group in grouped.items():
        result[player_id] = {
            "p": np.asarray(
                group["p"],
                dtype=float,
            ),
            "y": np.asarray(
                group["y"],
                dtype=int,
            ),
            "part": np.asarray(
                group["part"],
                dtype=str,
            ),
        }

    return result


# ============================================================
# GLOBAL PLAYER OFFSETS
# ============================================================

def fit_global_offsets(
    histories,
    global_lambda,
):
    offsets = {}

    for player_id, history in histories.items():
        offsets[player_id] = fit_offset(
            history["p"],
            history["y"],
            global_lambda,
        )

    return offsets


# ============================================================
# PLAYER-BODY-PART RESIDUALS
# ============================================================

def fit_body_part_offsets(
    histories,
    global_offsets,
    body_part_lambda,
):
    """
    Estimate the extra player-specific body-part
    effect AFTER applying the global player effect.

    The body-part residual is regularized towards 0.

    For missing player/body-part histories,
    the residual is exactly zero.
    """

    offsets = {}

    for player_id, history in histories.items():
        global_delta = global_offsets.get(
            player_id,
            0.0,
        )

        for body_part in BODY_PARTS:
            mask = (
                history["part"] == body_part
            )

            if not np.any(mask):
                offsets[
                    (player_id, body_part)
                ] = 0.0

                continue

            # Conditional baseline:
            # original M5 OOF + player-global effect.
            adjusted_baseline = expit(
                logit(history["p"][mask])
                + global_delta
            )

            residual_delta = fit_offset(
                adjusted_baseline,
                history["y"][mask],
                body_part_lambda,
            )

            offsets[
                (player_id, body_part)
            ] = residual_delta

    return offsets


# ============================================================
# PREDICTION
# ============================================================

def predict_global(
    records,
    baseline,
    global_offsets,
):
    global_corrections = np.asarray([
        global_offsets.get(
            record["player_id"],
            0.0,
        )
        for record in records
    ], dtype=float)

    probabilities = expit(
        logit(baseline)
        + global_corrections
    )

    return (
        probabilities,
        global_corrections,
    )


def predict_m52(
    records,
    baseline,
    global_offsets,
    body_part_offsets,
):
    global_corrections = np.asarray([
        global_offsets.get(
            record["player_id"],
            0.0,
        )
        for record in records
    ], dtype=float)

    body_part_corrections = np.asarray([
        body_part_offsets.get(
            (
                record["player_id"],
                record["body_part"],
            ),
            0.0,
        )
        for record in records
    ], dtype=float)

    probabilities = expit(
        logit(baseline)
        + global_corrections
        + body_part_corrections
    )

    return (
        probabilities,
        global_corrections,
        body_part_corrections,
    )


# ============================================================
# VALIDATION
# ============================================================

def run_validation(train, m5_c):
    internal_train, validation = (
        internal_split(train)
    )

    if (
        max(record["date"] for record in internal_train)
        >= min(record["date"] for record in validation)
    ):
        raise ValueError(
            "Invalid chronological validation split."
        )

    print(
        f"Internal training: {len(internal_train)}"
    )

    print(
        f"Validation: {len(validation)}"
    )

    # Generate historical predictions from
    # internal training ONLY.
    oof, _, _ = chronological_m5_oof(
        internal_train,
        m5_c,
    )

    histories = build_history(
        internal_train,
        oof,
    )

    print(
        "Usable internal OOF shots:",
        int(np.isfinite(oof).sum()),
    )

    # Fit M5 only on internal training.
    m5 = BodyPartXG(m5_c).fit(
        internal_train
    )

    baseline = m5.predict(
        validation
    )

    y = target(validation)

    rows = [{
        "model": "M5",
        "global_lambda": "",
        "body_part_lambda": "",
        **evaluate(y, baseline),
    }]

    # Reuse global offsets across all body-part
    # regularization configurations.
    for global_lambda in GLOBAL_LAMBDAS:
        global_offsets = fit_global_offsets(
            histories,
            global_lambda,
        )

        global_p, _ = predict_global(
            validation,
            baseline,
            global_offsets,
        )

        rows.append({
            "model": "M5-G",
            "global_lambda": global_lambda,
            "body_part_lambda": "",
            **evaluate(y, global_p),
        })

        for body_part_lambda in BODY_PART_LAMBDAS:
            body_offsets = fit_body_part_offsets(
                histories,
                global_offsets,
                body_part_lambda,
            )

            personalized, _, _ = predict_m52(
                validation,
                baseline,
                global_offsets,
                body_offsets,
            )

            metrics = evaluate(
                y,
                personalized,
            )

            rows.append({
                "model": "M5.2",
                "global_lambda": global_lambda,
                "body_part_lambda": body_part_lambda,
                **metrics,
            })

            print(
                f"Global={global_lambda:>5.1f} "
                f"BodyPart={body_part_lambda:>5.1f} "
                f"Brier={metrics['brier']:.6f} "
                f"LogLoss={metrics['log_loss']:.6f}"
            )

    best_global = min(
        (
            row for row in rows
            if row["model"] == "M5-G"
        ),
        key=lambda row: (
            row["brier"],
            row["log_loss"],
        ),
    )

    best_personalized = min(
        (
            row for row in rows
            if row["model"] == "M5.2"
        ),
        key=lambda row: (
            row["brier"],
            row["log_loss"],
        ),
    )

    # Prefer the simpler model on equal Brier.
    complexity = {
        "M5": 0,
        "M5-G": 1,
        "M5.2": 2,
    }

    selected = min(
        rows,
        key=lambda row: (
            round(
                row["brier"],
                12,
            ),
            complexity[row["model"]],
            row["log_loss"],
        ),
    )

    matched_global = next(
        row for row in rows
        if (
            row["model"] == "M5-G"
            and float(row["global_lambda"])
            == float(
                best_personalized["global_lambda"]
            )
        )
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
        "baseline": rows[0],
        "best_global": best_global,
        "matched_global": matched_global,
        "best_personalized": best_personalized,
        "selected": selected,
        "rows": rows,
    }


# ============================================================
# OFFICIAL M5 VERIFICATION
# ============================================================

def verify_saved_m5(test, probabilities):
    """
    Confirm that the baseline matches the
    M5 model already evaluated officially.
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
            event_id = int(
                row["event_id"]
            )

            if event_id in saved:
                raise ValueError(
                    f"Duplicate M5 event: {event_id}"
                )

            saved[event_id] = float(
                row["xg_m5"]
            )

    expected = {
        record["event_id"]
        for record in test
    }

    if set(saved) != expected:
        raise ValueError(
            "Saved M5 test events do not match."
        )

    differences = [
        abs(
            saved[record["event_id"]]
            - probability
        )
        for record, probability in zip(
            test,
            probabilities,
        )
    ]

    maximum = max(differences)

    print(
        f"Maximum deviation from saved M5: "
        f"{maximum:.10f}"
    )

    if maximum > 1e-5:
        raise ValueError(
            "Rebuilt M5 baseline differs "
            "from saved official predictions."
        )


# ============================================================
# MATCH-PAIRED BOOTSTRAP
# ============================================================

def paired_bootstrap(
    records,
    y,
    reference,
    candidate,
):
    """
    Difference = candidate - reference.

    Negative loss difference favors candidate.
    """

    grouped = defaultdict(list)

    for i, record in enumerate(records):
        grouped[
            record["match_id"]
        ].append(i)

    brier_diff = (
        (y - candidate) ** 2
        - (y - reference) ** 2
    )

    log_diff = (
        loss_vector(y, candidate)
        - loss_vector(y, reference)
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
    ], dtype=float)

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
            brier_diff.mean()
        ),
        "brier_ci95": [
            float(np.percentile(
                bootstrap_brier,
                2.5,
            )),
            float(np.percentile(
                bootstrap_brier,
                97.5,
            )),
        ],
        "delta_log_loss": float(
            log_diff.mean()
        ),
        "log_loss_ci95": [
            float(np.percentile(
                bootstrap_log,
                2.5,
            )),
            float(np.percentile(
                bootstrap_log,
                97.5,
            )),
        ],
        "matches": len(grouped),
    }


# ============================================================
# CALIBRATION BY BODY PART
# ============================================================

def calibration_by_body_part(
    records,
    predictions,
):
    rows = []

    for body_part in BODY_PARTS:
        indices = [
            i
            for i, record in enumerate(records)
            if record["body_part"] == body_part
        ]

        if not indices:
            continue

        subset = [
            records[i]
            for i in indices
        ]

        y = target(subset)

        for model_name, probabilities in (
            predictions.items()
        ):
            metrics = evaluate(
                y,
                probabilities[indices],
            )

            rows.append({
                "body_part": body_part,
                "model": model_name,
                **metrics,
            })

    return rows


# ============================================================
# PLAYER OFFSET REPORT
# ============================================================

def player_offset_rows(
    train,
    histories,
    global_offsets,
    body_offsets,
):
    names = {}

    for record in train:
        player_id = record["player_id"]

        if player_id is None:
            continue

        name = record.get(
            "player_name",
            "",
        )

        if name:
            names.setdefault(
                player_id,
                name,
            )

    rows = []

    for player_id, history in histories.items():
        global_delta = global_offsets.get(
            player_id,
            0.0,
        )

        for body_part in BODY_PARTS:
            mask = (
                history["part"] == body_part
            )

            count = int(mask.sum())

            body_delta = body_offsets.get(
                (player_id, body_part),
                0.0,
            )

            total_delta = (
                global_delta + body_delta
            )

            rows.append({
                "player_id": player_id,
                "player_name": names.get(
                    player_id,
                    "",
                ),
                "body_part": body_part,
                "total_historical_shots": len(
                    history["y"]
                ),
                "body_part_historical_shots": count,
                "body_part_historical_goals": int(
                    history["y"][mask].sum()
                ),
                "body_part_historical_xg": float(
                    history["p"][mask].sum()
                ),
                "global_delta": float(
                    global_delta
                ),
                "body_part_delta": float(
                    body_delta
                ),
                "total_delta": float(
                    total_delta
                ),
                "total_odds_multiplier": float(
                    np.exp(total_delta)
                ),
            })

    return sorted(
        rows,
        key=lambda row: (
            -row["total_historical_shots"],
            row["player_id"],
            row["body_part"],
        ),
    )


# ============================================================
# REPORT
# ============================================================

def generate_report(
    validation,
    metrics,
    comparisons,
    calibration,
    offsets,
    m5_c,
    total_history,
):
    lines = [
        "===== M5.2 PLAYER + BODY-PART XG =====",
        "",
        f"M5 regularization C: {m5_c}",
        "",
        "===== HISTORICAL OOF =====",
        "",
        f"Usable historical shots: {total_history}",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal training: "
        f"{validation['internal_train_shots']}",
        f"Validation: "
        f"{validation['validation_shots']}",
        f"Usable internal OOF: "
        f"{validation['oof_shots']}",
        "",
        "Model | Global lambda | Body lambda | "
        "Brier | Log Loss | AUC",
    ]

    for row in validation["rows"]:
        lines.append(
            f"{row['model']:5} | "
            f"{str(row['global_lambda']):>13} | "
            f"{str(row['body_part_lambda']):>11} | "
            f"{row['brier']:.6f} | "
            f"{row['log_loss']:.6f} | "
            f"{row['auc']:.6f}"
        )

    selected = validation["selected"]
    best_m52 = validation["best_personalized"]

    lines.extend([
        "",
        f"Selected model: {selected['model']}",
        f"Best M5.2 global lambda: "
        f"{best_m52['global_lambda']}",
        f"Best M5.2 body-part lambda: "
        f"{best_m52['body_part_lambda']}",
        "",
        "===== OFFICIAL TEST =====",
        "",
        "Model | Brier | Log Loss | AUC | xG | Goals",
    ])

    for name, result in metrics.items():
        lines.append(
            f"{name:12} | "
            f"{result['brier']:.6f} | "
            f"{result['log_loss']:.6f} | "
            f"{result['auc']:.6f} | "
            f"{result['xg']:.3f} | "
            f"{result['goals']}"
        )

    lines.extend([
        "",
        "===== PAIRED MATCH BOOTSTRAP =====",
        "",
    ])

    for name, result in comparisons.items():
        lines.extend([
            name,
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
        "Negative differences favor the candidate",
        "named after 'minus'.",
        "",
        "===== TEST CALIBRATION BY BODY PART =====",
        "",
        "Part | Model | Shots | Goals | xG | G-xG",
    ])

    for row in calibration:
        lines.append(
            f"{row['body_part']:15} "
            f"{row['model']:12} "
            f"{row['shots']:5} "
            f"{row['goals']:5} "
            f"{row['xg']:7.2f} "
            f"{row['goals_minus_xg']:+8.2f}"
        )

    selected_names = (
        "Mohamed Salah",
        "H. Kane",
        "R. Mahrez",
    )

    lines.extend([
        "",
        "===== EXAMPLE PLAYER OFFSETS =====",
        "",
        "Player | Part | Historical shots | "
        "Global | Body residual | Total",
    ])

    for row in offsets:
        if row["player_name"] not in selected_names:
            continue

        lines.append(
            f"{row['player_name']:15} "
            f"{row['body_part']:15} "
            f"{row['body_part_historical_shots']:5} "
            f"{row['global_delta']:+.4f} "
            f"{row['body_part_delta']:+.4f} "
            f"{row['total_delta']:+.4f}"
        )

    lines.extend([
        "",
        "===== LIMITATIONS =====",
        "",
        "1. M5.2 uses a global player offset and a",
        "   regularized player/body-part residual.",
        "2. The model does not yet include a local",
        "   player-specific spatial correction.",
        "3. Few shots with one body part produce",
        "   strongly shrunk estimates.",
        "4. Missing player/body-part histories use",
        "   zero body-part residual.",
        "5. Tag 403 is head OR another body part.",
        "6. Player offsets are associations, not",
        "   proven intrinsic finishing ability.",
        "7. Historical OOF predictions use earlier",
        "   chronological matches.",
        "8. M5 C was selected previously on the",
        "   internal validation, not fully nested.",
        "9. Previously inspected official test data",
        "   make these comparisons exploratory.",
        "10. Test outcomes were not used to fit",
        "    player corrections or choose lambdas.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "m52_report.txt").write_text(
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

    print(
        "===== M5.2 PLAYER + BODY-PART XG ====="
    )

    # --------------------------------------------------------
    # LOAD OFFICIAL TRAIN/TEST
    # --------------------------------------------------------

    train = read_shots(
        TRAIN_FILE
    )

    test = read_shots(
        TEST_FILE
    )

    if len(train) != 6585 or len(test) != 2216:
        raise ValueError(
            "Unexpected official train/test sizes."
        )

    train_ids = {
        record["event_id"]
        for record in train
    }

    test_ids = {
        record["event_id"]
        for record in test
    }

    if train_ids & test_ids:
        raise ValueError(
            "Train/test event leakage."
        )

    if (
        {record["match_id"] for record in train}
        & {record["match_id"] for record in test}
    ):
        raise ValueError(
            "Train/test match leakage."
        )

    if (
        max(record["date"] for record in train)
        >= min(record["date"] for record in test)
    ):
        raise ValueError(
            "Chronological train/test overlap."
        )

    # --------------------------------------------------------
    # ATTACH BODY PARTS AND NAMES
    # --------------------------------------------------------

    attach_body_parts(
        train,
        test,
    )

    attach_player_names(
        train,
        test,
    )

    m5_c = selected_m5_c()

    print(
        f"M5 baseline C: {m5_c}"
    )

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print(
        "\n===== INTERNAL VALIDATION ====="
    )

    validation = run_validation(
        train,
        m5_c,
    )

    save_csv(
        OUTPUT / "m52_validation.csv",
        validation["rows"],
    )

    # --------------------------------------------------------
    # FULL HISTORICAL OOF
    # --------------------------------------------------------

    print(
        "\n===== HISTORICAL M5 OOF ====="
    )

    full_oof = load_full_m5_oof(
        train
    )

    histories = build_history(
        train,
        full_oof,
    )

    usable = int(
        np.isfinite(full_oof).sum()
    )

    print(
        f"Usable historical shots: {usable}"
    )

    print(
        f"Players with history: {len(histories)}"
    )

    # --------------------------------------------------------
    # M5 BASELINE
    # --------------------------------------------------------

    print(
        "\n===== OFFICIAL TEST ====="
    )

    m5 = BodyPartXG(
        m5_c
    ).fit(train)

    p5 = np.asarray(
        m5.predict(test),
        dtype=float,
    )

    verify_saved_m5(
        test,
        p5,
    )

    # --------------------------------------------------------
    # M5-G: VALIDATION-SELECTED GLOBAL MODEL
    # --------------------------------------------------------

    best_global = validation[
        "best_global"
    ]

    global_only_offsets = fit_global_offsets(
        histories,
        float(
            best_global["global_lambda"]
        ),
    )

    p_global, _ = predict_global(
        test,
        p5,
        global_only_offsets,
    )

    # --------------------------------------------------------
    # M5-G-MATCHED + M5.2
    # --------------------------------------------------------

    best_m52 = validation[
        "best_personalized"
    ]

    global_lambda = float(
        best_m52["global_lambda"]
    )

    body_lambda = float(
        best_m52["body_part_lambda"]
    )

    matched_global_offsets = fit_global_offsets(
        histories,
        global_lambda,
    )

    body_offsets = fit_body_part_offsets(
        histories,
        matched_global_offsets,
        body_lambda,
    )

    p_matched, _ = predict_global(
        test,
        p5,
        matched_global_offsets,
    )

    (
        p52,
        global_corrections,
        body_corrections,
    ) = predict_m52(
        test,
        p5,
        matched_global_offsets,
        body_offsets,
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    y = target(test)

    predictions = {
        "M5": p5,
        "M5-G": p_global,
        "M5-G-matched": p_matched,
        "M5.2": p52,
    }

    metrics = {
        name: evaluate(y, probability)
        for name, probability
        in predictions.items()
    }

    comparisons = {
        "M5.2 minus M5": paired_bootstrap(
            test,
            y,
            p5,
            p52,
        ),
        "M5.2 minus M5-G": paired_bootstrap(
            test,
            y,
            p_global,
            p52,
        ),
        "M5.2 minus M5-G-matched": paired_bootstrap(
            test,
            y,
            p_matched,
            p52,
        ),
    }

    calibration = calibration_by_body_part(
        test,
        predictions,
    )

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    prediction_rows = []

    for i, record in enumerate(test):
        prediction_rows.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": record["player_id"],
            "player_name": record.get(
                "player_name", ""
            ),
            "body_part": record["body_part"],
            "is_goal": record["goal"],
            "distance_to_goal_m": record["distance"],
            "shot_angle_deg": record["angle"],
            "xg_m5": float(p5[i]),
            "xg_m5g": float(p_global[i]),
            "xg_m5g_matched": float(
                p_matched[i]
            ),
            "xg_m52": float(p52[i]),
            "global_delta": float(
                global_corrections[i]
            ),
            "body_part_delta": float(
                body_corrections[i]
            ),
            "total_delta": float(
                global_corrections[i]
                + body_corrections[i]
            ),
        })

    save_csv(
        OUTPUT / "m52_predictions.csv",
        prediction_rows,
    )

    # --------------------------------------------------------
    # SAVE PLAYER OFFSETS
    # --------------------------------------------------------

    offset_rows = player_offset_rows(
        train,
        histories,
        matched_global_offsets,
        body_offsets,
    )

    save_csv(
        OUTPUT / "m52_player_offsets.csv",
        offset_rows,
    )

    # --------------------------------------------------------
    # SAVE CALIBRATION
    # --------------------------------------------------------

    save_csv(
        OUTPUT / "m52_body_part_calibration.csv",
        calibration,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    result = {
        "model": (
            "M5.2 hierarchical player/body-part xG"
        ),
        "m5_c": m5_c,
        "internal_validation": {
            key: value
            for key, value in validation.items()
            if key != "rows"
        },
        "best_personalized_configuration": {
            "global_lambda": global_lambda,
            "body_part_lambda": body_lambda,
        },
        "official_test_metrics": metrics,
        "paired_bootstrap": comparisons,
        "historical_oof_shots": usable,
        "players_with_history": len(
            histories
        ),
    }

    (OUTPUT / "m52_metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    generate_report(
        validation,
        metrics,
        comparisons,
        calibration,
        offset_rows,
        m5_c,
        usable,
    )

    print(
        "\n===== GENERATED FILES ====="
    )

    for path in sorted(
        OUTPUT.iterdir()
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
