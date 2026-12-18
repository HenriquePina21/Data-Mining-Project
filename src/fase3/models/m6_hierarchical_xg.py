
"""
M6-H: Hierarchical Spatial Finishing xG

Base:
    M6 global model trained using all eligible competitions.

Corrections:
    1. Player global finishing offset.
    2. Player + finish-type residual offset.
    3. Spatial residual for the same player and finish type.

Historical probabilities:
    Chronological out-of-fold M6 global predictions.

Validation:
    Chronological train/validation inside M6 training data.
    Select correction strengths using validation only.

Official test:
    Never used for hyperparameter selection.

Run:
    python src/fase3/models/m6_hierarchical_xg.py

Outputs:
    results/m6/hierarchical/
        m6_h_report.txt
        m6_h_metrics.json
        m6_h_validation.csv
        m6_h_test_predictions.csv
        m6_h_historical_oof.csv
        m6_h_player_offsets.csv
        m6_h_model.joblib
"""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from scipy.optimize import brentq
from scipy.special import expit
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0,
    str(ROOT / "src/fase3/models"),
)

from m6_global_xg import (
    load_csv,
    make_features,
    get_target,
    create_model,
    evaluate,
    chronological_split,
    validate_data,
)

DATA_DIR = ROOT / "data/processed/m6"
OUTPUT = ROOT / "results/m6/hierarchical"

TRAIN_FILE = DATA_DIR / "m6_train.csv"
TEST_FILE = DATA_DIR / "m6_test.csv"

GLOBAL_MODEL_FILE = (
    ROOT / "results/m6/m6_global_model.joblib"
)

GLOBAL_LAMBDAS = (3.0, 10.0, 30.0)
TYPE_LAMBDAS = (5.0, 20.0, 60.0)
LOCAL_LAMBDAS = (3.0, 10.0, 30.0)
BANDWIDTHS = (6.0, 10.0, 15.0)

OOF_BLOCKS = 5
EPS = 1e-10


# ============================================================
# UTILITIES
# ============================================================

def logit(p):
    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1.0 - EPS,
    )
    return np.log(p / (1.0 - p))



def write_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Recolher todas as colunas existentes
    # em todos os registos, mantendo a ordem.
    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()

        writer.writerows(rows)


def date_of(row):
    return datetime.fromisoformat(
        row["match_date_utc"].replace(
            "Z", "+00:00"
        )
    )


def positions(records):
    return np.asarray(
        [
            [row["x_m"], row["y_m"]]
            for row in records
        ],
        dtype=float,
    )


def fit_regularized_offset(p, y, lam):
    """
    Fit an additive log-odds correction by
    maximizing penalized Bernoulli likelihood.

    score(delta) =
        sum(y - sigmoid(logit(p) + delta))
        - lambda * delta
    """

    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(p) == 0:
        return 0.0

    z = logit(p)

    def gradient(delta):
        return float(
            np.sum(
                y - expit(z + delta)
            ) - lam * delta
        )

    return float(
        brentq(
            gradient,
            -30.0,
            30.0,
        )
    )


def fit_base_model(records, configuration):
    model = create_model(
        configuration["parameters"]
    )

    model.fit(
        make_features(
            records,
            configuration["model_type"],
        ),
        get_target(records),
    )

    return model


def predict_base(model, records, model_type):
    if not records:
        return np.asarray([], dtype=float)

    return model.predict_proba(
        make_features(
            records,
            model_type,
        )
    )[:, 1]


# ============================================================
# CHRONOLOGICAL GLOBAL OOF
# ============================================================

def chronological_global_oof(
    records,
    configuration,
):
    """
    Expanding chronological OOF.

    The first time block is warm-up.
    Every predicted block is predicted by a model
    fitted only with earlier kickoff dates.
    """

    records = list(records)

    all_dates = sorted({
        date_of(row)
        for row in records
    })

    if len(all_dates) < OOF_BLOCKS + 2:
        raise ValueError(
            "Insufficient dates for OOF."
        )

    date_blocks = np.array_split(
        np.asarray(
            all_dates,
            dtype=object,
        ),
        OOF_BLOCKS,
    )

    probabilities = np.full(
        len(records),
        np.nan,
        dtype=float,
    )

    dates = [
        date_of(row)
        for row in records
    ]

    for block_index in range(
        1,
        OOF_BLOCKS,
    ):
        start_date = date_blocks[
            block_index
        ][0]

        end_date = date_blocks[
            block_index
        ][-1]

        historical_indices = [
            i
            for i, dt in enumerate(dates)
            if dt < start_date
        ]

        prediction_indices = [
            i
            for i, dt in enumerate(dates)
            if start_date <= dt <= end_date
        ]

        historical = [
            records[i]
            for i in historical_indices
        ]

        future = [
            records[i]
            for i in prediction_indices
        ]

        if (
            len(historical) < 500
            or not future
        ):
            continue

        model = fit_base_model(
            historical,
            configuration,
        )

        p = predict_base(
            model,
            future,
            configuration["model_type"],
        )

        probabilities[
            prediction_indices
        ] = p

        print(
            f"OOF block {block_index}: "
            f"history={len(historical)}, "
            f"predicted={len(future)}"
        )

    valid = np.isfinite(
        probabilities
    )

    print(
        f"Usable OOF: "
        f"{valid.sum()}/{len(records)}"
    )

    return probabilities


# ============================================================
# PLAYER HISTORY
# ============================================================

def build_histories(records, oof):
    grouped = defaultdict(
        lambda: {
            "p": [],
            "y": [],
            "xy": [],
            "type": [],
        }
    )

    for row, p in zip(
        records,
        oof,
    ):
        if not np.isfinite(p):
            continue

        player_id = row["player_id"]

        grouped[player_id]["p"].append(
            float(p)
        )

        grouped[player_id]["y"].append(
            int(row["is_goal"])
        )

        grouped[player_id]["xy"].append([
            float(row["x_m"]),
            float(row["y_m"]),
        ])

        grouped[player_id]["type"].append(
            row["finish_type"]
        )

    histories = {}

    for player_id, data in grouped.items():
        histories[player_id] = {
            "p": np.asarray(
                data["p"],
                dtype=float,
            ),
            "y": np.asarray(
                data["y"],
                dtype=int,
            ),
            "xy": np.asarray(
                data["xy"],
                dtype=float,
            ),
            "type": np.asarray(
                data["type"],
                dtype=str,
            ),
        }

    return histories


# ============================================================
# GLOBAL PLAYER CORRECTIONS
# ============================================================

def fit_player_offsets(histories, lam):
    offsets = {}

    for player_id, history in histories.items():
        offsets[player_id] = (
            fit_regularized_offset(
                history["p"],
                history["y"],
                lam,
            )
        )

    return offsets


# ============================================================
# PLAYER / FINISH-TYPE CORRECTIONS
# ============================================================

def fit_type_offsets(
    histories,
    player_offsets,
    lam,
):
    offsets = {}

    for player_id, history in histories.items():
        global_delta = (
            player_offsets.get(
                player_id,
                0.0,
            )
        )

        for finish_type in (
            "dominant_foot",
            "weak_foot",
            "head_or_other",
        ):
            mask = (
                history["type"]
                == finish_type
            )

            if not np.any(mask):
                offsets[
                    (player_id, finish_type)
                ] = 0.0
                continue

            p_adjusted = expit(
                logit(
                    history["p"][mask]
                ) + global_delta
            )

            offsets[
                (player_id, finish_type)
            ] = fit_regularized_offset(
                p_adjusted,
                history["y"][mask],
                lam,
            )

    return offsets


# ============================================================
# SPATIAL HISTORY
# ============================================================

def build_spatial_histories(
    histories,
    player_offsets,
    type_offsets,
):
    """
    Spatial residuals use the same finish type.

    Historical baseline is adjusted by player
    and finish-type global corrections.
    """

    spatial = {}

    for player_id, history in histories.items():
        global_delta = (
            player_offsets.get(
                player_id,
                0.0,
            )
        )

        for finish_type in (
            "dominant_foot",
            "weak_foot",
            "head_or_other",
        ):
            mask = (
                history["type"]
                == finish_type
            )

            if not np.any(mask):
                continue

            xy = history["xy"][mask]

            type_delta = type_offsets.get(
                (player_id, finish_type),
                0.0,
            )

            adjusted = expit(
                logit(
                    history["p"][mask]
                )
                + global_delta
                + type_delta
            )

            spatial[
                (player_id, finish_type)
            ] = {
                "tree": cKDTree(xy),
                "xy": xy,
                "y": history["y"][mask],
                "p": adjusted,
                "shots": int(mask.sum()),
            }

    return spatial


# ============================================================
# HIERARCHICAL PREDICTION
# ============================================================

def predict_hierarchical(
    records,
    baseline,
    player_offsets,
    type_offsets=None,
    spatial=None,
    bandwidth=None,
    local_lambda=None,
):
    """
    Returns:
        probabilities,
        per-shot diagnostic details.

    Local residual approximation:
        weighted score / (weighted information + lambda)

    Using an effective local sample size in reporting
    helps interpret whether a local adjustment is reliable.
    """

    baseline = np.asarray(
        baseline,
        dtype=float,
    )

    result = np.empty(
        len(records),
        dtype=float,
    )

    details = []

    for i, row in enumerate(records):
        key = (
            row["player_id"],
            row["finish_type"],
        )

        global_delta = (
            player_offsets.get(
                row["player_id"],
                0.0,
            )
        )

        type_delta = (
            type_offsets.get(
                key,
                0.0,
            )
            if type_offsets is not None
            else 0.0
        )

        local_delta = 0.0
        effective_shots = 0.0
        nearby_shots = 0

        if (
            spatial is not None
            and bandwidth is not None
            and local_lambda is not None
            and key in spatial
        ):
            history = spatial[key]

            query_xy = np.asarray([
                row["x_m"],
                row["y_m"],
            ], dtype=float)

            neighbors = history[
                "tree"
            ].query_ball_point(
                query_xy,
                r=3.0 * bandwidth,
            )

            if neighbors:
                xy = history["xy"][
                    neighbors
                ]

                distances_squared = np.sum(
                    (
                        xy - query_xy
                    ) ** 2,
                    axis=1,
                )

                weights = np.exp(
                    -distances_squared
                    / (2.0 * bandwidth**2)
                )

                y_h = history["y"][
                    neighbors
                ]

                p_h = history["p"][
                    neighbors
                ]

                numerator = float(
                    np.sum(
                        weights * (y_h - p_h)
                    )
                )

                information = float(
                    np.sum(
                        weights
                        * p_h
                        * (1.0 - p_h)
                    )
                )

                local_delta = (
                    numerator
                    / (information + local_lambda)
                )

                # Protect against extreme spatial
                # corrections in sparse regions.
                local_delta = float(
                    np.clip(
                        local_delta,
                        -1.5,
                        1.5,
                    )
                )

                sum_weights = float(
                    weights.sum()
                )

                sum_squared = float(
                    np.sum(weights**2)
                )

                if sum_squared > 0:
                    effective_shots = (
                        sum_weights**2
                        / sum_squared
                    )

                nearby_shots = len(
                    neighbors
                )

        probability = float(
            expit(
                logit(
                    baseline[i]
                )
                + global_delta
                + type_delta
                + local_delta
            )
        )

        result[i] = probability

        details.append({
            "global_delta": global_delta,
            "type_delta": type_delta,
            "local_delta": local_delta,
            "effective_local_shots": (
                effective_shots
            ),
            "nearby_historical_shots": (
                nearby_shots
            ),
        })

    return result, details


# ============================================================
# VALIDATION
# ============================================================

def selection_key(result):
    return (
        round(
            result["brier"],
            10,
        ),
        result["log_loss"],
    )


def run_validation(
    train,
    configuration,
):
    internal_train, validation, boundary = (
        chronological_split(train)
    )

    print(
        f"Internal training: {len(internal_train)}"
    )
    print(
        f"Validation: {len(validation)}"
    )

    oof = chronological_global_oof(
        internal_train,
        configuration,
    )

    histories = build_histories(
        internal_train,
        oof,
    )

    baseline_model = fit_base_model(
        internal_train,
        configuration,
    )

    baseline = predict_base(
        baseline_model,
        validation,
        configuration["model_type"],
    )

    y = get_target(
        validation
    )

    candidates = []

    def register(
        name,
        probabilities,
        params,
    ):
        metrics = evaluate(
            y,
            probabilities,
        )

        row = {
            "name": name,
            "parameters": params,
            **metrics,
        }

        candidates.append(row)

        print(
            f"{name:15} "
            f"{str(params):43} "
            f"Brier={metrics['brier']:.6f} "
            f"LogLoss={metrics['log_loss']:.6f}"
        )

        return row

    register(
        "M6-Global",
        baseline,
        {},
    )

    # --------------------------------------------------------
    # STEP 1 - PLAYER GLOBAL
    # --------------------------------------------------------

    global_options = []

    for lam in GLOBAL_LAMBDAS:
        player_offsets = fit_player_offsets(
            histories,
            lam,
        )

        p, _ = predict_hierarchical(
            validation,
            baseline,
            player_offsets,
        )

        row = register(
            "M6-Player",
            p,
            {"global_lambda": lam},
        )

        global_options.append(row)

    best_global = min(
        global_options,
        key=selection_key,
    )

    global_lambda = best_global[
        "parameters"
    ]["global_lambda"]

    player_offsets = fit_player_offsets(
        histories,
        global_lambda,
    )

    # --------------------------------------------------------
    # STEP 2 - PLAYER + TYPE
    # --------------------------------------------------------

    type_options = []

    for lam in TYPE_LAMBDAS:
        type_offsets = fit_type_offsets(
            histories,
            player_offsets,
            lam,
        )

        p, _ = predict_hierarchical(
            validation,
            baseline,
            player_offsets,
            type_offsets,
        )

        row = register(
            "M6-Player-Type",
            p,
            {
                "global_lambda": global_lambda,
                "type_lambda": lam,
            },
        )

        type_options.append(row)

    best_type = min(
        type_options,
        key=selection_key,
    )

    type_lambda = best_type[
        "parameters"
    ]["type_lambda"]

    type_offsets = fit_type_offsets(
        histories,
        player_offsets,
        type_lambda,
    )

    # --------------------------------------------------------
    # STEP 3 - SPATIAL
    # --------------------------------------------------------

    spatial = build_spatial_histories(
        histories,
        player_offsets,
        type_offsets,
    )

    for bandwidth in BANDWIDTHS:
        for local_lambda in LOCAL_LAMBDAS:
            p, _ = predict_hierarchical(
                validation,
                baseline,
                player_offsets,
                type_offsets,
                spatial,
                bandwidth,
                local_lambda,
            )

            register(
                "M6-H",
                p,
                {
                    "global_lambda": (
                        global_lambda
                    ),
                    "type_lambda": (
                        type_lambda
                    ),
                    "bandwidth_m": bandwidth,
                    "local_lambda": local_lambda,
                },
            )

    # No automatic preference for complexity:
    # if global baseline has the best validation
    # score, we retain it.
    best = min(
        candidates,
        key=lambda row: (
            round(
                row["brier"],
                10,
            ),
            {
                "M6-Global": 0,
                "M6-Player": 1,
                "M6-Player-Type": 2,
                "M6-H": 3,
            }[row["name"]],
            row["log_loss"],
        ),
    )

    return {
        "best": best,
        "candidates": candidates,
        "internal_train_shots": len(
            internal_train
        ),
        "validation_shots": len(
            validation
        ),
        "validation_boundary": (
            boundary.isoformat()
        ),
        "usable_oof_shots": int(
            np.isfinite(oof).sum()
        ),
    }


# ============================================================
# FINAL FIT
# ============================================================

def fit_full_personalization(
    train,
    oof,
    selected,
):
    histories = build_histories(
        train,
        oof,
    )

    params = selected["parameters"]

    player_offsets = {}
    type_offsets = {}
    spatial = {}

    if selected["name"] != "M6-Global":
        player_offsets = fit_player_offsets(
            histories,
            params["global_lambda"],
        )

    if selected["name"] in (
        "M6-Player-Type",
        "M6-H",
    ):
        type_offsets = fit_type_offsets(
            histories,
            player_offsets,
            params["type_lambda"],
        )

    if selected["name"] == "M6-H":
        spatial = build_spatial_histories(
            histories,
            player_offsets,
            type_offsets,
        )

    return (
        histories,
        player_offsets,
        type_offsets,
        spatial,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== M6 HIERARCHICAL SPATIAL XG ====="
    )

    train = load_csv(
        TRAIN_FILE
    )

    test = load_csv(
        TEST_FILE
    )

    validate_data(
        train,
        test,
    )

    if not GLOBAL_MODEL_FILE.exists():
        raise FileNotFoundError(
            GLOBAL_MODEL_FILE
        )

    global_artifact = joblib.load(
        GLOBAL_MODEL_FILE
    )

    configuration = {
        "model_type": global_artifact[
            "model_type"
        ],
        "parameters": global_artifact[
            "parameters"
        ],
    }

    print(
        "\n===== INTERNAL VALIDATION ====="
    )

    validation_result = run_validation(
        train,
        configuration,
    )

    selected = validation_result["best"]

    print(
        "\n===== SELECTED MODEL ====="
    )
    print(
        selected["name"]
    )
    print(
        selected["parameters"]
    )

    write_csv(
        OUTPUT / "m6_h_validation.csv",
        [
            {
                "name": row["name"],
                **row["parameters"],
                "brier": row["brier"],
                "log_loss": row["log_loss"],
                "auc": row["auc"],
                "xg": row["xg"],
                "goals": row["goals"],
            }
            for row in validation_result[
                "candidates"
            ]
        ],
    )

    # --------------------------------------------------------
    # FULL TRAIN OOF
    # --------------------------------------------------------

    print(
        "\n===== FULL TRAIN HISTORICAL OOF ====="
    )

    oof = chronological_global_oof(
        train,
        configuration,
    )

    oof_rows = []

    for row, p in zip(train, oof):
        oof_rows.append({
            "event_id": row["event_id"],
            "match_id": row["match_id"],
            "match_date_utc": row[
                "match_date_utc"
            ],
            "player_id": row["player_id"],
            "player_name": row["player_name"],
            "finish_type": row["finish_type"],
            "x_m": row["x_m"],
            "y_m": row["y_m"],
            "is_goal": row["is_goal"],
            "m6_oof_xg": (
                float(p)
                if np.isfinite(p)
                else ""
            ),
        })

    write_csv(
        OUTPUT / "m6_h_historical_oof.csv",
        oof_rows,
    )

    (
        histories,
        player_offsets,
        type_offsets,
        spatial,
    ) = fit_full_personalization(
        train,
        oof,
        selected,
    )

    # --------------------------------------------------------
    # OFFICIAL TEST
    # --------------------------------------------------------

    print(
        "\n===== OFFICIAL TEST ====="
    )

    base_model = global_artifact[
        "model"
    ]

    baseline = predict_base(
        base_model,
        test,
        configuration["model_type"],
    )

    params = selected[
        "parameters"
    ]

    bandwidth = params.get(
        "bandwidth_m"
    )

    local_lambda = params.get(
        "local_lambda"
    )

    p, details = predict_hierarchical(
        test,
        baseline,
        player_offsets,
        type_offsets,
        spatial if spatial else None,
        bandwidth,
        local_lambda,
    )

    y = get_target(
        test
    )

    baseline_metrics = evaluate(
        y,
        baseline,
    )

    selected_metrics = evaluate(
        y,
        p,
    )

    print(
        "Global Brier:",
        baseline_metrics["brier"],
    )

    print(
        "Selected Brier:",
        selected_metrics["brier"],
    )

    print(
        "Global Log Loss:",
        baseline_metrics["log_loss"],
    )

    print(
        "Selected Log Loss:",
        selected_metrics["log_loss"],
    )

    prediction_rows = []

    for row, p0, p1, info in zip(
        test,
        baseline,
        p,
        details,
    ):
        prediction_rows.append({
            "event_id": row["event_id"],
            "match_id": row["match_id"],
            "player_id": row["player_id"],
            "player_name": row["player_name"],
            "preferred_foot": row[
                "preferred_foot"
            ],
            "shot_foot": row["shot_foot"],
            "finish_type": row["finish_type"],
            "x_m": row["x_m"],
            "y_m": row["y_m"],
            "is_goal": row["is_goal"],
            "xg_m6_global": float(p0),
            "xg_m6_selected": float(p1),
            **info,
        })

    write_csv(
        OUTPUT / "m6_h_test_predictions.csv",
        prediction_rows,
    )

    # --------------------------------------------------------
    # PLAYER OFFSET REPORT
    # --------------------------------------------------------

    player_names = {}

    for row in train:
        player_names[
            row["player_id"]
        ] = row["player_name"]

    offset_rows = []

    for player_id, history in histories.items():
        global_delta = player_offsets.get(
            player_id,
            0.0,
        )

        for finish_type in (
            "dominant_foot",
            "weak_foot",
            "head_or_other",
        ):
            mask = (
                history["type"] == finish_type
            )

            type_delta = type_offsets.get(
                (player_id, finish_type),
                0.0,
            )

            offset_rows.append({
                "player_id": player_id,
                "player_name": (
                    player_names.get(
                        player_id,
                        "",
                    )
                ),
                "finish_type": finish_type,
                "historical_player_shots": (
                    len(history["y"])
                ),
                "historical_type_shots": int(
                    mask.sum()
                ),
                "historical_type_goals": int(
                    history["y"][mask].sum()
                ),
                "historical_type_xg": float(
                    history["p"][mask].sum()
                ),
                "global_delta": global_delta,
                "type_delta": type_delta,
                "total_nonspatial_delta": (
                    global_delta + type_delta
                ),
            })

    write_csv(
        OUTPUT / "m6_h_player_offsets.csv",
        offset_rows,
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    joblib.dump(
        {
            "global_model": base_model,
            "global_model_type": (
                configuration["model_type"]
            ),
            "selected": selected,
            "player_offsets": player_offsets,
            "type_offsets": type_offsets,
            "spatial_histories": spatial,
            "historical_shots": len(
                train
            ),
            "usable_oof_shots": int(
                np.isfinite(oof).sum()
            ),
        },
        OUTPUT / "m6_h_model.joblib",
    )

    # --------------------------------------------------------
    # METRICS AND REPORT
    # --------------------------------------------------------

    metrics = {
        "validation": validation_result,
        "official_test": {
            "global": baseline_metrics,
            "selected": selected_metrics,
        },
        "historical_oof_shots": int(
            np.isfinite(oof).sum()
        ),
        "players_with_history": len(
            histories
        ),
    }

    (
        OUTPUT / "m6_h_metrics.json"
    ).write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== M6 HIERARCHICAL SPATIAL XG =====",
        "",
        f"Train shots: {len(train)}",
        f"Test shots: {len(test)}",
        f"Usable historical OOF: "
        f"{int(np.isfinite(oof).sum())}",
        f"Players with history: {len(histories)}",
        "",
        "===== INTERNAL VALIDATION =====",
    ]

    for row in validation_result["candidates"]:
        lines.append(
            f"{row['name']:17} "
            f"Brier={row['brier']:.6f} "
            f"LogLoss={row['log_loss']:.6f} "
            f"Params={row['parameters']}"
        )

    lines.extend([
        "",
        "===== SELECTED MODEL =====",
        selected["name"],
        str(selected["parameters"]),
        "",
        "===== OFFICIAL TEST =====",
        (
            f"Global: Brier="
            f"{baseline_metrics['brier']:.6f}, "
            f"LogLoss="
            f"{baseline_metrics['log_loss']:.6f}, "
            f"AUC={baseline_metrics['auc']:.6f}"
        ),
        (
            f"Selected: Brier="
            f"{selected_metrics['brier']:.6f}, "
            f"LogLoss="
            f"{selected_metrics['log_loss']:.6f}, "
            f"AUC={selected_metrics['auc']:.6f}"
        ),
        "",
        "===== INTERPRETATION =====",
        "",
        "Global reference is M6.",
        "Personalization uses historical global OOF.",
        "Player, type and spatial corrections are",
        "regularized separately.",
        "Sparse histories shrink towards global xG.",
        "Selection uses internal validation only.",
        "Test results are exploratory.",
        "",
        "Note: OOF warm-up events are not used",
        "to estimate player corrections.",
    ])

    report = "\n".join(
        lines
    )

    (
        OUTPUT / "m6_h_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + report
    )

    print(
        "\nResults saved in:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
