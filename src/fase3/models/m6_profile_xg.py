
"""
M6-PROFILE: PLAYER DANGER PROFILE
================================

Goal:
    Estimate the goal probability for a given:
        - player
        - field position
        - physical shooting foot / head-or-other

M6-Global:
    Shared reference for the shot situation.

M6-Profile:
    M6-Global
    + player offset
    + player/finish-type offset
    + local spatial correction.

The model is trained for profiling, not for
evaluating the previously reserved official test.

Data:
    data/processed/m6/m6_train.csv
    data/processed/m6/m6_test.csv

Historical baseline probabilities:
    results/m6/hierarchical/m6_h_historical_oof.csv
    results/m6/global_test_predictions.csv

Existing validation-selected parameters:
    results/m6/hierarchical/m6_h_model.joblib

Run:
    python src/fase3/models/m6_profile_xg.py

Outputs:
    results/m6/profile/
        m6_profile_model.joblib
        profile_report.txt
        profile_metrics.json
        profile_players.csv
        profile_historical_probabilities.csv

Import:
    from m6_profile_xg import (
        load_profile,
        predict_profile,
        make_profile_queries,
    )
"""

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

MODELS_DIR = ROOT / "src/fase3/models"

sys.path.insert(
    0,
    str(MODELS_DIR),
)

from m6_global_xg import (
    load_csv,
    make_features,
    create_model,
    get_target,
)

from m6_hierarchical_xg import (
    build_histories,
    fit_player_offsets,
    fit_type_offsets,
    build_spatial_histories,
    predict_hierarchical,
)


DATA_DIR = ROOT / "data/processed/m6"

RESULTS_M6 = ROOT / "results/m6"

OUTPUT = RESULTS_M6 / "profile"

TRAIN_FILE = DATA_DIR / "m6_train.csv"
TEST_FILE = DATA_DIR / "m6_test.csv"

TRAIN_OOF_FILE = (
    RESULTS_M6
    / "hierarchical/m6_h_historical_oof.csv"
)

TEST_HISTORICAL_FILE = (
    RESULTS_M6
    / "global_test_predictions.csv"
)

PREVIOUS_MODEL_FILE = (
    RESULTS_M6
    / "hierarchical/m6_h_model.joblib"
)

PROFILE_MODEL_FILE = (
    OUTPUT / "m6_profile_model.joblib"
)


# ============================================================
# CONFIGURATION
# ============================================================

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

VALID_FEET = {
    "left",
    "right",
    "both",
}

VALID_SHOT_FEET = {
    "left",
    "right",
    "head_or_other",
}

VALID_FINISH_TYPES = {
    "dominant_foot",
    "weak_foot",
    "head_or_other",
}

MODEL_VERSION = "M6-Profile-v1"


# ============================================================
# UTILITIES
# ============================================================

def parse_date(value):
    return datetime.fromisoformat(
        str(value).replace(
            "Z",
            "+00:00",
        )
    )


def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = list(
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
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        return list(
            csv.DictReader(stream)
        )


def probability_valid(p):
    p = np.asarray(
        p,
        dtype=float,
    )

    if (
        not np.isfinite(p).all()
        or np.any(p < 0)
        or np.any(p > 1)
    ):
        raise ValueError(
            "Invalid xG probabilities."
        )

    return p


# ============================================================
# LOAD ALL CURRENTLY PREPARED HISTORY
# ============================================================

def load_all_history():
    train = load_csv(
        TRAIN_FILE
    )

    former_test = load_csv(
        TEST_FILE
    )

    records = train + former_test

    seen = set()
    preferred_feet = {}
    player_names = {}

    for row in records:
        event_id = row["event_id"]

        if event_id in seen:
            raise ValueError(
                f"Duplicate shot: {event_id}"
            )

        seen.add(event_id)

        player_id = row["player_id"]

        preferred = row[
            "preferred_foot"
        ]

        if preferred not in VALID_FEET:
            raise ValueError(
                f"Invalid preferred foot: "
                f"{player_id} -> {preferred}"
            )

        if row["finish_type"] not in (
            VALID_FINISH_TYPES
        ):
            raise ValueError(
                f"Invalid finish type: "
                f"{event_id}"
            )

        if player_id in preferred_feet:
            if (
                preferred_feet[player_id]
                != preferred
            ):
                raise ValueError(
                    "Conflicting preferred foot "
                    f"for player {player_id}"
                )

        preferred_feet[player_id] = (
            preferred
        )

        player_names[player_id] = (
            row["player_name"]
        )

    # The historical baselines for former-test
    # shots were generated with earlier records.
    # Check that the old chronological split
    # still has a valid temporal boundary.
    train_end = max(
        parse_date(
            row["match_date_utc"]
        )
        for row in train
    )

    test_start = min(
        parse_date(
            row["match_date_utc"]
        )
        for row in former_test
    )

    if train_end >= test_start:
        raise ValueError(
            "Historical prediction chronology "
            "is inconsistent."
        )

    print(
        f"Original training: {len(train)}"
    )

    print(
        f"Former test added: "
        f"{len(former_test)}"
    )

    print(
        f"Total prepared history: "
        f"{len(records)}"
    )

    print(
        f"Players: {len(preferred_feet)}"
    )

    return (
        train,
        former_test,
        records,
        preferred_feet,
        player_names,
    )


# ============================================================
# HISTORICAL OUT-OF-SAMPLE XG
# ============================================================

def load_historical_probabilities(
    train,
    former_test,
):
    """
    TRAIN:
        Expanding chronological M6 global OOF.
        Warm-up rows have no OOF estimate.

    FORMER TEST:
        M6 global predictions generated using
        the original pre-test training history.

    These probabilities are used to estimate
    player historical finishing corrections.

    The old official test is NOT evaluated here.
    """

    train_rows = read_csv(
        TRAIN_OOF_FILE
    )

    test_rows = read_csv(
        TEST_HISTORICAL_FILE
    )

    train_index = {}

    for row in train_rows:
        event_id = int(
            row["event_id"]
        )

        if event_id in train_index:
            raise ValueError(
                "Duplicate training OOF event."
            )

        train_index[event_id] = row

    test_index = {}

    for row in test_rows:
        event_id = int(
            row["event_id"]
        )

        if event_id in test_index:
            raise ValueError(
                "Duplicate former-test event."
            )

        test_index[event_id] = row

    if set(train_index) != {
        row["event_id"]
        for row in train
    }:
        raise ValueError(
            "Training OOF event IDs "
            "do not match the dataset."
        )

    if set(test_index) != {
        row["event_id"]
        for row in former_test
    }:
        raise ValueError(
            "Former-test prediction IDs "
            "do not match the dataset."
        )

    probabilities = []
    provenance = []

    for row in train:
        historical = train_index[
            row["event_id"]
        ]

        if (
            int(historical["is_goal"])
            != row["is_goal"]
            or int(historical["match_id"])
            != row["match_id"]
        ):
            raise ValueError(
                "Training OOF alignment error."
            )

        raw = historical[
            "m6_oof_xg"
        ].strip()

        if raw:
            probabilities.append(
                float(raw)
            )

            provenance.append(
                "chronological_oof"
            )
        else:
            probabilities.append(
                float("nan")
            )

            provenance.append(
                "warmup_no_oof"
            )

    for row in former_test:
        historical = test_index[
            row["event_id"]
        ]

        if (
            int(historical["is_goal"])
            != row["is_goal"]
            or int(historical["match_id"])
            != row["match_id"]
        ):
            raise ValueError(
                "Former-test alignment error."
            )

        probabilities.append(
            float(
                historical[
                    "m6_global_xg"
                ]
            )
        )

        provenance.append(
            "pre_test_global_prediction"
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    valid = np.isfinite(
        probabilities
    )

    probability_valid(
        probabilities[valid]
    )

    print(
        "Historical baseline predictions:",
        int(valid.sum()),
    )

    print(
        "No historical baseline:",
        int((~valid).sum()),
    )

    return (
        probabilities,
        provenance,
    )


# ============================================================
# TRAIN GLOBAL REFERENCE ON ALL PREPARED HISTORY
# ============================================================

def fit_final_global_model(
    records,
    previous_artifact,
):
    """
    Refit the previously selected global model
    with all prepared nonpenalty shots.

    We DO NOT choose new hyperparameters
    using the former official test.
    """

    model_type = previous_artifact[
        "global_model_type"
    ]

    previous_params = previous_artifact[
        "selected"
    ]["parameters"]

    # Global model parameters were selected
    # in the earlier M6 global experiment.
    global_metadata = joblib.load(
        RESULTS_M6
        / "m6_global_model.joblib"
    )

    if (
        model_type
        != global_metadata["model_type"]
    ):
        raise ValueError(
            "Global model versions mismatch."
        )

    global_params = global_metadata[
        "parameters"
    ]

    model = create_model(
        global_params
    )

    model.fit(
        make_features(
            records,
            model_type,
        ),
        get_target(records),
    )

    return (
        model,
        model_type,
        global_params,
        previous_params,
    )


# ============================================================
# FIT PLAYER PROFILE CORRECTIONS
# ============================================================

def fit_profiles(
    records,
    historical_probabilities,
    parameters,
):
    """
    Use historical out-of-sample reference xG
    to learn finishing offsets.

    Preserve the validation-selected
    regularization from M6-H.
    """

    histories = build_histories(
        records,
        historical_probabilities,
    )

    player_offsets = fit_player_offsets(
        histories,
        parameters[
            "global_lambda"
        ],
    )

    type_offsets = fit_type_offsets(
        histories,
        player_offsets,
        parameters[
            "type_lambda"
        ],
    )

    spatial_histories = build_spatial_histories(
        histories,
        player_offsets,
        type_offsets,
    )

    return (
        histories,
        player_offsets,
        type_offsets,
        spatial_histories,
    )


# ============================================================
# GEOMETRY AND FINISH TYPE
# ============================================================

def calculate_geometry(x, y):
    x = float(x)
    y = float(y)

    if not (
        0 <= x < PITCH_LENGTH
        and 0 <= y <= PITCH_WIDTH
    ):
        raise ValueError(
            f"Invalid pitch position: ({x}, {y})"
        )

    dx = PITCH_LENGTH - x

    lateral = (
        y - PITCH_WIDTH / 2.0
    )

    distance = math.hypot(
        dx,
        lateral,
    )

    denominator = (
        dx**2
        + lateral**2
        - (GOAL_WIDTH / 2.0)**2
    )

    angle = math.degrees(
        math.atan2(
            GOAL_WIDTH * dx,
            denominator,
        )
    )

    if angle < 0:
        angle += 180.0

    return {
        "x_m": x,
        "y_m": y,
        "lateral_y_m": lateral,
        "distance_to_goal_m": distance,
        "shot_angle_deg": angle,
    }


def classify_finish(
    preferred_foot,
    shot_foot,
):
    if shot_foot not in VALID_SHOT_FEET:
        raise ValueError(
            f"Invalid shot foot: {shot_foot}"
        )

    if preferred_foot not in VALID_FEET:
        raise ValueError(
            f"Unknown preferred foot: "
            f"{preferred_foot}"
        )

    if shot_foot == "head_or_other":
        return "head_or_other"

    if preferred_foot == "both":
        return "dominant_foot"

    if preferred_foot == shot_foot:
        return "dominant_foot"

    return "weak_foot"


def make_profile_queries(
    artifact,
    player_id,
    points,
    shot_foot,
):
    """
    Build prediction records for a player.

    points:
        iterable of (x_m, y_m)

    shot_foot:
        left, right, head_or_other
    """

    player_id = int(
        player_id
    )

    preferred_feet = artifact[
        "preferred_feet"
    ]

    if player_id not in preferred_feet:
        raise ValueError(
            f"Unknown profile player: "
            f"{player_id}"
        )

    preferred = preferred_feet[
        player_id
    ]

    finish = classify_finish(
        preferred,
        shot_foot,
    )

    sign = {
        "left": -1.0,
        "right": 1.0,
        "head_or_other": 0.0,
    }[shot_foot]

    queries = []

    for x, y in points:
        geometry = calculate_geometry(
            x,
            y,
        )

        queries.append({
            **geometry,
            "player_id": player_id,
            "preferred_foot": preferred,
            "shot_foot": shot_foot,
            "finish_type": finish,
            "foot_lateral_interaction": (
                geometry[
                    "lateral_y_m"
                ] * sign
            ),
        })

    return queries


# ============================================================
# PREDICT PLAYER DANGER
# ============================================================

def predict_profile(
    artifact,
    records,
):
    """
    Return:
        probabilities,
        diagnostic details

    The model combines:
        global xG
        player correction
        player/type correction
        player/type/local spatial correction

    All parameters are fixed from the
    earlier chronological validation.
    """

    if not records:
        return (
            np.asarray([], dtype=float),
            [],
        )

    model = artifact[
        "global_model"
    ]

    model_type = artifact[
        "global_model_type"
    ]

    features = make_features(
        records,
        model_type,
    )

    global_xg = (
        model.predict_proba(
            features
        )[:, 1]
    )

    parameters = artifact[
        "profile_parameters"
    ]

    predicted, details = predict_hierarchical(
        records,
        global_xg,
        artifact[
            "player_offsets"
        ],
        artifact[
            "type_offsets"
        ],
        artifact[
            "spatial_histories"
        ],
        parameters[
            "bandwidth_m"
        ],
        parameters[
            "local_lambda"
        ],
    )

    probability_valid(
        predicted
    )

    for i, detail in enumerate(details):
        detail[
            "global_xg"
        ] = float(
            global_xg[i]
        )

        detail[
            "profile_xg"
        ] = float(
            predicted[i]
        )

        detail[
            "difference_pp"
        ] = float(
            (
                predicted[i]
                - global_xg[i]
            ) * 100
        )

    return predicted, details


def load_profile():
    if not PROFILE_MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Profile not trained: "
            f"{PROFILE_MODEL_FILE}"
        )

    return joblib.load(
        PROFILE_MODEL_FILE
    )


# ============================================================
# PLAYER REPORT
# ============================================================

def build_player_report(
    records,
    histories,
    preferred_feet,
    player_names,
    player_offsets,
    type_offsets,
):
    counters = Counter(
        row["player_id"]
        for row in records
    )

    output = []

    for player_id in sorted(
        preferred_feet
    ):
        history = histories.get(
            player_id
        )

        total_oof = (
            len(history["y"])
            if history is not None
            else 0
        )

        for finish in (
            "dominant_foot",
            "weak_foot",
            "head_or_other",
        ):
            if history is None:
                shots = 0
                goals = 0
                expected = 0.0
            else:
                mask = (
                    history["type"]
                    == finish
                )

                shots = int(
                    mask.sum()
                )

                goals = int(
                    history["y"][
                        mask
                    ].sum()
                )

                expected = float(
                    history["p"][
                        mask
                    ].sum()
                )

            output.append({
                "player_id": player_id,
                "player_name": (
                    player_names.get(
                        player_id,
                        "",
                    )
                ),
                "preferred_foot": (
                    preferred_feet[
                        player_id
                    ]
                ),
                "all_prepared_shots": (
                    counters[player_id]
                ),
                "all_historical_oof_shots": (
                    total_oof
                ),
                "finish_type": finish,
                "historical_type_shots": (
                    shots
                ),
                "historical_type_goals": (
                    goals
                ),
                "historical_type_xg": (
                    expected
                ),
                "global_delta_logodds": (
                    player_offsets.get(
                        player_id,
                        0.0,
                    )
                ),
                "type_delta_logodds": (
                    type_offsets.get(
                        (
                            player_id,
                            finish,
                        ),
                        0.0,
                    )
                ),
            })

    return output


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== M6-PROFILE ====="
    )

    (
        train,
        former_test,
        records,
        preferred_feet,
        player_names,
    ) = load_all_history()

    if not PREVIOUS_MODEL_FILE.exists():
        raise FileNotFoundError(
            PREVIOUS_MODEL_FILE
        )

    previous = joblib.load(
        PREVIOUS_MODEL_FILE
    )

    if previous["selected"]["name"] != "M6-H":
        raise ValueError(
            "Expected the validation-selected "
            "M6-H configuration."
        )

    (
        historical_probabilities,
        provenance,
    ) = load_historical_probabilities(
        train,
        former_test,
    )

    (
        global_model,
        global_model_type,
        global_parameters,
        profile_parameters,
    ) = fit_final_global_model(
        records,
        previous,
    )

    print(
        "\n===== PERSONALIZATION ====="
    )

    print(
        "Regularization:",
        profile_parameters,
    )

    (
        histories,
        player_offsets,
        type_offsets,
        spatial_histories,
    ) = fit_profiles(
        records,
        historical_probabilities,
        profile_parameters,
    )

    print(
        "Players with historical OOF:",
        len(histories),
    )

    print(
        "Player/type spatial histories:",
        len(spatial_histories),
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    artifact = {
        "version": MODEL_VERSION,
        "global_model": global_model,
        "global_model_type": (
            global_model_type
        ),
        "global_parameters": (
            global_parameters
        ),
        "profile_parameters": (
            profile_parameters
        ),
        "player_offsets": (
            player_offsets
        ),
        "type_offsets": (
            type_offsets
        ),
        "spatial_histories": (
            spatial_histories
        ),
        "preferred_feet": (
            preferred_feet
        ),
        "player_names": (
            player_names
        ),
        "trained_shots": len(
            records
        ),
        "historical_oof_shots": int(
            np.isfinite(
                historical_probabilities
            ).sum()
        ),
        "historical_coverage": (
            "Prepared M6 train + former test. "
            "Not the entire original Wyscout archive."
        ),
    }

    joblib.dump(
        artifact,
        PROFILE_MODEL_FILE,
        compress=3,
    )

    # --------------------------------------------------------
    # HISTORICAL INPUT REPORT
    # --------------------------------------------------------

    historical_rows = []

    for row, p, source in zip(
        records,
        historical_probabilities,
        provenance,
    ):
        historical_rows.append({
            "event_id": row["event_id"],
            "match_id": row["match_id"],
            "match_date_utc": row[
                "match_date_utc"
            ],
            "competition": row[
                "competition"
            ],
            "player_id": row[
                "player_id"
            ],
            "player_name": row[
                "player_name"
            ],
            "preferred_foot": row[
                "preferred_foot"
            ],
            "shot_foot": row[
                "shot_foot"
            ],
            "finish_type": row[
                "finish_type"
            ],
            "x_m": row["x_m"],
            "y_m": row["y_m"],
            "is_goal": row[
                "is_goal"
            ],
            "historical_reference_xg": (
                float(p)
                if np.isfinite(p)
                else ""
            ),
            "reference_source": source,
        })

    save_csv(
        OUTPUT
        / "profile_historical_probabilities.csv",
        historical_rows,
    )

    player_report = build_player_report(
        records,
        histories,
        preferred_feet,
        player_names,
        player_offsets,
        type_offsets,
    )

    save_csv(
        OUTPUT / "profile_players.csv",
        player_report,
    )

    # --------------------------------------------------------
    # SAMPLE PREDICTIONS
    # --------------------------------------------------------

    examples = []

    for query in (
        "salah",
        "kane",
        "mahrez",
    ):
        matched = [
            pid
            for pid, name in player_names.items()
            if query in name.lower()
        ]

        if len(matched) != 1:
            continue

        pid = matched[0]

        preferred = preferred_feet[
            pid
        ]

        physical_foot = (
            preferred
            if preferred in (
                "left",
                "right",
            )
            else "right"
        )

        queries = make_profile_queries(
            artifact,
            pid,
            [(94.0, 34.0)],
            physical_foot,
        )

        predicted, details = predict_profile(
            artifact,
            queries,
        )

        examples.append({
            "player": (
                player_names[pid]
            ),
            "x_m": 94.0,
            "y_m": 34.0,
            "shot_foot": (
                physical_foot
            ),
            "global_xg": details[0][
                "global_xg"
            ],
            "profile_xg": float(
                predicted[0]
            ),
            "difference_pp": details[0][
                "difference_pp"
            ],
        })

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    usable = int(
        np.isfinite(
            historical_probabilities
        ).sum()
    )

    report_data = {
        "version": MODEL_VERSION,
        "objective": (
            "Individual danger maps by "
            "position and finishing type"
        ),
        "prepared_shots": len(
            records
        ),
        "original_train_shots": (
            len(train)
        ),
        "former_test_shots_added": (
            len(former_test)
        ),
        "usable_historical_probabilities": (
            usable
        ),
        "warmup_shots_without_oof": (
            len(records) - usable
        ),
        "players_in_prepared_history": (
            len(preferred_feet)
        ),
        "players_with_oof_history": (
            len(histories)
        ),
        "competitions": dict(
            Counter(
                row["competition"]
                for row in records
            )
        ),
        "global_model": (
            global_model_type
        ),
        "global_parameters": (
            global_parameters
        ),
        "profile_parameters": (
            profile_parameters
        ),
        "example_predictions": examples,
        "limitations": [
            "The original M6 prepared data "
            "does not contain all later matches "
            "from every Wyscout competition.",
            "Historical OOF warmup shots are "
            "excluded from personalized offsets.",
            "Personalization parameters were "
            "selected in earlier experiments.",
            "The former official test is now "
            "training history, not evaluation.",
            "Historical OOF baselines come from "
            "models trained with different "
            "amounts of earlier data.",
            "The global reference is refitted "
            "using all currently prepared shots.",
            "Maps describe model estimates, "
            "not statistically proven abilities.",
        ],
    }

    (
        OUTPUT / "profile_metrics.json"
    ).write_text(
        json.dumps(
            report_data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "===== M6-PROFILE =====",
        "",
        "Objective: Individual player danger maps",
        "",
        f"Prepared shots: {len(records)}",
        f"Original training: {len(train)}",
        f"Former test added: {len(former_test)}",
        f"Historical OOF shots: {usable}",
        f"Warmup without OOF: "
        f"{len(records) - usable}",
        f"Players: {len(preferred_feet)}",
        f"Players with OOF: {len(histories)}",
        "",
        f"Global model: {global_model_type}",
        f"Global parameters: {global_parameters}",
        f"Profile parameters: {profile_parameters}",
        "",
        "===== EXAMPLE PREDICTIONS =====",
    ]

    for item in examples:
        lines.append(
            f"{item['player']}: "
            f"Global={item['global_xg']:.4f}, "
            f"Profile={item['profile_xg']:.4f}, "
            f"Delta={item['difference_pp']:+.3f} pp"
        )

    lines.extend([
        "",
        "===== DATA COVERAGE =====",
        "",
        "This version uses all currently prepared",
        "M6 train and former-test shots.",
        "",
        "Later matches from other competitions",
        "excluded by the original March 2018",
        "cutoff are NOT yet included.",
        "",
        "The former official test is now used",
        "as historical training information.",
        "No official test metrics are reported.",
        "",
        "===== METHOD =====",
        "",
        "Global model refitted on prepared history.",
        "Player corrections from historical",
        "out-of-sample reference probabilities.",
        "Separate player and finish-type offsets.",
        "Gaussian spatial adjustment with fixed",
        "previously validation-selected parameters.",
        "",
        "===== INTERPRETATION =====",
        "",
        "The profile estimates goal probability",
        "given player, position and shot type.",
        "",
        "A high value may reflect an easy",
        "position rather than exceptional skill.",
        "Examine differences from the global",
        "reference and historical support.",
        "",
        "Head/other is Wyscout tag 403, not",
        "necessarily a pure header.",
        "",
        "No player-ranking significance claims.",
    ])

    report = "\n".join(
        lines
    )

    (
        OUTPUT / "profile_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + report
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
