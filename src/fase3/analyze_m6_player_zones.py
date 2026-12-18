
"""
M6-H PLAYER ZONE EXPLANATIONS
=============================

Explain three illustrative winning positions:
  1. Salah, right foot, inside penalty area
  2. Kane, right foot, penalty-area entrance
  3. Mahrez, left foot, upper side of plotted area

For each selected point:
- Compare Salah, Kane and Mahrez at identical x,y
- Decompose global/player/type/spatial probabilities
- Show global, type and local log-odds corrections
- Count historical OOF shots and goals
- Measure spatial neighborhood support
- Verify consistency with previously saved grid maps
- Show the nearest historical shots

No training, no hyperparameter tuning.

Required:
  results/m6/hierarchical/m6_h_model.joblib
  results/player_danger_maps/m6_h/<body_part>/<players>/
      grid_predictions.csv

Outputs:
  results/m6/zone_explanations/
      zone_report.txt
      zone_comparisons.csv
      zone_evidence.csv
      nearby_shots.csv
      selected_positions.csv

Run:
  python src/fase3/analyze_m6_player_zones.py
"""

import csv
import json
import math
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "src/fase3/models"),
)

from m6_global_xg import make_features
from m6_hierarchical_xg import (
    predict_hierarchical,
)


MODEL_FILE = (
    ROOT
    / "results/m6/hierarchical"
    / "m6_h_model.joblib"
)

MAP_ROOT = (
    ROOT
    / "results/player_danger_maps/m6_h"
)

OUTPUT = (
    ROOT
    / "results/m6/zone_explanations"
)

HALF_WIDTH = 34.0
GOAL_X = 105.0
GOAL_WIDTH = 7.32

MIN_ADVANTAGE_PP = 0.5

PLAYERS = (
    "Salah",
    "Kane",
    "Mahrez",
)

SCENARIOS = (
    {
        "id": "salah_right_inside",
        "title": "Salah — pé direito — interior da área",
        "winner": "Salah",
        "body_part": "right_foot",
        "target_x": 95.0,
        "target_y": 34.0,
        "x_range": (89.0, 102.0),
        "y_range": (24.0, 44.0),
    },
    {
        "id": "kane_right_entrance",
        "title": "Kane — pé direito — entrada da área",
        "winner": "Kane",
        "body_part": "right_foot",
        "target_x": 86.0,
        "target_y": 34.0,
        "x_range": (79.0, 90.0),
        "y_range": (24.0, 44.0),
    },
    {
        "id": "mahrez_left_upper",
        "title": "Mahrez — pé esquerdo — zona superior",
        "winner": "Mahrez",
        "body_part": "left_foot",
        "target_x": 95.0,
        "target_y": 46.0,
        "x_range": (89.0, 103.0),
        "y_range": (39.0, 58.0),
    },
)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def normalize(value):
    text = unicodedata.normalize(
        "NFKD",
        str(value),
    )

    return "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    ).lower()


def write_csv(path, rows):
    if not rows:
        return

    fields = list(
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
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{100 * value:.3f}%"


def pp(value):
    return f"{value:+.3f} pp"


def finish_type(preferred, shot):
    if shot == "head_or_other":
        return "head_or_other"

    if preferred == "both":
        return "dominant_foot"

    return (
        "dominant_foot"
        if preferred == shot
        else "weak_foot"
    )


def geometry(x, y):
    dx = GOAL_X - x
    lateral = y - HALF_WIDTH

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


# ============================================================
# READ SAVED MAPS
# ============================================================

def locate_map(body_part):
    base = MAP_ROOT / body_part

    if not base.exists():
        raise FileNotFoundError(
            f"Missing M6-H maps: {base}"
        )

    candidates = sorted(
        base.glob("*/grid_predictions.csv")
    )

    matches = []

    for path in candidates:
        try:
            rows = read_csv(path)
        except (OSError, ValueError):
            continue

        names = {
            normalize(row["player_name"])
            for row in rows
        }

        if all(
            any(
                normalize(query) in name
                for name in names
            )
            for query in PLAYERS
        ):
            matches.append(
                (path, rows)
            )

    if not matches:
        raise FileNotFoundError(
            f"No M6-H {body_part} grid found "
            "containing Salah, Kane and Mahrez."
        )

    # Prefer exactly three players.
    matches.sort(
        key=lambda item: (
            len({
                row["player_id"]
                for row in item[1]
            }) != 3,
            str(item[0]),
        )
    )

    return matches[0]


def index_grid(rows):
    by_player = defaultdict(dict)
    player_info = {}

    for row in rows:
        player_id = int(
            row["player_id"]
        )

        x = float(
            row["x_m"]
        )

        y = float(
            row["y_m"]
        )

        # Round only for locating matching grid cells.
        key = (
            round(x, 6),
            round(y, 6),
        )

        if key in by_player[player_id]:
            raise ValueError(
                "Duplicate player/grid position."
            )

        by_player[player_id][key] = {
            "x_m": x,
            "y_m": y,
            "probability": float(
                row["predicted_xg"]
            ),
            "global_xg": float(
                row["global_xg"]
            ),
        }

        player_info[player_id] = {
            "id": player_id,
            "name": row["player_name"],
            "preferred_foot": row[
                "preferred_foot"
            ],
        }

    if len(player_info) != 3:
        raise ValueError(
            "Expected exactly three players "
            "in the saved grid."
        )

    return by_player, player_info


def resolve_player(query, player_info):
    matches = [
        player_id
        for player_id, player in player_info.items()
        if normalize(query) in normalize(
            player["name"]
        )
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Cannot uniquely resolve: {query}"
        )

    return matches[0]


# ============================================================
# CHOOSE THREE EXPLANATION POINTS
# ============================================================

def choose_point(
    scenario,
    grid,
    player_info,
):
    winner_id = resolve_player(
        scenario["winner"],
        player_info,
    )

    player_ids = list(
        player_info
    )

    keys = set(
        grid[player_ids[0]]
    )

    for player_id in player_ids[1:]:
        keys &= set(
            grid[player_id]
        )

    candidates = []

    x_low, x_high = scenario[
        "x_range"
    ]

    y_low, y_high = scenario[
        "y_range"
    ]

    for key in keys:
        x, y = key

        if not (
            x_low <= x <= x_high
            and y_low <= y <= y_high
        ):
            continue

        probabilities = {
            pid: grid[pid][key][
                "probability"
            ]
            for pid in player_ids
        }

        ordered = sorted(
            probabilities.items(),
            key=lambda item: -item[1],
        )

        if ordered[0][0] != winner_id:
            continue

        advantage_pp = (
            ordered[0][1]
            - ordered[1][1]
        ) * 100.0

        if (
            advantage_pp
            < MIN_ADVANTAGE_PP
        ):
            continue

        target_distance = math.hypot(
            x - scenario["target_x"],
            y - scenario["target_y"],
        )

        candidates.append({
            "key": key,
            "x_m": x,
            "y_m": y,
            "winner_id": winner_id,
            "advantage_pp": advantage_pp,
            "target_distance_m": (
                target_distance
            ),
        })

    if not candidates:
        raise ValueError(
            f"No qualifying winner cell for "
            f"{scenario['id']} in the requested "
            "region. The map may use a different "
            "grid or player combination."
        )

    # Pick a representative point close to the
    # requested football region, not the location
    # with the largest possible predicted advantage.
    candidates.sort(
        key=lambda item: (
            item["target_distance_m"],
            -item["advantage_pp"],
        )
    )

    chosen = candidates[0]

    chosen["scenario_id"] = (
        scenario["id"]
    )

    chosen["scenario_title"] = (
        scenario["title"]
    )

    chosen["body_part"] = (
        scenario["body_part"]
    )

    chosen["eligible_cells"] = (
        len(candidates)
    )

    return chosen


# ============================================================
# RECREATE MODEL INPUT
# ============================================================

def scenario_record(
    player,
    x,
    y,
    body_part,
):
    if body_part == "head_or_other":
        shot = "head_or_other"

    elif body_part == "right_foot":
        shot = "right"

    else:
        shot = "left"

    geom = geometry(
        x,
        y,
    )

    sign = {
        "left": -1.0,
        "right": 1.0,
        "head_or_other": 0.0,
    }[shot]

    return {
        **geom,
        "player_id": player["id"],
        "preferred_foot": player[
            "preferred_foot"
        ],
        "shot_foot": shot,
        "finish_type": finish_type(
            player["preferred_foot"],
            shot,
        ),
        "foot_lateral_interaction": (
            geom["lateral_y_m"] * sign
        ),
    }


# ============================================================
# RECREATE ALL FOUR MODEL STAGES
# ============================================================

def explain_prediction(
    artifact,
    record,
):
    global_model = artifact[
        "global_model"
    ]

    global_type = artifact[
        "global_model_type"
    ]

    global_offsets = artifact[
        "player_offsets"
    ]

    type_offsets = artifact[
        "type_offsets"
    ]

    spatial = artifact[
        "spatial_histories"
    ]

    params = artifact[
        "selected"
    ]["parameters"]

    baseline = float(
        global_model.predict_proba(
            make_features(
                [record],
                global_type,
            )
        )[0, 1]
    )

    p_player, _ = predict_hierarchical(
        [record],
        [baseline],
        global_offsets,
    )

    p_type, _ = predict_hierarchical(
        [record],
        [baseline],
        global_offsets,
        type_offsets,
    )

    p_h, details = predict_hierarchical(
        [record],
        [baseline],
        global_offsets,
        type_offsets,
        spatial,
        params["bandwidth_m"],
        params["local_lambda"],
    )

    info = details[0]

    return {
        "global_xg": baseline,
        "player_xg": float(
            p_player[0]
        ),
        "player_type_xg": float(
            p_type[0]
        ),
        "hierarchical_xg": float(
            p_h[0]
        ),
        "global_delta_logodds": float(
            info["global_delta"]
        ),
        "type_delta_logodds": float(
            info["type_delta"]
        ),
        "local_delta_logodds": float(
            info["local_delta"]
        ),
        "effective_local_shots": float(
            info["effective_local_shots"]
        ),
        "nearby_historical_shots": int(
            info["nearby_historical_shots"]
        ),
        "global_to_player_pp": float(
            (p_player[0] - baseline) * 100
        ),
        "player_to_type_pp": float(
            (p_type[0] - p_player[0]) * 100
        ),
        "type_to_spatial_pp": float(
            (p_h[0] - p_type[0]) * 100
        ),
        "total_delta_pp": float(
            (p_h[0] - baseline) * 100
        ),
    }


# ============================================================
# HISTORICAL EVIDENCE
# ============================================================

def get_historical_evidence(
    artifact,
    record,
    scenario_id,
    player_name,
):
    """
    Analyze only the historical OOF records
    actually retained in the trained M6-H.

    Local residual probabilities in the artifact
    are already corrected by player/type offsets.
    """

    key = (
        record["player_id"],
        record["finish_type"],
    )

    spatial = artifact[
        "spatial_histories"
    ]

    radius = (
        3.0
        * artifact["selected"][
            "parameters"
        ]["bandwidth_m"]
    )

    bandwidth = artifact[
        "selected"
    ]["parameters"][
        "bandwidth_m"
    ]

    # Total player history across types is not
    # stored in the serialized spatial dictionary
    # as a single array, so sum the type histories.
    player_shots = sum(
        item["shots"]
        for (pid, _), item in spatial.items()
        if pid == record["player_id"]
    )

    if key not in spatial:
        evidence = {
            "scenario_id": scenario_id,
            "player_id": record["player_id"],
            "player_name": player_name,
            "finish_type": record[
                "finish_type"
            ],
            "historical_oof_player_shots": (
                player_shots
            ),
            "historical_oof_type_shots": 0,
            "historical_oof_type_goals": 0,
            "historical_oof_type_adjusted_xg": 0.0,
            "historical_shots_within_18m": 0,
            "sum_kernel_weights": 0.0,
            "effective_kernel_shots": 0.0,
            "weighted_observed_goals": 0.0,
            "weighted_expected_goals": 0.0,
            "weighted_residual": 0.0,
            "weighted_information": 0.0,
        }

        return evidence, []

    history = spatial[key]

    xy = history["xy"]

    y = history["y"]

    p = history["p"]

    distances = np.linalg.norm(
        xy - np.array([
            record["x_m"],
            record["y_m"],
        ]),
        axis=1,
    )

    weights = np.exp(
        -0.5
        * (distances / bandwidth)**2
    )

    within = distances <= radius

    # These are precisely the shots the local
    # prediction is allowed to use.
    local_weights = weights[within]
    local_y = y[within]
    local_p = p[within]

    weight_sum = float(
        local_weights.sum()
    )

    squared_sum = float(
        np.sum(local_weights**2)
    )

    effective = (
        weight_sum**2 / squared_sum
        if squared_sum > 0
        else 0.0
    )

    weighted_goals = float(
        np.dot(
            local_weights,
            local_y,
        )
    )

    weighted_xg = float(
        np.dot(
            local_weights,
            local_p,
        )
    )

    information = float(
        np.sum(
            local_weights
            * local_p
            * (1.0 - local_p)
        )
    )

    evidence = {
        "scenario_id": scenario_id,
        "player_id": record["player_id"],
        "player_name": player_name,
        "finish_type": record["finish_type"],
        "historical_oof_player_shots": (
            int(player_shots)
        ),
        "historical_oof_type_shots": (
            int(history["shots"])
        ),
        "historical_oof_type_goals": int(
            y.sum()
        ),
        "historical_oof_type_adjusted_xg": (
            float(p.sum())
        ),
        "historical_shots_within_18m": (
            int(within.sum())
        ),
        "sum_kernel_weights": weight_sum,
        "effective_kernel_shots": effective,
        "weighted_observed_goals": (
            weighted_goals
        ),
        "weighted_expected_goals": (
            weighted_xg
        ),
        "weighted_residual": (
            weighted_goals - weighted_xg
        ),
        "weighted_information": information,
    }

    nearest = np.argsort(
        distances
    )[:10]

    nearby_rows = []

    for index in nearest:
        nearby_rows.append({
            "scenario_id": scenario_id,
            "player_id": record["player_id"],
            "player_name": player_name,
            "finish_type": record[
                "finish_type"
            ],
            "historical_x_m": float(
                xy[index, 0]
            ),
            "historical_y_m": float(
                xy[index, 1]
            ),
            "distance_m": float(
                distances[index]
            ),
            "within_kernel_radius": (
                bool(within[index])
            ),
            "kernel_weight": (
                float(weights[index])
                if within[index]
                else 0.0
            ),
            "is_goal": int(
                y[index]
            ),
            "adjusted_historical_xg": float(
                p[index]
            ),
        })

    return evidence, nearby_rows


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            MODEL_FILE
        )

    artifact = joblib.load(
        MODEL_FILE
    )

    if artifact["selected"]["name"] != "M6-H":
        raise ValueError(
            "Saved model is not M6-H."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    grids = {}

    for body_part in (
        "right_foot",
        "left_foot",
    ):
        path, rows = locate_map(
            body_part
        )

        grid, players = index_grid(
            rows
        )

        grids[body_part] = (
            grid,
            players,
        )

        print(
            f"Loaded {body_part}: "
            f"{path.relative_to(ROOT)}"
        )

    positions = []
    comparisons = []
    evidence_rows = []
    nearby_rows = []
    report = [
        "===== M6-H PLAYER ZONE EXPLANATIONS =====",
        "",
        "These are illustrative positions selected",
        "from previously generated winner maps.",
        "They are not independent validation results.",
        "",
    ]

    for scenario in SCENARIOS:
        grid, player_info = grids[
            scenario["body_part"]
        ]

        chosen = choose_point(
            scenario,
            grid,
            player_info,
        )

        positions.append(
            chosen
        )

        key = chosen["key"]

        x, y = key

        report.extend([
            "=" * 70,
            scenario["title"],
            "=" * 70,
            "",
            f"Position: x={x:.2f}m, y={y:.2f}m",
            f"Winner advantage: "
            f"{chosen['advantage_pp']:.3f} pp",
            f"Eligible grid cells in region: "
            f"{chosen['eligible_cells']}",
            "",
        ])

        player_results = []

        for query in PLAYERS:
            player_id = resolve_player(
                query,
                player_info,
            )

            player = player_info[
                player_id
            ]

            record = scenario_record(
                player,
                x,
                y,
                scenario["body_part"],
            )

            result = explain_prediction(
                artifact,
                record,
            )

            saved = grid[
                player_id
            ][key]

            # Ensure we are explaining the same
            # model surface as the published map.
            if not np.isclose(
                result["hierarchical_xg"],
                saved["probability"],
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(
                    "Model/map predictions differ for "
                    f"{player['name']} at {(x, y)}. "
                    "Regenerate the maps with the "
                    "current M6-H artifact."
                )

            evidence, nearest = (
                get_historical_evidence(
                    artifact,
                    record,
                    scenario["id"],
                    player["name"],
                )
            )

            # Verify evidence calculation matches
            # the prediction function's own count.
            if not np.isclose(
                evidence[
                    "effective_kernel_shots"
                ],
                result[
                    "effective_local_shots"
                ],
                atol=1e-7,
                rtol=0,
            ):
                raise ValueError(
                    "Effective shot count mismatch."
                )

            comparison = {
                "scenario_id": (
                    scenario["id"]
                ),
                "scenario_title": (
                    scenario["title"]
                ),
                "x_m": x,
                "y_m": y,
                "body_part": (
                    scenario["body_part"]
                ),
                "player_id": player_id,
                "player_name": (
                    player["name"]
                ),
                "preferred_foot": (
                    player["preferred_foot"]
                ),
                "finish_type": (
                    record["finish_type"]
                ),
                **result,
            }

            comparisons.append(
                comparison
            )

            evidence_rows.append(
                evidence
            )

            nearby_rows.extend(
                nearest
            )

            player_results.append(
                (comparison, evidence)
            )

        # Sort by final probability.
        player_results.sort(
            key=lambda item: -item[0][
                "hierarchical_xg"
            ]
        )

        report.extend([
            "===== COMPARISON AT IDENTICAL POSITION =====",
            "",
            (
                f"{'Player':17} {'Global':>9} "
                f"{'Player':>9} {'Type':>9} "
                f"{'M6-H':>9}"
            ),
        ])

        for comparison, evidence in player_results:
            report.append(
                f"{comparison['player_name'][:17]:17} "
                f"{100*comparison['global_xg']:8.3f}% "
                f"{100*comparison['player_xg']:8.3f}% "
                f"{100*comparison['player_type_xg']:8.3f}% "
                f"{100*comparison['hierarchical_xg']:8.3f}%"
            )

        report.extend([
            "",
            "===== WHY DO THE PROBABILITIES CHANGE? =====",
            "",
        ])

        for comparison, evidence in player_results:
            report.extend([
                f"{comparison['player_name']}",
                (
                    f"  Finish type: "
                    f"{comparison['finish_type']}"
                ),
                (
                    "  Global -> Player: "
                    + pp(
                        comparison[
                            "global_to_player_pp"
                        ]
                    )
                ),
                (
                    "  Player -> Type:  "
                    + pp(
                        comparison[
                            "player_to_type_pp"
                        ]
                    )
                ),
                (
                    "  Type -> Spatial: "
                    + pp(
                        comparison[
                            "type_to_spatial_pp"
                        ]
                    )
                ),
                (
                    "  Total adjustment: "
                    + pp(
                        comparison[
                            "total_delta_pp"
                        ]
                    )
                ),
                (
                    "  Log-odds corrections "
                    "(global/type/local): "
                    f"{comparison['global_delta_logodds']:+.4f} / "
                    f"{comparison['type_delta_logodds']:+.4f} / "
                    f"{comparison['local_delta_logodds']:+.4f}"
                ),
                "",
                "  HISTORICAL EVIDENCE",
                (
                    "  All player OOF shots: "
                    f"{evidence['historical_oof_player_shots']}"
                ),
                (
                    "  Same-type OOF shots: "
                    f"{evidence['historical_oof_type_shots']}"
                ),
                (
                    "  Same-type goals: "
                    f"{evidence['historical_oof_type_goals']}"
                ),
                (
                    "  Same-type adjusted xG: "
                    f"{evidence['historical_oof_type_adjusted_xg']:.3f}"
                ),
                (
                    "  Shots within 18m: "
                    f"{evidence['historical_shots_within_18m']}"
                ),
                (
                    "  Sum of Gaussian weights: "
                    f"{evidence['sum_kernel_weights']:.4f}"
                ),
                (
                    "  Effective weighted shots: "
                    f"{evidence['effective_kernel_shots']:.2f}"
                ),
                (
                    "  Weighted goals - expected: "
                    f"{evidence['weighted_residual']:+.4f}"
                ),
                (
                    "  Weighted information: "
                    f"{evidence['weighted_information']:.4f}"
                ),
                "",
            ])

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    write_csv(
        OUTPUT / "selected_positions.csv",
        [
            {
                key: value
                for key, value in point.items()
                if key != "key"
            }
            for point in positions
        ],
    )

    write_csv(
        OUTPUT / "zone_comparisons.csv",
        comparisons,
    )

    write_csv(
        OUTPUT / "zone_evidence.csv",
        evidence_rows,
    )

    write_csv(
        OUTPUT / "nearby_shots.csv",
        nearby_rows,
    )

    report.extend([
        "=" * 70,
        "===== METHODOLOGICAL LIMITATIONS =====",
        "",
        "1. Positions were selected from prediction",
        "   maps; this is descriptive, not testing.",
        "2. The same physical foot and coordinates",
        "   are used for each player comparison.",
        "3. Global probability may differ because",
        "   dominant/weak classification differs.",
        "4. Historical OOF excludes warm-up events.",
        "5. Local records are already adjusted by",
        "   fitted player and type corrections.",
        "6. Sum of kernel weights and Kish effective",
        "   shots measure different things.",
        "7. Sparse or remote evidence must not be",
        "   interpreted as player superiority.",
        "8. Head/other is not pure heading.",
        "9. Maps express estimates, not significance.",
    ])

    text = "\n".join(
        report
    )

    (
        OUTPUT / "zone_report.txt"
    ).write_text(
        text + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + text
    )

    print(
        "\nGenerated files:"
    )

    for path in sorted(
        OUTPUT.glob("*")
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
