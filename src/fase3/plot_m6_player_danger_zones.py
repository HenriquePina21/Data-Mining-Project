
"""
M6 MULTI-MODEL PLAYER DANGER ZONES
==================================

Reuses the plotting functions from:
    src/fase3/plot_player_danger_zones.py

Supported models:
    M6-Global
    M6-Player
    M6-Player-Type
    M6-H

Physical shooting foot:
    right_foot
    left_foot
    head_or_other

Examples:
    python src/fase3/plot_m6_player_danger_zones.py --players "Salah" "Kane" "Mahrez"

    python src/fase3/plot_m6_player_danger_zones.py --models M6-H --players "Salah" "Kane" "Mahrez"

    python src/fase3/plot_m6_player_danger_zones.py --models M6-Global M6-H --body-part right_foot --players "Salah" "Kane"

Outputs:
    results/player_danger_maps/<model>/<body_part>/<players>/
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "src/fase3/models"

sys.path.insert(0, str(MODELS_DIR))


from m6_global_xg import (
    load_csv,
    make_features,
)

from m6_hierarchical_xg import (
    predict_hierarchical,
)

from plot_player_danger_zones import (
    create_grid,
    geometric_features,
    identify_zones,
    summarize_bands,
    save_individual_map,
    save_comparison,
    save_winner_map,
    slug,
)


TRAIN_FILE = (
    ROOT / "data/processed/m6/m6_train.csv"
)

MODEL_FILE = (
    ROOT
    / "results/m6/hierarchical"
    / "m6_h_model.joblib"
)

RESULTS_ROOT = (
    ROOT / "results/player_danger_maps"
)


SUPPORTED_MODELS = (
    "M6-Global",
    "M6-Player",
    "M6-Player-Type",
    "M6-H",
)

SUPPORTED_BODY_PARTS = (
    "right_foot",
    "left_foot",
    "head_or_other",
)


PITCH_WIDTH = 68.0
GOAL_X = 105.0


def normalize_name(value):
    text = unicodedata.normalize(
        "NFKD",
        str(value),
    )

    text = "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(
        r"\s+",
        " ",
        text.lower()
        .replace(".", "")
        .replace("-", " "),
    ).strip()


def save_csv(path, rows):
    if not rows:
        return

    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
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


def load_players():
    records = load_csv(TRAIN_FILE)

    players = {}

    for row in records:
        player_id = row["player_id"]

        if player_id not in players:
            players[player_id] = {
                "id": player_id,
                "name": row["player_name"],
                "preferred_foot": row[
                    "preferred_foot"
                ],
                "training_shots": 0,
            }

        players[player_id][
            "training_shots"
        ] += 1

    return players


def resolve_players(queries, players):
    selected = []
    used = set()

    for query in queries:
        query = str(query).strip()

        if query.isdigit():
            player_id = int(query)

            if player_id not in players:
                raise ValueError(
                    f"Player ID {player_id} "
                    f"not found in M6 training."
                )

        else:
            normalized = normalize_name(query)

            exact = [
                pid
                for pid, player in players.items()
                if normalize_name(
                    player["name"]
                ) == normalized
            ]

            matches = (
                exact
                if exact
                else [
                    pid
                    for pid, player in players.items()
                    if normalized in normalize_name(
                        player["name"]
                    )
                ]
            )

            if len(matches) != 1:
                candidates = "\n".join(
                    f"  {pid}: {players[pid]['name']}"
                    for pid in matches
                )

                raise ValueError(
                    f"Ambiguous player '{query}'.\n"
                    f"{candidates or 'No matches.'}\n"
                    "Use a numeric player ID."
                )

            player_id = matches[0]

        if player_id in used:
            raise ValueError(
                f"Duplicate player: {player_id}"
            )

        used.add(player_id)

        selected.append(
            dict(players[player_id])
        )

    if len(selected) < 2:
        raise ValueError(
            "Select at least two players."
        )

    return selected


def resolve_finish_type(
    preferred_foot,
    body_part,
):
    if body_part == "head_or_other":
        return (
            "head_or_other",
            "head_or_other",
        )

    shot_foot = (
        "right"
        if body_part == "right_foot"
        else "left"
    )

    if preferred_foot == "both":
        return shot_foot, "dominant_foot"

    if preferred_foot == shot_foot:
        return shot_foot, "dominant_foot"

    return shot_foot, "weak_foot"


def make_grid_records(
    player,
    X,
    Y,
    body_part,
):
    distance, angle = geometric_features(
        X,
        Y,
    )

    shot_foot, finish_type = (
        resolve_finish_type(
            player["preferred_foot"],
            body_part,
        )
    )

    lateral = Y - PITCH_WIDTH / 2.0

    sign = {
        "left": -1.0,
        "right": 1.0,
        "head_or_other": 0.0,
    }[shot_foot]

    records = []

    for x, y, d, a, lat in zip(
        X.ravel(),
        Y.ravel(),
        distance.ravel(),
        angle.ravel(),
        lateral.ravel(),
    ):
        records.append({
            "player_id": player["id"],
            "x_m": float(x),
            "y_m": float(y),
            "lateral_y_m": float(lat),
            "distance_to_goal_m": float(d),
            "shot_angle_deg": float(a),
            "foot_lateral_interaction": float(
                lat * sign
            ),
            "preferred_foot": player[
                "preferred_foot"
            ],
            "shot_foot": shot_foot,
            "finish_type": finish_type,
        })

    return records


class M6MapAdapter:
    def __init__(
        self,
        artifact,
        model_name,
        body_part,
    ):
        self.name = model_name
        self.body_part = body_part

        self.global_model = artifact[
            "global_model"
        ]

        self.global_model_type = artifact[
            "global_model_type"
        ]

        self.player_offsets = artifact[
            "player_offsets"
        ]

        self.type_offsets = artifact[
            "type_offsets"
        ]

        self.spatial_histories = artifact[
            "spatial_histories"
        ]

        self.selected = artifact[
            "selected"
        ]

        self.parameters = {
            "description": (
                "M6 global baseline with optional "
                "player, finish-type and spatial "
                "corrections"
            ),
            "model_variant": model_name,
            "global_model": (
                self.global_model_type
            ),
            "body_part": body_part,
            "selected_configuration": (
                self.selected["parameters"]
            ),
        }

    def predict(self, player, X, Y):
        records = make_grid_records(
            player,
            X,
            Y,
            self.body_part,
        )

        baseline = (
            self.global_model
            .predict_proba(
                make_features(
                    records,
                    self.global_model_type,
                )
            )[:, 1]
        )

        if self.name == "M6-Global":
            predicted = baseline
            details = None

        elif self.name == "M6-Player":
            predicted, details = (
                predict_hierarchical(
                    records,
                    baseline,
                    self.player_offsets,
                )
            )

        elif self.name == "M6-Player-Type":
            predicted, details = (
                predict_hierarchical(
                    records,
                    baseline,
                    self.player_offsets,
                    self.type_offsets,
                )
            )

        elif self.name == "M6-H":
            parameters = (
                self.selected["parameters"]
            )

            predicted, details = (
                predict_hierarchical(
                    records,
                    baseline,
                    self.player_offsets,
                    self.type_offsets,
                    self.spatial_histories,
                    parameters["bandwidth_m"],
                    parameters["local_lambda"],
                )
            )

        else:
            raise ValueError(
                f"Unsupported model: {self.name}"
            )

        predicted = np.asarray(
            predicted,
            dtype=float,
        ).reshape(X.shape)

        baseline = np.asarray(
            baseline,
            dtype=float,
        ).reshape(X.shape)

        if (
            not np.isfinite(predicted).all()
            or np.any(predicted < 0)
            or np.any(predicted > 1)
        ):
            raise ValueError(
                "Invalid M6 map predictions."
            )

        if details is None:
            weights = np.zeros_like(
                predicted
            )
            local_deltas = np.zeros_like(
                predicted
            )
        else:
            weights = np.asarray(
                [
                    item[
                        "effective_local_shots"
                    ]
                    for item in details
                ],
                dtype=float,
            ).reshape(X.shape)

            local_deltas = np.asarray(
                [
                    item["local_delta"]
                    for item in details
                ],
                dtype=float,
            ).reshape(X.shape)

        return {
            "probabilities": predicted,
            "baseline_probabilities": baseline,
            "local_weights": weights,
            "local_deltas": local_deltas,
            "delta_pp": (
                predicted - baseline
            ) * 100.0,
        }


def generate_maps(
    artifact,
    model_name,
    body_part,
    selected_players,
    step,
    resolution,
    min_advantage,
):
    model = M6MapAdapter(
        artifact,
        model_name,
        body_part,
    )

    players = [
        dict(player)
        for player in selected_players
    ]

    combination = "_vs_".join(
        slug(player["name"])
        for player in players
    )

    output_dir = (
        RESULTS_ROOT
        / slug(model_name)
        / body_part
        / combination
    )

    individual_dir = (
        output_dir / "individual"
    )

    individual_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, Y, dx, dy = create_grid(
        resolution
    )

    all_zones = []
    all_bands = []
    all_grid = []

    for player in players:
        print(
            f"  {player['name']} "
            f"({player['preferred_foot']})"
        )

        surface = model.predict(
            player,
            X,
            Y,
        )

        player["surface"] = surface

        player["zones"] = identify_zones(
            player,
            X,
            Y,
            surface,
            step,
            dx * dy,
        )

        player["bands"] = summarize_bands(
            player,
            surface,
            step,
            dx * dy,
        )

        all_zones.extend(
            player["zones"]
        )

        all_bands.extend(
            player["bands"]
        )

        save_individual_map(
            player,
            X,
            Y,
            step,
            individual_dir,
            model_name,
            body_part,
        )

        shot_foot, finish_type = (
            resolve_finish_type(
                player["preferred_foot"],
                body_part,
            )
        )

        for index in np.ndindex(X.shape):
            all_grid.append({
                "player_id": player["id"],
                "player_name": player["name"],
                "model": model_name,
                "preferred_foot": player[
                    "preferred_foot"
                ],
                "shot_foot": shot_foot,
                "finish_type": finish_type,
                "x_m": float(X[index]),
                "y_m": float(Y[index]),
                "global_xg": float(
                    surface[
                        "baseline_probabilities"
                    ][index]
                ),
                "predicted_xg": float(
                    surface["probabilities"][
                        index
                    ]
                ),
                "delta_pp": float(
                    surface["delta_pp"][
                        index
                    ]
                ),
                "effective_local_shots": float(
                    surface["local_weights"][
                        index
                    ]
                ),
                "local_delta_logodds": float(
                    surface["local_deltas"][
                        index
                    ]
                ),
            })

    save_comparison(
        players,
        X,
        Y,
        step,
        output_dir,
        model_name,
        body_part,
    )

    winners, inconclusive, total = (
        save_winner_map(
            players,
            output_dir,
            min_advantage,
            model_name,
            body_part,
        )
    )

    save_csv(
        output_dir / "danger_zones.csv",
        all_zones,
    )

    save_csv(
        output_dir / "danger_bands.csv",
        all_bands,
    )

    save_csv(
        output_dir / "best_player_summary.csv",
        winners,
    )

    save_csv(
        output_dir / "grid_predictions.csv",
        all_grid,
    )

    report = [
        "===== M6 PLAYER DANGER MAPS =====",
        "",
        f"Model: {model_name}",
        f"Body part: {body_part}",
        f"Grid resolution: {resolution} m",
        f"Probability bands: {step} pp",
        f"Minimum visual advantage: "
        f"{min_advantage} pp",
        "",
        "===== PLAYERS =====",
    ]

    for player in players:
        shot_foot, finish_type = (
            resolve_finish_type(
                player["preferred_foot"],
                body_part,
            )
        )

        report.extend([
            "",
            f"{player['name']}",
            f"  Player ID: {player['id']}",
            f"  Preferred foot: "
            f"{player['preferred_foot']}",
            f"  Shooting foot: {shot_foot}",
            f"  Finish type: {finish_type}",
            f"  M6 training shots: "
            f"{player['training_shots']}",
            f"  Minimum xG: "
            f"{player['surface']['probabilities'].min():.6f}",
            f"  Maximum xG: "
            f"{player['surface']['probabilities'].max():.6f}",
            f"  Mean absolute adjustment (pp): "
            f"{np.abs(player['surface']['delta_pp']).mean():.4f}",
            f"  Mean effective local shots: "
            f"{player['surface']['local_weights'].mean():.2f}",
        ])

    report.extend([
        "",
        "===== WINNER MAP =====",
    ])

    for row in winners:
        report.append(
            f"{row['player_name']}: "
            f"{row['percentage_of_half_pitch']:.2f}%"
        )

    report.append(
        "Below visual advantage threshold: "
        f"{100 * inconclusive / total:.2f}%"
    )

    report.extend([
        "",
        "===== LIMITATIONS =====",
        "Global probabilities can differ by player",
        "because preferred-foot classification differs.",
        "The same physical shooting foot is used",
        "for all players in each comparison.",
        "Both-footed players have two dominant feet.",
        "Head/other includes Wyscout tag 403.",
        "Spatial effective shots are diagnostic only.",
        "Winner differences are not significance tests.",
        "These maps can extrapolate to sparse regions.",
        "Do not interpret maps as causal advantages.",
    ])

    (
        output_dir / "danger_map_report.txt"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(
        f"Saved: {output_dir.relative_to(ROOT)}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(SUPPORTED_MODELS),
    )

    parser.add_argument(
        "--players",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--body-part",
        choices=SUPPORTED_BODY_PARTS,
        default=None,
        help=(
            "Omit to generate all three "
            "physical finishing types."
        ),
    )

    parser.add_argument(
        "--step",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--min-advantage",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    if not 0 < args.step <= 100:
        parser.error(
            "--step must be in (0,100]."
        )

    if args.resolution <= 0:
        parser.error(
            "--resolution must be positive."
        )

    if args.min_advantage < 0:
        parser.error(
            "--min-advantage must be >= 0."
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "First run the M6 hierarchical model."
        )

    artifact = joblib.load(
        MODEL_FILE
    )

    if artifact["selected"]["name"] != "M6-H":
        raise ValueError(
            "The saved hierarchical artifact "
            "does not contain a selected M6-H "
            "spatial configuration."
        )

    available_players = load_players()

    players = resolve_players(
        args.players,
        available_players,
    )

    body_parts = (
        [args.body_part]
        if args.body_part
        else list(SUPPORTED_BODY_PARTS)
    )

    print(
        "\n===== M6 DANGER MAPS ====="
    )

    print(
        f"Players: {len(players)}"
    )

    print(
        f"Models: {args.models}"
    )

    print(
        f"Finishing types: {body_parts}"
    )

    for model_name in args.models:
        for body_part in body_parts:
            print(
                f"\n[{model_name}] "
                f"[{body_part}]"
            )

            generate_maps(
                artifact,
                model_name,
                body_part,
                players,
                args.step,
                args.resolution,
                args.min_advantage,
            )

    print(
        "\nAll M6 danger maps completed."
    )


if __name__ == "__main__":
    main()
