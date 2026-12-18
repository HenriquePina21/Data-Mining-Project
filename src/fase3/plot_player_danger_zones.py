
"""
MULTI-MODEL PLAYER DANGER ZONES
================================

Supported models:
    M1    - Geometric xG
    M2    - Global player correction
    M3.1  - Spatial observed/expected ratio
    M4    - Local logistic correction
    M4.1  - Hierarchical geometric xG
    M5    - Geometry + body part
    M5-G  - M5 + global player correction
    M5.1  - M5 + global + spatial correction

Examples:

python src/fase3/plot_player_danger_zones.py --model M5 --body-part left_foot --players "Mahrez" "Kane" "Salah"

python src/fase3/plot_player_danger_zones.py --model M5-G --body-part right_foot --players "Kane" "Salah" "Hazard"

python src/fase3/plot_player_danger_zones.py --model M5.1 --body-part left_foot --players "Mahrez" "Kane" "Salah" --min-advantage 0.5

python src/fase3/plot_player_danger_zones.py --model M4.1 --players "Kane" "Wilson"

Outputs:
    results/player_danger_maps/
        <model>/<body_part>/<player_combination>/
            individual/
            player_comparison.png
            best_player_by_position.png
            danger_zones.csv
            danger_bands.csv
            best_player_summary.csv
            danger_map_report.txt

IMPORTANT:
    - M5, M5-G and M5.1 require --body-part.
    - Old models do not use --body-part.
    - M2 and M3.1 reconstruct historical corrections.
    - Winner maps show predicted advantages, not
      statistically significant player differences.
"""

import argparse
import csv
import json
import math
import re
import sys
import unicodedata

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib import colors, patches

from scipy.ndimage import (
    label as connected_components,
    distance_transform_edt,
)


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "src" / "fase3" / "models"

sys.path.insert(0, str(MODELS_DIR))


from m4_local_logistic_xg import (
    read_shots,
    train_m1,
    build_histories,
    predict_m4,
    sigmoid,
    logit,
)

from m41_hierarchical_xg import (
    fit_global_deltas,
    predict_hierarchical,
)

from m5_body_part_xg import (
    BodyPartXG,
)

from m51_hierarchical_body_part_xg import (
    build_player_histories,
    selected_m5_c,
)


# ============================================================
# FILE PATHS
# ============================================================

TRAIN_FILE = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_train.csv"
)

SPATIAL_FILE = (
    ROOT
    / "data/processed/modeling"
    / "premier_league_spatial_shots.csv"
)

OOF_FILE = (
    ROOT
    / "results/m4_local_logistic"
    / "m4_historical_oof.csv"
)

M4_METRICS_FILE = (
    ROOT
    / "results/m4_local_logistic"
    / "m4_metrics.json"
)

M41_METRICS_FILE = (
    ROOT
    / "results/m41_hierarchical"
    / "m41_metrics.json"
)

M31_METRICS_FILE = (
    ROOT
    / "results/m31_spatial_coordinates"
    / "m31_metrics.json"
)

M51_OOF_FILE = (
    ROOT
    / "results/m51_hierarchical_body_part"
    / "m51_historical_oof.csv"
)

M51_METRICS_FILE = (
    ROOT
    / "results/m51_hierarchical_body_part"
    / "m51_metrics.json"
)

M5_ABLATION_METRICS_FILE = (
    ROOT
    / "results/m5_ablation"
    / "ablation_metrics.json"
)

RESULTS_ROOT = (
    ROOT
    / "results/player_danger_maps"
)


# ============================================================
# CONFIGURATION
# ============================================================

SUPPORTED_MODELS = {
    "M1",
    "M2",
    "M3.1",
    "M4",
    "M4.1",
    "M5",
    "M5-G",
    "M5.1",
}

BODY_PART_MODELS = {
    "M5",
    "M5-G",
    "M5.1",
}

SUPPORTED_BODY_PARTS = {
    "right_foot",
    "left_foot",
    "head_or_other",
}

BODY_PART_LABELS = {
    "right_foot": "Pé direito",
    "left_foot": "Pé esquerdo",
    "head_or_other": "Cabeça/outra",
}

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

HALF_START = PITCH_LENGTH / 2.0

GOAL_X = PITCH_LENGTH
GOAL_Y = PITCH_WIDTH / 2.0

GOAL_WIDTH = 7.32

DEFAULT_STEP = 5.0
DEFAULT_RESOLUTION = 1.0

# Minimum area for zone labels.
MIN_LABEL_AREA = 25.0

# Maximum number of labels per individual map.
MAX_LABELS = 9

# Minimum advantage in percentage points.
DEFAULT_MIN_ADVANTAGE = 0.5

DPI = 180

PROBABILITY_CMAP = plt.get_cmap("YlOrRd")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_name(value):
    text = unicodedata.normalize(
        "NFKD",
        str(value),
    )

    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )

    return re.sub(
        r"\s+",
        " ",
        text.lower()
        .replace(".", "")
        .replace("-", " "),
    ).strip()


def slug(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        normalize_name(value),
    ).strip("_")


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


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_aligned_oof(
    train,
    path,
    probability_column,
):
    """
    Load historical OOF probabilities aligned by
    event_id to the official training records.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing historical OOF: {path}"
        )

    saved = {}

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if probability_column not in (
            reader.fieldnames or []
        ):
            raise ValueError(
                f"Missing column {probability_column} "
                f"in {path}"
            )

        for row in reader:
            event_id = int(
                row["event_id"]
            )

            if event_id in saved:
                raise ValueError(
                    f"Duplicate OOF event: {event_id}"
                )

            raw = row[
                probability_column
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
            "Historical OOF event IDs do not "
            "match official training."
        )

    result = np.asarray([
        saved[record["event_id"]]
        for record in train
    ], dtype=float)

    valid = np.isfinite(result)

    if np.any(
        (result[valid] < 0)
        | (result[valid] > 1)
    ):
        raise ValueError(
            "Invalid historical OOF probabilities."
        )

    return result


# ============================================================
# LOAD TRAINING AND SPATIAL DATA
# ============================================================

def load_training_data():
    print(
        "\nLoading official training data..."
    )

    train = read_shots(
        TRAIN_FILE
    )

    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(
            f"Missing spatial cache: {SPATIAL_FILE}"
        )

    by_event = {
        record["event_id"]: record
        for record in train
    }

    names = {}
    recovered = set()

    with SPATIAL_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "event_id",
            "x_m",
            "y_m",
        }

        if not required.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "Invalid spatial cache columns."
            )

        for row in reader:
            event_id = int(
                row["event_id"]
            )

            if event_id not in by_event:
                continue

            if event_id in recovered:
                raise ValueError(
                    f"Duplicate spatial event: "
                    f"{event_id}"
                )

            recovered.add(event_id)

            record = by_event[event_id]

            record["x_m"] = float(
                row["x_m"]
            )

            record["y_m"] = float(
                row["y_m"]
            )

            name = row.get(
                "player_name",
                "",
            ).strip()

            record["player_name"] = name

            player_id = record["player_id"]

            if player_id is not None and name:
                names.setdefault(
                    player_id,
                    name,
                )

    expected = set(by_event)

    if recovered != expected:
        raise ValueError(
            f"Spatial cache missing "
            f"{len(expected - recovered)} "
            f"training shots."
        )

    for record in train:
        x = record["x_m"]
        y = record["y_m"]

        if not (
            np.isfinite(x)
            and np.isfinite(y)
            and 0 <= x <= PITCH_LENGTH
            and 0 <= y <= PITCH_WIDTH
        ):
            raise ValueError(
                f"Invalid coordinates for "
                f"event {record['event_id']}"
            )

    print(
        f"Training shots: {len(train)}"
    )

    print(
        f"Players with names: {len(names)}"
    )

    return train, names


# ============================================================
# HISTORICAL OOF LOADERS
# ============================================================

def load_oof(train):
    return load_aligned_oof(
        train,
        OOF_FILE,
        "geometric_oof_xg",
    )


def load_m51_oof(train):
    return load_aligned_oof(
        train,
        M51_OOF_FILE,
        "m5_oof_xg",
    )


# ============================================================
# PLAYER RESOLUTION
# ============================================================

def resolve_player(
    query,
    names,
    available_ids,
):
    query = str(query).strip()

    if query.isdigit():
        player_id = int(query)

        if player_id not in available_ids:
            raise ValueError(
                f"Player ID {player_id} "
                f"not available."
            )

        return player_id

    normalized = normalize_name(query)

    exact = [
        pid
        for pid, name in names.items()
        if (
            normalize_name(name) == normalized
            and pid in available_ids
        )
    ]

    if len(exact) == 1:
        return exact[0]

    matches = (
        exact
        if exact
        else [
            pid
            for pid, name in names.items()
            if (
                normalized
                in normalize_name(name)
                and pid in available_ids
            )
        ]
    )

    if len(matches) == 1:
        return matches[0]

    candidates = "\n".join(
        f"  {pid}: {names[pid]}"
        for pid in matches
    )

    raise ValueError(
        f"Cannot uniquely resolve '{query}'.\n"
        f"{candidates or 'No candidates found.'}\n"
        "Use a numeric player ID."
    )


def resolve_players(
    queries,
    names,
    train,
):
    available = {
        record["player_id"]
        for record in train
        if record["player_id"] is not None
    }

    players = []
    used = set()

    for query in queries:
        player_id = resolve_player(
            query,
            names,
            available,
        )

        if player_id in used:
            raise ValueError(
                f"Duplicate player: {player_id}"
            )

        used.add(player_id)

        players.append({
            "id": player_id,
            "name": names.get(
                player_id,
                str(player_id),
            ),
        })

    if len(players) < 2:
        raise ValueError(
            "Specify at least two players."
        )

    return players


# ============================================================
# PITCH GRID
# ============================================================

def create_grid(resolution):
    nx = max(
        2,
        math.ceil(
            (PITCH_LENGTH - HALF_START)
            / resolution
        ),
    )

    ny = max(
        2,
        math.ceil(
            PITCH_WIDTH / resolution
        ),
    )

    dx = (
        PITCH_LENGTH - HALF_START
    ) / nx

    dy = PITCH_WIDTH / ny

    x = (
        HALF_START
        + (np.arange(nx) + 0.5) * dx
    )

    y = (
        (np.arange(ny) + 0.5) * dy
    )

    X, Y = np.meshgrid(
        x,
        y,
    )

    return X, Y, dx, dy


def geometric_features(X, Y):
    dx = GOAL_X - X

    post_lower = (
        GOAL_Y - GOAL_WIDTH / 2
    )

    post_upper = (
        GOAL_Y + GOAL_WIDTH / 2
    )

    distance = np.hypot(
        GOAL_X - X,
        GOAL_Y - Y,
    )

    cross = GOAL_WIDTH * dx

    dot = (
        dx ** 2
        + (post_lower - Y)
        * (post_upper - Y)
    )

    angle = np.degrees(
        np.arctan2(
            np.abs(cross),
            dot,
        )
    )

    return distance, angle


# ============================================================
# MODEL ADAPTER
# ============================================================

class ModelAdapter:
    """
    Unified predictor for all eight models.

    baseline(X, Y)
        returns a geometric/body-part baseline.

    predict(player_id, X, Y, baseline)
        returns:
            probabilities
            local_weights
    """

    def __init__(
        self,
        model_name,
        train,
        body_part=None,
    ):
        self.name = model_name

        self.train = train

        self.body_part = body_part

        self.geometric_model = train_m1(
            train
        )

        self.m5_model = None

        self.histories = {}

        self.global_deltas = {}

        self.parameters = {}

        self._prepare()

    # --------------------------------------------------------
    # PREPARE MODEL
    # --------------------------------------------------------

    def _prepare(self):

        # ====================================================
        # M1
        # ====================================================

        if self.name == "M1":
            self.parameters = {
                "description": "Geometric M1"
            }
            return

        # ====================================================
        # M2
        # ====================================================

        if self.name == "M2":
            features = np.asarray([
                [
                    record["distance"],
                    record["angle"],
                ]
                for record in self.train
            ])

            historical_xg = (
                self.geometric_model
                .predict_proba(features)[:, 1]
            )

            self.histories = build_histories(
                self.train,
                historical_xg,
            )

            self.parameters = {
                "description": (
                    "Reconstructed global M2 correction"
                ),
                "global_lambda": 5.0,
            }

            self.global_deltas = fit_global_deltas(
                self.histories,
                self.parameters["global_lambda"],
            )

            return

        # ====================================================
        # M3.1
        # ====================================================

        if self.name == "M3.1":
            metadata = read_json(
                M31_METRICS_FILE
            )

            config = metadata[
                "selected_configuration"
            ]

            if config["model"] != "M3.1":
                raise ValueError(
                    "Unexpected M3.1 configuration."
                )

            self.parameters = {
                "description": (
                    "Spatial observed/expected ratio"
                ),
                "bandwidth": float(
                    config["bandwidth_m"]
                ),
                "alpha": float(
                    config["alpha"]
                ),
            }

            features = np.asarray([
                [
                    record["distance"],
                    record["angle"],
                ]
                for record in self.train
            ])

            historical_xg = (
                self.geometric_model
                .predict_proba(features)[:, 1]
            )

            self.histories = build_histories(
                self.train,
                historical_xg,
            )

            return

        # ====================================================
        # M4
        # ====================================================

        if self.name == "M4":
            config = read_json(
                M4_METRICS_FILE
            )["selected_configuration"]

            if config["model"] != "M4":
                raise ValueError(
                    "Unexpected M4 configuration."
                )

            self.parameters = {
                "description": "Local logistic M4",
                "bandwidth": float(
                    config["bandwidth_m"]
                ),
                "local_lambda": float(
                    config["lambda"]
                ),
            }

            self.histories = build_histories(
                self.train,
                load_oof(self.train),
            )

            return

        # ====================================================
        # M4.1
        # ====================================================

        if self.name == "M4.1":
            metadata = read_json(
                M41_METRICS_FILE
            )

            config = metadata[
                "internal_validation"
            ]["best_personalized"]

            self.parameters = {
                "description": (
                    "Hierarchical global + local M4.1"
                ),
                "bandwidth": float(
                    config["bandwidth_m"]
                ),
                "global_lambda": float(
                    config["global_lambda"]
                ),
                "local_lambda": float(
                    config["local_lambda"]
                ),
                "validation_brier": float(
                    config["brier"]
                ),
            }

            self.histories = build_histories(
                self.train,
                load_oof(self.train),
            )

            self.global_deltas = fit_global_deltas(
                self.histories,
                self.parameters["global_lambda"],
            )

            return

        # ====================================================
        # M5 / M5-G / M5.1
        # ====================================================

        if self.name in BODY_PART_MODELS:

            if self.body_part not in SUPPORTED_BODY_PARTS:
                raise ValueError(
                    "M5 models require --body-part."
                )

            c = selected_m5_c()

            # Attach the body part only to training
            # records when fitting M5.
            #
            # Reuse the same diagnostic cache that
            # was used for the original M5 experiment.
            from m5_body_part_xg import (
                BODY_PART_FILE,
            )

            if not BODY_PART_FILE.exists():
                raise FileNotFoundError(
                    f"Missing: {BODY_PART_FILE}"
                )

            train_by_event = {
                record["event_id"]: record
                for record in self.train
            }

            attached = set()

            with BODY_PART_FILE.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:

                reader = csv.DictReader(file)

                for row in reader:
                    event_id = int(
                        row["event_id"]
                    )

                    if event_id not in train_by_event:
                        continue

                    if event_id in attached:
                        raise ValueError(
                            f"Duplicate body part: {event_id}"
                        )

                    attached.add(event_id)

                    record = train_by_event[
                        event_id
                    ]

                    body_part = row[
                        "body_part"
                    ]

                    if body_part not in SUPPORTED_BODY_PARTS:
                        raise ValueError(
                            f"Invalid body part: {event_id}"
                        )

                    if (
                        row["split"] != "train"
                        or int(row["match_id"])
                        != record["match_id"]
                        or int(row["is_goal"])
                        != record["goal"]
                    ):
                        raise ValueError(
                            f"Body-part alignment error: "
                            f"{event_id}"
                        )

                    record["body_part"] = body_part

            if attached != set(train_by_event):
                raise ValueError(
                    "Missing training body-part records."
                )

            self.m5_model = BodyPartXG(
                c
            ).fit(self.train)

            self.parameters = {
                "description": (
                    "Geometry + body part"
                ),
                "body_part": self.body_part,
                "m5_c": c,
            }

            # M5: no player-specific correction.
            if self.name == "M5":
                return

            # M5-G / M5.1: same chronological
            # historical M5 predictions.
            historical_oof = load_m51_oof(
                self.train
            )

            self.histories = build_player_histories(
                self.train,
                historical_oof,
            )

            print(
                "M5 historical OOF shots:",
                int(np.isfinite(
                    historical_oof
                ).sum()),
            )

            print(
                "Players with OOF history:",
                len(self.histories),
            )

            # =================================================
            # M5-G
            # =================================================

            if self.name == "M5-G":
                metadata = read_json(
                    M5_ABLATION_METRICS_FILE
                )

                configuration = metadata[
                    "internal_validation"
                ]["best_global"]

                global_lambda = float(
                    configuration["global_lambda"]
                )

                self.global_deltas = fit_global_deltas(
                    self.histories,
                    global_lambda,
                )

                self.parameters.update({
                    "description": (
                        "M5 + global player correction"
                    ),
                    "global_lambda": global_lambda,
                    "validation_brier": float(
                        configuration["brier"]
                    ),
                })

                return

            # =================================================
            # M5.1
            # =================================================

            if self.name == "M5.1":
                metadata = read_json(
                    M51_METRICS_FILE
                )

                configuration = metadata[
                    "internal_validation"
                ]["best_personalized"]

                global_lambda = float(
                    configuration["global_lambda"]
                )

                local_lambda = float(
                    configuration["local_lambda"]
                )

                bandwidth = float(
                    configuration["bandwidth_m"]
                )

                self.global_deltas = fit_global_deltas(
                    self.histories,
                    global_lambda,
                )

                self.parameters.update({
                    "description": (
                        "M5 + global + spatial correction"
                    ),
                    "global_lambda": global_lambda,
                    "local_lambda": local_lambda,
                    "bandwidth": bandwidth,
                    "validation_brier": float(
                        configuration["brier"]
                    ),
                })

                return

        raise ValueError(
            f"Unsupported model: {self.name}"
        )

    # --------------------------------------------------------
    # BASELINE
    # --------------------------------------------------------

    def baseline(self, X, Y):
        distance, angle = geometric_features(
            X, Y
        )

        # M5-based models use body-part information.
        if self.name in BODY_PART_MODELS:

            records = [
                {
                    "distance": float(d),
                    "angle": float(a),
                    "body_part": self.body_part,
                }
                for d, a in zip(
                    distance.ravel(),
                    angle.ravel(),
                )
            ]

            return np.asarray(
                self.m5_model.predict(records),
                dtype=float,
            ).reshape(X.shape)

        # Older models use the original M1 geometry.
        features = np.column_stack([
            distance.ravel(),
            angle.ravel(),
        ])

        return (
            self.geometric_model
            .predict_proba(features)[:, 1]
            .reshape(X.shape)
        )

    # --------------------------------------------------------
    # PREDICT PLAYER SURFACE
    # --------------------------------------------------------

    def predict(
        self,
        player_id,
        X,
        Y,
        baseline,
    ):

        # M1 and M5 are independent of player ID.
        if self.name in {"M1", "M5"}:
            return {
                "probabilities": baseline.copy(),
                "local_weights": np.zeros_like(
                    baseline
                ),
            }

        # M2 and M5-G use global log-odds correction.
        if self.name in {"M2", "M5-G"}:

            delta = self.global_deltas.get(
                player_id,
                0.0,
            )

            probabilities = sigmoid(
                logit(baseline) + delta
            )

            history = self.histories.get(
                player_id
            )

            weight = (
                len(history)
                if history is not None
                else 0
            )

            return {
                "probabilities": np.asarray(
                    probabilities,
                    dtype=float,
                ),
                "local_weights": np.full_like(
                    baseline,
                    weight,
                    dtype=float,
                ),
            }

        if self.name == "M3.1":
            probabilities, weights = (
                self._predict_m31(
                    player_id,
                    X,
                    Y,
                    baseline,
                )
            )

            return {
                "probabilities": probabilities,
                "local_weights": weights,
            }

        # Spatial models evaluate each grid location.
        queries = [
            {
                "player_id": player_id,
                "x_m": float(x),
                "y_m": float(y),
            }
            for x, y in zip(
                X.ravel(),
                Y.ravel(),
            )
        ]

        if self.name == "M4":
            predicted, details = predict_m4(
                queries,
                baseline.ravel(),
                self.histories,
                self.parameters["bandwidth"],
                self.parameters["local_lambda"],
            )

        elif self.name in {"M4.1", "M5.1"}:
            predicted, details = predict_hierarchical(
                queries,
                baseline.ravel(),
                self.histories,
                self.global_deltas,
                self.parameters["bandwidth"],
                self.parameters["local_lambda"],
            )

        else:
            raise ValueError(
                f"Invalid spatial model: {self.name}"
            )

        probabilities = np.asarray(
            predicted,
            dtype=float,
        ).reshape(X.shape)

        weights = np.asarray(
            [
                detail["local_weight"]
                for detail in details
            ],
            dtype=float,
        ).reshape(X.shape)

        return {
            "probabilities": probabilities,
            "local_weights": weights,
        }

    # --------------------------------------------------------
    # M3.1 SPATIAL PREDICTION
    # --------------------------------------------------------

    def _predict_m31(
        self,
        player_id,
        X,
        Y,
        baseline,
    ):
        history = self.histories.get(
            player_id
        )

        if history is None:
            return (
                baseline.copy(),
                np.zeros_like(baseline),
            )

        bandwidth = self.parameters[
            "bandwidth"
        ]

        alpha = self.parameters[
            "alpha"
        ]

        probabilities = np.empty_like(
            baseline,
            dtype=float,
        )

        weights_sum = np.empty_like(
            baseline,
            dtype=float,
        )

        for index in np.ndindex(X.shape):
            dx = history[:, 0] - X[index]
            dy = history[:, 1] - Y[index]

            distance_squared = (
                dx ** 2 + dy ** 2
            )

            weights = np.exp(
                -distance_squared
                / (2 * bandwidth ** 2)
            )

            local_goals = float(
                np.dot(
                    weights,
                    history[:, 2],
                )
            )

            local_xg = float(
                np.dot(
                    weights,
                    history[:, 3],
                )
            )

            ratio = (
                (local_goals + alpha)
                / (local_xg + alpha)
            )

            p = float(
                baseline[index]
            )

            probabilities[index] = (
                ratio * p
                / (1 - p + ratio * p)
            )

            weights_sum[index] = (
                weights.sum()
            )

        return probabilities, weights_sum


# ============================================================
# DANGER ZONE IDENTIFICATION
# ============================================================

def identify_zones(
    player,
    X,
    Y,
    surface,
    step,
    cell_area,
):
    probabilities = surface[
        "probabilities"
    ]

    weights = surface[
        "local_weights"
    ]

    number_of_bands = math.ceil(
        100 / step
    )

    bands = np.minimum(
        np.floor(
            probabilities * 100 / step
        ).astype(int),
        number_of_bands - 1,
    )

    connectivity = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ])

    zones = []
    zone_id = 1

    for band in range(number_of_bands):
        mask = bands == band

        components, count = connected_components(
            mask,
            structure=connectivity,
        )

        for component in range(
            1,
            count + 1,
        ):
            region = (
                components == component
            )

            if not np.any(region):
                continue

            values = probabilities[
                region
            ]

            depths = distance_transform_edt(
                region
            )

            label_index = np.unravel_index(
                np.argmax(depths),
                depths.shape,
            )

            zones.append({
                "player_id": player["id"],
                "player_name": player["name"],
                "zone_id": zone_id,
                "band_start_pct": (
                    band * step
                ),
                "band_end_pct": min(
                    100.0,
                    (band + 1) * step,
                ),
                "mean_probability_pct": float(
                    values.mean() * 100
                ),
                "area_m2": float(
                    region.sum() * cell_area
                ),
                "mean_local_weight": float(
                    weights[region].mean()
                ),
                "label_x_m": float(
                    X[label_index]
                ),
                "label_y_m": float(
                    Y[label_index]
                ),
            })

            zone_id += 1

    return zones


def summarize_bands(
    player,
    surface,
    step,
    cell_area,
):
    probabilities = (
        surface["probabilities"] * 100
    )

    weights = surface[
        "local_weights"
    ]

    rows = []

    for lower in np.arange(
        0,
        100,
        step,
    ):
        upper = min(
            100,
            lower + step,
        )

        mask = (
            (probabilities >= lower)
            & (probabilities < upper)
        )

        if upper == 100:
            mask |= (
                probabilities == 100
            )

        if not np.any(mask):
            continue

        rows.append({
            "player_id": player["id"],
            "player_name": player["name"],
            "band_start_pct": float(lower),
            "band_end_pct": float(upper),
            "mean_probability_pct": float(
                probabilities[mask].mean()
            ),
            "area_m2": float(
                mask.sum() * cell_area
            ),
            "mean_local_weight": float(
                weights[mask].mean()
            ),
        })

    return rows


# ============================================================
# PITCH DRAWING
# ============================================================

def draw_pitch(ax):
    line = {
        "edgecolor": "white",
        "linewidth": 1.4,
        "fill": False,
        "zorder": 10,
    }

    # Field boundaries.
    ax.add_patch(
        patches.Rectangle(
            (HALF_START, 0),
            PITCH_LENGTH - HALF_START,
            PITCH_WIDTH,
            **line,
        )
    )

    # Center circle visible at halfway.
    ax.add_patch(
        patches.Arc(
            (HALF_START, GOAL_Y),
            18.3,
            18.3,
            theta1=-90,
            theta2=90,
            edgecolor="white",
            linewidth=1.4,
            zorder=10,
        )
    )

    # Penalty area.
    ax.add_patch(
        patches.Rectangle(
            (
                GOAL_X - 16.5,
                13.84,
            ),
            16.5,
            40.32,
            **line,
        )
    )

    # Six-yard box.
    ax.add_patch(
        patches.Rectangle(
            (
                GOAL_X - 5.5,
                24.84,
            ),
            5.5,
            18.32,
            **line,
        )
    )

    # Penalty spot.
    penalty_x = (
        GOAL_X - 11.0
    )

    ax.plot(
        penalty_x,
        GOAL_Y,
        "wo",
        markersize=3,
        zorder=11,
    )

    # Penalty arc.
    radius = 9.15

    angle_limit = math.acos(
        (
            (GOAL_X - 16.5)
            - penalty_x
        ) / radius
    )

    theta = np.linspace(
        angle_limit,
        2 * math.pi - angle_limit,
        150,
    )

    ax.plot(
        penalty_x + radius * np.cos(theta),
        GOAL_Y + radius * np.sin(theta),
        color="white",
        linewidth=1.4,
        zorder=10,
    )

    # Goal.
    ax.add_patch(
        patches.Rectangle(
            (
                GOAL_X,
                GOAL_Y - GOAL_WIDTH / 2,
            ),
            1.5,
            GOAL_WIDTH,
            facecolor="#243746",
            edgecolor="white",
            linewidth=2,
            zorder=12,
        )
    )

    ax.set_xlim(
        HALF_START - 0.5,
        GOAL_X + 2.5,
    )

    ax.set_ylim(
        -0.5,
        PITCH_WIDTH + 0.5,
    )

    ax.set_aspect("equal")

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


# ============================================================
# PROBABILITY MAPS
# ============================================================

def choose_label_zones(zones):
    eligible = [
        zone
        for zone in zones
        if (
            zone["area_m2"]
            >= MIN_LABEL_AREA
        )
    ]

    eligible.sort(
        key=lambda zone: (
            -zone["area_m2"]
        )
    )

    selected = []
    used_bands = set()

    for zone in eligible:
        band = zone[
            "band_start_pct"
        ]

        if band in used_bands:
            continue

        selected.append(zone)
        used_bands.add(band)

        if len(selected) >= MAX_LABELS:
            break

    return selected


def draw_probability_map(
    ax,
    X,
    Y,
    player,
    step,
):
    probabilities = (
        player["surface"]["probabilities"]
        * 100
    )

    levels = np.append(
        np.arange(
            0,
            100,
            step,
        ),
        100,
    )

    ax.contourf(
        X,
        Y,
        probabilities,
        levels=levels,
        cmap=PROBABILITY_CMAP,
        vmin=0,
        vmax=100,
        extend="max",
        zorder=1,
    )

    valid_levels = levels[
        (levels > probabilities.min())
        & (levels < probabilities.max())
    ]

    if len(valid_levels):
        ax.contour(
            X,
            Y,
            probabilities,
            levels=valid_levels,
            colors="#374151",
            linewidths=0.4,
            alpha=0.5,
            zorder=3,
        )

    draw_pitch(ax)

    for zone in choose_label_zones(player["zones"]):
        ax.text(
            zone["label_x_m"],
            zone["label_y_m"],
            f"{zone['mean_probability_pct']:.1f}%",
            fontsize=8,
            color="white",
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "#182a36",
                "edgecolor": "none",
                "alpha": 0.87,
            },
            zorder=20,
        )

    ax.set_title(
        player["name"],
        fontsize=13,
        fontweight="bold",
        pad=10,
    )


def model_title(
    model_name,
    body_part,
):
    if body_part is None:
        return model_name

    return (
        f"{model_name} — "
        f"{BODY_PART_LABELS[body_part]}"
    )


def save_individual_map(
    player,
    X,
    Y,
    step,
    output_dir,
    model_name,
    body_part,
):
    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_probability_map(
        ax,
        X,
        Y,
        player,
        step,
    )

    fig.suptitle(
        "Mapa de perigo — "
        + model_title(
            model_name,
            body_part,
        ),
        fontsize=17,
        fontweight="bold",
    )

    scalar = plt.cm.ScalarMappable(
        norm=colors.Normalize(
            0,
            100,
        ),
        cmap=PROBABILITY_CMAP,
    )

    scalar.set_array([])

    fig.colorbar(
        scalar,
        ax=ax,
        orientation="horizontal",
        fraction=0.035,
        pad=0.06,
        label=(
            "Probabilidade de golo (%)"
        ),
    )

    filename = (
        f"{slug(player['name'])}_zones.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_comparison(
    players,
    X,
    Y,
    step,
    output_dir,
    model_name,
    body_part,
):
    n = len(players)

    columns = min(3, n)
    rows = math.ceil(n / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(
            6.0 * columns,
            7.0 * rows + 1.3,
        ),
        squeeze=False,
    )

    flat_axes = axes.ravel()

    for i, player in enumerate(players):
        draw_probability_map(
            flat_axes[i],
            X,
            Y,
            player,
            step,
        )

    for i in range(
        n,
        len(flat_axes),
    ):
        flat_axes[i].axis("off")

    fig.suptitle(
        "Comparação espacial — "
        + model_title(
            model_name,
            body_part,
        ),
        fontsize=18,
        fontweight="bold",
        y=0.99,
    )

    scalar = plt.cm.ScalarMappable(
        norm=colors.Normalize(
            0,
            100,
        ),
        cmap=PROBABILITY_CMAP,
    )

    scalar.set_array([])

    colorbar = fig.colorbar(
        scalar,
        ax=flat_axes[:n].tolist(),
        orientation="horizontal",
        fraction=0.022,
        pad=0.045,
        aspect=55,
    )

    colorbar.set_label(
        "Probabilidade estimada de golo (%)"
    )

    fig.savefig(
        output_dir
        / "player_comparison.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# WINNER MAP
# ============================================================

def save_winner_map(
    players,
    output_dir,
    min_advantage,
    model_name,
    body_part,
):
    surfaces = np.stack(
        [
            player["surface"]["probabilities"]
            for player in players
        ],
        axis=0,
    )

    winner = np.argmax(
        surfaces,
        axis=0,
    )

    ranked = np.sort(
        surfaces,
        axis=0,
    )

    difference = (
        ranked[-1] - ranked[-2]
    ) * 100

    # 0 = below minimum advantage.
    # 1..n = winning player.
    labels = winner + 1

    labels = np.where(
        difference >= min_advantage,
        labels,
        0,
    )

    n = len(players)

    palette = [
        "#d9dde1",
        *[
            plt.get_cmap("tab20")(
                i / max(n - 1, 1)
            )
            for i in range(n)
        ],
    ]

    cmap = colors.ListedColormap(
        palette
    )

    norm = colors.BoundaryNorm(
        np.arange(
            -0.5,
            n + 1.5,
            1,
        ),
        cmap.N,
    )

    fig, ax = plt.subplots(
        figsize=(11, 10)
    )

    ax.imshow(
        labels,
        origin="lower",
        extent=[
            HALF_START,
            GOAL_X,
            0,
            PITCH_WIDTH,
        ],
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        zorder=1,
    )

    draw_pitch(ax)

    ax.set_title(
        "Melhor jogador por posição — "
        + model_title(
            model_name,
            body_part,
        ),
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    handles = [
        patches.Patch(
            color=palette[0],
            label=(
                f"Diferença inferior a "
                f"{min_advantage:g} pp"
            ),
        )
    ]

    for i, player in enumerate(players):
        handles.append(
            patches.Patch(
                color=palette[i + 1],
                label=player["name"],
            )
        )

    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            -0.04,
        ),
        ncol=min(
            3,
            len(handles),
        ),
        fontsize=10,
        frameon=False,
    )

    fig.savefig(
        output_dir
        / "best_player_by_position.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    total = labels.size

    summary = []

    for i, player in enumerate(players):
        count = int(
            (labels == i + 1).sum()
        )

        summary.append({
            "model": model_name,
            "body_part": (
                body_part or "not_applicable"
            ),
            "player_id": player["id"],
            "player_name": player["name"],
            "positions_with_advantage": count,
            "percentage_of_half_pitch": (
                100 * count / total
            ),
        })

    inconclusive = int(
        (labels == 0).sum()
    )

    return summary, inconclusive, total


# ============================================================
# TEXT REPORT
# ============================================================

def create_report(
    model,
    players,
    step,
    resolution,
    min_advantage,
    winners,
    inconclusive,
    total,
    output_dir,
):
    lines = [
        "===== PLAYER DANGER MAP =====",
        "",
        f"Model: {model.name}",
        f"Description: "
        f"{model.parameters.get('description', '')}",
        f"Body part: "
        f"{model.body_part or 'not_applicable'}",
        "",
        f"Players: {len(players)}",
        f"Probability bands: {step:g} pp",
        f"Grid resolution: {resolution:g} m",
        f"Minimum visual advantage: "
        f"{min_advantage:g} pp",
        "Pitch: Opponent half only",
        "Opponent goal: Right",
        "",
        "===== MODEL PARAMETERS =====",
        "",
        json.dumps(
            model.parameters,
            indent=2,
            ensure_ascii=False,
        ),
        "",
        "===== DANGER BANDS =====",
    ]

    for player in players:
        lines.extend([
            "",
            "-" * 55,
            player["name"],
            "-" * 55,
            f"Connected zones: "
            f"{len(player['zones'])}",
            "",
            "Band       Mean probability    Area (m2)",
        ])

        for band in player["bands"]:
            lines.append(
                f"{band['band_start_pct']:>4.0f}-"
                f"{band['band_end_pct']:<4.0f}% "
                f"{band['mean_probability_pct']:>12.2f}% "
                f"{band['area_m2']:>13.1f}"
            )

    lines.extend([
        "",
        "===== BEST PLAYER BY POSITION =====",
        "",
    ])

    for row in winners:
        lines.append(
            f"{row['player_name']}: "
            f"{row['percentage_of_half_pitch']:.2f}%"
        )

    lines.append(
        "No clear visual advantage: "
        f"{100 * inconclusive / total:.2f}%"
    )

    lines.extend([
        "",
        "===== LIMITATIONS =====",
        "",
        "1. Same shot coordinates for all players.",
        "2. Probabilities are model estimates.",
        "3. Zone means are not observed goal rates.",
        "4. Winner map is not a significance test.",
        "5. Gray means difference below threshold.",
        "6. M1 and M5 do not distinguish players.",
        "7. M2 and M5-G use global corrections.",
        "8. M3.1, M4, M4.1, M5.1 use spatial history.",
        "9. Maps extrapolate into low-data regions.",
        "10. M5 maps require a fixed body part.",
        "11. Tag 403 is head OR other body part.",
        "12. M2/M3.1 corrections are reconstructed.",
        "13. Historical results may be exploratory.",
        "14. Player rankings are not proven abilities.",
        "15. M5-G uses validation-selected global",
        "    lambda, not the test-best lambda.",
    ])

    report = "\n".join(lines)

    report_path = (
        output_dir
        / "danger_map_report.txt"
    )

    report_path.write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate football player danger maps "
            "using a selected xG model."
        )
    )

    parser.add_argument(
        "--model",
        required=True,
        help=(
            "M1, M2, M3.1, M4, M4.1, "
            "M5, M5-G, M5.1"
        ),
    )

    parser.add_argument(
        "--players",
        nargs="+",
        required=True,
        help=(
            "Two or more player names or numeric IDs"
        ),
    )

    parser.add_argument(
        "--body-part",
        choices=sorted(
            SUPPORTED_BODY_PARTS
        ),
        default=None,
        help=(
            "Required for M5, M5-G and M5.1. "
            "right_foot, left_foot, head_or_other"
        ),
    )

    parser.add_argument(
        "--step",
        type=float,
        default=DEFAULT_STEP,
        help=(
            "Width of probability bands "
            "in percentage points. Default: 5"
        ),
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=DEFAULT_RESOLUTION,
        help=(
            "Grid resolution in metres. "
            "Default: 1"
        ),
    )

    parser.add_argument(
        "--min-advantage",
        type=float,
        default=DEFAULT_MIN_ADVANTAGE,
        help=(
            "Minimum winner advantage in "
            "percentage points. Default: 0.5"
        ),
    )

    args = parser.parse_args()

    model_name = (
        args.model.upper().strip()
    )

    if model_name not in SUPPORTED_MODELS:
        parser.error(
            f"Unsupported model: {model_name}. "
            f"Available: {sorted(SUPPORTED_MODELS)}"
        )

    if (
        model_name in BODY_PART_MODELS
        and args.body_part is None
    ):
        parser.error(
            "--body-part is required for "
            "M5, M5-G and M5.1"
        )

    if (
        model_name not in BODY_PART_MODELS
        and args.body_part is not None
    ):
        parser.error(
            f"--body-part is not supported "
            f"by {model_name}"
        )

    if not 0 < args.step <= 100:
        parser.error(
            "--step must be between 0 and 100"
        )

    if args.resolution <= 0:
        parser.error(
            "--resolution must be positive"
        )

    if args.min_advantage < 0:
        parser.error(
            "--min-advantage cannot be negative"
        )

    print(
        "\n===== MULTI-MODEL DANGER MAPS ====="
    )

    print(
        f"Selected model: {model_name}"
    )

    print(
        "Body part:",
        args.body_part or "not applicable",
    )

    print(
        "Minimum advantage:",
        args.min_advantage,
        "percentage points",
    )

    # --------------------------------------------------------
    # LOAD TRAINING SHOTS
    # --------------------------------------------------------

    train, names = (
        load_training_data()
    )

    # --------------------------------------------------------
    # RESOLVE PLAYERS
    # --------------------------------------------------------

    players = resolve_players(
        args.players,
        names,
        train,
    )

    print("\nSelected players:")

    for player in players:
        print(
            f"  {player['name']} "
            f"({player['id']})"
        )

    # --------------------------------------------------------
    # PREPARE SELECTED MODEL
    # --------------------------------------------------------

    model = ModelAdapter(
        model_name,
        train,
        body_part=args.body_part,
    )

    print("\nModel parameters:")

    print(
        json.dumps(
            model.parameters,
            indent=2,
            ensure_ascii=False,
        )
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    players_folder = "_vs_".join(
        slug(player["name"])
        for player in players
    )

    body_part_folder = (
        args.body_part
        if args.body_part is not None
        else "all"
    )

    output_dir = (
        RESULTS_ROOT
        / slug(model_name)
        / body_part_folder
        / players_folder
    )

    individual_dir = (
        output_dir
        / "individual"
    )

    individual_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # PITCH GRID
    # --------------------------------------------------------

    X, Y, dx, dy = create_grid(
        args.resolution
    )

    print(
        f"\nSampling {X.size} pitch positions."
    )

    baseline = model.baseline(
        X,
        Y,
    )

    if (
        baseline.shape != X.shape
        or not np.isfinite(baseline).all()
        or np.any(baseline < 0)
        or np.any(baseline > 1)
    ):
        raise ValueError(
            "Invalid geometric/body-part baseline."
        )

    all_zones = []
    all_bands = []

    # --------------------------------------------------------
    # PREDICT EACH PLAYER
    # --------------------------------------------------------

    for i, player in enumerate(
        players,
        start=1,
    ):
        print(
            f"\n[{i}/{len(players)}] "
            f"Predicting {player['name']}..."
        )

        surface = model.predict(
            player["id"],
            X,
            Y,
            baseline,
        )

        probabilities = surface[
            "probabilities"
        ]

        if (
            probabilities.shape != X.shape
            or not np.isfinite(
                probabilities
            ).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
        ):
            raise ValueError(
                f"Invalid probability surface "
                f"for {player['name']}"
            )

        player["surface"] = surface

        # Detect connected probability zones.
        player["zones"] = identify_zones(
            player,
            X,
            Y,
            surface,
            args.step,
            dx * dy,
        )

        # Compute summaries for probability bands.
        player["bands"] = summarize_bands(
            player,
            surface,
            args.step,
            dx * dy,
        )

        all_zones.extend(
            player["zones"]
        )

        all_bands.extend(
            player["bands"]
        )

        # Individual PNG.
        save_individual_map(
            player,
            X,
            Y,
            args.step,
            individual_dir,
            model_name,
            args.body_part,
        )

        print(
            f"  Connected zones: "
            f"{len(player['zones'])}"
        )

        print(
            f"  Minimum xG: "
            f"{probabilities.min():.4f}"
        )

        print(
            f"  Maximum xG: "
            f"{probabilities.max():.4f}"
        )

    # --------------------------------------------------------
    # COMPARISON PNG
    # --------------------------------------------------------

    print(
        "\nGenerating comparison map..."
    )

    save_comparison(
        players,
        X,
        Y,
        args.step,
        output_dir,
        model_name,
        args.body_part,
    )

    # --------------------------------------------------------
    # BEST PLAYER MAP
    # --------------------------------------------------------

    print(
        "Generating best-player map..."
    )

    (
        winner_summary,
        inconclusive,
        total,
    ) = save_winner_map(
        players,
        output_dir,
        args.min_advantage,
        model_name,
        args.body_part,
    )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    save_csv(
        output_dir
        / "danger_zones.csv",
        all_zones,
    )

    save_csv(
        output_dir
        / "danger_bands.csv",
        all_bands,
    )

    save_csv(
        output_dir
        / "best_player_summary.csv",
        winner_summary,
    )

    # --------------------------------------------------------
    # TEXT REPORT
    # --------------------------------------------------------

    create_report(
        model,
        players,
        args.step,
        args.resolution,
        args.min_advantage,
        winner_summary,
        inconclusive,
        total,
        output_dir,
    )

    # --------------------------------------------------------
    # FINISH
    # --------------------------------------------------------

    print(
        "\n===== GENERATED FILES ====="
    )

    for path in sorted(
        output_dir.rglob("*")
    ):
        if path.is_file():
            print(
                path.relative_to(ROOT)
            )

    print(
        "\nCompleted successfully."
    )


if __name__ == "__main__":
    main()
