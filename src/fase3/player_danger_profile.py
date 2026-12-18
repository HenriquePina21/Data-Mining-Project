
"""
M6-PROFILE — PLAYER DANGER MAPS
==============================

Generate absolute danger maps for ONE player.

For left/right-footed players:
    - dominant foot
    - weak foot
    - head or other

For both-footed players:
    - dominant right foot
    - dominant left foot
    - head or other

Each finishing type produces:
    1. Estimated goal probability (%)
    2. Difference from M6-Global (percentage points)
    3. Historical spatial support (sum of kernel weights)

Outputs:
    results/m6/profile/maps/<player>/
        danger_profile_overview.png
        <finish_type>_danger.png
        <finish_type>_advantage.png
        <finish_type>_evidence.png
        grid_predictions.csv
        profile_map_report.txt

Examples:
    python src/fase3/player_danger_profile.py --player Salah

    python src/fase3/player_danger_profile.py --player Kane --resolution 2

    python src/fase3/player_danger_profile.py --player Mahrez --step 5
"""

import argparse
import csv
import math
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib import colors


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "src/fase3/models"

sys.path.insert(
    0,
    str(MODELS_DIR),
)

from m6_profile_xg import (
    load_profile,
    make_profile_queries,
    predict_profile,
)

from plot_player_danger_zones import (
    create_grid,
    draw_pitch,
)


OUTPUT_ROOT = (
    ROOT / "results/m6/profile/maps"
)

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_Y = 34.0

DPI = 180


# ============================================================
# PLAYER RESOLUTION
# ============================================================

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


def slug(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        normalize_name(value),
    ).strip("_")


def resolve_player(artifact, query):
    names = artifact["player_names"]

    query = str(query).strip()

    if query.isdigit():
        player_id = int(query)

        if player_id not in names:
            raise ValueError(
                f"Player {player_id} unavailable."
            )

        return player_id, names[player_id]

    normalized = normalize_name(query)

    exact = [
        pid
        for pid, name in names.items()
        if normalize_name(name) == normalized
    ]

    matches = (
        exact
        if exact
        else [
            pid
            for pid, name in names.items()
            if normalized in normalize_name(name)
        ]
    )

    if len(matches) != 1:
        candidates = "\n".join(
            f"  {pid}: {names[pid]}"
            for pid in matches
        )

        raise ValueError(
            f"Cannot uniquely resolve '{query}'.\n"
            f"{candidates or 'No candidates.'}\n"
            "Use the Wyscout player ID."
        )

    player_id = matches[0]

    return player_id, names[player_id]


# ============================================================
# FINISHING TYPES
# ============================================================

def finishing_scenarios(preferred_foot):
    if preferred_foot == "right":
        return [
            {
                "key": "dominant_foot",
                "title": "Pé dominante — direito",
                "shot_foot": "right",
            },
            {
                "key": "weak_foot",
                "title": "Pé não dominante — esquerdo",
                "shot_foot": "left",
            },
            {
                "key": "head_or_other",
                "title": "Cabeça/outra",
                "shot_foot": "head_or_other",
            },
        ]

    if preferred_foot == "left":
        return [
            {
                "key": "dominant_foot",
                "title": "Pé dominante — esquerdo",
                "shot_foot": "left",
            },
            {
                "key": "weak_foot",
                "title": "Pé não dominante — direito",
                "shot_foot": "right",
            },
            {
                "key": "head_or_other",
                "title": "Cabeça/outra",
                "shot_foot": "head_or_other",
            },
        ]

    if preferred_foot == "both":
        return [
            {
                "key": "dominant_right",
                "title": "Pé dominante — direito",
                "shot_foot": "right",
            },
            {
                "key": "dominant_left",
                "title": "Pé dominante — esquerdo",
                "shot_foot": "left",
            },
            {
                "key": "head_or_other",
                "title": "Cabeça/outra",
                "shot_foot": "head_or_other",
            },
        ]

    raise ValueError(
        f"Invalid preferred foot: {preferred_foot}"
    )


# ============================================================
# CSV
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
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


# ============================================================
# HISTORICAL SPATIAL SUPPORT
# ============================================================

def calculate_spatial_support(
    artifact,
    player_id,
    finish_type,
    X,
    Y,
):
    """
    Return three spatial evidence surfaces:

    sum_weights:
        Absolute Gaussian kernel weight mass.

    effective_shots:
        Kish effective sample size for
        nonzero kernel weights.

    neighbor_count:
        Actual historical OOF shots within
        the permitted spatial radius.

    This is descriptive evidence,
    not a calibrated confidence interval.
    """

    spatial = artifact[
        "spatial_histories"
    ]

    key = (
        player_id,
        finish_type,
    )

    shape = X.shape

    sum_weights = np.zeros(
        shape,
        dtype=float,
    )

    effective_shots = np.zeros(
        shape,
        dtype=float,
    )

    neighbor_count = np.zeros(
        shape,
        dtype=int,
    )

    if key not in spatial:
        return {
            "sum_weights": sum_weights,
            "effective_shots": effective_shots,
            "neighbor_count": neighbor_count,
            "historical_type_shots": 0,
        }

    history = spatial[key]

    bandwidth = artifact[
        "profile_parameters"
    ]["bandwidth_m"]

    radius = 3.0 * bandwidth

    queries = np.column_stack([
        X.ravel(),
        Y.ravel(),
    ])

    tree = history["tree"]

    historical_xy = history["xy"]

    neighborhoods = tree.query_ball_point(
        queries,
        r=radius,
    )

    weight_values = np.zeros(
        len(queries),
        dtype=float,
    )

    effective_values = np.zeros(
        len(queries),
        dtype=float,
    )

    counts = np.zeros(
        len(queries),
        dtype=int,
    )

    for i, neighbors in enumerate(
        neighborhoods
    ):
        if not neighbors:
            continue

        coordinates = historical_xy[
            neighbors
        ]

        distance_sq = np.sum(
            (
                coordinates
                - queries[i]
            ) ** 2,
            axis=1,
        )

        weights = np.exp(
            -distance_sq
            / (2.0 * bandwidth**2)
        )

        weight_sum = float(
            weights.sum()
        )

        sum_sq = float(
            np.sum(weights**2)
        )

        weight_values[i] = weight_sum

        if sum_sq > 0:
            effective_values[i] = (
                weight_sum**2 / sum_sq
            )

        counts[i] = len(neighbors)

    return {
        "sum_weights": (
            weight_values.reshape(shape)
        ),
        "effective_shots": (
            effective_values.reshape(shape)
        ),
        "neighbor_count": (
            counts.reshape(shape)
        ),
        "historical_type_shots": int(
            history["shots"]
        ),
    }


# ============================================================
# PREDICT FULL SURFACE
# ============================================================

def generate_surface(
    artifact,
    player_id,
    scenario,
    X,
    Y,
):
    points = list(
        zip(
            X.ravel(),
            Y.ravel(),
        )
    )

    records = make_profile_queries(
        artifact,
        player_id,
        points,
        scenario["shot_foot"],
    )

    probabilities, details = predict_profile(
        artifact,
        records,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    ).reshape(X.shape)

    global_xg = np.asarray(
        [
            detail["global_xg"]
            for detail in details
        ],
        dtype=float,
    ).reshape(X.shape)

    delta_pp = (
        probabilities - global_xg
    ) * 100.0

    finish_type = records[0][
        "finish_type"
    ]

    evidence = calculate_spatial_support(
        artifact,
        player_id,
        finish_type,
        X,
        Y,
    )

    if not (
        np.isfinite(probabilities).all()
        and np.isfinite(delta_pp).all()
        and np.all(
            (probabilities >= 0)
            & (probabilities <= 1)
        )
    ):
        raise ValueError(
            "Invalid profile probability surface."
        )

    return {
        "scenario": scenario,
        "finish_type": finish_type,
        "probabilities": probabilities,
        "global_xg": global_xg,
        "delta_pp": delta_pp,
        **evidence,
    }


# ============================================================
# MAP DRAWING
# ============================================================

def draw_surface(
    ax,
    X,
    Y,
    values,
    cmap,
    vmin,
    vmax,
    title,
):
    mesh = ax.pcolormesh(
        X,
        Y,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="nearest",
        rasterized=True,
    )

    draw_pitch(ax)

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    return mesh


def save_single_map(
    path,
    X,
    Y,
    values,
    cmap,
    vmin,
    vmax,
    title,
    legend,
):
    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    mesh = draw_surface(
        ax,
        X,
        Y,
        values,
        cmap,
        vmin,
        vmax,
        title,
    )

    colorbar = fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        fraction=0.035,
        pad=0.07,
    )

    colorbar.set_label(
        legend
    )

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_overview(
    path,
    player_name,
    X,
    Y,
    surfaces,
    probability_max,
    delta_max,
    evidence_max,
):
    """
    Rows:
        finishing types

    Columns:
        absolute probability
        delta against global
        historical kernel support
    """

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(20, 20),
        squeeze=False,
    )

    probability_mesh = None
    delta_mesh = None
    evidence_mesh = None

    for row_index, surface in enumerate(
        surfaces
    ):
        scenario = surface[
            "scenario"
        ]

        probability_mesh = draw_surface(
            axes[row_index, 0],
            X,
            Y,
            surface[
                "probabilities"
            ] * 100.0,
            "YlOrRd",
            0.0,
            probability_max,
            scenario["title"]
            + "\nPerigo absoluto (%)",
        )

        delta_mesh = draw_surface(
            axes[row_index, 1],
            X,
            Y,
            surface["delta_pp"],
            "RdBu_r",
            -delta_max,
            delta_max,
            scenario["title"]
            + "\nDiferença para global (pp)",
        )

        evidence_mesh = draw_surface(
            axes[row_index, 2],
            X,
            Y,
            surface["sum_weights"],
            "viridis",
            0.0,
            evidence_max,
            scenario["title"]
            + "\nSuporte histórico espacial",
        )

    for column, mesh, label in [
        (
            0,
            probability_mesh,
            "Probabilidade de golo (%)",
        ),
        (
            1,
            delta_mesh,
            "M6-Profile - M6-Global (pp)",
        ),
        (
            2,
            evidence_mesh,
            "Soma dos pesos gaussianos",
        ),
    ]:
        fig.colorbar(
            mesh,
            ax=axes[:, column].tolist(),
            orientation="horizontal",
            fraction=0.025,
            pad=0.05,
            label=label,
        )

    fig.suptitle(
        f"M6-Profile — {player_name}",
        fontsize=20,
        fontweight="bold",
        y=0.995,
    )

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# REPORT
# ============================================================

def describe_surface(surface):
    probabilities = (
        surface["probabilities"] * 100.0
    )

    delta = surface["delta_pp"]

    evidence = surface[
        "sum_weights"
    ]

    return [
        f"Type: {surface['scenario']['title']}",
        (
            f"Historical type shots (usable OOF): "
            f"{surface['historical_type_shots']}"
        ),
        (
            f"Minimum estimated xG: "
            f"{probabilities.min():.3f}%"
        ),
        (
            f"Maximum estimated xG: "
            f"{probabilities.max():.3f}%"
        ),
        (
            f"Mean estimated xG on pitch grid: "
            f"{probabilities.mean():.3f}%"
        ),
        (
            f"Mean absolute profile adjustment: "
            f"{np.abs(delta).mean():.3f} pp"
        ),
        (
            f"Maximum positive adjustment: "
            f"{delta.max():+.3f} pp"
        ),
        (
            f"Maximum negative adjustment: "
            f"{delta.min():+.3f} pp"
        ),
        (
            f"Median absolute kernel support: "
            f"{np.median(evidence):.3f}"
        ),
        (
            f"Grid cells without local history: "
            f"{100 * np.mean(surface['neighbor_count'] == 0):.2f}%"
        ),
    ]


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--player",
        required=True,
        help="Name or Wyscout ID",
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--step",
        type=float,
        default=5.0,
        help="Reserved for probability band display.",
    )

    args = parser.parse_args()

    if args.resolution <= 0:
        parser.error(
            "--resolution must be positive."
        )

    if not 0 < args.step <= 100:
        parser.error(
            "--step must be in (0,100]."
        )

    artifact = load_profile()

    player_id, player_name = (
        resolve_player(
            artifact,
            args.player,
        )
    )

    preferred = artifact[
        "preferred_feet"
    ][player_id]

    scenarios = finishing_scenarios(
        preferred
    )

    output_dir = (
        OUTPUT_ROOT
        / f"{slug(player_name)}_{player_id}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, Y, _, _ = create_grid(
        args.resolution
    )

    print(
        "\n===== M6 PLAYER DANGER PROFILE ====="
    )

    print(
        f"Player: {player_name} ({player_id})"
    )

    print(
        f"Preferred foot: {preferred}"
    )

    print(
        f"Grid cells: {X.size}"
    )

    surfaces = []

    for scenario in scenarios:
        print(
            "Predicting:",
            scenario["title"],
        )

        surface = generate_surface(
            artifact,
            player_id,
            scenario,
            X,
            Y,
        )

        surfaces.append(surface)

    # Shared scales between finishing types:
    # this is essential for honest comparisons.
    probability_max = max(
        5.0,
        math.ceil(
            max(
                float(
                    surface[
                        "probabilities"
                    ].max() * 100
                )
                for surface in surfaces
            ) / 5.0
        ) * 5.0,
    )

    max_delta = max(
        float(
            np.max(
                np.abs(
                    surface["delta_pp"]
                )
            )
        )
        for surface in surfaces
    )

    delta_max = max(
        0.5,
        math.ceil(
            max_delta * 2
        ) / 2.0,
    )

    evidence_max = max(
        1.0,
        max(
            float(
                surface[
                    "sum_weights"
                ].max()
            )
            for surface in surfaces
        ),
    )

    # --------------------------------------------------------
    # INDIVIDUAL MAPS
    # --------------------------------------------------------

    grid_rows = []

    for surface in surfaces:
        scenario = surface[
            "scenario"
        ]

        prefix = scenario[
            "key"
        ]

        title_prefix = (
            f"{player_name} — "
            f"{scenario['title']}"
        )

        save_single_map(
            output_dir
            / f"{prefix}_danger.png",
            X,
            Y,
            surface[
                "probabilities"
            ] * 100,
            "YlOrRd",
            0.0,
            probability_max,
            title_prefix + " — Perigo",
            "Probabilidade estimada (%)",
        )

        save_single_map(
            output_dir
            / f"{prefix}_advantage.png",
            X,
            Y,
            surface[
                "delta_pp"
            ],
            "RdBu_r",
            -delta_max,
            delta_max,
            title_prefix + " — Ajuste individual",
            "Diferença para M6-Global (pp)",
        )

        save_single_map(
            output_dir
            / f"{prefix}_evidence.png",
            X,
            Y,
            surface[
                "sum_weights"
            ],
            "viridis",
            0.0,
            evidence_max,
            title_prefix + " — Suporte histórico",
            "Soma dos pesos gaussianos",
        )

        for index in np.ndindex(X.shape):
            grid_rows.append({
                "player_id": player_id,
                "player_name": player_name,
                "preferred_foot": preferred,
                "scenario": prefix,
                "shot_foot": (
                    scenario[
                        "shot_foot"
                    ]
                ),
                "finish_type": (
                    surface[
                        "finish_type"
                    ]
                ),
                "x_m": float(
                    X[index]
                ),
                "y_m": float(
                    Y[index]
                ),
                "global_xg": float(
                    surface[
                        "global_xg"
                    ][index]
                ),
                "profile_xg": float(
                    surface[
                        "probabilities"
                    ][index]
                ),
                "difference_pp": float(
                    surface[
                        "delta_pp"
                    ][index]
                ),
                "sum_kernel_weights": float(
                    surface[
                        "sum_weights"
                    ][index]
                ),
                "effective_local_shots": float(
                    surface[
                        "effective_shots"
                    ][index]
                ),
                "nearby_historical_shots": int(
                    surface[
                        "neighbor_count"
                    ][index]
                ),
            })

    # --------------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------------

    save_overview(
        output_dir
        / "danger_profile_overview.png",
        player_name,
        X,
        Y,
        surfaces,
        probability_max,
        delta_max,
        evidence_max,
    )

    save_csv(
        output_dir
        / "grid_predictions.csv",
        grid_rows,
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report = [
        "===== M6 PLAYER DANGER PROFILE =====",
        "",
        f"Player: {player_name}",
        f"Wyscout ID: {player_id}",
        f"Preferred foot: {preferred}",
        f"Grid resolution: {args.resolution} m",
        "",
        "===== MODEL =====",
        f"Version: {artifact['version']}",
        f"Global: {artifact['global_model_type']}",
        (
            f"Profile parameters: "
            f"{artifact['profile_parameters']}"
        ),
        "",
        "===== FINISHING TYPES =====",
    ]

    for surface in surfaces:
        report.extend([
            "",
            *describe_surface(
                surface
            ),
        ])

    report.extend([
        "",
        "===== INTERPRETATION =====",
        "",
        "Danger maps estimate P(goal | player,",
        "position, physical shooting foot).",
        "",
        "Advantage maps show the difference",
        "between player profile and global xG.",
        "",
        "Evidence maps display the sum of",
        "Gaussian kernel weights, not a",
        "statistical confidence interval.",
        "",
        "The same color scale is used across",
        "all finishing types within each column.",
        "",
        "For both-footed players, both feet",
        "are classified as dominant.",
        "",
        "The historical archive is limited to",
        "the prepared M6 dataset.",
        "",
        "The head/other category corresponds",
        "to Wyscout tag 403, not exclusively",
        "to headers.",
        "",
        "These maps describe estimates, not",
        "proven finishing abilities.",
    ])

    (
        output_dir
        / "profile_map_report.txt"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + "\n".join(report)
    )

    print(
        "\nGenerated files:"
    )

    for path in sorted(
        output_dir.iterdir()
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
