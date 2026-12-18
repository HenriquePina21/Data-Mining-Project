
"""
M6-PROFILE — MAXIMUM DANGER ZONES
================================

Identify historically supported maximum-danger
zones for each player and finishing type.

A cell qualifies when:
    - Profile xG >= chosen grid percentile
    - Profile xG > Global xG
    - Local weighted goals > local weighted xG
    - Local Gaussian weight sum >= minimum
    - At least N historical shots within 18 m

Adjacent eligible cells form candidate zones.
Keep the zone with the highest mean Profile xG,
provided it meets the minimum area requirement.

Important:
    This is descriptive analysis, not a
    statistical significance test.

Uses:
    results/m6/profile/maps/<player>/
        grid_predictions.csv

    results/m6/profile/
        profile_historical_probabilities.csv

Outputs into the same player folder:
    maximum_danger_overview.png
    maximum_danger_zones.csv
    maximum_danger_report.txt
    maximum_danger_<scenario>.png

Examples:
    python src/fase3/mark_profile_danger_zones.py --player Salah

    python src/fase3/mark_profile_danger_zones.py --all

    python src/fase3/mark_profile_danger_zones.py --player Kane \
        --min-support 3 --percentile 70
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

from scipy.ndimage import label
from scipy.spatial import cKDTree


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MAPS_DIR = (
    ROOT / "results/m6/profile/maps"
)

HISTORY_FILE = (
    ROOT
    / "results/m6/profile"
    / "profile_historical_probabilities.csv"
)

sys.path.insert(
    0,
    str(ROOT / "src/fase3")
)

from plot_player_danger_zones import draw_pitch


# ============================================================
# UTILITIES
# ============================================================

def normalize(value):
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
        r"[^a-z0-9]+",
        " ",
        text.lower(),
    ).strip()


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return

    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# FIND PLAYER MAP FOLDERS
# ============================================================

def find_player_folders(query=None):
    folders = sorted(
        path
        for path in MAPS_DIR.iterdir()
        if path.is_dir()
        and (
            path / "grid_predictions.csv"
        ).is_file()
    )

    if query is None:
        return folders

    query_normalized = normalize(query)

    matches = []

    for folder in folders:
        rows = read_csv(
            folder / "grid_predictions.csv"
        )

        if not rows:
            continue

        name = rows[0]["player_name"]
        pid = rows[0]["player_id"]

        if (
            query_normalized in normalize(name)
            or str(query).strip() == pid
        ):
            matches.append(folder)

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one player for "
            f"'{query}', found {len(matches)}."
        )

    return matches


# ============================================================
# RECREATE 2D GRID FROM SAVED PREDICTIONS
# ============================================================

def make_surface(rows):
    x_values = np.array(
        sorted({
            float(row["x_m"])
            for row in rows
        }),
        dtype=float,
    )

    y_values = np.array(
        sorted({
            float(row["y_m"])
            for row in rows
        }),
        dtype=float,
    )

    X, Y = np.meshgrid(
        x_values,
        y_values,
    )

    x_index = {
        round(float(x), 8): i
        for i, x in enumerate(x_values)
    }

    y_index = {
        round(float(y), 8): i
        for i, y in enumerate(y_values)
    }

    shape = X.shape

    profile = np.full(
        shape,
        np.nan,
    )

    global_xg = np.full(
        shape,
        np.nan,
    )

    for row in rows:
        i = y_index[
            round(float(row["y_m"]), 8)
        ]

        j = x_index[
            round(float(row["x_m"]), 8)
        ]

        profile[i, j] = float(
            row["profile_xg"]
        )

        global_xg[i, j] = float(
            row["global_xg"]
        )

    if (
        np.isnan(profile).any()
        or np.isnan(global_xg).any()
    ):
        raise ValueError(
            "Incomplete prediction grid."
        )

    if (
        len(x_values) < 2
        or len(y_values) < 2
    ):
        raise ValueError(
            "Insufficient grid resolution."
        )

    dx = float(
        np.median(
            np.diff(x_values)
        )
    )

    dy = float(
        np.median(
            np.diff(y_values)
        )
    )

    return {
        "X": X,
        "Y": Y,
        "profile": profile,
        "global": global_xg,
        "delta_pp": (
            profile - global_xg
        ) * 100.0,
        "cell_area": dx * dy,
    }


# ============================================================
# LOAD HISTORICAL SHOTS
# ============================================================

def load_history():
    """
    Return eligible historical OOF observations.

    Includes:
      - former training OOF records
      - former test reference predictions

    Excludes:
      - initial warm-up shots without OOF xG
    """

    rows = read_csv(
        HISTORY_FILE
    )

    indexed = {}

    for row in rows:
        raw = row[
            "historical_reference_xg"
        ].strip()

        if not raw:
            continue

        p = float(raw)

        if not (
            np.isfinite(p)
            and 0 <= p <= 1
        ):
            raise ValueError(
                "Invalid historical reference xG."
            )

        pid = int(
            row["player_id"]
        )

        foot = row["shot_foot"]

        key = (pid, foot)

        indexed.setdefault(
            key,
            [],
        ).append({
            "x": float(row["x_m"]),
            "y": float(row["y_m"]),
            "is_goal": int(
                row["is_goal"]
            ),
            "reference_xg": p,
            "source": row[
                "reference_source"
            ],
        })

    return indexed


# ============================================================
# HISTORICAL LOCAL EFFICIENCY
# ============================================================

def calculate_local_evidence(
    historical,
    X,
    Y,
    bandwidth=6.0,
):
    """
    For every position, compute:
      - number of shots inside 3*bandwidth
      - sum of Gaussian weights
      - Kish effective sample size
      - weighted observed goals
      - weighted reference xG
      - weighted residual (goals - xG)

    This is an analysis of historic overperformance.
    It is not a confidence interval.
    """

    shape = X.shape

    result = {
        "count": np.zeros(shape, dtype=int),
        "goal_count": np.zeros(shape, dtype=int),
        "support": np.zeros(shape, dtype=float),
        "effective": np.zeros(shape, dtype=float),
        "goals": np.zeros(shape, dtype=float),
        "expected": np.zeros(shape, dtype=float),
        "residual": np.zeros(shape, dtype=float),
    }

    if not historical:
        return result

    xy = np.array(
        [
            [shot["x"], shot["y"]]
            for shot in historical
        ],
        dtype=float,
    )

    observed = np.array(
        [
            shot["is_goal"]
            for shot in historical
        ],
        dtype=float,
    )

    expected = np.array(
        [
            shot["reference_xg"]
            for shot in historical
        ],
        dtype=float,
    )

    tree = cKDTree(xy)

    points = np.column_stack([
        X.ravel(),
        Y.ravel(),
    ])

    radius = 3.0 * bandwidth

    neighbors = tree.query_ball_point(
        points,
        r=radius,
    )

    flat = {
        key: values.ravel()
        for key, values in result.items()
    }

    for i, indices in enumerate(
        neighbors
    ):
        if not indices:
            continue

        idx = np.asarray(
            indices,
            dtype=int,
        )

        distances_sq = np.sum(
            (
                xy[idx] - points[i]
            ) ** 2,
            axis=1,
        )

        weights = np.exp(
            -distances_sq
            / (2.0 * bandwidth**2)
        )

        weight_sum = float(
            weights.sum()
        )

        weight_sq_sum = float(
            np.sum(weights**2)
        )

        weighted_goals = float(
            np.dot(
                weights,
                observed[idx],
            )
        )

        weighted_expected = float(
            np.dot(
                weights,
                expected[idx],
            )
        )

        flat["count"][i] = len(idx)

        flat["goal_count"][i] = int(
            observed[idx].sum()
        )

        flat["support"][i] = weight_sum

        flat["effective"][i] = (
            weight_sum**2 / weight_sq_sum
            if weight_sq_sum > 0
            else 0.0
        )

        flat["goals"][i] = (
            weighted_goals
        )

        flat["expected"][i] = (
            weighted_expected
        )

        flat["residual"][i] = (
            weighted_goals
            - weighted_expected
        )

    return result


# ============================================================
# IDENTIFY MAXIMUM DANGER ZONE
# ============================================================

def select_maximum_zone(
    surface,
    evidence,
    percentile,
    min_support,
    min_shots,
    min_goals,
    min_cells,
):
    profile = surface["profile"]

    # High danger relative to all cells
    # on the currently plotted half-pitch.
    threshold = float(
        np.percentile(
            profile,
            percentile,
        )
    )

    candidate_mask = (
            (profile >= threshold)
            & (surface["delta_pp"] > 0)
            & (evidence["residual"] > 0)
            & (evidence["support"] >= min_support)
            & (evidence["count"] >= min_shots)
            & (evidence["goal_count"] >= min_goals)
    )

    # Eight-neighbor connected components.
    structure = np.ones(
        (3, 3),
        dtype=int,
    )

    regions, count = label(
        candidate_mask,
        structure=structure,
    )

    candidates = []

    for region_id in range(
        1,
        count + 1,
    ):
        mask = (
            regions == region_id
        )

        cells = int(
            mask.sum()
        )

        if cells < min_cells:
            continue

        candidates.append({
            "mask": mask,
            "cells": cells,
            "mean_xg": float(
                np.mean(
                    profile[mask]
                )
            ),
            "mean_delta_pp": float(
                np.mean(
                    surface[
                        "delta_pp"
                    ][mask]
                )
            ),
            "mean_support": float(
                np.mean(
                    evidence[
                        "support"
                    ][mask]
                )
            ),
        })

    # Prioritize the highest mean probability,
    # then the strongest player-specific effect.
    candidates.sort(
        key=lambda zone: (
            zone["mean_xg"],
            zone["mean_delta_pp"],
            zone["cells"],
        ),
        reverse=True,
    )

    winner = (
        candidates[0]
        if candidates
        else None
    )

    return {
        "winner": winner,
        "candidate_regions": len(
            candidates
        ),
        "threshold_xg": threshold,
        "candidate_mask": candidate_mask,
    }


# ============================================================
# MAP RENDERING
# ============================================================

def plot_zone(
    ax,
    surface,
    zone,
    title,
):
    X = surface["X"]
    Y = surface["Y"]

    image = ax.pcolormesh(
        X,
        Y,
        surface["profile"] * 100.0,
        shading="nearest",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        rasterized=True,
    )

    draw_pitch(ax)

    if zone is not None:
        mask = zone["mask"]

        ax.contourf(
            X,
            Y,
            mask.astype(float),
            levels=[0.5, 1.5],
            colors=["#38bdf8"],
            alpha=0.16,
        )

        ax.contour(
            X,
            Y,
            mask.astype(float),
            levels=[0.5],
            colors=["#0284c7"],
            linewidths=2.8,
        )

        # Representative peak inside the
        # selected connected zone.
        masked = np.where(
            mask,
            surface["profile"],
            -np.inf,
        )

        peak_index = np.unravel_index(
            np.argmax(masked),
            masked.shape,
        )

        peak_x = float(
            X[peak_index]
        )

        peak_y = float(
            Y[peak_index]
        )

        ax.scatter(
            peak_x,
            peak_y,
            s=35,
            c="#075985",
            edgecolors="white",
            linewidths=1.2,
            zorder=20,
        )

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    return image


def save_individual(
    path,
    surface,
    zone,
    title,
):
    fig, ax = plt.subplots(
        figsize=(10, 9)
    )

    mesh = plot_zone(
        ax,
        surface,
        zone,
        title,
    )

    fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        label="Probabilidade de golo (%)",
        fraction=0.04,
        pad=0.07,
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_overview(
    path,
    player_name,
    outputs,
):
    count = len(outputs)

    fig, axes = plt.subplots(
        1,
        count,
        figsize=(6.3 * count, 7),
        squeeze=False,
    )

    mesh = None

    for index, result in enumerate(
        outputs
    ):
        zone = result[
            "selection"
        ]["winner"]

        status = (
            "Zona de Perigo Máximo — critérios cumpridos"
            if zone is not None
            else "Sem zona com suporte suficiente"
        )

        title = (
            result["scenario"]
            + "\n"
            + status
        )

        mesh = plot_zone(
            axes[0, index],
            result["surface"],
            zone,
            title,
        )

    fig.suptitle(
        f"M6-Profile — {player_name}\n"
        "Zonas de Perigo Máximo",
        fontsize=17,
        fontweight="bold",
        y=1.02,
    )

    fig.colorbar(
        mesh,
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        label="Probabilidade de golo (%)",
        fraction=0.03,
        pad=0.08,
    )

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# PLAYER ANALYSIS
# ============================================================

def analyze_player(
    folder,
    historical_index,
    args,
):
    rows = read_csv(
        folder / "grid_predictions.csv"
    )

    if not rows:
        return

    player_name = rows[0][
        "player_name"
    ]

    player_id = int(
        rows[0]["player_id"]
    )

    by_scenario = {}

    for row in rows:
        by_scenario.setdefault(
            row["scenario"],
            [],
        ).append(row)

    output = []
    summary = []

    report = [
        "===== M6-PROFILE MAXIMUM DANGER ZONES =====",
        "",
        f"Player: {player_name}",
        f"Wyscout ID: {player_id}",
        "",
        "Interpretation:",
        "Maximum danger combines high estimated xG,",
        "positive player adjustment, positive local",
        "historical finishing residual and enough",
        "historical support.",
        "",
        f"Percentile: {args.percentile}",
        f"Minimum kernel support: {args.min_support}",
        f"Minimum nearby shots: {args.min_shots}",
        f"Minimum connected cells: {args.min_cells}",
        f"Bandwidth: {args.bandwidth}m",
        "",
    ]

    for scenario, scenario_rows in (
        by_scenario.items()
    ):
        shot_foot = scenario_rows[0][
            "shot_foot"
        ]

        history = historical_index.get(
            (
                player_id,
                shot_foot,
            ),
            [],
        )

        surface = make_surface(
            scenario_rows
        )

        evidence = calculate_local_evidence(
            history,
            surface["X"],
            surface["Y"],
            bandwidth=args.bandwidth,
        )

        selection = select_maximum_zone(
            surface,
            evidence,
            percentile=args.percentile,
            min_support=args.min_support,
            min_shots=args.min_shots,
            min_goals=args.min_goals,
            min_cells=args.min_cells,
        )

        winner = selection[
            "winner"
        ]

        output.append({
            "scenario": scenario,
            "surface": surface,
            "selection": selection,
        })

        report.extend([
            "=" * 60,
            f"FINISH TYPE: {scenario}",
            "=" * 60,
            f"Physical foot: {shot_foot}",
            f"Minimum nearby goals: {args.min_goals}",
            f"Historical eligible shots: "
            f"{len(history)}",
            "Historical former-test shots: "
            + str(
                sum(
                    item["source"]
                    == "pre_test_global_prediction"
                    for item in history
                )
            ),
            (
                "75th-percentile-equivalent "
                "configured threshold: "
                f"{selection['threshold_xg']*100:.3f}%"
            ),
            (
                f"Candidate connected regions: "
                f"{selection['candidate_regions']}"
            ),
        ])

        if winner is None:
            report.extend([
                "Maximum danger zone: NOT IDENTIFIED",
                "Reason: no connected region met",
                "all configured evidence criteria.",
                "",
            ])

            summary.append({
                "player_id": player_id,
                "player_name": player_name,
                "scenario": scenario,
                "status": "not_identified",
                "historical_shots": len(
                    history
                ),
            })

        else:
            mask = winner["mask"]

            x_values = surface[
                "X"
            ][mask]

            y_values = surface[
                "Y"
            ][mask]

            # Peak within the selected zone.
            masked_probabilities = np.where(
                mask,
                surface["profile"],
                -np.inf,
            )

            peak = np.unravel_index(
                np.argmax(
                    masked_probabilities
                ),
                masked_probabilities.shape,
            )

            peak_x = float(
                surface["X"][peak]
            )

            peak_y = float(
                surface["Y"][peak]
            )

            result = {
                "player_id": player_id,
                "player_name": player_name,
                "scenario": scenario,
                "status": "identified",
                "historical_shots": len(
                    history
                ),
                "area_m2": (
                    winner["cells"]
                    * surface["cell_area"]
                ),
                "cells": winner["cells"],
                "x_min": float(
                    np.min(x_values)
                ),
                "x_max": float(
                    np.max(x_values)
                ),
                "y_min": float(
                    np.min(y_values)
                ),
                "y_max": float(
                    np.max(y_values)
                ),
                "peak_x_m": peak_x,
                "peak_y_m": peak_y,
                "peak_profile_xg": float(
                    surface["profile"][peak]
                ),
                "peak_nearby_goals": int(
                    evidence["goal_count"][peak]
                ),
                "mean_profile_xg": (
                    winner["mean_xg"]
                ),
                "mean_delta_pp": (
                    winner["mean_delta_pp"]
                ),
                "mean_kernel_support": (
                    winner["mean_support"]
                ),
                "peak_nearby_shots": int(
                    evidence["count"][peak]
                ),
                "peak_effective_shots": float(
                    evidence["effective"][peak]
                ),
                "peak_kernel_support": float(
                    evidence["support"][peak]
                ),
                "peak_weighted_goals": float(
                    evidence["goals"][peak]
                ),
                "peak_weighted_xg": float(
                    evidence["expected"][peak]
                ),
                "peak_weighted_residual": float(
                    evidence["residual"][peak]
                ),
            }

            summary.append(
                result
            )

            report.append(
                f"Peak historical goals within 9m: "
                f"{result['peak_nearby_goals']}"
            )

            report.extend([
                "Maximum danger zone: IDENTIFIED",
                (
                    f"Area: "
                    f"{result['area_m2']:.2f} m2"
                ),
                (
                    f"X range: "
                    f"{result['x_min']:.2f} "
                    f"to {result['x_max']:.2f}"
                ),
                (
                    f"Y range: "
                    f"{result['y_min']:.2f} "
                    f"to {result['y_max']:.2f}"
                ),
                (
                    f"Peak position: "
                    f"({peak_x:.2f}, {peak_y:.2f})"
                ),
                (
                    f"Peak estimated xG: "
                    f"{100*result['peak_profile_xg']:.3f}%"
                ),
                (
                    f"Mean zone xG: "
                    f"{100*result['mean_profile_xg']:.3f}%"
                ),
                (
                    f"Mean individual correction: "
                    f"{result['mean_delta_pp']:+.3f} pp"
                ),
                (
                    f"Peak local historical shots: "
                    f"{result['peak_nearby_shots']}"
                ),
                (
                    f"Peak effective shots: "
                    f"{result['peak_effective_shots']:.2f}"
                ),
                (
                    f"Peak weighted observed goals: "
                    f"{result['peak_weighted_goals']:.3f}"
                ),
                (
                    f"Peak weighted reference xG: "
                    f"{result['peak_weighted_xg']:.3f}"
                ),
                (
                    f"Peak weighted goals - xG: "
                    f"{result['peak_weighted_residual']:+.3f}"
                ),
                "",
            ])

        save_individual(
            folder
            / f"maximum_danger_{scenario}.png",
            surface,
            winner,
            (
                f"{player_name} — {scenario}\n"
                "Zona de Perigo Máximo"
            ),
        )

    save_overview(
        folder
        / "maximum_danger_overview.png",
        player_name,
        output,
    )

    write_csv(
        folder
        / "maximum_danger_zones.csv",
        summary,
    )

    report.extend([
        "=" * 60,
        "LIMITATIONS",
        "=" * 60,
        "",
        "Zones are exploratory and descriptive.",
        "They are not statistically significant",
        "regions or validated confidence intervals.",
        "",
        "Selection requires both model advantage",
        "and positive observed historical residual.",
        "",
        "History only includes records with valid",
        "out-of-sample reference probabilities.",
        "",
        "Former-test shots are INCLUDED in the",
        "historical evidence, not used as a test.",
        "",
        "If no zone passes the criteria, the",
        "absence of a zone does not imply the",
        "player is incapable of scoring.",
        "",
        "Head/other is Wyscout tag 403, not",
        "exclusively heading.",
    ])

    (
        folder
        / "maximum_danger_report.txt"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(
        "\n" + "\n".join(report)
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    selection = parser.add_mutually_exclusive_group(
        required=True
    )

    selection.add_argument(
        "--player",
        type=str,
    )

    selection.add_argument(
        "--all",
        action="store_true",
    )

    parser.add_argument(
        "--percentile",
        type=float,
        default=75.0,
    )

    parser.add_argument(
        "--min-support",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--min-shots",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--min-goals",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--min-cells",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--bandwidth",
        type=float,
        default=6.0,
    )

    args = parser.parse_args()

    if not 0 <= args.percentile <= 100:
        parser.error(
            "--percentile must be in [0,100]."
        )

    if args.min_support < 0:
        parser.error(
            "--min-support cannot be negative."
        )

    if args.min_shots < 1:
        parser.error(
            "--min-shots must be >= 1."
        )

    if args.min_cells < 1:
        parser.error(
            "--min-cells must be >= 1."
        )

    if args.bandwidth <= 0:
        parser.error(
            "--bandwidth must be positive."
        )

    if args.min_goals < 1:
        parser.error(
            "--min-goals must be >= 1."
        )

    folders = find_player_folders(
        None if args.all else args.player
    )

    historical_index = load_history()

    print(
        "Historical data loaded:",
        sum(
            len(rows)
            for rows in historical_index.values()
        ),
        "shot observations",
    )

    for folder in folders:
        analyze_player(
            folder,
            historical_index,
            args,
        )


if __name__ == "__main__":
    main()
