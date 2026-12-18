
"""
M6-PROFILE — HISTORICAL SHOT AUDIT
==================================

Overlay real historical shots and goals on
maximum-danger zones.

For each finishing type:
  - all actual shots, including OOF warm-up
  - goals versus unsuccessful shots
  - shots/goals physically inside the blue zone
  - eligible historical xG inside the blue zone
  - nearby shots/goals within 18 m of zone peak
  - former-test contributions

This script does NOT train any model.
It recomputes the saved zone with the same
parameters as mark_profile_danger_zones.py.

Run:
  python src/fase3/audit_profile_danger_zones.py --player Salah
  python src/fase3/audit_profile_danger_zones.py --all

Outputs in each player map folder:
  audited_maximum_danger_overview.png
  audited_dominant_foot.png
  audited_weak_foot.png
  audited_head_or_other.png
  audited_zone_report.txt
  audited_zone_summary.csv
  audited_historical_shots.csv
"""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D

from mark_profile_danger_zones import (
    HISTORY_FILE,
    calculate_local_evidence,
    find_player_folders,
    make_surface,
    normalize,
    read_csv,
    select_maximum_zone,
)

from plot_player_danger_zones import draw_pitch


# ============================================================
# CONFIGURATION
# ============================================================

DPI = 190

SCENARIO_LABELS = {
    "dominant_foot": "Pé dominante",
    "weak_foot": "Pé não dominante",
    "head_or_other": "Cabeça/outra",
    "dominant_left": "Pé dominante — esquerdo",
    "dominant_right": "Pé dominante — direito",
}


# ============================================================
# CSV
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with Path(path).open(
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


# ============================================================
# FULL HISTORICAL SHOT DATA
# ============================================================

def load_all_historical_shots():
    """
    Include ALL prepared M6 shots.

    Even when historical_reference_xg is blank,
    the real shot and goal can be plotted.

    Only rows with historical_reference_xg
    contribute to the zone selection and
    observed-minus-expected xG comparison.
    """

    rows = read_csv(HISTORY_FILE)

    indexed = {}

    for row in rows:
        player_id = int(
            row["player_id"]
        )

        shot_foot = row["shot_foot"]

        p_raw = row[
            "historical_reference_xg"
        ].strip()

        has_reference = bool(p_raw)

        shot = {
            "event_id": row["event_id"],
            "player_id": player_id,
            "player_name": row["player_name"],
            "shot_foot": shot_foot,
            "finish_type": row["finish_type"],
            "x_m": float(row["x_m"]),
            "y_m": float(row["y_m"]),
            "is_goal": int(row["is_goal"]),
            "historical_reference_xg": (
                float(p_raw)
                if has_reference
                else None
            ),
            "has_reference": has_reference,
            "source": row["reference_source"],
        }

        if shot["is_goal"] not in (0, 1):
            raise ValueError(
                "Invalid historical goal label."
            )

        if has_reference and not (
            0 <= shot["historical_reference_xg"] <= 1
        ):
            raise ValueError(
                "Invalid historical xG."
            )

        indexed.setdefault(
            (player_id, shot_foot),
            [],
        ).append(shot)

    return indexed


# ============================================================
# EXACT GRID CELL MEMBERSHIP
# ============================================================

def nearest_cell_indices(values, centers):
    """
    Assign shot coordinates to the nearest
    plotted grid-cell center.

    The first and last cells extend half the
    grid spacing beyond their centers.
    Shots outside the plotted grid are excluded
    from zone membership.
    """

    centers = np.asarray(
        centers,
        dtype=float,
    )

    values = np.asarray(
        values,
        dtype=float,
    )

    spacing = float(
        np.median(np.diff(centers))
    )

    boundaries = (
        centers[:-1] + centers[1:]
    ) / 2.0

    indices = np.searchsorted(
        boundaries,
        values,
        side="right",
    )

    inside = (
        (values >= centers[0] - spacing / 2)
        & (
            values <= centers[-1] + spacing / 2
        )
    )

    return indices, inside


def classify_historical_shots(
    shots,
    surface,
    zone,
):
    """
    Classify physical shot locations as
    inside/outside the selected zone.

    Important:
    This uses actual (x,y) coordinates.
    It does NOT use the 18 m kernel radius.
    """

    if not shots:
        return []

    x_centers = surface[
        "X"
    ][0, :]

    y_centers = surface[
        "Y"
    ][:, 0]

    x_values = np.array(
        [shot["x_m"] for shot in shots],
        dtype=float,
    )

    y_values = np.array(
        [shot["y_m"] for shot in shots],
        dtype=float,
    )

    xi, inside_x = nearest_cell_indices(
        x_values,
        x_centers,
    )

    yi, inside_y = nearest_cell_indices(
        y_values,
        y_centers,
    )

    in_grid = inside_x & inside_y

    zone_mask = (
        zone["mask"]
        if zone is not None
        else np.zeros(
            surface["X"].shape,
            dtype=bool,
        )
    )

    classified = []

    for i, shot in enumerate(shots):
        physically_inside = bool(
            in_grid[i]
            and zone_mask[
                yi[i],
                xi[i],
            ]
        )

        classified.append({
            **shot,
            "inside_plotted_grid": bool(
                in_grid[i]
            ),
            "inside_maximum_zone": (
                physically_inside
            ),
        })

    return classified


# ============================================================
# SHOT STATISTICS
# ============================================================

def summarize_shots(
    classified,
    zone,
    surface,
    evidence,
):
    inside = [
        shot
        for shot in classified
        if shot["inside_maximum_zone"]
    ]

    eligible_inside = [
        shot
        for shot in inside
        if shot["has_reference"]
    ]

    all_eligible = [
        shot
        for shot in classified
        if shot["has_reference"]
    ]

    total_goals = sum(
        shot["is_goal"]
        for shot in classified
    )

    inside_goals = sum(
        shot["is_goal"]
        for shot in inside
    )

    eligible_inside_goals = sum(
        shot["is_goal"]
        for shot in eligible_inside
    )

    expected_inside = sum(
        shot["historical_reference_xg"]
        for shot in eligible_inside
    )

    former_test_inside = [
        shot
        for shot in inside
        if shot["source"]
        == "pre_test_global_prediction"
    ]

    summary = {
        "total_historical_shots": len(
            classified
        ),
        "total_historical_goals": total_goals,
        "eligible_historical_shots": len(
            all_eligible
        ),
        "shots_inside_zone": len(inside),
        "goals_inside_zone": inside_goals,
        "inside_zone_conversion_pct": (
            100 * inside_goals / len(inside)
            if inside
            else 0.0
        ),
        "eligible_shots_inside_zone": len(
            eligible_inside
        ),
        "eligible_goals_inside_zone": (
            eligible_inside_goals
        ),
        "eligible_xg_inside_zone": float(
            expected_inside
        ),
        "eligible_goals_minus_xg_inside": (
            eligible_inside_goals
            - expected_inside
        ),
        "former_test_shots_inside_zone": (
            len(former_test_inside)
        ),
        "former_test_goals_inside_zone": sum(
            shot["is_goal"]
            for shot in former_test_inside
        ),
        "zone_exists": zone is not None,
        "zone_cells": (
            int(zone["cells"])
            if zone is not None
            else 0
        ),
        "zone_area_m2": (
            float(
                zone["cells"]
                * surface["cell_area"]
            )
            if zone is not None
            else 0.0
        ),
        "peak_x_m": None,
        "peak_y_m": None,
        "eligible_shots_within_18m_of_peak": 0,
        "eligible_goals_within_18m_of_peak": 0,
        "former_test_shots_within_18m": 0,
        "former_test_goals_within_18m": 0,
        "peak_kernel_support": 0.0,
        "peak_kernel_residual": 0.0,
    }

    if zone is None:
        return summary

    mask = zone["mask"]

    peak_values = np.where(
        mask,
        surface["profile"],
        -np.inf,
    )

    peak = np.unravel_index(
        np.argmax(peak_values),
        peak_values.shape,
    )

    peak_x = float(
        surface["X"][peak]
    )

    peak_y = float(
        surface["Y"][peak]
    )

    radius = 3.0 * 6.0

    nearby = [
        shot
        for shot in classified
        if shot["has_reference"]
        and math.hypot(
            shot["x_m"] - peak_x,
            shot["y_m"] - peak_y,
        ) <= radius
    ]

    former_test_nearby = [
        shot
        for shot in nearby
        if shot["source"]
        == "pre_test_global_prediction"
    ]

    summary.update({
        "peak_x_m": peak_x,
        "peak_y_m": peak_y,
        "eligible_shots_within_18m_of_peak": (
            len(nearby)
        ),
        "eligible_goals_within_18m_of_peak": sum(
            shot["is_goal"]
            for shot in nearby
        ),
        "former_test_shots_within_18m": (
            len(former_test_nearby)
        ),
        "former_test_goals_within_18m": sum(
            shot["is_goal"]
            for shot in former_test_nearby
        ),
        "peak_kernel_support": float(
            evidence["support"][peak]
        ),
        "peak_kernel_residual": float(
            evidence["residual"][peak]
        ),
    })

    return summary


# ============================================================
# VISUALIZATION
# ============================================================

def shot_legend():
    return [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markerfacecolor="none",
            markeredgecolor="#64748b",
            markeredgewidth=1.5,
            markersize=6,
            label="Remate sem golo",
        ),
        Line2D(
            [0], [0],
            marker="*",
            linestyle="None",
            markerfacecolor="#f59e0b",
            markeredgecolor="#78350f",
            markersize=11,
            label="Golo",
        ),
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markerfacecolor="none",
            markeredgecolor="#0284c7",
            markeredgewidth=2,
            markersize=8,
            label="Remate dentro da zona",
        ),
        Line2D(
            [0], [0],
            color="#0284c7",
            linewidth=3,
            label="Zona de Perigo Máximo",
        ),
    ]


def draw_audited_map(
    ax,
    surface,
    zone,
    classified,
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
        zone_values = zone[
            "mask"
        ].astype(float)

        ax.contourf(
            X,
            Y,
            zone_values,
            levels=[0.5, 1.5],
            colors=["#38bdf8"],
            alpha=0.15,
        )

        ax.contour(
            X,
            Y,
            zone_values,
            levels=[0.5],
            colors=["#0284c7"],
            linewidths=2.8,
        )

    misses_outside = [
        shot for shot in classified
        if shot["is_goal"] == 0
        and not shot["inside_maximum_zone"]
    ]

    misses_inside = [
        shot for shot in classified
        if shot["is_goal"] == 0
        and shot["inside_maximum_zone"]
    ]

    goals_outside = [
        shot for shot in classified
        if shot["is_goal"] == 1
        and not shot["inside_maximum_zone"]
    ]

    goals_inside = [
        shot for shot in classified
        if shot["is_goal"] == 1
        and shot["inside_maximum_zone"]
    ]

    def scatter_group(
        group,
        marker,
        size,
        face,
        edge,
        alpha,
        zorder,
    ):
        if not group:
            return

        ax.scatter(
            [s["x_m"] for s in group],
            [s["y_m"] for s in group],
            marker=marker,
            s=size,
            facecolors=face,
            edgecolors=edge,
            linewidths=1.1,
            alpha=alpha,
            zorder=zorder,
        )

    # Plot non-goals first, goals on top.
    scatter_group(
        misses_outside,
        "o", 13,
        "none", "#64748b",
        0.45, 10,
    )

    scatter_group(
        misses_inside,
        "o", 24,
        "none", "#0284c7",
        0.9, 12,
    )

    scatter_group(
        goals_outside,
        "*", 75,
        "#f59e0b", "#78350f",
        0.9, 14,
    )

    scatter_group(
        goals_inside,
        "*", 100,
        "#facc15", "#0284c7",
        1.0, 16,
    )

    ax.set_title(
        title,
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    return image


def save_individual_map(
    path,
    surface,
    zone,
    classified,
    title,
):
    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    image = draw_audited_map(
        ax,
        surface,
        zone,
        classified,
        title,
    )

    ax.legend(
        handles=shot_legend(),
        loc="upper left",
        fontsize=8,
        framealpha=0.95,
    )

    fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        label="Probabilidade estimada de golo (%)",
        fraction=0.035,
        pad=0.07,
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
    outputs,
):
    fig, axes = plt.subplots(
        1,
        len(outputs),
        figsize=(7 * len(outputs), 9),
        squeeze=False,
    )

    image = None

    for index, result in enumerate(
        outputs
    ):
        stats = result["stats"]

        if stats["zone_exists"]:
            zone_status = (
                f"Zona: {stats['shots_inside_zone']} "
                f"remates / {stats['goals_inside_zone']} golos"
            )
        else:
            zone_status = "Sem zona identificada"

        title = (
            result["label"]
            + "\n"
            + zone_status
        )

        image = draw_audited_map(
            axes[0, index],
            result["surface"],
            result["zone"],
            result["classified"],
            title,
        )

    fig.suptitle(
        f"M6-Profile — {player_name}\n"
        "Auditoria das Zonas de Perigo Máximo",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )

    fig.legend(
        handles=shot_legend(),
        loc="lower center",
        ncol=4,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.06),
    )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        label="Probabilidade estimada de golo (%)",
        fraction=0.025,
        pad=0.13,
    )

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# ANALYSIS
# ============================================================

def analyze_player(
    folder,
    historical_index,
    args,
):
    grid_rows = read_csv(
        folder / "grid_predictions.csv"
    )

    if not grid_rows:
        return

    player_name = grid_rows[0][
        "player_name"
    ]

    player_id = int(
        grid_rows[0]["player_id"]
    )

    by_scenario = {}

    for row in grid_rows:
        by_scenario.setdefault(
            row["scenario"],
            [],
        ).append(row)

    outputs = []
    summaries = []
    shot_rows = []

    report = [
        "===== M6-PROFILE ZONE AUDIT =====",
        "",
        f"Player: {player_name}",
        f"Wyscout ID: {player_id}",
        "",
        "Physical zone membership is computed",
        "from actual shot coordinates and",
        "the selected grid-cell mask.",
        "",
        "Nearby historical shots are counted",
        "within 18m of the selected zone peak.",
        "They may be outside the blue boundary.",
        "",
        "All prepared shots can be visualized.",
        "Only records with historical OOF xG",
        "are used for goal-minus-xG evidence.",
        "",
    ]

    for scenario, rows in (
        by_scenario.items()
    ):
        shot_foot = rows[0][
            "shot_foot"
        ]

        key = (
            player_id,
            shot_foot,
        )

        all_shots = historical_index.get(
            key,
            [],
        )

        eligible_shots = [
            shot
            for shot in all_shots
            if shot["has_reference"]
        ]

        surface = make_surface(
            rows
        )

        evidence_input = [
            {
                "x": shot["x_m"],
                "y": shot["y_m"],
                "is_goal": shot["is_goal"],
                "reference_xg": (
                    shot["historical_reference_xg"]
                ),
            }
            for shot in eligible_shots
        ]

        evidence = calculate_local_evidence(
            evidence_input,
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

        zone = selection["winner"]

        classified = classify_historical_shots(
            all_shots,
            surface,
            zone,
        )

        stats = summarize_shots(
            classified,
            zone,
            surface,
            evidence,
        )

        label = SCENARIO_LABELS.get(
            scenario,
            scenario.replace("_", " ").title(),
        )

        outputs.append({
            "scenario": scenario,
            "label": label,
            "surface": surface,
            "zone": zone,
            "classified": classified,
            "stats": stats,
        })

        summaries.append({
            "player_id": player_id,
            "player_name": player_name,
            "scenario": scenario,
            "shot_foot": shot_foot,
            **stats,
        })

        for shot in classified:
            shot_rows.append({
                "scenario": scenario,
                "event_id": shot["event_id"],
                "player_id": player_id,
                "shot_foot": shot_foot,
                "x_m": shot["x_m"],
                "y_m": shot["y_m"],
                "is_goal": shot["is_goal"],
                "reference_source": shot["source"],
                "has_historical_xg": (
                    shot["has_reference"]
                ),
                "historical_reference_xg": (
                    shot["historical_reference_xg"]
                ),
                "inside_plotted_grid": (
                    shot["inside_plotted_grid"]
                ),
                "inside_maximum_zone": (
                    shot["inside_maximum_zone"]
                ),
            })

        individual_path = (
            folder
            / f"audited_{scenario}.png"
        )

        save_individual_map(
            individual_path,
            surface,
            zone,
            classified,
            f"{player_name} — {label}",
        )

        report.extend([
            "=" * 65,
            f"TYPE: {label}",
            "=" * 65,
            f"Physical foot: {shot_foot}",
            "",
            f"Maximum zone identified: "
            f"{'YES' if stats['zone_exists'] else 'NO'}",
            "",
            f"All historical shots: "
            f"{stats['total_historical_shots']}",
            f"All historical goals: "
            f"{stats['total_historical_goals']}",
            f"Eligible historical OOF shots: "
            f"{stats['eligible_historical_shots']}",
            "",
            f"Shots INSIDE BLUE ZONE: "
            f"{stats['shots_inside_zone']}",
            f"Goals INSIDE BLUE ZONE: "
            f"{stats['goals_inside_zone']}",
            f"Conversion inside zone: "
            f"{stats['inside_zone_conversion_pct']:.2f}%",
            "",
            f"Eligible shots inside zone: "
            f"{stats['eligible_shots_inside_zone']}",
            f"Eligible goals inside zone: "
            f"{stats['eligible_goals_inside_zone']}",
            f"Eligible xG inside zone: "
            f"{stats['eligible_xg_inside_zone']:.3f}",
            f"Eligible goals - xG inside: "
            f"{stats['eligible_goals_minus_xg_inside']:+.3f}",
            "",
            f"Former-test shots inside: "
            f"{stats['former_test_shots_inside_zone']}",
            f"Former-test goals inside: "
            f"{stats['former_test_goals_inside_zone']}",
            "",
        ])

        if zone is not None:
            report.extend([
                f"Zone area: "
                f"{stats['zone_area_m2']:.2f} m2",
                f"Peak position: "
                f"({stats['peak_x_m']:.2f}, "
                f"{stats['peak_y_m']:.2f})",
                "",
                "NEIGHBORHOOD AROUND PEAK (18m)",
                f"Eligible shots nearby: "
                f"{stats['eligible_shots_within_18m_of_peak']}",
                f"Eligible goals nearby: "
                f"{stats['eligible_goals_within_18m_of_peak']}",
                f"Former-test shots nearby: "
                f"{stats['former_test_shots_within_18m']}",
                f"Former-test goals nearby: "
                f"{stats['former_test_goals_within_18m']}",
                f"Peak kernel support: "
                f"{stats['peak_kernel_support']:.3f}",
                f"Peak weighted goals - xG: "
                f"{stats['peak_kernel_residual']:+.3f}",
                "",
            ])

    save_overview(
        folder
        / "audited_maximum_danger_overview.png",
        player_name,
        outputs,
    )

    save_csv(
        folder
        / "audited_zone_summary.csv",
        summaries,
    )

    save_csv(
        folder
        / "audited_historical_shots.csv",
        shot_rows,
    )

    report.extend([
        "=" * 65,
        "IMPORTANT LIMITATIONS",
        "=" * 65,
        "",
        "1. Blue-zone shot counts refer to actual",
        "   coordinates assigned to raster cells.",
        "",
        "2. The 18m neighborhood is NOT identical",
        "   to the blue zone.",
        "",
        "3. Shots without historical OOF xG count",
        "   toward raw shot/goal totals, but not",
        "   toward goals-minus-xG calculations.",
        "",
        "4. Zones are selected using historical",
        "   outcomes and are descriptive.",
        "   These are not independent test results.",
        "",
        "5. Local outcome observations are already",
        "   involved in M6-Profile personalization.",
        "",
        "6. Goal locations do not independently",
        "   validate a selected maximum-danger zone.",
        "",
        "7. Wyscout head_or_other is not limited",
        "   to headed shots.",
    ])

    (
        folder / "audited_zone_report.txt"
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
            "--min-support must be >= 0."
        )

    if args.min_shots < 1:
        parser.error(
            "--min-shots must be >= 1."
        )

    if args.min_goals < 1:
        parser.error(
            "--min-goals must be >= 1."
        )

    if args.min_cells < 1:
        parser.error(
            "--min-cells must be >= 1."
        )

    if args.bandwidth <= 0:
        parser.error(
            "--bandwidth must be positive."
        )

    folders = find_player_folders(
        None if args.all else args.player
    )

    historical_index = (
        load_all_historical_shots()
    )

    print(
        "Historical records loaded:",
        sum(
            len(shots)
            for shots in historical_index.values()
        ),
    )

    for folder in folders:
        analyze_player(
            folder,
            historical_index,
            args,
        )


if __name__ == "__main__":
    main()
