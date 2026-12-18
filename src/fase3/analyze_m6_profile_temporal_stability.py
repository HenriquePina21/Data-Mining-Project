
"""
M6-PROFILE — TEMPORAL STABILITY
==============================

Compare maximum-danger zones using two snapshots:

OLD:
    M6-H trained on original M6 training data.
    Historical support: original training OOF only.

CURRENT:
    M6-Profile trained on original train + test.
    Historical support: all eligible OOF + former test.

Evaluate OLD zones on FUTURE shots from the
former official test, without using future
outcomes to construct those old zones.

Outputs:
    results/m6/profile/temporal_stability/
        temporal_stability_report.txt
        temporal_stability_summary.csv
        temporal_future_shots.csv
        <player>_<scenario>_stability.png

Run:
    python src/fase3/analyze_m6_profile_temporal_stability.py

    python src/fase3/analyze_m6_profile_temporal_stability.py \
        --players Salah Kane Mahrez
"""

import argparse
import csv
import math
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
from m6_hierarchical_xg import predict_hierarchical

from m6_profile_xg import (
    load_profile,
    make_profile_queries,
    predict_profile,
)

from mark_profile_danger_zones import (
    calculate_local_evidence,
    select_maximum_zone,
)

from plot_player_danger_zones import (
    create_grid,
    draw_pitch,
)


OLD_MODEL_PATH = (
    ROOT
    / "results/m6/hierarchical/m6_h_model.joblib"
)

HISTORY_PATH = (
    ROOT
    / "results/m6/profile/"
    "profile_historical_probabilities.csv"
)

OUTPUT = (
    ROOT
    / "results/m6/profile/temporal_stability"
)


# ============================================================
# UTILITIES
# ============================================================

def normalize(text):
    text = unicodedata.normalize(
        "NFKD",
        str(text),
    )

    return "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    ).lower()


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


def read_history():
    with HISTORY_PATH.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        rows = list(
            csv.DictReader(stream)
        )

    records = []

    for row in rows:
        reference_raw = row[
            "historical_reference_xg"
        ].strip()

        has_reference = bool(
            reference_raw
        )

        records.append({
            "event_id": row["event_id"],
            "player_id": int(
                row["player_id"]
            ),
            "player_name": row["player_name"],
            "shot_foot": row["shot_foot"],
            "finish_type": row["finish_type"],
            "x_m": float(row["x_m"]),
            "y_m": float(row["y_m"]),
            "is_goal": int(
                row["is_goal"]
            ),
            "reference_xg": (
                float(reference_raw)
                if has_reference
                else None
            ),
            "has_reference": has_reference,
            "source": row["reference_source"],
        })

    return records


def resolve_player(artifact, query):
    names = artifact[
        "player_names"
    ]

    if str(query).isdigit():
        pid = int(query)

        if pid not in names:
            raise ValueError(
                f"Unknown player ID: {pid}"
            )

        return pid, names[pid]

    matches = [
        (pid, name)
        for pid, name in names.items()
        if normalize(query) in normalize(name)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Player '{query}' matched "
            f"{len(matches)} players."
        )

    return matches[0]


def scenarios_for_foot(foot):
    if foot == "right":
        return [
            ("dominant_foot", "right"),
            ("weak_foot", "left"),
            ("head_or_other", "head_or_other"),
        ]

    if foot == "left":
        return [
            ("dominant_foot", "left"),
            ("weak_foot", "right"),
            ("head_or_other", "head_or_other"),
        ]

    if foot == "both":
        return [
            ("dominant_right", "right"),
            ("dominant_left", "left"),
            ("head_or_other", "head_or_other"),
        ]

    raise ValueError(
        f"Unsupported preferred foot: {foot}"
    )


# ============================================================
# HISTORICAL GROUPING
# ============================================================

def split_history(records):
    old = defaultdict(list)
    current = defaultdict(list)
    future = defaultdict(list)

    for row in records:
        key = (
            row["player_id"],
            row["shot_foot"],
        )

        source = row["source"]

        is_future = (
            source
            == "pre_test_global_prediction"
        )

        if is_future:
            future[key].append(row)

        if not row["has_reference"]:
            continue

        evidence_row = {
            "x": row["x_m"],
            "y": row["y_m"],
            "is_goal": row["is_goal"],
            "reference_xg": row["reference_xg"],
        }

        if source == "chronological_oof":
            old[key].append(
                evidence_row
            )

        # Every eligible historical observation
        # contributes to the current profile.
        current[key].append(
            evidence_row
        )

    return old, current, future


# ============================================================
# PREDICT THE TWO HISTORICAL SNAPSHOTS
# ============================================================

def predict_old(artifact, queries):
    baseline = (
        artifact["global_model"]
        .predict_proba(
            make_features(
                queries,
                artifact[
                    "global_model_type"
                ],
            )
        )[:, 1]
    )

    params = artifact[
        "selected"
    ]["parameters"]

    personalized, _ = predict_hierarchical(
        queries,
        baseline,
        artifact["player_offsets"],
        artifact["type_offsets"],
        artifact["spatial_histories"],
        params["bandwidth_m"],
        params["local_lambda"],
    )

    return (
        np.asarray(
            baseline,
            dtype=float,
        ),
        np.asarray(
            personalized,
            dtype=float,
        ),
    )


def predict_current(artifact, queries):
    personalized, details = (
        predict_profile(
            artifact,
            queries,
        )
    )

    baseline = np.asarray(
        [
            detail["global_xg"]
            for detail in details
        ],
        dtype=float,
    )

    return (
        baseline,
        np.asarray(
            personalized,
            dtype=float,
        ),
    )


# ============================================================
# SELECT ZONES IN THE SAME GRID
# ============================================================

def create_surface(
    X,
    Y,
    global_xg,
    profile_xg,
):
    global_xg = np.asarray(
        global_xg,
        dtype=float,
    ).reshape(X.shape)

    profile_xg = np.asarray(
        profile_xg,
        dtype=float,
    ).reshape(X.shape)

    dx = float(
        np.median(
            np.diff(X[0, :])
        )
    )

    dy = float(
        np.median(
            np.diff(Y[:, 0])
        )
    )

    return {
        "X": X,
        "Y": Y,
        "global": global_xg,
        "profile": profile_xg,
        "delta_pp": (
            profile_xg - global_xg
        ) * 100.0,
        "cell_area": dx * dy,
    }


def identify_zone(
    surface,
    historical_shots,
    args,
):
    evidence = calculate_local_evidence(
        historical_shots,
        surface["X"],
        surface["Y"],
        bandwidth=args.bandwidth,
    )

    selected = select_maximum_zone(
        surface,
        evidence,
        percentile=args.percentile,
        min_support=args.min_support,
        min_shots=args.min_shots,
        min_goals=args.min_goals,
        min_cells=args.min_cells,
    )

    return selected["winner"]


# ============================================================
# SPATIAL OVERLAP
# ============================================================

def overlap_metrics(
    old_zone,
    current_zone,
    shape,
):
    old_mask = (
        old_zone["mask"]
        if old_zone is not None
        else np.zeros(
            shape,
            dtype=bool,
        )
    )

    current_mask = (
        current_zone["mask"]
        if current_zone is not None
        else np.zeros(
            shape,
            dtype=bool,
        )
    )

    intersection = int(
        np.logical_and(
            old_mask,
            current_mask,
        ).sum()
    )

    union = int(
        np.logical_or(
            old_mask,
            current_mask,
        ).sum()
    )

    old_cells = int(
        old_mask.sum()
    )

    current_cells = int(
        current_mask.sum()
    )

    iou = (
        intersection / union
        if union
        else None
    )

    retention = (
        intersection / old_cells
        if old_cells
        else None
    )

    return {
        "old_cells": old_cells,
        "current_cells": current_cells,
        "intersection_cells": intersection,
        "union_cells": union,
        "iou": iou,
        "old_zone_retention": retention,
        "old_mask": old_mask,
        "current_mask": current_mask,
    }


# ============================================================
# FUTURE SHOT MEMBERSHIP
# ============================================================

def shot_inside_mask(
    shot,
    X,
    Y,
    mask,
):
    x_centers = X[0, :]
    y_centers = Y[:, 0]

    dx = float(
        np.median(np.diff(x_centers))
    )

    dy = float(
        np.median(np.diff(y_centers))
    )

    x = shot["x_m"]
    y = shot["y_m"]

    if not (
        x_centers[0] - dx / 2
        <= x
        <= x_centers[-1] + dx / 2
    ):
        return False

    if not (
        y_centers[0] - dy / 2
        <= y
        <= y_centers[-1] + dy / 2
    ):
        return False

    x_edges = (
        x_centers[:-1]
        + x_centers[1:]
    ) / 2.0

    y_edges = (
        y_centers[:-1]
        + y_centers[1:]
    ) / 2.0

    xi = int(
        np.searchsorted(
            x_edges,
            x,
            side="right",
        )
    )

    yi = int(
        np.searchsorted(
            y_edges,
            y,
            side="right",
        )
    )

    return bool(
        mask[yi, xi]
    )


# ============================================================
# SCORING
# ============================================================

def brier(y, p):
    if len(y) == 0:
        return None

    return float(
        np.mean(
            (
                np.asarray(y)
                - np.asarray(p)
            ) ** 2
        )
    )


def score_future(
    future_shots,
    old_artifact,
    profile_artifact,
    player_id,
    shot_foot,
    X,
    Y,
    old_mask,
):
    if not future_shots:
        return [], {
            "future_total_shots": 0,
            "future_total_goals": 0,
            "future_inside_shots": 0,
            "future_inside_goals": 0,
            "future_inside_global_xg": 0.0,
            "future_inside_profile_xg": 0.0,
            "future_inside_goals_minus_global_xg": 0.0,
            "future_inside_goals_minus_profile_xg": 0.0,
            "brier_global_inside": None,
            "brier_profile_inside": None,
            "brier_difference_inside": None,
        }

    coordinates = [
        (
            shot["x_m"],
            shot["y_m"],
        )
        for shot in future_shots
    ]

    # Use same query builder for both snapshots.
    queries = make_profile_queries(
        profile_artifact,
        player_id,
        coordinates,
        shot_foot,
    )

    global_probs, profile_probs = (
        predict_old(
            old_artifact,
            queries,
        )
    )

    rows = []

    for shot, pg, pp in zip(
        future_shots,
        global_probs,
        profile_probs,
    ):
        inside = shot_inside_mask(
            shot,
            X,
            Y,
            old_mask,
        )

        rows.append({
            "event_id": shot["event_id"],
            "player_id": player_id,
            "shot_foot": shot_foot,
            "x_m": shot["x_m"],
            "y_m": shot["y_m"],
            "is_goal": shot["is_goal"],
            "inside_old_zone": inside,
            "old_global_xg": float(pg),
            "old_profile_xg": float(pp),
        })

    selected = [
        row
        for row in rows
        if row["inside_old_zone"]
    ]

    observed = np.asarray(
        [
            row["is_goal"]
            for row in selected
        ],
        dtype=float,
    )

    global_inside = np.asarray(
        [
            row["old_global_xg"]
            for row in selected
        ],
        dtype=float,
    )

    profile_inside = np.asarray(
        [
            row["old_profile_xg"]
            for row in selected
        ],
        dtype=float,
    )

    global_brier = brier(
        observed,
        global_inside,
    )

    profile_brier = brier(
        observed,
        profile_inside,
    )

    goals = int(
        observed.sum()
    )

    global_xg = float(
        global_inside.sum()
    )

    profile_xg = float(
        profile_inside.sum()
    )

    return rows, {
        "future_total_shots": len(rows),
        "future_total_goals": sum(
            row["is_goal"]
            for row in rows
        ),
        "future_inside_shots": len(selected),
        "future_inside_goals": goals,
        "future_inside_global_xg": global_xg,
        "future_inside_profile_xg": profile_xg,
        "future_inside_goals_minus_global_xg": (
            goals - global_xg
        ),
        "future_inside_goals_minus_profile_xg": (
            goals - profile_xg
        ),
        "brier_global_inside": global_brier,
        "brier_profile_inside": profile_brier,
        "brier_difference_inside": (
            profile_brier - global_brier
            if global_brier is not None
            else None
        ),
    }


# ============================================================
# VISUAL COMPARISON
# ============================================================

def save_zone_figure(
    path,
    title,
    old_surface,
    current_surface,
    metrics,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7),
    )

    vmax = max(
        float(
            old_surface["profile"].max()
        ),
        float(
            current_surface["profile"].max()
        ),
    ) * 100.0

    for ax, surface, mask, label in [
        (
            axes[0],
            old_surface,
            metrics["old_mask"],
            "Zona anterior ao teste",
        ),
        (
            axes[1],
            current_surface,
            metrics["current_mask"],
            "Zona com histórico atualizado",
        ),
    ]:
        mesh = ax.pcolormesh(
            surface["X"],
            surface["Y"],
            surface["profile"] * 100,
            cmap="YlOrRd",
            vmin=0,
            vmax=vmax,
            shading="nearest",
        )

        draw_pitch(ax)

        if mask.any():
            ax.contour(
                surface["X"],
                surface["Y"],
                mask.astype(float),
                levels=[0.5],
                colors=["#0284c7"],
                linewidths=2.5,
            )

        ax.set_title(label)

    fig.colorbar(
        mesh,
        ax=axes.tolist(),
        orientation="horizontal",
        label="Probabilidade estimada de golo (%)",
        fraction=0.04,
        pad=0.09,
    )

    iou = metrics["iou"]

    fig.suptitle(
        title
        + "\n"
        + (
            f"Sobreposição IoU: {iou:.3f}"
            if iou is not None
            else "Sem regiões para comparar"
        ),
        fontsize=15,
    )

    fig.savefig(
        path,
        dpi=170,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--players",
        nargs="+",
        default=[
            "Salah",
            "Kane",
            "Mahrez",
        ],
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--bandwidth",
        type=float,
        default=6.0,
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

    args = parser.parse_args()

    if args.resolution <= 0:
        parser.error(
            "Resolution must be positive."
        )

    if args.bandwidth <= 0:
        parser.error(
            "Bandwidth must be positive."
        )

    if not 0 <= args.percentile <= 100:
        parser.error(
            "Percentile must be in [0,100]."
        )

    if (
        args.min_support < 0
        or args.min_shots < 1
        or args.min_goals < 1
        or args.min_cells < 1
    ):
        parser.error(
            "Invalid evidence thresholds."
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    old_model = joblib.load(
        OLD_MODEL_PATH
    )

    profile_model = load_profile()

    all_history = read_history()

    old_history, current_history, future = (
        split_history(
            all_history
        )
    )

    X, Y, _, _ = create_grid(
        args.resolution
    )

    grid_points = list(
        zip(
            X.ravel(),
            Y.ravel(),
        )
    )

    summaries = []
    future_rows = []

    report = [
        "===== M6-PROFILE TEMPORAL STABILITY =====",
        "",
        "OLD: model trained on original M6 train.",
        "CURRENT: model trained on prepared train+test.",
        "Future outcomes are not used to select",
        "OLD maximum-danger zones.",
        "",
        "This is a retrospective, post-hoc check:",
        "the former test has already been inspected.",
        "",
        f"Grid resolution: {args.resolution}m",
        f"Selection bandwidth: {args.bandwidth}m",
        f"Max neighborhood radius: "
        f"{3*args.bandwidth}m",
        "",
    ]

    for name in args.players:
        player_id, player_name = (
            resolve_player(
                profile_model,
                name,
            )
        )

        foot = profile_model[
            "preferred_feet"
        ][player_id]

        report.extend([
            "=" * 70,
            f"PLAYER: {player_name}",
            "=" * 70,
        ])

        for scenario, shot_foot in (
            scenarios_for_foot(foot)
        ):
            key = (
                player_id,
                shot_foot,
            )

            queries = make_profile_queries(
                profile_model,
                player_id,
                grid_points,
                shot_foot,
            )

            old_global, old_profile = (
                predict_old(
                    old_model,
                    queries,
                )
            )

            new_global, new_profile = (
                predict_current(
                    profile_model,
                    queries,
                )
            )

            old_surface = create_surface(
                X,
                Y,
                old_global,
                old_profile,
            )

            new_surface = create_surface(
                X,
                Y,
                new_global,
                new_profile,
            )

            old_zone = identify_zone(
                old_surface,
                old_history.get(
                    key,
                    [],
                ),
                args,
            )

            current_zone = identify_zone(
                new_surface,
                current_history.get(
                    key,
                    [],
                ),
                args,
            )

            overlap = overlap_metrics(
                old_zone,
                current_zone,
                X.shape,
            )

            shot_evaluations, future_scores = (
                score_future(
                    future.get(
                        key,
                        [],
                    ),
                    old_model,
                    profile_model,
                    player_id,
                    shot_foot,
                    X,
                    Y,
                    overlap["old_mask"],
                )
            )

            for row in shot_evaluations:
                future_rows.append({
                    "scenario": scenario,
                    "player_name": player_name,
                    **row,
                })

            result = {
                "player_id": player_id,
                "player_name": player_name,
                "scenario": scenario,
                "shot_foot": shot_foot,
                "old_historical_oof_shots": len(
                    old_history.get(
                        key,
                        [],
                    )
                ),
                "current_historical_shots": len(
                    current_history.get(
                        key,
                        [],
                    )
                ),
                "old_zone_identified": (
                    old_zone is not None
                ),
                "current_zone_identified": (
                    current_zone is not None
                ),
                "old_zone_area_m2": (
                    overlap["old_cells"]
                    * old_surface["cell_area"]
                ),
                "current_zone_area_m2": (
                    overlap["current_cells"]
                    * new_surface["cell_area"]
                ),
                "zone_iou": overlap["iou"],
                "old_zone_retention": overlap[
                    "old_zone_retention"
                ],
                **future_scores,
            }

            summaries.append(
                result
            )

            figure_name = (
                f"{player_id}_{scenario}"
                "_stability.png"
            )

            save_zone_figure(
                OUTPUT / figure_name,
                f"{player_name} — {scenario}",
                old_surface,
                new_surface,
                overlap,
            )

            report.extend([
                "",
                f"FINISH TYPE: {scenario}",
                f"Physical foot: {shot_foot}",
                f"Old historical OOF shots: "
                f"{result['old_historical_oof_shots']}",
                f"Current eligible historical shots: "
                f"{result['current_historical_shots']}",
                f"Old zone exists: "
                f"{result['old_zone_identified']}",
                f"Current zone exists: "
                f"{result['current_zone_identified']}",
                f"Old area: "
                f"{result['old_zone_area_m2']:.2f}m2",
                f"Current area: "
                f"{result['current_zone_area_m2']:.2f}m2",
                (
                    f"Zone IoU: "
                    f"{result['zone_iou']:.3f}"
                    if result["zone_iou"] is not None
                    else "Zone IoU: N/A"
                ),
                f"Future shots in old zone: "
                f"{result['future_inside_shots']}",
                f"Future goals in old zone: "
                f"{result['future_inside_goals']}",
                f"Old global xG, future zone: "
                f"{result['future_inside_global_xg']:.3f}",
                f"Old profile xG, future zone: "
                f"{result['future_inside_profile_xg']:.3f}",
                f"Goals - old global xG: "
                f"{result['future_inside_goals_minus_global_xg']:+.3f}",
                f"Goals - old profile xG: "
                f"{result['future_inside_goals_minus_profile_xg']:+.3f}",
                (
                    "Brier profile - global: "
                    f"{result['brier_difference_inside']:+.6f}"
                    if result["brier_difference_inside"] is not None
                    else "Brier: N/A (no future zone shots)"
                ),
            ])

    save_csv(
        OUTPUT / "temporal_stability_summary.csv",
        summaries,
    )

    save_csv(
        OUTPUT / "temporal_future_shots.csv",
        future_rows,
    )

    report.extend([
        "",
        "=" * 70,
        "INTERPRETATION",
        "=" * 70,
        "",
        "Zone IoU close to 1 means the two",
        "spatial regions overlap strongly.",
        "",
        "A Brier difference below zero favors",
        "the old personalized profile.",
        "",
        "A positive future goals-minus-xG",
        "does not prove individual finishing skill.",
        "",
        "Few future shots mean estimates are",
        "highly uncertain and inconclusive.",
        "",
        "The comparison changes BOTH the learned",
        "profile and the amount of history used.",
        "",
        "The OLD zone is selected without future",
        "outcomes, but this test period has already",
        "been examined in earlier experiments.",
        "",
        "No new hyperparameters were selected",
        "using these future outcomes.",
    ])

    (
        OUTPUT / "temporal_stability_report.txt"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(
        "\n".join(report)
    )

    print(
        "\nGenerated outputs in:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
