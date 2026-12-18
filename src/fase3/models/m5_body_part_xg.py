
"""
M5 - GEOMETRIC XG + BODY PART

Features:
    - distance_to_goal_m
    - shot_angle_deg
    - body_part (left_foot, right_foot, head_or_other)

M1:
    Distance + angle

M5:
    Distance + angle + body part

Methodology:
    - Official chronological train/test split
    - Internal temporal validation
    - Logistic regression
    - C tuned only on internal validation
    - Same official test shots as M1
    - Paired bootstrap by match
    - Diagnostic calibration by body part
    - No player IDs used as predictive features

Run:
    python src/fase3/models/m5_body_part_xg.py

Outputs:
    results/m5_body_part/
        m5_report.txt
        m5_metrics.json
        m5_validation.csv
        m5_predictions.csv
        m5_body_part_calibration.csv
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from m4_local_logistic_xg import (
    ROOT,
    read_shots,
    train_m1,
    predict_m1,
    internal_split,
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

BODY_PART_FILE = (
    ROOT
    / "results/pre_m5_diagnostics"
    / "shot_body_parts.csv"
)

OUTPUT = (
    ROOT / "results/m5_body_part"
)


# ============================================================
# CONFIGURATION
# ============================================================

VALID_BODY_PARTS = {
    "right_foot",
    "left_foot",
    "head_or_other",
}

C_VALUES = [
    0.01,
    0.1,
    1.0,
    10.0,
]

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

EPS = 1e-12


# ============================================================
# HELPERS
# ============================================================

def save_csv(path, rows):
    if not rows:
        return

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


def attach_body_parts(train, test):
    if not BODY_PART_FILE.exists():
        raise FileNotFoundError(
            f"Missing: {BODY_PART_FILE}\n"
            "Execute diagnose_shot_types.py first."
        )

    records = {
        record["event_id"]: record
        for record in train + test
    }

    found = set()

    with BODY_PART_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            event_id = int(row["event_id"])

            if event_id not in records:
                continue

            if event_id in found:
                raise ValueError(
                    f"Duplicate event: {event_id}"
                )

            found.add(event_id)

            body_part = row["body_part"]

            if body_part not in VALID_BODY_PARTS:
                raise ValueError(
                    f"Unknown body part for "
                    f"event {event_id}: {body_part}"
                )

            shot = records[event_id]

            if (
                int(row["is_goal"]) != shot["goal"]
                or int(row["match_id"]) != shot["match_id"]
            ):
                raise ValueError(
                    f"Data alignment error: {event_id}"
                )

            if row["split"] != (
                "train"
                if event_id in {
                    r["event_id"] for r in train
                }
                else "test"
            ):
                raise ValueError(
                    f"Split mismatch: {event_id}"
                )

            shot["body_part"] = body_part

    if found != set(records):
        raise ValueError(
            f"Missing body part for "
            f"{len(set(records) - found)} shots."
        )


# ============================================================
# MODEL FEATURES
# ============================================================

def geometric_matrix(records):
    return np.asarray(
        [
            [
                record["distance"],
                record["angle"],
            ]
            for record in records
        ],
        dtype=float,
    )


def body_part_matrix(records):
    """
    Right foot is the reference category.

    Features:
        left_foot
        head_or_other
    """

    return np.asarray(
        [
            [
                int(
                    record["body_part"]
                    == "left_foot"
                ),
                int(
                    record["body_part"]
                    == "head_or_other"
                ),
            ]
            for record in records
        ],
        dtype=float,
    )


def target(records):
    return np.asarray(
        [record["goal"] for record in records],
        dtype=int,
    )


# ============================================================
# M5 MODEL
# ============================================================

class BodyPartXG:
    """
    Logistic regression where geometry is standardized
    and body-part indicators remain binary.

    The body-part effect is an additive change
    on the log-odds scale.
    """

    def __init__(self, c):
        self.c = float(c)
        self.scaler = StandardScaler()

        self.model = LogisticRegression(
            C=self.c,
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_SEED,
        )

    def features(self, records, fit=False):
        geometry = geometric_matrix(records)

        if fit:
            transformed = (
                self.scaler.fit_transform(geometry)
            )
        else:
            transformed = (
                self.scaler.transform(geometry)
            )

        return np.column_stack([
            transformed,
            body_part_matrix(records),
        ])

    def fit(self, records):
        X = self.features(
            records,
            fit=True,
        )

        self.model.fit(
            X,
            target(records),
        )

        return self

    def predict(self, records):
        X = self.features(
            records,
            fit=False,
        )

        return self.model.predict_proba(
            X
        )[:, 1]

    def coefficients(self):
        coefficients = self.model.coef_[0]

        return {
            "intercept_scaled": float(
                self.model.intercept_[0]
            ),
            "distance_scaled": float(
                coefficients[0]
            ),
            "angle_scaled": float(
                coefficients[1]
            ),
            "left_foot_vs_right_foot": float(
                coefficients[2]
            ),
            "head_or_other_vs_right_foot": float(
                coefficients[3]
            ),
            "odds_ratio_left_vs_right": float(
                np.exp(coefficients[2])
            ),
            "odds_ratio_head_vs_right": float(
                np.exp(coefficients[3])
            ),
        }


# ============================================================
# METRICS
# ============================================================

def loss_vector(y, p):
    p = np.clip(
        p,
        EPS,
        1 - EPS,
    )

    return (
        -y * np.log(p)
        - (1 - y) * np.log1p(-p)
    )


def evaluate(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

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
# INTERNAL TEMPORAL VALIDATION
# ============================================================

def validate(train):
    internal_train, validation = internal_split(
        train
    )

    y = target(validation)

    # Reference model M1.
    m1 = train_m1(internal_train)

    p1 = predict_m1(
        m1,
        validation,
    )

    baseline = evaluate(y, p1)

    rows = [{
        "model": "M1",
        "c": "",
        **baseline,
    }]

    for c in C_VALUES:
        model = BodyPartXG(c).fit(
            internal_train
        )

        predictions = model.predict(
            validation
        )

        metrics = evaluate(
            y,
            predictions,
        )

        rows.append({
            "model": "M5",
            "c": c,
            **metrics,
        })

    # Select by Brier, break ties by Log Loss.
    personalized = [
        row for row in rows
        if row["model"] == "M5"
    ]

    best_m5 = min(
        personalized,
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    best_overall = min(
        rows,
        key=lambda r: (
            r["brier"],
            r["log_loss"],
        ),
    )

    return {
        "internal_train_shots": len(
            internal_train
        ),
        "validation_shots": len(
            validation
        ),
        "baseline": rows[0],
        "best_m5": best_m5,
        "best_overall": best_overall,
        "rows": rows,
    }


# ============================================================
# BOOTSTRAP BY MATCH
# ============================================================

def bootstrap_by_match(
    records,
    y,
    p1,
    p5,
):
    groups = defaultdict(list)

    for i, record in enumerate(records):
        groups[
            record["match_id"]
        ].append(i)

    loss_brier = (
        (y - p5) ** 2
        - (y - p1) ** 2
    )

    loss_log = (
        loss_vector(y, p5)
        - loss_vector(y, p1)
    )

    match_rows = np.asarray([
        [
            len(indices),
            loss_brier[indices].sum(),
            loss_log[indices].sum(),
        ]
        for _, indices in sorted(groups.items())
    ])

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

    totals = match_rows[samples].sum(
        axis=1
    )

    brier = (
        totals[:, 1]
        / totals[:, 0]
    )

    logloss = (
        totals[:, 2]
        / totals[:, 0]
    )

    return {
        "delta_brier_M5_minus_M1": float(
            loss_brier.mean()
        ),
        "delta_brier_ci95": [
            float(np.percentile(brier, 2.5)),
            float(np.percentile(brier, 97.5)),
        ],
        "delta_log_loss_M5_minus_M1": float(
            loss_log.mean()
        ),
        "delta_log_loss_ci95": [
            float(np.percentile(logloss, 2.5)),
            float(np.percentile(logloss, 97.5)),
        ],
        "matches": len(groups),
    }


# ============================================================
# CALIBRATION BY BODY PART
# ============================================================

def body_part_calibration(
    records,
    p1,
    p5,
):
    rows = []

    for body_part in sorted(
        VALID_BODY_PARTS
    ):
        indices = [
            i
            for i, record in enumerate(records)
            if record["body_part"] == body_part
        ]

        if not indices:
            continue

        y = target([
            records[i] for i in indices
        ])

        for model_name, predictions in [
            ("M1", p1),
            ("M5", p5),
        ]:
            metrics = evaluate(
                y,
                predictions[indices],
            )

            rows.append({
                "body_part": body_part,
                "model": model_name,
                **metrics,
            })

    return rows


# ============================================================
# REPORT
# ============================================================

def generate_report(
    validation,
    metrics,
    comparison,
    calibration,
    coefficients,
):
    lines = [
        "===== M5 BODY PART XG =====",
        "",
        "Features:",
        "  - Distance to opponent goal",
        "  - Shot angle",
        "  - Body part",
        "",
        "===== INTERNAL VALIDATION =====",
        "",
        f"Internal training shots: "
        f"{validation['internal_train_shots']}",
        f"Validation shots: "
        f"{validation['validation_shots']}",
        "",
        "Model | C | Brier | Log Loss | AUC",
    ]

    for row in validation["rows"]:
        lines.append(
            f"{row['model']:5} | "
            f"{str(row['c']):>4} | "
            f"{row['brier']:.6f} | "
            f"{row['log_loss']:.6f} | "
            f"{row['auc']:.6f}"
        )

    lines.extend([
        "",
        "Selected model in validation: "
        f"{validation['best_overall']['model']}",
        "Best M5 regularization C: "
        f"{validation['best_m5']['c']}",
        "",
        "===== OFFICIAL TEST =====",
        "",
        "Model | Brier | Log Loss | AUC | xG | Goals",
    ])

    for name, result in metrics.items():
        lines.append(
            f"{name:5} | "
            f"{result['brier']:.6f} | "
            f"{result['log_loss']:.6f} | "
            f"{result['auc']:.6f} | "
            f"{result['xg']:.3f} | "
            f"{result['goals']}"
        )

    lines.extend([
        "",
        "===== PAIRED BOOTSTRAP =====",
        "",
        f"Delta Brier M5-M1: "
        f"{comparison['delta_brier_M5_minus_M1']:+.8f}",
        f"Brier 95% CI: "
        f"{comparison['delta_brier_ci95']}",
        f"Delta Log Loss M5-M1: "
        f"{comparison['delta_log_loss_M5_minus_M1']:+.8f}",
        f"Log Loss 95% CI: "
        f"{comparison['delta_log_loss_ci95']}",
        "",
        "Negative differences favor M5.",
        "",
        "===== TEST CALIBRATION BY BODY PART =====",
        "",
        "Part | Model | Shots | Goals | xG | Goals-xG",
    ])

    for row in calibration:
        lines.append(
            f"{row['body_part']:15} "
            f"{row['model']:4} "
            f"{row['shots']:5} "
            f"{row['goals']:5} "
            f"{row['xg']:7.2f} "
            f"{row['goals_minus_xg']:+8.2f}"
        )

    lines.extend([
        "",
        "===== BODY PART COEFFICIENTS =====",
        "",
        f"Left foot odds ratio vs right foot: "
        f"{coefficients['odds_ratio_left_vs_right']:.4f}",
        f"Head/other odds ratio vs right foot: "
        f"{coefficients['odds_ratio_head_vs_right']:.4f}",
        "",
        "These are conditional associations given",
        "the modeled geometry, not causal effects.",
        "",
        "===== LIMITATIONS =====",
        "",
        "1. No player-specific corrections in M5.",
        "2. Body-part effects are additive on log-odds.",
        "3. M5 does not model body-part interactions",
        "   with shot position yet.",
        "4. Tag 403 includes head or other body part.",
        "5. Defender/goalkeeper positions are absent.",
        "6. Test data are not used in hyperparameter tuning.",
        "7. The test set was already inspected during",
        "   earlier project experiments, so results",
        "   are exploratory rather than fresh confirmation.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "m5_report.txt").write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(report)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M5 BODY PART XG =====")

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

    if (
        {r["event_id"] for r in train}
        & {r["event_id"] for r in test}
    ):
        raise ValueError(
            "Train/test event overlap."
        )

    if (
        {r["match_id"] for r in train}
        & {r["match_id"] for r in test}
    ):
        raise ValueError(
            "Train/test match overlap."
        )

    attach_body_parts(
        train, test
    )

    # --------------------------------------------------------
    # INTERNAL VALIDATION
    # --------------------------------------------------------

    print("\nRunning temporal validation...")

    validation = validate(
        train
    )

    save_csv(
        OUTPUT / "m5_validation.csv",
        validation["rows"],
    )

    selected_c = float(
        validation["best_m5"]["c"]
    )

    # --------------------------------------------------------
    # FINAL TRAINING
    # --------------------------------------------------------

    print("\nTraining M1 and M5 on official train...")

    m1 = train_m1(
        train
    )

    m5 = BodyPartXG(
        selected_c
    ).fit(train)

    p1 = predict_m1(
        m1, test
    )

    p5 = m5.predict(
        test
    )

    y = target(test)

    m1_metrics = evaluate(
        y, p1
    )

    m5_metrics = evaluate(
        y, p5
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    comparison = bootstrap_by_match(
        test,
        y,
        p1,
        p5,
    )

    calibration = body_part_calibration(
        test,
        p1,
        p5,
    )

    coefficients = m5.coefficients()

    # --------------------------------------------------------
    # OUTPUTS
    # --------------------------------------------------------

    rows = []

    for i, record in enumerate(test):
        rows.append({
            "event_id": record["event_id"],
            "match_id": record["match_id"],
            "player_id": record["player_id"],
            "body_part": record["body_part"],
            "is_goal": record["goal"],
            "distance_to_goal_m": record["distance"],
            "shot_angle_deg": record["angle"],
            "xg_m1": float(p1[i]),
            "xg_m5": float(p5[i]),
        })

    save_csv(
        OUTPUT / "m5_predictions.csv",
        rows,
    )

    save_csv(
        OUTPUT / "m5_body_part_calibration.csv",
        calibration,
    )

    result = {
        "model": "M5 geometry + body part",
        "selected_c": selected_c,
        "validation_selected_model": (
            validation["best_overall"]["model"]
        ),
        "internal_validation": validation,
        "official_test_metrics": {
            "M1": m1_metrics,
            "M5": m5_metrics,
        },
        "paired_bootstrap": comparison,
        "coefficients": coefficients,
    }

    (OUTPUT / "m5_metrics.json").write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    generate_report(
        validation,
        {
            "M1": m1_metrics,
            "M5": m5_metrics,
        },
        comparison,
        calibration,
        coefficients,
    )

    print("\n===== GENERATED FILES =====")

    for path in sorted(OUTPUT.iterdir()):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
