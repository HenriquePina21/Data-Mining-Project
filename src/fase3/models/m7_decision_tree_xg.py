
"""
M7 - DECISION TREE (CART) xG

Third algorithm family:
    1. Logistic Regression
    2. Decision Tree (CART)
    3. Histogram Gradient Boosting

Dataset and evaluation:
    Same original training and official test as M6.
    Same M6-B input features.
    Chronological internal validation.
    Hyperparameter selection by Brier Score.

Run:
    python src/fase3/models/m7_decision_tree_xg.py

Outputs:
    results/m7/
"""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
)
from sklearn import __version__ as sklearn_version

from m6_global_xg import (
    SEED,
    TRAIN_FILE,
    TEST_FILE,
    load_csv,
    validate_data,
    chronological_split,
    make_features,
    feature_names,
    get_target,
    evaluate,
)


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "results/m7"

M6_PREDICTIONS = (
    ROOT
    / "results/m6/global_test_predictions.csv"
)

MODEL_TYPE = "M6-B"

PARAMETER_GRID = [
    {
        "max_depth": 3,
        "min_samples_leaf": 100,
        "ccp_alpha": 0.0,
    },
    {
        "max_depth": 4,
        "min_samples_leaf": 100,
        "ccp_alpha": 0.0,
    },
    {
        "max_depth": 5,
        "min_samples_leaf": 100,
        "ccp_alpha": 0.0,
    },
    {
        "max_depth": 6,
        "min_samples_leaf": 150,
        "ccp_alpha": 0.0,
    },
    {
        "max_depth": 8,
        "min_samples_leaf": 200,
        "ccp_alpha": 0.0,
    },
    {
        "max_depth": 5,
        "min_samples_leaf": 100,
        "ccp_alpha": 0.0001,
    },
    {
        "max_depth": 6,
        "min_samples_leaf": 150,
        "ccp_alpha": 0.0005,
    },
    {
        "max_depth": 8,
        "min_samples_leaf": 200,
        "ccp_alpha": 0.001,
    },
]


def create_model(parameters):
    return DecisionTreeClassifier(
        criterion="log_loss",
        splitter="best",
        max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        ccp_alpha=parameters["ccp_alpha"],
        random_state=SEED,
    )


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
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def format_metrics(name, metrics):
    return (
        f"{name}: "
        f"Brier={metrics['brier']:.6f} | "
        f"LogLoss={metrics['log_loss']:.6f} | "
        f"AUC={metrics['auc']:.6f} | "
        f"xG={metrics['xg']:.2f}"
    )


def compare_m6(test, m7_probabilities):
    if not M6_PREDICTIONS.exists():
        print(
            "M6 predictions not found. "
            "Skipping direct comparison."
        )
        return None

    with M6_PREDICTIONS.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    m6_by_id = {
        int(row["event_id"]): row
        for row in rows
    }

    test_ids = {
        row["event_id"]
        for row in test
    }

    if (
        len(rows) != len(m6_by_id)
        or set(m6_by_id) != test_ids
    ):
        raise ValueError(
            "M6/M7 official test events do not match."
        )

    m6_probabilities = []

    for row in test:
        original = m6_by_id[row["event_id"]]

        if (
            int(original["is_goal"])
            != row["is_goal"]
        ):
            raise ValueError(
                "M6/M7 target mismatch."
            )

        if (
            int(original["match_id"])
            != row["match_id"]
        ):
            raise ValueError(
                "M6/M7 match mismatch."
            )

        m6_probabilities.append(
            float(original["m6_global_xg"])
        )

    y = get_target(test)

    m6_metrics = evaluate(
        y,
        np.asarray(m6_probabilities),
    )

    m7_metrics = evaluate(
        y,
        m7_probabilities,
    )

    return {
        "m6": m6_metrics,
        "m7": m7_metrics,
        "difference_m7_minus_m6": {
            metric: (
                m7_metrics[metric]
                - m6_metrics[metric]
            )
            for metric in (
                "brier",
                "log_loss",
                "auc",
            )
        },
    }


def save_tree(model, names):
    fig, axis = plt.subplots(
        figsize=(19, 9)
    )

    plot_tree(
        model,
        feature_names=names,
        class_names=[
            "No goal",
            "Goal",
        ],
        max_depth=3,
        filled=True,
        rounded=True,
        proportion=True,
        fontsize=8,
        ax=axis,
    )

    fig.suptitle(
        "M7 CART - Decision Tree"
    )

    fig.savefig(
        OUTPUT / "m7_tree.png",
        dpi=170,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== M7 CART xG =====")

    # 1. Load and validate original M6 dataset

    train = load_csv(TRAIN_FILE)
    test = load_csv(TEST_FILE)

    integrity = validate_data(
        train,
        test,
    )

    print(f"Training shots: {len(train)}")
    print(f"Official test shots: {len(test)}")

    # 2. Chronological internal validation

    (
        internal_train,
        validation,
        boundary,
    ) = chronological_split(train)

    X_train = make_features(
        internal_train,
        MODEL_TYPE,
    )

    y_train = get_target(
        internal_train
    )

    X_validation = make_features(
        validation,
        MODEL_TYPE,
    )

    y_validation = get_target(
        validation
    )

    print(
        f"Internal training: {len(internal_train)}"
    )
    print(
        f"Validation: {len(validation)}"
    )
    print(
        f"Validation boundary: {boundary.isoformat()}"
    )

    # 3. Hyperparameter selection

    validation_results = []

    for index, parameters in enumerate(
        PARAMETER_GRID,
        start=1,
    ):
        model = create_model(
            parameters
        )

        model.fit(
            X_train,
            y_train,
        )

        predictions = (
            model.predict_proba(
                X_validation
            )[:, 1]
        )

        metrics = evaluate(
            y_validation,
            predictions,
        )

        result = {
            "configuration": index,
            "parameters": parameters,
            "metrics": metrics,
            "depth": int(model.get_depth()),
            "leaves": int(model.get_n_leaves()),
        }

        validation_results.append(
            result
        )

        print(
            f"Config {index}: "
            f"depth={model.get_depth()} | "
            f"leaves={model.get_n_leaves()} | "
            f"Brier={metrics['brier']:.6f} | "
            f"LogLoss={metrics['log_loss']:.6f} | "
            f"AUC={metrics['auc']:.6f}"
        )

    selected = min(
        validation_results,
        key=lambda result: (
            result["metrics"]["brier"],
            result["metrics"]["log_loss"],
            result["leaves"],
        ),
    )

    print(
        "\nSelected parameters:",
        selected["parameters"],
    )

    # 4. Train selected model on full M6 training

    final_model = create_model(
        selected["parameters"]
    )

    X_full_train = make_features(
        train,
        MODEL_TYPE,
    )

    y_full_train = get_target(
        train
    )

    final_model.fit(
        X_full_train,
        y_full_train,
    )

    # 5. Official test - evaluated after selection

    X_test = make_features(
        test,
        MODEL_TYPE,
    )

    y_test = get_target(test)

    test_predictions = (
        final_model.predict_proba(
            X_test
        )[:, 1]
    )

    test_metrics = evaluate(
        y_test,
        test_predictions,
    )

    train_metrics = evaluate(
        y_full_train,
        final_model.predict_proba(
            X_full_train
        )[:, 1],
    )

    print(
        "\n",
        format_metrics(
            "Training",
            train_metrics,
        ),
    )

    print(
        format_metrics(
            "Official test",
            test_metrics,
        )
    )

    # 6. Compare against frozen M6 predictions

    comparison = compare_m6(
        test,
        test_predictions,
    )

    if comparison:
        print(
            "\n===== M6 vs M7 ====="
        )

        print(
            format_metrics(
                "M6 Global",
                comparison["m6"],
            )
        )

        print(
            format_metrics(
                "M7 CART",
                comparison["m7"],
            )
        )

        print(
            "M7 - M6:",
            comparison["difference_m7_minus_m6"],
        )

    # 7. Save test predictions

    prediction_rows = []

    for row, probability in zip(
        test,
        test_predictions,
    ):
        prediction_rows.append({
            "event_id": row["event_id"],
            "match_id": row["match_id"],
            "match_date_utc": row[
                "match_date_utc"
            ],
            "competition": row["competition"],
            "player_id": row["player_id"],
            "player_name": row["player_name"],
            "finish_type": row["finish_type"],
            "shot_foot": row["shot_foot"],
            "is_goal": row["is_goal"],
            "m7_cart_xg": float(probability),
        })

    save_csv(
        OUTPUT / "m7_test_predictions.csv",
        prediction_rows,
    )

    # 8. Feature importance

    names = feature_names(
        MODEL_TYPE
    )

    importance_rows = [
        {
            "feature": name,
            "importance": float(importance),
        }
        for name, importance in zip(
            names,
            final_model.feature_importances_,
        )
    ]

    importance_rows.sort(
        key=lambda row: row["importance"],
        reverse=True,
    )

    save_csv(
        OUTPUT / "m7_feature_importance.csv",
        importance_rows,
    )

    # 9. Plot tree

    save_tree(
        final_model,
        names,
    )

    # 10. Save model

    joblib.dump(
        {
            "model": final_model,
            "model_type": "M7-CART",
            "input_feature_scheme": MODEL_TYPE,
            "features": names,
            "parameters": selected["parameters"],
            "seed": SEED,
            "training_shots": len(train),
            "validation_boundary": boundary.isoformat(),
        },
        OUTPUT / "m7_model.joblib",
    )

    # 11. Save experimental metrics

    report_data = {
        "model": "M7 CART xG",
        "seed": SEED,
        "scikit_learn_version": sklearn_version,
        "integrity": integrity,
        "train_shots": len(train),
        "internal_train_shots": len(internal_train),
        "validation_shots": len(validation),
        "test_shots": len(test),
        "validation_boundary": boundary.isoformat(),
        "all_validation_results": validation_results,
        "selected_configuration": selected,
        "final_tree_depth": int(
            final_model.get_depth()
        ),
        "final_tree_leaves": int(
            final_model.get_n_leaves()
        ),
        "train_metrics": train_metrics,
        "official_test": test_metrics,
        "m6_comparison": comparison,
        "feature_importance": importance_rows,
    }

    (
        OUTPUT / "m7_metrics.json"
    ).write_text(
        json.dumps(
            report_data,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 12. Human-readable report

    lines = [
        "===== M7 CART xG =====",
        "",
        f"Seed: {SEED}",
        f"Training shots: {len(train)}",
        f"Validation shots: {len(validation)}",
        f"Test shots: {len(test)}",
        f"Validation boundary: {boundary.isoformat()}",
        f"Selected parameters: {selected['parameters']}",
        f"Final depth: {final_model.get_depth()}",
        f"Final leaves: {final_model.get_n_leaves()}",
        "",
        format_metrics(
            "Validation",
            selected["metrics"],
        ),
        format_metrics(
            "Training",
            train_metrics,
        ),
        format_metrics(
            "Official test",
            test_metrics,
        ),
    ]

    if comparison:
        lines.extend([
            "",
            "===== COMPARISON =====",
            format_metrics(
                "M6 Global",
                comparison["m6"],
            ),
            format_metrics(
                "M7 CART",
                comparison["m7"],
            ),
            "Difference M7 - M6: "
            + str(
                comparison["difference_m7_minus_m6"]
            ),
        ])

    lines.extend([
        "",
        "===== FEATURE IMPORTANCE =====",
    ])

    for row in importance_rows:
        lines.append(
            f"{row['feature']}: "
            f"{row['importance']:.6f}"
        )

    lines.extend([
        "",
        "The official test was not used "
        "for hyperparameter selection.",
        "Feature importance is impurity-based "
        "and must be interpreted cautiously.",
    ])

    report = "\n".join(lines)

    (
        OUTPUT / "m7_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print("\n" + report)
    print("\n===== M7 FINISHED =====")


if __name__ == "__main__":
    main()
