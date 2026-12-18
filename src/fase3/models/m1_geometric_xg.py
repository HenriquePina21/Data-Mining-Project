"""M1: distance + angle logistic xG, trained on the fixed temporal split."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / 'data' / 'processed' / 'modeling'
RESULTS_DIR = BASE_DIR / 'results'


def read_split():
    metadata = json.loads((DATA_DIR / 'premier_league_split_metadata.json').read_text(encoding='utf-8'))
    with (DATA_DIR / 'premier_league_train.csv').open(encoding='utf-8', newline='') as f:
        train = list(csv.DictReader(f))
    with (DATA_DIR / 'premier_league_test.csv').open(encoding='utf-8', newline='') as f:
        test = list(csv.DictReader(f))
    if len(train) != metadata['train_shots'] or len(test) != metadata['test_shots']:
        raise ValueError('Split counts differ from metadata')
    for name, rows, key in [('train', train, 'train_match_ids'), ('test', test, 'test_match_ids')]:
        if {int(r['match_id']) for r in rows} != set(metadata[key]):
            raise ValueError(f'{name} match IDs differ from metadata')
        if sum(int(r['is_goal']) for r in rows) != metadata[f'{name}_goals']:
            raise ValueError(f'{name} goal counts differ from metadata')
    if {r['match_id'] for r in train} & {r['match_id'] for r in test}:
        raise ValueError('Match leakage between train/test')
    return train, test


def get_arrays(records):
    X = np.asarray([[float(r['distance_to_goal_m']), float(r['shot_angle_deg'])] for r in records], dtype=float)
    y = np.asarray([int(r['is_goal']) for r in records], dtype=int)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite features')
    if len(np.unique(y)) != 2:
        raise ValueError('Training and test must contain both target classes')
    return X, y


def main():
    train, test = read_split()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = get_arrays(train)
    X_test, y_test = get_arrays(test)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]

    scaler = model.named_steps['standardscaler']
    regression = model.named_steps['logisticregression']
    coefficients = regression.coef_[0] / scaler.scale_
    intercept = regression.intercept_[0] - np.dot(coefficients, scaler.mean_)

    metrics = {
        'model': 'M1 geometric xG',
        'features': ['distance_to_goal_m', 'shot_angle_deg'],
        'train_shots': len(train), 'test_shots': len(test),
        'train_goals': int(y_train.sum()), 'test_goals': int(y_test.sum()),
        'brier': float(brier_score_loss(y_test, probabilities)),
        'log_loss': float(log_loss(y_test, probabilities, labels=[0, 1])),
        'auc': float(roc_auc_score(y_test, probabilities)),
        'xg_sum': float(probabilities.sum()),
        'goals': int(y_test.sum()),
        'coefficients_original_units': {
            'intercept': float(intercept),
            'distance_per_metre': float(coefficients[0]),
            'angle_per_degree': float(coefficients[1]),
        },
    }
    (RESULTS_DIR / 'm1_metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    with (RESULTS_DIR / 'm1_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['event_id', 'match_id', 'is_goal', 'distance_to_goal_m', 'shot_angle_deg', 'xg_m1'])
        for row, p in zip(test, probabilities):
            writer.writerow([
                row['event_id'], row['match_id'], row['is_goal'],
                row['distance_to_goal_m'], row['shot_angle_deg'], f'{p:.8f}',
            ])
    print(f"M1 | Brier: {metrics['brier']:.6f} | Log Loss: {metrics['log_loss']:.6f} | AUC: {metrics['auc']:.6f}")
    print('Saved results/m1_metrics.json and results/m1_predictions.csv')


if __name__ == '__main__':
    main()
