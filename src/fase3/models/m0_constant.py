"""M0: constant goal-rate reference. Uses the fixed temporal split."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / 'data' / 'processed' / 'modeling'
RESULTS_DIR = BASE_DIR / 'results'


def read_split():
    metadata_path = DATA_DIR / 'premier_league_split_metadata.json'
    with metadata_path.open(encoding='utf-8') as f:
        metadata = json.load(f)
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


def main():
    train, test = read_split()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    y_train = np.asarray([int(r['is_goal']) for r in train], dtype=int)
    y_test = np.asarray([int(r['is_goal']) for r in test], dtype=int)
    if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
        raise ValueError('Both sets must contain both classes')
    # DummyClassifier only uses training goal prevalence, not geometric features.
    X_train = np.zeros((len(train), 1))
    X_test = np.zeros((len(test), 1))
    model = DummyClassifier(strategy='prior')
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        'model': 'M0 constant',
        'train_shots': len(train), 'test_shots': len(test),
        'train_goals': int(y_train.sum()), 'test_goals': int(y_test.sum()),
        'brier': float(brier_score_loss(y_test, probabilities)),
        'log_loss': float(log_loss(y_test, probabilities, labels=[0, 1])),
        'auc': float(roc_auc_score(y_test, probabilities)),
        'xg_sum': float(probabilities.sum()),
        'goals': int(y_test.sum()),
    }
    (RESULTS_DIR / 'm0_metrics.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    with (RESULTS_DIR / 'm0_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['event_id', 'match_id', 'is_goal', 'xg_m0'])
        for row, p in zip(test, probabilities):
            writer.writerow([row['event_id'], row['match_id'], row['is_goal'], f'{p:.8f}'])
    print(f"M0 | Brier: {metrics['brier']:.6f} | Log Loss: {metrics['log_loss']:.6f} | AUC: {metrics['auc']:.6f}")
    print('Saved results/m0_metrics.json and results/m0_predictions.csv')


if __name__ == '__main__':
    main()
