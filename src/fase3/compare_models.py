"""Compare independent M0/M1 predictions on the same held-out matches."""
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / 'data' / 'processed' / 'modeling'
RESULTS_DIR = BASE_DIR / 'results'


def read_predictions(path, prediction_column):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    lookup = {}
    for row in rows:
        event_id = int(row['event_id'])
        if event_id in lookup:
            raise ValueError(f'Duplicate event ID in {path.name}: {event_id}')
        lookup[event_id] = (
            int(row['match_id']), int(row['is_goal']), float(row[prediction_column])
        )
    return lookup


def main():
    metadata = json.loads((DATA_DIR / 'premier_league_split_metadata.json').read_text(encoding='utf-8'))
    m0 = json.loads((RESULTS_DIR / 'm0_metrics.json').read_text(encoding='utf-8'))
    m1 = json.loads((RESULTS_DIR / 'm1_metrics.json').read_text(encoding='utf-8'))
    p0 = read_predictions(RESULTS_DIR / 'm0_predictions.csv', 'xg_m0')
    p1 = read_predictions(RESULTS_DIR / 'm1_predictions.csv', 'xg_m1')
    if p0.keys() != p1.keys() or len(p0) != metadata['test_shots']:
        raise ValueError('M0 and M1 predictions do not cover the same test observations')
    for event_id in p0:
        if p0[event_id][:2] != p1[event_id][:2]:
            raise ValueError(f'Mismatch in match ID or target: {event_id}')
    for model in (m0, m1):
        if model['train_shots'] != metadata['train_shots'] or model['test_shots'] != metadata['test_shots']:
            raise ValueError('Metrics inconsistent with frozen split')
        if model['train_goals'] != metadata['train_goals'] or model['test_goals'] != metadata['test_goals']:
            raise ValueError('Goal counts inconsistent with frozen split')

    with (RESULTS_DIR / 'xg_baseline_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['event_id', 'match_id', 'is_goal', 'xg_m0', 'xg_m1'])
        for event_id in sorted(p0):
            match_id, goal, pred0 = p0[event_id]
            writer.writerow([event_id, match_id, goal, f'{pred0:.8f}', f'{p1[event_id][2]:.8f}'])

    total_n = metadata['total_shots']
    train_n = metadata['train_shots']
    test_n = metadata['test_shots']
    lines = [
        '===== PREMIER LEAGUE XG BASELINE =====',
        'Dataset: Premier League 2017/18 (non-penalty shots)',
        'Split: ~75/25 by SHOT COUNT, chronological, entire matches kept together',
        f"Train: {train_n} shots / {metadata['train_matches']} matches / {metadata['train_goals']} goals ({train_n/total_n:.2%})",
        f"Test:  {test_n} shots / {metadata['test_matches']} matches / {metadata['test_goals']} goals ({test_n/total_n:.2%})",
        f"Last train kickoff (UTC): {metadata['last_train_kickoff_utc']}",
        f"First test kickoff (UTC): {metadata['first_test_kickoff_utc']}",
        f"All non-penalty shots: {total_n}; goals: {metadata['total_goals']}",
        f"Penalties (separate CSV, no training or testing in M1): {metadata['penalties']}",
        'Excluded: ' + (', '.join(f'{key}={value}' for key, value in metadata['excluded'].items()) or 'none'),
        '', '===== M0 CONSTANT =====',
        f"Brier: {m0['brier']:.6f}",
        f"Log Loss: {m0['log_loss']:.6f}",
        f"ROC AUC: {m0['auc']:.6f}",
        f"Test xG total: {m0['xg_sum']:.3f}; observed goals: {m0['goals']}",
        '', '===== M1 DISTANCE + ANGLE =====',
        f"Brier: {m1['brier']:.6f}",
        f"Log Loss: {m1['log_loss']:.6f}",
        f"ROC AUC: {m1['auc']:.6f}",
        f"Test xG total: {m1['xg_sum']:.3f}; observed goals: {m1['goals']}",
        '', '===== M1 COEFFICIENTS (ORIGINAL UNITS) =====',
        f"Intercept: {m1['coefficients_original_units']['intercept']:.6f}",
        f"Distance (per metre): {m1['coefficients_original_units']['distance_per_metre']:.6f}",
        f"Angle (per degree): {m1['coefficients_original_units']['angle_per_degree']:.6f}",
        '', '===== DIFFERENCE M1 - M0 =====',
        f"Brier: {m1['brier'] - m0['brier']:+.6f}",
        f"Log Loss: {m1['log_loss'] - m0['log_loss']:+.6f}",
        f"ROC AUC: {m1['auc'] - m0['auc']:+.6f}",
    ]
    output = RESULTS_DIR / 'xg_baseline_report.txt'
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nComparison: {output}')


if __name__ == '__main__':
    main()
