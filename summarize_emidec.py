"""Run python summarize_emidec.py RESULTS_DIR [--compare BASELINE_DIR ...].

Input: patient_results_fold_0.csv through patient_results_fold_4.csv.
Optional --presence CSV: patient_id,GT_MI_present,GT_NR_present (0/1 or True/False).
Raw all_patients.csv preserves Dice fractions. All summaries use percentage
points for Dice and the original mm, mm3 and percentage units otherwise.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


REGIONS = {
    'MYO': ['Dice_MYO', 'HD_MYO_mm', 'VolDiff_MYO_mm3'],
    'MI': ['Dice_MI', 'VolDiff_MI_mm3', 'VolDiffRatio_MI_pct'],
    'NR': ['Dice_NR', 'VolDiff_NR_mm3', 'VolDiffRatio_NR_pct'],
}
METRICS = [column for columns in REGIONS.values() for column in columns]
DICE = [columns[0] for columns in REGIONS.values()]


def load_results(directory):
    parts = []
    for fold in range(5):
        path = directory / f'patient_results_fold_{fold}.csv'
        frame = pd.read_csv(path, dtype={'patient_id': str})
        required = ['model', 'fold', 'patient_id', *METRICS]
        missing = set(required).difference(frame.columns)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        if frame.empty or not frame.fold.eq(fold).all():
            raise ValueError(f'{path}: empty or incorrect fold')
        for column in ('patient_id', 'model'):
            frame[column] = frame[column].fillna('').astype(str).str.strip()
            if frame[column].eq('').any():
                raise ValueError(f'{path}: missing {column}')
        frame[METRICS] = frame[METRICS].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(frame[METRICS]).all().all() or (frame[METRICS] < 0).any().any():
            raise ValueError(f'{path}: missing, negative or non-finite metric')
        if (frame[DICE] > 1).any().any():
            raise ValueError(f'{path}: expected Dice fractions in [0, 1]')
        parts.append(frame)
    patients = pd.concat(parts, ignore_index=True)
    if patients.model.nunique() != 1:
        raise ValueError(f'{directory}: inconsistent model names')
    if patients.patient_id.duplicated().any():
        raise ValueError(f'{directory}: duplicate patient IDs across or within folds')
    return patients.set_index('patient_id')


def scaled_metrics(patients):
    scores = patients[METRICS].copy()
    scores[DICE] = scores[DICE] * 100
    return scores


def describe(scores, region, status='ok'):
    rows = []
    for column in REGIONS[region]:
        values = scores[column]
        name = column + '_pct' if column in DICE else column
        rows.append(dict(region=region, metric=name, status=status,
                         n=len(values) if status == 'ok' else None,
                         mean=values.mean(), sd=values.std(ddof=1),
                         median=values.median(), q1=values.quantile(.25),
                         q3=values.quantile(.75)))
    return rows


def positive_summary(patients, scores, presence):
    flags = patients
    if presence:
        flags = pd.read_csv(presence, dtype={'patient_id': str}).set_index('patient_id')
        if not flags.index.is_unique or set(flags.index) != set(patients.index):
            raise ValueError('Presence CSV must match all patient IDs exactly once')
        flags = flags.loc[patients.index]
    rows = []
    for region in ('MI', 'NR'):
        column = f'GT_{region}_present'
        if column not in flags:
            print(f'{column} missing: positive-only analysis unavailable')
            rows.extend(describe(scores.iloc[:0], region, 'missing_' + column))
            continue
        mask = flags[column].astype(str).str.strip().str.lower().map(
            {'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False})
        if mask.isna().any():
            raise ValueError(f'Invalid or incomplete {column}')
        rows.extend(describe(scores.loc[mask], region))
    return pd.DataFrame(rows)


def paired_tests(patients, scores, directories):
    rows = []
    for directory in directories:
        baseline = load_results(directory)
        if set(baseline.index) != set(patients.index):
            raise ValueError(f'{directory}: different patient IDs')
        baseline = baseline.loc[patients.index]
        if not baseline.fold.eq(patients.fold).all():
            raise ValueError(f'{directory}: different fold assignments')
        differences = scores[DICE] - scaled_metrics(baseline)[DICE]
        for column in DICE:
            delta = differences[column].round(8)
            probability = wilcoxon(delta, alternative='two-sided').pvalue if delta.ne(0).any() else 1.0
            rows.append(dict(model=patients.model.iloc[0], baseline=baseline.model.iloc[0],
                             directory=str(directory), metric=column, n=len(delta),
                             mean_difference_pp=delta.mean(), p_value=probability))
    tests = pd.DataFrame(rows, columns=['model', 'baseline', 'directory', 'metric',
                                       'n', 'mean_difference_pp', 'p_value'])
    ordered = tests.p_value.sort_values()
    tests['p_holm'] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return tests


def summarize(directory, output, presence=None, compare=()):
    patients = load_results(directory)
    scores = scaled_metrics(patients)
    official = pd.DataFrame([row for region in REGIONS for row in describe(scores, region)])
    positive = positive_summary(patients, scores, presence)
    tests = paired_tests(patients, scores, compare)
    folds = scores.rename(columns={column: column + '_pct' for column in DICE})
    grouped = folds.groupby(patients.fold)
    fold_means = grouped.mean()
    fold_means.insert(0, 'n', grouped.size())
    output.mkdir(parents=True, exist_ok=True)
    tables = {'all_patients': patients.reset_index(), 'official_summary': official,
              'fold_summary': fold_means.reset_index(), 'positive_summary': positive,
              'statistical_tests': tests}
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')
    print(f'{patients.model.iloc[0]} | {len(patients)} patients | 5 folds')
    print(official[['metric', 'n', 'mean', 'sd']].to_string(index=False, float_format='%.2f'))
    if len(patients) != 100:
        print('Note: expected 100 patients for the full EMIDEC training cohort.')
    if tests.empty:
        print('No comparison supplied; statistical_tests.csv contains headers only.')
    print(f'Results: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, help='Defaults to RESULTS_DIR/summary')
    parser.add_argument('--presence', type=Path)
    parser.add_argument('--compare', type=Path, nargs='+', default=[])
    args = parser.parse_args()
    summarize(args.directory, args.output or args.directory / 'summary', args.presence, args.compare)
