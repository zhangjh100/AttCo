"""Run python summarize_emidec.py RESULTS_DIR [--compare BASELINE_DIR ...].

Input: patient_results_fold_0.csv through patient_results_fold_4.csv.
Optional --presence CSV: patient_id,GT_MI_present,GT_NR_present (0/1 or True/False).
GT_MI_mm3 and GT_NR_mm3 enable positive-only cohort tertiles (ties stay together).
Detection is patient-level, not spatial: any predicted voxel counts as present.
Rates are fractions. An undefined denominator or unavailable result stays blank.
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


def attach_lesions(patients, presence):
    result = patients.copy()
    if presence:
        flags = pd.read_csv(presence, dtype={'patient_id': str}).set_index('patient_id')
        if not flags.index.is_unique or set(flags.index) != set(patients.index):
            raise ValueError('Presence CSV must match all patient IDs exactly once')
        if not {'GT_MI_present', 'GT_NR_present'}.issubset(flags.columns):
            raise ValueError('Presence CSV requires GT_MI_present and GT_NR_present')
        for region in ('MI', 'NR'):
            for suffix in ('present', 'mm3'):
                column = f'GT_{region}_{suffix}'
                if column not in flags:
                    continue
                incoming = flags.loc[patients.index, column]
                if column in result:
                    old = result[column].dropna()
                    if not np.allclose(old.astype(float), incoming.loc[old.index].astype(float)):
                        raise ValueError(f'Conflicting {column} in presence CSV')
                result[column] = incoming
    for source in ('GT', 'Pred'):
        for region in ('MI', 'NR'):
            flag = f'{source}_{region}_present'
            volume = f'{source}_{region}_mm3'
            if flag in result:
                values = result[flag].astype(str).str.strip().str.lower().map(
                    {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
                if values.isna().any():
                    raise ValueError(f'Invalid or incomplete {flag}')
                result[flag] = values
            if volume in result:
                values = pd.to_numeric(result[volume])
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError(f'Invalid or incomplete {volume}')
                result[volume] = values
                present = values.gt(0).astype(int)
                if flag in result and not result[flag].eq(present).all():
                    raise ValueError(f'{flag} conflicts with {volume}')
                result[flag] = present
        for suffix in ('present', 'mm3'):
            infarct, core = [f'{source}_{region}_{suffix}' for region in ('MI', 'NR')]
            if core in result and infarct in result and (result[core] > result[infarct]).any():
                raise ValueError(f'{core} cannot exceed {infarct}')
    return result


def positive_summary(patients, scores, presence=None):
    flags = attach_lesions(patients, presence) if presence else patients
    rows = []
    for region in ('MI', 'NR'):
        column = f'GT_{region}_present'
        if column not in flags:
            print(f'{column} missing: positive-only analysis unavailable')
            rows.extend(describe(scores.iloc[:0], region, 'missing_' + column))
            continue
        mask = flags[column].eq(1)
        rows.extend(describe(scores.loc[mask], region))
    return pd.DataFrame(rows)


def detection_summary(patients):
    rows = []
    for region in ('MI', 'NR'):
        columns = [f'{source}_{region}_present' for source in ('GT', 'Pred')]
        missing = [name for name in columns if name not in patients]
        if missing:
            rows.append(dict(region=region, status='missing_' + '_and_'.join(missing)))
            continue
        actual, predicted = [patients[name].eq(1) for name in columns]
        tp = int((actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        tn = int((~actual & ~predicted).sum())
        fp = int((~actual & predicted).sum())
        rows.append(dict(region=region, status='ok', n=len(patients), TP=tp, FP=fp, TN=tn, FN=fn,
                         sensitivity=tp / (tp + fn) if tp + fn else None,
                         specificity=tn / (tn + fp) if tn + fp else None,
                         precision=tp / (tp + fp) if tp + fp else None,
                         miss_rate=fn / (tp + fn) if tp + fn else None,
                         false_positive_rate=fp / (fp + tn) if fp + tn else None))
    return pd.DataFrame(rows, columns=['region', 'status', 'n', 'TP', 'FP', 'TN', 'FN',
                                       'sensitivity', 'specificity', 'precision', 'miss_rate',
                                       'false_positive_rate'])


def size_summary(patients, scores):
    rows = []
    for region in ('MI', 'NR'):
        column = f'GT_{region}_mm3'
        volume = patients[column] if column in patients else pd.Series(index=patients.index, dtype=float)
        positive = volume[volume > 0]
        lower, upper = positive.quantile([1 / 3, 2 / 3])
        groups = {'small': positive <= lower,
                  'medium': (positive > lower) & (positive <= upper),
                  'large': positive > upper}
        for group, mask in groups.items():
            subset = scores.loc[positive.index[mask]]
            status = 'ok' if column in patients else 'missing_' + column
            for row in describe(subset, region, status):
                row.update(size=group, p33_mm3=lower, p67_mm3=upper)
                if status == 'ok' and subset.empty:
                    row['status'] = 'empty_group'
                rows.append(row)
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
    patients = attach_lesions(load_results(directory), presence)
    scores = scaled_metrics(patients)
    official = pd.DataFrame([row for region in REGIONS for row in describe(scores, region)])
    positive = positive_summary(patients, scores)
    tests = paired_tests(patients, scores, compare)
    folds = scores.rename(columns={column: column + '_pct' for column in DICE})
    grouped = folds.groupby(patients.fold)
    fold_means = grouped.mean()
    fold_means.insert(0, 'n', grouped.size())
    output.mkdir(parents=True, exist_ok=True)
    tables = {'all_patients': patients.reset_index(), 'official_summary': official,
              'fold_summary': fold_means.reset_index(), 'positive_summary': positive,
              'detection_summary': detection_summary(patients),
              'size_summary': size_summary(patients, scores),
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
