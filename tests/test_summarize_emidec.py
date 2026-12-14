import tempfile
import unittest
from pathlib import Path

import pandas as pd

from summarize_emidec import METRICS, load_results, paired_tests, scaled_metrics, summarize


class EmidecSummaryTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        for fold in range(5):
            rows = []
            for number in range(2 if fold == 0 else 1):
                row = dict.fromkeys(METRICS, 0.5)
                row.update(model='demo', patient_id=f'{fold}-{number}', fold=fold,
                           Dice_MI=0 if fold == 0 else 1, GT_MI_present=fold == 0)
                rows.append(row)
            pd.DataFrame(rows).to_csv(self.root / f'patient_results_fold_{fold}.csv', index=False)

    def test_patient_weighting_and_positive_misses(self):
        output = self.root / 'summary'
        summarize(self.root, output)
        official = pd.read_csv(output / 'official_summary.csv').set_index('metric')
        self.assertAlmostEqual(official.loc['Dice_MI_pct', 'mean'], 400 / 6)
        self.assertAlmostEqual(official.loc['VolDiffRatio_MI_pct', 'mean'], 0.5)
        positive = pd.read_csv(output / 'positive_summary.csv').set_index('metric')
        self.assertEqual(positive.loc['Dice_MI_pct', 'n'], 2)
        self.assertEqual(positive.loc['Dice_MI_pct', 'mean'], 0)
        self.assertTrue(pd.isna(positive.loc['Dice_NR_pct', 'mean']))

    def test_duplicate_rejected(self):
        path = self.root / 'patient_results_fold_4.csv'
        pd.read_csv(path).assign(patient_id='0-0').to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            load_results(self.root)

    def test_paired_alignment_and_holm(self):
        patients = load_results(self.root).iloc[::-1]
        scores = scaled_metrics(patients)
        scores['Dice_MYO'] += 1
        tests = paired_tests(patients, scores, [self.root]).set_index('metric')
        self.assertEqual(tests.loc['Dice_MI', 'p_holm'], 1)
        self.assertAlmostEqual(tests.loc['Dice_MYO', 'p_holm'], 3 / 32)
