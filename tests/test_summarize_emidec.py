import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from extract_emidec_presence import lesion_fields
from summarize_emidec import (METRICS, attach_lesions, detection_summary, load_results,
                              paired_tests, scaled_metrics, size_summary, summarize)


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

    def test_nested_physical_volumes(self):
        labels = np.array([[[0, 1, 2, 3, 4]]])
        self.assertEqual(lesion_fields(labels, (2, 3, 5), 'GT'),
                         dict(GT_MI_present=1, GT_MI_mm3=60, GT_NR_present=1, GT_NR_mm3=30))
        self.assertEqual(lesion_fields(labels * 0, (2, 3, 5), 'Pred')['Pred_NR_present'], 0)

    def test_detection_and_tied_sizes(self):
        patients = load_results(self.root).drop(columns='GT_MI_present')
        patients['GT_MI_mm3'] = [0, 0, 2, 2, 2, 5]
        patients['Pred_MI_present'] = [1, 0, 1, 0, 0, 1]
        patients = attach_lesions(patients, None)
        detection = detection_summary(patients).set_index('region')
        self.assertEqual(detection.loc['MI', ['TP', 'FP', 'TN', 'FN']].tolist(), [2, 1, 1, 2])
        self.assertEqual(detection.loc['MI', 'sensitivity'], 0.5)
        sizes = size_summary(patients, scaled_metrics(patients))
        self.assertEqual(sizes.loc[sizes.metric == 'Dice_MI_pct', 'n'].tolist(), [3, 0, 1])

    def test_legacy_external_gt(self):
        patients = load_results(self.root)
        flags = patients[['GT_MI_present']].iloc[::-1].copy()
        flags['GT_NR_present'] = False
        flags['GT_MI_mm3'] = flags.GT_MI_present.astype(int) * 5
        path = self.root / 'presence.csv'
        flags.to_csv(path)
        combined = attach_lesions(patients.drop(columns='GT_MI_present'), path)
        self.assertEqual(combined.GT_MI_mm3.tolist(), [5, 5, 0, 0, 0, 0])
        self.assertTrue(detection_summary(combined).TP.isna().all())

    def test_paired_alignment_and_holm(self):
        patients = load_results(self.root).iloc[::-1]
        scores = scaled_metrics(patients)
        scores['Dice_MYO'] += 1
        tests = paired_tests(patients, scores, [self.root]).set_index('metric')
        self.assertEqual(tests.loc['Dice_MI', 'p_holm'], 1)
        self.assertAlmostEqual(tests.loc['Dice_MYO', 'p_holm'], 3 / 32)
