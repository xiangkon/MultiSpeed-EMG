"""Check the A1-inclusive GTCA comparisons on temporary synthetic trials."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_ablation_evaluation import summarize_joint as summarize
from tests.test_gtca_ablation_evaluation import _fixture, _read


class GtcaJointEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.folders = {'Full': _fixture(self.run/'Full', 0, 1),
                        'A6': _fixture(self.run/'A6', 0, 3)}
        for name in ('A1', 'A2', 'A3', 'A4'):
            self.folders[name] = _fixture(self.run/name, 1, 4)

    def test_endpoints_holm_and_units(self):
        summary, tests = summarize(self.run, self.folders)
        self.assertEqual([summary.name, tests.name], ['summary.csv', 'paired_statistics.csv'])
        rows = _read(summary)
        self.assertEqual(len(rows), 18)
        for row in rows:
            single = 6 if row['variant'] in ('Full', 'A6') else 7
            increment = 1 if row['variant'] == 'Full' else 3
            self.assertEqual(float(row['rmse_increment_rad_s']), increment)
            self.assertAlmostEqual(float(row['rmse_increase_pct']), 100 * increment / single)
        records = _read(tests)
        self.assertEqual(len(records), 111)
        sizes = {f'{c}_{m}': n for c, n in [('single', 12), ('mixed', 15)]
                 for m in ('rmse', 'nrmse', 'r2')}
        sizes.update(increase_rmse_increase_pp=15, increment_rmse_increment_rad_s=15)
        self.assertEqual(Counter(r['family'] for r in records), sizes)
        self.assertFalse(any(r['condition'] == 'single' and r['variant'] == 'A6' for r in records))
        for row in records:
            self.assertEqual(row['n_positive'], '11')
            self.assertEqual(float(row['p_raw']), 1/1024)
            self.assertEqual(float(row['p_holm']), sizes[row['family']]/1024)
            self.assertEqual(row['significant'], 'True')
            if row['condition'] == 'increment':
                for key in ('mean_difference', 'ci95_low', 'ci95_high'):
                    self.assertEqual(float(row[key]), 2.)
            if row['condition'] == 'increase' and row['variant'] == 'A1':
                i = np.arange(1, 12)
                self.assertAlmostEqual(float(row['mean_difference']), np.mean(300/(i+1) - 100/i))

    def test_negative_increment_and_zero_mixed_difference(self):
        self.folders['A1'] = _fixture(self.run/'negative', 2, 1)
        summary, tests = summarize(self.run, self.folders)
        for row in _read(summary):
            if row['variant'] == 'A1':
                self.assertEqual(float(row['rmse_increment_rad_s']), -1.)
        for row in _read(tests):
            if row['variant'] != 'A1':
                continue
            if row['condition'] == 'increment':
                self.assertEqual(float(row['mean_difference']), -2.)
                self.assertEqual(row['n_positive'], '0')
            if row['condition'] == 'mixed':
                self.assertEqual(row['n_zero'], '11')
                self.assertEqual(float(row['p_holm']), 1.)

    def test_trial_and_seed_alignment(self):
        with self.assertRaisesRegex(ValueError, 'six GTCA'):
            summarize(self.run, {k: v for k, v in self.folders.items() if k != 'A1'})
        with self.assertRaisesRegex(ValueError, 'differ from Full'):
            summarize(self.run, {**self.folders, 'A1': _fixture(self.run/'wrong', 1, 4, 127)})
        path = self.folders['A6']/'subject_metrics.csv'
        rows = _read(path)
        # Preserve the mean while breaking the shared per-seed predictions.
        rows[0]['rmse'], rows[1]['rmse'] = .5, 1.5
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, 'share Full'):
            summarize(self.run, self.folders)
        rows[0]['sample_count'] = 127
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, 'seed trial'):
            summarize(self.run, self.folders)
        self.assertEqual(list(self.run.glob('*.csv')), [])
