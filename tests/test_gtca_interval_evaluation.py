"""Five ablations share a twelve-person test grid and one loss-only single baseline."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.cohort import SUBJECTS
from src.ultra_speed_decoding.gtca_ablation_evaluation import BOOTSTRAP, INCREMENT, bootstrap_interval
from src.ultra_speed_decoding.gtca_interval_evaluation import summarize_interval
from tests.test_gtca_ablation_evaluation import _read
from tests.test_gtca_encoding_evaluation import _trials


class IntervalEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shifts = dict(Full=(0, 1), A1=(1, 4), A2=(2, 6), A3=(3, 8), A4=(4, 10), A5=(0, 3))
        self.rows = {label: {
            (r['subject'], r['condition'], str(r['seed']), r['test_speed']): r
            for r in _trials(SUBJECTS, shift)} for label, shift in shifts.items()}

    def test_subject_pairing_intervals_and_all_holm_families(self):
        summary, tests = summarize_interval(self.root, self.rows)
        table = _read(summary)
        self.assertEqual(len(table), 18)
        subject = np.arange(3., 15.)
        draws = np.random.default_rng(BOOTSTRAP['seed']).choice(subject, (10000, 12))
        for row in table:
            if row['variant'] != 'Full':
                continue
            self.assertEqual(float(row['single_rmse']), 8.5)
            self.assertEqual(float(row[INCREMENT]), 1)
            self.assertAlmostEqual(float(row['rmse_increase_pct']), 100 / 8.5)
            self.assertAlmostEqual(float(row['mean_subject_increase_pct']), np.mean(100 / subject))
            for name, expected in [
                ('rmse_increase_pct', np.quantile(100 / draws.mean(axis=1), [.025, .975])),
                ('mean_subject_increase_pct', bootstrap_interval(100 / subject, BOOTSTRAP)),
                ('single_rmse', bootstrap_interval(subject, BOOTSTRAP)), (INCREMENT, (1, 1))]:
                ci = [float(row[f'{name}_ci95_{side}']) for side in ('low', 'high')]
                np.testing.assert_allclose(ci, expected, rtol=1e-12)
        stats = _read(tests)
        counts = Counter(row['family'] for row in stats)
        self.assertEqual(len(stats), 111)
        self.assertEqual(counts, dict(single_rmse=12, single_nrmse=12, single_r2=12,
                                      mixed_rmse=15, mixed_nrmse=15, mixed_r2=15,
                                      increment_rmse=15, percent_rmse=15))
        for row in stats:
            self.assertEqual((row['reference'], row['n_pairs'], row['n_positive']), ('Full', '12', '12'))
            self.assertEqual(float(row['p_raw']), 1/2048)
            self.assertEqual(float(row['p_holm']), counts[row['family']]/2048)
            self.assertEqual(row['significant'], 'True')
            if row['variant'] == 'A5':
                self.assertNotEqual(row['condition'], 'single')
                if row['family'] in ('mixed_rmse', 'increment_rmse'):
                    for field in ['mean_difference', 'ci95_low', 'ci95_high']:
                        self.assertEqual(float(row[field]), 2.)
        with self.assertRaises(FileExistsError):
            summarize_interval(self.root, self.rows)

    def test_reject_incomplete_cohort_and_unshared_single_fits(self):
        key = ('P05', 'slow', '0', 'slow')
        with self.assertRaisesRegex(ValueError, 'controls'):
            summarize_interval(self.root, {k: v for k, v in self.rows.items() if k != 'A4'})
        for label, change, reason in [('A1', None, 'Incomplete'), ('A3', {'sample_count': 64}, 'scope'),
                                      ('A5', {'r2': .25}, 'share Full')]:
            with self.subTest(label=label):
                old = self.rows[label].pop(key)
                if change:
                    self.rows[label][key] = dict(old, **change)
                with self.assertRaisesRegex(ValueError, reason):
                    summarize_interval(self.root, self.rows)
                self.rows[label][key] = old
                self.assertFalse(list(self.root.glob('*.csv')))
