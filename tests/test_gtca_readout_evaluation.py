"""Exercise paired GTCA readout comparisons on synthetic frozen trials."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.gtca_ablation_evaluation import summarize_readouts as summarize
from tests.test_gtca_ablation_evaluation import _fixture, _read


class GtcaReadoutEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        # A4b is better than A4a but worse than Full.
        self.shifts = {'Full': 0, 'A4a': 2, 'A4b': 1, 'A4c': 3}
        self.folders = {name: _fixture(self.run/name, shift, 2*shift)
                        for name, shift in self.shifts.items()}

    def test_pair_specific_reference_and_holm_families(self):
        summary, tests = summarize(self.run, self.folders)
        self.assertEqual([summary.name, tests.name], ['summary.csv', 'paired_statistics.csv'])
        rows = _read(summary)
        self.assertEqual(len(rows), 12)
        for row in rows:
            k = self.shifts[row['variant']]
            self.assertAlmostEqual(float(row['rmse_increase_pct']), 100*k/(6+k))
        pairs = {('Full', 'A4a'), ('Full', 'A4b'), ('Full', 'A4c'),
                 ('A4a', 'A4b'), ('A4b', 'A4c')}
        records = _read(tests)
        self.assertEqual(len(records), 105)
        self.assertEqual(Counter((r['reference'], r['variant']) for r in records),
                         {pair: 21 for pair in pairs})
        families = {f'{c}_{m}' for c in ('single', 'mixed') for m in ('rmse', 'nrmse', 'r2')}
        families.add('increase_rmse_increase_pp')
        self.assertEqual(Counter(r['family'] for r in records), {f: 15 for f in families})
        for row in records:
            a, b = self.shifts[row['reference']], self.shifts[row['variant']]
            self.assertEqual(row['n_positive'], '11' if b > a else '0')
            self.assertEqual(float(row['p_raw']), 1/1024)
            self.assertEqual(float(row['p_holm']), 15/1024)
            self.assertEqual(row['significant'], 'True')
            if row['metric'] == 'rmse':
                delta = (b-a)*(2 if row['condition'] == 'mixed' else 1)
                self.assertEqual(float(row['mean_difference']), delta)
            if row['condition'] == 'increase':
                i = np.arange(1, 12)
                expected = np.mean(100*b/(i+b) - 100*a/(i+a))
                self.assertAlmostEqual(float(row['mean_difference']), expected)

    def test_incomplete_or_unmatched_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'four GTCA readouts'):
            summarize(self.run, {'Full': self.folders['Full']})
        with self.assertRaises(FileNotFoundError):
            summarize(self.run, {**self.folders, 'A4b': self.run/'missing'})
        self.folders['A4c'] = _fixture(self.run/'wrong_scope', 1, 2, count=127)
        with self.assertRaisesRegex(ValueError, 'differ from Full'):
            summarize(self.run, self.folders)
        self.assertEqual(list(self.run.glob('*.csv')), [])
