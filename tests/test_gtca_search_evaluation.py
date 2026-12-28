"""Check matched cohorts, inclusive RMSE thresholds and loss search inference."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, SUBJECTS
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_search_evaluation import search_references, summarize_search
from tests.test_gtca_ablation_evaluation import _read
from tests.test_gtca_encoding_evaluation import _trials


class SearchEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'run'
        paths = search_references(self.root)
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        for name, shift in [('Full', 1), ('A4', 3)]:
            write_csv(paths[name], _trials(LEGACY_SUBJECTS, (0, shift)))
        extra = [dict(model='Full', **r) for r in _trials(['P05'], (0, 1))]
        extra.extend(dict(model='A6', **r) for r in _trials(['P05'], (0, 3), mixed_only=True))
        write_csv(paths['P05'], extra)
        write_csv(paths['Equal'], _trials(SUBJECTS, (0, 2)))
        self.keys = ['above', 'boundary']
        for name, shift in zip(self.keys, [.850001, .85]):
            rows = _trials(SUBJECTS, (0, .5), mixed_only=True)
            for r in rows:
                if r['test_speed'] == 'fast':
                    error = r['rmse'] - .5 + shift
                    r.update(rmse=error, nrmse=error / 32, r2=1 - (error / 32)**2)
            (self.run/name).mkdir(parents=True)
            write_csv(self.run/name/'subject_metrics.csv', rows)

    def test_no_rounding_or_test_selection_and_four_holm_families(self):
        summary, stats = summarize_search(self.run, self.root, self.keys)
        table = _read(summary)
        self.assertEqual(len(table), 15)
        self.assertEqual([r['variant'] for r in table[::3]], ['Full', 'Equal', 'A4', *self.keys])
        for row in table[9:]:
            self.assertEqual(round(float(row['max_rmse_increase_pct']), 2), 10.)
            self.assertEqual(row['all_speeds_le_10pct'], str(row['variant'] == 'boundary'))
            if row['test_speed'] == 'slow':
                self.assertEqual(row['n_subjects_le_10pct'], '10')
                self.assertAlmostEqual(float(row['rmse_increase_pct']), 50 / 8.5)
                self.assertAlmostEqual(float(row['mean_subject_increase_pct']),
                                       np.mean(50 / np.arange(3, 15)))
        rows = _read(stats)
        self.assertEqual(Counter(r['family'] for r in rows),
                         dict(mixed_rmse=6, mixed_nrmse=6, mixed_r2=6, percent_rmse=6))
        for row in rows:
            self.assertEqual((row['reference'], row['n_pairs'], row['n_positive']), ('Full', '12', '0'))
            self.assertLess(float(row['mean_difference']), 0)
            self.assertEqual(float(row['p_raw']), 1/2048)
            self.assertEqual(float(row['p_holm']), 6/2048)
        with self.assertRaises(FileExistsError):
            summarize_search(self.run, self.root, self.keys)

    def test_reject_ambiguous_keys_or_changed_cohort_before_output(self):
        for keys in [[], ['Full'], ['Equal'], ['A4'], ['x', 'x'], ['../x']]:
            with self.assertRaises(ValueError):
                summarize_search(self.run, self.root, keys)
        path = self.run/'boundary/subject_metrics.csv'
        rows = _read(path)
        for bad in [[r for r in rows if r['subject'] != 'P05'],
                    [*rows, dict(rows[0], condition='slow')],
                    [*rows, rows[0]], [dict(rows[0], sample_count=127), *rows[1:]]]:
            write_csv(path, bad)
            with self.assertRaises(ValueError):
                summarize_search(self.run, self.root, self.keys)
        self.assertFalse(list(self.run.glob('*.csv')))
