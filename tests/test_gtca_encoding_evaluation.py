"""Validate the two new fits, legacy labels and twelve-person Holm families."""

from collections import Counter
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, SUBJECTS
from src.ultra_speed_decoding.data import SPEEDS
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_encoding_evaluation import reference_metrics, summarize_encoding
from tests.test_gtca_ablation_evaluation import _read


def _trials(people, shift, mixed_only=False):
    rows = []
    conditions = ['mixed'] if mixed_only else [*SPEEDS, 'mixed']
    for person, condition, seed, speed in product(people, conditions, range(5), SPEEDS):
        error = SUBJECTS.index(person) + 1 + seed + shift[condition == 'mixed']
        rows.append(dict(subject=person, condition=condition, seed=seed, test_speed=speed,
                         sample_count=128, target_rms=32, rmse=error, nrmse=error / 32,
                         r2=1 - (error / 32)**2))
    return rows


class EncodingEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root/'new'
        self.paths = reference_metrics(self.root)
        shifts = dict(Full=(0, 1), A1=(1, 4), A2=(2, 6), A3=(3, 8), A4=(0, 3), Mean=(1, 4))
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        for label in ('Full', 'A1', 'A3', 'A4', 'Mean'):
            people = SUBJECTS if label == 'A1' else LEGACY_SUBJECTS
            write_csv(self.paths[label], _trials(people, shifts[label]))
        p05 = []
        for label, archive in [('Full', 'Full'), ('A3', 'A4'), ('A4', 'A6')]:
            p05.extend(dict(model=archive, **r) for r in _trials(['P05'], shifts[label], label == 'A4'))
        write_csv(self.paths['P05'], p05)
        for label, people in [('A2', SUBJECTS), ('Mean', ['P05'])]:
            folder = self.run/label
            folder.mkdir(parents=True)
            rows = [dict(speed_bin='all', **r) for r in _trials(people, shifts[label])]
            rows.extend([{**rows[0], 'speed_bin': 'low'}, {**rows[0], 'test_speed': 'pooled'}])
            write_csv(folder/'subject_metrics.csv', rows)

    def test_participant_endpoints_and_distinct_correction_families(self):
        summary, tests = summarize_encoding(self.run, self.root)
        table = _read(summary)
        self.assertEqual(len(table), 18)
        for r in table:
            if r['variant'] == 'A2':
                self.assertEqual(float(r['single_rmse']), 10.5)
                self.assertEqual(float(r['mixed_rmse']), 14.5)
                self.assertAlmostEqual(float(r['rmse_increase_pct']), 400 / 10.5)
                self.assertAlmostEqual(float(r['mean_subject_increase_pct']), np.mean(400 / np.arange(5, 17)))
        rows = _read(tests)
        self.assertEqual(len(rows), 159)
        self.assertEqual(Counter(r['reference'] for r in rows), {'Full': 111, 'A1': 24, 'Mean': 24})
        self.assertEqual(sum(bool(r['p_holm_main']) for r in rows), 87)
        for r in rows:
            ref, v, single = r['reference'], r['variant'], r['condition'] == 'single'
            self.assertFalse(v == 'A4' and single)
            self.assertEqual((r['n_pairs'], r['n_positive']), ('12', '12'))
            self.assertEqual(float(r['p_raw']), 1/2048)
            if ref == 'Full':
                self.assertEqual(r['p_holm_direct'], '')
                self.assertEqual(float(r['p_holm_expanded']), (12 if single else 15)/2048)
                if v == 'Mean':
                    self.assertEqual(r['p_holm_main'], '')
                else:
                    self.assertEqual(float(r['p_holm_main']), (9 if single else 12)/2048)
            else:
                self.assertEqual((r['p_holm_main'], r['p_holm_expanded']), ('', ''))
                self.assertEqual(float(r['p_holm_direct']), 3/2048)
                if r['condition'] == 'increment':
                    expected = {('A1', 'A2'): 1., ('Mean', 'A3'): 2.}[ref, v]
                    for k in ('mean_difference', 'ci95_low', 'ci95_high'):
                        self.assertEqual(float(r[k]), expected)
        with self.assertRaises(FileExistsError):
            summarize_encoding(self.run, self.root)

    def test_invalid_inputs_stop_before_reporting(self):
        for path, field, value, reason in [
            (self.run/'Mean/subject_metrics.csv', 'subject', 'P01', 'P05'),
            (self.run/'A2/subject_metrics.csv', 'seed', 5, 'seed'),
            (self.paths['A1'], 'sample_count', 129, 'scope'),
            (self.paths['A4'], 'r2', .5, 'share Full'),
        ]:
            with self.subTest(reason=reason):
                rows = _read(path)
                old, rows[0][field] = rows[0][field], value
                write_csv(path, rows)
                with self.assertRaisesRegex(ValueError, reason):
                    summarize_encoding(self.run, self.root)
                rows[0][field] = old
                write_csv(path, rows)
                self.assertEqual(list(self.run.glob('*.csv')), [])
