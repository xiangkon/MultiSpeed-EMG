"""Check GTCA ablation statistics without loading models or the study archive."""

import csv
from collections import Counter
from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.ultra_speed_decoding.data import SPEEDS
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.extended_evaluation import H1_METRICS
from src.ultra_speed_decoding.gtca_ablation_evaluation import _paired_row, summarize


def _fixture(folder, single_shift, mixed_shift, count=128):
    """Eleven participants have distinct denominators and identical paired shifts."""
    folder.mkdir()
    matrix, means, seeds = [], [], []
    for condition, speed in product((*SPEEDS, 'mixed'), SPEEDS):
        trial = dict(condition=condition, test_speed=speed)
        shift = mixed_shift if condition == 'mixed' else single_shift
        for i in range(1, 12):
            rmse = i + shift
            row = dict(**trial, subject=f'P{i + (1 if i < 4 else 2):02}', sample_count=count,
                       target_rms=16, rmse=rmse, nrmse=rmse / 16, r2=1 - (rmse / 16)**2,
                       error_std=rmse, pearson_r=.5)
            means.append(dict(**row, seed_count=5))
            seeds.extend(dict(**row, seed=seed) for seed in range(5))
        matrix.append({**trial, **{k: np.mean([r[k] for r in means[-11:]]) for k in H1_METRICS}})
    write_csv(folder/'h1_performance_matrices.csv', matrix)
    write_csv(folder/'subject_seed_means.csv', means)
    write_csv(folder/'subject_metrics.csv', seeds)
    return folder


def _read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class GtcaAblationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        full = _fixture(self.run/'Full', 0, 0)
        model = _fixture(self.run/'model', 1, 2)
        loss = _fixture(self.run/'loss', 0, 2)
        self.folders = {'Full': full, 'A2': model, 'A3': model, 'A4': model, 'A6': loss}

    def test_ratios_directions_and_holm_families(self):
        summary, tests = summarize(self.run, self.folders)
        self.assertEqual([summary.name, tests.name], ['summary.csv', 'paired_statistics.csv'])
        rows = _read(summary)
        self.assertEqual(len(rows), 15)
        model = next(r for r in rows if r['variant'] == 'A2')
        self.assertAlmostEqual(float(model['rmse_increase_pct']), 100 / 7)
        records = _read(tests)
        self.assertEqual(len(records), 75)
        self.assertEqual(Counter(r['condition'] for r in records),
                         {'single': 27, 'mixed': 36, 'increase': 12})
        for row in records:
            self.assertFalse(row['condition'] == 'single' and row['variant'] == 'A6')
            self.assertEqual(row['n_positive'], '11')
            self.assertEqual(float(row['p_raw']), 1 / 1024)
            size = 9 if row['condition'] == 'single' else 12
            self.assertEqual(float(row['p_holm']), size / 1024)
            self.assertEqual(row['significant'], 'True')
            if row['condition'] == 'increase' and row['variant'] == 'A2':
                expected = np.mean(100 / np.arange(2, 13))
                self.assertAlmostEqual(float(row['mean_difference']), expected)
            if row['condition'] == 'mixed' and row['metric'] == 'rmse':
                self.assertEqual([float(row[x]) for x in ('ci95_low', 'ci95_high')], [2., 2.])

    def test_ties_zeros_and_reversing_direction(self):
        delta = np.array([1., 1., 2., -1., 0.])
        for sign, rank in ((1, 8.), (-1, 2.)):
            row = _paired_row('A2', 'slow', 'mixed', 'rmse', sign * delta)
            self.assertEqual(row['w_plus'], rank)
            self.assertEqual(row['p_raw'], .5)
            self.assertEqual(row['n_zero'], 1)
        row = _paired_row('A2', 'slow', 'mixed', 'rmse', np.zeros(11))
        self.assertEqual(row['p_raw'], 1.)

    def test_inconsistent_shared_models_or_test_scope_stop_before_writing(self):
        self.folders['A6'] = self.folders['A2']
        with self.assertRaisesRegex(ValueError, 'share Full'):
            summarize(self.run, self.folders)
        self.folders['A2'] = _fixture(self.run/'bad', 1, 2, count=127)
        with self.assertRaisesRegex(ValueError, 'differ from Full'):
            summarize(self.run, self.folders)
        self.assertEqual(list(self.run.glob('*.csv')), [])
