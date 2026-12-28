"""Regression tests for loss-only comparisons sharing all single-speed fits."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, SUBJECTS
from src.ultra_speed_decoding.data import ROOT, read_json
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_encoding_evaluation import reference_metrics
from src.ultra_speed_decoding.gtca_equal_evaluation import summarize_equal
from src.ultra_speed_decoding.gtca_losses import prepare_gtca_loss
from tests.test_gtca_ablation_evaluation import _read
from tests.test_gtca_encoding_evaluation import _trials


class EqualObjectiveTests(unittest.TestCase):
    def test_equal_weight_per_group_with_uneven_batch_counts(self):
        folder = ROOT/'configs/ultra_speed_decoding'
        original = read_json(folder/'gtca_loss_comparison.json')['losses']['group_rmse']
        weights = read_json(folder/'gtca_equal_weights.json')['weights']
        self.assertEqual(weights, [1/3]*3)
        speeds = ['slow', 'normal', 'fast']
        scale = 100*np.pi/180
        target = torch.zeros(6, dtype=torch.float64)
        train = {s: {'y': target[:2]} for s in speeds}
        loss, _ = prepare_gtca_loss(dict(original, weights=weights), target, train, None, speeds, scale)
        residuals = torch.tensor([.2, -.7, 1., 1.1, 2., -3.], dtype=torch.float64, requires_grad=True)
        for extra in range(3):
            draws = torch.cat([torch.arange(6).repeat(10), torch.tensor([0, 2, 4, extra*2])])
            actual = loss(residuals[draws]/scale, draws)
            expected = torch.stack([
                ((residuals[draws[draws//2 == i]].square().mean()+.15**2).sqrt()-.15)/scale
                for i in range(3)]).mean()
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(torch.autograd.grad(actual, residuals),
                                       torch.autograd.grad(expected, residuals))


class EqualLossTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'run'
        self.paths = reference_metrics(self.root)
        for label, mixed_shift in [('Full', 1), ('A4', 3)]:
            path = self.paths[label]
            path.parent.mkdir(parents=True)
            write_csv(path, _trials(LEGACY_SUBJECTS, (0, mixed_shift)))
        self.paths['P05'].parent.mkdir(parents=True)
        p05 = [dict(model='Full', **r) for r in _trials(['P05'], (0, 1))]
        p05.extend(dict(model='A6', **r) for r in _trials(['P05'], (0, 3), mixed_only=True))
        write_csv(self.paths['P05'], p05)
        self.equal = self.run/'Equal/subject_metrics.csv'
        self.equal.parent.mkdir(parents=True)
        self.rows = [dict(speed_bin='all', **r) for r in _trials(SUBJECTS, (0, 2))]
        self.rows.extend([{**self.rows[0], 'speed_bin': 'low'}, {**self.rows[0], 'test_speed': 'pooled'}])
        write_csv(self.equal, self.rows)

    def test_shared_singles_and_five_holm_families(self):
        self.rows[0]['r2'] -= 1e-7
        write_csv(self.equal, self.rows)
        log = StringIO()
        with redirect_stdout(log):
            summary, tests = summarize_equal(self.run, self.root)
        self.assertIn('Using archived Full', log.getvalue())
        table = _read(summary)
        self.assertEqual(len(table), 9)
        self.assertEqual(len({r['single_r2'] for r in table}), 1)
        for row in table:
            increment = {'Full': 1, 'Equal': 2, 'A4': 3}[row['variant']]
            self.assertEqual(float(row['rmse_increment_rad_s']), increment)
            self.assertAlmostEqual(float(row['rmse_increase_pct']), 100 * increment / 8.5)
            expected = np.mean(100 * increment / np.arange(3, 15))
            self.assertAlmostEqual(float(row['mean_subject_increase_pct']), expected)
        rows = _read(tests)
        self.assertEqual(Counter(r['family'] for r in rows),
                         dict(mixed_rmse=9, mixed_nrmse=9, mixed_r2=9, increment_rmse=9, percent_rmse=9))
        effects = {('Full', 'Equal'): 1, ('Equal', 'A4'): 1, ('Full', 'A4'): 2}
        self.assertEqual(Counter((r['reference'], r['variant']) for r in rows), dict.fromkeys(effects, 15))
        for row in rows:
            self.assertEqual((row['n_pairs'], row['n_positive']), ('12', '12'))
            self.assertEqual(float(row['p_raw']), 1/2048)
            self.assertEqual(float(row['p_holm']), 9/2048)
            self.assertEqual(row['significant'], 'True')
            if row['family'] in ('mixed_rmse', 'increment_rmse'):
                for key in ('mean_difference', 'ci95_low', 'ci95_high'):
                    self.assertEqual(float(row[key]), effects[row['reference'], row['variant']])
        with self.assertRaises(FileExistsError):
            summarize_equal(self.run, self.root)

    def test_reject_unpaired_inputs_and_inconsistent_replay(self):
        for field, value, error in [('subject', 'P01', 'subject'), ('seed', 5, 'seed'),
                                    ('sample_count', 127, 'scope'), ('r2', .5, 'share Full')]:
            with self.subTest(field=field):
                modified = [{**self.rows[0], field: value}, *self.rows[1:]]
                write_csv(self.equal, modified)
                with self.assertRaisesRegex(ValueError, error):
                    summarize_equal(self.run, self.root)
        write_csv(self.equal, self.rows)
        p05 = _read(self.paths['P05'])
        write_csv(self.paths['P05'], p05[:-1])
        with self.assertRaisesRegex(ValueError, 'P05'):
            summarize_equal(self.run, self.root)
        self.assertEqual(list(self.run.glob('*.csv')), [])
