"""Checks for slow-speed error penalties and the complete paired Baetens cohort."""

import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.baetens_speed_decoding import analysis as ev
from src.baetens_speed_decoding import report


def _rows():
    for seed, person, model, condition, speed in product(
            ev.SEEDS, ev.COHORT, ev.MODELS, ev.CONDITIONS, ev.SPEEDS):
        # Slow and normal are tied in percentage for CNN-LSTM. CNN improves
        # everywhere. GTCA has the largest relative but not absolute loss at slow.
        i = ev.SPEEDS.index(speed)
        x = (10, 40, 80)[i]
        if condition == 'mixed':
            x += {'gtca': (seed, 4, 0), 'cnn_lstm': (1, 4, 0),
                  'cnn': (-1, -8, -16), 'mlp': (3, 2, 1)}[model][i]
        yield dict(subject=person, model=model, condition=condition, seed=seed,
                   speed=speed, rmse=x, nrmse=x/100, r2=1-(x/100)**2, r=.6,
                   error_std=x/2, windows=100+i)


class BaetensAnalysisTests(unittest.TestCase):
    def test_report_separates_ranking_inference_ties_and_decreases(self):
        a = ev.analyze(_rows())
        self.assertEqual(report._peak(a.group[1]), '慢速、常速并列')
        self.assertEqual(report._peak(a.group[2]), '无上升')
        self.assertTrue(report._supported(a.slow[0], 'relative'))
        self.assertFalse(report._supported(a.slow[0], 'absolute'))
        # An increase at slow speed alone cannot establish that it is largest.
        a.slow[0]['relative'][2]['p_holm'] = .05
        self.assertFalse(report._supported(a.slow[0], 'relative'))
        out = report.markdown(a, report.ROOT/'outputs/demo', {'gpu':'cpu', 'splits':'test.csv'},
                              1120, 'test.png')
        self.assertIn('GTCA-Net、MLP 的 RMSE 相对增幅在慢速下最大', out)
        self.assertIn('按个人相对增幅，MLP 的检验结果支持慢速上升最多', out)
        self.assertIn('慢速、常速并列', out)
        self.assertIn('CH8 偏外侧', out)
        self.assertIn('3,360 组测试', out)
        self.assertIn('figures/test.png', out)

    def test_slow_must_increase_and_strictly_exceed_both_other_speeds(self):
        a = ev.analyze(reversed(list(_rows())))
        self.assertEqual(a.n, 14)
        self.assertEqual(a.means.shape, (14, 4, 4, 3, 5))
        self.assertEqual(len(a.tests), 72)
        self.assertEqual([r['group_worst'] for r in a.slow], [True, False, False, True])
        self.assertEqual([r['relative_n'] for r in a.slow], [14, 0, 0, 14])
        self.assertEqual([r['absolute_n'] for r in a.slow], [0, 0, 0, 14])
        self.assertEqual([r['seed_group_n'] for r in a.slow], [3, 0, 0, 5])
        r = a.slow[0]
        self.assertEqual(r['seed_absolute_n'], 0)
        np.testing.assert_allclose(r['seed_group'][:, 0], [0, 10, 20, 30, 40])
        np.testing.assert_allclose(r['seed_absolute'][:, 0], np.arange(5))
        np.testing.assert_allclose([row['mean'] for row in r['group']], [20, 10, 20])
        np.testing.assert_allclose([row['mean'] for row in r['absolute']], [2, -2, 2])
        self.assertEqual(r['relative'][1]['positive'], 14)
        self.assertEqual(r['absolute'][1]['positive'], 0)
        # Exact one-sided paired-mean tests on people, never on the 70 seed runs.
        self.assertEqual(r['relative'][1]['p'], 1/2**14)
        self.assertEqual(r['relative'][1]['p_holm'], 12/2**14)
        self.assertEqual(r['absolute'][0]['p_two_holm'], 24/2**14)
        self.assertEqual(r['threshold']['p_holm'], 4/2**14)
        self.assertEqual(a.slow[1]['threshold']['p_holm'], 1.)
        self.assertTrue(a.within[1, 0])
        self.assertFalse(a.under[:, 1, 0].any())

    def test_ratios_use_seed_means_and_bootstrap_resamples_people_together(self):
        rows = list(_rows())
        for row in rows:
            if row['model'] == 'gtca' and row['subject'] == 'Subject1':
                if row['condition'] == row['speed'] == 'slow':
                    row['rmse'] = 80 + 10*row['seed']
                elif row['condition'] == 'mixed' and row['speed'] == 'slow':
                    row['rmse'] = 90
                elif row['condition'] == 'mixed' and row['speed'] == 'normal':
                    row['rmse'] = 48
                row['nrmse'] = row['rmse']/100
        a = ev.analyze(rows)
        r = a.slow[0]
        single_slow = np.asarray([100] + [10]*13)
        mixed_slow = np.asarray([90] + [12]*13)
        mixed_normal = np.asarray([48] + [44]*13)
        contrast = 100*(mixed_slow/single_slow - mixed_normal/40)
        self.assertAlmostEqual(r['relative'][1]['mean'], contrast.mean())
        self.assertAlmostEqual(r['group'][1]['mean'],
                               100*(mixed_slow.mean()/single_slow.mean() - mixed_normal.mean()/40))
        self.assertLess(r['group'][1]['mean'], 0.)
        self.assertGreater(r['relative'][1]['mean'], 0.)
        draws = np.random.default_rng(20261221).integers(14, size=(10000, 14))
        boot = 100*(mixed_slow[draws].sum(1)/single_slow[draws].sum(1) - mixed_normal[draws].mean(1)/40)
        np.testing.assert_allclose(r['group'][1]['ci'], np.quantile(boot, [.025, .975]))
        np.testing.assert_allclose(r['relative'][1]['ci'],
                                   np.quantile(contrast[draws].mean(1), [.025, .975]))

    def test_reject_partial_unpaired_duplicate_and_nonfinite_data(self):
        rows = list(_rows())
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            ev.analyze(rows[:-1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            ev.analyze(rows + rows[:1])
        for change in (dict(subject='Subject2'), dict(seed=5), dict(rmse=np.nan),
                       dict(nrmse=.57), dict(windows=9), dict(r2=np.inf)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ev.analyze([dict(rows[0], **change), *rows[1:]])

    def test_completed_run_and_metric_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            rows = list(_rows())
            path = run / 'metrics.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            manifest = dict(status='complete', fits=1120, updates=5000, subjects=ev.COHORT,
                            seeds=ev.SEEDS, channels=ev.CHANNELS, models=ev.MODELS,
                            conditions=ev.CONDITIONS, metrics_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (run/'manifest.json').write_text(json.dumps(dict(manifest, status='running')), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'incomplete Baetens run'):
                ev.analyze(run)
            (run/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            a = ev.analyze(run)
            np.testing.assert_array_equal(a.means, ev.analyze(path).means)
            with path.open('a', encoding='utf-8') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'metrics.csv'):
                ev.analyze(run)
