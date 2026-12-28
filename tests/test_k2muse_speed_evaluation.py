"""Check K2MUSE cohort locking, aggregation and directional inference."""

import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import rankdata

from src.k2muse_speed_decoding import evaluation as ev


PEOPLE = 'P02 P04 P05 P06 P07 P09 P10 P11 P12 P16 P17 P18 P19 P22 P24 P27 P28 P29 P30'.split()


def _records(seeds):
    for seed, subject, model, condition, speed in product(seeds, PEOPLE, ev.MODELS, ev.CONDITIONS, ev.SPEEDS):
        # All baselines have higher errors and higher increments across all 19 pairs.
        m = ev.MODELS.index(model)
        x = 10 + seed + m + (1 + m if condition == 'mixed' else 0)
        yield dict(subject=subject, model=model, condition=condition, seed=seed, speed=speed, rmse=x,
                   nrmse=x / 20, r2=1 - (x / 20) ** 2, r=.7, error_std=x - 1, windows=100)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name)
        self.path = self.run / 'report.md'
        manifest = dict(subjects=PEOPLE, seeds=list(range(5)), updates=5000)
        (self.run / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    def _write(self, rows):
        with (self.run / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_incomplete_seeds_cannot_be_combined(self):
        rows = list(_records([0, 1]))
        self._write(rows[1:-1])
        _, seeds, count, budget, means = ev._read(self.run)
        self.assertEqual((seeds, count, budget, means), ([], 606, 1520, None))
        ev.write_report(self.run, self.path, '## 方法')
        text = self.path.read_text(encoding='utf-8')
        self.assertIn('暂不汇总性能', text)
        self.assertNotIn('Holm', text)

    def test_interim_seed_lock_and_protected_output(self):
        self._write(list(_records([0, 1, 3]))[1:])
        people, seeds, count, budget, means = ev._read(self.run)
        self.assertEqual((people, seeds, count, budget), (PEOPLE, [1, 3], 911, 1520))
        self.assertEqual(means.shape, (19, 4, 4, 3, 5))
        np.testing.assert_allclose(means[:, 0, 0, 0, 0], 12.)
        self.assertEqual(ev.write_report(self.run, self.path, '## 方法'), self.path)
        text = self.path.read_text(encoding='utf-8')
        self.assertIn('911/1,520', text)
        self.assertIn('（1, 3），共 608 次拟合', text)
        self.assertIn('阶段统计', text)
        self.assertIn('排除 P11', text)
        self.assertIn('18 人', text)
        self.assertLess(text.index('三速混训表现'), text.index('## 方法'))
        with self.assertRaises(FileExistsError):
            ev.write_report(self.run, self.path, '')

    def test_full_budget_and_unrounded_rates(self):
        self._write(list(_records(range(5))))
        ev.write_report(self.run, self.path, '')
        text = self.path.read_text(encoding='utf-8')
        self.assertIn('1,520/1,520', text)
        self.assertIn('第一阶段结果汇总', text)
        self.assertIn('+8.33% / +8.33% / +8.33%', text)
        self.assertIn('27 项通过', text)
        self.assertNotIn('阶段统计', text)

    def test_aggregation_and_strict_10_percent_threshold(self):
        self._write(list(_records([0])))
        *_, means = ev._read(self.run)
        means[0, 0, -1, 0, 0] = 5
        means[1, 0, 0, 0, 0] = 20
        means[1, 0, -1, 0, 0] = 21
        a = ev.Analysis(means)
        self.assertEqual(a.under[:, 0, 0].sum(), 2)
        self.assertEqual(a.under[:, 0, 1].sum(), 0)
        self.assertTrue(a.within[0, 1])
        self.assertAlmostEqual(a.group[0, 0], (213 / 200 - 1) * 100)
        self.assertAlmostEqual(a.individual[:, 0, 0].mean(), (-50 + 5 + 17 * 10) / 19)
        self.assertAlmostEqual(a.increment[:, 0, 0].mean(), 13 / 19)
        self.assertEqual(len(a.tests), 72)
        for key in [('mixed', 2, 'r2', 2), ('single', 1, 'rmse', 3),
                    ('increment', 1, 'rmse', 1), ('percent', 2, 'rmse', 2)]:
            self.assertEqual(a.tests[key]['positive'], 19)
            self.assertEqual(a.tests[key]['p_holm'], 9 / 2**19)
            self.assertEqual(a.tests[key]['p_two_holm'], 18 / 2**19)
        self.assertEqual(tuple(a.tests['increment', 1, 'rmse', 1]['ci']), (1., 1.))

    def test_exact_tails_match_enumeration_including_ties_and_zeros(self):
        x = np.array([.3, -.3, 1.2, 0., 3., -1.2])
        nonzero = x[x != 0]
        ranks = np.sign(nonzero) * rankdata(abs(nonzero))
        for test, values in [(ev._sign_flip, x), (ev._signed_rank, ranks)]:
            signs = np.asarray(list(product([-1, 1], repeat=len(values))))
            dist = signs @ values
            upper = np.mean(dist >= values.sum() - 1e-10)
            two = np.mean(np.abs(dist) >= abs(values.sum()) - 1e-10)
            self.assertEqual(test(x), (upper, two))
            self.assertEqual(test(np.zeros(19)), (1., 1.))

    def test_reject_duplicate_unknown_and_nonfinite_metrics(self):
        rows = list(_records([0]))
        for bad in [rows + rows[:1], [dict(rows[0], subject='P01')], [dict(rows[0], r2='nan'), *rows[1:]]]:
            self._write(bad)
            with self.assertRaises(ValueError):
                ev.write_report(self.run, self.path, '')
            self.assertFalse(self.path.exists())

    def test_reject_different_test_samples_or_target_scale(self):
        rows = list(_records([0]))
        for changed in [dict(rows[0], windows=99), dict(rows[0], nrmse=.7)]:
            self._write([changed, *rows[1:]])
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                ev._read(self.run)
