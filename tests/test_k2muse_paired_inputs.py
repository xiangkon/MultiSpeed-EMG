"""Pair only the same participants, targets and training draws across input sets."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.k2muse_speed_decoding import paired_inputs as paired
from tests.test_k2muse_speed_evaluation import PEOPLE, _records


class PairedInputsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.five, self.two = Path(folder.name) / 'five', Path(folder.name) / 'two'
        self.rows = []
        for row in _records(range(5)):
            row['schedule_sha256'] = f'{row["subject"]}_{row["condition"]}_{row["seed"]}'
            row['rmse'] += PEOPLE.index(row['subject'])
            row['nrmse'] = row['rmse'] / 20
            self.rows.append(row)
        self._write(self.two, self.rows)
        self.changed = []
        for row in self.rows:
            rmse = row['rmse'] - (2 if row['condition'] == 'mixed' else 1)
            self.changed.append(dict(row, rmse=rmse, nrmse=rmse / 20))
        self._write(self.five, self.changed[::-1])

    def _write(self, path, rows, *, splits='digest', subjects=None, trials='source'):
        path.mkdir(exist_ok=True)
        muscles = ['RF', 'VL', 'VM', 'BF', 'ST'] if path == self.five else ['RF', 'BF']
        people = subjects or (PEOPLE[::-1] if path == self.five else PEOPLE)
        cfg = dict(channels=muscles, subjects=people, seeds=list(range(5)), updates=5000,
                   splits='cycles.csv', dataset='sample',
                   sha256={'cycles.csv': splits, 'sample/trials.csv': trials})
        (path / 'manifest.json').write_text(json.dumps(cfg), encoding='utf-8')
        with (path / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_direction_and_group_ratio_after_pairing_by_identity(self):
        five, two = paired._aligned(self.five, self.two)
        np.testing.assert_array_equal(five[:, :, -1, :, 0] - two[:, :, -1, :, 0], -2)
        text = paired.compare_inputs(self.five, self.two)
        self.assertIn('GTCA-Net | 慢速 | 22.000 | 20.000 | -2.000 [-2.000, -2.000] | -9.09%', text)
        self.assertIn('GTCA-Net | 慢速 | 1.000 | 0.000 | -1.000 [-1.000, -1.000]', text)
        self.assertEqual(text.count('19/19'), 24)
        self.assertEqual(text.count(f'**{24 / 2**19:.4g}**'), 24)
        self.assertIn('同时改变输入通道数和模型容量', text)

    def test_unchanged_gives_unit_p_and_positive_differences_reverse_direction(self):
        x = np.ones((19, 4, 3))
        draws = np.tile(np.arange(19), (10, 1))
        rows = paired._comparisons(x, x, draws)
        self.assertTrue(all(r['p'] == r['holm'] == 1 and not r['lower'] for r in rows))
        rows = paired._comparisons(2 * x, x, draws, percent=True)
        self.assertTrue(all(r['percent'] == 100 and r['diff'] == 1 for r in rows))
        self.assertTrue(all(tuple(r['percent_ci']) == (100., 100.) for r in rows))

    def test_incomplete_or_unpaired_subjects_fail(self):
        self._write(self.two, self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'complete seeds'):
            paired.compare_inputs(self.five, self.two)
        people = ['P99', *PEOPLE[1:]]
        rows = [dict(r, subject='P99') if r['subject'] == PEOPLE[0] else r for r in self.rows]
        self._write(self.two, rows, subjects=people)
        with self.assertRaisesRegex(ValueError, 'subjects'):
            paired.compare_inputs(self.five, self.two)

    def test_mismatched_splits_targets_or_training_batches_fail(self):
        self._write(self.two, self.rows, trials='different')
        with self.assertRaisesRegex(ValueError, 'source files'):
            paired.compare_inputs(self.five, self.two)
        self._write(self.two, self.rows, splits='other')
        with self.assertRaisesRegex(ValueError, 'splits'):
            paired.compare_inputs(self.five, self.two)
        for field, value, message in [('windows', 111, 'windows'), ('nrmse', None, 'target RMS')]:
            rows = [dict(r, **{field: value or r['rmse'] / 21}) for r in self.rows]
            self._write(self.two, rows)
            with self.assertRaisesRegex(ValueError, message):
                paired.compare_inputs(self.five, self.two)
        # A single different schedule on an off-diagonal test must also fail.
        rows = self.rows.copy()
        rows[1] = dict(rows[1], schedule_sha256='different')
        self._write(self.two, rows)
        with self.assertRaisesRegex(ValueError, 'schedule_sha256'):
            paired.compare_inputs(self.five, self.two)
