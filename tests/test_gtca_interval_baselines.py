"""Baseline archive reconstruction and Table S3 families for a replacement Full."""

from collections import Counter, defaultdict
from pathlib import Path
import tempfile
import unittest

from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, SUBJECTS
from src.ultra_speed_decoding.data import sha256, write_json
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_encoding_evaluation import KEYS, reference_metrics
from src.ultra_speed_decoding.gtca_interval_baselines import (
    CONVOLUTIONAL, baseline_sources, summarize_baselines,
)
from tests.test_gtca_ablation_evaluation import _read
from tests.test_gtca_encoding_evaluation import _trials


def _rows(people, shift):
    return [dict(row, sample_count=2) for row in _trials(people, shift)]


class IntervalBaselinesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'new'
        self.run.mkdir()
        self.full = {tuple(str(r[k]) for k in KEYS): r for r in _rows(SUBJECTS, (0, 1))}
        self.p05 = reference_metrics(self.root)['P05']
        self.p05.parent.mkdir(parents=True)
        prefix = 'outputs/ULTra-MoCap/speed_decoding/experiments/'
        archived, p05 = {}, []
        for label, path in CONVOLUTIONAL.items():
            folder = self.root/path
            folder.parent.mkdir(parents=True)
            write_csv(folder, _rows(LEGACY_SUBJECTS, (1, 3)))
            archived[prefix+path] = sha256(folder)
            p05.extend(dict(model=label, **r) for r in _rows(['P05'], (1, 3)))
        predictions = defaultdict(list)
        for r in _rows(LEGACY_SUBJECTS, (1, 3)):
            name = f"training_speed/{r['condition']}/mlp/{r['subject']}/test_predictions.csv"
            for t, y in [(0., -32.), (.02, 32.)]:
                predictions[name].append(dict(**{k:r[k] for k in KEYS}, time_seconds=t,
                                              actual_rad_s=y, predicted_rad_s=y+r['rmse']))
        for name, rows in predictions.items():
            path = self.root/name
            path.parent.mkdir(parents=True)
            write_csv(path, rows)
            archived[prefix+name] = sha256(path)
        p05.extend(dict(model='MLP', **r) for r in _rows(['P05'], (1, 3)))
        write_csv(self.p05, p05)
        write_json(self.p05.parent/'manifest.json', dict(status='evaluated', archive_sources=archived,
                                                        files={'p05_metrics.csv': sha256(self.p05)}))

    def test_scopes_sidedness_and_seed_averaging(self):
        self.assertEqual(len(baseline_sources(self.root)), 48)
        table, = summarize_baselines(self.run, self.root, self.full)
        rows = _read(table)
        self.assertEqual(Counter(r['variant'] for r in rows),
                         {'CNN-LSTM': 21, 'CNN': 21, 'MLP': 21})
        self.assertEqual(Counter(r['family'] for r in rows), dict.fromkeys(
            ['single_slow', 'single_normal', 'single_fast', 'mixed_slow',
             'mixed_normal', 'mixed_fast', 'increment_rmse'], 9))
        for r in rows:
            self.assertEqual((r['n_pairs'], r['n_positive']), ('12', '12'))
            self.assertEqual(float(r['p_raw']), 1/4096)
            self.assertEqual(float(r['p_holm']), 9/4096)
            if r['condition'] == 'increment':
                self.assertEqual(float(r['p_raw_two_sided']), 2/4096)
                self.assertEqual(float(r['p_holm_two_sided']), 18/4096)
            else:
                self.assertEqual((r['p_raw_two_sided'], r['p_holm_two_sided']), ('', ''))
            if r['metric'] == 'rmse':
                expected = 2 if r['condition'] == 'mixed' else 1
                for k in ['mean_difference', 'ci95_low', 'ci95_high']:
                    self.assertEqual(float(r[k]), expected)
        with self.assertRaises(FileExistsError):
            summarize_baselines(self.run, self.root, self.full)

    def test_unpaired_targets_and_modified_sources_do_not_write(self):
        self.full['P05', 'mixed', '4', 'fast']['sample_count'] = 1
        with self.assertRaisesRegex(ValueError, 'test scope'):
            summarize_baselines(self.run, self.root, self.full)
        self.p05.write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError, 'Changed baseline archive'):
            summarize_baselines(self.run, self.root, self.full)
        self.assertEqual(list(self.run.iterdir()), [])
