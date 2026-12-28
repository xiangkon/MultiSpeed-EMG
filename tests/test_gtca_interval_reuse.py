"""Archive labels, training protocol and paired test scope for interval-mean GTCA."""

from pathlib import Path
import tempfile
import unittest

from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, SUBJECTS
from src.ultra_speed_decoding.data import read_json, sha256, write_json
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.gtca_interval_reuse import CONDITIONS, _sources, load_reuse
from tests.test_gtca_encoding_evaluation import _trials


def _options(ablation='c08_terminal_attention', loss=None):
    return dict(ablation=ablation, variance_floor_uv2=1e-20, trial_loss=loss)


class IntervalReuseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.paths = _sources(self.root)
        self.manifests = {k: run/'manifest.json' for k, (run, _) in self.paths.items()}
        self.metrics = {k: run/name for k, (run, name) in self.paths.items()}
        for path in self.metrics.values():
            path.parent.mkdir(parents=True)

        shifts = dict(Full=(0, 1), A2=(2, 99), A3=(3, 99), A4=(4, 99), A5=(0, 5))
        last = _options('gtca_a4c_last')
        configs = {c: dict(epochs=10) for c in CONDITIONS}
        p05 = []
        for model, shift in [('Full', (0, 99)), ('A4', (4, 99)), ('A6', (0, 5))]:
            p05.extend(dict(model=model, **r) for r in _trials(['P05'], shift, model == 'A6'))
        write_csv(self.metrics['P05'], p05)
        identity = dict(data_sha256='extra', shared='A6 reuses Full singles',
                        configs={k: configs for k in ('Full', 'A4', 'A6')},
                        seeds=list(range(5)), conditions=list(CONDITIONS),
                        wave_options=dict(Full=_options(), A4=last, A6=_options()))
        write_json(self.manifests['P05'], dict(status='evaluated', identity=identity,
                   files={'p05_metrics.csv': sha256(self.metrics['P05'])}))

        loss = dict(name='group_rmse', smoothing_rad_s=0., weights=[11/36, 14/36, 11/36])
        training = dict(Full=dict(interval_mean={p: _options(loss=loss) for p in SUBJECTS}),
                        A2={}, A3=dict(A2=_options('gtca_no_blocks')), A4=dict(A4c=last), A5=dict(mse=_options()))
        for label, shift in shifts.items():
            legacy = label in ('A4', 'A5')
            people = LEGACY_SUBJECTS if legacy else SUBJECTS
            write_csv(self.metrics[label], _trials(people, shift, label == 'Full'))
            identity = dict(dataset_sha256='old' if legacy else 'all', baseline_sha256='baseline')
            if label == 'A2':
                identity['options'] = _options('gtca_no_channel')
            if label == 'Full':
                identity.update(archived_dataset_sha256='old', p05_data_sha256='extra',
                                p05_manifest_sha256=sha256(self.manifests['P05']))
            record = dict(status='evaluated', identity=identity, subjects=people, seeds=list(range(5)),
                          conditions=['mixed'] if label == 'Full' else list(CONDITIONS),
                          training_options=training[label], training_configs=configs,
                          selection='minimum equal-speed validation MSE',
                          evaluation_files={self.paths[label][1]: sha256(self.metrics[label])})
            if label == 'Full':
                record['validation'] = dict(selected='interval_mean')
            if label == 'A5':
                record['shared_single_fits'] = 'mse/fits'
            write_json(self.manifests[label], record)

    def test_only_matching_fits_and_their_sources_are_reused(self):
        rows, hashes = load_reuse(self.root)
        self.assertEqual({k: len(v) for k, v in rows.items()},
                         dict(Full=720, A2=540, A3=540, A4=540, A5=720))
        for label in ('A2', 'A3', 'A4'):
            self.assertFalse(any(k[1] == 'mixed' for k in rows[label]))
        for key, row in rows['Full'].items():
            if key[1] != 'mixed':
                self.assertEqual(row, rows['A5'][key])
        mixed = ('P05', 'mixed', '0', 'slow')
        single = ('P05', 'normal', '0', 'slow')
        self.assertEqual(rows['Full'][mixed]['rmse'], '5')
        self.assertEqual(rows['A5'][mixed]['model'], 'A6')
        self.assertEqual(rows['Full'][single]['model'], 'Full')
        self.assertEqual(rows['A4'][single]['model'], 'A4')
        self.assertEqual(hashes, {p.relative_to(self.root).as_posix(): sha256(p)
                                  for p in (*self.metrics.values(), *self.manifests.values())})

    def test_bad_hash_incomplete_grid_and_different_test_scope(self):
        path, manifest = self.metrics['A2'], self.manifests['A2']
        rows = _trials(SUBJECTS, (2, 99))
        write_csv(path, rows[1:])
        with self.assertRaisesRegex(ValueError, 'modified source'):
            load_reuse(self.root)
        for reason in ('Incomplete', 'Inconsistent test scope'):
            if reason == 'Inconsistent test scope':
                rows[0]['sample_count'] += 1
                write_csv(path, rows)
            record = read_json(manifest)
            record['evaluation_files'][self.paths['A2'][1]] = sha256(path)
            write_json(manifest, record)
            with self.assertRaisesRegex(ValueError, reason):
                load_reuse(self.root)

    def test_wrong_loss_architecture_or_dataset(self):
        for label, fields, value, reason in [
                ('Full', ('training_options', 'interval_mean', 'P05', 'trial_loss', 'smoothing_rad_s'),
                 .15, 'interval_mean'),
                ('A3', ('training_options', 'A2', 'ablation'), 'gtca_no_channel', 'architecture'),
                ('A4', ('identity', 'dataset_sha256'), 'new', 'training protocol'),
                ('A5', ('training_options', 'mse', 'trial_loss'), {'name': 'group_rmse'}, 'MSE'),
                ('P05', ('identity', 'shared'), '', 'P05 source')]:
            with self.subTest(label=label):
                path = self.manifests[label]
                original = read_json(path)
                data = entry = read_json(path)
                for field in fields[:-1]:
                    entry = entry[field]
                entry[fields[-1]] = value
                write_json(path, data)
                with self.assertRaisesRegex(ValueError, reason):
                    load_reuse(self.root)
                write_json(path, original)
