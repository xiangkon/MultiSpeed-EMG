"""Verify subject-specific complete-trial P95 scaling and source protection."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import INPUT_HEADER, OUTPUT_HEADER, select_inputs
from src.preprocessing.ultra_normalization import normalize_elbow, read_envelope

ROOT = Path(__file__).resolve().parents[1]


class UltraNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.data = Path(self.temporary.name) / 'data'
        self.config = json.loads((ROOT / 'configs/preprocessing/ultra_emg_p95.json').read_text())
        records = []
        self.sources = []
        # P01 trial weights are 100:300; its pooled P95 is 20, not the mean 15.
        for subject, trial, length, level in [('P01', 'Fast', 100, 10.),
                                              ('P01', 'Slow', 300, 20.),
                                              ('P02', 'Fast', 200, 100.)]:
            raw = self.data / subject / 'Elbow Flexion/EMG' / f'{subject}_ElbowFlexion_{trial}.csv'
            raw.parent.mkdir(parents=True, exist_ok=True)
            indices = np.arange(20, 20+length)
            clock = np.column_stack([indices//20, indices%20])
            signal = np.full((length, 3), level) * [1, 2, 3]
            if subject == 'P01' and trial == 'Slow':
                signal[-1] = [100, 200, 300]
                signal[0] = [-1, -2, -3]
            np.savetxt(raw, np.column_stack([clock, signal/1e6]),
                       delimiter=',', header=INPUT_HEADER, comments='')
            source = raw.with_stem(raw.stem + '_envelope')
            np.savetxt(source, np.column_stack([clock, np.arange(length)/2000, signal]),
                       delimiter=',', header=OUTPUT_HEADER, comments='')
            self.sources.append(source)
            records.append({'path': source.relative_to(self.data).as_posix(),
                            'after_sha256': sha256(source), 'raw_sha256': sha256(raw)})
        (self.data / 'emg_envelope_units.json').write_text(json.dumps(
            {'status': 'complete', 'output_unit': 'uV', 'files': records}), encoding='utf-8')

    def test_pooled_subject_scales_and_all_samples_are_scaled_without_clipping(self):
        before = {p: p.read_bytes() for p in self.data.rglob('*.csv')}
        result = normalize_elbow(self.data, self.config)
        self.assertEqual(result['subjects']['P01']['p95_uV'], [20., 40., 60.])
        self.assertEqual(result['subjects']['P02']['p95_uV'], [100., 200., 300.])
        for path, value in before.items():
            self.assertEqual(path.read_bytes(), value)
        slow = self.sources[1]
        output = read_envelope(slow.with_stem(slow.stem + '_p95'))
        np.testing.assert_array_equal(output[:, :3], read_envelope(slow)[:, :3])
        np.testing.assert_allclose(output[0, 3:], [-.05]*3)
        np.testing.assert_allclose(output[-1, 3:], [5.]*3)
        self.assertEqual(len(select_inputs(self.data)), 3)
        with self.assertRaisesRegex(ValueError, 'record already exists'):
            normalize_elbow(self.data, self.config)

    def test_existing_output_refuses_all_writes(self):
        target = self.sources[-1].with_stem(self.sources[-1].stem + '_p95')
        target.write_text('keep', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'output already exists'):
            normalize_elbow(self.data, self.config)
        self.assertEqual(target.read_text(), 'keep')
        self.assertEqual(len(list(self.data.rglob('*_p95.csv'))), 1)

    def test_modified_unit_source_refuses_all_writes(self):
        self.sources[-1].write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed microvolt'):
            normalize_elbow(self.data, self.config)
        self.assertEqual(list(self.data.rglob('*_p95.csv')), [])
        self.assertFalse((self.data / 'emg_envelope_p95.json').exists())

    def test_check_only_from_other_working_directory(self):
        before = {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()}
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/preprocessing/normalize_ultra_emg.py'),
                                 '--data', str(self.data), '--check-only'],
                                cwd=self.temporary.name, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Validated: 2 subjects, 3 trials', result.stdout)
        self.assertEqual(before, {p: p.read_bytes() for p in self.data.rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
