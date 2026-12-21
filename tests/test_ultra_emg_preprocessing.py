"""Verify ULTra frame timing, preserved scale, and safe manual-run behavior."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from preprocessing.emg import envelope
from preprocessing.ultra_emg import (INPUT_HEADER, output_paths, process_trial,
                                     read_emg, select_inputs, validate_config)

SCRIPT = ROOT / 'scripts/preprocessing/preprocess_ultra_emg.py'


class UltraEmgTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/preprocessing/ultra_emg.json').read_text())
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / 'input'
        self.source = self.data / 'P01/Arm Swing/EMG/P01_ArmSwing_Normal.csv'
        self.source.parent.mkdir(parents=True)
        # Begin partway through a frame to check preservation of source offsets.
        indices = np.arange(2007, 8007)
        self.clock = np.column_stack([indices // 20, indices % 20])
        t = np.arange(len(indices)) / 2000
        carrier = (1 + .3 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * 100 * t)
        self.signal = carrier[:, None] * np.array([1e-5, 2e-5, 4e-5])
        self.values = np.column_stack([self.clock, self.signal])
        self.save_source()

    def save_source(self, values=None):
        np.savetxt(self.source, self.values if values is None else values,
                   delimiter=',', header=INPUT_HEADER, comments='', fmt='%.15g')

    def run_cli(self, *arguments):
        return subprocess.run([sys.executable, str(SCRIPT), '--data', str(self.data),
                               '--output', str(self.root / 'output'), *arguments],
                              cwd=self.root, capture_output=True, text=True)

    def test_frame_timing_and_unnormalized_envelope_roundtrip(self):
        validate_config(self.config)
        before = self.source.read_bytes()
        clock, times, raw = read_emg(self.source, self.config)
        np.testing.assert_array_equal(clock, self.clock)
        np.testing.assert_allclose(times, np.arange(len(times)) / 2000, atol=0, rtol=0)
        target = self.root / 'output/result.csv'
        rows, duration = process_trial(self.source, target, self.config)
        saved = np.loadtxt(target, delimiter=',', skiprows=1)
        np.testing.assert_allclose(saved[:, 3:], envelope(raw, self.config) * 1e6,
                                   rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(saved[:, 5], 4 * saved[:, 3], rtol=1e-10, atol=1e-15)
        self.assertEqual(rows, len(raw))
        self.assertEqual(duration, times[-1])
        self.assertEqual(before, self.source.read_bytes())
        original_output = target.read_bytes()
        with self.assertRaises(FileExistsError):
            process_trial(self.source, target, self.config)
        self.assertEqual(original_output, target.read_bytes())

    def test_inconsistent_unit_conversion_config_is_rejected(self):
        for key, value in [('input_unit', 'mV'), ('output_unit', 'V'),
                           ('amplitude_scale', 1000.0)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_config({**self.config, key: value})

    def test_missing_duplicate_reversed_and_invalid_samples_are_rejected(self):
        cases = [np.delete(self.values, 37, axis=0),
                 np.insert(self.values, 37, self.values[36], axis=0),
                 self.values[::-1].copy()]
        for column, value in [(0, 0), (0, 1.2), (1, 20), (1, -1), (2, np.nan)]:
            malformed = self.values.copy()
            malformed[5, column] = value
            cases.append(malformed)
        for values in cases:
            with self.subTest(first_row=values[0].tolist()):
                self.save_source(values)
                with self.assertRaises(ValueError):
                    read_emg(self.source, self.config)

    def test_check_only_from_other_directory_writes_nothing(self):
        result = self.run_cli('--check-only', '--subjects', 'P01',
                              '--exercises', 'Arm Swing', '--trials', 'P01_ArmSwing_Normal')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Validated 1 trials', result.stdout)
        self.assertFalse((self.root / 'output').exists())

    def test_output_conflict_is_preflighted_before_any_trial_is_written(self):
        second = self.source.with_name('P01_ArmSwing_Slow.csv')
        second.write_bytes(self.source.read_bytes())
        target = output_paths(self.data, self.root / 'output', [second])[0]
        target.parent.mkdir(parents=True)
        target.write_text('keep earlier output', encoding='utf-8')
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already exist', result.stderr)
        self.assertFalse(output_paths(self.data, self.root / 'output', [self.source])[0].exists())
        self.assertEqual(target.read_text(), 'keep earlier output')

    def test_manual_cli_processes_expected_file_from_other_directory(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        target = output_paths(self.data, self.root / 'output', [self.source])[0]
        self.assertTrue(target.is_file())
        self.assertEqual(len(np.loadtxt(target, delimiter=',', skiprows=1)), len(self.signal))

    def test_selection_and_overlapping_roots_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown subjects'):
            select_inputs(self.data, subjects=['P99'])
        for output in (self.data / 'derived', self.root):
            with self.assertRaisesRegex(ValueError, 'must not contain'):
                output_paths(self.data, output, [self.source])

    def test_default_output_beside_raw_is_excluded_from_inputs(self):
        before = self.source.read_bytes()
        result = subprocess.run([sys.executable, str(SCRIPT), '--data', str(self.data)],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        target = self.source.with_name('P01_ArmSwing_Normal_envelope.csv')
        self.assertTrue(target.is_file())
        self.assertEqual(select_inputs(self.data), [self.source])
        self.assertEqual(self.source.read_bytes(), before)
        again = subprocess.run([sys.executable, str(SCRIPT), '--data', str(self.data)],
                               cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn('already exist', again.stderr)
        self.assertEqual(self.source.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
