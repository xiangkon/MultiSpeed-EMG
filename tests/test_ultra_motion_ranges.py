"""Movement range extraction preserves pauses, recording edges and frame clocks."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.preprocessing.ultra_motion_ranges import detect_interval, range_record

ROOT = Path(__file__).resolve().parents[1]


class UltraMotionRangeTests(unittest.TestCase):
    def test_leading_trailing_rest_removed_but_internal_pause_retained(self):
        time = np.arange(2201)/100
        angle = np.zeros_like(time)
        for start, end in [(5., 9.), (13., 17.)]:
            mask = (time >= start) & (time <= end)
            angle[mask] = 60*(1-np.cos(2*np.pi*(time[mask]-start)/(end-start)))
        result = detect_interval(time, angle)
        self.assertGreater(time[result['start']], 4.)
        self.assertLess(time[result['start']], 5.)
        self.assertGreater(time[result['end']], 17.)
        self.assertLess(time[result['end']], 18.)
        self.assertLess(time[result['start']], 11.)
        self.assertGreater(time[result['end']], 11.)

    def test_no_motion_or_isolated_short_twitch_does_not_define_range(self):
        time = np.arange(1001)/100
        for angle in (np.ones_like(time)*90, np.where((time > 5) & (time < 5.05), 1., 0.)):
            with self.assertRaisesRegex(ValueError, 'No sustained'):
                detect_interval(time, angle)

    def test_already_moving_record_preserves_both_recording_edges(self):
        time = np.arange(1001)/100
        result = detect_interval(time, 70+50*np.sin(2*np.pi*time))
        self.assertEqual((result['start'], result['end']), (0, len(time)-1))
        self.assertIn('retained_from_recording_start', result['review_flags'])
        self.assertIn('retained_through_recording_end', result['review_flags'])

    def test_source_frames_and_inclusive_emg_rows_include_end_subframes(self):
        time = 1+np.arange(100)/100
        indices = np.arange(2020, 4020)
        clock = np.column_stack([indices//20, indices%20])
        trial = {'available': np.arange(100), 'time': time, 'frames': np.arange(101, 201),
                 'emg_time': 1+np.arange(2000)/2000, 'clock': clock}
        detection = {'start': 10, 'end': 20, 'motion_start': 12, 'motion_end': 18,
                     'speed_threshold_deg_s': 5., 'bout_count': 1, 'review_flags': []}
        record = range_record(trial, detection)
        self.assertEqual((record['start_frame'], record['end_frame']), (111, 121))
        self.assertEqual((record['ik_start_row'], record['ik_end_row']), (11, 21))
        self.assertEqual((record['emg_start_row'], record['emg_end_row']), (201, 420))
        self.assertEqual((record['emg_end_frame'], record['emg_end_subframe']), (121, 19))

    def test_entry_help_from_other_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable,
                str(ROOT / 'scripts/preprocessing/extract_ultra_motion_ranges.py'), '--help'],
                cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--plot-only', result.stdout)


if __name__ == '__main__':
    unittest.main()
