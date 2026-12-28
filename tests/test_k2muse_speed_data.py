"""K2MUSE split-local filtering, channel order, signed labels and provenance."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.k2muse_speed_decoding import data
from src.preprocessing.emg import sha256
from src.preprocessing.k2muse import EMG_HEADER, EVENT_HEADER, load_trial


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class K2MuseSpeedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.csv = cls.root / 'qc.csv'
        config = {'emg': {'unit': 'uV', 'sample_rate_hz': 2000, 'columns': EMG_HEADER[2:]},
                  'angle_columns': ['knee_flexion_r', 'ankle_dorsiflexion_r'],
                  'angles': {'unit': 'deg', 'sample_rate_hz': 100,
                             'column_source': {'knee_flexion_r': ['RKneeAngles', 1]}}}
        (cls.root / 'dataset_config.json').write_text(json.dumps(config))
        write_rows(cls.root / 'channels.csv', [{'channel_set': 1, **dict(zip(
            EMG_HEADER[6:11], ['RT RECTUS FEM.', 'RT VLO', 'RT VMO', 'RT BICEPS FEM.', 'RT SEMITEND.']))}])

        # Seven cycles with both off-grid and exactly aligned boundaries.
        meta, cls.rows = [], []
        for i, speed in enumerate(('Slow', 'Normal', 'Fast')):
            cutoff = 7 + 2*i
            offset = cutoff + (.003 if i != 1 else 0)
            for p in range(1, 21):
                cls.rows.append(dict(subject=f'P{p:02}', speed=speed, proposed_main=int(p != 1),
                                     trial_id=f'P{p:02}_LevelGround_{speed}_Ideal_Trial01',
                                     cutoff_s=cutoff, cycles_initial=7, first_cycle=2, last_cycle=6,
                                     cycles_kept=5, train_cycles=3, val_cycles=1, test_cycles=1,
                                     start_s=offset+1, train_end_exclusive_s=offset+4,
                                     val_end_exclusive_s=offset+5, stop_exclusive_s=offset+6,
                                     train_windows=120+int(i == 1), val_windows=20+int(i == 1),
                                     test_windows=20+int(i == 1)))
            # Only P02 is read. Give each speed its own independent source files.
            sample = np.arange((cutoff+8)*2000)
            signal = np.rint(np.sin(2*np.pi*80*sample[:, None]/2000)*np.arange(1, 14)*100)
            emg = np.column_stack((sample//20+1, sample % 20, signal))
            t = np.arange((cutoff+8)*100)/100
            ik = np.column_stack((t, (1-i)*15*t, np.ones(len(t))))
            events = [(name, j+1, offset+j+delay, round((offset+j+delay)*100))
                      for name, delay, count in [('Right_Foot_Strike', 0, 8), ('Right_Foot_Off', .6, 7)]
                      for j in range(count)]
            row = dict(subject='P02', trial_id=f'P02_LevelGround_{speed}_Ideal_Trial01',
                       speed=speed, speed_m_s=(i+1)/2, trial=1, condition='Ideal', mode='LG_0',
                       slope_deg=0, emg_samples=len(emg), ik_samples=len(ik), event_cutoff_s=cutoff,
                       channel_set=1)
            for kind, header, matrix, fmt in (
                    ('emg', EMG_HEADER, emg, '%d'), ('events', EVENT_HEADER, events, '%s'),
                    ('ik', ['time', *config['angle_columns']], ik, '%.5f')):
                path = cls.root / f'{speed}_{kind}.csv'
                np.savetxt(path, matrix, fmt=fmt, delimiter=',', header=','.join(header), comments='')
                row[kind+'_path'], row[kind+'_sha256'] = path.name, sha256(path)
            meta.append(row)
        write_rows(cls.root / 'trials.csv', meta)
        write_rows(cls.csv, cls.rows)

    def test_clock_features_and_signed_velocity(self):
        self.assertEqual(data.subjects(self.csv), [f'P{p:02}' for p in range(2, 21)])
        with patch.object(data, 'load_trial', wraps=load_trial) as reader:
            parts = data.load_splits(self.root, self.csv, 'P02', ('train', 'val', 'test'))
        self.assertEqual(reader.call_count, 3)
        self.assertEqual(len(parts['val']['normal']['y']), 21)
        self.assertEqual(len(parts['test']['fast']['y']), 20)
        slow = parts['train']['slow']
        self.assertEqual(slow['x'].shape, (120, 5, 400))
        self.assertEqual(slow['features'].shape, (120, 15))
        for key in ('x', 'features', 'y'):
            self.assertEqual(slow[key].dtype, np.float32)
        self.assertEqual(slow['time'].dtype, np.float64)
        np.testing.assert_array_equal(slow['time'], np.arange(421, 541)/50)
        for speed, slope in [('slow', 15), ('normal', 0), ('fast', -15)]:
            np.testing.assert_allclose(parts['train'][speed]['y'], np.deg2rad(slope), atol=1e-6)

        raw = load_trial(self.root, 'P02_LevelGround_Slow_Ideal_Trial01')['emg_uv'][16006:22006, 4:9]
        sos = butter(4, [20, 450], fs=2000, btype='bandpass', output='sos')
        # First prediction at 8.420 s covers [8.220, 8.420) on the original EMG clock.
        window = sosfiltfilt(sos, raw, axis=0)[434:834]
        np.testing.assert_allclose(slow['x'][0], window.T, atol=1e-4)
        features = np.r_[np.sqrt(np.mean(window**2, axis=0)), np.mean(abs(window), axis=0),
                         np.sum(abs(np.diff(window, axis=0)), axis=0)]
        np.testing.assert_allclose(slow['features'][0], features, rtol=1e-6)

    def test_no_cross_split_processing(self):
        baseline = data.load_subject(self.root, self.csv, 'P02', 'val')

        def perturb(root, key):
            trial = load_trial(root, key)
            for clock, values in [('emg_time_s', 'emg_uv'), ('ik_time_s', 'angles_deg')]:
                t = trial[clock]
                start = float(trial['metadata']['event_cutoff_s']) + (4 if 'Normal' in key else 4.003)
                trial[values][(t < start) | (t >= start+1)] = 1e7
            return trial

        with patch.object(data, 'load_trial', side_effect=perturb):
            changed = data.load_subject(self.root, self.csv, 'P02', 'val')
        for speed in baseline:
            for field in baseline[speed]:
                np.testing.assert_array_equal(changed[speed][field], baseline[speed][field])

    def test_reject_bad_provenance_or_boundaries(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            data.load_subject(self.root, self.csv, 'P01', 'train')
        with patch.object(data, 'sha256', return_value='bad'), self.assertRaisesRegex(ValueError, 'SHA-256'):
            data.load_subject(self.root, self.csv, 'P02', 'train')
        with patch.object(data, '_channel_sets', return_value=set()), self.assertRaisesRegex(ValueError, 'channel'):
            data.load_subject(self.root, self.csv, 'P02', 'train')
        bad = self.root / 'bad.csv'
        for key, value, error in [('train_end_exclusive_s', 11.004, 'boundary'),
                                  ('train_windows', 121, 'Window count'),
                                  ('trial_id', 'P02_LevelGround_Slow_Ideal_Trial02', 'Trial01')]:
            rows = [dict(r) for r in self.rows]
            rows[1][key] = value
            write_rows(bad, rows)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                data.load_subject(self.root, bad, 'P02', 'train')
