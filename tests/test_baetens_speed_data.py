"""RF/BF channel order, native frame clocks and whole-Rep isolation."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.baetens_speed_decoding import data


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class BaetensSpeedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.csv = cls.root / 'cycles.csv'
        cls.cycles, records = [], []
        # Match v1's split totals, with 100-frame cycles on odd start frames.
        for i, subject in enumerate(data.COHORT):
            for j, speed in enumerate(data.SPEEDS):
                group = 3*i+j
                counts = (3, 3, 2+int(group < 32), 3+int(group < 4), 3-int(group < 2))
                for rep, (split, n) in enumerate(zip(('train',)*3+('val', 'test'), counts), 1):
                    for k in range(n):
                        a = 11+100*k
                        cls.cycles.append(dict(subject=subject, speed=speed, rep=rep,
                                               status='included', split=split, segment=1,
                                               start_frame=a, right_off_frame=a+62,
                                               left_strike_frame=a+49, stop_frame_exclusive=a+100,
                                               windows=50-20*(k == 0)-10*(k == n-1)))
                    if i != 0:
                        continue
                    trial = f'Subj1 - Rec1 - {speed.title()} level walking - Rep{rep}'
                    frames = 100*n+30
                    rec = dict(subject=1, speed=speed.title(), rep=rep, trial=trial, status='included',
                               emg_file=trial+' - EMG.csv', gon_file=trial+' - GON_features.csv',
                               emg_hz=1000, gon_hz=100, emg_samples=frames*10, gon_samples=frames,
                               angle_unit='deg', angular_velocity_unit='deg/s', emg_crc32='', gon_crc32='')
                    records.append(rec)
                    # Only test Reps exist on disk. Loading test must never open a training file.
                    if split != 'test':
                        continue
                    t = np.arange(10*frames)/1000
                    emg = np.zeros((10*frames, 8))
                    emg[:, 5], emg[:, 7] = np.sin(2*np.pi*60*t), 2*np.cos(2*np.pi*95*t)
                    gon = np.zeros((frames, 36))
                    gon[:, 12] = (45 if j == 0 else -45)*np.arange(frames)/100
                    gon[:, 30] = 999  # Source DX screens availability only.
                    for kind, header, values in [('emg', data.EMG_HEADER, emg), ('gon', data.GON_HEADER, gon)]:
                        path = cls.root / rec[kind+'_file']
                        np.savetxt(path, values, delimiter=',', header=','.join(header), comments='')
                        rec[kind+'_crc32'] = f'{zlib.crc32(path.read_bytes()):08x}'
        write_csv(cls.root / 'trial_manifest.csv', records)
        write_csv(cls.csv, cls.cycles)

    def test_columns_frames_and_signed_sg21(self):
        self.assertEqual(data.subjects(self.csv), list(data.COHORT))
        blocks = data.load_subject(self.root, self.csv, 'Subject1', 'test')
        b = blocks['slow']
        self.assertEqual(b['x'].shape, (70, 2, 400))
        self.assertEqual(b['features'].shape, (70, 6))
        np.testing.assert_array_equal(b['frame'], np.arange(52, 191, 2))
        np.testing.assert_array_equal(b['time'], b['frame']/100)
        np.testing.assert_array_equal(b['rep'], 5)
        np.testing.assert_allclose(b['y'], np.deg2rad(45), atol=1e-6)
        np.testing.assert_allclose(blocks['fast']['y'], -np.deg2rad(45), atol=1e-6)
        t = np.arange(110, 2110)/1000
        raw = np.column_stack((np.sin(2*np.pi*60*t), 2*np.cos(2*np.pi*95*t)))
        sos = butter(4, (20, 450), fs=1000, btype='bandpass', output='sos')
        # Rep clock 0.52 s, trailing [0.32,0.52) relative to segment starting at 0.11 s.
        w = resample_poly(sosfiltfilt(sos, raw, axis=0), 2, 1, axis=0)[420:820]
        np.testing.assert_allclose(b['x'][0], w.T, atol=1e-6)
        expected = np.r_[np.sqrt(np.mean(w*w, axis=0)), np.mean(abs(w), axis=0),
                         abs(np.diff(w, axis=0)).sum(axis=0)]
        np.testing.assert_allclose(b['features'][0], expected, rtol=1e-6)

    def test_no_filter_or_derivative_across_segment_edges(self):
        cycles = [c for c in self.cycles if (c['subject'], c['speed'], c['rep']) == ('Subject1', 'slow', 5)]
        rng = np.random.default_rng(0)
        emg, angle = rng.normal(size=(2300, 2)), rng.normal(size=230)
        clean = data._segment(emg, angle, cycles)
        angle[:11] = angle[211:] = np.nan
        emg[:110] = emg[2110:] = np.nan
        perturbed = data._segment(emg, angle, cycles)
        for field in clean:
            np.testing.assert_array_equal(perturbed[field], clean[field])

    def test_exclusions_split_consistency_and_provenance(self):
        for subject in ('Subject2', 'Subject4', 'Subject9', 'Subject12', 'Subject15'):
            with self.assertRaisesRegex(ValueError, 'outside'):
                data.load_subject(self.root, self.csv, subject, 'test')
        with self.assertRaisesRegex(ValueError, 'distinct'):
            data.load_splits(self.root, self.csv, 'Subject1', ('test', 'test'))
        with patch.object(data.zlib, 'crc32', return_value=-1), self.assertRaisesRegex(ValueError, 'CRC32'):
            data.load_subject(self.root, self.csv, 'Subject1', 'test')
        bad = self.root / 'bad.csv'
        for field, value in [('split', 'test'), ('segment', 2), ('left_strike_frame', 11),
                             ('right_off_frame', 100), ('stop_frame_exclusive', 112)]:
            write_csv(bad, [{**self.cycles[0], field: value}, *self.cycles[1:]])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Invalid cycle'):
                data.subjects(bad)
        write_csv(bad, [dict(c, windows=999) if c['split'] == 'test' else c for c in self.cycles])
        with self.assertRaisesRegex(ValueError, 'window count'):
            data.load_subject(self.root, bad, 'Subject1', 'test')
