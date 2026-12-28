"""Paired Baetens walking trials with missing GON frames and a replacement."""
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.visualization.data import discover, load_trial
from src.visualization.motion import create_motion
from src.visualization.viewer import Viewer, main


EMG = ('tibialis anterior', 'gastrocnemius medialis', 'gastrocnemius lateralis',
       'vastus medialis', 'vastus lateralis', 'rectus femoris', 'semitendinosus', 'biceps femoris')
GON = [f'{side}{joint}Angle{derivative}{axis}' for derivative in ('', 'D')
       for side in 'LR' for joint in ('Ankle', 'Knee', 'Hip') for axis in 'XYZ']


class BaetensVisualizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [self.make_trial(14, 'Fast', 6, 'replacement'),
                     self.make_trial(14, 'Fast', 1, 'excluded'),
                     self.make_trial(1, 'Normal', 1, frames=701),
                     self.make_trial(1, 'Slow', 1)]
        with (self.root / 'trial_manifest.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        self.paths = discover(self.root, 'baetens')
        self.normal = self.root / 'Subject1/Normal/Rep1'

    def make_trial(self, subject, speed, rep, status='included', frames=6):
        session = 'Session4_Proc_Trn' if subject == 1 else 'Session1_Proc_Trn'
        folder = Path('Gait Data Set Zipped/Data') / f'Subject{subject}' / session
        (self.root / folder).mkdir(parents=True, exist_ok=True)
        trial = f'Subj{subject} - Rec1 - {speed} level walking - Rep{rep}'
        emg = folder / f'{trial} - EMG.csv'
        gon = folder / f'{trial} - GON_features.csv'
        with (self.root / emg).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(EMG)
            writer.writerows(np.arange(frames*80).reshape(-1, 8) / 100000)
        with (self.root / gon).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(GON)
            for i in range(frames):
                row = list(range(1, 37))
                if i == 0:
                    row = ['']*36
                if i == 2:
                    row[12] = row[30] = ''  # right knee only
                if i == 100:
                    row[9] = row[12] = row[15] = 0
                if i == frames-1:
                    row[18:] = ['']*18
                writer.writerow(row)
        return dict(subject=subject, session=session, recording=1, speed=speed, rep=rep,
                    trial=trial, status=status, emg_file=emg.as_posix(), gon_file=gon.as_posix(),
                    emg_hz=1000, gon_hz=100, emg_samples=10*frames, gon_samples=frames,
                    emg_unit='unverified', angle_unit='deg', angular_velocity_unit='deg/s')

    def test_manifest_selection_and_incomplete_pairs(self):
        replacement = self.root / 'Subject14/Fast/Rep6'
        self.assertEqual(self.paths, [self.root / 'Subject1/Slow/Rep1', self.normal, replacement])
        self.assertEqual(load_trial(replacement, 'baetens').metadata['status'], 'replacement')
        (self.root / self.rows[0]['gon_file']).unlink()
        self.assertEqual(discover(self.root, 'baetens'), self.paths[:-1])
        with (self.root / self.rows[2]['emg_file']).open('a') as stream:
            stream.write('0,0,0,0,0,0,0,0\n')
        with self.assertRaises(ValueError):
            load_trial(self.normal, 'baetens')

    def test_native_clocks_joint_order_and_independent_gaps(self):
        trial = load_trial(self.normal, 'baetens')
        self.assertEqual(tuple(trial.channel_names), EMG)
        t, emg = trial.raw_emg()
        np.testing.assert_allclose(t, np.arange(7010)/1000)
        np.testing.assert_allclose(trial.time, np.arange(701)/100)
        np.testing.assert_allclose(emg[11], np.arange(88, 96)/100000)
        np.testing.assert_allclose(np.rad2deg(trial.angles[1]), [16, 7, 13, 4, 10, 1])
        np.testing.assert_allclose(np.rad2deg(trial.velocity[1]), [34, 25, 31, 22, 28, 19])
        self.assertTrue(np.isnan(trial.velocity[-1]).all())
        self.assertTrue(np.isnan(trial.velocity[2, 2]))
        motion = create_motion(trial)
        self.assertEqual(motion.default_index, 1)
        self.assertTrue(np.isnan(motion.pose(0)).all())
        self.assertTrue(np.isnan(motion.pose(2)[0]).all())
        self.assertTrue(np.isfinite(motion.pose(2)[1]).all())
        self.assertTrue(np.isfinite(motion.pose(100)).all())
        original = trial.velocity.copy()
        trial.set_velocity_method('sg21')
        self.assertTrue(np.isnan(trial.velocity[12, 2]))
        self.assertTrue(np.isfinite(trial.velocity[100]).all())
        trial.set_velocity_method('source')
        np.testing.assert_array_equal(trial.velocity, original)

    def test_cli_check_and_snapshot(self):
        output = self.root / 'previews'
        args = ['--dataset', 'baetens', '--data', str(self.root), '--output', str(output)]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main(args + ['--subject', 'Subject1', '--speed', 'Normal', '--trial', '1', '--check'])
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary['dataset'], 'Baetens-2026')
        self.assertEqual(summary['velocity_method'], 'source')
        self.assertEqual(summary['selected_coordinates'], ['knee_flexion_r'])
        self.assertEqual(summary['selected_channels'], ['CH4', 'CH5', 'CH6', 'CH7', 'CH8'])
        self.assertEqual((summary['motion_signal'], summary['window']), ('both', '5'))
        self.assertNotIn('speed_m_s', summary)
        self.assertFalse(output.exists())
        for flags in (['--speed', '1.5'], ['--emg', 'heat'], ['--motion-signal', 'torque'],
                      ['--velocity-method', 'gradient'], ['--subject', '14', '--speed', 'Fast', '--trial', '1']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args + flags + ['--check'])
        with redirect_stdout(io.StringIO()):
            main(args + ['--subject', 'Subject14', '--speed', 'Fast', '--trial', 'Rep6',
                         '--channels', 'CH8', 'CH4', '--time', '.02', '--preview'])
        manifest_path, = output.glob('*/manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['channels'], ['CH8', 'CH4'])
        self.assertEqual(manifest['display']['velocity_method'], 'source')
        self.assertEqual(manifest['display']['status'], 'replacement')
        self.assertEqual(manifest['display']['muscle_names'], ['biceps femoris', 'vastus medialis'])
        self.assertEqual(manifest['display']['emg_unit'], 'unverified')
        self.assertNotIn('event_cutoff_s', manifest['display'])
        self.assertAlmostEqual(manifest['current_time_s'], .02)
        self.assertTrue((manifest_path.parent / 'overview.png').is_file())

    def test_desktop_knee_view_and_scrolling(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        viewer = Viewer(root, self.root, self.normal, dataset='baetens')
        self.addCleanup(lambda: viewer.plot.disconnect())
        self.addCleanup(root.update)
        self.assertEqual(viewer.dataset_box.get(), 'Baetens-2026')
        self.assertEqual(viewer.mode_box['values'], ('原始肌电',))
        self.assertEqual(viewer.window.get(), '5 秒流动')
        self.assertEqual(viewer.channels, [3, 4, 5, 6, 7])
        self.assertFalse(any(button.winfo_manager() for button in viewer.stride_buttons))
        self.assertEqual(len(viewer.plot.axes), 2+5)
        self.assertEqual([ax.get_ylabel() for ax in viewer.plot.axes[-5:]],
                         ['CH4 VM', 'CH5 VL', 'CH6 RF', 'CH7 ST', 'CH8 BF'])
        for ax, values in zip(viewer.plot.axes[:2], (viewer.data.angles, viewer.data.velocity)):
            np.testing.assert_allclose(ax.lines[0].get_ydata(), np.rad2deg(values[:, 2]))
        viewer.seek_time(3.5)
        for ax in viewer.plot.axes:
            np.testing.assert_allclose(ax.get_xlim(), [1., 6.])
        viewer.smooth_button.invoke()
        self.assertEqual(viewer.data.velocity_method, 'sg21')
        self.assertEqual(viewer.index, 350)
        viewer.coordinates = ['knee_flexion_l']
        viewer.rebuild()
        self.assertIsNone(viewer.plot.gait.knee_ring)
        viewer.channels = [0]
        viewer.knee_button.invoke()
        self.assertEqual(viewer.plot.channels, [3, 4, 5, 6, 7])
        self.assertIsNotNone(viewer.plot.gait.knee_ring)
        viewer.subject.set('Subject14')
        viewer.choose()
        self.assertEqual((viewer.condition.get(), viewer.trial_name.get()), ('Fast', 'Rep6'))
        self.assertEqual(viewer.data.velocity_method, 'sg21')
        viewer.smooth_button.invoke()
        self.assertEqual(viewer.data.velocity_method, 'source')
