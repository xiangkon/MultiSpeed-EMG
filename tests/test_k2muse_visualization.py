"""Small walking trials with independent clocks, event gaps and asymmetric legs."""
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import savgol_filter

from src.preprocessing.k2muse import EMG_HEADER, EVENT_HEADER
from src.visualization.data import discover, load_trial
from src.visualization.k2muse import angular_velocity
from src.visualization.motion import create_motion


class K2MuseVisualizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        columns = ['hip_flexion_r', 'knee_flexion_r', 'ankle_dorsiflexion_r',
                   'hip_flexion_l', 'knee_flexion_l', 'ankle_dorsiflexion_l']
        (self.root / 'dataset_config.json').write_text(json.dumps({'angle_columns': columns}))
        self.write_csv('ParticipantInformation.csv',
                       ['subject', 'leg_length_l_source', 'leg_length_r_source'],
                       [['P01', 910, 900]])
        self.write_csv('channels.csv', ['channel_set', *EMG_HEADER[2:]],
                       [[1, *[f'RT M{i}' for i in range(1, 10)], *[f'LT M{i}' for i in range(1, 5)]]])
        t = np.arange(31) / 100
        q = np.tile([30., 60., 35., -5., 10., 2.], (len(t), 1))
        q[:, 0] += 2*t**2
        q[11, :3] = 0
        q[12:, 0] += 10
        q[5, 4] = np.nan
        q[6:, 4] += 15
        events = [('Right_Foot_Off', [.054, .183, .250, .270]),
                  ('Right_Foot_Strike', [0., .121, .230, .280]),
                  ('Left_Foot_Off', [.149]), ('Left_Foot_Strike', [.09, .22])]
        samples = np.arange(573, dtype=float)
        emg = np.column_stack((samples//20+1, samples%20, samples[:, None] + np.arange(13)))
        emg[21, 14] = np.nan
        rows = []
        for speed, value in [('Fast', 1.5), ('Normal', 1.), ('Slow', .5)]:
            key = f'P01_LevelGround_{speed}_Ideal_Trial01'
            files = [f'P01/Level Ground/{folder}/{key}.csv' for folder in ('EMG', 'Processed IK', 'Events')]
            self.write_csv(files[0], EMG_HEADER, emg)
            self.write_csv(files[1], ['time', *columns], np.column_stack((t, q)))
            self.write_csv(files[2], EVENT_HEADER,
                           [(kind, i, s, round(100*s)+1) for kind, times in events
                            for i, s in enumerate(times, 1)])
            rows.append([key, 'P01', 'Ideal', 'LG_0', speed, value, 1, *files, len(emg), len(t), 1, .08])
        self.write_csv('trials.csv', ['trial_id', 'subject', 'condition', 'mode', 'speed', 'speed_m_s',
                                     'trial', 'emg_path', 'ik_path', 'events_path', 'emg_samples',
                                     'ik_samples', 'channel_set', 'event_cutoff_s'], rows)
        self.paths = discover(self.root, 'k2muse')
        self.trial = load_trial(self.paths[1], 'k2muse')

    def write_csv(self, relative, header, rows):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def test_discovery_requires_matching_signals(self):
        self.assertEqual([p.parent.name for p in self.paths], ['Slow', 'Normal', 'Fast'])
        (self.root / self.trial.metadata['events_path']).unlink()
        self.assertEqual(discover(self.root, 'k2muse'), self.paths[::2])

    def test_native_units_clocks_and_velocity_gaps(self):
        data = self.trial
        self.assertEqual(data.channel_names[-1], 'LT M4')
        self.assertEqual(data.raw_unit, 'μV')
        t, emg = data.raw_emg()
        self.assertAlmostEqual(t[21], .0105)
        self.assertEqual(emg[20, -1], 32.)
        self.assertTrue(np.isnan(emg[21, -1]))
        np.testing.assert_allclose(data.time, np.arange(29)/100)
        np.testing.assert_allclose(np.rad2deg(data.angles[0]), [30, -5, 60, 10, 35, 2])
        np.testing.assert_array_equal(data.angles[11, ::2], 0.)
        self.assertEqual(data.velocity_method, 'sg21')
        # Neither right-side run around the zero frame spans a full SG window.
        self.assertTrue(np.isnan(data.velocity[:, ::2]).all())
        data.set_velocity_method('gradient')
        self.assertEqual(data.velocity_method, 'gradient')
        self.assertTrue(np.isnan(data.velocity[11, ::2]).all())
        self.assertTrue(np.isnan(data.velocity[5, 3]))
        np.testing.assert_allclose(data.velocity[[4, 6], 3], 0., atol=1e-12)
        np.testing.assert_allclose(np.rad2deg(data.velocity[[10, 12], 0]), [.4, .48])
        self.assertFalse(data.processed_available)
        self.assertEqual(data.default_coordinates, ['knee_flexion_r'])
        self.assertEqual(data.available_signals, ('angle', 'velocity', 'both'))

    def test_sg21_matches_direct_derivative_on_full_windows(self):
        t = np.arange(101)/100
        q = np.sin(2*np.pi*t[:, None]*np.arange(1, 7)) + 2.
        q[:, 2] = .1 + t**3
        original = q.copy()
        actual = angular_velocity(t, q)
        expected = savgol_filter(q, 21, 3, deriv=1, delta=.01, axis=0)
        np.testing.assert_allclose(actual[10:-10], expected[10:-10], atol=1e-11)
        np.testing.assert_allclose(actual[10:-10, 2], 3*t[10:-10]**2, atol=1e-11)
        self.assertTrue(np.isnan(actual[:10]).all())
        self.assertTrue(np.isnan(actual[-10:]).all())
        np.testing.assert_allclose(angular_velocity(t, q, method='gradient'),
                                   np.gradient(q, t, axis=0, edge_order=2))
        np.testing.assert_array_equal(q, original)

    def test_sg21_gaps_are_local_to_the_joint_or_zero_side(self):
        t = np.arange(65)/100
        q = np.tile((t + 1.)[:, None], (1, 6))
        q[21, ::2] = 0
        q[22:, ::2] += 1
        q[44, 3] = np.nan
        q[45:, 3] += 2
        velocity = angular_velocity(t, q, method='sg21')
        valid = np.zeros_like(q, dtype=bool)
        valid[10, ::2] = True  # exactly 21 valid samples on the right
        valid[32:55, ::2] = True
        valid[10:55, 1::2] = True
        valid[34:, 3] = False  # only 20 samples after the isolated left knee gap
        np.testing.assert_array_equal(np.isfinite(velocity), valid)
        np.testing.assert_allclose(velocity[valid], 1., atol=1e-11)

    def test_phase_uses_event_seconds_and_one_off_per_stride(self):
        motion = create_motion(self.trial)
        self.assertEqual(self.trial.gait_cycles['Right'][0], (0., .054, .121))
        self.assertEqual(motion.cycles['Right'], [(.121, .183, .23)])
        self.assertEqual(motion.default_index, 13)
        self.assertEqual(motion.phase('Right', .10), (None, None))
        self.assertEqual(motion.phase('Right', .15)[0], 'Stance')
        self.assertEqual(motion.phase('Left', .15)[0], 'Swing')
        self.assertEqual(motion.phase('Right', .183)[0], 'Swing')
        self.assertEqual(motion.phase('Right', .25), (None, None))

    def test_display_warnings_preserve_raw_values(self):
        from src.visualization.k2muse import signal_notes
        emg = np.ones((2100, 13))
        emg[:2000, 1] = 0
        emg[101:, 2] = 0
        angles = self.trial.angles.copy()
        angles[2, 5] = np.deg2rad(-150)
        notes = signal_notes(emg, angles)
        self.assertEqual(len(notes), 2)
        self.assertIn('IM EMG2', notes[0])
        self.assertIn('左踝', notes[1])
        self.assertTrue(np.all(emg[:2000, 1] == 0))
        self.assertAlmostEqual(np.rad2deg(angles[2, 5]), -150)

    def test_leg_directions_independent_dropouts_and_backends(self):
        motion = create_motion(self.trial, 'schematic')
        legs = motion.pose(0)
        np.testing.assert_allclose(np.linalg.norm(legs[:, 2]-legs[:, 1], axis=1), [.45, .455])
        hip, knee, ankle, heel, toe = legs[0]
        self.assertGreater(knee[0], hip[0])
        self.assertLess(ankle[0], knee[0])
        self.assertGreater(toe[1], heel[1])
        for frame, side in [(5, 1), (11, 0)]:
            self.assertTrue(np.isnan(motion.pose(frame)[side]).all())
            self.assertTrue(np.isfinite(motion.pose(frame)[1-side]).all())
        for backend in ('markers', 'opensim'):
            with self.assertRaisesRegex(ValueError, 'K2MUSE'):
                create_motion(self.trial, backend)

    def test_cli_check_preview_and_invalid_modes(self):
        from src.visualization.viewer import main
        output = self.root / 'previews'
        args = ['--dataset', 'k2muse', '--data', str(self.root), '--output', str(output)]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            main(args + ['--speed', '1.5', '--trial', '1', '--check'])
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary['trial_id'], self.paths[2].name)
        self.assertEqual(summary['cycles'], {'Right': 1, 'Left': 1})
        self.assertEqual(summary['selected_channels'], [f'IM EMG{i}' for i in range(5, 10)])
        self.assertEqual(summary['selected_coordinates'], ['knee_flexion_r'])
        self.assertEqual(summary['motion_signal'], 'both')
        self.assertEqual(summary['velocity_method'], 'sg21')
        for method in ('gradient', 'sg21'):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                main(args + ['--velocity-method', method, '--check'])
            self.assertEqual(json.loads(buffer.getvalue())['velocity_method'], method)
        self.assertFalse(output.exists())
        for flags in (['--emg', 'heat'], ['--motion-signal', 'torque'], ['--overlay2000']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(args + flags + ['--check'])
            self.assertEqual(error.exception.code, 1)
        with redirect_stdout(io.StringIO()):
            main(args + ['--trial', self.paths[0].name, '--time', '.15', '--window', 'full',
                         '--channels', 'CH5', 'IM EMG9', '--motion-signal', 'angle',
                         '--velocity-method', 'gradient', '--preview'])
        manifest_path, = output.glob('*/manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['display']['trial_id'], self.paths[0].name)
        self.assertEqual(manifest['display']['emg_unit'], 'μV')
        self.assertEqual(manifest['display']['motion_signal'], 'angle')
        self.assertEqual(manifest['display']['velocity_method'], 'gradient')
        self.assertEqual(manifest['channels'], ['IM EMG5', 'IM EMG9'])
        np.testing.assert_allclose(manifest['time_range_s'], [0, .28])
        self.assertAlmostEqual(manifest['current_time_s'], .15)
        self.assertEqual(len(manifest['input_files']), 7)
        self.assertTrue((manifest_path.parent / 'overview.png').is_file())

    def open_viewer(self):
        import tkinter as tk
        from src.visualization.viewer import Viewer
        from src.visualization.plotting import configure_fonts
        configure_fonts()
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        viewer = Viewer(root, self.root, self.paths[1], dataset='k2muse')
        self.addCleanup(lambda: viewer.plot.disconnect())
        self.addCleanup(root.update)
        return viewer

    def test_shared_desktop_controls_and_cursor(self):
        viewer = self.open_viewer()
        self.assertEqual(viewer.dataset_box.get(), 'K2MUSE')
        self.assertEqual(viewer.window.get(), '5 秒流动')
        self.assertEqual(viewer.mode_box['values'], ('原始肌电',))
        self.assertEqual(viewer.signal_box['values'], ('角度', '角速度', '角度 + 角速度'))
        self.assertEqual(viewer.signal_box.get(), '角度 + 角速度')
        self.assertEqual(viewer.channels, [4, 5, 6, 7, 8])
        self.assertEqual(viewer.plot.selected_coordinates, ['knee_flexion_r'])
        self.assertEqual(len(viewer.plot.axes), 2+1+5)
        self.assertEqual([ax.get_ylabel() for ax in viewer.plot.axes[-5:]],
                         ['CH5 RF', 'CH6 VL', 'CH7 VM', 'CH8 BF', 'CH9 ST'])
        for ax, values in zip(viewer.plot.axes[:2], (viewer.data.angles, viewer.data.velocity)):
            np.testing.assert_allclose(ax.lines[0].get_ydata(), np.rad2deg(values[:, 2]))
        pose = viewer.motion.pose(viewer.index)
        for side, (_, leg, sole, _) in enumerate(viewer.plot.gait.legs):
            np.testing.assert_allclose(leg.get_xydata(), pose[side, :3])
            np.testing.assert_allclose(sole.get_xydata(), pose[side, 3:])
        viewer.seek_time(.11)
        self.assertFalse(viewer.plot.gait.legs[0][1].get_visible())
        viewer.step_stride(1)
        self.assertEqual(viewer.index, 13)
        self.assertTrue(viewer.plot.gait.legs[0][1].get_visible())
        viewer.boxes[1].current(2)
        viewer.choose()
        self.assertEqual(viewer.data.metadata['speed'], 'Fast')
        viewer.channels = list(range(13))
        viewer.signal_box.current(1)
        viewer.unified.set(True)
        viewer.rebuild()
        self.assertEqual(len(viewer.plot.axes), 1+1+13)
        self.assertEqual(viewer.plot.settings['motion_signal'], 'velocity')
        viewer.seek_time(.15)
        for cursor in viewer.plot.cursors:
            np.testing.assert_allclose(cursor.get_xdata(), [.15, .15])
        for ax in viewer.plot.axes[-13:]:
            np.testing.assert_allclose(ax.get_ylim(), viewer.plot.axes[-1].get_ylim())
        viewer.knee_button.invoke()
        self.assertEqual(viewer.plot.settings['motion_signal'], 'both')
        self.assertEqual(viewer.plot.channels, [4, 5, 6, 7, 8])
        self.assertEqual(viewer.index, 15)
        viewer.dataset_name.set('ULTra-MoCap')
        with patch('src.visualization.viewer.discover', return_value=[]), patch('tkinter.messagebox.showerror'):
            viewer.switch_dataset()
        self.assertEqual(viewer.dataset_box.get(), 'K2MUSE')
        self.assertEqual(viewer.data.path, self.paths[2])

    def test_velocity_switch_keeps_raw_data_and_cursor(self):
        viewer = self.open_viewer()
        self.assertTrue(viewer.smooth_velocity.get())
        viewer.seek_time(.15)
        initial = viewer.data.velocity.copy()
        angles = viewer.data.angles.copy()
        emg = tuple(a.copy() for a in viewer.data.raw_emg())
        for smooth, method in [(False, 'gradient'), (True, 'sg21')]:
            viewer.smooth_velocity.set(smooth)
            viewer.rebuild()
            self.assertEqual(viewer.data.velocity_method, method)
            self.assertEqual(viewer.plot.settings['velocity_method'], method)
            self.assertEqual(viewer.index, 15)
            np.testing.assert_array_equal(viewer.data.angles, angles)
            for before, after in zip(emg, viewer.data.raw_emg()):
                np.testing.assert_array_equal(after, before)
            np.testing.assert_allclose(viewer.plot.axes[1].lines[0].get_ydata(),
                                       np.rad2deg(viewer.data.velocity[:, 2]))
            if smooth:
                np.testing.assert_allclose(viewer.data.velocity, initial)
            else:
                self.assertTrue(np.isfinite(viewer.data.velocity[15, 2]))

    def test_scrolling_keeps_time_aligned_without_full_redraw(self):
        data = self.trial
        data.time = np.arange(1201)/100
        data.angles = np.tile(data.angles[0], (len(data.time), 1))
        data.velocity = np.zeros_like(data.angles)
        t = np.arange(24001)/2000
        data.raw = t, np.sin(t[:, None] * np.arange(1, 14))
        data.raw[1][12005:12008, 4] = [53, np.nan, -71]
        data.emg = data.raw[1][::20]
        with patch('src.visualization.viewer.load_trial', return_value=data):
            viewer = self.open_viewer()
        for mode, width in [('5 秒流动', 5), ('10 秒流动', 10), ('全程', 12)]:
            viewer.window.set(mode)
            viewer.reset_range()
            viewer.root.update()
            background = viewer.plot.background
            self.assertIsNotNone(background)
            line = viewer.plot.raw_lines[0][0]
            x, y = line.get_data()
            for i in (12005, 12006, 12007):
                np.testing.assert_equal(y[np.searchsorted(x, t[i])], data.raw[1][i, 4])
            with patch.object(viewer.canvas, 'draw', wraps=viewer.canvas.draw) as draw:
                for index in (0, 600, 601, 602, 1200):
                    viewer.seek(index)
                    viewer.root.update_idletasks()
                    left = np.clip(data.time[index]-width/2, 0, 12-width)
                    for ax in viewer.plot.axes:
                        np.testing.assert_allclose(ax.get_xlim(), [left, left+width])
                    self.assertIs(viewer.plot.background, background)
                    self.assertIs(line.get_xdata(), x)
                draw.assert_not_called()
