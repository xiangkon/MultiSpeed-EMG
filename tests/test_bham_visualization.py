"""BHaM paired CSV, native clock, muscle selection and disconnected instrument."""
from pathlib import Path
import tempfile
import unittest

from matplotlib.figure import Figure
import numpy as np

from src.visualization.bham import select_bham
from src.visualization.data import discover, load_trial
from src.visualization.motion import create_motion
from src.visualization.plotting import SynchronizedPlot
from src.visualization.viewer import trial_key
from src.preprocessing.bham import filter_signals, settings
from scripts.preprocessing.preprocess_bham import build


class BhamVisualizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def pair(self, subject='B001', speed='60degps', missing=False):
        folder = self.root / subject / 'Elbow Flexion'
        filename = f'{subject}_ElbowFlexion_{speed}.csv'
        emg, joint = (folder / name / filename for name in ('EMG', 'JointAngles'))
        for path in (emg, joint):
            path.parent.mkdir(parents=True, exist_ok=True)
        keys = 'time,Frame,Sub Frame,Trial,'
        ticks = np.array([30, 31, 32, 63, 64])
        common = np.column_stack((ticks/3000, ticks//30, ticks%30, [1, 1, 1, 2, 2]))
        signals = np.column_stack((common, np.tile([20, -2, 3], (5, 1))))
        np.savetxt(emg, signals[:, :-1] if missing else signals, delimiter=',', comments='',
                   header=keys + ('FCR,TRIlong' if missing else 'FCR,TRIlong,BIC'))
        np.savetxt(joint, np.column_stack((common, np.tile([-70, 15], (5, 1)))),
                   delimiter=',', comments='', header=keys + 'Velocity,Position')
        return emg, joint

    def test_pairing_and_speed(self):
        fast, _ = self.pair(speed='120degps')
        slow, _ = self.pair()
        _, joint = self.pair('B002')
        joint.unlink()
        paths = discover(self.root, 'bham')
        self.assertEqual(paths, [slow, fast])
        self.assertEqual(select_bham(paths, '1', '120'), fast)
        self.assertEqual(trial_key(slow, 'bham'), ('B001', 'Elbow Flexion', '60°/s'))

    def test_raw_signals_and_display_gaps(self):
        path, _ = self.pair()
        data = load_trial(path, 'bham')
        self.assertEqual(data.channels, ('BIC', 'TRIlong'))
        np.testing.assert_array_equal(data.raw_emg()[1], np.tile([3, -2], (5, 1)))
        np.testing.assert_allclose(np.rad2deg(data.angles), 15)
        np.testing.assert_allclose(np.rad2deg(data.velocity), -70)
        self.assertFalse(data.processed_available)
        plot = SynchronizedPlot(Figure(), data, create_motion(data), raw=True)
        self.assertEqual(len(plot.axes), 4)
        self.assertTrue(all(np.isnan(line.get_ydata()[3]) for line, _, _ in plot.raw_lines))
        plot.update(3)
        self.assertIn('Trial 2', plot.footer.get_text())
        self.assertEqual(len(data.time), 5)

    def test_missing_biceps_and_disconnected_arm(self):
        path, _ = self.pair('B018', missing=True)
        data = load_trial(path, 'bham')
        self.assertEqual(data.channels, ('TRIlong',))
        self.assertIn('BIC', ' '.join(data.notes))
        path, _ = self.pair('B030', 'Metronome')
        data = load_trial(path, 'bham')
        self.assertTrue(np.isnan(create_motion(data).pose(0)).all())
        with self.assertRaises(ValueError):
            select_bham(discover(self.root, 'bham'), 'B030', '60')

    def test_reject_mismatched_trial_ids(self):
        path, joint = self.pair()
        values = np.loadtxt(joint, delimiter=',', skiprows=1)
        values[0, 3] = 7
        np.savetxt(joint, values, delimiter=',', comments='',
                   header='time,Frame,Sub Frame,Trial,Velocity,Position')
        with self.assertRaisesRegex(ValueError, '试次不一致'):
            load_trial(path, 'bham')

    def test_filter_gap_isolation(self):
        t = np.arange(6000) / 3000
        t[3000:] += .01
        joints = np.column_stack((np.full(len(t), 40.), np.full(len(t), -10.)))
        joints[3000:] += 90
        signal = np.zeros((len(t), 1))
        signal[3000:, 0] = np.sin(2*np.pi*100*t[3000:])
        filtered = filter_signals(t, joints, signal, settings())
        np.testing.assert_allclose(filtered[:, :2], joints, atol=1e-7)
        np.testing.assert_array_equal(filtered[:3000, 2], 0)
        self.assertGreater(filtered[4500, 2], 5e5)

    def test_pooled_display_only_and_joint_toggle(self):
        paths = []
        ticks = np.arange(30, 6030)
        t = ticks / 3000
        common = np.column_stack((t, ticks//30, ticks%30, np.ones(len(t))))
        header = 'time,Frame,Sub Frame,Trial,'
        noise = np.sin(2*np.pi*120*t)
        for speed, gain in [('60degps', 1), ('120degps', 2)]:
            emg, joint = self.pair(speed=speed)
            paths.append(emg)
            np.savetxt(emg, np.column_stack((common, gain*noise, 3*gain*noise)), delimiter=',',
                       header=header+'BIC,TRIlong', comments='')
            np.savetxt(joint, np.column_stack((common, 12+noise, -40+noise)), delimiter=',',
                       header=header+'Position,Velocity', comments='')
        build(self.root)
        slow, fast = [load_trial(p, 'bham') for p in paths]
        self.assertTrue(slow.smoothed)
        self.assertLess(slow.velocity[1000:-1000].std(), 1e-5)
        self.assertLess(slow.angles[1000:-1000].std(), 1e-5)
        np.testing.assert_allclose(slow.emg * 2, fast.emg)
        np.testing.assert_allclose(np.quantile(np.vstack([slow.emg, fast.emg]), .95, axis=0), 1)
        slow.set_smoothing(False)
        np.testing.assert_allclose(np.rad2deg(slow.velocity[:, 0]), -40+noise)
        np.testing.assert_allclose(slow.raw_emg()[1][:, 0], noise)
        with self.assertRaises(FileExistsError):
            build(self.root)
