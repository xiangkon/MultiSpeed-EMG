"""ULTra units, clocks, missing markers and shared desktop behavior."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.visualization.data import discover, load_trial, PROJECT
from src.visualization.motion import create_motion
from src.preprocessing.ultra_emg import INPUT_HEADER
from src.visualization.ultra import (ARM_MARKERS, CHANNELS, COORDINATES,
                                     OUTPUT_HEADER, interpolate_markers)


class UltraVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / 'dataset'
        self.path = self.library / 'P01/Arm Swing/P01_ArmSwing_Normal'
        self.base = self.path.parent
        for folder in ('EMG', 'Processed IK', 'Raw IK', 'Raw Marker'):
            (self.base / folder).mkdir(parents=True, exist_ok=True)
        self.t = np.arange(201)/100
        angles = np.column_stack([(i+1)*self.t**2 for i in range(7)])
        self.ik = np.column_stack([self.t, angles])
        np.savetxt(self.base / 'Processed IK' / (self.path.name+'.csv'), self.ik,
                   delimiter=',', header='time,'+','.join(COORDINATES), comments='')
        np.savetxt(self.base / 'Raw IK' / (self.path.name+'.mot'), self.ik,
                   header='Coordinates\ninDegrees=yes\nendheader\ntime\t'+'\t'.join(COORDINATES), comments='')
        indices = np.arange(220, 2220)
        self.clock = np.column_stack([indices//20, indices%20])
        self.raw = np.column_stack([self.clock, np.sin(indices[:,None]/13)*np.array([1e-5,2e-5,3e-5])])
        self.emg_path = self.base / 'EMG' / (self.path.name+'.csv')
        np.savetxt(self.emg_path, self.raw, delimiter=',', header=INPUT_HEADER, comments='')
        self.envelope_path = self.base / 'EMG' / (self.path.name+'_envelope.csv')
        self.markers = np.tile(np.array([100.,200.,300.]), (len(self.t), len(ARM_MARKERS)))
        self.save_markers()

    def save_markers(self):
        path = self.base / 'Raw Marker' / (self.path.name+'.trc')
        with path.open('w', encoding='utf-8') as stream:
            stream.write('PathFileType\t4\t(X/Y/Z)\nDataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\n')
            stream.write(f'100\t100\t{len(self.t)}\t6\tmm\nFrame#\tTime\t'+'\t\t\t'.join(ARM_MARKERS)+'\n')
            stream.write('\t\t'+'\t'.join(['X','Y','Z']*6)+'\n')
            np.savetxt(stream, np.column_stack([np.arange(len(self.t))+1,self.t,self.markers]), delimiter='\t')

    def save_envelope(self):
        np.savetxt(self.envelope_path, np.column_stack([self.clock, np.arange(len(self.raw))/2000,
                                                       np.abs(self.raw[:,2:]) * 1e6]),
                   delimiter=',', header=OUTPUT_HEADER, comments='')

    def test_units_clock_overlap_and_native_velocity(self):
        self.save_envelope()
        trial = load_trial(self.path, 'ultra')
        self.assertEqual(trial.channels, CHANNELS)
        np.testing.assert_allclose(trial.raw_emg()[0][[0,-1]], [.1,1.0995])
        np.testing.assert_allclose(trial.time[[0,-1]], [.1,1.09])
        np.testing.assert_allclose(trial.angles[:,0], np.deg2rad(trial.time**2))
        np.testing.assert_allclose(trial.velocity[:,0], np.deg2rad(2*trial.time), atol=1e-13)
        np.testing.assert_allclose(trial.markers['RSHO'][0], [.1,-.3,.2])
        self.assertIsNone(trial.torque)
        self.assertEqual(trial.processed_emg()[1].shape, (2000,3))
        self.assertIn('μV', trial.emg_unit)
        np.testing.assert_allclose(trial.processed_emg()[1], np.abs(self.raw[:,2:]) * 1e6)
        np.testing.assert_allclose(trial.raw_emg()[1], self.raw[:,2:])
        self.assertEqual(discover(self.library,'ultra'), [self.path])

    def test_raw_only_and_unsupported_backends(self):
        trial = load_trial(self.path, 'ultra')
        self.assertFalse(trial.processed_available)
        with self.assertRaisesRegex(ValueError, '缺少处理后'):
            trial.processed_emg()
        for backend in ('schematic', 'opensim'):
            with self.assertRaisesRegex(ValueError, 'ULTra'):
                create_motion(trial, backend)
        motion = create_motion(trial)
        self.assertEqual(motion.pose(0).shape,(4,3))

    def test_normalized_envelope_is_preferred_and_labeled(self):
        self.save_envelope()
        normalized = self.envelope_path.with_stem(self.envelope_path.stem + '_p95')
        saved = np.loadtxt(self.envelope_path, delimiter=',', skiprows=1)
        saved[:,3:] /= [10, 20, 30]
        np.savetxt(normalized, saved, delimiter=',', header=OUTPUT_HEADER, comments='')
        trial = load_trial(self.path, 'ultra')
        self.assertIn('P95', trial.emg_unit)
        np.testing.assert_allclose(trial.processed_emg()[1], saved[:,3:])
        np.testing.assert_allclose(trial.raw_emg()[1], self.raw[:,2:])

    def test_wrong_envelope_clock_is_rejected(self):
        self.save_envelope()
        saved = np.loadtxt(self.envelope_path, delimiter=',', skiprows=1)
        saved[:,2] += .01
        np.savetxt(self.envelope_path, saved, delimiter=',', header=OUTPUT_HEADER, comments='')
        with self.assertRaisesRegex(ValueError, '帧号/时间不一致'):
            load_trial(self.path, 'ultra')

    def test_marker_gaps_are_not_bridged(self):
        t = np.arange(5,dtype=float)
        points = np.column_stack([t,t,t])
        points[2] = np.nan
        result = interpolate_markers(t, points, np.array([.5,1.5,2.,2.5,3.5]))
        np.testing.assert_allclose(result[[0,4],0],[.5,3.5])
        self.assertTrue(np.isnan(result[1:4]).all())

    def test_torque_and_overlay_are_explicitly_rejected(self):
        from matplotlib.figure import Figure
        from src.visualization.plotting import SynchronizedPlot
        trial = load_trial(self.path,'ultra')
        with self.assertRaisesRegex(ValueError, '不提供'):
            SynchronizedPlot(Figure(),trial,create_motion(trial),raw=True,motion_signal='torque')
        with self.assertRaisesRegex(ValueError, '不能使用'):
            SynchronizedPlot(Figure(),trial,create_motion(trial),overlay2000=True)

    def test_cli_from_other_directory_and_snapshot_metadata(self):
        script = PROJECT/'scripts/visualize/visualize_ultra.py'
        output = Path(self.temp.name)/'snapshots'
        command = [sys.executable,str(script),'--data',str(self.library),'--output',str(output)]
        result = subprocess.run(command+['--check'],cwd=self.temp.name,capture_output=True,text=True,encoding='utf-8',errors='replace')
        self.assertEqual(result.returncode,0,result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary['emg_mode'],'raw')
        self.assertFalse(output.exists())
        for flags in (['--motion-signal','torque','--check'],['--overlay2000','--check']):
            result = subprocess.run(command+flags,cwd=self.temp.name,capture_output=True)
            self.assertNotEqual(result.returncode,0)
        result = subprocess.run(command+['--preview','--time','.5'],cwd=self.temp.name,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        manifests = list(output.glob('*/manifest.json'))
        self.assertEqual(len(manifests),1)
        manifest = json.loads(manifests[0].read_text(encoding='utf-8'))
        self.assertEqual(manifest['dataset'],'ULTra-MoCap')
        self.assertEqual(manifest['channels'],list(CHANNELS))
        self.assertEqual(len(manifest['input_files']),4)
        self.assertTrue((manifests[0].parent/'overview.png').is_file())

    def test_shared_desktop_controls(self):
        import tkinter as tk
        from src.visualization.viewer import Viewer
        from src.visualization.plotting import configure_fonts
        self.save_envelope()
        configure_fonts()
        root = tk.Tk()
        root.withdraw()
        viewer = None
        try:
            viewer = Viewer(root,self.library,self.path,dataset='ultra')
            self.assertEqual(viewer.output,PROJECT/'outputs/ULTra-MoCap/visualization')
            self.assertEqual(viewer.channels,[0,1,2])
            self.assertNotIn('力矩',viewer.signal_box['values'])
            self.assertIn('七自由度角速度',viewer.signal_box['values'])
            self.assertEqual(str(viewer.overlay_button.cget('state')),'disabled')
            viewer.motion_signal.set('七自由度角速度')
            viewer.rebuild()
            self.assertEqual(len(viewer.plot.axes),10)
            for mode in ('raw','heat','processed'):
                viewer.mode.set(mode)
                viewer.rebuild()
                if mode == 'raw':
                    self.assertEqual(viewer.plot.settings['emg_unit'], 'V')
                else:
                    self.assertIn('μV', viewer.plot.settings['emg_unit'])
                viewer.seek_time(.5)
                self.assertAlmostEqual(viewer.data.time[viewer.index],.5)
                for ax in viewer.plot.axes:
                    np.testing.assert_allclose(ax.get_xlim(),viewer.plot.axes[0].get_xlim())
                for cursor in viewer.plot.cursors:
                    np.testing.assert_allclose(cursor.get_xdata(),[.5,.5])
            viewer.toggle()
            root.update()
            viewer.pause()
            self.assertIsNone(viewer.job)
        finally:
            if viewer:
                viewer.close()
            else:
                root.destroy()


if __name__ == '__main__':
    unittest.main()
