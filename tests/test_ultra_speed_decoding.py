"""Leakage boundaries, matching, deferred evaluation and manual entry contracts."""
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.ultra_speed_decoding import data, evaluation, training
from src.ultra_speed_decoding.cli import execute_training_jobs, run_manual_batch, study_spec

ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG = ROOT/'configs/ultra_speed_decoding/dataset.json'
MODEL_CONFIG = ROOT/'configs/ultra_speed_decoding/experiments/training_speed/slow/mlp.json'


def tiny_features(n=120):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(n, 6))
    return {'x': x, 'y': np.deg2rad(20*x[:, 0]-10*x[:, 1]), 'time': np.arange(n)*.02}


class UltraSpeedDataTests(unittest.TestCase):
    def setUp(self):
        self.config = data.read_json(DATA_CONFIG)

    def test_cycle_split_is_chronological_and_complete(self):
        t = np.arange(6001)/100
        result = data.cycle_partition(t, 80+50*np.cos(2*np.pi*t/3), self.config)
        self.assertGreaterEqual(result['train']['cycle_count'], 1)
        self.assertAlmostEqual(result['train']['stop_time_exclusive'], result['validation']['start_time'])
        self.assertAlmostEqual(result['validation']['stop_time_exclusive'], result['test']['start_time'])
        self.assertEqual(sum(x['cycle_count'] for x in result.values()), result['train']['total_complete_cycles'])
        for value in result.values():
            np.testing.assert_allclose(np.diff(value['cycle_boundaries_seconds']), 3., atol=.01)

    def test_insufficient_cycles_cannot_fall_back_to_window_shuffle(self):
        t = np.arange(501)/100
        with self.assertRaisesRegex(ValueError, 'complete cycles'):
            data.cycle_partition(t, 80+50*np.cos(2*np.pi*t/3), self.config)

    def test_features_and_labels_do_not_use_adjacent_splits(self):
        kt = np.arange(1001)/100
        et = np.arange(20001)/2000
        angle = 80+40*np.sin(2*np.pi*kt)
        raw = np.column_stack([np.sin(2*np.pi*80*et), np.sin(2*np.pi*120*et)])*1e-5
        segment = {'start_time': 2., 'stop_time_exclusive': 8., 'cycle_count': 6}
        original, _ = data.extract_segment(kt, angle, et, raw, segment, self.config)
        angle[(kt < 2) | (kt >= 8)] = 1e9
        raw[(et < 2) | (et >= 8)] = 1e9
        changed, _ = data.extract_segment(kt, angle, et, raw, segment, self.config)
        for key in original:
            np.testing.assert_array_equal(original[key], changed[key])
        self.assertGreaterEqual(original['time'][0], 2.4-1e-8)
        self.assertLessEqual(original['time'][-1], 7.8+1e-8)
        np.testing.assert_allclose(np.diff(original['time']), .02, atol=1e-8)
        expected = np.deg2rad(80*np.pi*np.cos(2*np.pi*original['time']))
        np.testing.assert_allclose(original['y'], expected, atol=np.deg2rad(.2))

    def test_bin_thresholds_are_fitted_only_to_training_arrays(self):
        train = {s: {'y': np.deg2rad(np.arange(1, 101)), 'label_noise': np.deg2rad(np.ones(100)),
                     'angle_residual': np.zeros(100)} for s in data.SPEEDS}
        thresholds = data.thresholds(train, self.config)
        self.assertAlmostEqual(thresholds['near_stationary_rad_s'], np.deg2rad(5))
        self.assertFalse(thresholds['noise_above_stationary_threshold'])
        np.testing.assert_array_equal(evaluation.speed_bin(np.deg2rad([0, 5, 6, 1000]), thresholds), [0, 0, 1, 3])

    def test_excluded_subject_rejected_before_loading_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = dict(self.config, data_root=str(root))
            data.write_json(root/'data.json', config)
            data.write_json(root/'dataset_config.json', {
                'excluded_subjects': {'P01': {'reason': 'fixture'}},
                'effective_motion': {'review_status': 'confirmed', 'subjects': {'P01': {}, 'P02': {}}}})
            with patch.object(data, 'load_trial', side_effect=AssertionError('Excluded trial was loaded')):
                with self.assertRaisesRegex(ValueError, 'excluded subjects'):
                    data.inspect_dataset(root/'data.json', ['P01'])

    def test_near_stationary_threshold_increases_with_training_noise(self):
        train = {s: {'y': np.deg2rad(np.linspace(1, 10000, 1000)), 'label_noise': np.deg2rad(np.ones(1000)),
                     'angle_residual': np.deg2rad(np.tile([-10., 10.], 500))} for s in data.SPEEDS}
        thresholds = data.thresholds(train, self.config)
        self.assertGreater(thresholds['near_stationary_rad_s'], np.deg2rad(5.))
        self.assertAlmostEqual(thresholds['near_stationary_rad_s'],
                               3*thresholds['label_velocity_noise_std_estimate_rad_s'])

    def test_prepared_dataset_reuse_checks_feature_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = dict(self.config, output_root=str(root))
            arrays = {('P02', 'slow', 'train'): tiny_features(20)}
            manifest = {'schema': 1, 'config': config, 'fingerprint': 'fixture', 'code_sha256': data.data_code_hashes(),
                        'units': {'velocity': 'rad/s'}}
            with patch.object(data, 'inspect_dataset', return_value=(arrays, manifest)):
                first = data.prepare_dataset(root/'unused_config.json')
                before = first.read_bytes()
                second = data.prepare_dataset(root/'unused_config.json')
                self.assertEqual(first, second)
                self.assertEqual(before, first.read_bytes())
                (first.parent/'P02/slow/train.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Dataset file changed'):
                    data.prepare_dataset(root/'unused_config.json')

    def test_degree_angle_is_converted_exactly_once_before_differentiation(self):
        kt, et = np.arange(801)/100, np.arange(16001)/2000
        degrees = 90+30*kt+5*kt**2
        raw = np.column_stack([np.sin(2*np.pi*80*et), np.sin(2*np.pi*120*et)])*1e-5
        result, _ = data.extract_segment(kt, degrees, et, raw,
            {'start_time': 1., 'stop_time_exclusive': 7.}, self.config)
        expected = np.deg2rad(30+10*result['time'])
        np.testing.assert_allclose(result['y'], expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(result['angle_residual'], 0, atol=1e-12, rtol=0)

    def test_degree_cache_is_rejected_even_with_current_code_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'manifest.json'
            data.write_json(path, {'schema': 1, 'status': 'complete', 'units': {'velocity': 'deg/s'},
                                  'config': {'target_unit': 'deg/s'}, 'code_sha256': data.data_code_hashes()})
            with self.assertRaisesRegex(ValueError, 'rad/s dataset'):
                data.verify_dataset(path)


class UltraSpeedTrainingTests(unittest.TestCase):
    def test_radian_target_scale_preserves_normalized_training_loss(self):
        config = data.read_json(MODEL_CONFIG)
        self.assertAlmostEqual(config['network']['target_scale_rad_s'], np.deg2rad(100))
        radian = training.SpeedMLP(np.zeros(6), np.ones(6), config['network'])
        degree_network = dict(config['network'], target_scale_rad_s=100.)
        degree = training.SpeedMLP(np.zeros(6), np.ones(6), degree_network)
        degree.load_state_dict(radian.state_dict())
        x = torch.tensor(tiny_features(30)['x'], dtype=torch.float32)
        degree_target = torch.linspace(-100, 100, 30)
        factor = np.pi/180
        torch.testing.assert_close(radian(x), degree(x)*factor)
        radian_loss = torch.mean(((radian(x)-degree_target*factor)/radian.target_scale)**2)
        degree_loss = torch.mean(((degree(x)-degree_target)/degree.target_scale)**2)
        torch.testing.assert_close(radian_loss, degree_loss)
        with self.assertRaisesRegex(ValueError, 'rad/s model metadata'):
            training.predict({'target_unit': 'deg/s'}, x.numpy())

    def test_matched_blocks_are_contiguous_balanced_and_exact_total(self):
        config = data.read_json(ROOT/'configs/ultra_speed_decoding/experiments/training_speed/mixed_matched_slow/mlp.json')
        train = {s: tiny_features(n) for s, n in zip(data.SPEEDS, [101, 150, 200])}
        pools = training.select_pools(train, config, 2)
        self.assertEqual(sum(map(len, pools.values())), 101)
        self.assertLessEqual(max(map(len, pools.values()))-min(map(len, pools.values())), 1)
        for speed, indices in pools.items():
            np.testing.assert_array_equal(np.diff(indices), np.ones(len(indices)-1))
            np.testing.assert_array_equal(indices, training.select_pools(train, config, 2)[speed])
        train['fast'] = tiny_features(10)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            training.select_pools(train, config, 2)

    def test_scaler_is_equal_speed_weighted(self):
        train = {'slow': {'x': np.zeros((10, 6))}, 'fast': {'x': np.ones((100, 6))*10}}
        mean, scale = training.balanced_scaler(train, {'slow': np.arange(10), 'fast': np.arange(100)})
        np.testing.assert_allclose(mean, 5)
        np.testing.assert_allclose(scale, 5)

    def test_synthetic_two_update_fit_is_deterministic_and_keeps_train_scaler(self):
        config = data.read_json(MODEL_CONFIG)
        config['training'].update(updates=2, validation_interval=1)
        train, valid = {'slow': tiny_features()}, {'slow': tiny_features(40)}
        one, history = training.fit_seed(train, valid, config, 3)
        two, _ = training.fit_seed(train, valid, config, 3)
        self.assertEqual([r['step'] for r in history], [1, 2])
        np.testing.assert_allclose(one['x_mean'], train['slow']['x'].mean(axis=0))
        for key in one['state_dict']:
            torch.testing.assert_close(one['state_dict'][key], two['state_dict'][key], rtol=0, atol=0)
        self.assertTrue(np.isfinite(training.predict(one, valid['slow']['x'])).all())

    def test_train_entry_loads_only_train_and_validation(self):
        config = data.read_json(MODEL_CONFIG)
        fake_data = {'subjects': ['P02'], 'excluded_subjects': {}, 'config': data.read_json(DATA_CONFIG),
                     'fingerprint': 'fake', 'scope': {'P02': {}}, 'speed_bins': {'P02': {}}}
        calls = []
        def loader(*args):
            calls.append(args[-1])
            if args[-1] == 'test':
                self.fail('Training opened test archive')
            return tiny_features(40)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root/'dataset.json'
            data.write_json(dataset, fake_data)
            with patch.object(training, 'verify_dataset', return_value=fake_data), \
                    patch.object(training, 'load_features', side_effect=loader):
                run = training.train_subject(MODEL_CONFIG, dataset, 'P02', seeds=[0], updates=2,
                                             pilot=True, output=root/'runs')
            self.assertNotIn('test', calls)
            self.assertEqual(data.read_json(run/'manifest.json')['status'], 'trained_pending_evaluation')
            self.assertFalse((run/'test_metrics.csv').exists())

    def test_overrides_without_pilot_are_rejected_before_reading_data(self):
        with self.assertRaisesRegex(ValueError, 'require --pilot'):
            training.train_subject(MODEL_CONFIG, Path('missing.json'), 'P02', updates=2)


class UltraSpeedEvaluationTests(unittest.TestCase):
    def test_error_differences_do_not_cross_trial_bin_or_gap(self):
        y = np.ones(7)*10
        pred = y+np.array([0, 1, 50, 100, 102, 200, 203])
        time = np.array([0, .02, .04, .06, .08, 1., 1.02])
        groups = np.array([0, 0, 0, 1, 1, 1, 1])
        mask = np.array([True, True, False, True, True, True, True])
        metrics = evaluation.error_metrics(y, pred, time, groups, mask)
        self.assertEqual(metrics['adjacent_pair_count'], 3)
        self.assertAlmostEqual(metrics['error_difference_rms'], np.sqrt((1+4+9)/3))
        near = evaluation.error_metrics(y*0, pred, time, groups, mask, relative=False)
        self.assertIsNone(near['nrmse'])
        self.assertIsNone(near['relative_error_difference_rms'])

    def test_empty_bin_metrics_are_explicitly_missing(self):
        metrics = evaluation.error_metrics(np.ones(2), np.zeros(2), np.array([0, .02]),
                                           np.zeros(2), np.zeros(2, dtype=bool))
        self.assertEqual(metrics['sample_count'], 0)
        self.assertIsNone(metrics['rmse'])

    def test_seed_averaging_precedes_subject_statistics(self):
        rows = []
        for subject in ('P02', 'P03'):
            for seed in (0, 1):
                rows.append(dict(subject=subject, condition='mixed', seed=seed, test_speed='slow', speed_bin='all',
                                 sample_count=10, adjacent_pair_count=9, **{m: seed*2. for m in evaluation.METRICS}))
        summary = evaluation.average_seeds(rows)
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]['rmse'], 1.)
        self.assertEqual(summary[0]['seed_count'], 2)
        np.testing.assert_allclose(evaluation.holm([.01, .04, .03]), [.03, .06, .06])

    def test_incomplete_study_never_loads_test_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'manifest.json'
            data.write_json(path, {'schema': 1, 'pilot': False, 'status': 'training'})
            with patch.object(evaluation, 'load_features', side_effect=AssertionError('Test accessed')):
                with self.assertRaisesRegex(ValueError, 'completely trained'):
                    evaluation.evaluate_study(path)

    def test_metric_export_and_png_smoke_on_synthetic_signals(self):
        config = data.read_json(MODEL_CONFIG)
        config['training'].update(updates=2)
        train = {s: tiny_features(80) for s in data.SPEEDS}
        saved, _ = training.fit_seed(train, train, config, 0)
        bins = {'near_stationary_rad_s': 5., 'low_upper_rad_s': 15., 'medium_upper_rad_s': 30.}
        payload = {'models': [saved]}
        rows, preds, by_seed = evaluation.run_metrics('P02', 'slow', payload, train, bins)
        self.assertEqual(len(rows), 19)
        self.assertEqual(len(preds), 240)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evaluation.write_csv(root/'metrics.csv', rows)
            evaluation.run_figures(root, {'subject': 'P02', 'condition': 'slow'}, payload, train, by_seed, train, 0)
            self.assertEqual(len(list(root.glob('*.png'))), 3)

    def test_full_study_gate_and_export_with_synthetic_checkpoint_fixtures(self):
        """Exercise every subject and condition with synthetic checkpoints."""
        spec, configs = study_spec(ROOT/'configs/ultra_speed_decoding/study.json')
        code = training.training_code_hashes()
        network = next(iter(configs.values()))['config']['network']
        model = training.SpeedMLP(np.zeros(6), np.ones(6), network)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_path = root/'dataset/manifest.json'
            dataset_path.parent.mkdir()
            bins = {'near_stationary_rad_s': 5., 'low_upper_rad_s': 20., 'medium_upper_rad_s': 45.,
                    'fit_scope': 'synthetic_training_fixture', 'label_residual_derivative_rms_rad_s': 1.,
                    'noise_above_stationary_threshold': False}
            prepared = {'schema': 1, 'status': 'complete', 'fingerprint': 'synthetic_test_fixture',
                        'config': data.read_json(DATA_CONFIG), 'subjects': spec['subjects'], 'excluded_subjects': {},
                        'code_sha256': data.data_code_hashes(), 'files': {}, 'units': {'velocity': 'rad/s'},
                        'speed_bins': {s: bins for s in spec['subjects']}, 'scope': {s: {} for s in spec['subjects']}}
            for subject in spec['subjects']:
                for speed in data.SPEEDS:
                    for split in data.SPLITS:
                        relative = f'{subject}/{speed}/{split}.npz'
                        file = dataset_path.parent/relative
                        file.parent.mkdir(parents=True, exist_ok=True)
                        values = tiny_features(20)
                        values['y'] = np.linspace(-80, 80, 20)
                        np.savez_compressed(file, **values)
                        prepared['files'][relative] = data.sha256(file)
            data.write_json(dataset_path, prepared)
            study_path = root/'study/manifest.json'
            study_path.parent.mkdir()
            study = {'schema': 1, 'status': 'trained_pending_evaluation', 'pilot': False, 'target_unit': 'rad/s',
                     'spec': spec, 'training_configs': configs, 'code_sha256': code,
                     'study_config_path': str(ROOT/'configs/ultra_speed_decoding/study.json'),
                     'study_config_sha256': data.sha256(ROOT/'configs/ultra_speed_decoding/study.json'),
                     'dataset_manifest': str(dataset_path), 'dataset_manifest_sha256': data.sha256(dataset_path),
                     'dataset_fingerprint': prepared['fingerprint'], 'jobs': {}}
            for subject in spec['subjects']:
                for condition, entry in configs.items():
                    config = entry['config']
                    run = root/'runs'/subject/condition
                    run.mkdir(parents=True)
                    models = [{'seed': seed, 'target_unit': 'rad/s', 'state_dict': model.state_dict(), 'selected_step': 50,
                               'completed_updates': config['training']['updates'], 'x_mean': [0.]*6,
                               'x_scale': [1.]*6, 'network': network} for seed in spec['seeds']]
                    torch.save({'config': config, 'subject': subject, 'target_unit': 'rad/s', 'dataset_fingerprint': prepared['fingerprint'],
                                'code_sha256': code, 'models': models}, run/'model.pt')
                    training.save_history(run/'selection_history.csv', [{'seed': 0, 'step': 5000}])
                    data.write_json(run/'config.json', config)
                    manifest = {'status': 'trained_pending_evaluation', 'pilot': False, 'subject': subject,
                                'condition': condition, 'target_unit': 'rad/s', 'config': config, 'effective_config_digest': data.digest(config),
                                'completed_seeds': spec['seeds'], 'dataset_manifest_sha256': data.sha256(dataset_path),
                                'dataset_fingerprint': prepared['fingerprint'], 'code_sha256': code,
                                'model_sha256': data.sha256(run/'model.pt'),
                                'history_sha256': data.sha256(run/'selection_history.csv')}
                    data.write_json(run/'manifest.json', manifest)
                    study['jobs'][f'{subject}/{condition}'] = {
                        'status': 'trained', 'subject': subject, 'condition': condition, 'run': str(run),
                        'model_sha256': manifest['model_sha256']}
            data.write_json(study_path, study)
            self.assertEqual(len(evaluation.preflight(study_path)[2]), 84)
            last = next(reversed(study['jobs']))
            study['jobs'][last]['status'] = 'pending'
            data.write_json(study_path, study)
            with patch.object(evaluation, 'load_features', side_effect=AssertionError('Test accessed before final slot checked')):
                with self.assertRaisesRegex(ValueError, 'Missing trained job'):
                    evaluation.evaluate_study(study_path)
            study['jobs'][last]['status'] = 'trained'
            data.write_json(study_path, study)
            def fixture_plots(directory, *args):
                names = ['prediction_slow.png', 'prediction_normal.png', 'prediction_fast.png']
                for name in names:
                    (directory/name).write_bytes(b'synthetic plot fixture')
            def fixture_metrics(directory, *args):
                (directory/'test_metrics.png').write_bytes(b'synthetic metric fixture')
            def fixture_summary(directory, *args):
                for name in ('paired_speed_rmse.png', 'mixed_instantaneous_speed_metrics.png', 'training_test_speed_matrix.png'):
                    (directory/name).write_bytes(b'synthetic summary fixture')
            with patch.object(evaluation, 'run_figures', side_effect=fixture_plots), \
                    patch.object(evaluation, 'metric_figure', side_effect=fixture_metrics), \
                    patch.object(evaluation, 'summary_figures', side_effect=fixture_summary), \
                    patch.object(evaluation, 'REPORT_ROOT', root/'reports'):
                evaluation.evaluate_study(study_path)
                done = data.read_json(study_path)
                self.assertEqual(done['status'], 'evaluated')
                self.assertTrue(Path(done['report_path']).is_file())
                self.assertIn('12 名受试者', Path(done['report_path']).read_text(encoding='utf-8'))
                # A second identical evaluation reuses saved artifacts.
                evaluation.evaluate_study(study_path)


class UltraSpeedEntryTests(unittest.TestCase):
    def test_all_configs_share_training_budget_and_scope(self):
        expected = [f'P{i:02d}' for i in range(2, 14)]
        for path in (ROOT/'configs/ultra_speed_decoding').glob('study*.json'):
            with self.subTest(config=path.name):
                spec, configs = study_spec(path)
                self.assertEqual(spec['subjects'], expected)
                self.assertEqual(len(spec['subjects'])*len(configs)*len(spec['seeds']), 420)
        angle = data.read_json(ROOT/'configs/ultra_angle_decoding/study.json')
        self.assertEqual(angle['subjects'], expected)

    def test_help_works_outside_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            for path, arguments in (
                    (ROOT/'scripts/ultra_speed_decoder.py', ['--help']),
                    (ROOT/'scripts/ultra_speed_decoder.py', ['train', '--help']),
                    (ROOT/'scripts/ultra_speed_raw_sat.py', ['--help']),
                    (ROOT/'scripts/ultra_speed_gtca_losses.py', ['--help']),
                    (ROOT/'scripts/ultra_speed_gtca_ablations.py', ['--help']),
                    (ROOT/'scripts/elbow_cross_dataset.py', ['first-stage', '--help'])):
                result = subprocess.run([sys.executable, str(path), *arguments], cwd=temporary,
                                        capture_output=True, text=True, encoding='utf-8', errors='replace')
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_batch_dry_run_outside_repository(self):
        # Exercise the shared scheduler without a dependency on a one-off launcher.
        args = SimpleNamespace(
            study_config=ROOT/'configs/ultra_speed_decoding/study.json',
            subjects=['P02'], conditions=['slow'], device='cpu', dry_run=True,
            seeds=None, updates=None, pilot=False, check_only=False,
            dataset_manifest=None, resume_study=None,
        )
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            for workers in (6, 2):
                args.workers = workers
                with redirect_stdout(StringIO()) as output:
                    run_manual_batch(args)
                self.assertIn('1 commands; no training/evaluation executed', output.getvalue())
                self.assertIn(f'Maximum parallel training groups: {args.workers}', output.getvalue())
                self.assertIn(str(ROOT/'scripts/ultra_speed_decoder.py'), output.getvalue())
            args.workers = 0
            with self.assertRaisesRegex(ValueError, 'workers must be positive'):
                run_manual_batch(args)

    def test_parallel_scheduler_limits_children_and_keeps_receipts_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = root/'worker.py'
            worker.write_text('''import argparse, json, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--receipt'); p.add_argument('--name'); p.add_argument('--events')
a=p.parse_args(); d=Path(a.events)
(d/(a.name+'_start.json')).write_text(json.dumps(time.perf_counter_ns()))
deadline=time.monotonic()+5
while len(list(d.glob('*_start.json'))) < 2:
    if time.monotonic()>deadline: raise RuntimeError('Children were not parallel')
    time.sleep(.01)
time.sleep(.15)
(d/(a.name+'_end.json')).write_text(json.dumps(time.perf_counter_ns()))
Path(a.receipt).write_text(json.dumps({'run': a.name, 'model_sha256': a.name+'_hash'}))
''', encoding='utf-8')
            record = {'jobs': {str(i): {'status': 'pending'} for i in range(5)}}
            jobs = [(str(i), [sys.executable, str(worker), '--name', str(i), '--events', str(root)]) for i in range(5)]
            execute_training_jobs(jobs, 2, root/'manifest.json', record)
            stored = data.read_json(root/'manifest.json')
            for key, job in stored['jobs'].items():
                self.assertEqual(job['status'], 'trained')
                self.assertEqual(job['run'], key)
                self.assertEqual(job['model_sha256'], key+'_hash')
            events = []
            for file in root.glob('*_start.json'):
                events.append((data.read_json(file), 1))
            for file in root.glob('*_end.json'):
                events.append((data.read_json(file), -1))
            active, peak = 0, 0
            for _, change in sorted(events):
                active += change
                peak = max(peak, active)
            self.assertEqual(peak, 2)
            self.assertEqual(active, 0)

    def test_parallel_failure_stops_other_children_and_preserves_completed_jobs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = root/'worker.py'
            worker.write_text('''import argparse, json, sys, time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--receipt'); p.add_argument('--name')
a=p.parse_args()
if a.name=='fail':
    time.sleep(.6)
    sys.exit(7)
if a.name=='sleep': time.sleep(30)
Path(a.receipt).write_text(json.dumps({'run': a.name, 'model_sha256': 'hash'}))
''', encoding='utf-8')
            record = {'jobs': {s: {'status': 'pending'} for s in ('success', 'fail', 'sleep')}}
            jobs = [(key, [sys.executable, str(worker), '--name', key]) for key in record['jobs']]
            children = []
            popen = subprocess.Popen
            def track(*args, **kwargs):
                process = popen(*args, **kwargs)
                children.append(process)
                return process
            start = time.monotonic()
            with patch('src.ultra_speed_decoding.cli.subprocess.Popen', side_effect=track):
                with self.assertRaises(subprocess.CalledProcessError):
                    execute_training_jobs(jobs, 2, root/'manifest.json', record)
            self.assertLess(time.monotonic()-start, 10)
            self.assertTrue(all(p.poll() is not None for p in children))
            self.assertEqual(data.read_json(root/'manifest.json')['jobs']['success']['status'], 'trained')
            self.assertEqual(record['jobs']['sleep']['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
