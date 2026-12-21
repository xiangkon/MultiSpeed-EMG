"""Evaluate ordinary CNN-LSTM training with low-pass filtered angle targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from collections import defaultdict
import multiprocessing
from pathlib import Path

from .additional_models import code_hashes, load_model_features, predict, torch
from src.preprocessing.emg import sha256
from .data import ROOT, SPEEDS, SPLITS, configured_path, load_features, read_json, write_json
from .evaluation import error_metrics, write_csv
from .lowpass_labels import export_angles, filtered_velocity, read_angles
from .raw_ablation import baseline_context, fit, historical_predictions
from .raw_ablation_evaluation import bootstrap_interval
from .training import new_run

import numpy as np
import scipy


def fit_job(dataset_path, data, angle_path, angle_manifest, subject, config, seeds, device):
    condition = config['condition']
    inputs = {}
    for speed in config['training_speeds']:
        angles = read_angles(angle_path.parent, angle_manifest, data, subject, speed)
        inputs[speed] = {}
        for split in ('train', 'validation'):
            series = load_model_features(dataset_path, data, subject, speed, split, config)
            y = filtered_velocity(angles[split], series['time'], data, subject, speed, split)
            inputs[speed][split] = {'TD': series['x'], 'y': y}
    entries, logs = fit(inputs, condition, 'TD', config, seeds, device, None)
    models = [{**v, 'model': 'cnn_lstm', 'target_unit': 'rad/s', 'network': config['network']} for v in entries]
    cutoff_hz = angle_manifest['filter']['cutoff_hz']
    label = angle_manifest.get('target_name', f'lowpass{cutoff_hz:g}hz')
    return models, [dict(row, subject=subject, model=label) for row in logs]


def train_job(run, dataset_path, data, angle_path, angle_manifest, subject, config, seeds, device):
    models, logs = fit_job(dataset_path, data, angle_path, angle_manifest, subject, config, seeds, device)
    checkpoint = run/'checkpoints'/subject/config['condition']/'model.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=False)
    torch.save({'models': models, 'config': config, 'angle_manifest_sha256': sha256(angle_path)}, checkpoint)
    return sha256(checkpoint), logs


def evaluate(run, dataset_path, data, angle_path, angle_manifest, configs, baseline, statistics):
    scores, predictions = [], []
    seeds = configs['mixed']['training']['seeds']
    for subject in data['subjects']:
        test = {}
        for speed in SPEEDS:
            original = load_model_features(dataset_path, data, subject, speed, 'test', configs['mixed'])
            angles = read_angles(angle_path.parent, angle_manifest, data, subject, speed)
            y = filtered_velocity(angles['test'], original['time'], data, subject, speed, 'test')
            test[speed] = dict(original, filtered=y)
        for condition, config in configs.items():
            checkpoint = run/'checkpoints'/subject/condition/'model.pt'
            saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
            if saved['config'] != config or saved['angle_manifest_sha256'] != sha256(angle_path):
                raise ValueError(f'Checkpoint provenance differs: {checkpoint}')
            entries = {entry['seed']: entry for entry in saved['models']}
            if set(entries) != set(seeds) or len(saved['models']) != len(seeds):
                raise ValueError(f'Checkpoint seed inventory differs: {checkpoint}')
            for seed in seeds:
                mode = 'mixed' if condition == 'mixed' else 'single'
                for speed in config['training_speeds']:
                    v = test[speed]
                    pred_original = baseline[subject, condition, seed, speed]
                    pred_filtered = predict(entries[seed], v['x'])
                    predictions.extend(dict(subject=subject, condition=mode, seed=seed, test_speed=speed,
                                            time_s=t, original_target_rad_s=a, filtered_target_rad_s=b,
                                            original_model_rad_s=p, filtered_model_rad_s=q)
                                       for t, a, b, p, q in zip(v['time'], v['y'], v['filtered'],
                                                                pred_original, pred_filtered))
        print(f'Evaluated {subject}', flush=True)
    write_csv(run/'predictions.csv', predictions)
    by_seed = defaultdict(list)
    for row in predictions:
        by_seed[row['subject'], row['condition'], row['seed']].append(row)
    for (subject, condition, seed), entries in by_seed.items():
        for scope in (*SPEEDS, 'pooled'):
            rows = entries if scope == 'pooled' else [r for r in entries if r['test_speed'] == scope]
            def column(key):
                return np.array([v[key] for v in rows])
            for reference in ('original', 'filtered'):
                actual = column(f'{reference}_target_rad_s')
                for model in ('original', 'filtered'):
                    metrics = error_metrics(actual, column(f'{model}_model_rad_s'), column('time_s'),
                                            column('test_speed'), np.ones(len(rows), dtype=bool))
                    scores.append(dict(subject=subject, training_condition=condition, seed=seed, scope=scope,
                                       reference=reference, model=model, **metrics))
    write_csv(run/'seed_metrics.csv', scores)
    summarize(run, scores, data['subjects'], seeds, statistics, angle_manifest['filter']['cutoff_hz'],
              angle_manifest.get('target_name'))


def summarize(run, scores, subjects, seeds, statistics, cutoff_hz, target_name=None):
    groups = defaultdict(dict)
    fields = ('target_rms', 'rmse', 'nrmse')
    for row in scores:
        key = tuple(row[k] for k in ('subject', 'training_condition', 'scope', 'reference', 'model'))
        if row['seed'] in groups[key]:
            raise ValueError(f'Duplicate evaluation seed: {key}')
        groups[key][row['seed']] = row
    means = {}
    for key, rows in groups.items():
        if set(rows) != set(seeds):
            raise ValueError(f'Incomplete evaluation seed set: {key}')
        means[key] = {field: float(np.mean([r[field] for r in rows.values()])) for field in fields}
    keys = ('subject', 'training_condition', 'scope', 'reference', 'model')
    write_csv(run/'subject_metrics.csv', [dict(zip(keys, key), **value) for key, value in means.items()])
    label = target_name or f'{cutoff_hz:g} Hz'
    report = [f'# ULTra-MoCap {label} 低通标签对照', '',
              '参考标签与模型训练标签分开记录，两个模型均在同一组冻结测试窗口上评价。',
              f'按受试者等权汇总，每人先平均五个种子的指标。正差表示 {label} 模型的 RMSE 较小。', '',
              f'| 训练条件 | 范围 | 参考标签 | 目标 RMS | 原模型 RMSE | {label} 模型 RMSE | '
              f'RMSE 改善量和 95% CI | 原模型 NRMSE | {label} 模型 NRMSE |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    comparisons = []
    for condition in ('single', 'mixed'):
        for scope in (*SPEEDS, 'pooled'):
            for reference in ('original', 'filtered'):
                def values(model, field):
                    return np.array([means[subject, condition, scope, reference, model][field]
                                     for subject in subjects])
                old = values('original', 'rmse')
                new = values('filtered', 'rmse')
                delta = old-new
                low, high = bootstrap_interval(delta, statistics)
                row = dict(condition=condition, scope=scope, reference=reference, n_subjects=len(subjects),
                           reference_rms=values('original', 'target_rms').mean(), original_rmse=old.mean(),
                           filtered_rmse=new.mean(), rmse_improvement=delta.mean(), ci95_low=low, ci95_high=high,
                           original_nrmse=values('original', 'nrmse').mean(),
                           filtered_nrmse=values('filtered', 'nrmse').mean())
                comparisons.append(row)
                report.append(f"| {condition} | {scope} | {reference} | {row['reference_rms']:.3f} | "
                              f"{old.mean():.3f} | {new.mean():.3f} | {delta.mean():.3f} "
                              f"[{low:.3f}, {high:.3f}] | {row['original_nrmse']:.3f} | "
                              f"{row['filtered_nrmse']:.3f} |")
    report.extend(['', '角速度 RMS、RMSE 和区间单位均为 rad/s。NRMSE 以对应参考的真实角速度 RMS 归一化。',
                   '原模型在两套参考上的差异反映换评价标签的影响。同一行的模型差异反映共享参考下的性能变化。'])
    if target_name:
        report.extend(['', '## 各自训练目标下的 RMSE', '',
                       '以下差值同时包含参考标签和训练目标的变化。两套共享参考的对照见上表。', '',
                       '| 训练条件 | 范围 | 基础模型 / Vicon | 新模型 / IMU | RMSE 差值 | 变化率 |',
                       '|---|---|---:|---:|---:|---:|'])
        by_reference = {(row['condition'], row['scope'], row['reference']): row
                        for row in comparisons}
        own_reference = []
        for condition in ('single', 'mixed'):
            for scope in (*SPEEDS, 'pooled'):
                old = by_reference[condition, scope, 'original']['original_rmse']
                new = by_reference[condition, scope, 'filtered']['filtered_rmse']
                delta = old-new
                percent = 100*delta/old
                own_reference.append(dict(condition=condition, scope=scope,
                                          baseline_vicon_rmse=old, imu_model_imu_rmse=new,
                                          rmse_difference=delta, percent_decrease=percent))
                report.append(f'| {condition} | {scope} | {old:.3f} | {new:.3f} | '
                              f'{delta:.3f} | {percent:.1f}% |')
        write_csv(run/'own_reference_rmse.csv', own_reference)
    write_csv(run/'rmse_comparisons.csv', comparisons)
    (run/'report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')


def main(default_config, angle_exporter=export_angles):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=default_config)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--workers', type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='export and verify filtered angle CSVs')
    modes.add_argument('--check', action='store_true', help='also check filtered and frozen target alignment')
    modes.add_argument('--smoke', action='store_true', help='run two updates on the first subject, without saving a run')
    args = parser.parse_args()
    spec = read_json(args.config)
    cutoff_hz = spec['filter']['cutoff_hz']
    if (spec['schema'] != 1 or tuple(spec['conditions']) != (*SPEEDS, 'mixed')
            or cutoff_hz not in (2., 3.)
            or spec['filter'] != dict(cutoff_hz=cutoff_hz, order=4, scope='split_local', phase='zero_phase')):
        raise ValueError('Unexpected filtered-angle experiment configuration')
    workers = spec['workers'] if args.workers is None else args.workers
    if workers < 1:
        parser.error('--workers must be positive')
    baseline_path = configured_path(spec['baseline_study'])
    dataset_path, data, configs = baseline_context(baseline_path)
    angle_path, angles = angle_exporter(spec, dataset_path, data)
    print(f'Filtered angle export: {angle_path.parent} ({len(angles["files"])} CSVs)', flush=True)
    if args.prepare_only:
        return
    if args.check:
        for subject in data['subjects']:
            for speed in SPEEDS:
                series = read_angles(angle_path.parent, angles, data, subject, speed)
                for split in SPLITS:
                    frozen = load_features(dataset_path, data, subject, speed, split)
                    filtered_velocity(series[split], frozen['time'], data, subject, speed, split)
            print(f'Verified frozen window alignment: {subject}', flush=True)
        if angles.get('target_name'):
            historical_predictions(baseline_path, dataset_path, data, configs)
            print('Verified baseline predictions on the same test windows.', flush=True)
        return
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in the active Python environment')
    torch.set_num_threads(1)
    if args.smoke:
        config = configs['mixed']
        budget = dict(config['training'], updates=2)
        fit_job(dataset_path, data, angle_path, angles, data['subjects'][0],
                dict(config, training=budget), [0], device)
        print(f'Two-update smoke passed on {device}.', flush=True)
        return

    baseline = historical_predictions(baseline_path, dataset_path, data, configs)
    seeds = configs['mixed']['training']['seeds']
    run = new_run(configured_path(spec['output_root']), spec['method_version'])
    sources = ['lowpass_study.py', 'lowpass_labels.py', 'raw_ablation.py',
               'raw_ablation_evaluation.py', 'evaluation.py']
    if angles.get('target_name'):
        sources.append('imu_labels.py')
    manifest = dict(status='training', config=spec, config_sha256=sha256(args.config),
                    baseline_study=str(baseline_path), baseline_sha256=sha256(baseline_path),
                    dataset_manifest=str(dataset_path), dataset_sha256=sha256(dataset_path),
                    dataset_fingerprint=data['fingerprint'], subjects=data['subjects'],
                    angle_manifest=str(angle_path), angle_manifest_sha256=sha256(angle_path),
                    completed_jobs={}, device=device, workers=workers, seeds=seeds, training_configs=configs,
                    versions=dict(numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__)),
                    code_sha256={**code_hashes(), **{f'src/ultra_speed_decoding/{name}':
                        sha256(ROOT/'src/ultra_speed_decoding'/name) for name in sources}})
    write_json(run/'manifest.json', manifest)
    print(f'Formal run: {run} ({workers} workers, {len(data["subjects"])*len(configs)*len(seeds)} fits)', flush=True)
    try:
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
        try:
            jobs = {executor.submit(train_job, run, dataset_path, data, angle_path, angles,
                                    subject, configs[condition], seeds, device): f'{subject}/{condition}'
                    for subject in data['subjects'] for condition in spec['conditions']}
            with (run/'training_logs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
                writer = None
                for future in as_completed(jobs):
                    key = jobs[future]
                    checkpoint_sha256, rows = future.result()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    manifest['completed_jobs'][key] = checkpoint_sha256
                    write_json(run/'manifest.json', manifest)
                    print(f'Completed {key} ({len(seeds)} seeds)', flush=True)
        finally:
            executor.shutdown(cancel_futures=True)
        manifest['status'] = 'evaluating'
        write_json(run/'manifest.json', manifest)
        evaluate(run, dataset_path, data, angle_path, angles, configs, baseline, spec['statistics'])
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        write_json(run/'manifest.json', manifest)
    print(f'Complete: {run}', flush=True)
