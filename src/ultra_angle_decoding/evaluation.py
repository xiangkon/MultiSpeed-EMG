"""Score angle predictions with the original paired speed contrasts."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.data import SPEEDS, read_json, write_json
from src.ultra_speed_decoding.evaluation import BINS, average_seeds, error_metrics, paired_statistics, speed_bin, write_csv
from src.ultra_speed_decoding.training import select_pools
from .models import load_split, predictor, require_cuda


def score_run(models, test, thresholds, subject, condition, representative_seed):
    metrics, predictions, representative = [], [], {}
    for checkpoint in models:
        seed = checkpoint['seed']
        predict = predictor(checkpoint)
        series = []
        base = {'subject': subject, 'condition': condition, 'seed': seed}
        for index, (speed, trial) in enumerate(test.items()):
            angle, velocity, time = (trial[k] for k in ('y', 'velocity', 'time'))
            predicted = predict(trial['x'])
            if predicted.shape != angle.shape or not np.isfinite(predicted).all():
                raise ValueError(f'Invalid angle predictions: {subject}/{condition}/{speed}/{seed}')
            strata = speed_bin(velocity, thresholds)
            groups = np.full(len(time), index)
            series.append((angle, predicted, time, groups, strata))
            base_trial = {**base, 'test_speed': speed}
            for bin_index, label in enumerate(('all', *BINS), start=-1):
                mask = np.ones(len(time), dtype=bool) if bin_index == -1 else strata == bin_index
                metrics.append({**base_trial, 'speed_bin': label,
                                **error_metrics(angle, predicted, time, groups, mask, label != 'near_stationary')})
            predictions.extend({**base_trial, 'time_seconds': float(t), 'speed_bin': BINS[b],
                                'actual_velocity_rad_s': float(v), 'actual_angle_rad': float(a),
                                'predicted_angle_rad': float(p), 'error_rad': float(p-a)}
                               for t, b, v, a, p in zip(time, strata, velocity, angle, predicted))
            if seed == representative_seed:
                representative[speed] = predicted
        angle, predicted, time, groups, strata = (np.concatenate(parts) for parts in zip(*series))
        for index, label in enumerate(BINS):
            metrics.append({**base, 'test_speed': 'pooled', 'speed_bin': label,
                            **error_metrics(angle, predicted, time, groups, strata == index, label != 'near_stationary')})
    return metrics, predictions, average_seeds(metrics), representative


def plot_run(directory, train, test, checkpoint, predictions, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(11, 7), layout='constrained', sharex='col')
    predict = predictor(checkpoint)
    for col, speed in enumerate(SPEEDS):
        ax = axes[0, col]
        if speed in checkpoint['pools']:
            trial = train[speed]
            pool = np.array(checkpoint['pools'][speed])
            ax.plot(trial['time'][pool], trial['y'][pool], color='black', label='Actual')
            ax.plot(trial['time'][pool], predict(trial['x'][pool]), color='#2475ab', label='Predicted')
        else:
            ax.set_axis_off()
        trial = test[speed]
        axes[1, col].plot(trial['time'], trial['y'], color='black', label='Actual')
        axes[1, col].plot(trial['time'], predictions[speed], color='#2475ab', label='Predicted')
        axes[1, col].set_title(f'{speed.title()} test')
        axes[2, col].plot(trial['time'], predictions[speed]-trial['y'], color='#b65136')
        axes[2, col].axhline(0, color='0.5', lw=.7)
        axes[2, col].set_xlabel('Recording time (s)')
    for ax, label in zip(axes[:, 0], ('Train angle (rad)', 'Test angle (rad)', 'Test error (rad)')):
        ax.set_ylabel(label)
    axes[1, -1].legend()
    fig.savefig(directory/'predictions_and_errors.png', dpi=125)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout='constrained')
    for ax, metric, ylabel in zip(axes, ('rmse', 'nrmse'), ('RMSE (rad)', 'NRMSE')):
        rows = [row for row in summary if row['speed_bin'] == 'all']
        ax.bar([row['test_speed'].title() for row in rows],
               [np.nan if row[metric] is None else row[metric] for row in rows])
        ax.set_ylabel(ylabel)
    fig.savefig(directory/'test_metrics.png', dpi=125)
    plt.close(fig)


def write_run(directory, run, train, test, saved, thresholds, seed):
    config = run['config']
    metrics, predictions, summary, representative = score_run(
        saved, test, thresholds, run['subject'], config['condition'], seed)
    tables = {'test_metrics.csv': metrics, 'test_predictions.csv': predictions, 'metrics_summary.csv': summary}
    for name, rows in tables.items():
        write_csv(directory/name, rows)
    checkpoint = next(model for model in saved if model['seed'] == seed)
    plot_run(directory, train, test, checkpoint, representative, summary)
    report = [f"# {run['subject']} / {config['model']} / {config['condition']}", "",
              f"{len(saved)} 个种子平均的测试角度 RMSE。", "", "| 试次 | RMSE (rad) |", "|---|---:|"]
    report.extend(f"| {row['test_speed']} | {row['rmse']:.4f} |"
                  for row in summary if row['speed_bin'] == 'all')
    (directory/'REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    artifacts = (*tables, 'predictions_and_errors.png', 'test_metrics.png', 'REPORT.md')
    run.update(status='evaluated', test_evaluated=True,
               evaluation_files={name: sha256(directory/name) for name in artifacts})
    write_json(directory/'manifest.json', run)
    return summary


def evaluate_study(path):
    from .cli import check_group, frozen_data, read_study, study_spec

    spec, configs = study_spec(read_json(path)['study_config'])
    record = read_study(path, spec, configs)
    if record['status'] not in ('trained_pending_evaluation', 'evaluating', 'evaluated'):
        raise ValueError('Evaluation requires all five models and all training groups')
    runs = {key: check_group(record, key) for key in record['jobs']}
    if record['status'] == 'evaluated':
        for directory, manifest in [(path.parent, record), *runs.values()]:
            if any(sha256(directory/name) != digest for name, digest in manifest['evaluation_files'].items()):
                raise ValueError(f'Evaluation artifacts changed: {directory}')
        print(f'Already evaluated: {path.parent}', flush=True)
        return
    require_cuda()
    torch.set_num_threads(1)
    dataset_path = Path(record['dataset_manifest'])
    data = frozen_data(dataset_path, spec)
    record['status'] = 'evaluating'
    write_json(path, record)
    metrics, statistics, differences, matrices = [], [], [], []
    for model in spec['models']:
        model_summary = []
        for subject in spec['subjects']:
            options = configs[f'{model}/mixed']['config']
            train, test = ({speed: load_split(dataset_path, data, subject, speed, split, options)
                            for speed in SPEEDS} for split in ('train', 'test'))
            for condition in spec['conditions']:
                directory, run = runs[f'{subject}/{model}/{condition}']
                config = run['config']
                saved = torch.load(directory/'model.pt', map_location='cpu', weights_only=True)
                if (saved['target_unit'] != 'rad' or saved['subject'] != subject or saved['config'] != config
                        or saved['dataset_fingerprint'] != data['fingerprint']
                        or [m['seed'] for m in saved['models']] != spec['seeds']):
                    raise ValueError(f'Invalid angle checkpoint: {directory}')
                for checkpoint in saved['models']:
                    pools = select_pools(train, config, checkpoint['seed'])
                    if (checkpoint['pools'] != {speed: ix.tolist() for speed, ix in pools.items()}
                            or checkpoint['model'] != model or checkpoint['target_unit'] != 'rad'
                            or checkpoint['network'] != config['network']):
                        raise ValueError(f'Invalid matched training pool or model: {directory}')
                model_summary.extend(write_run(directory, run, train, test, saved['models'],
                                               data['speed_bins'][subject], spec['representative_seed']))
            print(f'Evaluated {model}/{subject}', flush=True)
        stats, deltas = paired_statistics(model_summary, spec)
        metrics.extend({'model': model, **row} for row in model_summary)
        statistics.extend({'model': model, **row} for row in stats)
        differences.extend({'model': model, **row} for row in deltas)
        for condition in (*SPEEDS, 'mixed'):
            for speed in SPEEDS:
                rows = [row for row in model_summary if row['condition'] == condition
                        and row['test_speed'] == speed and row['speed_bin'] == 'all']
                matrices.append({'model': model, 'condition': condition, 'test_speed': speed,
                                 **{metric: float(np.mean(values)) if (values := [r[metric] for r in rows
                                                                                if r[metric] is not None]) else None
                                    for metric in ('rmse', 'nrmse', 'error_std')}})
    artifacts = {'metrics_summary.csv': metrics, 'paired_statistics.csv': statistics,
                 'subject_differences.csv': differences, 'h1_performance_matrices.csv': matrices}
    for name, rows in artifacts.items():
        if rows:
            write_csv(path.parent/name, rows)
    report = ['# ULTra 跨速度肘角度解码假设验证', '',
              '正差对应原假设方向。H1 的单位为 rad，H2 的两项指标无量纲。', '',
              '| 模型 | 主检验 | 配对人数 | 平均差 | 95% CI | Holm p | 支持预设方向 |',
              '|---|---|---:|---:|---|---:|---|']
    labels = {'H1_low_RMSE_mixed_minus_single': 'H1 Slow RMSE',
              'H2_low_minus_high_NRMSE': 'H2 NRMSE',
              'H2_low_minus_high_relative_Je': 'H2 相对误差差分 RMS'}
    for row in statistics:
        if row['family'] != 'core':
            continue
        fields = ['—', '—', '—', '样本不足']
        if row['p_holm'] is not None:
            supported = row['mean_difference'] > 0 and row['p_holm'] < .05
            fields = [f"{row['mean_difference']:+.4f}", f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]",
                      f"{row['p_holm']:.4g}", '支持' if supported else '证据不足']
        report.append('| ' + ' | '.join([row['model'], labels[row['test']], str(row['n_subjects']), *fields]) + ' |')
    (path.parent/'REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    file_hashes = {name: sha256(path.parent/name) for name, rows in artifacts.items() if rows}
    file_hashes['REPORT.md'] = sha256(path.parent/'REPORT.md')
    record.update(status='evaluated', evaluated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  evaluation_files=file_hashes)
    write_json(path, record)
    print(f'Angle hypothesis results: {path.parent}', flush=True)
