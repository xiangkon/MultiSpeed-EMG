"""Complete-study test release, subject-level paired statistics and PNG outputs."""
import csv
from datetime import datetime
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import wilcoxon
import torch

from src.preprocessing.emg import sha256
from .cohort import LEGACY_SUBJECTS, SUBJECTS
from .data import ROOT, SPEEDS, digest, load_features, read_json, verify_dataset, write_json
from .training import predict, training_code_hashes

BINS = ('near_stationary', 'low', 'medium', 'high')
METRICS = ('rmse', 'nrmse', 'error_std', 'bias', 'error_difference_rms',
           'relative_error_difference_rms', 'target_rms')
REPORT_ROOT = ROOT/'docs/report'


def speed_bin(values, thresholds):
    return np.digitize(np.abs(values), [thresholds['near_stationary_rad_s'],
                       thresholds['low_upper_rad_s'], thresholds['medium_upper_rad_s']], right=True)


def error_metrics(actual, predicted, time, groups, mask, relative=True, stride=.02):
    actual, predicted, time, groups, mask = map(np.asarray, (actual, predicted, time, groups, mask))
    count = int(mask.sum())
    result = {'sample_count': count, 'adjacent_pair_count': 0, **{k: None for k in METRICS}}
    if count == 0:
        return result
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite predictions or targets')
    error = predicted-actual
    selected = error[mask]
    rmse = float(np.sqrt(np.mean(selected**2)))
    rms = float(np.sqrt(np.mean(actual[mask]**2)))
    pairs = mask[1:] & mask[:-1] & (groups[1:] == groups[:-1]) & np.isclose(np.diff(time), stride, atol=1e-8, rtol=0)
    je = float(np.sqrt(np.mean(np.diff(error)[pairs]**2))) if pairs.any() else None
    result.update(rmse=rmse, nrmse=rmse/rms if relative and rms > 1e-8 else None,
                  error_std=float(np.std(selected)), bias=float(np.mean(selected)), target_rms=rms,
                  adjacent_pair_count=int(pairs.sum()), error_difference_rms=je,
                  relative_error_difference_rms=je/rms if relative and rms > 1e-8 and je is not None else None)
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError('Refusing to save an empty result table')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_seeds(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('subject', 'condition', 'test_speed', 'speed_bin'))
        groups.setdefault(key, []).append(row)
    result = []
    for (subject, condition, test_speed, bin_name), entries in groups.items():
        base = dict(subject=subject, condition=condition, test_speed=test_speed, speed_bin=bin_name,
                    seed_count=len(entries), sample_count=entries[0]['sample_count'],
                    adjacent_pair_count=entries[0]['adjacent_pair_count'])
        for name in METRICS:
            valid = [r[name] for r in entries if r[name] is not None]
            base[name] = float(np.mean(valid)) if len(valid) == len(entries) else None
        result.append(base)
    return result


def holm(pvalues):
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    previous = 0.
    for rank, index in enumerate(order):
        previous = min(1., max(previous, (len(values)-rank)*values[index]))
        adjusted[index] = previous
    return adjusted.tolist()


def paired_statistics(summary, spec):
    lookup = {(r['subject'], r['condition'], r['test_speed'], r['speed_bin']): r for r in summary}
    tests = [
        ('core', 'H1_low_RMSE_mixed_minus_single', ('mixed', 'slow', 'all'), ('slow', 'slow', 'all'), 'rmse'),
        ('core', 'H2_low_minus_high_NRMSE', ('mixed', 'pooled', 'low'), ('mixed', 'pooled', 'high'), 'nrmse'),
        ('core', 'H2_low_minus_high_relative_Je', ('mixed', 'pooled', 'low'), ('mixed', 'pooled', 'high'), 'relative_error_difference_rms'),
    ]
    for speed in ('normal', 'fast'):
        tests.append(('secondary', f'{speed}_RMSE_mixed_minus_single', ('mixed', speed, 'all'), (speed, speed, 'all'), 'rmse'))
    for speed in SPEEDS:
        tests.append(('secondary', f'{speed}_RMSE_matched_minus_single', (f'mixed_matched_{speed}', speed, 'all'), (speed, speed, 'all'), 'rmse'))
    rows, differences = [], []
    rng = np.random.default_rng(spec['statistics_seed'])
    for family, name, left, right, metric in tests:
        values, subjects, excluded = [], [], []
        for subject in spec['subjects']:
            a, b = lookup.get((subject, *left)), lookup.get((subject, *right))
            if a is None or b is None or a[metric] is None or b[metric] is None:
                excluded.append(subject)
                continue
            difference = a[metric]-b[metric]
            values.append(difference)
            subjects.append(subject)
            differences.append({'test': name, 'subject': subject, 'metric': metric,
                                'left': a[metric], 'right': b[metric], 'difference': difference})
        delta = np.asarray(values)
        if len(delta) < 2:
            rows.append({'family': family, 'test': name, 'metric': metric, 'n_subjects': len(delta),
                         'mean_difference': None, 'ci95_low': None, 'ci95_high': None,
                         'paired_dz': None, 'p_two_sided': None, 'p_holm': None,
                         'positive_subjects': int((delta > 0).sum()), 'excluded_subjects': ','.join(excluded)})
            continue
        pvalue = 1. if np.all(delta == 0) else float(wilcoxon(delta, zero_method='wilcox', alternative='two-sided', method='auto').pvalue)
        means = np.mean(rng.choice(delta, size=(spec['bootstrap_resamples'], len(delta)), replace=True), axis=1)
        lo, hi = np.quantile(means, [.025, .975])
        sd = float(np.std(delta, ddof=1))
        rows.append({'family': family, 'test': name, 'metric': metric, 'n_subjects': len(delta),
                     'mean_difference': float(np.mean(delta)), 'ci95_low': float(lo), 'ci95_high': float(hi),
                     'paired_dz': float(np.mean(delta)/sd) if sd > 1e-12 else None,
                     'p_two_sided': pvalue, 'p_holm': None,
                     'positive_subjects': int((delta > 0).sum()), 'excluded_subjects': ','.join(excluded)})
    for family in ('core', 'secondary'):
        valid = [r for r in rows if r['family'] == family and r['p_two_sided'] is not None]
        for row, pvalue in zip(valid, holm([r['p_two_sided'] for r in valid])):
            row['p_holm'] = pvalue
    return rows, differences


def preflight(study_path):
    """This function must succeed for EVERY job before any test NPZ is opened."""
    study_path = Path(study_path).resolve()
    study = read_json(study_path)
    if study.get('pilot') or study['status'] not in ('trained_pending_evaluation', 'evaluating', 'evaluation_failed', 'evaluated'):
        raise ValueError('Only a completely trained formal study can be evaluated')
    if study.get('target_unit') != 'rad/s':
        raise ValueError('Expected a rad/s study; cannot mix degree and radian runs')
    if study.get('evaluation_code_sha256') not in (None, sha256(Path(__file__))):
        raise ValueError('Existing evaluation used another implementation; preserve its results')
    from .cli import study_spec
    spec, configs = study_spec(study['study_config_path'])
    if (sha256(study['study_config_path']) != study['study_config_sha256'] or spec != study['spec']
            or configs != study['training_configs'] or study['code_sha256'] != training_code_hashes()):
        raise ValueError('Study config or training implementation changed')
    required_conditions = {*SPEEDS, 'mixed', *(f'mixed_matched_{s}' for s in SPEEDS)}
    if (set(configs) != required_conditions or spec['seeds'] != [0, 1, 2, 3, 4]
            or sorted(spec['subjects']) not in (SUBJECTS, LEGACY_SUBJECTS)):
        raise ValueError('Formal study requires a complete cohort, seven conditions, and five seeds')
    expected_jobs = {f'{s}/{c}' for s in spec['subjects'] for c in configs}
    if set(study['jobs']) != expected_jobs:
        raise ValueError('Study job inventory is incomplete')
    dataset_path = Path(study['dataset_manifest'])
    if sha256(dataset_path) != study['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest changed')
    data = verify_dataset(dataset_path)
    if (data['fingerprint'] != study['dataset_fingerprint'] or sorted(data['subjects']) != sorted(spec['subjects'])
            or any(s in data['excluded_subjects'] for s in spec['subjects'])):
        raise ValueError('Dataset scope/fingerprint differs from study')
    runs = []
    for key in sorted(expected_jobs):
        job = study['jobs'][key]
        if job['status'] != 'trained':
            raise ValueError(f'Missing trained job: {key}; no test evaluation started')
        run = Path(job['run'])
        manifest = read_json(run/'manifest.json')
        expected = configs[job['condition']]['config']
        if (key != f'{job["subject"]}/{job["condition"]}'
                or manifest['status'] not in ('trained_pending_evaluation', 'evaluated')
                or manifest['pilot'] or manifest['subject'] != job['subject']
                or manifest.get('target_unit') != 'rad/s'
                or manifest['condition'] != job['condition'] or manifest['config'] != expected
                or manifest['effective_config_digest'] != digest(expected)
                or manifest['completed_seeds'] != spec['seeds']
                or manifest['dataset_manifest_sha256'] != study['dataset_manifest_sha256']
                or manifest['dataset_fingerprint'] != study['dataset_fingerprint']
                or manifest['code_sha256'] != study['code_sha256']
                or sha256(run/'model.pt') != manifest['model_sha256']
                or manifest['model_sha256'] != job['model_sha256']
                or sha256(run/'selection_history.csv') != manifest['history_sha256']
                or read_json(run/'config.json') != expected
                or manifest.get('evaluation_code_sha256') not in (None, sha256(Path(__file__)))):
            raise ValueError(f'Run provenance/status mismatch: {key}')
        saved = torch.load(run/'model.pt', map_location='cpu', weights_only=True)
        if manifest['status'] == 'evaluated':
            for relative, expected_hash in manifest['evaluation_files'].items():
                if sha256(run/relative) != expected_hash:
                    raise ValueError(f'Saved run evaluation changed: {key}/{relative}')
        if (saved['config'] != expected or saved['subject'] != job['subject']
                or saved.get('target_unit') != 'rad/s'
                or saved['dataset_fingerprint'] != data['fingerprint']
                or saved['code_sha256'] != study['code_sha256']
                or [m['seed'] for m in saved['models']] != spec['seeds']
                or any(m.get('target_unit') != 'rad/s' or m['completed_updates'] != expected['training']['updates']
                       or not 1 <= m['selected_step'] <= m['completed_updates'] for m in saved['models'])):
            raise ValueError(f'Model metadata mismatch: {key}')
        runs.append((run, manifest, saved))
    return study, data, runs


def run_metrics(subject, condition, saved, test, thresholds):
    rows, predictions, by_seed = [], [], {}
    for model in saved['models']:
        seed = model['seed']
        by_seed[seed] = {}
        actual, predicted, time, groups, categories = [], [], [], [], []
        for i, speed in enumerate(SPEEDS):
            trial = test[speed]
            pred = predict(model, trial['x'])
            bins = speed_bin(trial['y'], thresholds)
            by_seed[seed][speed] = pred
            group = np.full(len(pred), i)
            for label in ('all', *BINS):
                mask = np.ones(len(pred), dtype=bool) if label == 'all' else bins == BINS.index(label)
                rows.append({'subject': subject, 'condition': condition, 'seed': seed,
                             'test_speed': speed, 'speed_bin': label,
                             **error_metrics(trial['y'], pred, trial['time'], group, mask, label != 'near_stationary')})
            for t, y, p, category in zip(trial['time'], trial['y'], pred, bins):
                predictions.append({'subject': subject, 'condition': condition, 'seed': seed, 'test_speed': speed,
                                    'time_seconds': float(t), 'speed_bin': BINS[category],
                                    'actual_rad_s': float(y), 'predicted_rad_s': float(p), 'error_rad_s': float(p-y)})
            actual.append(trial['y']); predicted.append(pred); time.append(trial['time'])
            groups.append(group); categories.append(bins)
        y, p, t, g, b = map(np.concatenate, (actual, predicted, time, groups, categories))
        for i, label in enumerate(BINS):
            rows.append({'subject': subject, 'condition': condition, 'seed': seed,
                         'test_speed': 'pooled', 'speed_bin': label,
                         **error_metrics(y, p, t, g, b == i, label != 'near_stationary')})
    return rows, predictions, by_seed


def run_figures(run, manifest, saved, test, test_predictions, train, representative):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model = next(m for m in saved['models'] if m['seed'] == representative)
    for speed in SPEEDS:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
        for ax, title, trial, prediction in (
                (axes[0], 'Training segment (example only)', train[speed], predict(model, train[speed]['x'])),
                (axes[1], 'Test segment', test[speed], test_predictions[representative][speed])):
            ax.plot(trial['time'], trial['y'], label='Actual', linewidth=1)
            ax.plot(trial['time'], prediction, label='Predicted', linewidth=1)
            ax.set(title=title, ylabel='Velocity (rad/s)', xlabel='Recording time (s)')
            ax.legend()
        axes[2].plot(test[speed]['time'], test_predictions[representative][speed]-test[speed]['y'], linewidth=1)
        axes[2].axhline(0, color='grey', linewidth=.7)
        axes[2].set(title='Test error', ylabel='Error (rad/s)', xlabel='Recording time (s)')
        fig.suptitle(f'{manifest["subject"]} / {manifest["condition"]} / {speed} / seed {representative}')
        fig.savefig(run/f'prediction_{speed}.png', dpi=160)
        plt.close(fig)


def metric_figure(run, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
    for ax, metric in zip(axes, ('rmse', 'nrmse', 'error_std')):
        rows = [next(r for r in summary if r['test_speed'] == s and r['speed_bin'] == 'all') for s in SPEEDS]
        ax.bar(SPEEDS, [np.nan if r[metric] is None else r[metric] for r in rows])
        ax.set(title=metric, xlabel='Test trial speed')
        if metric != 'nrmse':
            ax.set_ylabel('rad/s')
    fig.savefig(run/'test_metrics.png', dpi=160)
    plt.close(fig)


def summary_figures(directory, summary, spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    index = {(r['subject'], r['condition'], r['test_speed'], r['speed_bin']): r for r in summary}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, speed in zip(axes, SPEEDS):
        for subject in spec['subjects']:
            rows = [index[(subject, c, speed, 'all')] for c in (speed, 'mixed')]
            ax.plot([0, 1], [r['rmse'] for r in rows], '-o', alpha=.65, linewidth=1)
        ax.set(xticks=[0, 1], xticklabels=['Single speed', 'Mixed'], ylabel='Test RMSE (rad/s)', title=speed)
    fig.savefig(directory/'paired_speed_rmse.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, metric in zip(axes.flat, METRICS[:6]):
        for subject in spec['subjects']:
            values = [index[(subject, 'mixed', 'pooled', b)][metric] for b in BINS]
            ax.plot(np.arange(4), [np.nan if v is None else v for v in values], '-o', alpha=.5, linewidth=1)
        ax.set(xticks=np.arange(4), xticklabels=BINS, title=metric)
        ax.tick_params(axis='x', labelrotation=25)
    fig.savefig(directory/'mixed_instantaneous_speed_metrics.png', dpi=160)
    plt.close(fig)
    matrix = np.empty((4, 3))
    conditions = [*SPEEDS, 'mixed']
    for i, condition in enumerate(conditions):
        for j, speed in enumerate(SPEEDS):
            matrix[i, j] = np.mean([index[(s, condition, speed, 'all')]['rmse'] for s in spec['subjects']])
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    im = ax.imshow(matrix, aspect='auto')
    ax.set(xticks=range(3), xticklabels=SPEEDS, yticks=range(4), yticklabels=conditions,
           xlabel='Test trial speed', ylabel='Training condition', title='Subject-mean RMSE (rad/s)')
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', color='white')
    fig.colorbar(im, ax=ax)
    fig.savefig(directory/'training_test_speed_matrix.png', dpi=160)
    plt.close(fig)


def evaluate_study(study_path):
    study_path = Path(study_path).resolve()
    study, data, runs = preflight(study_path)
    code_hash = sha256(Path(__file__))
    if study['status'] == 'evaluated':
        if study.get('evaluation_code_sha256') != code_hash:
            raise ValueError('Already evaluated with another implementation; preserve historical evaluation')
        for relative, expected in study['evaluation_files'].items():
            if sha256(study_path.parent/relative) != expected:
                raise ValueError('Saved evaluation output changed')
        for absolute, expected in study['report_artifacts'].items():
            if sha256(Path(absolute)) != expected:
                raise ValueError('Saved report or figure changed')
        print(f'Complete evaluation already exists: {study_path.parent}', flush=True)
        return
    study.update(status='evaluating', evaluation_started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                 evaluation_code_sha256=code_hash)
    write_json(study_path, study)
    dataset_path = Path(study['dataset_manifest'])
    report_path = REPORT_ROOT/f'ULTra跨速度肌电解码假设验证_{study_path.parent.name}.md'
    figure_directory = REPORT_ROOT/'figures'/f'ultra_speed_{study_path.parent.name}'
    summary, sample_sources = [], []
    try:
        for subject in study['spec']['subjects']:
            # Only reached once ALL formal training artifacts pass preflight.
            test = {s: load_features(dataset_path, data, subject, s, 'test') for s in SPEEDS}
            train = {s: load_features(dataset_path, data, subject, s, 'train') for s in SPEEDS}
            bins = data['speed_bins'][subject]
            for speed in SPEEDS:
                labels = speed_bin(test[speed]['y'], bins)
                for i, label in enumerate(BINS):
                    sample_sources.append({'subject': subject, 'test_speed': speed, 'speed_bin': label,
                                           'sample_count': int((labels == i).sum()), **bins})
            for run, manifest, saved in runs:
                if manifest['subject'] != subject:
                    continue
                rows, predictions, by_seed = run_metrics(subject, manifest['condition'], saved, test, bins)
                average = average_seeds(rows)
                summary.extend(average)
                write_csv(run/'test_metrics.csv', rows)
                write_csv(run/'metrics_summary.csv', average)
                write_csv(run/'test_predictions.csv', predictions)
                run_figures(run, manifest, saved, test, by_seed, train, study['spec']['representative_seed'])
                metric_figure(run, average)
                manifest.update(status='evaluated', test_evaluated=True, evaluation_code_sha256=code_hash,
                                evaluation_study=str(study_path))
                output_files = ['test_metrics.csv', 'metrics_summary.csv', 'test_predictions.csv', 'test_metrics.png',
                                *(f'prediction_{s}.png' for s in SPEEDS)]
                manifest['evaluation_files'] = {f: sha256(run/f) for f in output_files}
                write_json(run/'manifest.json', manifest)
                lines = [f'# {subject} / {manifest["condition"]}', '',
                         '全部配对条件训练完成后统一评价；各指标先在受试者内平均五个模型种子。', '',
                         '|测试速度|平均 RMSE (rad/s)|平均 NRMSE|', '|---|---:|---:|']
                for speed in SPEEDS:
                    row = next(r for r in average if r['test_speed'] == speed and r['speed_bin'] == 'all')
                    value = 'NA' if row['nrmse'] is None else f'{row["nrmse"]:.4f}'
                    lines.append(f'|{speed}|{row["rmse"]:.4f}|{value}|')
                lines += ['', '分瞬时速度指标：test_metrics.csv、metrics_summary.csv；预测：test_predictions.csv。',
                          '模型、划分、训练范围与标准化：model.pt、config.json、manifest.json；选择历史：selection_history.csv。',
                          'prediction_*.png 为种子 0 的训练示例、测试预测和测试残差，训练示例不计入测试指标。',
                          f'\n跨运行统计与假设结论：[统一报告]({os.path.relpath(report_path, run).replace(chr(92), "/")})。']
                (run/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
                print(f'Evaluated {subject}/{manifest["condition"]}', flush=True)
        statistics, differences = paired_statistics(summary, study['spec'])
        directory = study_path.parent
        write_csv(directory/'metrics_summary.csv', summary)
        write_csv(directory/'paired_statistics.csv', statistics)
        write_csv(directory/'subject_differences.csv', differences)
        write_csv(directory/'test_speed_bin_sources.csv', sample_sources)
        figure_directory.mkdir(parents=True, exist_ok=True)
        summary_figures(figure_directory, summary, study['spec'])
        lines = ['# ULTra 跨速度 MLP 统一评价', '', '角速度与绝对误差单位为 rad/s，MSE 单位为 (rad/s)²；相对指标无量纲。', '',
                 f'{len(study["spec"]["subjects"])} 名受试者、七个训练条件、五个配对种子。统计单位为受试者。'
                 '各运行的原始指标与模型由运行索引引用。', '',
                 f'[运行索引]({os.path.relpath(study_path, report_path.parent).replace(chr(92), "/")})；'
                 f'[受试者指标汇总]({os.path.relpath(directory/"metrics_summary.csv", report_path.parent).replace(chr(92), "/")})。', '',
                 '|比较|人数|平均差值|95% CI|Holm p|方向性结论|', '|---|---:|---:|---|---:|---|']
        for row in statistics:
            valid = row['mean_difference'] is not None
            supported = valid and row['mean_difference'] > 0 and row['p_holm'] < .05
            mean = f'{row["mean_difference"]:.4f}' if valid else 'NA'
            ci = f'[{row["ci95_low"]:.4f}, {row["ci95_high"]:.4f}]' if valid else 'NA'
            p = f'{row["p_holm"]:.4g}' if valid else 'NA'
            lines.append(f'|{row["test"]}|{row["n_subjects"]}|{mean}|{ci}|{p}|'
                         + ('差值为正且显著' if supported else '未获得差值为正且显著的证据') + '|')
        core = {r['test']: r for r in statistics if r['family'] == 'core'}
        support = lambda r: r['mean_difference'] is not None and r['mean_difference'] > 0 and r['p_holm'] < .05
        h1 = support(core['H1_low_RMSE_mixed_minus_single'])
        h2_precision = support(core['H2_low_minus_high_NRMSE'])
        h2_variation = support(core['H2_low_minus_high_relative_Je'])
        lines += ['', f'H1：{"获得支持" if h1 else "证据不足"}。',
                  f'H2：低速相对精度比较{"获得支持" if h2_precision else "证据不足"}；'
                  f'低速相对误差波动比较{"获得支持" if h2_variation else "证据不足"}。', '',
                  'H2 的相对指标须结合 mixed_instantaneous_speed_metrics.png 中的绝对误差/波动、'
                  'test_speed_bin_sources.csv 的区间来源与训练噪声诊断解释；不据此推断在线控制精度。', '',
                  'metrics_summary.csv 保存五种子受试者内均值，paired_statistics.csv 保存配对 Wilcoxon、'
                  '配对 dz、受试者 bootstrap CI 和分族 Holm 校正；subject_differences.csv 保存逐人差值。']
        flagged = [s for s in study['spec']['subjects'] if data['speed_bins'][s]['noise_above_stationary_threshold']]
        if flagged:
            lines += ['', '训练角度残差导数 RMS 超过各自生效近静止阈值的受试者：' + '、'.join(flagged) + '。近静止分层应结合此诊断解释。']
        figure_names = ['paired_speed_rmse.png', 'mixed_instantaneous_speed_metrics.png', 'training_test_speed_matrix.png']
        for name in figure_names:
            lines += ['', f'![{name}]({os.path.relpath(figure_directory/name, report_path.parent).replace(chr(92), "/")})']
        report_path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        files = ['metrics_summary.csv', 'paired_statistics.csv', 'subject_differences.csv',
                 'test_speed_bin_sources.csv']
        study.update(status='evaluated', evaluated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                     evaluation_files={f: sha256(directory/f) for f in files}, report_path=str(report_path),
                     report_artifacts={str(p): sha256(p) for p in [report_path, *(figure_directory/f for f in figure_names)]})
        write_json(study_path, study)
    except BaseException as exc:
        study.update(status='evaluation_failed', evaluation_error=f'{type(exc).__name__}: {exc}')
        write_json(study_path, study)
        raise
    print(f'Unified evaluation: {study_path.parent}', flush=True)
    print(f'Report: {report_path}', flush=True)
