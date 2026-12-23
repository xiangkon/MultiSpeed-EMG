"""Evaluate saved Ridge and CNN-LSTM batches under the original ULTra protocol."""
import csv
from datetime import datetime
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from src.preprocessing.emg import sha256
from . import additional_models, control_models, previous_sources
from .additional_models import CONDITIONS
from .cli import study_code_hashes, study_spec
from .data import ROOT, SPEEDS, digest, read_json, verify_dataset, write_json
from .evaluation import BINS, average_seeds, error_metrics, metric_figure, paired_statistics, speed_bin, write_csv

H1_METRICS = ('rmse', 'nrmse', 'error_std', 'r2', 'pearson_r')
MODELS = (*additional_models.MODELS, *control_models.MODELS)
_CONTROL_SOURCE = 'src/ultra_speed_decoding/control_models.py'
_BASE_CONTROL_V1 = 'b71030317c4ca5dd8cbfa2adb416bda1a1232af3948f45da4a257bff26271acb'
_CONTROL_WITH_EXPAND = '07b7d5c08c8260ae360facce55a13a34df6a3f192dc3cfacbe0e1f316c84ef0f'


def _implementation(model):
    return control_models if model in control_models.MODELS else additional_models


def _verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Changed evaluation input: {path}')


def _valid_training_code(study, spec):
    expected = study_code_hashes(spec)
    saved = study['code_sha256']
    if saved == expected:
        return True
    # Only known revisions with unchanged existing model inference paths are accepted.
    expected = previous_sources(expected)
    if expected is None:
        return False
    if saved == expected:
        return True
    model = spec.get('model')
    if model in ('ols', 'cnn', 'cnn_expand') and saved == {**expected, _CONTROL_SOURCE: _CONTROL_WITH_EXPAND}:
        return True
    return model in ('ols', 'cnn') and saved == {**expected, _CONTROL_SOURCE: _BASE_CONTROL_V1}


def preflight(study_path, mlp_path):
    study, mlp = read_json(study_path), read_json(mlp_path)
    spec, configs = study_spec(study['study_config_path'])
    model = spec.get('model')
    dataset_path = Path(study['dataset_manifest'])
    _verify(Path(study['study_config_path']), study['study_config_sha256'])
    _verify(dataset_path, study['dataset_manifest_sha256'])
    if (model not in MODELS or study['status'] not in ('trained_pending_evaluation', 'evaluated')
            or study['pilot'] or study['target_unit'] != 'rad/s' or spec != study['spec']
            or configs != study['training_configs'] or set(configs) != set(CONDITIONS)
            or not _valid_training_code(study, spec) or mlp['status'] != 'evaluated'
            or any(spec[k] != mlp['spec'][k] for k in ('subjects', 'seeds', 'representative_seed',
                                                     'bootstrap_resamples', 'statistics_seed'))
            or study['dataset_manifest_sha256'] != mlp['dataset_manifest_sha256']
            or study['dataset_fingerprint'] != mlp['dataset_fingerprint']):
        raise ValueError('Expected a complete formal batch paired to the original MLP evaluation')
    data = verify_dataset(dataset_path)
    jobs = {f'{s}/{c}' for s in spec['subjects'] for c in CONDITIONS}
    if set(study['jobs']) != jobs or set(data['subjects']) != set(spec['subjects']) or data['fingerprint'] != study['dataset_fingerprint']:
        raise ValueError('Incomplete job inventory or different frozen data')
    runs = {}
    for key, job in study['jobs'].items():
        subject, condition = key.split('/')
        path = Path(job['run'])
        run = read_json(path/'manifest.json')
        config = configs[condition]['config']
        if (job['status'] != 'trained' or run['status'] not in ('trained_pending_evaluation', 'evaluated')
                or run['pilot'] or run['subject'] != subject or run['condition'] != condition
                or run['target_unit'] != 'rad/s' or run['config'] != config
                or run['effective_config_digest'] != digest(config) or read_json(path/'config.json') != config
                or run['source_config_sha256'] != configs[condition]['sha256']
                or run['dataset_manifest_sha256'] != study['dataset_manifest_sha256']
                or run['dataset_fingerprint'] != data['fingerprint'] or run['code_sha256'] != study['code_sha256']
                or run['completed_seeds'] != spec['seeds'] or job['model_sha256'] != run['model_sha256']):
            raise ValueError(f'Run provenance differs: {key}')
        _verify(path/'model.pt', run['model_sha256'])
        _verify(path/'selection_history.csv', run['history_sha256'])
        saved = torch.load(path/'model.pt', map_location='cpu', weights_only=True)
        if (saved['subject'] != subject or saved['config'] != config or saved['target_unit'] != 'rad/s'
                or saved['code_sha256'] != study['code_sha256'] or saved['dataset_fingerprint'] != data['fingerprint']
                or [m['seed'] for m in saved['models']] != spec['seeds']):
            raise ValueError(f'Checkpoint provenance differs: {key}')
        reference = mlp['jobs'][key]
        reference_file = Path(reference['run'])/'model.pt'
        _verify(reference_file, reference['model_sha256'])
        paired = torch.load(reference_file, map_location='cpu', weights_only=True)['models']
        for result, baseline in zip(saved['models'], paired, strict=True):
            if (result['model'] != model or result['target_unit'] != 'rad/s'
                    or result['network'] != config['network'] or result['seed'] != baseline['seed']
                    or result['pools'] != baseline['pools']):
                raise ValueError(f'Training pool or checkpoint mismatch: {key}')
            if model == 'ridge' and result['selected_lambda'] not in config['training']['lambdas']:
                raise ValueError(f'Unrecognized Ridge penalty: {key}')
            if model == 'ols' and result['selected_lambda'] != 0:
                raise ValueError(f'Unexpected OLS penalty: {key}')
            if model in ('cnn_lstm', 'cnn', 'cnn_expand', 'cnn_deep') and (
                    result['completed_updates'] != config['training']['updates']
                    or not 1 <= result['selected_step'] <= result['completed_updates']):
                raise ValueError(f'Incomplete neural model update budget: {key}')
        runs[(subject, condition)] = path, run, saved
    return study, dataset_path, data, runs


def _score(subject, condition, saved, test, thresholds, predictor=None):
    rows, predictions, curves = [], [], {}
    for model in saved['models']:
        seed = model['seed']
        predict = predictor if predictor is not None else _implementation(model['model']).predict
        series = []
        curves[seed] = {}
        for i, speed in enumerate(SPEEDS):
            trial = test[speed]
            y, t = trial['y'], trial['time']
            p = predict(model, trial['x']).astype(float)
            if p.shape != y.shape or not np.isfinite(p).all():
                raise ValueError(f'Invalid predictions: {subject}/{condition}/{speed}/{seed}')
            bins = speed_bin(y, thresholds)
            g = np.full(len(y), i)
            curves[seed][speed] = p
            base = dict(subject=subject, condition=condition, seed=seed, test_speed=speed)
            for label in ('all', *BINS):
                mask = np.ones(len(y), dtype=bool) if label == 'all' else bins == BINS.index(label)
                r2 = correlation = None
                if label == 'all':
                    centered_y, centered_p = y-y.mean(), p-p.mean()
                    sst = centered_y@centered_y
                    if sst > 0:
                        r2 = float(1-np.sum((p-y)**2)/sst)
                        if centered_p@centered_p > 0:
                            correlation = float(np.corrcoef(y, p)[0, 1])
                rows.append({**base, 'speed_bin': label,
                             **error_metrics(y, p, t, g, mask, label != 'near_stationary'),
                             'r2': r2, 'pearson_r': correlation})
            predictions.extend({**base, 'time_seconds': float(time), 'speed_bin': BINS[b],
                                'actual_rad_s': float(a), 'predicted_rad_s': float(v),
                                'error_rad_s': float(v-a)} for time, a, v, b in zip(t, y, p, bins))
            series.append((y, p, t, g, bins))
        y, p, t, g, bins = (np.concatenate(parts) for parts in zip(*series))
        for i, label in enumerate(BINS):
            rows.append(dict(subject=subject, condition=condition, seed=seed, test_speed='pooled', speed_bin=label,
                             **error_metrics(y, p, t, g, bins == i, label != 'near_stationary'),
                             r2=None, pearson_r=None))
    extra = {}
    for row in rows:
        if row['speed_bin'] == 'all':
            extra.setdefault(row['test_speed'], []).append([row['r2'], row['pearson_r']])
    summary = average_seeds(rows)
    for row in summary:
        values = extra.get(row['test_speed'], []) if row['speed_bin'] == 'all' else []
        for index, name in enumerate(H1_METRICS[-2:]):
            row[name] = float(np.mean([v[index] for v in values])) if values and all(v[index] is not None for v in values) else None
    return rows, predictions, summary, curves


def _run_figure(path, title, condition, model, train, test, curves):
    import matplotlib.pyplot as plt
    predict = _implementation(model['model']).predict
    fig, axes = plt.subplots(3, 3, figsize=(11, 6.3), layout='constrained')
    for col, speed in enumerate(SPEEDS):
        if speed in train:
            example = train[speed]
            idx = np.asarray(model['pools'][speed])
            ax = axes[0, col]
            ax.plot(example['time'][idx], example['y'][idx], color='black', lw=1, label='Actual')
            ax.plot(example['time'][idx], predict(model, example['x'][idx]), color='#2475ab', lw=1, label='Predicted')
            ax.set_title(f'{speed.title()} | Train pool')
        else:
            axes[0, col].axis('off')
        trial, prediction = test[speed], curves[speed]
        ax = axes[1, col]
        ax.plot(trial['time'], trial['y'], color='black', lw=1, label='Actual')
        ax.plot(trial['time'], prediction, color='#2475ab', lw=1, label='Predicted')
        ax.set_title(f'{speed.title()} | Test')
        axes[2, col].plot(trial['time'], prediction-trial['y'], color='#b65136', lw=1)
        axes[2, col].axhline(0, color='.45', lw=.6)
        axes[2, col].set(xlabel='Recording time (s)', title='Test error')
    for row, label in enumerate(('Velocity (rad/s)', 'Velocity (rad/s)', 'Error (rad/s)')):
        for ax in axes[row]:
            if ax.axison:
                ax.set_ylabel(label)
                break
    axes[1, -1].legend(loc='upper right', fontsize=7)
    fig.suptitle(f'{title} | {condition} | seed {model["seed"]}')
    fig.savefig(path, dpi=125)
    plt.close(fig)


def _matrix(summary):
    return [{'condition': condition, 'test_speed': speed, **{
        metric: float(np.mean(values)) if (values := [r[metric] for r in summary
            if r['condition'] == condition and r['test_speed'] == speed and r['speed_bin'] == 'all'
            and r[metric] is not None]) else None
        for metric in H1_METRICS}}
        for condition in (*SPEEDS, 'mixed') for speed in SPEEDS]


def plot_performance_matrices(path, model, matrix, *, note=None, figure_title='H1 performance matrices',
                              participant_count=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), layout='constrained')
    titles = ('RMSE (rad/s)', 'NRMSE', 'Error SD (rad/s)', 'R²', 'Pearson r')
    for i, (metric, title) in enumerate(zip(H1_METRICS, titles)):
        ax = axes.flat[i]
        values = np.asarray([r[metric] for r in matrix], dtype=float).reshape(4, 3)
        options = {'vmin': 0, 'vmax': np.nanmax(values), 'cmap': 'Blues_r'}
        if i == 3 and np.nanmin(values) < 0:
            options = {'norm': TwoSlopeNorm(vmin=np.nanmin(values), vcenter=0, vmax=1), 'cmap': 'RdBu'}
        elif i >= 3:
            options = {'vmin': min(0., np.nanmin(values)), 'vmax': 1, 'cmap': 'Blues'}
        palette = plt.get_cmap(options.pop('cmap')).with_extremes(bad='#edf0f2')
        image = ax.imshow(np.ma.masked_invalid(values), aspect='auto', cmap=palette, **options)
        ax.set(title=title, xticks=range(3), xticklabels=['Slow', 'Normal', 'Fast'],
               yticks=range(4), yticklabels=['Slow', 'Normal', 'Fast', 'Mixed'],
               xlabel='Test trial speed', ylabel='Training condition')
        for (r, c), v in np.ndenumerate(values):
            if not np.isfinite(v):
                ax.text(c, r, '—', ha='center', va='center', color='#58616b')
                continue
            color = image.cmap(image.norm(v))
            lightness = np.dot(color[:3], [.2126, .7152, .0722])
            ax.text(c, r, f'{v:.3f}', ha='center', va='center', color='white' if lightness < .48 else '#1e2630')
        fig.colorbar(image, ax=ax, shrink=.82)
    axes.flat[5].axis('off')
    cohort = f'{participant_count} participants · ' if participant_count is not None else ''
    note = note or (f'{cohort}5 seeds per participant\n\nMeans over seeds, then participants.\n'
                    'Error metrics: lower is better.\nR² and Pearson r: higher is better.')
    axes.flat[5].text(.04, .65, note,
                      transform=axes.flat[5].transAxes, va='top')
    fig.suptitle(f'{model} | {figure_title}')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _study_figures(directory, model, matrix, summary, subjects):
    import matplotlib.pyplot as plt

    plot_performance_matrices(directory/'h1_performance_matrices.png', model, matrix,
                              participant_count=len(subjects))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout='constrained')
    index = {(r['subject'], r['speed_bin']): r for r in summary
             if r['condition'] == 'mixed' and r['test_speed'] == 'pooled'}
    for ax, metric in zip(axes.flat, ('target_rms', 'rmse', 'error_std', 'nrmse',
                                      'error_difference_rms', 'relative_error_difference_rms')):
        for subject in subjects:
            values = [index[(subject, b)][metric] for b in BINS]
            ax.plot(range(4), [np.nan if v is None else v for v in values], 'o-', alpha=.45, lw=1)
        ax.set(title=metric, xticks=range(4), xticklabels=['Near rest', 'Low', 'Medium', 'High'])
    fig.suptitle(f'{model} | H2 absolute and relative errors')
    fig.savefig(directory/'h2_speed_bins.png', dpi=160)
    plt.close(fig)


def evaluate(study_path, mlp_path):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    torch.set_num_threads(1)
    study_path, mlp_path = Path(study_path).resolve(), Path(mlp_path).resolve()
    study, dataset_path, data, runs = preflight(study_path, mlp_path)
    model, spec = study['spec']['model'], study['spec']
    load_model_features = _implementation(model).load_model_features
    directory = study_path.parent
    if study['status'] == 'evaluated':
        for name, expected in study['evaluation_files'].items():
            _verify(directory/name, expected)
        for name, expected in study['report_artifacts'].items():
            _verify(Path(name), expected)
        for run_path, run, _ in runs.values():
            for name, expected in run['evaluation_files'].items():
                _verify(run_path/name, expected)
        print(f'Already evaluated: {directory}', flush=True)
        return
    mlp_source = mlp_path.parent/'test_speed_bin_sources.csv'
    _verify(mlp_source, read_json(mlp_path)['evaluation_files'][mlp_source.name])
    with mlp_source.open(encoding='utf-8-sig', newline='') as f:
        frozen_counts = {(r['subject'], r['test_speed'], r['speed_bin']): int(r['sample_count']) for r in csv.DictReader(f)}
    summary = []
    for subject in spec['subjects']:
        config = runs[(subject, 'mixed')][1]['config']
        test = {s: load_model_features(dataset_path, data, subject, s, 'test', config) for s in SPEEDS}
        train = {s: load_model_features(dataset_path, data, subject, s, 'train', config) for s in SPEEDS}
        thresholds = data['speed_bins'][subject]
        for s in SPEEDS:
            indices = speed_bin(test[s]['y'], thresholds)
            counts = np.bincount(indices, minlength=len(BINS))
            if any(counts[i] != frozen_counts[(subject, s, b)] for i, b in enumerate(BINS)):
                raise ValueError(f'Test speed strata differ from MLP: {subject}/{s}')
        for condition in CONDITIONS:
            path, run, saved = runs[(subject, condition)]
            rows, predictions, mean, curves = _score(subject, condition, saved, test, thresholds)
            summary.extend(mean)
            write_csv(path/'test_metrics.csv', rows)
            write_csv(path/'test_predictions.csv', predictions)
            write_csv(path/'metrics_summary.csv', mean)
            seed = spec['representative_seed']
            checkpoint = next(entry for entry in saved['models'] if entry['seed'] == seed)
            _run_figure(path/'predictions_and_errors.png', f'{model} / {subject}', condition, checkpoint,
                        {s: train[s] for s in checkpoint['pools']}, test, curves[seed])
            metric_figure(path, mean)
            report = ['# ULTra held-out evaluation', '', f'{model} / {subject} / {condition}',
                      '', '|Test speed|RMSE (rad/s)|NRMSE|R²|Pearson r|', '|---|---:|---:|---:|---:|']
            for r in mean:
                if r['speed_bin'] == 'all':
                    values = [f'{r[k]:.4f}' if r[k] is not None else 'NA' for k in ('rmse', 'nrmse', 'r2', 'pearson_r')]
                    report.append('|'+ '|'.join([r['test_speed'], *values])+'|')
            (path/'REPORT.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
            files = ('test_metrics.csv', 'test_predictions.csv', 'metrics_summary.csv',
                     'predictions_and_errors.png', 'test_metrics.png', 'REPORT.md')
            run.update(status='evaluated', test_evaluated=True, evaluation_study=str(study_path),
                       evaluation_files={name: sha256(path/name) for name in files})
            write_json(path/'manifest.json', run)
        print(f'{model}: {subject} / {len(CONDITIONS)} conditions evaluated', flush=True)
    stats, differences = paired_statistics(summary, spec)
    matrix = _matrix(summary)
    files = {'metrics_summary.csv': summary, 'paired_statistics.csv': stats,
             'subject_differences.csv': differences, 'h1_performance_matrices.csv': matrix}
    for name, rows in files.items():
        write_csv(directory/name, rows)
    figures = ROOT/'docs/report/figures'/f'ultra_speed_{directory.name}'
    figures.mkdir(parents=True, exist_ok=True)
    _study_figures(figures, model, matrix, summary, spec['subjects'])
    study.update(status='evaluated', evaluated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                 evaluation_code_sha256=sha256(Path(__file__)),
                 mlp_reference=str(mlp_path), test_speed_bin_sources_sha256=sha256(mlp_source),
                 evaluation_files={name: sha256(directory/name) for name in files},
                 report_artifacts={str(path): sha256(path) for path in figures.glob('*.png')})
    write_json(study_path, study)
    print(f'Complete: {directory}', flush=True)
