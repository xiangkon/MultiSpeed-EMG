"""Paired GTCA-Net comparisons with the three frozen baselines, following Table S3."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cohort import LEGACY_SUBJECTS
from .data import SPEEDS, read_json, sha256
from .evaluation import error_metrics, holm, write_csv
from .gtca_ablation_evaluation import BOOTSTRAP, METRICS, bootstrap_interval, wilcoxon_greater
from .gtca_encoding_evaluation import CONDITIONS, KEYS, _add_p05, _subject_means, reference_metrics
from .gtca_loss_evaluation import _read


CONVOLUTIONAL = {
    'CNN-LSTM': 'raw_waveform_controls/cnn_lstm_shared_timing_matrix_v1_20261218/subject_metrics.csv',
    'CNN': 'raw_waveform_controls/cnn_expand_shared_timing_matrix_v1_20261218/subject_metrics.csv',
}


def baseline_sources(experiment_root: Path) -> dict[Path, str]:
    """Resolve the baseline archive relative to the supplied experiments directory."""
    p05 = reference_metrics(experiment_root)['P05']
    manifest = p05.parent/'manifest.json'
    record = read_json(manifest)
    if record['status'] != 'evaluated':
        raise ValueError('Incomplete P05 archive')
    sources = {manifest: sha256(manifest), p05: record['files'][p05.name]}
    prefix = 'outputs/ULTra-MoCap/speed_decoding/experiments/'
    archive = record['archive_sources']
    for name in CONVOLUTIONAL.values():
        sources[experiment_root/name] = archive[prefix+name]
    predictions = {experiment_root/Path(name).relative_to(prefix): digest
                   for name, digest in archive.items()
                   if name.startswith(prefix) and Path(name).match('training_speed/*/mlp/*/test_predictions.csv')}
    if len(predictions) != len(LEGACY_SUBJECTS)*len(CONDITIONS):
        raise ValueError('Incomplete MLP prediction archive')
    sources.update(predictions)
    return sources


def _mlp_rows(paths):
    """Recompute each MLP seed's metrics from its test predictions before averaging."""
    rows = {}
    for path in paths:
        groups = defaultdict(list)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                groups[tuple(row[k] for k in KEYS)].append(
                    (float(row['time_seconds']), float(row['actual_rad_s']), float(row['predicted_rad_s'])))
        for key, samples in groups.items():
            t, y, predicted = np.asarray(samples).T
            if key in rows or not np.all(np.diff(t) > 0):
                raise ValueError(f'Duplicate or unordered MLP trials for {key}')
            values = error_metrics(y, predicted, t, np.zeros(len(y)), np.ones(len(y), dtype=bool))
            centered = y-y.mean()
            values['r2'] = float(1 - np.sum((predicted-y)**2)/(centered @ centered))
            rows[key] = values
    return rows


def _load(experiment_root):
    sources = baseline_sources(experiment_root)
    for path, digest in sources.items():
        if sha256(path) != digest:
            raise ValueError(f'Changed baseline archive: {path}')
    p05 = _read(reference_metrics(experiment_root)['P05'], ('model', *KEYS))
    methods = {name: _read(experiment_root/path, KEYS) for name, path in CONVOLUTIONAL.items()}
    methods['MLP'] = _mlp_rows(p for p in sources if p.name == 'test_predictions.csv')
    for name, rows in methods.items():
        _add_p05(rows, {k[1:]: r for k, r in p05.items() if k[0] == name}, name)
    return methods


def _comparison(name, speed, condition, metric, full, baseline):
    delta = full - baseline if metric == 'r2' else baseline - full
    w, p = wilcoxon_greater(delta)
    increment = condition == 'increment'
    two_sided = min(1., 2 * min(p, wilcoxon_greater(-delta)[1])) if increment else None
    family = 'increment_rmse' if increment else f'{condition}_{speed}'
    row = dict(reference='Full', variant=name, test_speed=speed, condition=condition,
               metric=metric, family=family, n_pairs=len(delta), n_positive=int((delta > 0).sum()),
               n_zero=int((delta == 0).sum()), w_plus=w, p_raw=p, p_raw_two_sided=two_sided,
               p_holm=None, p_holm_two_sided=None)
    for label, values in [('reference', full), ('variant', baseline), ('', delta)]:
        prefix = label+'_' if label else ''
        row[prefix+'mean' if label else 'mean_difference'] = float(values.mean())
        row[prefix+'ci95_low'], row[prefix+'ci95_high'] = bootstrap_interval(values, BOOTSTRAP)
    return row


def _statistics(full_rows, methods):
    scope, tests, families = {}, [], defaultdict(list)
    full = _subject_means(full_rows, 'Full', scope)
    for name, rows in methods.items():
        baseline = _subject_means(rows, name, scope)
        for i, speed in enumerate(SPEEDS):
            for label, c in [('single', i), ('mixed', -1)]:
                for j, metric in enumerate(METRICS):
                    tests.append(_comparison(name, speed, label, metric,
                                             full[:, c, i, j], baseline[:, c, i, j]))
            j = METRICS.index('rmse')
            tests.append(_comparison(name, speed, 'increment', 'rmse',
                                     full[:, -1, i, j] - full[:, i, i, j],
                                     baseline[:, -1, i, j] - baseline[:, i, i, j]))
    for row in tests:
        families[row['family']].append(row)
    for family, members in families.items():
        for suffix in ['', '_two_sided'] if family == 'increment_rmse' else ['']:
            adjusted = holm([r['p_raw'+suffix] for r in members])
            for row, p in zip(members, adjusted):
                row['p_holm'+suffix] = p
    return tests


def summarize_baselines(run: Path, experiment_root: Path, full_rows: dict) -> list[Path]:
    """Export one row per contrast, with a second tail check for RMSE increments."""
    target = run/'baseline_statistics.csv'
    if target.exists():
        raise FileExistsError(target)
    write_csv(target, _statistics(full_rows, _load(experiment_root)))
    return [target]
