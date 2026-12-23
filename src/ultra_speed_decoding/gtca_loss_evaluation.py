"""Check and compare complete GTCA-Net loss matrices across the frozen ULTra cohort."""

import csv
from decimal import Decimal
from itertools import product
from pathlib import Path

import numpy as np

from .data import SPEEDS
from .cohort import LEGACY_SUBJECTS, SUBJECTS
from .evaluation import write_csv
from .extended_evaluation import H1_METRICS


def _read(path, keys):
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('speed_bin', 'all') != 'all' or row['test_speed'] == 'pooled':
                continue
            key = tuple(row[name] for name in keys)
            if key in rows:
                raise ValueError(f'Duplicate evaluation row in {path}: {key}')
            rows[key] = row
    return rows


def _metrics(row):
    return [float(row[name]) for name in H1_METRICS]


def _verify_means(path, rows, source, members):
    """Recompute each aggregate by averaging the contributors with equal weight."""
    members = list(members)
    expected = {(*key, member) for key in rows for member in members}
    if source.keys() != expected:
        raise ValueError(f'Incomplete or unexpected evaluation scope in {path}')
    for key, row in rows.items():
        values = np.array([_metrics(source[key + (member,)]) for member in members])
        if not np.isfinite(values).all() or not np.allclose(
                _metrics(row), values.mean(axis=0), rtol=1e-12, atol=1e-12):
            raise ValueError(f'Inconsistent equal-weight mean in {path}: {key}')


def _checked_results(folder):
    keys = ('condition', 'test_speed')
    matrix = _read(folder/'h1_performance_matrices.csv', keys)
    if matrix.keys() != set(product((*SPEEDS, 'mixed'), SPEEDS)):
        raise ValueError(f'Expected a complete 4 by 3 performance matrix in {folder}')

    means_path = folder/'subject_seed_means.csv'
    means = _read(means_path, (*keys, 'subject'))
    subjects = sorted({r['subject'] for r in means.values()})
    if subjects not in (LEGACY_SUBJECTS, SUBJECTS):
        raise ValueError(f'Unexpected ULTra cohort in {folder}')
    scope = {}
    for (_, speed, person), row in means.items():
        if int(row['seed_count']) != 5:
            raise ValueError(f'Expected five seeds for {person} in {folder}')
        trial = (int(row['sample_count']), float(row['target_rms']))
        if scope.setdefault((person, speed), trial) != trial:
            raise ValueError(f'Inconsistent test trial for {person}/{speed} in {folder}')
    seed_path = folder/'subject_metrics.csv'
    if seed_path.is_file():
        seeds = _read(seed_path, (*keys, 'subject', 'seed'))
        _verify_means(seed_path, means, seeds, map(str, range(5)))
    _verify_means(means_path, matrix, means, subjects)
    return matrix, means, scope


def summarize(run: Path, reference: Path, variants: list[str]) -> list[dict]:
    """Write baseline and candidate rows, comparing unrounded cohort means at each speed."""
    if 'reference' in variants or len(set(variants)) != len(variants):
        raise ValueError('Loss variant names must be unique and distinct from reference')
    baseline = _checked_results(reference)
    base_matrix, base_means, base_scope = baseline
    rows = []
    for name in ['reference', *variants]:
        matrix, means, scope = baseline if name == 'reference' else _checked_results(run/name)
        if scope != base_scope:
            raise ValueError(f'Test subjects, counts or target RMS differ from reference for {name}')
        row = {'variant': name}
        increases = []
        for speed in SPEEDS:
            single = Decimal(matrix[speed, speed]['rmse'])
            mixed = Decimal(matrix['mixed', speed]['rmse'])
            if single <= 0:
                raise ValueError(f'Undefined relative RMSE change for {name}/{speed}')
            increase = 100 * (mixed - single) / single
            increases.append(increase)
            row[f'single_{speed}_rmse'] = float(single)
            row[f'mixed_{speed}_rmse'] = float(mixed)
            row[f'{speed}_increase_pct'] = float(increase)
            row[f'mixed_{speed}_r2'] = float(matrix['mixed', speed]['r2'])
            reference_mixed = Decimal(base_matrix['mixed', speed]['rmse'])
            row[f'{speed}_rmse_diff_vs_reference'] = float(mixed - reference_mixed)
            row[f'{speed}_improved_subjects'] = sum(
                float(means[key]['rmse']) < float(base_means[key]['rmse'])
                for key in means if key[:2] == ('mixed', speed))
        row['max_increase_pct'] = float(max(increases))
        row['all_below_10pct'] = max(increases) < 10
        rows.append(row)
    write_csv(run/'summary.csv', rows)
    return rows
