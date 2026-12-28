"""Verified seed-level inputs for the interval-mean GTCA ablation study."""

from itertools import product
from pathlib import Path

import numpy as np

from .cohort import LEGACY_SUBJECTS, SUBJECTS
from .data import SPEEDS, read_json, sha256
from .gtca_encoding_evaluation import CONDITIONS, KEYS, SEEDS, _add_p05, _subject_means, reference_metrics
from .gtca_loss_evaluation import _read


def _sources(root):
    previous = reference_metrics(root)
    search = root/'gtca_loss_comparison/gtca_parameter_free_loss_v1_20261224'
    encoding = root/'gtca_ablations/gtca_encoding_12_v1_20261224'
    # Each pair names an experiment directory and the metrics inside that run.
    return {
        'Full': (search, 'interval_mean/subject_metrics.csv'),
        'A2': (previous['A1'].parent, 'subject_metrics.csv'),
        'A3': (encoding, 'A2/subject_metrics.csv'),
        'A4': (previous['A3'].parents[1], 'A4c/subject_metrics.csv'),
        'A5': (previous['A4'].parents[1], 'mse/subject_metrics.csv'),
        'P05': (previous['P05'].parent, 'p05_metrics.csv'),
    }


def _verify_protocol(records, p05_hash):
    search = records['Full']
    identity = search['identity']
    configs = search['training_configs']
    for label, record in records.items():
        spec = record['identity']
        protocol = spec if label == 'P05' else record
        expected = ['mixed'] if label == 'Full' else list(CONDITIONS)
        if protocol['conditions'] != expected or tuple(map(str, protocol['seeds'])) != SEEDS:
            raise ValueError(f'Unexpected conditions or seeds for {label}')
        if label == 'P05':
            if (p05_hash != identity['p05_manifest_sha256'] or
                    spec['data_sha256'] != identity['p05_data_sha256'] or
                    spec['shared'] != 'A6 reuses Full singles' or
                    any(spec['configs'][m] != configs for m in ('Full', 'A4', 'A6'))):
                raise ValueError('P05 source does not match the interval-mean protocol')
            continue
        legacy = label in ('A4', 'A5')
        dataset = identity['archived_dataset_sha256' if legacy else 'dataset_sha256']
        if (record['subjects'] != (LEGACY_SUBJECTS if legacy else SUBJECTS) or
                spec['dataset_sha256'] != dataset or spec['baseline_sha256'] != identity['baseline_sha256'] or
                record['training_configs'] != configs or record['selection'] not in (
                    'minimum equal-speed validation MSE', 'minimum equal-speed validation MSE in physical units')):
            raise ValueError(f'Inconsistent training protocol for {label}')

    full = 'c08_terminal_attention'
    people = search['training_options']['interval_mean']
    if search['validation']['selected'] != 'interval_mean' or set(people) != set(SUBJECTS):
        raise ValueError('Incomplete or unselected interval_mean candidate')
    for person, options in people.items():
        loss = options['trial_loss']
        if (options['ablation'] != full or options['variance_floor_uv2'] != 1e-20 or
                loss['name'] != 'group_rmse' or loss['smoothing_rad_s'] != 0 or
                len(loss['weights']) != 3 or not np.allclose(
                    loss['weights'], [11/36, 14/36, 11/36], rtol=0, atol=1e-15)):
            raise ValueError(f'Unexpected interval_mean options for {person}')

    p05 = records['P05']['identity']['wave_options']
    mse = records['A5']['training_options']['mse']
    for options, ablation in [
            (records['A2']['identity']['options'], 'gtca_no_channel'),
            (records['A3']['training_options']['A2'], 'gtca_no_blocks'),
            (records['A4']['training_options']['A4c'], 'gtca_a4c_last'),
            (p05['A4'], 'gtca_a4c_last'), (p05['Full'], full), (p05['A6'], full), (mse, full)]:
        if options['ablation'] != ablation or options['variance_floor_uv2'] != 1e-20:
            raise ValueError(f'Unexpected architecture or preprocessing for {ablation}')
    if (mse['trial_loss'] is not None or p05['A6']['trial_loss'] is not None or
            records['A5']['shared_single_fits'] != 'mse/fits'):
        raise ValueError('Expected shared single-speed fits and ordinary MSE for A5')


def load_reuse(experiment_root: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Return Full and A5, singles for A2–A4, and root-relative source hashes."""
    records, rows, hashes = {}, {}, {}
    sources = _sources(experiment_root)
    for label, (run, filename) in sources.items():
        manifest, metrics = run/'manifest.json', run/filename
        record = records[label] = read_json(manifest)
        hashes[manifest.relative_to(experiment_root).as_posix()] = sha256(manifest)
        digest = hashes[metrics.relative_to(experiment_root).as_posix()] = sha256(metrics)
        files = 'files' if label == 'P05' else 'evaluation_files'
        if record['status'] != 'evaluated' or digest != record[files].get(filename):
            raise ValueError(f'Unevaluated or modified source for {label}: {metrics}')
        rows[label] = _read(metrics, ('model', *KEYS) if label == 'P05' else KEYS)
    p05_manifest = sources['P05'][0]/'manifest.json'
    _verify_protocol(records, hashes[p05_manifest.relative_to(experiment_root).as_posix()])

    p05 = rows.pop('P05')
    _add_p05(rows['A4'], {k[1:]: r for k, r in p05.items() if k[0] == 'A4'}, 'A4')
    mse = {k[1:]: r for k, r in p05.items() if k[0] == 'A6'}
    if any(k[1] != 'mixed' for k in mse):
        raise ValueError('Historical A6 must only supply mixed P05 fits')
    mse.update({k[1:]: r for k, r in p05.items() if k[0] == 'Full' and k[2] != 'mixed'})
    _add_p05(rows['A5'], mse, 'A5')
    if rows['Full'].keys() != set(product(SUBJECTS, ['mixed'], SEEDS, SPEEDS)):
        raise ValueError('Expected complete mixed-only interval_mean results')
    rows['Full'].update({k: r.copy() for k, r in rows['A5'].items() if k[1] != 'mixed'})

    scope = {}
    for label, grid in rows.items():
        _subject_means(grid, label, scope)
        # The archived controls used a different loss for mixed training only.
        if label in ('A2', 'A3', 'A4'):
            rows[label] = {k: r for k, r in grid.items() if k[1] != 'mixed'}
    return rows, hashes
