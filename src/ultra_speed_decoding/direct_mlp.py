"""Fit the first-stage six-feature MLP directly in rad/s on the shared P02–P13 splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .cohort import SUBJECTS
from .data import (ROOT, SPEEDS, configured_path, load_features, read_json, sha256,
                   verify_dataset, write_json)
from .evaluation import write_csv
from .extended_evaluation import _matrix, _score
from .training import fit_seed, predict, training_code_hashes, validate_training_config


CONFIG = ROOT / 'configs/ultra_speed_decoding'
VERSION = 'ultra_speed_mlp_direct_rad_s_v1'
CONDITIONS = [*SPEEDS, 'mixed']
SEEDS = list(range(5))


def _protocol():
    dataset = configured_path(read_json(CONFIG / 'waveform_cohort.json')['dataset_manifest'])
    data = verify_dataset(dataset, check_files=True)
    if (data['subjects'] != SUBJECTS or set(data['excluded_subjects']) != {'P01'}
            or sha256(Path(data['dataset_config_path'])) != data['source_dataset_config_sha256']):
        raise ValueError('Expected the confirmed P02–P13 cohort and current source configuration')
    for name, expected in data['source_hashes'].items():
        if sha256(Path(data['data_root']) / name) != expected:
            raise ValueError(f'Changed source: {name}')
    configs, sources = {}, training_code_hashes()
    for name in ('direct_mlp.py', 'cohort.py', 'extended_evaluation.py', 'evaluation.py'):
        path = Path(__file__).with_name(name)
        sources[path.relative_to(ROOT).as_posix()] = sha256(path)
    for condition in CONDITIONS:
        path = CONFIG / 'experiments/training_speed' / condition / 'mlp.json'
        cfg = read_json(path)
        validate_training_config(cfg)
        budget = cfg['training']
        if (cfg['condition'] != condition or budget['seeds'] != SEEDS
                or (budget['updates'], budget['validation_interval']) != (5000, 50)
                or read_json(configured_path(cfg['dataset_config'])) != data['config']):
            raise ValueError(f'Unexpected first-stage protocol: {condition}')
        sources[path.relative_to(ROOT).as_posix()] = sha256(path)
        cfg.pop('output')
        cfg['method_version'] = VERSION
        # The historical model and fit_seed share this factor for output and residual.
        cfg['network']['target_scale_rad_s'] = 1.0
        configs[condition] = cfg
    protocol = dict(method_version=VERSION, dataset_manifest=str(dataset), dataset_sha256=sha256(dataset),
                    subjects=SUBJECTS, conditions=CONDITIONS, seeds=SEEDS, target_unit='rad/s',
                    target_scale_rad_s=1.0, training_configs=configs, code_and_config_sha256=sources,
                    planned_fits=len(SUBJECTS)*len(CONDITIONS)*len(SEEDS), device='cpu',
                    torch=str(torch.__version__), numpy=np.__version__, test_speeds=list(SPEEDS))
    return dataset, data, protocol


def _fit(path, dataset, files, subject, config):
    train, valid = ({s: load_features(dataset, {'files': files}, subject, s, split)
                     for s in config['training_speeds']} for split in ('train', 'validation'))
    models = []
    for seed in config['training']['seeds']:
        result, _ = fit_seed(train, valid, config, seed, device='cpu')
        models.append(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(subject=subject, condition=config['condition'], models=models), path)
    return sha256(path)


def _evaluate(run, dataset, data, checkpoints):
    torch.set_num_threads(1)
    rows, means = [], []
    for subject in SUBJECTS:
        test = {s: load_features(dataset, data, subject, s, 'test') for s in SPEEDS}
        for condition in CONDITIONS:
            name = f'fits/{subject}/{condition}.pt'
            if sha256(run / name) != checkpoints[name]:
                raise ValueError(f'Checkpoint changed: {name}')
            saved = torch.load(run / name, map_location='cpu', weights_only=True)
            if (saved['subject'] != subject or saved['condition'] != condition
                    or [m['seed'] for m in saved['models']] != SEEDS
                    or any(m['completed_updates'] != 5000 or m['network']['target_scale_rad_s'] != 1.
                           for m in saved['models'])):
                raise ValueError(f'Unexpected checkpoint: {name}')
            scores, _, summary, _ = _score(subject, condition, saved, test,
                                           data['speed_bins'][subject], predictor=predict)
            rows.extend(scores)
            means.extend(summary)
    tables = {'subject_metrics.csv': rows, 'subject_seed_means.csv': means,
              'h1_performance_matrices.csv': _matrix(means)}
    for name, records in tables.items():
        write_csv(run / name, records)
    return {name: sha256(run / name) for name in tables}


def run_mlp(run_dir, workers):
    dataset, data, protocol = _protocol()
    run = Path(run_dir).resolve() / 'mlp'
    run.mkdir(parents=True, exist_ok=False)
    manifest = dict(**protocol, workers=workers, status='training', completed_fits=0, checkpoints={})
    write_json(run / 'manifest.json', manifest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for subject, condition in product(SUBJECTS, CONDITIONS):
            name = f'fits/{subject}/{condition}.pt'
            task = pool.submit(_fit, run / name, dataset, data['files'], subject,
                               protocol['training_configs'][condition])
            jobs[task] = name
        for task in as_completed(jobs):
            manifest['checkpoints'][jobs[task]] = task.result()
            manifest['completed_fits'] += len(SEEDS)
            write_json(run / 'manifest.json', manifest)
            print(f"MLP {manifest['completed_fits']}/{protocol['planned_fits']} {jobs[task]}", flush=True)
    manifest['status'] = 'evaluating'
    write_json(run / 'manifest.json', manifest)
    files = _evaluate(run, dataset, data, manifest['checkpoints'])
    manifest.update(status='evaluated', evaluation_files=files)
    write_json(run / 'manifest.json', manifest)
    print(f'MLP complete: {run}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Shared run directory for all models')
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    run_mlp(args.run_dir, args.workers)
