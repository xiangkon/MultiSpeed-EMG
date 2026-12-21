"""Train baseline models from a frozen second-dataset manifest."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np
import torch

from .elbow_cross_dataset import ROOT, read_json, run_path, write_json
from .preprocessing.emg import sha256
from .ultra_speed_decoding.additional_models import _cnn
from .ultra_speed_decoding.control_models import _fit_ols
from .ultra_speed_decoding.training import fit_seed, save_history


def jobs_for(manifest):
    cfg = manifest['config']
    return [(subject, fold, condition, model)
            for subject, folds in manifest['subjects'].items()
            for fold in folds
            for condition in cfg['conditions']
            for model in cfg['models']]


def training_plan(manifest):
    cfg = manifest['config']
    jobs = jobs_for(manifest)
    counts = dict.fromkeys(cfg['models'], 0)
    for _, _, _, model in jobs:
        counts[model] += len(cfg['models'][model].get('seeds', cfg['training']['seeds']))
    return {'analysis_ready': manifest['analysis_ready'], 'task_groups': len(jobs),
            'fits': counts, 'parallel_jobs': cfg['training']['parallel_jobs'],
            'neural_device': cfg['training']['neural_device']}


def load_split(root, manifest, relative, speeds, key):
    path = root / relative
    if sha256(path) != manifest['artifact_sha256'][relative]:
        raise ValueError(f'Frozen split hash mismatch: {path}')
    with np.load(path, allow_pickle=False) as bundle:
        return {s: {'x': bundle[f'{s}_{key}'], 'y': bundle[f'{s}_y']} for s in speeds}


def fit_task(manifest_path, output, job, training_mode):
    subject, fold, condition, model = job
    manifest = read_json(manifest_path)
    cfg = manifest['config']
    group = manifest['subjects'][subject][fold]
    settings = dict(cfg['models'][model])
    speeds = cfg['conditions'][condition]
    budget = dict(cfg['training'])
    device = settings.pop('device', budget['neural_device'])
    seeds = settings.pop('seeds', budget['seeds'])
    budget['threads'] = budget['threads_per_job']
    key = 'sequence' if model == 'cnn_lstm' else 'x'
    train = load_split(manifest_path.parent, manifest, group['files']['train'], speeds, key)
    validation = load_split(manifest_path.parent, manifest, group['files']['validation'], speeds, key)
    pools = {s: np.arange(len(train[s]['y'])) for s in speeds}
    if model != 'ols':
        budget['learning_rate'] = settings.pop('learning_rate')
        settings['target_scale_rad_s'] = budget['target_scale_rad_s']
    if model == 'cnn_lstm':
        budget['gradient_clip'] = settings.pop('gradient_clip')
    options = {'training_speeds': speeds, 'matched_to': None,
               'training': budget, 'network': settings}
    fitted, history = [], []
    for seed in seeds:
        if model == 'ols':
            item, rows = _fit_ols(train, validation, options, seed, pools)
        elif model == 'mlp':
            item, rows = fit_seed(train, validation, options, seed, device=device)
        else:
            item, rows = _cnn(train, validation, pools, options, seed, device)
        fitted.append(dict(item, seed=seed, model=model, network=settings, target_unit='rad/s'))
        history.extend(rows)
    relative = Path(subject) / f'fold_{fold}' / condition / model
    folder = output / relative
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / 'model.pt').open('xb') as stream:
        torch.save({'models': fitted, 'config': options, 'subject': subject, 'fold': fold,
                    'condition': condition, 'device': device, 'target_unit': 'rad/s',
                    'training_mode': training_mode,
                    'dataset_analysis_ready': manifest['analysis_ready']}, stream)
    save_history(folder / 'selection_history.csv', history)
    return {'directory': relative.as_posix(), 'device': device, 'seeds': seeds,
            'model_sha256': sha256(folder / 'model.pt'),
            'history_sha256': sha256(folder / 'selection_history.csv')}


def train_models(manifest_path, *, exploratory=False):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = read_json(manifest_path)
    if not exploratory and manifest['analysis_ready'] is not True:
        raise ValueError('Formal training requires verified timing, labels and phases. '
                         'Use train --exploratory for training with candidate labels.')
    cfg = manifest['config']
    if cfg['training']['parallel_jobs'] != 6 or cfg['training']['neural_device'] != 'cuda':
        raise ValueError('The frozen protocol requires max_workers=6 and CUDA for neural models.')
    if any(cfg['models'][model].get('device', 'cuda') != 'cuda' for model in ('mlp', 'cnn_lstm')):
        raise ValueError('Both neural baselines require CUDA.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ['OMP_NUM_THREADS'] = str(cfg['training']['threads_per_job'])
    os.environ['MKL_NUM_THREADS'] = str(cfg['training']['threads_per_job'])
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA is unavailable in the selected Conda environment.')
    mode = 'exploratory' if exploratory else 'formal'
    root = ROOT / cfg['training_root']
    output = run_path(root / 'exploratory' if exploratory else root, 'models')
    plan = training_plan(manifest)
    plan.update(dataset_manifest=str(manifest_path), dataset_manifest_sha256=sha256(manifest_path),
                config=cfg, trainer_sha256=sha256(__file__), torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, cuda_devices=torch.cuda.device_count(),
                training_mode=mode, held_out_test_used=False)
    write_json(output / 'plan.json', plan)
    with (output / 'tasks.jsonl').open('x', encoding='utf-8') as stream:
        with ProcessPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(fit_task, manifest_path, output, job, mode): job
                       for job in jobs_for(manifest)}
            try:
                for future in as_completed(futures):
                    result = future.result()
                    stream.write(json.dumps(result) + '\n')
                    stream.flush()
                    print(result['directory'], flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    status = 'exploratory_training_completed' if exploratory else 'trained_pending_evaluation'
    write_json(output / 'complete.json', {'status': status, 'training_mode': mode,
                                          'held_out_test_used': False,
                                          'completed_groups': plan['task_groups']})
    return output
