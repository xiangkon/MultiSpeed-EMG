"""Audit saved walking predictions and checkpoints against the original test clocks."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.preprocessing.emg import sha256
from .data import load_splits
from .inputs import FIVE, select_inputs
from .training import SPEEDS, predict, scaler, schedule, scores, training_speeds


def verify(run, cfg, seeds, root, device='cuda', *, loader=None):
    """Replay validation/test predictions. A custom loader supplies model-ready channels."""
    run, root = Path(run), Path(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for file, digest in cfg['sha256'].items():
        path = root/file
        if file in ('scripts/k2muse_speed_train.py', 'src/k2muse_speed_decoding/training.py'):
            original = run/'source'/file
            if original.is_file():
                path = original
        if sha256(path) != digest:
            raise ValueError(f'Changed data or training implementation: {file}')
    if cfg['status'] == 'complete' and sha256(run/'metrics.csv') != cfg['metrics_sha256']:
        raise ValueError('Changed metrics.csv')
    with (run/'metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = {(x['subject'], x['model'], x['condition'], int(x['seed']), x['speed']): x
                for x in csv.DictReader(stream)}
    checks = 0
    for subject in cfg['subjects']:
        read = load_splits if loader is None else loader
        data = read(root/cfg['dataset'], root/cfg['splits'], subject, ('train','val','test'))
        if loader is None:
            data = select_inputs(data, cfg['channels'])
        for condition in cfg['conditions']:
            selected = training_speeds(condition)
            sizes = [len(data['train'][s]['y']) for s in selected]
            stats = {k: scaler(data['train'], selected, k) for k in ('x','features')}
            valid = {s: pool if s in selected else {k:v[:0] for k,v in pool.items()}
                     for s,pool in data['val'].items()}
            for seed in seeds:
                idx = schedule(sizes, cfg['updates'], cfg['batch_size'], seed)
                digest = hashlib.sha256(idx.tobytes()).hexdigest()
                for model in cfg['models']:
                    name = run/'fits'/subject/f'{model}_{condition}_{seed}.pt'
                    fit = torch.load(name, map_location='cpu', weights_only=True)
                    identity = (subject, model, condition, seed)
                    if tuple(fit[k] for k in ('subject','model','condition','seed')) != identity:
                        raise ValueError(f'Mismatched checkpoint {name}')
                    if (tuple(fit.get('channels', FIVE)) != tuple(cfg['channels'])
                            or fit['loss'] != ('interval_mean' if model == 'gtca' and condition == 'mixed' else 'MSE')
                            or fit['target_scale_rad_s'] != cfg['target_scale_rad_s']
                            or fit['steps'] != cfg['updates'] or fit['schedule_sha256'] != digest):
                        raise ValueError(f'Bad schedule or loss {name}')
                    hist = np.asarray(fit['history'])
                    np.testing.assert_array_equal(hist[:,0], np.arange(cfg['validation_interval'],
                                                  cfg['updates']+1, cfg['validation_interval']))
                    np.testing.assert_allclose(hist[:,2], hist[:,3:].mean(axis=1), rtol=1e-7)
                    best = hist[hist[:,2].argmin()]
                    if (not np.isfinite(hist).all() or best[0] != fit['selected_step']
                            or best[2] != fit['validation_mse']):
                        raise ValueError(f'Validation selection mismatch {name}')
                    mean, scale = stats['features' if model == 'mlp' else 'x']
                    np.testing.assert_array_equal(mean, fit['mean'].numpy())
                    np.testing.assert_array_equal(scale, fit['scale'].numpy())
                    vp = predict(fit, valid, device)
                    mse = [np.mean((vp[s]-valid[s]['y'])**2) for s in selected]
                    np.testing.assert_allclose(mse, best[3:], rtol=2e-5, atol=1e-6)
                    pred = predict(fit, data['test'], device)
                    for s in SPEEDS:
                        row = rows[identity+(s,)]
                        if (row['schedule_sha256'] != digest or int(row['selected_step']) != best[0]
                                or float(row['validation_mse']) != best[2]):
                            raise ValueError(f'Inconsistent fit metadata {name}')
                        np.testing.assert_allclose(pred[s], fit['predictions'][s].numpy(), rtol=1e-5, atol=1e-6)
                        for k,v in scores(data['test'][s]['y'], pred[s]).items():
                            np.testing.assert_allclose(float(row[k]), v, rtol=1e-6, atol=1e-7)
                    checks += 1
        print(f'Checked {subject} ({checks} fits)', flush=True)
    return checks
