"""Reproducible two-speed training and delayed held-out evaluation."""
from datetime import datetime
import csv
import json
from time import perf_counter

from src.k2muse_speed_decoding.training import fit, predict, scores, schedule, interval_loss
import numpy as np
import torch
from torch import nn
from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.gtca_net import GTCANet
from src.ultra_speed_decoding.raw_waveform_controls import WaveformControl
from .data import DATA, ROOT, SPEEDS, load, source

OUT = ROOT / 'outputs/BHaM_2026/speed_decoding'
CONFIG = ROOT / 'configs/bham_speed_decoding/study.json'
CONTROL = ROOT / 'configs/ultra_speed_decoding/experiments/training_speed/mixed'


def model(name, channels):
    if tuple(channels) != ('BIC', 'TRIlong'):
        raise ValueError(channels)
    if name == 'gtca':
        return GTCANet(target_scale=1.)
    if name == 'mlp':
        return nn.Sequential(nn.Linear(6,64), nn.ReLU(), nn.Linear(64,32), nn.ReLU(), nn.Linear(32,1))
    key = 'cnn_expand' if name == 'cnn' else name
    net = json.loads((CONTROL / f'{key}.json').read_text())['network']
    net['target_scale_rad_s'] = 1.
    return WaveformControl([0.,0.], [1.,1.], net, key)


def train_one(data, cfg, name, condition, seed):
    return fit(data['train'], data['val'], name, condition, seed, cfg,
               speed_order=SPEEDS, factory=model)


def check(cfg):
    data, _ = load(cfg['subjects'][0], cfg)
    draws = schedule([37,46], 50, 64, 0)
    assert np.all((draws < 37).sum(1) == 32)
    assert interval_loss(torch.tensor([1.,1.,3.,3.]), torch.tensor([0,0,1,1]),
                         torch.tensor([.5,.5])).item() == 2.
    for name, expected in cfg['models'].items():
        params = sum(p.numel() for p in model(name, cfg['channels']).parameters())
        if params != expected:
            raise ValueError((name, params, expected))
        result = train_one(data, dict(cfg, updates=100), name, 'mixed', 0)
        print('verified', name, params, round(result['seconds'],3), flush=True)


def split_manifest(cfg):
    files = [CONFIG, DATA/'cycles.csv', DATA/'trial_bounds.csv', CONTROL/'cnn_expand.json',
             CONTROL/'cnn_lstm.json', ROOT/'scripts/bham_speed.py']
    files.extend(ROOT/'src'/p for p in [
        'bham_speed_decoding/data.py','bham_speed_decoding/study.py','k2muse_speed_decoding/training.py',
        'motion_decoding/models.py','motion_decoding/features.py','ultra_speed_decoding/control_models.py',
        'ultra_speed_decoding/temporal_components.py','ultra_speed_decoding/gtca_net.py',
        'ultra_speed_decoding/raw_sat.py','ultra_speed_decoding/raw_waveform_controls.py'])
    splits = {}
    for s in cfg['subjects']:
        files.append(source(s))
        _, splits[s] = load(s, cfg)
    counts = [sum(c['split']==k for group in splits.values() for c in group)
              for k in ('train','val','test')]
    if counts != [122,44,44]:
        raise ValueError(counts)
    return dict(config=cfg, splits=splits, torch=torch.__version__, device=torch.cuda.get_device_name(),
                sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files})


def jobs(cfg):
    for subject in cfg['subjects']:
        for name in cfg['models']:
            for condition in cfg['conditions']:
                for seed in cfg['seeds']:
                    yield subject, name, condition, seed


def checkpoint(run, key):
    s, name, condition, seed = key
    return run/'fits'/s/f'{name}_{condition}_{seed}.pt'


def verify(saved, key, cfg, hashes):
    s, name, condition, seed = key
    history = saved['history']
    best = min(history, key=lambda row: row[2])
    if (tuple(saved[k] for k in ('subject','model','condition','seed')) != key
            or saved['steps'] != cfg['updates'] or best[:1] != [saved['selected_step']]
            or best[2] != saved['validation_mse'] or not np.isfinite(history).all()
            or [row[0] for row in history] != list(range(50,5001,50))
            or saved['loss'] != ('interval_mean' if name=='gtca' and condition=='mixed' else 'MSE')
            or hashes.setdefault((s,condition,seed), saved['schedule_sha256']) != saved['schedule_sha256']):
        raise ValueError(key)


def train(cfg, resume=None):
    check(cfg)
    record = split_manifest(cfg)
    run = resume or OUT/(cfg['method_version']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not resume:
        run.mkdir(parents=True)
        (run/'manifest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    elif json.loads((run/'manifest.json').read_text()) != record:
        raise ValueError('Changed sources, settings or splits')
    print(run, flush=True)
    hashes, current, started, fresh = {}, None, perf_counter(), 0
    tasks = list(jobs(cfg))
    for i, key in enumerate(tasks, 1):
        path = checkpoint(run,key)
        subject, name, condition, seed = key
        if path.exists():
            verify(torch.load(path, map_location='cpu', weights_only=True), key, cfg, hashes)
            continue
        if subject != current:
            data, _ = load(subject, cfg)
            current = subject
            path.parent.mkdir(parents=True, exist_ok=True)
        saved = train_one(data, cfg, name, condition, seed)
        saved['subject'] = subject
        verify(saved,key,cfg,hashes)
        temp = path.with_suffix('.partial')
        try:
            torch.save(saved, temp)
            temp.rename(path)
        finally:
            temp.unlink(missing_ok=True)
        fresh += 1
        if i%5 == 0 or fresh == 1:
            eta = (perf_counter()-started)*(len(tasks)-i)/fresh/60
            print(f'{datetime.now():%H:%M:%S} {i}/{len(tasks)} {subject} {name} {condition} ETA {eta:.1f} min',flush=True)
    return run


def evaluate(run,cfg):
    if not all(checkpoint(run,k).is_file() for k in jobs(cfg)):
        raise ValueError('Incomplete training')
    rows, hashes, current = [], {}, None
    for key in jobs(cfg):
        s, name, condition, seed = key
        if s != current:
            data, _ = load(s,cfg,('test',))
            test = data['test']
            current = s
            predictions = {f'{speed}_{k}':test[speed][k] for speed in SPEEDS for k in ('time','y')}
        saved = torch.load(checkpoint(run,key), map_location='cpu', weights_only=True)
        verify(saved,key,cfg,hashes)
        preds = predict(saved,test,speed_order=SPEEDS,factory=model)
        for speed in SPEEDS:
            predictions[f'{name}_{condition}_{seed}_{speed}'] = preds[speed]
            rows.append(dict(subject=s,model=name,condition=condition,seed=seed,speed=speed,
                             step=saved['selected_step'], **scores(test[speed]['y'],preds[speed])))
        if (name,condition,seed) == (list(cfg['models'])[-1],cfg['conditions'][-1],cfg['seeds'][-1]):
            np.savez_compressed(run/'fits'/s/'predictions.npz', **predictions)
    with (run/'metrics.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Evaluated',len(rows),run,flush=True)
