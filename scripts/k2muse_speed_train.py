"""Run or resume K2MUSE Trial01 with five expanded or two original ULTra inputs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.k2muse_speed_decoding.training import SPEEDS, fit, predict, scores
from src.k2muse_speed_decoding.data import load_splits, subjects
from src.k2muse_speed_decoding.models import descriptions
from src.k2muse_speed_decoding.inputs import (TWO, ARCHITECTURES, build_model,
                                               select_inputs, source_files)
from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.training import new_run

import numpy as np
import scipy
import torch

CONFIG = ROOT/'configs/k2muse_speed_decoding/trial01.json'


def manifest(cfg):
    code = [Path(__file__).resolve(), *(ROOT/'src/k2muse_speed_decoding'/f'{k}.py'
            for k in ('training', 'data', 'models', 'inputs')),
            *(ROOT/'src'/p for p in ('motion_decoding/features.py', 'motion_decoding/models.py',
              'preprocessing/k2muse.py', 'ultra_speed_decoding/temporal_components.py'))]
    data = [ROOT/cfg['splits'], *(ROOT/cfg['dataset']/p for p in
            ('channels.csv', 'trials.csv', 'dataset_config.json'))]
    paired = tuple(cfg['channels']) == TWO
    if paired:
        code.extend(source_files())
    return dict(**cfg, subjects=subjects(ROOT/cfg['splits']),
                descriptions=ARCHITECTURES if paired else descriptions(),
                parameters={k: sum(p.numel() for p in build_model(k, cfg['channels']).parameters())
                            for k in cfg['models']},
                sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in code + data},
                python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), numpy=np.__version__, scipy=scipy.__version__,
                deterministic=True, validation='minimum MSE, equal weight per training speed',
                evaluation='all three held-out Trial01 test speeds, rad/s')


def atomic(path, write):
    temp = path.with_suffix(path.suffix+'.part')
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def dump_json(path, data):
    atomic(path, lambda p: p.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                  allow_nan=False)+'\n', encoding='utf-8'))


def write_rows(path, rows):
    def write(p):
        with p.open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, write)


def execute(cfg, resume):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = manifest(cfg)
    if resume:
        run = resume.resolve()
        prior = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if any(prior[k] != v for k, v in record.items()):
            raise ValueError('Run configuration, data, code or environment changed')
        if prior['status'] == 'complete':
            raise ValueError('This run has already finished')
        record = prior
    else:
        run = new_run(ROOT/cfg['output'], cfg['method_version'])
        record.update(status='running', started=datetime.now().astimezone().isoformat())
        dump_json(run/'manifest.json', record)
    print('RUN', run, flush=True)
    total = len(record['subjects'])*len(cfg['seeds'])*len(cfg['models'])*len(cfg['conditions'])
    metrics, hashes = [], {}
    start = perf_counter()
    fresh = 0
    for seed in cfg['seeds']:
        for subject in record['subjects']:
            folder = run/'fits'/subject
            folder.mkdir(parents=True, exist_ok=True)
            data = load_splits(ROOT/cfg['dataset'], ROOT/cfg['splits'], subject, ('train','val','test'))
            data = select_inputs(data, cfg['channels'])
            for model in cfg['models']:
                for condition in cfg['conditions']:
                    key = dict(subject=subject, model=model, condition=condition, seed=seed)
                    path = folder/f'{model}_{condition}_{seed}.pt'
                    exists = path.exists()
                    if exists:
                        if not resume:
                            raise FileExistsError(path)
                        result = torch.load(path, map_location='cpu', weights_only=True)
                        if (any(result[k] != v for k, v in key.items()) or result['steps'] != cfg['updates']
                                or len(result['metrics']) != 3):
                            raise ValueError(f'Checkpoint mismatch {path}')
                    else:
                        result = fit(data['train'], data['val'], model, condition, seed, cfg)
                        predicted = predict(result, data['test'])
                        rows = [dict(**key, speed=s, **scores(data['test'][s]['y'], predicted[s]),
                                     selected_step=result['selected_step'], validation_mse=result['validation_mse'],
                                     schedule_sha256=result['schedule_sha256']) for s in SPEEDS]
                        result.update(subject=subject, metrics=[{k:v.item() if isinstance(v, np.generic) else v
                                      for k,v in row.items()} for row in rows],
                                      predictions={s:torch.from_numpy(predicted[s].copy()) for s in SPEEDS})
                        atomic(path, lambda p: torch.save(result, p))
                        fresh += 1
                    pairs = (subject, condition, seed)
                    if hashes.setdefault(pairs, result['schedule_sha256']) != result['schedule_sha256']:
                        raise RuntimeError('Model batch schedules disagree')
                    metrics.extend(result['metrics'])
                    count = len(metrics)//3
                    if not exists:
                        remaining = (perf_counter()-start)*(total-count)/fresh/60
                        print(f'{datetime.now():%H:%M:%S} {count}/{total} {subject} {model} {condition} s{seed}'
                              f' {result["seconds"]:.2f}s best={result["selected_step"]} ETA={remaining:.1f}min',
                              flush=True)
            if fresh:
                write_rows(run/'metrics.csv', metrics)
        print(f'SEED {seed} COMPLETE', flush=True)
    if len(metrics) != 3*total:
        raise RuntimeError('Incomplete result matrix')
    write_rows(run/'metrics.csv', metrics)
    record.update(status='complete', completed=datetime.now().astimezone().isoformat(), fits=total,
                  metrics_sha256=sha256(run/'metrics.csv'))
    dump_json(run/'manifest.json', record)
    print('COMPLETE', run, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path, help='Existing interrupted run directory')
    parser.add_argument('--two-channel', action='store_true',
                        help='Use RF and BF with the original ULTra networks')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    if args.two_channel:
        config.update(method_version='k2muse_trial01_rf_bf_ultra_v1', channels=list(TWO))
    execute(config, args.resume)
