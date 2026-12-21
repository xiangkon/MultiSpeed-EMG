"""Shared training and evaluation runner for ULTra CNN-LSTM ablations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import scipy
import torch

from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.additional_models import code_hashes
from src.ultra_speed_decoding.data import ROOT, SPEEDS, configured_path, write_json
from src.ultra_speed_decoding.evaluation import write_csv
from src.ultra_speed_decoding.raw_ablation import (
    fit, historical_predictions, load_trial_inputs, model_summary, predict, preflight,
)
from src.ultra_speed_decoding.raw_ablation_evaluation import save_evaluation, score
from src.ultra_speed_decoding.training import new_run


def inputs_for(dataset_path, data, subject, splits, speeds=SPEEDS, candidate='Raw', input_config=None):
    td6 = input_config if candidate == 'TD6' else None
    return {s: load_trial_inputs(dataset_path, data, subject, s, splits, td6, candidate == 'SC') for s in speeds}


def train_job(run, dataset_path, data, subject, condition, model, config, seeds, device, variance_floor,
              input_config=None):
    inputs = inputs_for(dataset_path, data, subject, ('train', 'validation'),
                        config['training_speeds'], model, input_config)
    entries, logs = fit(inputs, condition, model, config, seeds, device, variance_floor)
    job = run/'checkpoints'/subject/condition/model
    job.mkdir(parents=True, exist_ok=False)
    checkpoint = job/'model.pt'
    torch.save({'models': entries, 'network': config['network'],
                'representation': model, 'target_unit': 'rad/s',
                **({'input_config': input_config} if model in ('SC', 'TD6') else {})}, checkpoint)
    return sha256(checkpoint), [{'subject': subject, **r} for r in logs]


def smoke_test(dataset_path, data, subject, configs, candidate, device, variance_floor, input_config):
    inputs = inputs_for(dataset_path, data, subject, ('train', 'validation'),
                        candidate=candidate, input_config=input_config)
    for condition in (('mixed',) if candidate == 'SC' else ('slow', 'mixed')):
        config = {**configs[condition], 'training': {**configs[condition]['training'], 'updates': 2}}
        entries, _ = fit(inputs, condition, candidate, config, [0], device, variance_floor)
        for speed in config['training_speeds']:
            test = inputs[speed]['validation']
            output = predict(entries[0], test[candidate], config['network'], speed if candidate == 'SC' else None)
            if output.shape != test['y'].shape or not np.isfinite(output).all():
                raise ValueError(f'Invalid validation prediction for {subject}/{condition}/{candidate}/{speed}')
        print(f'Smoke passed: {subject}/{condition}/{candidate}', flush=True)


def main(default_config, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', type=Path, default=default_config)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--workers', type=int, default=6, help='parallel training processes (default: 6)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='verify provenance, input alignment and shapes')
    mode.add_argument('--smoke', action='store_true', help='two updates per P02 trial condition in the smoke check')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in the active Python environment')
    torch.set_num_threads(1)
    spec, baseline_path, dataset_path, data, configs = preflight(args.config)
    candidate = spec.get('candidate', 'Raw')
    input_config = spec['models'][candidate]
    conditioned = candidate == 'SC'
    variance_floor = spec.get('raw_variance_floor_uv2')
    baseline_predictions = historical_predictions(baseline_path, dataset_path, data, configs)
    summary = model_summary(configs['mixed']['network'], candidate, spec['models'][candidate]['features_per_muscle'])
    subjects, conditions = data['subjects'], spec['conditions']
    seeds = configs['mixed']['training']['seeds']
    print(f'Verified frozen dataset and TD test predictions. Training {candidate} on {device}.', flush=True)
    for row in summary:
        print(f"{row['model']} {row['layer']} {row['shape']} ({row['trainable_parameters']} total parameters)")
    if args.check:
        for subject in subjects:
            inputs_for(dataset_path, data, subject, ('train', 'validation', 'test'),
                       candidate=candidate, input_config=input_config)
            print(f'Verified alignment: {subject}', flush=True)
        print('Read-only preflight passed.', flush=True)
        return
    smoke_test(dataset_path, data, subjects[0], configs, candidate, device, variance_floor, input_config)
    if args.smoke:
        return

    run = new_run(configured_path(spec['output_root']), spec['method_version'])
    sources = [Path(__file__).resolve(), ROOT/'src/ultra_speed_decoding/raw_ablation.py',
               ROOT/'src/ultra_speed_decoding/raw_ablation_evaluation.py',
               ROOT/'src/ultra_speed_decoding/raw_ablation_figures.py',
               ROOT/'src/ultra_speed_decoding/speed_conditioned.py',
               ROOT/'src/ultra_speed_decoding/evaluation.py',
               ROOT/'src/ultra_speed_decoding/low_speed_analysis.py']
    manifest = dict(status='training', config=spec, config_sha256=sha256(args.config), command=sys.argv,
                    baseline_study=str(baseline_path), baseline_sha256=sha256(baseline_path),
                    dataset_manifest=str(dataset_path), dataset_sha256=sha256(dataset_path),
                    dataset_fingerprint=data['fingerprint'], subjects=subjects, seeds=seeds,
                    device=device, workers=args.workers, training_configs=configs,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, torch=str(torch.__version__)),
                    td_source='historical CNN-LSTM predictions in baseline_study',
                    sampler='baseline NumPy RNG rule and seeds; historical batch index logs were not replayed',
                    code_sha256={**code_hashes(), **{p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}},
                    completed_jobs={})
    write_json(run/'manifest.json', manifest)
    write_csv(run/'model_summary.csv', summary)
    print(f'Formal run: {run} ({args.workers} training workers)', flush=True)
    try:
        history = []
        executor = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
        try:
            jobs = {
                executor.submit(train_job, run, dataset_path, data, subject, condition, candidate,
                                configs[condition], seeds, device, variance_floor, input_config):
                    f'{subject}/{condition}/{candidate}'
                for subject in subjects for condition in conditions
            }
            for future in as_completed(jobs):
                key = jobs[future]
                checkpoint_hash, job_history = future.result()
                log_path = run/'training_logs.csv'
                first_job = not log_path.exists()
                with log_path.open('a', encoding='utf-8-sig' if first_job else 'utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(job_history[0]))
                    if first_job:
                        writer.writeheader()
                    writer.writerows(job_history)
                history.extend(job_history)
                manifest['completed_jobs'][key] = checkpoint_hash
                write_json(run/'manifest.json', manifest)
                print(f'Completed {key} ({len(seeds)} seeds)', flush=True)
        finally:
            executor.shutdown(cancel_futures=True)
        manifest['status'] = 'evaluating'
        write_json(run/'manifest.json', manifest)
        metrics, predictions = [], []
        for subject in subjects:
            trials = {s: item['test'] for s, item in inputs_for(
                dataset_path, data, subject, ('test',), candidate=candidate, input_config=input_config).items()}
            for s, trial in trials.items():
                scope = data['scope'][subject][s]
                boundaries = scope['splits']['test']['cycle_boundaries_seconds']
                trial.update(trial=scope['trial'], cycle=np.searchsorted(boundaries[1:], trial['time'], side='right')+1)
            if conditioned:
                for speed in SPEEDS:
                    for seed in seeds:
                        outputs = {speed: baseline_predictions[subject, speed, seed, speed]}
                        rows, points = score(subject, 'TD', speed, seed, trials, outputs,
                                             data['speed_bins'][subject], include_trial_labels=True)
                        metrics.extend(rows)
                        predictions.extend(points)
            for condition in conditions:
                checkpoint = run/'checkpoints'/subject/condition/candidate/'model.pt'
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                speeds = configs[condition]['training_speeds']
                for entry in saved['models']:
                    seed = entry['seed']
                    new = {s: predict(entry, trials[s][candidate], saved['network'],
                                      s if conditioned else None) for s in speeds}
                    td = {s: baseline_predictions[subject, condition, seed, s] for s in speeds}
                    for model, outputs in [('TD', td), (candidate, new)]:
                        rows, points = score(subject, model, condition, seed, trials, outputs,
                                             data['speed_bins'][subject], include_trial_labels=conditioned)
                        metrics.extend(rows)
                        predictions.extend(points)
        write_csv(run/'predictions.csv', predictions)
        h1, h2, diffs = save_evaluation(run, subjects, metrics, seeds, spec['statistics'], candidate)
        from src.ultra_speed_decoding.raw_ablation_figures import render
        render(run, subjects[0], seeds[0], predictions, history, h1, h2, diffs, candidate)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        write_json(run/'manifest.json', manifest)
    print(f'Complete: {run}', flush=True)

