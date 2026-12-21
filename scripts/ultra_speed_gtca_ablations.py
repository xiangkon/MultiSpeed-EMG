"""Run GTCA-Net A2, A3 and A4 with the archived Full and A6 controls."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.ultra_speed_decoding import raw_sat_study as study
from src.ultra_speed_decoding.data import ROOT, SPEEDS, configured_path, read_json, write_json
from src.ultra_speed_decoding.gtca_ablation_models import build_gtca_ablation
from src.ultra_speed_decoding.raw_sat_study import sha256


def fit_one(*args, steps=None):
    # Each worker runs one job at a time. Keep the archived training module unchanged.
    with patch.object(study, 'build_raw_sat', build_gtca_ablation):
        return study.train_job(*args, steps=steps)


def verify_fit(folder, condition, seed, parameters, options):
    result = read_json(folder/'result.json')
    loss = options['trial_loss'] if condition == 'mixed' else None
    expected = loss['name'] if loss else 'MSE'
    if (result['parameters'] != parameters or result['seed'] != seed
            or result['steps'] != 5000 or result['loss'] != expected
            or any(result['trial_loss_parameters'][k] != v for k, v in (loss or {}).items())):
        raise ValueError(f'Unexpected training settings in {folder}')
    for name in ('equal.pt', 'training.csv'):
        if sha256(folder/name) != result['files'][name]:
            raise ValueError(f'Damaged fit in {folder}')
    return result['schedule_sha256']


def train(run, cache, pending, options, configs, jobs, workers, check):
    def args(key, person, condition, seed):
        return (run/key, cache/f'{person}.npz', (person, condition, seed),
                options[key], configs[condition], jobs[f'{person}/{condition}'])
    if check:
        for key in options:
            for cond in ('normal', 'mixed'):
                _, result = fit_one(*args(key, pending[0][1], cond, 0), steps=55)
                print(key, cond, result['parameters'], result['validation_mse_rad_s_squared'], flush=True)
        return
    # Release the CUDA graph pools between waves on Windows.
    wave = workers * 12
    for start in range(0, len(pending), wave):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(fit_one, *args(*item)): item[0] for item in pending[start:start+wave]}
            for i, task in enumerate(as_completed(tasks), start+1):
                job, result = task.result()
                print(f'{i}/{len(pending)}', tasks[task], *job, f"{result['seconds']:.1f}s", flush=True)


def main(run_id, workers, check):
    config = study.CONFIG.with_name('gtca_ablations.json')
    spec = read_json(config)
    protocol = config.with_name(spec['protocol'])
    loss_spec = read_json(protocol)
    base = config.with_name(loss_spec['protocol'])
    baseline = configured_path(read_json(base)['baseline_study'])
    dataset, data, configs = study.baseline_context(baseline)
    archive = configured_path(spec['loss_run'])
    components = configured_path(spec['components_run'])
    full = read_json(archive/'manifest.json')
    previous = read_json(components/'manifest.json')
    subjects, conditions, seeds = data['subjects'], spec['conditions'], spec['seeds']
    if conditions != [*SPEEDS, 'mixed'] or len(subjects) != 11 or set(subjects) & {'P01','P05'}:
        raise ValueError('Unexpected ULTra evaluation scope')
    code = [Path(__file__).resolve(), config, protocol, base,
            ROOT/'src/ultra_speed_decoding/gtca_ablation_models.py']
    identity = dict(config=spec, dataset_sha256=sha256(dataset), baseline_sha256=sha256(baseline),
                    loss_manifest_sha256=sha256(archive/'manifest.json'),
                    components_manifest_sha256=sha256(components/'manifest.json'),
                    code={p.relative_to(ROOT).as_posix():sha256(p) for p in code})
    for record in (full, previous):
        if (record['status'] != 'evaluated' or record['subjects'] != subjects or record['seeds'] != seeds
                or any(record['training_configs'][c] != configs[c] for c in record['conditions'])
                or any(record['identity'][k] != identity[k] for k in ('dataset_sha256','baseline_sha256'))):
            raise ValueError('Archived training protocol does not match the current dataset')
        for name, digest in record['identity']['code'].items():
            if name.startswith('src/'):
                if sha256(ROOT/name) != digest:
                    raise ValueError(f'Archived implementation changed: {name}')
                identity['code'][name] = digest
    default = loss_spec['default_mixed_loss']
    original = full['training_options'][default]
    if (original['trial_loss'] != loss_spec['losses'][default] or default != spec['archived']['Full']
            or full['training_options']['mse']['trial_loss'] is not None):
        raise ValueError('Archived GTCA losses do not match')
    structures = spec['structures']
    options = {key:dict(original, ablation=entry['ablation']) for key, entry in structures.items()}
    run = configured_path(spec['output_root'])/run_id
    path = run/'manifest.json'
    planned = list(product(subjects, conditions, seeds))
    reused = {key:{(p,c,s):components/entry['ablation'] for p,c,s in planned
                   if c in spec['reuse'].get(key, [])} for key,entry in structures.items()}
    total = len(planned)*len(options)-sum(map(len,reused.values()))
    manifest = dict(identity=identity, subjects=subjects, seeds=seeds, conditions=conditions,
                    training_configs=configs, training_options=options, dataset_manifest=str(dataset),
                    selection='minimum equal-speed validation MSE in physical units',
                    evaluation='frozen test cycles, average seeds within subject, then equal subject mean',
                    planned_fits=total, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                    workers=workers, status='training')
    if path.exists() and not check:
        saved = read_json(path)
        if saved['identity'] != identity or saved['status'] == 'evaluated':
            raise ValueError('Use a new run ID for a changed protocol or a completed study')
        manifest = saved
    folders = {key:archive/name for key,name in spec['archived'].items()}
    for key, folder in folders.items():
        for name in ('subject_metrics.csv','subject_seed_means.csv','h1_performance_matrices.csv'):
            if sha256(folder/name) != full['evaluation_files'][f'{folder.name}/{name}']:
                raise ValueError(f'Archived {key} evaluation mismatch')
    pending = []
    schedules = {}
    for p,c,s in planned:
        part = Path('fits')/p/c/f'seed_{s}'
        schedule = verify_fit(folders['A6']/part, c, s, 62341, full['training_options']['mse'])
        if c == 'mixed' and verify_fit(folders['Full']/part, c, s, 62341, original) != schedule:
            raise ValueError(f'Unpaired reference schedules for {part}')
        schedules[p,c,s] = schedule
        for key, entry in structures.items():
            source = reused[key].get((p,c,s))
            folder = (source or run/key)/part
            if source is None and (check or not (folder/'result.json').exists()):
                pending.append((key,p,c,s))
            elif verify_fit(folder,c,s,entry['parameters'],options[key]) != schedule:
                raise ValueError(f'Unpaired batch schedule for {folder}')
    print(f'{total} new fits planned, {len(pending)} pending. Archived controls verified.', flush=True)
    if not check:
        run.mkdir(parents=True, exist_ok=path.exists())
        write_json(path, manifest)
    if pending:
        with TemporaryDirectory(prefix='gtca_ablation_') as tmp:
            cache = Path(tmp)
            study.cache_training(cache, dataset, data)
            train(cache if check else run, cache, pending, options, configs,
                  read_json(baseline)['jobs'], workers, check)
    if check:
        return
    manifest['status'] = 'evaluating'
    write_json(path, manifest)
    files = []
    for key, entry in structures.items():
        folder = folders[key] = run/key
        for p,c,s in planned:
            fit = reused[key].get((p,c,s),folder)/'fits'/p/c/f'seed_{s}'
            if verify_fit(fit,c,s,entry['parameters'],options[key]) != schedules[p,c,s]:
                raise ValueError(f'Unpaired batch schedule for {fit}')
        with patch.object(study, 'build_raw_sat', build_gtca_ablation):
            study.held_out(folder, dataset, data, conditions, seeds, ablation=entry['ablation'],
                           reused_fits=reused[key], model_label=f'GTCA-Net {key}')
        files.extend(f for f in folder.iterdir() if f.is_file())
        print('Evaluated', key, flush=True)
    from src.ultra_speed_decoding.gtca_ablation_evaluation import summarize
    files.extend(summarize(run, {key:folders[key] for key in ('Full', *structures, 'A6')}))
    manifest.update(status='evaluated', evaluation_files={p.relative_to(run).as_posix():sha256(p) for p in files},
                    evaluation_code_sha256=sha256(ROOT/'src/ultra_speed_decoding/gtca_ablation_evaluation.py'))
    write_json(path, manifest)
    print('Completed', run, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--workers', type=int, default=3, choices=range(1,5))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        parser.error('Expected a directory name')
    main(args.run_id, args.workers, args.check)
