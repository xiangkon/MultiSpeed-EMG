"""Train GTCA-Net with the default mixed loss or compare all six objectives."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.ultra_speed_decoding import matches_sources
from src.ultra_speed_decoding.cohort import extend_reference, waveform_cohort
from src.ultra_speed_decoding.gtca_losses import GTCA_LOSSES
from src.ultra_speed_decoding.raw_sat_study import (
    CONFIG, ROOT, SPEEDS, baseline_context, cache_training, configured_path,
    held_out, read_json, sha256, train_job, write_json,
)


def check_fit(folder, spec, condition, seed):
    result = read_json(folder/'result.json')
    loss = spec.get('trial_loss') if condition == 'mixed' else None
    expected = loss['name'] if loss else 'MSE'
    if (result['loss'] != expected or result['seed'] != seed or result['parameters'] != 62341
            or result['steps'] != 5000):
        raise ValueError(f'Unexpected fit in {folder}')
    if not all(sha256(folder/f) == digest for f, digest in result['files'].items()):
        raise ValueError(f'Fit checksum mismatch in {folder}')
    return result


def train(run, cache, options, configs, jobs, subjects, seeds, workers, single_key):
    planned = [(single_key, p, c, s) for p, c, s in product(subjects, SPEEDS, seeds)]
    planned.extend((key, p, 'mixed', s) for key, p, s in product(options, subjects, seeds))
    pending = []
    for key, person, condition, seed in planned:
        folder = run/key/'fits'/person/condition/f'seed_{seed}'
        if (folder/'result.json').exists():
            check_fit(folder, options[key], condition, seed)
        else:
            pending.append((key, person, condition, seed))
    done = len(planned) - len(pending)
    print(f'Verified {done}/{len(planned)} fits', flush=True)
    # Bound the lifetime of CUDA graph pools on Windows.
    wave_size = 12 * workers
    for start in range(0, len(pending), wave_size):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {}
            for key, person, condition, seed in pending[start:start+wave_size]:
                job = (person, condition, seed)
                task = pool.submit(train_job, run/key, cache/f'{person}.npz', job,
                                   options[key], configs[condition], jobs[f'{person}/{condition}'])
                tasks[task] = key
            for task in as_completed(tasks):
                job, result = task.result()
                done += 1
                print(f'{done}/{len(planned)}', tasks[task], *job, f"{result['seconds']:.1f}s", flush=True)


def evaluate(run, spec, data, dataset, options, manifest, reference, jobs):
    from src.ultra_speed_decoding.gtca_loss_evaluation import summarize

    single_root = (run/manifest['shared_single_fits']).parent
    common = {(p, c, s): single_root for p, c, s in product(data['subjects'], SPEEDS, spec['seeds'])}
    manifest['status'] = 'evaluating'
    write_json(run/'manifest.json', manifest)
    for key in options:
        folder = run/key
        for p, c, s in product(data['subjects'], spec['conditions'], spec['seeds']):
            source = common.get((p,c,s), folder)
            part = Path('fits')/p/c/f'seed_{s}'
            result = check_fit(source/part, options[key], c, s)
            parent = jobs[f'{p}/{c}'].get('schedule_reference', options[key]['mse_reference'])
            original = configured_path(parent)/part/'result.json'
            if result['schedule_sha256'] != read_json(original)['schedule_sha256']:
                raise ValueError(f'Unpaired schedule for {key} {part}')
        held_out(folder, dataset, data, spec['conditions'], spec['seeds'],
                 ablation=spec['ablation'], reused_fits=common, model_label='GTCA-Net')
        print('Evaluated', key, flush=True)
    with TemporaryDirectory(prefix='gtca_controls_') as tmp:
        if 'P05' in data['subjects']:
            folder = run/'reference_p05'
            for seed in spec['seeds']:
                check_fit(folder/'fits/P05/mixed'/f'seed_{seed}', manifest['identity']['p05_reference'],
                          'mixed', seed)
            held_out(folder, dataset, dict(data, subjects=['P05']), spec['conditions'], spec['seeds'],
                     ablation=spec['ablation'], reused_fits=common, model_label='GTCA-Net')
            reference = extend_reference(Path(tmp)/'reference', reference, folder/'subject_metrics.csv')
        results = summarize(run, reference, list(options))
    for row in results:
        print(row['variant'], [round(row[f'{s}_increase_pct'], 3) for s in SPEEDS], flush=True)
    outputs = [run/'summary.csv']
    if 'P05' in data['subjects']:
        outputs.extend(f for f in (run/'reference_p05').iterdir() if f.is_file())
    for key in options:
        outputs.extend(f for f in (run/key).iterdir() if f.is_file())
    manifest.update(status='evaluated', evaluation_files={
        f.relative_to(run).as_posix():sha256(f) for f in outputs})
    write_json(run/'manifest.json', manifest)


def main(run_id, workers, check, all_losses=False, legacy_11=False):
    config = CONFIG.with_name('gtca_loss_comparison.json')
    spec = read_json(config)
    protocol = config.with_name(spec['protocol'])
    base = read_json(protocol)
    reference = configured_path(spec['reference'])
    original = read_json(reference/'manifest.json')
    baseline = configured_path(base['baseline_study'])
    dataset, data, configs = baseline_context(baseline)
    assert spec['conditions'] == original['conditions'] == [*SPEEDS, 'mixed']
    assert original['status'] == 'evaluated' and original['training_configs'] == configs
    assert original['subjects'] == data['subjects'] and original['seeds'] == spec['seeds']
    assert sha256(dataset) == original['identity']['dataset_sha256']
    assert sha256(baseline) == original['identity']['baseline_sha256']
    assert spec['ablation'] == original['identity']['ablation']
    assert spec['losses']['mse'] is None and set(spec['losses']) == {'mse', *GTCA_LOSSES}
    default = spec['default_mixed_loss']
    selected = spec['losses'] if all_losses else {default:spec['losses'][default]}
    # Single-speed fits use ordinary MSE in train_job, regardless of the mixed objective.
    single_key = 'mse' if all_losses else default
    options = {key:dict(ablation=spec['ablation'], trial_loss=loss,
                        mse_reference=base['mse_reference'], variance_floor_uv2=base['variance_floor_uv2'])
               for key, loss in selected.items()}
    code = [Path(__file__), config, protocol]
    code.extend(ROOT/'src/ultra_speed_decoding'/name for name in (
        'raw_sat.py', 'raw_sat_study.py', 'temporal_components.py', 'gtca_losses.py',
        'structured_trial_losses.py', 'trial_losses.py', 'raw_ablation.py', 'extended_evaluation.py',
        'gtca_loss_evaluation.py', 'additional_models.py', '__init__.py'))
    identity = dict(config=spec, mixed_losses=list(options), dataset_sha256=sha256(dataset), baseline_sha256=sha256(baseline),
                    reference_manifest_sha256=sha256(reference/'manifest.json'),
                    code={p.relative_to(ROOT).as_posix():sha256(p) for p in code})
    shared = {k: v for k, v in original['identity']['code'].items() if k in identity['code']}
    current = {k: identity['code'][k] for k in shared}
    if not matches_sources(shared, current):
        raise ValueError('GTCA-Net training protocol differs from reference')
    run = configured_path(spec['output_root'])/run_id
    record = run/'manifest.json'
    jobs = read_json(baseline)['jobs']
    if not legacy_11:
        dataset, data, _ = waveform_cohort(data, jobs, identity)
        # The original scale-normalized comparison lacks P05 mixed fits only.
        loss = original['identity']['mixed_loss']['scale_normalized_mse']
        identity['p05_reference'] = dict(ablation=spec['ablation'], variance_floor_uv2=base['variance_floor_uv2'],
                                         trial_loss=dict(name='scale_normalized_mse', **loss))
    if record.exists():
        manifest = read_json(record)
        if manifest['identity'] != identity or manifest['status'] == 'evaluated':
            raise ValueError('Use a fresh run ID for completed runs or different training protocols')
    else:
        manifest = dict(identity=identity, subjects=data['subjects'], seeds=spec['seeds'],
                        conditions=spec['conditions'], training_configs=configs, dataset_manifest=str(dataset),
                        shared_single_fits=f'{single_key}/fits', training_options=options, status='training',
                        model='GTCA-Net', selection='minimum equal-speed validation MSE in physical units',
                        evaluation='frozen test cycles, mean over seeds then equal subject mean',
                        planned_fits=len(spec['seeds'])*(len(data['subjects'])*(len(SPEEDS)+len(options))
                                                       + int(not legacy_11)),
                        torch=str(torch.__version__), device=torch.cuda.get_device_name(), workers=workers)
    with TemporaryDirectory(prefix='gtca_loss_comparison_') as tmp:
        cache = Path(tmp)
        cache_training(cache, dataset, data)
        print(f"{len(data['subjects'])} subjects, {manifest['planned_fits']} fits", flush=True)
        if not check:
            run.mkdir(parents=True, exist_ok=record.exists())
            write_json(record, manifest)
        if not legacy_11:
            for seed in ([0] if check else spec['seeds']):
                train_job((cache if check else run)/'reference_p05', cache/'P05.npz', ('P05','mixed',seed),
                          identity['p05_reference'], configs['mixed'], jobs['P05/mixed'], steps=55 if check else None)
        if check:
            person = data['subjects'][0] if legacy_11 else 'P05'
            for key, option in options.items():
                _, result = train_job(cache/key, cache/f'{person}.npz', (person,'mixed',0), option,
                                      configs['mixed'], jobs[f'{person}/mixed'], steps=55)
                print(key, result['validation_mse_rad_s_squared'], flush=True)
            return
        train(run, cache, options, configs, jobs, data['subjects'], spec['seeds'], workers, single_key)
    evaluate(run, spec, data, dataset, options, manifest, reference, jobs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--legacy-11', action='store_true', help='Reproduce the original 11-person study')
    parser.add_argument('--workers', type=int, default=3, choices=range(1,5))
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--all-losses', action='store_true',
                        help='Run the six-loss comparison with shared single-speed fits')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        parser.error('Expected a directory name')
    main(args.run_id, args.workers, args.check, args.all_losses, args.legacy_11)
