"""Run GTCA-Net ablations, supplementary readouts or the joint muscle stem control."""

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

from src.ultra_speed_decoding import previous_sources, raw_sat_study as study
from src.ultra_speed_decoding.cohort import LEGACY_SUBJECTS, extend_reference, waveform_cohort
from src.ultra_speed_decoding.data import ROOT, SPEEDS, configured_path, read_json, write_json
from src.ultra_speed_decoding.gtca_interval import build_model as build_gtca_ablation
from src.ultra_speed_decoding.raw_sat_study import sha256


# The published A1 and readout runs tracked these parts of gtca_ablation_models separately.
_MERGED_MODELS = {
    'src/ultra_speed_decoding/gtca_joint_stem.py': '36be45c5854548116b0d7811c7ff2c062436201bad841b3945f09579107ff08f',
    'src/ultra_speed_decoding/gtca_readout_models.py': '7f2bdbeb2dd7979f35ace4a40866e23641b97131e5874a87d8d0f7157f530acf',
}


def reference_sources(record):
    """Verify the reference revision and record the actual sources used for a new run."""
    saved = {k: v for k, v in record['identity']['code'].items() if k.startswith('src/')}
    current = {name: sha256(ROOT/name) for name in saved if name not in _MERGED_MODELS}
    if saved == current:
        return current
    previous = previous_sources(current)
    if previous and 'src/ultra_speed_decoding/gtca_ablation_models.py' in previous:
        previous.update({name: value for name, value in _MERGED_MODELS.items() if name in saved})
    if saved != previous:
        raise ValueError(f'Archived implementation changed: {[k for k in saved if saved[k] != current.get(k)]}')
    return current


def fit_one(run, data_file, job, options, config, reference, *, steps=None):
    # Each worker runs one job at a time. Keep the archived training module unchanged.
    with patch.object(study, 'build_raw_sat', build_gtca_ablation):
        return study.train_job(run, data_file, job, options, config, reference, steps=steps)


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
                person = 'P05' if 'P05/mixed' in jobs else pending[0][1]
                _, result = fit_one(*args(key, person, cond, 0), steps=55)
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


def comparison_sources(selection, identity, folders):
    """Resolve the reported variants, including the endpoint-only A4."""
    record = read_json(selection)
    if record['status'] != 'evaluated' or record['dataset_sha256'] != identity['dataset_sha256']:
        raise ValueError('Unexpected joint stem reference study')
    identity['comparison_manifest_sha256'] = sha256(selection)
    sources = {k: configured_path(v) for k, v in record['source_folders'].items()}
    if (set(sources) != {'Full', 'A2', 'A3', 'A4', 'A6'}
            or any(sources[key] != folder for key, folder in folders.items())
            or sources['A4'].name != 'A4c'):
        raise ValueError('Expected Full, A2, A3, last-token A4 and A6')
    for name, digest in record['source_manifests'].items():
        if sha256(configured_path(name)) != digest:
            raise ValueError(f'Changed reference manifest: {name}')
    return sources


def main(run_id, workers, check, readouts=False, joint_stem=False, legacy_11=False, encoding=False,
         interval=False):
    config = study.CONFIG.with_name('gtca_ablations.json')
    spec = read_json(config)
    if encoding:
        if legacy_11 or joint_stem or readouts:
            raise ValueError('Encoding controls require the complete P02-P13 cohort')
        extension = config.with_name('gtca_encoding.json')
        spec.update(read_json(extension))
    if interval:
        if legacy_11 or joint_stem or readouts or encoding:
            raise ValueError('Interval ablations require the complete P02-P13 cohort')
        extension = config.with_name('gtca_interval_ablations.json')
        spec.update(read_json(extension))
    if readouts or joint_stem:
        extension = config.with_name('gtca_joint_stem.json' if joint_stem else 'gtca_readouts.json')
        spec.update(read_json(extension))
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
    if conditions != [*SPEEDS, 'mixed'] or subjects != LEGACY_SUBJECTS:
        raise ValueError('Unexpected ULTra evaluation scope')
    package = ROOT/'src/ultra_speed_decoding'
    code = [Path(__file__).resolve(), config, protocol, base, package/'gtca_ablation_models.py',
            package/'__init__.py', package/'additional_models.py']
    if readouts or joint_stem:
        code.append(extension)
    if encoding or interval:
        code.extend([extension, package/'gtca_encoding.py', package/'data.py', package/'evaluation.py'])
    code.append(package/'gtca_interval.py')
    if interval:
        code.extend([package/'gtca_no_channel.py', package/'gtca_loss_search.py', package/'training.py'])
    identity = dict(config=spec, dataset_sha256=sha256(dataset), baseline_sha256=sha256(baseline),
                    loss_manifest_sha256=sha256(archive/'manifest.json'),
                    components_manifest_sha256=sha256(components/'manifest.json'),
                    code={p.relative_to(ROOT).as_posix():sha256(p) for p in code})
    archives = [full, previous]
    folders = {key:archive/name for key,name in spec['archived'].items()}
    if joint_stem:
        folders = comparison_sources(configured_path(spec['comparison_manifest']), identity, folders)
        for directory in sorted({folders[k].parent for k in ('A2','A3','A4')}):
            archives.append(read_json(directory/'manifest.json'))
    if readouts:
        prior = configured_path(spec['ablation_run'])
        identity['ablation_manifest_sha256'] = sha256(prior/'manifest.json')
        prior_run = read_json(prior/'manifest.json')
        archives.append(prior_run)
    for record in archives:
        if (record['status'] != 'evaluated' or record['subjects'] != subjects or record['seeds'] != seeds
                or any(record['training_configs'][c] != configs[c] for c in record['conditions'])
                or any(record['identity'][k] != identity[k] for k in ('dataset_sha256','baseline_sha256'))):
            raise ValueError('Archived training protocol does not match the current dataset')
        identity['code'].update(reference_sources(record))
    default = spec['archived']['Full']
    original = full['training_options'][default]
    if (original['trial_loss'] != loss_spec['losses'][default] or default != spec['archived']['Full']
            or full['training_options']['mse']['trial_loss'] is not None):
        raise ValueError('Archived GTCA losses do not match')
    jobs = read_json(baseline)['jobs']
    structures = dict(spec['structures'])
    if not legacy_11:
        dataset, data, extra = waveform_cohort(data, jobs, identity)
        subjects = data['subjects']
        if readouts:
            structures['A4a'] = dict(ablation='c07_gated_convolution', parameters=60261)
    if interval:
        from src.ultra_speed_decoding.gtca_interval import run_interval
        return run_interval(configured_path(spec['output_root'])/run_id, workers, check, spec, identity,
                            dataset, data, configs, jobs, original, train, verify_fit)
    options = {key:dict(original, ablation=entry['ablation']) for key, entry in structures.items()}
    if encoding:
        from src.ultra_speed_decoding.gtca_encoding import verify_references
        mean_dir = verify_references(spec, identity, options, configs, subjects)
    run = configured_path(spec['output_root'])/run_id
    path = run/'manifest.json'
    planned = list(product(subjects, conditions, seeds))
    reused = {key:{(p,c,s):components/entry['ablation'] for p,c,s in planned
                   if p in LEGACY_SUBJECTS and c in spec['reuse'].get(key, [])} for key,entry in structures.items()}
    if encoding:
        reused['Mean'] = {job:mean_dir for job in planned if job[0] != 'P05'}
    if readouts and not legacy_11:
        reused['A4a'] = {(p,c,s): components/'c07_gated_convolution' if c=='slow' else prior/'A4'
                         for p,c,s in planned if p in LEGACY_SUBJECTS}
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
    if joint_stem:
        manifest['source_folders'] = {k:v.relative_to(ROOT).as_posix()
                                      for k,v in dict(folders, A1=run/'A1').items()}
    if readouts:
        if (prior_run['training_options']['A4'] != dict(original, ablation='c07_gated_convolution')
                or prior_run['identity']['components_manifest_sha256'] != identity['components_manifest_sha256']
                or prior_run['identity']['loss_manifest_sha256'] != identity['loss_manifest_sha256']):
            raise ValueError('A4a must use the original c07 training protocol')
        folders['A4a'] = prior/'A4'
        manifest['readout_references'] = {'Full':str(folders['Full']), 'A4a':str(folders['A4a'])}
    if encoding:
        manifest['variants'] = dict(Full='GTCA-Net', A1='no channel branches', A2='no temporal blocks',
                                    A3='last token', A4='mixed MSE', Mean='uniform pooling')
        manifest['new_fits'] = {'A2':len(planned), 'Mean':len(planned)-len(reused['Mean'])}
        manifest['inference'] = dict(main=['A1','A2','A3','A4'], expanded=['A1','A2','A3','A4','Mean'],
            direct=['A2 vs A1','A3 vs Mean'], test='two-sided exact paired Wilcoxon, Holm per family',
            unit='subject', bootstrap_resamples=10000, statistics_seed=20261221)
    for key, folder in folders.items():
        archived_files = read_json(folder.parent/'manifest.json')['evaluation_files']
        for name in ('subject_metrics.csv','subject_seed_means.csv','h1_performance_matrices.csv'):
            if sha256(folder/name) != archived_files[f'{folder.name}/{name}']:
                raise ValueError(f'Archived {key} evaluation mismatch')
    pending = []
    schedules = {}
    for p,c,s in planned:
        part = Path('fits')/p/c/f'seed_{s}'
        mse = (extra/('A6' if c=='mixed' else 'Full')) if p=='P05' else folders['A6']
        complete = extra/'Full' if p=='P05' else folders['Full']
        schedule = verify_fit(mse/part, c, s, 62341, full['training_options']['mse'])
        if c == 'mixed' and verify_fit(complete/part, c, s, 62341, original) != schedule:
            raise ValueError(f'Unpaired reference schedules for {part}')
        if readouts and p in LEGACY_SUBJECTS:
            source = components/'c07_gated_convolution' if c == 'slow' else folders['A4a']
            if verify_fit(source/part, c, s, 60261, prior_run['training_options']['A4']) != schedule:
                raise ValueError(f'Unpaired A4a schedule for {part}')
        schedules[p,c,s] = schedule
        for key, entry in structures.items():
            source = reused[key].get((p,c,s))
            folder = (source or run/key)/part
            if source is None and (check or not (folder/'result.json').exists()):
                pending.append((key,p,c,s))
            elif verify_fit(folder,c,s,entry['parameters'],options[key]) != schedule:
                raise ValueError(f'Unpaired batch schedule for {folder}')
    print(f'{len(subjects)} subjects, {total} new fits planned, {len(pending)} pending. Archived controls verified.', flush=True)
    if not check:
        run.mkdir(parents=True, exist_ok=path.exists())
        write_json(path, manifest)
    if pending:
        with TemporaryDirectory(prefix='gtca_ablation_') as tmp:
            cache = Path(tmp)
            study.cache_training(cache, dataset, data)
            train(cache if check else run, cache, pending, options, configs,
                  jobs, workers, check)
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
            scope = dict(data, subjects=['P05']) if encoding and key == 'Mean' else data
            study.held_out(folder, dataset, scope, conditions, seeds, ablation=entry['ablation'],
                           reused_fits=reused[key], model_label=f'GTCA-Net {key}')
        files.extend(f for f in folder.iterdir() if f.is_file())
        print('Evaluated', key, flush=True)
    if encoding:
        from src.ultra_speed_decoding import gtca_encoding_evaluation as evaluation
        root = run.parent.parent
        for source in evaluation.reference_metrics(root).values():
            if sha256(source) != identity['metric_inputs'][source.relative_to(ROOT).as_posix()]:
                raise ValueError(f'Changed reference metrics: {source}')
        files.extend(evaluation.summarize_encoding(run, root))
    else:
        from src.ultra_speed_decoding import gtca_ablation_evaluation as evaluation
        if joint_stem:
            summarize, variants = evaluation.summarize_joint, evaluation.JOINT_VARIANTS
        elif readouts:
            summarize, variants = evaluation.summarize_readouts, evaluation.READOUT_VARIANTS
        else:
            summarize, variants = evaluation.summarize, evaluation.VARIANTS
        with TemporaryDirectory(prefix='gtca_references_') as tmp:
            comparisons = {key: folders[key] for key in variants}
            if not legacy_11:
                for key in variants:
                    if key not in structures:
                        comparisons[key] = extend_reference(Path(tmp)/key, folders[key], extra/'p05_metrics.csv', key)
            files.extend(summarize(run, comparisons))
    manifest.update(status='evaluated', evaluation_files={p.relative_to(run).as_posix():sha256(p) for p in files},
                    evaluation_code_sha256=sha256(Path(evaluation.__file__)))
    write_json(path, manifest)
    print('Completed', run, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--legacy-11', action='store_true', help='Reproduce the original 11-person study')
    parser.add_argument('--workers', type=int, default=3, choices=range(1,5))
    parser.add_argument('--check', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--interval', action='store_true',
                      help='Use the selected interval-mean loss for the five paper ablations')
    mode.add_argument('--encoding', action='store_true',
                      help='Bypass the two temporal blocks and complete mean pooling for P05')
    mode.add_argument('--readouts', action='store_true',
                      help='Train A4b and A4c and compare with archived Full and A4a')
    mode.add_argument('--joint-stem', action='store_true',
                      help='Train A1 and compare the five reported ablations against Full')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        parser.error('Expected a directory name')
    main(args.run_id, args.workers, args.check, args.readouts, args.joint_stem, args.legacy_11,
         args.encoding, args.interval)
