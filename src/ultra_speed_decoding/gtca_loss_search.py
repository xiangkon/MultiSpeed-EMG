"""Mixed GTCA losses with no tunable speed weights or smoothing scale."""

import csv
from itertools import product
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import raw_sat_study as study
from .gtca_losses import NORMALIZED
from .data import ROOT, SPEEDS, configured_path, read_json, sha256, write_json


def weights_for(rule, rms):
    """Use only the ordered speed levels or the participant's training target RMS."""
    rms = np.asarray(rms, dtype=float)
    if rms.shape != (len(SPEEDS),) or not np.isfinite(rms).all() or np.any(rms < 0):
        raise ValueError('Expected one nonnegative, finite training RMS per speed')
    size = len(rms)
    if rule == 'uniform':
        weights = np.ones(size)
    elif rule == 'interval_mean':
        # Average the mean loss on every nonempty contiguous interval of speeds.
        weights = np.zeros(size)
        for start in range(size):
            for stop in range(start + 1, size + 1):
                weights[start:stop] += 1 / (stop - start)
    else:
        if rule == 'rank_distance':
            locations = np.arange(size, dtype=float)
        elif rule == 'rms_distance':
            locations = rms
        elif rule == 'log_rms_distance':
            if np.any(rms == 0):
                raise ValueError('Log distances require positive training RMS')
            locations = np.log(rms)
        else:
            raise ValueError(f'Unknown speed-weighting rule: {rule}')
        distances = np.abs(locations[:, None] - locations).sum(axis=1)
        weights = np.ones(size) if not distances.any() else 1 / distances
    return (weights / weights.sum()).tolist()


def training_options(cache, subjects, rules, cfg, option):
    if cfg['matched_to'] is not None or cfg['training_speeds'] != list(SPEEDS):
        raise ValueError('This search uses the full training pool at each speed')
    options = {key: {} for key in rules}
    scales = {}
    for person in subjects:
        with np.load(cache/f'{person}.npz') as values:
            rms = [float(np.sqrt(np.mean(values[f'train_{s}_y'].astype(float)**2))) for s in SPEEDS]
        scales[person] = dict(zip(SPEEDS, rms))
        for key in rules:
            loss = (dict(name=key) if key in NORMALIZED else
                    dict(name='group_rmse', weights=weights_for(key, rms), smoothing_rad_s=0.))
            options[key][person] = dict(option, trial_loss=loss)
    return options, scales


def validation_rmse(folder, result, speeds):
    with (folder/'training.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    best = min(rows, key=lambda r: float(r['validation_mse_rad_s_squared']))
    if (int(best['step']) != result['selected_step'] or
            float(best['validation_mse_rad_s_squared']) != result['validation_mse_rad_s_squared']):
        raise ValueError(f'Incorrect validation checkpoint for {folder}')
    return [sqrt(float(best[f'validation_{s}_mse'])) for s in speeds]


def validation_ranking(run, options, people, seeds, single, schedules, check_fit):
    """Rank using validation predictions at the original MSE-selected checkpoints."""
    scores = {}
    for key, by_person in options.items():
        values = []
        for p, seed in product(people, seeds):
            folder = run/key/'fits'/p/'mixed'/f'seed_{seed}'
            result = check_fit(folder, by_person[p], 'mixed', seed)
            loss = result['trial_loss_parameters']
            if (result['schedule_sha256'] != schedules[p,seed] or
                    any(loss[k] != v for k,v in by_person[p]['trial_loss'].items())):
                raise ValueError(f'Changed schedule or loss for {folder}')
            values.append(validation_rmse(folder, result, SPEEDS))
        grouped = np.mean(values, axis=0)
        change = 100 * (grouped/single - 1)
        scores[key] = dict(mixed_rmse=grouped.tolist(), increase_pct=change.tolist(),
                           worst_increase_pct=float(max(change)))
    return dict(single_rmse=single.tolist(), candidates=scores,
                selected=min(scores, key=lambda k: scores[k]['worst_increase_pct']))


def run_search(run, workers, check, spec, configs, identity, dataset, data, jobs,
               option, train, check_fit, *, normalized=False):
    config = study.CONFIG.with_name('gtca_loss_search.json')
    design = read_json(config)
    if normalized:
        design.update(method_version='gtca_group_normalized_v1', candidates=list(NORMALIZED))
    people, seeds, rules = data['subjects'], spec['seeds'], design['candidates']
    archived = run.parent/design['reference_run']
    prior = read_json(archived/'manifest.json')
    if (prior['status'] != 'evaluated' or prior['subjects'] != people or prior['seeds'] != seeds
            or prior['training_configs'] != configs
            or prior['identity']['dataset_sha256'] != identity['dataset_sha256']
            or any(prior['training_options']['Equal'][k] != v for k, v in option.items()
                   if k != 'trial_loss')):
        raise ValueError('Mixed training differs from the paired cohort')
    inputs = dict(prior['identity']['metric_inputs'])
    metric = 'Equal/subject_metrics.csv'
    inputs[(archived/metric).relative_to(ROOT).as_posix()] = prior['evaluation_files'][metric]
    for name, digest in inputs.items():
        if sha256(configured_path(name)) != digest:
            raise ValueError(f'Changed reference: {name}')
    package = Path(__file__).parent
    for path in [config, Path(__file__), package/'gtca_encoding_evaluation.py',
                 package/'gtca_ablation_evaluation.py', package/'data.py', package/'training.py',
                 package/'evaluation.py']:
        identity['code'][path.relative_to(ROOT).as_posix()] = sha256(path)
    identity.update(method_version=design['method_version'], search=design, mixed_losses=rules,
                    metric_inputs=inputs, equal_manifest_sha256=sha256(archived/'manifest.json'))
    schedules, single = {}, []
    for p, seed in product(people, seeds):
        common = Path(prior['shared_single_fits']['P05' if p == 'P05' else 'others'])
        values = []
        for speed in SPEEDS:
            folder = common/p/speed/f'seed_{seed}'
            saved = check_fit(folder, {}, speed, seed)
            values.extend(validation_rmse(folder, saved, [speed]))
        single.append(values)
        folder = archived/'Equal/fits'/p/'mixed'/f'seed_{seed}'
        saved = check_fit(folder, prior['training_options']['Equal'], 'mixed', seed)
        schedules[p,seed] = saved['schedule_sha256']
    record = run/'manifest.json'
    with TemporaryDirectory(prefix='gtca_search_') as tmp:
        cache = Path(tmp)
        study.cache_training(cache, dataset, data)
        options, scales = training_options(cache, people, rules, configs['mixed'], option)
        if check:
            for key in rules:
                _, result = study.train_job(cache/key, cache/'P05.npz', ('P05','mixed',0),
                    options[key]['P05'], configs['mixed'], jobs['P05/mixed'], steps=55)
                print(key, result['trial_loss_parameters'], result['validation_mse_rad_s_squared'], flush=True)
            return
        if record.exists():
            manifest = read_json(record)
            if (manifest['identity'] != identity or manifest['training_options'] != options
                    or manifest['status'] == 'evaluated'):
                raise ValueError('Use a fresh run ID for completed or changed runs')
        else:
            run.mkdir(parents=True)
            manifest = dict(identity=identity, subjects=people, seeds=seeds, conditions=['mixed'],
                training_configs=configs, training_options=options, training_target_rms=scales,
                dataset_manifest=str(dataset), shared_single_fits=prior['shared_single_fits'],
                selection=prior['selection'], evaluation=prior['evaluation'],
                validation_selection=design['selection'], status='training',
                planned_fits=len(schedules)*len(rules), workers=workers,
                torch=str(torch.__version__), device=torch.cuda.get_device_name())
            write_json(record, manifest)
        train(run, cache, options, configs, jobs, people, seeds, workers, None, by_subject=True)
    validation = validation_ranking(run, options, people, seeds, np.mean(single, axis=0),
                                    schedules, check_fit)
    if manifest.get('validation', validation) != validation:
        raise ValueError('The validation ranking has changed')
    manifest.update(status='evaluating', validation=validation)
    write_json(record, manifest)
    print('Locked validation selection:', validation, flush=True)
    files = []
    for key in rules:
        folder = run/key
        study.held_out(folder, dataset, data, ['mixed'], seeds, ablation=spec['ablation'])
        files.extend(p for p in folder.iterdir() if p.is_file())
    from . import gtca_search_evaluation as evaluation
    for path in evaluation.search_references(run.parent.parent).values():
        if sha256(path) != inputs[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f'Changed reference: {path}')
    files.extend(evaluation.summarize_search(run, run.parent.parent, rules))
    manifest.update(status='evaluated', evaluation_code_sha256=sha256(Path(evaluation.__file__)),
                    evaluation_files={p.relative_to(run).as_posix():sha256(p) for p in files})
    write_json(record, manifest)
    print('Completed', run, flush=True)
