"""Train the paper's four structural controls against the selected GTCA objective."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn

from . import raw_sat_study as study
from .cohort import SUBJECTS
from .data import ROOT, SPEEDS, read_json, sha256, write_json
from .gtca_encoding import build_model as build_encoding
from .gtca_loss_search import weights_for
from .gtca_no_channel import build_no_channel
from .raw_sat import build_raw_sat


def build_model(mean, scale, target_scale, ablation):
    if ablation == 'gtca_no_channel':
        return build_no_channel(mean, scale, target_scale, ablation)
    if ablation != 'gtca_no_time':
        return build_encoding(mean, scale, target_scale, ablation)
    # Initialize the complete model first to pair the retained weights and RNG state.
    model = build_raw_sat(mean, scale, target_scale, 'c08_terminal_attention')
    for block in model.blocks:
        block.mixing = None
        block.time_norm = nn.Identity()
    return model


def reference_protocol(reference, identity, configs, people, seeds, original, rule):
    path = reference/'manifest.json'
    record = read_json(path)
    if (rule != 'interval_mean' or record['status'] != 'evaluated'
            or record['validation']['selected'] != rule or record['subjects'] != people
            or record['seeds'] != seeds or record['training_configs'] != configs
            or record['conditions'] != ['mixed']
            or any(record['identity'][k] != identity[k] for k in ('dataset_sha256', 'baseline_sha256'))):
        raise ValueError('Candidate 4 reference protocol does not match the paired cohort')
    options = record['training_options'][rule]
    for person in people:
        rms = [record['training_target_rms'][person][s] for s in SPEEDS]
        loss = dict(name='group_rmse', weights=weights_for(rule, rms), smoothing_rad_s=0.)
        if options[person] != dict(original, trial_loss=loss):
            raise ValueError(f'Unexpected candidate 4 settings for {person}')
    identity['selected_manifest_sha256'] = sha256(path)
    return options[people[0]], record['shared_single_fits']


def run_interval(run, workers, check, spec, identity, dataset, data, configs, jobs,
                 original, train, verify_fit):
    people, seeds, conditions = data['subjects'], spec['seeds'], spec['conditions']
    structures, rule = spec['structures'], spec['mixed_loss']
    if (people != SUBJECTS or seeds != list(range(5)) or conditions != [*SPEEDS, 'mixed']
            or set(structures) != {'A1', 'A2', 'A3', 'A4'}
            or any(v['conditions'] != (conditions if k == 'A1' else ['mixed'])
                   for k, v in structures.items())):
        raise ValueError('Expected A1 singles and A1-A4 mixed for P02-P13')
    root = run.parent.parent
    reference = root/spec['reference_run']
    full, singles = reference_protocol(reference, identity, configs, people, seeds, original, rule)
    options = {k: dict(full, ablation=v['ablation']) for k, v in structures.items()}
    schedules = {}
    for person, cond, seed in product(people, conditions, seeds):
        source = (reference/rule/'fits' if cond == 'mixed'
                  else Path(singles['P05' if person == 'P05' else 'others']))
        schedules[person,cond,seed] = verify_fit(source/person/cond/f'seed_{seed}', cond, seed, 62341, full)
    planned = [(k, p, c, s) for p, c, s in schedules for k, v in structures.items() if c in v['conditions']]
    manifest = dict(identity=identity, subjects=people, seeds=seeds, conditions=conditions,
                    training_configs=configs, training_options=options, dataset_manifest=str(dataset),
                    selection='minimum equal-speed validation MSE in physical units',
                    evaluation='frozen test cycles, mean over seeds then equal subject mean',
                    variants=dict(Full=rule, A1='no local temporal residual branches',
                                  A2='no gated channel branches', A3='no temporal blocks',
                                  A4='last token', A5='batch MSE with Full single-speed fits'),
                    inference=dict(test='two-sided exact paired Wilcoxon, Holm per family',
                                   comparisons=111, families=8, bootstrap_resamples=10000,
                                   statistics_seed=20261221),
                    planned_fits=len(planned), workers=workers, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(), status='training')
    record = run/'manifest.json'
    if record.exists() and not check:
        saved = read_json(record)
        if (saved['identity'] != identity or saved['training_options'] != options
                or saved['status'] == 'evaluated'):
            raise ValueError('Use a fresh run ID for completed studies or changed protocols')
        manifest = saved

    def verify(key, person, cond, seed):
        folder = run/key/'fits'/person/cond/f'seed_{seed}'
        schedule = verify_fit(folder, cond, seed, structures[key]['parameters'], options[key])
        if schedule != schedules[person,cond,seed]:
            raise ValueError(f'Unpaired schedule in {folder}')

    pending = []
    for k, p, c, s in planned:
        if check or not (run/k/'fits'/p/c/f'seed_{s}'/'result.json').exists():
            pending.append((k,p,c,s))
        else:
            verify(k,p,c,s)
    print(f'{len(people)} subjects, {len(planned)} fits, {len(pending)} pending, Full verified.', flush=True)
    if not check:
        run.mkdir(parents=True, exist_ok=record.exists())
        write_json(record, manifest)
    if pending:
        with TemporaryDirectory(prefix='gtca_interval_') as tmp:
            cache = Path(tmp)
            study.cache_training(cache, dataset, dict(data, subjects=['P05']) if check else data)
            train(cache if check else run, cache, pending, options, configs, jobs, workers, check)
    if check:
        return
    for item in planned:
        verify(*item)
    manifest.update(status='evaluating', completed_fits=len(planned))
    write_json(record, manifest)
    evaluate(run, spec, manifest, dataset, data)


def evaluate(run, spec, manifest, dataset, data):
    from . import gtca_interval_baselines as baselines
    from . import gtca_interval_evaluation as evaluation
    from . import gtca_interval_reuse as reuse
    from . import gtca_loss_evaluation as metrics

    root = run.parent.parent
    rows, inputs = reuse.load_reuse(root)
    files = []
    for key, entry in spec['structures'].items():
        folder = run/key
        with patch.object(study, 'build_raw_sat', build_model):
            study.held_out(folder, dataset, data, entry['conditions'], manifest['seeds'],
                           ablation=entry['ablation'], model_label=f'GTCA-Net {key}')
        files.extend(f for f in folder.iterdir() if f.is_file())
        fresh = metrics._read(folder/'subject_metrics.csv', ('subject','condition','seed','test_speed'))
        prior = rows.setdefault(key, {})
        if fresh.keys() & prior.keys():
            raise ValueError(f'Overlapping sources for {key}')
        prior.update(fresh)
        print('Evaluated', key, flush=True)
    files.extend(evaluation.summarize_interval(run, rows))
    files.extend(baselines.summarize_baselines(run, root, rows['Full']))
    manifest.update(status='evaluated', metric_inputs=inputs,
                    baseline_inputs={f.relative_to(ROOT).as_posix():h
                                     for f,h in baselines.baseline_sources(root).items()},
                    evaluation_code={Path(m.__file__).name:sha256(Path(m.__file__))
                                     for m in (reuse, evaluation, metrics, baselines)},
                    evaluation_files={p.relative_to(run).as_posix():sha256(p) for p in files})
    write_json(run/'manifest.json', manifest)
    print('Completed', run, flush=True)
