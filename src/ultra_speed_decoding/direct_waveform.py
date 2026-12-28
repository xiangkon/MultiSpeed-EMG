"""Paired direct rad/s training on the confirmed ULTra-MoCap cohort."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import raw_sat_study as study
from .cohort import SUBJECTS
from .data import ROOT, SPEEDS, configured_path, read_json, sha256, verify_dataset, write_json
from .gtca_loss_search import validation_rmse


def protocol():
    base = study.CONFIG.parent
    spec = read_json(base/'direct_rad_s.json')
    path = configured_path(read_json(base/'waveform_cohort.json')['dataset_manifest'])
    data = verify_dataset(path, check_files=True)
    archive = configured_path(spec['reference'])
    prior = read_json(archive/'manifest.json')
    rule = spec['gtca_mixed_rule']
    if (data['subjects'] != SUBJECTS or prior['subjects'] != SUBJECTS or
            sha256(Path(data['dataset_config_path'])) != data['source_dataset_config_sha256'] or
            prior['identity']['dataset_sha256'] != sha256(path) or prior['status'] != 'evaluated' or
            prior['validation']['selected'] != rule or prior['seeds'] != list(range(5)) or
            spec['target_scale_rad_s'] != 1. or spec['target_unit'] != 'rad/s'):
        raise ValueError('Cohort, reference or direct-regression settings changed')
    configs, jobs, options = {}, {}, {}
    conditions = [*SPEEDS, 'mixed']
    for cond in conditions:
        cfg = read_json(base/'experiments/training_speed'/cond/'cnn_lstm.json')
        if cfg != prior['training_configs'][cond]:
            raise ValueError(f'Changed waveform training budget: {cond}')
        cfg['network']['target_scale_rad_s'] = 1.
        configs[cond] = {k: cfg[k] for k in ('condition', 'training_speeds', 'target_unit',
                                            'matched_to', 'training', 'network')}
        for p in SUBJECTS:
            # Compare schedules only. Never load the weights of the reference models.
            folder = (archive/rule if cond == 'mixed'
                      else Path(prior['shared_single_fits']['P05' if p == 'P05' else 'others']).parent)
            jobs[f'{p}/{cond}'] = {'schedule_reference': str(folder)}
    original = prior['training_options'][rule]
    gtca = original[SUBJECTS[0]]
    if (any(original[p] != gtca for p in SUBJECTS) or
            gtca['ablation'] != spec['waveform_models']['gtca'] or
            gtca['trial_loss'] != dict(name='group_rmse', weights=[11/36, 14/36, 11/36], smoothing_rad_s=0.)):
        raise ValueError('Expected the fixed interval-mean objective')
    for key, model in spec['waveform_models'].items():
        if key == 'gtca':
            options[key] = {k: gtca[k] for k in ('ablation', 'trial_loss', 'variance_floor_uv2')}
        else:
            net = read_json(base/f'experiments/training_speed/mixed/{model}.json')['network']
            net['target_scale_rad_s'] = 1.
            options[key] = dict(variance_floor_uv2=gtca['variance_floor_uv2'], trial_loss=None,
                                control=dict(model=model, network=net))
    return spec, path, data, configs, options, jobs


def verify_group(folder, spec, jobs, planned):
    for _, person, cond, seed in planned:
        relative = Path('fits')/person/cond/f'seed_{seed}'
        source = Path(jobs[f'{person}/{cond}']['schedule_reference'])/relative
        fit = folder/relative
        result = read_json(fit/'result.json')
        loss = spec['trial_loss'] if cond == 'mixed' else None
        if (result['steps'] != 5000 or result['seed'] != seed or
                result['schedule_sha256'] != read_json(source/'result.json')['schedule_sha256'] or
                result['loss'] != (loss['name'] if loss else 'MSE') or
                any(result['trial_loss_parameters'][k] != v for k, v in (loss or {}).items()) or
                any(sha256(fit/name) != result['files'][name] for name in ('equal.pt', 'training.csv'))):
            raise ValueError(f'Unpaired or incomplete fit: {fit}')
        validation_rmse(fit, result, SPEEDS if cond == 'mixed' else [cond])
        state = torch.load(fit/'equal.pt', map_location='cpu', weights_only=True)
        if state['target_scale'].item() != 1.:
            raise ValueError(f'Unexpected output scale: {fit}')


def run_direct(run_id, workers, *, check=False):
    from scripts.ultra_speed_gtca_ablations import train

    if not run_id or Path(run_id).name != run_id or run_id == '..' or workers < 1:
        raise ValueError('Provide a standalone run name and a positive worker count')
    spec, dataset, data, configs, options, jobs = protocol()
    run = configured_path(spec['output_root'])/run_id
    record = run/'manifest.json'
    seeds, conditions = list(range(5)), list(configs)
    files = [ROOT/'scripts'/f'ultra_speed_{s}.py' for s in ('direct', 'gtca_ablations')]
    files.extend(Path(__file__).with_name(f'{name}.py') for name in (
        'direct_waveform', 'raw_sat_study', 'raw_sat', 'raw_waveform_controls', 'raw_ablation',
        'temporal_components', 'gtca_losses', 'gtca_loss_search', 'gtca_interval', 'control_models',
        'training', 'data', 'evaluation', 'extended_evaluation'))
    files.extend([ROOT/'src/motion_decoding/models.py', study.CONFIG.with_name('direct_rad_s.json')])
    protocol_info = dict(method_version=spec['method_version'], config=spec,
        subjects=SUBJECTS, conditions=conditions, seeds=seeds, dataset_manifest=str(dataset),
        dataset_sha256=sha256(dataset), training_configs=configs, training_options=options,
        reference_sha256=sha256(configured_path(spec['reference'])/'manifest.json'),
        code={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        selection='minimum mean validation MSE over training speeds in (rad/s)^2',
        evaluation='frozen test cycles; mean over seeds then participants',
        planned_fits=len(SUBJECTS)*len(conditions)*len(seeds)*len(options),
        device=torch.cuda.get_device_name(), torch=str(torch.__version__), optimizer='fused Adam')
    if not check:
        if record.exists():
            manifest = read_json(record)
            if manifest['status'] == 'evaluated' or any(manifest[k] != v for k,v in protocol_info.items()):
                raise ValueError('Use a new run ID for completed or modified runs')
        else:
            run.mkdir(parents=True)
            manifest = dict(**protocol_info, status='training', workers=workers, evaluation_files={},
                            completed_fits=0)
            write_json(record, manifest)
    with TemporaryDirectory(prefix='ultra_direct_') as tmp:
        cache = Path(tmp)
        study.cache_training(cache, dataset, dict(data, subjects=['P05']) if check else data)
        if check:
            train(cache, cache, [], options, configs, jobs, workers, True)
            return
        for key, opt in options.items():
            folder = run/key
            if f'{key}/subject_metrics.csv' in manifest['evaluation_files']:
                if any(sha256(run/k) != v for k,v in manifest['evaluation_files'].items()):
                    raise ValueError('Previously evaluated metrics changed')
                continue
            planned = [(key, *job) for job in product(SUBJECTS, conditions, seeds)]
            pending = [item for item in planned if not
                       (folder/'fits'/item[1]/item[2]/f'seed_{item[3]}'/'result.json').exists()]
            print(key, len(pending), 'pending', flush=True)
            train(run, cache, pending, options, configs, jobs, workers, False)
            verify_group(folder, opt, jobs, planned)
            study.held_out(folder, dataset, data, conditions, seeds, control=opt.get('control'),
                           ablation=spec['waveform_models'][key])
            manifest['evaluation_files'].update({p.relative_to(run).as_posix():sha256(p)
                                                 for p in folder.iterdir() if p.is_file()})
            manifest['completed_fits'] += len(planned)
            write_json(record, manifest)
            print(key, 'verified and evaluated', flush=True)
    manifest['status'] = 'evaluated'
    write_json(record, manifest)
