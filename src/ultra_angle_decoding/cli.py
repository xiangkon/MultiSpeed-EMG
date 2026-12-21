"""Train or evaluate the five-model ULTra angle study."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.additional_models import CONDITIONS
from src.ultra_speed_decoding.cli import execute_training_jobs
from src.ultra_speed_decoding.data import (
    ROOT, SPEEDS, configured_path, prepare_dataset, read_json, verify_dataset, write_json,
)
from src.ultra_speed_decoding.training import new_run
from .models import EXPERIMENT, NEURAL, VALIDATORS, code_hashes, require_cuda, train_group, validate_config

DEFAULT_STUDY = ROOT/'configs/ultra_angle_decoding/study.json'
ENTRY = ROOT/'scripts/ultra_angle_decoder.py'


def study_spec(path):
    spec = read_json(path)
    if (spec['experiment'] != EXPERIMENT or spec['target_unit'] != 'rad'
            or set(spec['models']) != set(VALIDATORS) or tuple(spec['conditions']) != CONDITIONS
            or not spec['subjects'] or len(spec['subjects']) != len(set(spec['subjects']))
            or spec['representative_seed'] not in spec['seeds']
            or spec['bootstrap_resamples'] < 1000 or type(spec['workers']) is not int or spec['workers'] < 1):
        raise ValueError('Invalid ULTra angle study configuration')
    configs = {}
    for model, source in spec['models'].items():
        source_path = configured_path(source)
        base = read_json(source_path)
        if base['model'] != model:
            raise ValueError(f'Model file does not match study entry: {source}')
        for condition in CONDITIONS:
            config = {
                **base, 'schema': 1, 'experiment': EXPERIMENT, 'condition': condition,
                'training_speeds': [condition] if condition in SPEEDS else list(SPEEDS),
                'matched_to': condition.removeprefix('mixed_matched_') if condition.startswith('mixed_matched_') else None,
                'training': {**base['training'], 'seeds': spec['seeds']},
                'dataset_config': spec['dataset_config'],
                'output': str(Path(spec['output_root'])/condition/model),
            }
            validate_config(config)
            configs[f'{model}/{condition}'] = {
                'config': config, 'source': str(source_path), 'source_sha256': sha256(source_path)}
    return spec, configs


def frozen_data(path, spec):
    data = verify_dataset(path)
    if (data['config'] != read_json(configured_path(spec['dataset_config']))
            or set(data['subjects']) != set(spec['subjects'])
            or set(spec['subjects']) & set(data['excluded_subjects'])
            or sha256(data['dataset_config_path']) != data['source_dataset_config_sha256']):
        raise ValueError('Frozen feature data differ from the study protocol or current dataset configuration')
    return data


def dataset_for_study(spec):
    config = configured_path(spec['dataset_config'])
    protocol = read_json(config)
    root = configured_path(protocol['output_root'])/protocol['method_version']
    candidates = []
    for path in sorted(root.glob('*/manifest.json')):
        try:
            frozen_data(path, spec)
        except (OSError, ValueError):
            continue
        candidates.append(path)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError('Multiple matching feature datasets; choose one with --dataset-manifest')
    return prepare_dataset(config, subjects=spec['subjects'])


def read_study(path, spec, configs):
    record = read_json(path)
    if (record['spec'] != spec or record['configs'] != configs
            or sha256(record['study_config']) != record['study_config_sha256']
            or record['code_sha256'] != code_hashes()
            or sha256(record['dataset_manifest']) != record['dataset_manifest_sha256']
            or set(record['jobs']) != job_keys(spec, configs)):
        raise ValueError('Study provenance changed; expected the original configuration, dataset and implementation')
    return record


def job_keys(spec, configs):
    return {f'{subject}/{key}' for subject in spec['subjects'] for key in configs}


def check_group(record, key):
    subject, model, condition = key.split('/')
    job = record['jobs'][key]
    if job['status'] != 'trained':
        raise ValueError(f'Training group incomplete: {key}')
    directory = Path(job['run'])
    run = read_json(directory/'manifest.json')
    entry = record['configs'][f'{model}/{condition}']
    if (run['status'] not in ('trained', 'evaluated') or run['subject'] != subject
            or run['target_unit'] != 'rad' or run['config'] != entry['config']
            or read_json(directory/'config.json') != entry['config']
            or run['model_config_sha256'] != entry['source_sha256']
            or run['study_config_sha256'] != record['study_config_sha256']
            or run['code_sha256'] != record['code_sha256']
            or run['dataset_manifest_sha256'] != record['dataset_manifest_sha256']
            or run['dataset_fingerprint'] != record['dataset_fingerprint']
            or sha256(directory/'model.pt') != run['model_sha256']
            or run['model_sha256'] != job['model_sha256']
            or sha256(directory/'selection_history.csv') != run['history_sha256']):
        raise ValueError(f'Training artifacts changed: {key}')
    return directory, run


def run_batch(args):
    study_config = (args.study_config or
                    (Path(read_json(args.resume_study)['study_config']) if args.resume_study else DEFAULT_STUDY)).resolve()
    spec, configs = study_spec(study_config)
    workers = spec['workers'] if args.workers is None else args.workers
    if workers < 1:
        raise ValueError('Workers must be positive')
    selected = args.models or list(spec['models'])
    groups = [f'{subject}/{model}/{condition}' for model in spec['models'] if model in selected
              for subject in spec['subjects'] for condition in CONDITIONS]
    if args.dry_run:
        for model in dict.fromkeys(selected):
            print(f"{model}: {len(spec['subjects'])*len(CONDITIONS)} groups, "
                  f"device={configs[f'{model}/slow']['config']['device']}")
        print(f"{len(groups)} groups, {len(groups)*len(spec['seeds'])} fits, maximum {workers} workers")
        return
    if set(selected) & set(NEURAL):
        require_cuda()
    if args.resume_study:
        study_path = args.resume_study.resolve()
        record = read_study(study_path, spec, configs)
        if record['status'] not in ('training', 'trained_pending_evaluation'):
            raise ValueError('This study has entered evaluation')
        frozen_data(record['dataset_manifest'], spec)
    else:
        dataset_path = args.dataset_manifest.resolve() if args.dataset_manifest else dataset_for_study(spec)
        data = frozen_data(dataset_path, spec)
        study_path = new_run(configured_path(spec['output_root']), 'study_angle_rad')/'manifest.json'
        record = {
            'status': 'training', 'spec': spec, 'configs': configs, 'study_config': str(study_config),
            'study_config_sha256': sha256(study_config), 'code_sha256': code_hashes(),
            'dataset_manifest': str(dataset_path), 'dataset_manifest_sha256': sha256(dataset_path),
            'dataset_fingerprint': data['fingerprint'], 'jobs': {key: {'status': 'pending'}
                                                                for key in sorted(job_keys(spec, configs))},
            'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
        }
    print(f'Study manifest: {study_path}', flush=True)
    record['execution'] = {'workers': workers, 'models': selected, 'command': [sys.executable, *sys.argv]}
    write_json(study_path, record)
    with tempfile.TemporaryDirectory(prefix='ultra_angle_protocol_') as temporary:
        snapshot = Path(temporary)/'protocol.json'
        write_json(snapshot, record)
        tasks = []
        for key in groups:
            if record['jobs'][key]['status'] == 'trained':
                check_group(record, key)
            else:
                command = [sys.executable, str(ENTRY), 'train-group', '--protocol', str(snapshot), '--job', key]
                tasks.append((key, command))
        execute_training_jobs(tasks, workers, study_path, record)
    if all(job['status'] == 'trained' for job in record['jobs'].values()):
        record['status'] = 'trained_pending_evaluation'
        write_json(study_path, record)
        print(subprocess.list2cmdline([sys.executable, str(ENTRY), 'evaluate', '--study-manifest', str(study_path)]),
              flush=True)


def run_group(args):
    record = read_json(args.protocol)
    subject, model, condition = args.job.split('/')
    if args.job not in record['jobs'] or subject not in record['spec']['subjects']:
        raise ValueError(f'Unknown training group: {args.job}')
    entry = record['configs'][f'{model}/{condition}']
    dataset_path = Path(record['dataset_manifest'])
    if (sha256(dataset_path) != record['dataset_manifest_sha256']
            or sha256(entry['source']) != entry['source_sha256']):
        raise ValueError('Training input changed')
    data = frozen_data(dataset_path, record['spec'])
    provenance = {key: record[key] for key in ('study_config_sha256', 'code_sha256', 'dataset_manifest_sha256')}
    provenance['model_config_sha256'] = entry['source_sha256']
    run = train_group(entry['config'], dataset_path, data, subject, provenance)
    write_json(args.receipt, {'run': str(run), 'model_sha256': sha256(run/'model.pt')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    batch = commands.add_parser('batch', help='Train with bounded parallelism and keep test metrics sealed')
    batch.add_argument('--study-config', type=Path)
    batch.add_argument('--workers', type=int, help='Maximum parallel groups, default 6')
    batch.add_argument('--models', nargs='+', choices=list(VALIDATORS))
    source = batch.add_mutually_exclusive_group()
    source.add_argument('--dataset-manifest', type=Path)
    source.add_argument('--resume-study', type=Path)
    batch.add_argument('--dry-run', action='store_true')
    batch.set_defaults(run=run_batch)
    worker = commands.add_parser('train-group', help='Internal worker launched by batch')
    worker.add_argument('--protocol', type=Path, required=True)
    worker.add_argument('--job', required=True)
    worker.add_argument('--receipt', type=Path, required=True)
    worker.set_defaults(run=run_group)
    evaluate = commands.add_parser('evaluate', help='Evaluate both hypotheses on a complete study')
    evaluate.add_argument('--study-manifest', type=Path, required=True)
    from .evaluation import evaluate_study
    evaluate.set_defaults(run=lambda args: evaluate_study(args.study_manifest.resolve()))
    args = parser.parse_args()
    args.run(args)
