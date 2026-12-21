"""Persistent commands and reusable manual batch orchestration."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

from src.preprocessing.emg import sha256
from .data import ROOT, configured_path, prepare_dataset, read_json, verify_dataset, write_json
from .training import new_run, train_subject, training_code_hashes, validate_training_config

DEFAULT_DATA = ROOT/'configs/ultra_speed_decoding/dataset.json'
DEFAULT_STUDY = ROOT/'configs/ultra_speed_decoding/study.json'


def study_code_hashes(spec):
    model = spec.get('model', 'mlp')
    if model == 'mlp':
        return training_code_hashes()
    if model in ('ols', 'cnn', 'cnn_expand', 'cnn_deep'):
        from .control_models import code_hashes
    else:
        from .additional_models import code_hashes
    return code_hashes()


def study_spec(path):
    spec = read_json(path)
    if (spec.get('schema') != 1 or spec.get('experiment') != 'ultra_speed_hypotheses'
            or spec.get('target_unit') != 'rad/s'):
        raise ValueError('Expected an ULTra speed study specification')
    if (type(spec['bootstrap_resamples']) is not int or spec['bootstrap_resamples'] < 1000
            or spec['representative_seed'] not in spec['seeds']):
        raise ValueError('Invalid statistics budget or representative seed')
    configs = {}
    shared = None
    for value in spec['training_configs']:
        file = configured_path(value)
        config = read_json(file)
        model = spec.get('model', 'mlp')
        if config['model'] != model:
            raise ValueError('Study and training configuration model differ')
        if model == 'mlp':
            validate_training_config(config)
        elif model in ('ols', 'cnn', 'cnn_expand', 'cnn_deep'):
            from .control_models import validate_config
            validate_config(config)
        else:
            from .additional_models import validate_config
            validate_config(config)
        if config['training']['seeds'] != spec['seeds'] or config['dataset_config'] != spec['dataset_config']:
            raise ValueError('Study and model seeds/dataset config differ')
        common = {k: config[k] for k in ('network', 'training', 'method_version', 'model', 'target_unit')}
        if shared is not None and common != shared:
            raise ValueError('All study conditions must share network and training budget')
        shared = common
        if config['condition'] in configs:
            raise ValueError('Duplicate study condition')
        configs[config['condition']] = {'path': str(file), 'sha256': sha256(file), 'config': config}
    if len(set(spec['subjects'])) != len(spec['subjects']) or not spec['subjects']:
        raise ValueError('Invalid study subjects')
    return spec, configs


def create_study(study_config, dataset_manifest, pilot=False, seeds=None, updates=None):
    spec, configs = study_spec(study_config)
    data = verify_dataset(dataset_manifest)
    if sorted(spec['subjects']) != sorted(data['subjects']):
        raise ValueError('Study and dataset subject sets must match exactly')
    if data['config'] != read_json(configured_path(spec['dataset_config'])):
        raise ValueError('Study and dataset protocols differ')
    root = configured_path(spec['output_root'])
    if pilot:
        root = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/cli_overrides/pilot_study'
    model = spec.get('model', 'mlp')
    directory = new_run(root, 'study_rad_s' if model == 'mlp' else f'study_{model}_rad_s')
    record = {'schema': 1, 'status': 'training', 'pilot': pilot, 'target_unit': 'rad/s',
              'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
              'study_config_path': str(Path(study_config).resolve()), 'study_config_sha256': sha256(study_config),
              'spec': spec, 'training_configs': configs, 'code_sha256': study_code_hashes(spec),
              'dataset_manifest': str(Path(dataset_manifest).resolve()), 'dataset_manifest_sha256': sha256(dataset_manifest),
              'dataset_fingerprint': data['fingerprint'], 'seed_override': seeds, 'update_override': updates,
              'jobs': {f'{subject}/{condition}': {'subject': subject, 'condition': condition, 'status': 'pending'}
                       for subject in spec['subjects'] for condition in configs}}
    write_json(directory/'manifest.json', record)
    return directory/'manifest.json', record


def execute_training_jobs(jobs, workers, study_path, record):
    """Bounded child processes; only the parent writes the shared study index."""
    if workers < 1:
        raise ValueError('workers must be positive')
    active = {}
    queued = iter(enumerate(jobs))
    exhausted = False
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}

    def collect(key, process, receipt):
        saved = read_json(receipt)
        record['jobs'][key].update(status='trained', run=saved['run'], model_sha256=saved['model_sha256'])
        write_json(study_path, record)
        print(f'Completed {key}', flush=True)

    with tempfile.TemporaryDirectory(prefix='ultra_speed_receipt_') as temporary:
        try:
            while active or not exhausted:
                while not exhausted and len(active) < workers:
                    try:
                        index, (key, base_command) = next(queued)
                    except StopIteration:
                        exhausted = True
                        break
                    receipt = Path(temporary)/f'receipt_{index}.json'
                    command = [*base_command, '--receipt', str(receipt)]
                    print(subprocess.list2cmdline(command), flush=True)
                    process = subprocess.Popen(command, cwd=ROOT, env=env)
                    active[key] = (process, receipt)
                failure = None
                for key, (process, receipt) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    if code == 0:
                        collect(key, process, receipt)
                    elif failure is None:
                        failure = subprocess.CalledProcessError(code, process.args)
                    del active[key]
                if failure is not None:
                    raise failure
                if active:
                    time.sleep(.1)
        finally:
            # Preserve successful siblings, and stop remaining children on error/Ctrl+C.
            for process, _ in active.values():
                if process.poll() is None:
                    process.terminate()
            for key, (process, receipt) in active.items():
                try:
                    code = process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait()
                if code == 0 and receipt.is_file():
                    collect(key, process, receipt)


def run_manual_batch(args):
    if args.workers < 1:
        raise ValueError('workers must be positive')
    if (args.seeds is not None or args.updates is not None) and not args.pilot:
        raise ValueError('Seed/update overrides require --pilot')
    spec, configs = study_spec(args.study_config)
    model = spec.get('model', 'mlp')
    if model in ('ridge', 'ols') and args.updates is not None:
        raise ValueError(f'{model} has no gradient update budget')
    subjects = args.subjects or spec['subjects']
    conditions = args.conditions or list(configs)
    if set(subjects)-set(spec['subjects']) or set(conditions)-set(configs):
        raise ValueError('Unknown subjects or conditions')
    if args.check_only:
        prepare_dataset(configured_path(spec['dataset_config']), subjects=subjects, check_only=True)
        return
    if args.dry_run:
        print(f'Maximum parallel training groups: {args.workers}; seeds within a group run sequentially.')
        if args.dataset_manifest:
            print(f'Reusing dataset manifest: {args.dataset_manifest.resolve()}')
        elif not args.resume_study:
            print(subprocess.list2cmdline([sys.executable, str(ROOT/'scripts/ultra_speed_decoder.py'),
                                          'prepare', '--config', str(configured_path(spec['dataset_config']))]))
        dataset_arg = str(args.dataset_manifest.resolve()) if args.dataset_manifest else '<prepared_dataset_manifest>'
        for subject in subjects:
            for condition in conditions:
                command = [sys.executable, str(ROOT/'scripts/ultra_speed_decoder.py'), 'train',
                           '--config', configs[condition]['path'], '--subject', subject,
                           '--dataset-manifest', dataset_arg, '--device', args.device]
                if args.pilot:
                    command.append('--pilot')
                if args.seeds is not None:
                    command += ['--seeds', *map(str, args.seeds)]
                if args.updates is not None:
                    command += ['--updates', str(args.updates)]
                print(subprocess.list2cmdline(command))
        print(f'{len(subjects)*len(conditions)} commands; no training/evaluation executed.')
        return
    if args.resume_study:
        study_path = args.resume_study.resolve()
        record = read_json(study_path)
        if record['status'] not in ('training', 'trained_pending_evaluation'):
            raise ValueError('Study has already entered evaluation or has unsupported status')
        if (record['pilot'] != args.pilot or record['seed_override'] != args.seeds
                or record['update_override'] != args.updates
                or record['study_config_sha256'] != sha256(args.study_config)
                or record['training_configs'] != configs or record['code_sha256'] != study_code_hashes(spec)):
            raise ValueError('Resume protocol changed; use the exact original study/config/code')
        data_manifest = Path(record['dataset_manifest'])
        if sha256(data_manifest) != record['dataset_manifest_sha256']:
            raise ValueError('Prepared dataset manifest changed')
        verify_dataset(data_manifest)
    else:
        data_manifest = (args.dataset_manifest.resolve() if args.dataset_manifest else
                         prepare_dataset(configured_path(spec['dataset_config'])))
        study_path, record = create_study(args.study_config, data_manifest, args.pilot, args.seeds, args.updates)
    print(f'Study manifest: {study_path}', flush=True)
    jobs = []
    for key, job in record['jobs'].items():
        if job['subject'] not in subjects or job['condition'] not in conditions:
            continue
        if job['status'] == 'trained':
            run_manifest = read_json(Path(job['run'])/'manifest.json')
            if run_manifest['status'] not in ('trained_pending_evaluation', 'evaluated'):
                raise ValueError(f'Completed run no longer valid: {key}')
            if sha256(Path(job['run'])/'model.pt') != run_manifest['model_sha256']:
                raise ValueError(f'Completed model changed: {key}')
            print(f'Skipping completed {key}', flush=True)
            continue
        command = [sys.executable, str(ROOT/'scripts/ultra_speed_decoder.py'), 'train',
                   '--config', configs[job['condition']]['path'], '--subject', job['subject'],
                   '--dataset-manifest', str(data_manifest), '--device', args.device]
        if args.pilot:
            command.append('--pilot')
        if args.seeds is not None:
            command += ['--seeds', *map(str, args.seeds)]
        if args.updates is not None:
            command += ['--updates', str(args.updates)]
        jobs.append((key, command))
    record['execution'] = {'workers': args.workers, 'device': args.device}
    write_json(study_path, record)
    print(f'Maximum parallel training groups: {args.workers}', flush=True)
    execute_training_jobs(jobs, args.workers, study_path, record)
    if all(j['status'] == 'trained' for j in record['jobs'].values()):
        record['status'] = 'trained_pending_evaluation'
        write_json(study_path, record)
        print('All training complete. Test evaluation has NOT run.', flush=True)
        if model == 'mlp':
            print(subprocess.list2cmdline([sys.executable, str(ROOT/'scripts/ultra_speed_decoder.py'),
                                          'evaluate', '--study-manifest', str(study_path)]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('check', 'prepare'):
        item = commands.add_parser(name, help='Read-only inspection' if name == 'check' else 'Build immutable reusable feature dataset')
        item.add_argument('--config', type=Path, default=DEFAULT_DATA)
        item.add_argument('--subjects', nargs='+', help='Subset for inspection or a separate prepared dataset')
    train = commands.add_parser('train', help='Train only; never open test feature archives')
    train.add_argument('--config', type=Path, required=True)
    train.add_argument('--dataset-manifest', type=Path, required=True)
    train.add_argument('--subject', required=True)
    train.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    train.add_argument('--pilot', action='store_true', help='Isolate pilot outputs from formal experiments')
    train.add_argument('--seeds', nargs='+', type=int)
    train.add_argument('--updates', type=int)
    train.add_argument('--output', type=Path, help='Explicit model-level root, relative to calling directory')
    train.add_argument('--receipt', type=Path, help='Internal temporary receipt used by manual batch launcher')
    evaluate = commands.add_parser('evaluate', help='Evaluate only after the complete formal study passes preflight')
    evaluate.add_argument('--study-manifest', type=Path, required=True)
    evaluate.add_argument('--mlp-reference', type=Path, help='Evaluated MLP batch used to verify matched splits and training pools')
    args = parser.parse_args()
    if args.command in ('check', 'prepare'):
        result = prepare_dataset(args.config, args.subjects, check_only=args.command == 'check')
        if result:
            print(f'Dataset manifest: {result}', flush=True)
    elif args.command == 'train':
        config = read_json(args.config)
        runner = train_subject
        if config.get('model') in ('ridge', 'cnn_lstm'):
            from .additional_models import train_subject as runner
        elif config.get('model') in ('ols', 'cnn', 'cnn_expand', 'cnn_deep'):
            from .control_models import train_subject as runner
        run = runner(args.config, args.dataset_manifest, args.subject, args.device,
                     args.seeds, args.updates, args.pilot, args.output)
        if args.receipt:
            write_json(args.receipt, {'run': str(run), 'model_sha256': sha256(run/'model.pt')})
    else:
        if read_json(args.study_manifest)['spec'].get('model', 'mlp') == 'mlp':
            from .evaluation import evaluate_study
            evaluate_study(args.study_manifest)
        else:
            if args.mlp_reference is None:
                parser.error('Ridge/CNN-LSTM evaluation requires --mlp-reference')
            from .extended_evaluation import evaluate
            evaluate(args.study_manifest, args.mlp_reference)
