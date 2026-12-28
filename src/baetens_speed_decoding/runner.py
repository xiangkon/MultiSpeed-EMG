"""Fixed, subject-specific two-channel fits for Baetens-2026."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/baetens_speed_decoding/rf_bf.json'


def _total(record):
    return (len(record['subjects']) * len(record['seeds']) *
            len(record['models']) * len(record['conditions']))


def status(run):
    """The fit files are committed individually, even between CSV updates."""
    record = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    paths = list((run / 'fits').glob('*/*.pt'))
    print(run, record['status'], f'{len(paths)}/{_total(record)} fits')
    if paths:
        latest = max(paths, key=lambda p: p.stat().st_mtime_ns)
        print('Latest', latest.relative_to(run), datetime.fromtimestamp(latest.stat().st_mtime))


def _manifest(cfg):
    from src.baetens_speed_decoding.data import subjects
    from src.k2muse_speed_decoding.inputs import ARCHITECTURES, TWO, build_model, source_files
    from src.preprocessing.emg import sha256
    import numpy as np
    import scipy
    import torch

    people = list(subjects(ROOT / cfg['splits']))
    if tuple(cfg['channels']) != TWO or len(people) != 14 or len(set(people)) != 14:
        raise ValueError('Expected the fixed 14-subject RF/BF cohort')
    sources = [CONFIG, Path(__file__).resolve(), ROOT / 'scripts/baetens_speed_train.py',
               ROOT / cfg['splits'], ROOT / cfg['dataset'] / 'trial_manifest.csv',
               *source_files()]
    for module, files in {
        'baetens_speed_decoding': ('data',),
        'k2muse_speed_decoding': ('inputs', 'models', 'training'),
        'visualization': ('baetens', 'data', 'gait'),
        'motion_decoding': ('features', 'models'),
        'preprocessing': ('emg',),
        'ultra_speed_decoding': ('temporal_components',),
    }.items():
        sources.extend(ROOT / 'src' / module / f'{file}.py' for file in files)
    return dict(**cfg, subjects=people, descriptions=ARCHITECTURES,
                parameters={k: sum(p.numel() for p in build_model(k, TWO).parameters())
                            for k in cfg['models']},
                sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), numpy=np.__version__, scipy=scipy.__version__,
                deterministic=True, validation='minimum MSE, equal weight per training speed',
                evaluation='three held-out final repetitions, right knee SG21, rad/s')


def _atomic(path, write):
    # On Windows the intermediate file must share the destination volume.
    tmp = path.with_suffix(path.suffix + '.part')
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _manifest_file(run, record):
    data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    _atomic(run / 'manifest.json', lambda p: p.write_text(data, encoding='utf-8'))


def _metrics_file(run, rows):
    def write(path):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _atomic(run / 'metrics.csv', write)


def _checkpoint(path, data, key, cfg, resume):
    """Reconstruct metrics from saved predictions on resume, with no refitting."""
    from src.k2muse_speed_decoding.training import SPEEDS, fit, predict, scores
    import numpy as np
    import torch

    skip = path.exists()
    if skip:
        if not resume:
            raise FileExistsError(path)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (any(saved[k] != v for k, v in key.items()) or saved['steps'] != cfg['updates']
                or tuple(saved['channels']) != tuple(cfg['channels'])):
            raise ValueError(f'Checkpoint mismatch {path}')
        predicted = {s: saved['predictions'][s].numpy() for s in SPEEDS}
    else:
        saved = fit(data['train'], data['val'], key['model'], key['condition'], key['seed'], cfg)
        predicted = predict(saved, data['test'])
        saved.update(subject=key['subject'],
                     predictions={s: torch.from_numpy(predicted[s].copy()) for s in SPEEDS})
    rows = []
    for speed in SPEEDS:
        values = scores(data['test'][speed]['y'], predicted[speed])
        values = {k: v.item() if isinstance(v, np.generic) else v for k, v in values.items()}
        rows.append(dict(**key, speed=speed, **values, selected_step=saved['selected_step'],
                         validation_mse=saved['validation_mse'], schedule_sha256=saved['schedule_sha256']))
    if skip:
        if rows != saved['metrics']:
            raise ValueError(f'Inconsistent saved predictions or metrics {path}')
    else:
        saved['metrics'] = rows
        _atomic(path, lambda p: torch.save(saved, p))
    return rows, skip


def _run_fits(run, cfg, record, resume):
    from src.baetens_speed_decoding.data import load_splits
    total = _total(record)
    metrics, hashes = [], {}
    started, fresh = perf_counter(), 0
    for seed in cfg['seeds']:
        for subject in record['subjects']:
            folder = run / 'fits' / subject
            folder.mkdir(parents=True, exist_ok=True)
            data = load_splits(ROOT / cfg['dataset'], ROOT / cfg['splits'], subject,
                               ('train', 'val', 'test'))
            for model in cfg['models']:
                for condition in cfg['conditions']:
                    key = dict(subject=subject, model=model, condition=condition, seed=seed)
                    path = folder / f'{model}_{condition}_{seed}.pt'
                    rows, skipped = _checkpoint(path, data, key, cfg, resume)
                    pair = (subject, condition, seed)
                    digest = rows[0]['schedule_sha256']
                    if hashes.setdefault(pair, digest) != digest:
                        raise RuntimeError(f'Batch schedules disagree for {pair}')
                    metrics.extend(rows)
                    if not skipped:
                        fresh += 1
                        count = len(metrics) // 3
                        minutes = (perf_counter() - started) * (total - count) / fresh / 60
                        print(f'{datetime.now():%H:%M:%S} {count}/{total} {subject} {model}'
                              f' {condition} s{seed} best={rows[0]["selected_step"]}'
                              f' ETA={minutes:.1f}min', flush=True)
            if fresh or len(metrics) == total * 3:
                _metrics_file(run, metrics)
        print(f'SEED {seed} COMPLETE', flush=True)
    if len(metrics) != total * 3:
        raise RuntimeError('Incomplete result matrix')


def execute(resume=None):
    # Configure deterministic cuBLAS before the first CUDA context is acquired.
    from src.k2muse_speed_decoding import training
    from src.preprocessing.emg import sha256
    from src.ultra_speed_decoding.training import new_run
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    if cfg['conditions'] != [*training.SPEEDS, 'mixed']:
        raise ValueError('Expected three single-speed conditions and mixed training')
    record = _manifest(cfg)
    if resume is None:
        run = new_run(ROOT / cfg['output'], cfg['method_version'])
        record['started'] = datetime.now().astimezone().isoformat()
    else:
        run = Path(resume).resolve()
        prior = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        if any(prior[k] != v for k, v in record.items()):
            raise ValueError('Run configuration, data, code or environment changed')
        if prior['status'] == 'complete':
            raise ValueError('This run is already complete')
        record = prior
    record.update(status='running')
    _manifest_file(run, record)
    print('RUN', run, flush=True)
    try:
        _run_fits(run, cfg, record, resume is not None)
    except BaseException:
        record.update(status='interrupted')
        _manifest_file(run, record)
        raise
    record.update(status='complete', completed=datetime.now().astimezone().isoformat(),
                  fits=_total(record), metrics_sha256=sha256(run / 'metrics.csv'))
    _manifest_file(run, record)
    print('COMPLETE', run, flush=True)
    return run
