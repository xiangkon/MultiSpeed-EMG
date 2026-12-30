"""CPU CSEB counterpart of the direct rad/s ULTra MLP, with MLP-specific references."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.gtca_baseline_statistics import ULTRA
from src.gtca_crossfit import ultra_blocks
from src.gtca_default import DEFAULT_LOSS, max_mean_relative_rmse
from src.k2muse_speed_decoding.training import schedule
from .data import ROOT, SPEEDS, load_features, read_json, sha256, write_json
from .direct_mlp import SEEDS, SUBJECTS, _protocol
from .evaluation import write_csv
from .training import SpeedMLP, balanced_scaler, fit_seed, predict, select_pools


def _reference(subject, speed, data, cfg):
    """Hold out each half of the training cycles once, filtering within halves."""
    cfg = dict(cfg, training=dict(cfg['training'], validation_interval=5000))
    halves = [({'x': b['features'], 'y': b['y']}, times)
              for b, times in ultra_blocks(subject, speed, data)]
    folds = []
    for k in range(2):
        train, span = halves[k]
        held, other = halves[1-k]
        saved, _ = fit_seed({speed: train}, {speed: held}, cfg, 0)
        if saved['selected_step'] != 5000:
            raise ValueError('References must use the fixed final step')
        error = predict(saved, held['x']) - held['y']
        mse = float(np.mean(error**2))
        np.testing.assert_allclose(mse, saved['validation_mse_rad_s_squared'], rtol=1e-5)
        folds.append(dict(train=span, held=other, n=len(error), mse=mse))
    rmse = float(np.sqrt(sum(f['mse']*f['n'] for f in folds) / sum(f['n'] for f in folds)))
    if not np.isfinite(rmse) or rmse <= 0:
        raise ValueError((subject, speed, rmse))
    return dict(rmse=rmse, folds=folds)


def _mixed(train, valid, cfg, seed, refs):
    torch.manual_seed(seed)
    budget = cfg['training']
    mean, scale = balanced_scaler(train, select_pools(train, cfg, seed))
    net = SpeedMLP(mean, scale, cfg['network'])
    optimizer = torch.optim.Adam(net.parameters(), lr=budget['learning_rate'])
    # The mixed condition uses all windows. The three-speed schedule vectorizes
    # fit_seed's per-speed replacement draws, with the extra window rotating.
    lengths = [len(train[v]['y']) for v in SPEEDS]
    idx = torch.from_numpy(schedule(lengths, budget['updates'], budget['batch_size'], seed))
    groups = torch.from_numpy(np.repeat(np.arange(len(SPEEDS)), lengths))
    labels = torch.arange(len(SPEEDS))[:, None]
    ref = torch.tensor([refs[v]['rmse'] for v in SPEEDS], dtype=torch.float32)
    x, y = (torch.tensor(np.concatenate([train[v][f] for v in SPEEDS]), dtype=torch.float32)
            for f in ('x', 'y'))
    val = [(torch.tensor(valid[v]['x'], dtype=torch.float32),
            torch.tensor(valid[v]['y'], dtype=torch.float32)) for v in SPEEDS]
    best, history = np.inf, []
    for step, batch in enumerate(idx, 1):
        optimizer.zero_grad(set_to_none=True)
        se = (net(x[batch])-y[batch]).square()
        mask = groups[batch] == labels
        loss = max_mean_relative_rmse((mask*se).sum(1)/mask.sum(1), ref)
        if not torch.isfinite(loss):
            raise ValueError((seed, step, 'Nonfinite CSEB loss'))
        loss.backward()
        optimizer.step()
        if step % budget['validation_interval']:
            continue
        net.eval()
        with torch.no_grad():
            score = float(np.mean([float((net(a)-b).square().mean()) for a, b in val]))
        net.train()
        if not np.isfinite(score):
            raise ValueError((seed, step, 'Nonfinite MSE'))
        history.append((step, score))
        if score < best:
            best = score
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    return dict(seed=seed, state_dict=state, target_unit='rad/s', network=cfg['network'],
                selected_step=min(history, key=lambda item: item[1])[0], validation=history,
                x_mean=mean.tolist(), x_scale=scale.tolist())


def _fit(run, subject, path, configs):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = read_json(path)
    refs = {v: _reference(subject, v, data, configs[v]) for v in SPEEDS}
    train, valid = ({v: load_features(path, data, subject, v, part) for v in SPEEDS}
                    for part in ('train', 'validation'))
    models = [_mixed(train, valid, configs['mixed'], k, refs) for k in SEEDS]
    dest = run/'fits'/f'{subject}.pt'
    with dest.open('xb') as stream:
        torch.save(dict(subject=subject, models=models), stream)
    return refs, sha256(dest)


def _evaluate(run, path, data, hashes):
    torch.set_num_threads(1)
    rows = []
    for subject in SUBJECTS:
        dest = run/'fits'/f'{subject}.pt'
        if sha256(dest) != hashes[subject]:
            raise ValueError(dest)
        saved = torch.load(dest, map_location='cpu', weights_only=True)
        if saved['subject'] != subject or [m['seed'] for m in saved['models']] != SEEDS:
            raise ValueError(subject)
        valid = [load_features(path, data, subject, v, 'validation') for v in SPEEDS]
        for model in saved['models']:
            history = model['validation']
            if ([step for step, _ in history] != list(range(50, 5001, 50))
                    or model['selected_step'] != min(history, key=lambda pair: pair[1])[0]):
                raise ValueError((subject, model['seed']))
            mse = np.mean([np.mean((predict(model, z['x'])-z['y'])**2) for z in valid])
            np.testing.assert_allclose(mse, min(value for _, value in history), rtol=1e-5)
        for speed in SPEEDS:
            test = load_features(path, data, subject, speed, 'test')
            for model in saved['models']:
                error = predict(model, test['x'])-test['y']
                rmse = float(np.sqrt(np.mean(error**2)))
                if not np.isfinite(rmse) or len(error) != data['scope'][subject][speed]['splits']['test']['samples']:
                    raise ValueError((subject, speed, model['seed']))
                rows.append(dict(dataset='ultra', subject=subject, model='mlp', seed=model['seed'],
                                 speed=speed, step=model['selected_step'], rmse=rmse, windows=len(error)))
    write_csv(run/'metrics.csv', rows)


def run_experiment(run, workers):
    start = perf_counter()
    path, data, spec = _protocol()
    source = ULTRA/'mlp/manifest.json'
    mse = read_json(source)
    if mse['status'] != 'evaluated' or any(mse[k] != spec[k] for k in
            ('dataset_sha256', 'training_configs', 'subjects', 'seeds', 'device', 'test_speeds')):
        raise ValueError('MSE and CSEB protocols differ')
    sources = (source, Path(__file__), ROOT/'src/gtca_crossfit.py', ROOT/'src/gtca_default.py',
               ROOT/'src/k2muse_speed_decoding/training.py')
    record = dict(spec, method_version='ultra_mlp_cseb_5k_v1', loss=DEFAULT_LOSS,
                  planned_fits=len(SUBJECTS)*len(SEEDS), reference_seed=0, reference_step=5000,
                  hashes={s.relative_to(ROOT).as_posix(): sha256(s) for s in sources},
                  references={}, checkpoints={}, status='training')
    run.mkdir(parents=True, exist_ok=False)
    (run/'fits').mkdir()
    write_json(run/'manifest.json', record)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_fit, run, s, path, spec['training_configs']): s for s in SUBJECTS}
        for job in as_completed(jobs):
            s = jobs[job]
            record['references'][s], record['checkpoints'][s] = job.result()
            write_json(run/'manifest.json', record)
            print(s, len(record['references']), 'of', len(SUBJECTS), round(perf_counter()-start), 's', flush=True)
    _evaluate(run, path, data, record['checkpoints'])
    record.update(status='evaluated', metrics=sha256(run/'metrics.csv'))
    write_json(run/'manifest.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run_experiment(args.output.resolve(), args.workers)
