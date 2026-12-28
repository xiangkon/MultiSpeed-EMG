"""Recover the 5k validation minima of direct-output BHaM baselines."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.gtca_15k import (ROOT, array_hash, fit, inputs, location, model,
                          protocol, sampling, scaler, u)
from src.gtca_15k_evaluation import check_fit, predict, scores, write_csv


PRIOR = ROOT / 'outputs/gtca_15k/gtca_direct_15k_v1_20261226'
MODELS = ('cnn_lstm', 'cnn', 'mlp')
LIMIT = 5000


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def baseline(saved, key, prefix, stats):
    s, m, c, k = key
    history = np.asarray(saved['history'])
    if ((saved['subject'], saved['model'], saved['condition'], saved['seed']) != key
            or saved['loss'] != 'MSE' or saved['schedule_sha256'] != array_hash(prefix)
            or not np.isfinite(history).all()
            or not np.array_equal(history[:, 0], np.arange(50, LIMIT + 1, 50))):
        raise ValueError(key)
    np.testing.assert_allclose(history[:, 2], history[:, 3:].mean(1))
    for field, stat in zip(('mean', 'scale'), stats):
        np.testing.assert_array_equal(saved[field].numpy(), stat)
    return min(saved['history'], key=lambda row: row[2])


def recover(run, key, data, group, cfg, plan, stats, previous):
    s, m, c, k = key
    prefix, digest = plan
    archive = location(PRIOR, 'bham', *key)
    if u.sha256(archive) != previous[archive.relative_to(ROOT).as_posix()]:
        raise ValueError(archive)
    saved = load(archive)
    check_fit(saved, key, digest, stats)
    best = min(saved['history'][:100], key=lambda row: row[2])
    if best[0] in saved['states']:
        return archive, saved, best
    path = location(run, 'bham', *key)
    if not path.exists():
        fresh = fit(data, (prefix, array_hash(prefix), *stats), None,
                    dict(cfg, model=m, updates=LIMIT), k, 'MSE', [LIMIT],
                    speeds=group, mse_model=lambda: model(m))
        fresh.update(subject=s, model=m, condition=c, mean=torch.from_numpy(stats[0]),
                     scale=torch.from_numpy(stats[1]))
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            temp = Path(tmp) / path.name
            torch.save(fresh, temp)
            with path.open('xb') as stream:
                stream.write(temp.read_bytes())
    new = load(path)
    return path, new, baseline(new, key, prefix, stats)


def run(run):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(False)
    _, old, cfg, speeds = protocol('bham')
    if (cfg['target_scale_rad_s'] != 1 or cfg['validation_interval'] != 50
            or cfg['seeds'] != list(range(5)) or len(cfg['subjects']) != 22
            or cfg['updates'] != 15000):
        raise ValueError('Unexpected source configuration')
    prior = u.read_json(PRIOR / 'manifest.json')
    if prior['configs']['bham'] != cfg:
        raise ValueError('Changed training configuration')
    sources = [PRIOR/'manifest.json', PRIOR/'evaluation.json', Path(__file__),
               ROOT/'scripts/gtca_baseline_5k.py', ROOT/'src/gtca_15k.py',
               ROOT/'src/gtca_15k_evaluation.py', ROOT/'src/ultra_speed_decoding/l11_budget.py',
               ROOT/'src/gtca_shared_training.py', ROOT/'src/k2muse_speed_decoding/training.py',
               ROOT/'src/bham_speed_decoding/study.py', ROOT/'src/bham_speed_decoding/data.py']
    meta = dict(version='bham_direct_baselines_5k_v1', config=dict(cfg, updates=LIMIT),
                models=list(MODELS), loss='MSE', unit='rad/s', source=PRIOR.relative_to(ROOT).as_posix(),
                selection='first minimum of equal-speed validation MSE, steps 50 to 5000',
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                hashes={p.relative_to(ROOT).as_posix(): u.sha256(p) for p in sources})
    manifest = run/'manifest.json'
    if manifest.exists():
        if u.read_json(manifest) != meta or (run/'evaluation.json').exists():
            raise ValueError('Completed or changed run')
    else:
        run.mkdir(parents=True)
        u.write_json(manifest, meta)
    previous = u.read_json(PRIOR/'evaluation.json')['hashes']
    nets = {m: model(m).cuda().eval() for m in MODELS}
    chosen, hashes, rows = {}, {}, []
    started, retrained, largest = perf_counter(), 0, 0.
    for s in cfg['subjects']:
        data = inputs('bham', old, cfg, s, ['train', 'val'])
        for c in ('mixed', *speeds):
            group = speeds if c == 'mixed' else (c,)
            plans = {k: sampling(data, group, cfg, k) for k in cfg['seeds']}
            for m in MODELS:
                stats = scaler(data['train'], group, 'features' if m == 'mlp' else 'x')
                for k in cfg['seeds']:
                    key = s, m, c, k
                    path, saved, best = recover(run, key, data, group, cfg, plans[k], stats, previous)
                    retrained += path.is_relative_to(run)
                    if best[0] > LIMIT or (m != 'mlp' and saved['states'][best[0]]['target_scale'].item() != 1):
                        raise ValueError(key)
                    pred = predict(nets[m], saved, best[0], data['val'], group, m)
                    for v, out, expected in zip(group, pred, best[3:], strict=True):
                        mse = scores(data['val'][v]['y'], out)['rmse']**2
                        np.testing.assert_allclose(mse, expected, rtol=1e-5, atol=1e-7)
                        largest = max(largest, abs(mse-expected))
                    hashes[path] = u.sha256(path)
                    chosen[key] = path, int(best[0])
            print(s, c, len(chosen), 'validated,', retrained, 'new,',
                  round(perf_counter()-started, 1), 's', flush=True)
    if len(chosen) != 990 or len(hashes) != 990:
        raise ValueError('Incomplete validation grid')
    samples = {}
    for subject in cfg['subjects']:
        test = inputs('bham', old, cfg, subject, ['test'])['test']
        for v in speeds:
            samples[f'bham/{subject}/{v}'] = array_hash(test[v]['time'], test[v]['y'])
        for (s, m, c, k), (path, step) in chosen.items():
            if s != subject:
                continue
            if u.sha256(path) != hashes[path]:
                raise ValueError(path)
            group = speeds if c == 'mixed' else (c,)
            pred = predict(nets[m], load(path), step, test, group, m)
            for v, out in zip(group, pred, strict=True):
                rows.append(dict(subject=s, model=m, condition=c, seed=k, speed=v,
                                 step=step, **scores(test[v]['y'], out)))
    if len(rows) != 1320:
        raise ValueError('Unexpected test grid')
    write_csv(run/'metrics.csv', rows)
    def relative(path):
        return ('new/' + path.relative_to(run).as_posix() if path.is_relative_to(run)
                else 'archive/' + path.relative_to(PRIOR).as_posix())
    u.write_json(run/'evaluation.json', dict(metrics=u.sha256(run/'metrics.csv'),
                 checkpoints={relative(p): h for p, h in hashes.items()},
                 test_samples=samples, validation_max=largest, retrained=retrained))
    print('Validated', len(chosen), 'tested', len(rows), 'max discrepancy', largest, flush=True)
