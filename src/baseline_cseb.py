"""CSEB for the direct-output waveform baselines and BHaM feature MLP."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.gtca_15k import ROOT, inputs, model, protocol, scaler, u
from src.gtca_15k_evaluation import write_csv
from src.gtca_ablations import loss
from src.gtca_baseline_5k import PRIOR, LIMIT
from src.gtca_baseline_statistics import ABLATION, BHAM, ULTRA, BASELINES, matrices
from src.gtca_crossfit import bham_blocks, ultra_blocks
from src.gtca_default import DEFAULT_LOSS
from src.gtca_shared_training import array_hash, fit, paired_inputs
from src.k2muse_speed_decoding import training


BHAM_RUN = BHAM/'bham_direct_baselines_5k_v1_20261228'
MODELS = {'ultra': BASELINES[:2], 'bham': BASELINES}


def calibrate(blocks, key, cfg):
    """Refit the same architecture on each half, with no validation-based selection."""
    refs = {}
    for speed, halves in blocks.items():
        folds = []
        for train, held in (halves, halves[::-1]):
            saved = training.fit({speed:train[0]}, {speed:held[0]}, key, speed, 0,
                                 dict(cfg, validation_interval=LIMIT),
                                 factory=lambda m, channels: model(m))
            if saved['selected_step'] != LIMIT or saved['loss'] != 'MSE':
                raise ValueError('Expected a fixed-step single-speed fit')
            pred = training.predict(saved, {speed:held[0]}, speed_order=[speed],
                                    factory=lambda m, channels: model(m))[speed]
            sse = float(np.square(pred.astype(float)-held[0]['y']).sum())
            np.testing.assert_allclose(sse/len(pred), saved['validation_mse'], rtol=1e-5)
            folds.append(dict(train=train[1], held=held[1], n=len(pred), sse=sse,
                              schedule_sha256=saved['schedule_sha256']))
        rmse = np.sqrt(sum(r['sse'] for r in folds)/sum(r['n'] for r in folds))
        if not np.isfinite(rmse) or rmse <= 0:
            raise ValueError((key, speed, rmse))
        refs[speed] = dict(folds=folds, rmse=float(rmse))
    return refs


def verify_mse_plan(dataset, subject, key, seed, plan, hashes):
    draws, digest, mean, scale = plan
    if dataset == 'ultra':
        folder = ULTRA/key/'fits'/subject/'mixed'/f'seed_{seed}'
        record = u.read_json(folder/'result.json')
        path = folder/'equal.pt'
        if (record['loss'] != 'MSE' or record['schedule_sha256'] != digest
                or u.sha256(path) != record['files']['equal.pt']):
            raise ValueError(path)
        old = torch.load(path, weights_only=True, map_location='cpu')
        stats = old['emg_mean'], old['emg_scale']
    else:
        suffix = f'bham/fits/{subject}/{key}_mixed_{seed}.pt'
        src = 'new' if 'new/'+suffix in hashes else 'archive'
        path = (BHAM_RUN if src == 'new' else PRIOR)/suffix
        if u.sha256(path) != hashes[src+'/'+suffix]:
            raise ValueError(path)
        old = torch.load(path, weights_only=True, map_location='cpu')
        if (old['loss'] != 'MSE' or old['schedule_sha256'] != array_hash(draws)
                and old['prefix_sha256'] != array_hash(draws)):
            raise ValueError(path)
        stats = old['mean'], old['scale']
    for tensor, expected in zip(stats, (mean, scale)):
        np.testing.assert_array_equal(tensor.numpy().ravel(), expected.ravel())


def network(key, mean, scale):
    net = model(key)
    if key != 'mlp':
        net.emg_mean.copy_(torch.as_tensor(mean).reshape_as(net.emg_mean))
        net.emg_scale.copy_(torch.as_tensor(scale).reshape_as(net.emg_scale))
    return net


@torch.no_grad()
def predict(saved, part, speeds):
    key = saved['model']
    net = model(key).cuda().eval()
    net.load_state_dict(saved['state_dict'])
    field = 'features' if key == 'mlp' else 'x'
    x = torch.as_tensor(np.concatenate([part[v][field] for v in speeds]),
                        dtype=torch.float32, device='cuda')
    if key == 'mlp':
        x = (x-saved['mean'].cuda())/saved['scale'].cuda()
    chunks = x.split(256) if len(speeds) == 3 else [x]
    pred = torch.cat([net(z).flatten() for z in chunks]).cpu().numpy()
    return np.split(pred, np.cumsum([len(part[v]['y']) for v in speeds])[:-1])


def checkpoint(folder, subject, key, seed, plan, refs, data, cfg, name, speeds):
    path = folder/f'{key}_{seed}.pt'
    if not path.exists():
        res = fit(name, subject, DEFAULT_LOSS, seed, data, cfg, speeds, plan, refs,
                  factory=lambda mean, scale, q: network(key, mean, scale),
                  direct=True, mixed_loss=loss, mlp=key == 'mlp')
        res.update(model=key, mean=torch.from_numpy(plan[2]), scale=torch.from_numpy(plan[3]),
                   reference=[refs[v]['rmse'] for v in speeds])
        with TemporaryDirectory() as tmp:
            tmpfile = Path(tmp)/path.name
            torch.save(res, tmpfile)
            with path.open('xb') as f:
                f.write(tmpfile.read_bytes())
    z = torch.load(path, map_location='cpu', weights_only=True)
    hist = np.asarray(z['history'])
    best = hist[hist[:,2].argmin()]
    if ((z['subject'], z['model'], z['seed'], z['loss']) != (subject, key, seed, DEFAULT_LOSS)
            or z['schedule_sha256'] != plan[1] or z['selected_step'] != best[0]
            or z['reference'] != [refs[v]['rmse'] for v in speeds]
            or not np.isfinite(hist).all() or not np.array_equal(hist[:,0], np.arange(50, LIMIT+1, 50))):
        raise ValueError(path)
    np.testing.assert_allclose(hist[:,2], hist[:,3:].mean(1))
    for speed, pred, mse in zip(speeds, predict(z, data['val'], speeds), best[3:], strict=True):
        np.testing.assert_allclose(np.square(pred-data['val'][speed]['y']).mean(), mse, rtol=1e-5)
    return path, u.sha256(path)


def run(root, name):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(name == 'ultra')
    ref, old, cfg, speeds = protocol(name)
    cfg = dict(cfg, updates=LIMIT)
    people, _ = matrices(name, BHAM_RUN)
    if (people != cfg['subjects'] or cfg['seeds'] != list(range(5))
            or cfg['batch_size'] != 64 or cfg['validation_interval'] != 50):
        raise ValueError('Mismatched populations or budgets')
    ds = u.read_json(Path(old['dataset_manifest'])) if name == 'ultra' else None
    hashes = u.read_json(BHAM_RUN/'evaluation.json')['checkpoints']
    expected = u.read_json(ABLATION/'evaluation.json')['test_samples']
    sources = [Path(__file__), ref/'manifest.json', ULTRA/'manifest.json' if ds else BHAM_RUN/'manifest.json',
               ABLATION/'evaluation.json', ROOT/'scripts/baseline_cseb_5k.py']
    sources += [ROOT/'src'/f'{p}.py' for p in (
        'gtca_15k', 'gtca_crossfit', 'gtca_shared_training', 'gtca_default', 'gtca_ablations',
        'bham_speed_decoding/study', 'k2muse_speed_decoding/training',
        'ultra_speed_decoding/raw_waveform_controls')]
    meta = dict(version='baseline_cseb_direct_v1', dataset=name, config=cfg,
                models=list(MODELS[name]), loss=DEFAULT_LOSS, unit='rad/s', speeds=list(speeds),
                reference='per model, subject and speed, chronological training halves, seed 0, '
                          'MSE at step 5000, pooled out-of-fold squared errors',
                selection='first minimum of equal-speed validation MSE',
                evaluation='all held-out windows, average seeds within subject then subjects',
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in sources})
    dest = root/name
    manifest = dest/'manifest.json'
    if manifest.exists():
        if u.read_json(manifest) != meta or (dest/'metrics.csv').exists():
            raise ValueError('Changed or completed run')
    else:
        dest.mkdir(parents=True)
        u.write_json(manifest, meta)
    start, fits = perf_counter(), {}
    for subject in people:
        folder = dest/'fits'/subject
        folder.mkdir(exist_ok=True, parents=True)
        data = inputs(name, old, cfg, subject, ['train','val'])
        plans = [paired_inputs(name, ref, subject, k, data['train'], speeds, cfg) for k in cfg['seeds']]
        blocks = {v:list(ultra_blocks(subject, v, ds) if ds else bham_blocks(subject, v, cfg))
                  for v in speeds}
        for key in MODELS[name]:
            path = folder/f'{key}_reference.json'
            if not path.exists():
                u.write_json(path, calibrate(blocks, key, cfg))
            refs = u.read_json(path)
            for seed, plan in enumerate(plans):
                if key == 'mlp':
                    plan = (*plan[:2], *scaler(data['train'], speeds, 'features'))
                verify_mse_plan(name, subject, key, seed, plan, hashes)
                fits[subject,key,seed] = checkpoint(folder, subject, key, seed, plan, refs,
                                                    data, cfg, name, speeds)
            print(name, subject, key, len(fits), 'mixed fits verified,',
                  round(perf_counter()-start, 1), 's', flush=True)
    rows = []
    for subject in people:
        test = inputs(name, old, cfg, subject, ['test'])['test']
        for v in speeds:
            if array_hash(test[v]['time'], test[v]['y']) != expected[f'{name}/{subject}/{v}']:
                raise ValueError((subject, v))
        for (s, key, k), (path, digest) in fits.items():
            if s != subject:
                continue
            if u.sha256(path) != digest:
                raise ValueError(path)
            z = torch.load(path, map_location='cpu', weights_only=True)
            for v, pred in zip(speeds, predict(z, test, speeds), strict=True):
                score = training.scores(test[v]['y'], pred)
                rows.append(dict(dataset=name, subject=s, model=key, seed=k, speed=v,
                                 step=z['selected_step'], rmse=score['rmse'], windows=len(pred)))
    if len(rows) != len(people)*len(MODELS[name])*5*len(speeds):
        raise ValueError('Incomplete test grid')
    write_csv(dest/'metrics.csv', rows)
    u.write_json(dest/'evaluation.json', dict(metrics=u.sha256(dest/'metrics.csv'),
                 checkpoints={p.relative_to(dest).as_posix():h for p,h in fits.values()}))
    print(name, len(rows), 'held-out scores', flush=True)
