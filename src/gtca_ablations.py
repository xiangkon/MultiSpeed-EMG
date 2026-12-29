"""Paired structural and objective ablations of direct GTCA, using frozen Full schedules."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch

from src.gtca_shared_training import ROOT, array_hash, context, fit, paired_inputs, pool, u
from src.gtca_shared_evaluation import predict, scores
from src.ultra_speed_decoding.gtca_interval import build_model
from src.gtca_default import (DEFAULT_LOSS, CONFIG as DEFAULT_CONFIG, ARCHIVE_KEY,
                              max_mean_relative_rmse, archived_loss)

CONFIG = ROOT/'configs/gtca_ablations.json'
SPEC = u.read_json(CONFIG)
STRUCTURES = u.read_json(ROOT/SPEC['structures'])['structures']
GROUPS = ('Full', 'A1', 'A2', 'A3', 'A4', 'A5')
DATASETS = tuple(SPEC['full'])
REF = ROOT/SPEC['reference']
MSE = ROOT/SPEC['mse_archive']
FULL = {name: ROOT/path for name, path in SPEC['full'].items()}


def network(group, mean, scale, target_scale):
    item = STRUCTURES.get(group, dict(ablation='c08_terminal_attention', parameters=62341))
    net = build_model(mean, scale, target_scale, item['ablation'])
    if group not in GROUPS or target_scale != 1 or sum(p.numel() for p in net.parameters()) != item['parameters']:
        raise ValueError(group)
    return net


def loss(code, mse, reference, err):
    if code == 'MSE':
        return err.square().mean()
    if code != DEFAULT_LOSS:
        raise ValueError(code)
    return max_mean_relative_rmse(mse, reference)


def protocol():
    parent = u.read_json(REF/'manifest.json')
    archive = u.read_json(MSE/'evaluation.json')
    if u.sha256(MSE/'metrics.csv') != archive['metrics']:
        raise ValueError('Changed archived comparison')
    if SPEC['default_mixed_loss'] != DEFAULT_LOSS:
        raise ValueError('Unexpected mixed objective')
    files = [CONFIG, DEFAULT_CONFIG, ROOT/'src/gtca_default.py',
             ROOT/SPEC['structures'], REF/'manifest.json', MSE/'evaluation.json', MSE/'metrics.csv',
             Path(__file__), ROOT/'scripts/gtca_ablations.py']
    files += [ROOT/'src'/f'{module}.py' for module in (
        'gtca_shared_training', 'gtca_crossfit', 'k2muse_speed_decoding/training',
        'ultra_speed_decoding/gtca_interval', 'ultra_speed_decoding/gtca_encoding',
        'ultra_speed_decoding/gtca_ablation_models', 'ultra_speed_decoding/gtca_no_channel',
        'ultra_speed_decoding/temporal_components', 'ultra_speed_decoding/raw_sat',
        'ultra_speed_decoding/l11_budget')]
    configs, sources = {}, {}
    for name, base in FULL.items():
        ref, old, cfg, speeds = context(name)
        cfg = dict(cfg, target_scale_rad_s=1.)
        if cfg != parent['configs'][name] or cfg != u.read_json(base/'manifest.json')['config']:
            raise ValueError('Changed Full protocol')
        if (cfg['updates'], cfg['validation_interval'], cfg['seeds'], cfg['batch_size'],
                cfg['waveform_lr'], cfg['waveform_gradient_clip']) != (
                SPEC['updates'], SPEC['validation_interval'], list(range(5)), 64, .000148, 1):
            raise ValueError(cfg)
        configs[name] = cfg
        files.extend([base/'manifest.json', base/'evaluation.json', ref/'manifest.json'])
        if name == 'ultra':
            files.append(Path(old['dataset_manifest']))
        full_hashes = u.read_json(base/'evaluation.json')['hashes']
        for s in cfg['subjects']:
            f = REF/name/'reference'/f'{s}.json'
            if u.sha256(f) != parent['sha256'][f.relative_to(ROOT).as_posix()]:
                raise ValueError(f)
            files.append(f)
            for v in speeds:
                r = u.read_json(f)[v]
                a, b = r['folds']
                if not (a['train'] == b['held'] and b['train'] == a['held'] and r['rmse'] > 0):
                    raise ValueError((s, v))
                np.testing.assert_allclose(r['rmse']**2, (a['n']*a['mse']+b['n']*b['mse'])/(a['n']+b['n']))
            for k in cfg['seeds']:
                key = f'fits/{s}/{ARCHIVE_KEY}_{k}.pt'
                sources[name,s,k,'Full'] = base/key, full_hashes[key]
                if name == 'bham':
                    (item,) = [(ROOT/p,h) for p,h in archive['hashes'].items()
                               if p.endswith(f'/bham/fits/{s}/MSE_{k}.pt')]
                    sources[name,s,k,'A5'] = item
    if len(sources) != 280:
        raise ValueError('Incomplete reference grid')
    return configs, sources, {p.relative_to(ROOT).as_posix():u.sha256(p) for p in files}


def location(run, sources, name, s, k, group):
    key = name,s,k,group
    if key in sources:
        return sources[key]
    return run/name/'fits'/s/f'{group}_{k}.pt', None


def load(path, digest):
    h = u.sha256(path)
    if digest is not None and digest != h:
        raise ValueError(f'Changed checkpoint {path}')
    return torch.load(path, weights_only=True, map_location='cpu'), h


def selected(z, group):
    hist = np.asarray(z['history'][:100], dtype=float)
    best = hist[hist[:,2].argmin()]
    step = int(best[0])
    state = z['states'][step] if 'states' in z else z['state_dict']
    if group == 'A5' and 'states' in z:
        # Archived BHaM inputs were normalized outside the model.
        for stat in ('mean','scale'):
            state['emg_'+stat] = z[stat].reshape(1,2,1)
    return step, state, best


def audit(z, s, k, group, plan, *, expected_loss=None):
    draws, _, mean, scale = plan
    hist = np.asarray(z['history'][:100], dtype=float)
    code = expected_loss or ('MSE' if group == 'A5' else DEFAULT_LOSS)
    old_mse = group == 'A5' and 'states' in z
    digest = z['prefix_sha256'] if old_mse else z['schedule_sha256']
    if ((z['subject'], z['seed'], archived_loss(z['loss'])) != (s, k, code) or digest != array_hash(draws)
            or not np.array_equal(hist[:,0], np.arange(50,5001,50)) or not np.isfinite(hist).all()
            or (not old_mse and len(z['history']) != 100)):
        raise ValueError((s, k, group))
    np.testing.assert_allclose(hist[:,2], hist[:,3:].mean(1), rtol=1e-12)
    step, state, best = selected(z, group)
    if 'states' not in z and (z['group'],z['steps'],z['selected_step'],z['validation_mse']) != (group,5000,step,best[2]):
        raise ValueError('Changed selection')
    if state['target_scale'].item() != 1:
        raise ValueError('Output not in rad/s')
    for stat, x in [('emg_mean',mean),('emg_scale',scale)]:
        np.testing.assert_array_equal(state[stat].numpy().ravel(), x)
    return step, state, best


def validate(net, z, s, k, group, plan, part, speeds, name, *, expected_loss=None):
    step, state, best = audit(z, s, k, group, plan, expected_loss=expected_loss)
    preds = predict(net, state, part, speeds, 1., name)
    mse = np.array([scores(part[v]['y'], preds[v])['rmse']**2 for v in speeds])
    np.testing.assert_allclose(mse, best[3:], rtol=1e-5, atol=1e-7)
    return step, float(np.abs(mse-best[3:]).max())


def train(run):
    torch.set_num_threads(1)
    configs, sources, hashes = protocol()
    manifest = dict(spec=SPEC, configs=configs, hashes=hashes, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(), groups=list(GROUPS))
    run.mkdir(exist_ok=True, parents=True)
    dest = run/'manifest.json'
    if dest.exists():
        if u.read_json(dest) != manifest or (run/'evaluation.json').exists():
            raise ValueError('Changed training protocol or completed run')
    else:
        u.write_json(dest, manifest)
    start, new = perf_counter(), 0
    for name, cfg in configs.items():
        torch.use_deterministic_algorithms(name == 'ultra')
        ref, old, _, speeds = context(name)
        nets = {g:network(g,[0.,0.],[1.,1.],1.).cuda().eval() for g in GROUPS}
        for s in cfg['subjects']:
            data = pool(name, old, cfg, s, ['train','val'])
            refs = u.read_json(REF/name/'reference'/f'{s}.json')
            for k in cfg['seeds']:
                plan = paired_inputs(name, ref, s, k, data['train'], speeds, cfg)
                for g in ('Full','A5','A1','A2','A3','A4'):
                    path, digest = location(run, sources, name, s, k, g)
                    if digest is not None or path.exists():
                        saved, _ = load(path, digest)
                        validate(nets[g], saved, s, k, g, plan, data['val'], speeds, name)
                        continue
                    paired = (plan[0], array_hash(plan[0]), *plan[2:])
                    saved = fit(name, s, 'MSE' if g == 'A5' else DEFAULT_LOSS, k, data, cfg, speeds,
                                paired, refs, factory=partial(network,g), direct=True, mixed_loss=loss)
                    saved['group'] = g
                    validate(nets[g], saved, s, k, g, plan, data['val'], speeds, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=path.parent) as tmp:
                        temp = Path(tmp)/path.name
                        torch.save(saved, temp)
                        temp.rename(path)
                    new += 1
                print(name, s, k, new, 'new fits', round(perf_counter()-start), 's', flush=True)
