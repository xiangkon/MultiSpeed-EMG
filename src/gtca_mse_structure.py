"""Train a second, matched A1-A4 grid with the same full-batch MSE as A5."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch

from src import gtca_ablations as paired
from src.gtca_ablations import (ROOT, REF, array_hash, context, fit, load, location,
                                loss, network, paired_inputs, pool, u, validate)

CONFIG = ROOT / 'configs/gtca_mse_structure.json'
SPEC = u.read_json(CONFIG)
BASE = ROOT / SPEC['paired_run']
GROUPS = ('Full', *SPEC['variants'])


def protocol():
    configs, archive, hashes = paired.protocol()
    prior = u.read_json(BASE / 'manifest.json')
    audit = u.read_json(BASE / 'evaluation.json')
    if (prior['configs'] != configs or u.sha256(BASE / 'manifest.json') != audit['manifest']
            or u.sha256(BASE / 'metrics.csv') != audit['outputs']['metrics.csv']
            or ROOT / SPEC['protocol'] != paired.CONFIG
            or GROUPS != paired.GROUPS[:-1] or SPEC['loss'] != 'MSE'
            or any(SPEC[k] != paired.SPEC[k] for k in
                   ('updates','validation_interval','selection','bootstrap','statistics_seed'))):
        raise ValueError('The matched evaluation or training settings have changed')
    sources = {}
    for name, cfg in configs.items():
        for s in cfg['subjects']:
            for k in cfg['seeds']:
                key = name, s, k, 'A5'
                path, original = location(BASE, archive, *key)
                digest = audit['checkpoints'][path.relative_to(ROOT).as_posix()]
                if original is not None and original != digest:
                    raise ValueError(path)
                sources[key] = path, digest
    if len(sources) != 170:
        raise ValueError('Incomplete paired A5 grid')
    for path in (CONFIG, Path(__file__), BASE/'manifest.json', BASE/'evaluation.json',
                 BASE/'metrics.csv', ROOT/'scripts/gtca_mse_structure.py'):
        hashes[path.relative_to(ROOT).as_posix()] = u.sha256(path)
    return configs, sources, hashes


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
    elif any(run.iterdir()):
        raise FileExistsError(run)
    else:
        u.write_json(dest, manifest)
    start = perf_counter()
    done = fresh = 0
    total = len(sources) * len(SPEC['variants'])
    for name, cfg in configs.items():
        torch.use_deterministic_algorithms(name == 'ultra')
        ref, old, _, speeds = context(name)
        nets = {g:network(g,[0.,0.],[1.,1.],1.).cuda().eval() for g in GROUPS}
        for s in cfg['subjects']:
            data = pool(name, old, cfg, s, ['train','val'])
            refs = u.read_json(REF/name/'reference'/f'{s}.json')
            for k in cfg['seeds']:
                plan = paired_inputs(name, ref, s, k, data['train'], speeds, cfg)
                control, digest = sources[name,s,k,'A5']
                baseline, _ = load(control, digest)
                validate(nets['Full'],baseline,s,k,'A5',plan,data['val'],speeds,name)
                inputs = (plan[0], array_hash(plan[0]), *plan[2:])
                for g in SPEC['variants']:
                    path, _ = location(run, sources, name, s, k, g)
                    new = not path.exists()
                    if new:
                        saved = fit(name,s,'MSE',k,data,cfg,speeds,inputs,refs,
                                    factory=partial(network,g),direct=True,mixed_loss=loss)
                        saved['group'] = g
                    else:
                        saved, _ = load(path,None)
                    validate(nets[g],saved,s,k,g,plan,data['val'],speeds,name,expected_loss='MSE')
                    if new:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with TemporaryDirectory(dir=path.parent) as tmp:
                            temp = Path(tmp)/path.name
                            torch.save(saved, temp)
                            temp.rename(path)
                        fresh += 1
                    done += 1
                    if done <= 4 or g == GROUPS[-1]:
                        elapsed = perf_counter()-start
                        eta = elapsed*(total-done)/fresh/60 if fresh else 0.
                        print(f'{name} {s} seed={k} {g} {done}/{total}, {fresh} new, '
                              f'{elapsed:.1f}s, ETA {eta:.1f} min', flush=True)
    if done != total:
        raise RuntimeError('Incomplete training grid')
