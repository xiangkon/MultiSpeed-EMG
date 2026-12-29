"""Verify paired MSE runs before evaluating their held-out cycles."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.gtca_ablation_evaluation import METRICS, read
from src.gtca_ablations import (
    ROOT, array_hash, context, load, location, network, paired_inputs, pool,
    selected, u, validate,
)
from src.gtca_mse_structure import BASE, GROUPS, SPEC, protocol
from src.gtca_shared_evaluation import predict, scores, write_csv


def _reference():
    """Load the original A5 controls after protocol() verified the archive hashes."""
    rows = [r for r in read(BASE / 'metrics.csv') if r['group'] == 'A5']
    index = {(r['dataset'], r['subject'], int(r['seed']), r['speed']): r for r in rows}
    if len(rows) != 400 or len(index) != len(rows):
        raise ValueError('Incomplete or duplicate A5 test rows')
    return u.read_json(BASE / 'evaluation.json')['test_samples'], index


def _store(path, dst):
    # A prior run may have completed its CSV write before the audit was saved.
    if dst.exists():
        if u.sha256(dst) != u.sha256(path):
            raise FileExistsError(dst)
        return
    with dst.open('xb') as stream:
        stream.write(path.read_bytes())


def evaluate(output_dir: Path) -> list[dict]:
    """Validate all 850 selections, then score exactly 2,000 model-speed pairs."""
    run = Path(output_dir).resolve()
    manifest = run / 'manifest.json'
    if (run / 'evaluation.json').exists():
        raise FileExistsError(run / 'evaluation.json')
    torch.set_num_threads(1)
    configs, sources, hashes = protocol()
    record = u.read_json(manifest)
    if (record['configs'] != configs or record['hashes'] != hashes
            or record['spec'] != SPEC or record['groups'] != list(GROUPS)):
        raise ValueError('Changed MSE training protocol')
    expected_samples, reference = _reference()
    checks, selected_steps, samples, rows = {}, {}, {}, []
    worst = dict.fromkeys(configs, 0.)
    reused = dict.fromkeys(configs, 0.)
    deviation = dict.fromkeys(METRICS, 0.)
    for split in ('val', 'test'):
        if split == 'test' and len(checks) != 850:
            raise ValueError('Incomplete validation grid')
        for name, cfg in configs.items():
            torch.use_deterministic_algorithms(name == 'ultra')
            ref, old, _, speeds = context(name)
            nets = {g: network(g, [0., 0.], [1., 1.], 1.).cuda().eval() for g in GROUPS}
            for s in cfg['subjects']:
                data = pool(name, old, cfg, s, ['train', 'val'] if split == 'val' else ['test'])
                part = data[split]
                if split == 'test':
                    target_rms = {}
                    for v in speeds:
                        t, y = part[v]['time'], part[v]['y']
                        sample = f'{name}/{s}/{v}'
                        samples[sample] = array_hash(t, y)
                        if (len(t) != len(y) or not np.all(np.diff(t) > 0)
                                or samples[sample] != expected_samples[sample]):
                            raise ValueError(f'Changed test windows: {sample}')
                        target_rms[v] = float(np.sqrt(np.mean(np.square(y, dtype=float))))
                for k in cfg['seeds']:
                    if split == 'val':
                        plan = paired_inputs(name, ref, s, k, data['train'], speeds, cfg)
                    for g in GROUPS:
                        # Keep A5's native checkpoint format, including external BHaM scaling.
                        native = 'A5' if g == 'Full' else g
                        path, digest = location(run, sources, name, s, k, native)
                        key = path.relative_to(ROOT).as_posix()
                        if g == 'Full' and digest is None:
                            raise ValueError(f'Missing reference hash: {key}')
                        z, h = load(path, digest if split == 'val' else checks[key])
                        if split == 'val':
                            step, error = validate(nets[g], z, s, k, native, plan, part,
                                                   speeds, name, expected_loss='MSE')
                            checks[key], selected_steps[key] = h, step
                            worst[name] = max(worst[name], error)
                            continue
                        step, state, _ = selected(z, native)
                        if step != selected_steps[key]:
                            raise ValueError(f'Changed selection: {key}')
                        pred = predict(nets[g], state, part, speeds, 1., name)
                        for v in speeds:
                            stat = scores(part[v]['y'], pred[v])
                            a = reference[name, s, k, v]
                            rms = target_rms[v]
                            if stat['windows'] != int(a['windows']) or not np.isclose(
                                    rms, float(a['target_rms']), rtol=1e-12, atol=0):
                                raise ValueError((key, v, 'Changed evaluation scope'))
                            if g == 'Full':
                                if step != int(a['step']):
                                    raise ValueError(f'Changed A5 selection: {key}')
                                for m in METRICS:
                                    delta = abs(float(stat[m]) - float(a[m]))
                                    if not delta <= 1e-7:
                                        raise ValueError((key, v, m, delta))
                                    deviation[m] = max(deviation[m], delta)
                                reused[name] = max(reused[name], abs(stat['rmse'] - float(a['rmse'])))
                            rows.append(dict(dataset=name, subject=s, seed=k, group=g, speed=v,
                                             step=step, windows=stat['windows'], target_rms=rms,
                                             **{m: stat[m] for m in METRICS}))
            print(split, name, 'validation_max', worst[name], 'reuse_rmse_max', reused[name],
                  flush=True)
    seen = {(r['dataset'], r['subject'], r['seed'], r['speed'], r['group']) for r in rows}
    if (samples != expected_samples or len(rows) != 2000
            or seen != {(*key, g) for key in reference for g in GROUPS}):
        raise ValueError('Incomplete or duplicate MSE grid')
    if record != u.read_json(manifest):
        raise ValueError('Manifest changed during evaluation')
    with TemporaryDirectory() as tmp:
        metrics = Path(tmp) / 'metrics.csv'
        write_csv(metrics, rows)
        audit = dict(outputs={metrics.name: u.sha256(metrics)}, checkpoints=checks,
                     test_samples=samples, validation_max=worst, reuse_rmse_max=reused,
                     reuse_metric_max=deviation, manifest=u.sha256(manifest),
                     evaluator=u.sha256(Path(__file__)))
        audit_path = Path(tmp) / 'evaluation.json'
        u.write_json(audit_path, audit)
        _store(metrics, run / metrics.name)
        _store(audit_path, run / audit_path.name)
    return rows
