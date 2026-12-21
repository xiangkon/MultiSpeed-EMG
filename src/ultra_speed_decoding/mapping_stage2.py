"""Run the paired stage 2 training tasks. Formal runs are started manually."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from . import window_round1 as window
from .data import ROOT, SPEEDS, configured_path, read_json, write_json
from .mapping_models import build
from .mapping_protocol import audit_subject, combine, context, keys, load, plans, qualify
from .mapping_training import readouts, train_model
from .training import new_run
from src.preprocessing.emg import sha256
import numpy as np
import sklearn
import torch

DEFAULT = ROOT/'configs/ultra_speed_decoding/mapping_stage2.json'


def atomic_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    write_json(tmp, value)
    tmp.replace(path)


@contextmanager
def exclusive(run):
    # Windows releases the file lock on process exit, including an interrupted run.
    if os.name == 'nt':
        import msvcrt
    else:
        import fcntl
    with (run/'run.lock').open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def setup(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')


def exposure(subject, seed, train, plan):
    at = train['trial']=='slow'
    for name in ('D0','D1','D2'):
        batch = plan['D0'] if name=='D0' else plan['D2']
        counts = np.bincount(batch.ravel(), minlength=len(at))[at]
        cycles = train['cycle_in_split'][at]
        for cycle in np.unique(cycles):
            values = counts[cycles==cycle]
            yield dict(subject=subject,seed=seed,model=name,slow_cycle=int(cycle),keys=len(values),
                       covered=int(np.count_nonzero(values)),exposures=int(values.sum()),
                       min_per_key=int(values.min()),max_per_key=int(values.max()))


def plan_file(run, subject, seed):
    return run/'sampling'/subject/f'seed_{seed}.npz'


def prepare(run, ctx, spec, device):
    _, screen, common = ctx
    revision = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=False)
    code = {name:sha256(Path(__file__).with_name(name)) for name in
            ('mapping_stage2.py','mapping_models.py','mapping_training.py','mapping_protocol.py',
             'window_common.py','window_round1.py','moe_round1.py','moe.py')}
    frozen = dict(spec=spec, code={**window.td.code_hashes(), **code}, git=revision.stdout.strip(),
                  environment=dict(device=device, python=sys.version, torch=str(torch.__version__),
                                   cuda=torch.version.cuda, numpy=np.__version__, sklearn=sklearn.__version__,
                                   gpu=torch.cuda.get_device_name() if device=='cuda' else None),
                  base=screen['base_td'], common_sha256=screen['common_manifest_sha256'],
                  grid=common['fingerprints_by_length']['W200'], splits=screen['split_scope'],
                  thresholds={s:common['speed_bins'][s] for s in spec['subjects']},
                  sampling='Index into slow, normal, fast concatenated train keys. D1 = first slow_n columns of D2.',
                  E1='NumPy PCG64 keyed by base seed, subject and stream 0/1/2 for train/select/evaluate. '
                     'Independent row permutations in step-position or repeat-key order, rotated by sample key.')
    audit, draws, baselines = [], [], []
    manifest = run/'manifest.json'
    previous = read_json(manifest) if manifest.exists() else None
    if previous and any(previous.get(key)!=value for key,value in frozen.items()):
        raise ValueError('Resume requires identical configuration, environment, code and grid')
    for subject in spec['subjects']:
        train, valid, scaler = load(ctx,subject)
        audit.extend(audit_subject(ctx,subject,train,valid,scaler))
        merged = combine(train)
        folder = run/'sampling'/subject
        folder.mkdir(parents=True,exist_ok=True)
        for split, data in [('train',merged),('validation',combine(valid))]:
            target = folder/f'{split}_keys.npz'
            if not previous:
                np.savez_compressed(target, **keys(data))
            with np.load(target) as archive:
                for key, value in keys(data).items():
                    np.testing.assert_array_equal(archive[key],value)
        for seed in spec['seeds']:
            plan, checksum = plans(train,screen['base_td'],seed)
            target = plan_file(run,subject,seed)
            if not previous:
                np.savez_compressed(target,**plan)
            with np.load(target) as archive:
                for key, indices in plan.items():
                    np.testing.assert_array_equal(archive[key],indices)
            draws.extend(exposure(subject,seed,merged,plan))
            baselines.append(qualify(ctx,spec,subject,seed,valid,scaler,checksum,device))
    validation = [row for row in audit if row['split']=='validation']
    counts = [sum(row['windows'] for row in audit if row['split']=='train')]
    counts.extend(sum(row[k] for row in validation) for k in ('windows','bin0','bin1','bin2','bin3','pairs','within'))
    if counts != [19265,5538,551,1566,1633,1788,1302,1285]:
        raise ValueError(f'W200 support changed: {counts}')
    reuse = all(row['eligible'] for row in baselines)
    frozen.update(reuse_E0=reuse, E0=baselines, counts=counts)
    if previous:
        if frozen != previous:
            raise ValueError('E0 eligibility changed during resume')
    else:
        window.td.csv_table(run/'data_key_audit.csv',audit)
        window.td.csv_table(run/'exposure_audit_D.csv',draws)
        window.td.csv_table(run/'baseline_reproduction_E0.csv',baselines)
        atomic_json(manifest,frozen)
    print(f'W200 support {counts}; archived E0 eligible {sum(r["eligible"] for r in baselines)}/12; '
          f'{"reuse" if reuse else "retrain"} E0',flush=True)
    for row in baselines:
        if not row['eligible']:
            print(row['subject'],row['seed'],row['reason'],flush=True)
    return frozen


def task_path(run, phase, subject, seed):
    return run/phase/subject/f'seed_{seed}'


def completed(folder):
    if not (folder/'result.json').exists():
        return None
    result = read_json(folder/'result.json')
    for name, expected in result['files'].items():
        if sha256(folder/name)!=expected:
            raise ValueError(f'Changed completed artifact: {folder/name}')
    return result


def check_split_models(spec, network, scaler, seed, valid):
    x = torch.as_tensor(valid['x'][:32],dtype=torch.float32)
    stats, ordered = [build(name,spec,network,scaler,seed) for name in ('E2','E3')]
    early, recent, summary = stats.inputs(x)
    full, tail, extra = ordered.inputs(x)
    torch.testing.assert_close(summary,extra,rtol=0,atol=0)
    torch.testing.assert_close(recent,tail,rtol=0,atol=0)
    torch.testing.assert_close(early,full.mean(1,keepdim=True).expand_as(full))
    changed = x.clone()
    changed[...,:15] = x[...,:15].flip(-1)
    for original, reversed_input in zip(stats.inputs(x),stats.inputs(changed)):
        torch.testing.assert_close(original,reversed_input,rtol=1e-5,atol=1e-6)


def execute(run, phase, subject, seed, smoke):
    manifest = read_json(run/'manifest.json')
    spec, device = manifest['spec'], manifest['environment']['device']
    setup(device)
    network = manifest['base']['network']
    ctx = context(spec)
    train_parts, valid_parts, scaler = load(ctx,subject)
    train, valid = combine(train_parts), combine(valid_parts)
    with np.load(plan_file(run,subject,seed)) as file:
        plan = {k:file[k] for k in file.files}
    steps = spec['training']['validation_interval'] + 1 if smoke else spec['training']['updates']
    folder = task_path(run,phase,subject,seed)
    folder.mkdir(parents=True,exist_ok=True)
    rows, ridge_count = [], 0
    if phase=='heads':
        if not completed(task_path(run,'D',subject,seed)):
            raise ValueError('Missing D encoder')
        for encoder in ('D1','D2'):
            heads, count = readouts(run,folder/encoder,encoder,spec,network,scaler,subject,seed,
                                    train,valid,plan,device,steps)
            rows.extend(dict(**r,encoder=encoder) for r in heads)
            ridge_count += count
    else:
        if phase=='E':
            check_split_models(spec,network,scaler,seed,valid)
            names = spec['E']['models'][int(manifest['reuse_E0']):]
        elif phase=='D':
            names = spec['D']['models']
        else:
            names = [spec['D']['conditional']]
        for name in names:
            row = train_model(folder/name,name,spec,network,scaler,subject,seed,train,valid,plan,device,steps)
            rows.append(row)
            print(f'{subject}/{seed} {name} completed {steps} updates',flush=True)
        start = next(r['initialization_sha256'] for r in manifest['E0']
                     if r['subject']==subject and r['seed']==seed)
        for row in rows:
            if row['model'] not in ('E2','E3') and row['initialization_sha256'] != start:
                raise ValueError('Unpaired initial state')
            if not smoke and row['model'].startswith('D'):
                expected = 320000 if row['model']=='D0' else 106667
                if row['slow_exposures'] != expected:
                    raise ValueError('Incorrect cumulative Slow exposure')
        if phase=='E' and rows[-1]['initialization_sha256'] != rows[-2]['initialization_sha256']:
            raise ValueError('Split initial states differ')
    for row in rows:
        model_folder = folder/row.get('encoder','')/row['model']
        endpoint = torch.load(model_folder/'endpoint.pt',map_location='cpu',weights_only=True)
        if endpoint['selected_step'] != steps or row['selected_step'] > steps:
            raise ValueError('Invalid endpoint or selection step')
        if smoke:
            import csv
            with (model_folder/'selection_history.csv').open(encoding='utf-8-sig',newline='') as stream:
                history = list(csv.DictReader(stream))
            for rule in (['slow','equal'] if row['model'] in ('D2','H-M') else [row['primary']]):
                selected = torch.load(model_folder/f'{rule}.pt',map_location='cpu',weights_only=True)
                best = min(history,key=lambda r:float(r[f'criterion_{rule}']))
                if len(history)!=2 or selected['selected_step']!=int(best['step']):
                    raise ValueError(f'Incorrect {rule} checkpoint')
    files = {p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*')
             if p.is_file() and p.name not in ('result.json','result.json.tmp')}
    result = dict(rows=[dict(**r,phase=phase,subject=subject,seed=seed) for r in rows],
                  ridge_fits=ridge_count,files=files)
    atomic_json(folder/'result.json',result)
    return result


def phases_for(choice):
    return {'all':['D','heads','E'],'D':['D','heads'],'heads':['heads'],'E':['E'],'D1N':['D1N']}[choice]


def launch(run, manifest, choice, workers, smoke):
    spec = manifest['spec']
    pairs = [('P03',0)] if smoke else list(product(spec['subjects'],spec['seeds']))
    status_file = run/'run_status.json'
    status = read_json(status_file) if status_file.exists() else dict(completed={},failures=[])
    for phase in phases_for(choice):
        status.update(state='running',phase=phase)
        atomic_json(status_file,status)
        try:
            results = {}
            for subject,seed in pairs:
                old = completed(task_path(run,phase,subject,seed))
                if old:
                    results[subject,seed] = old
            pending = [pair for pair in pairs if pair not in results]
            if pending and smoke and phase!='E':
                results['P03',0] = execute(run,phase,'P03',0,True)
            elif pending:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(execute,run,phase,*pair,smoke):pair for pair in pending}
                    for future in as_completed(futures):
                        pair = futures[future]
                        try:
                            results[pair] = future.result()
                        except Exception:
                            status['failures'].append(dict(phase=phase,subject=pair[0],seed=pair[1],
                                                           traceback=traceback.format_exc()))
                            print(status['failures'][-1]['traceback'],file=sys.stderr,flush=True)
                        status['completed'][phase] = len(results)
                        atomic_json(status_file,status)
                        print(f'{phase} {len(results)}/{len(pairs)} pairs complete',flush=True)
            if len(results)!=len(pairs):
                raise RuntimeError(f'{phase} incomplete. Resume after resolving the recorded failure.')
            rows = [row for pair in pairs for row in results[pair]['rows']]
            window.td.csv_table(run/f'{phase}_fits.csv',rows)
            status['completed'][phase] = len(results)
            status.pop('last_error',None)
            status.setdefault('fits',{})[phase] = len(rows)
            if phase=='heads':
                status['ridge_fits'] = sum(item['ridge_fits'] for item in results.values())
            status['state'] = 'completed' if all(status['completed'].get(p)==len(pairs)
                                                for p in phases_for('all')) else 'phase_complete'
            atomic_json(status_file,status)
            print(f'{phase}: {len(rows)} fits, {sum(r["ridge_fits"] for r in results.values())} Ridge',flush=True)
        except BaseException:
            status.update(state='interrupted',last_error=traceback.format_exc())
            atomic_json(status_file,status)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT)
    parser.add_argument('--device',choices=['cuda','cpu'])
    parser.add_argument('--workers',type=int)
    parser.add_argument('--phase',choices=['all','D','heads','E','D1N'],default='all')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    spec = read_json(args.config)
    workers = args.workers if args.workers is not None else spec['workers']
    device = args.device or spec['device']
    if not 1 <= workers <= 12 or (args.check and args.resume):
        parser.error('Choose 1-12 workers. --check uses a temporary run only.')
    if not args.check and not args.resume and args.phase in ('heads','D1N'):
        parser.error('Use --resume with the original D run for this phase.')
    setup(device)
    ctx = context(spec)
    if args.check:
        with TemporaryDirectory(prefix='mapping_stage2_') as temp:
            run = Path(temp)
            manifest = prepare(run,ctx,spec,device)
            with exclusive(run):
                launch(run,manifest,'all',1,True)
                launch(run,manifest,'D1N',1,True)
                if not all(completed(task_path(run,phase,'P03',0)) for phase in ('D','heads','E','D1N')):
                    raise RuntimeError('Missing smoke test output')
                launch(run,manifest,'all',1,True)
            print('Stage 2 temporary smoke and resume checks passed.',flush=True)
        return
    if args.resume:
        run = args.resume.resolve()
        if not (run/'manifest.json').is_file():
            parser.error('Expected a stage 2 run with manifest.json')
    else:
        run = new_run(configured_path(spec['output_root']),spec['method_version'])
    print(f'Run directory: {run}',flush=True)
    with exclusive(run):
        manifest = prepare(run,ctx,spec,device)
        if args.phase in ('heads','D1N') and not all(completed(task_path(run,'D',subject,seed))
                for subject,seed in product(spec['subjects'],spec['seeds'])):
            parser.error('Finish D before this phase.')
        launch(run,manifest,args.phase,workers,False)


if __name__=='__main__':
    main()
