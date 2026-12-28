"""Same 15,000-update budget for matched single and mixed speed decoding."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch
from src.gtca_shared_training import ROOT, u, b, scaler, pool, context, schedule, array_hash
from src.ultra_speed_decoding.l11_budget import fit, extended_schedule

CONFIG = ROOT/'configs/gtca_15k_comparison.json'
SPEC = u.read_json(CONFIG)
MODELS = list(SPEC['models'])


def inputs(name,old,cfg,s,parts):
    data = pool(name,old,cfg,s,parts)
    if name=='ultra':
        path = Path(old['dataset_manifest'])
        ds = u.read_json(path)
        for part in parts:
            for v,trial in data[part].items():
                features = u.load_features(path,ds,s,v,'validation' if part=='val' else part)
                for field in ('y','time'):
                    np.testing.assert_array_equal(features[field],trial[field])
                trial['features'] = features['x']
    return data


def model(key):
    # Both studies have the same two-muscle architecture, channel order and six MLP inputs.
    net = b.model(key,('BIC','TRIlong'))
    if sum(p.numel() for p in net.parameters())!=SPEC['models'][key]:
        raise ValueError(key)
    return net


def protocol(name):
    ref,old,cfg,speeds = context(name)
    source = ROOT/SPEC['mixed_runs'][name]
    archive = u.read_json(source/'manifest.json')
    if archive['config']!=dict(cfg,target_scale_rad_s=1.):
        raise ValueError('Changed L11 protocol')
    cfg = dict(cfg,updates=SPEC['updates'],target_scale_rad_s=1.,mlp_lr=.001)
    if name=='ultra':
        mlp = u.read_json(b.CONTROL/'mlp.json')['training']
        if mlp['learning_rate']!=cfg['mlp_lr'] or mlp['batch_size']!=cfg['batch_size']:
            raise ValueError('Changed MLP configuration')
    return ref,old,cfg,speeds


def location(run,name,s,m,c,k):
    if m=='gtca' and c=='mixed':
        return ROOT/SPEC['mixed_runs'][name]/'fits'/s/f'L11_{k}.pt'
    return run/name/'fits'/s/f'{m}_{c}_{k}.pt'


def sampling(data,speeds,cfg,k):
    lengths = [len(data['train'][v]['y']) for v in speeds]
    prefix = schedule(lengths,5000,cfg['batch_size'],k)
    draws = extended_schedule(lengths,cfg['updates'],cfg['batch_size'],k,prefix)
    np.testing.assert_array_equal(draws[:5000],prefix)
    return prefix,array_hash(draws)


def train(run,check=False):
    torch.set_num_threads(1)
    datasets = {name:protocol(name) for name in SPEC['mixed_runs']}
    files = [CONFIG,Path(__file__),ROOT/'scripts/gtca_15k.py',ROOT/'src/gtca_shared_training.py',
             ROOT/'src/ultra_speed_decoding/l11_budget.py',ROOT/'src/ultra_speed_decoding/raw_ablation.py',
             b.CONTROL/'mlp.json']
    for name,(ref,old,cfg,speeds) in datasets.items():
        src = ROOT/SPEC['mixed_runs'][name]
        files.extend([ref/'manifest.json',src/'manifest.json',src/'evaluation.json'])
    record = dict(spec=SPEC,configs={k:v[2] for k,v in datasets.items()},device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    manifest = run/'manifest.json'
    if not check:
        if manifest.exists():
            if record!=u.read_json(manifest) or (run/'summary.csv').exists():
                raise ValueError('Changed or completed study')
        else:
            run.mkdir(parents=True)
            u.write_json(manifest,record)
    total = sum(len(cfg['subjects'])*len(cfg['seeds'])*(4*len(speeds)+3) for _,_,cfg,speeds in datasets.values())
    started,n,fresh = perf_counter(),0,0
    for name,(_,old,cfg,speeds) in datasets.items():
        torch.use_deterministic_algorithms(name=='ultra')
        src = ROOT/SPEC['mixed_runs'][name]
        verified = u.read_json(src/'evaluation.json')['hashes']
        for s in (cfg['subjects'][:1] if check else cfg['subjects']):
            data = inputs(name,old,cfg,s,['train','val'])
            for c in [*speeds,'mixed']:
                group = speeds if c=='mixed' else (c,)
                plans = {k:sampling(data,group,cfg,k) for k in cfg['seeds']}
                for m in MODELS:
                    mean,scale = scaler(data['train'],group,'features' if m=='mlp' else 'x')
                    for k in ([0] if check else cfg['seeds']):
                        path = location(run,name,s,m,c,k)
                        prefix,digest = plans[k]
                        if m=='gtca' and c=='mixed':
                            if (u.sha256(path)!=verified[path.relative_to(src).as_posix()] or
                                    torch.load(path,map_location='cpu',weights_only=True)['schedule_sha256']!=digest):
                                raise ValueError(path)
                            continue
                        n+=1
                        if not check and path.exists():
                            continue
                        steps = 100 if check else cfg['updates']
                        if check:
                            prefix = schedule([len(data['train'][v]['y']) for v in group],steps,cfg['batch_size'],k)
                        plan = (prefix,array_hash(prefix),mean,scale)
                        result = fit(data,plan,None,dict(cfg,model=m),k,'MSE',[steps],speeds=group,
                                     mse_model=lambda:model(m))
                        if check:
                            print(name,s,c,m,min(row[2] for row in result['history']),flush=True)
                            continue
                        if result['schedule_sha256']!=digest:
                            raise ValueError('Mismatched batch draws')
                        result.update(subject=s,model=m,condition=c,mean=torch.from_numpy(mean),scale=torch.from_numpy(scale))
                        path.parent.mkdir(exist_ok=True,parents=True)
                        with TemporaryDirectory(dir=path.parent) as t:
                            temp = Path(t)/path.name
                            torch.save(result,temp)
                            temp.rename(path)
                        fresh+=1
                if fresh:
                    print(name,s,c,n,total,round(perf_counter()-started),'s',flush=True)
