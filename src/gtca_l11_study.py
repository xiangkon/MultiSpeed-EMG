"""Pair direct rad/s L11 variants against the same batches and new reference errors."""
from functools import partial
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import torch
from src.gtca_shared_training import context, ROOT, u, pool, paired_inputs, fit
from src.gtca_l11_models import Variant

CONFIG = ROOT/'configs/gtca_l11_models.json'
DESIGN = u.read_json(CONFIG)
from src.ultra_speed_decoding.gtca_net import GTCANet
KINDS = [DESIGN['control'],*DESIGN['variants']]
FIXED = DESIGN['scale_control']
TRAINED = [*KINDS,FIXED]
PRIOR = ROOT/DESIGN['scale_archive']
DATASETS = ('bham','ultra')


def factory(kind):
    return GTCANet if kind in ('gtca',FIXED) else partial(Variant,kind)


def train(run,check=False):
    torch.set_num_threads(1)
    counts = {kind:sum(p.numel() for p in factory(kind)(target_scale=1.).parameters()) for kind in TRAINED}
    print(counts,flush=True)
    files = [CONFIG,Path(__file__),ROOT/'scripts/gtca_l11_models.py']
    files.extend(ROOT/'src'/f'{m}.py' for m in ('gtca_shared_training','gtca_crossfit','gtca_l11_models',
                 'ultra_speed_decoding/temporal_components','ultra_speed_decoding/raw_sat','ultra_speed_decoding/gtca_net'))
    datasets = {}
    for name in DATASETS:
        base = run/name
        ref,old,cfg,speeds = context(name)
        cfg = dict(cfg,target_scale_rad_s=1.)
        datasets[name] = ref,old,cfg,speeds
        if check:
            continue
        meta = base/'reference/calibration.json'
        archived = u.read_json(meta)
        if (archived['config']!=cfg or u.sha256(ref/'manifest.json')!=archived['reference_sha256']
                or archived['method']!='direct_rad_s_crossfit_v1'
                or archived['source_sha256']!=u.sha256(ROOT/'src/gtca_crossfit.py')
                or archived['trainer_sha256']!=u.sha256(ROOT/'src/k2muse_speed_decoding/training.py')):
            raise ValueError(name)
        files.extend([meta,ref/'manifest.json'])
        prev = PRIOR/name
        source = u.read_json(prev/'manifest.json')
        files.extend([prev/'manifest.json',prev/'evaluation.json'])
        if dict(source['config'],target_scale_rad_s=1.)!=cfg:
            raise ValueError('Inconsistent historical training parameters')
        for s in cfg['subjects']:
            fixed = prev/'reference'/f'{s}.json'
            if u.sha256(fixed)!=source['sha256'][fixed.relative_to(ROOT).as_posix()]:
                raise ValueError(fixed)
            files.append(fixed)
            path = base/'reference'/f'{s}.json'
            refs = u.read_json(path)
            if set(refs)!=set(speeds) or not all(0<r['rmse']<float('inf') for r in refs.values()):
                raise ValueError(path)
            files.append(path)
    record = dict(spec=DESIGN,parameters=counts,configs={n:v[2] for n,v in datasets.items()},
                  torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                  sha256={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    if not check:
        path = run/'manifest.json'
        if path.exists():
            if u.read_json(path)!=record or (run/'selection.json').exists():
                raise ValueError('Changed protocol or frozen selection')
        else:
            run.mkdir(parents=True,exist_ok=True)
            u.write_json(path,record)
    total = sum(len(cfg['subjects'])*len(cfg['seeds'])*len(TRAINED) for _,_,cfg,_ in datasets.values())
    start,n,fresh = perf_counter(),0,0
    for name,(ref,old,cfg,speeds) in datasets.items():
        torch.use_deterministic_algorithms(name=='ultra')
        for s in (cfg['subjects'][:1] if check else cfg['subjects']):
            data = pool(name,old,cfg,s,['train','val'])
            refs = {v:dict(rmse=1.) for v in speeds} if check else u.read_json(run/name/'reference'/f'{s}.json')
            seeds = [0] if check else cfg['seeds']
            plans = {k:paired_inputs(name,ref,s,k,data['train'],speeds,cfg) for k in seeds}
            for kind in TRAINED:
                calibration = u.read_json(PRIOR/name/'reference'/f'{s}.json') if kind==FIXED else refs
                for k in seeds:
                    n+=1
                    dest = run/name/'fits'/s/f'{kind}_{k}.pt'
                    if not check and dest.exists():
                        continue
                    budget = dict(cfg,updates=100) if check else cfg
                    saved = fit(name,s,'L11',k,data,budget,speeds,plans[k],calibration,factory=factory(kind),direct=True)
                    if saved['output_factor']!=1 or saved['state_dict']['target_scale'].item()!=1:
                        raise ValueError('Unexpected scaling')
                    saved['kind'] = kind
                    if check:
                        print(name,kind,saved['validation_mse'],flush=True)
                        continue
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with TemporaryDirectory(dir=dest.parent) as tmp:
                        path = Path(tmp)/dest.name
                        torch.save(saved,path)
                        path.rename(dest)
                    fresh+=1
                if fresh:
                    eta = (perf_counter()-start)/fresh*(total-n)/60
                    print(name,s,kind,n,total,f'ETA {eta:.1f} min',flush=True)
