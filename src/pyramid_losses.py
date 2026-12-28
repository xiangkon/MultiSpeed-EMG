"""Train on the archived Pyramid batches, varying only the mixed objective."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from src.gtca_default import DEFAULT_LOSS, combine_relative_rmse
from src.gtca_l11_study import ROOT, DATASETS, u, context, pool, paired_inputs, fit, factory

CONFIG = ROOT/'configs/pyramid_losses.json'
SPEC = u.read_json(CONFIG)
ARCHIVE = ROOT/SPEC['archive']
BASE = ROOT/SPEC['baseline']


def loss(code, mse, b, err):
    if code == 'MSE':
        return err.square().mean()
    if code == 'L16':
        return (mse/b).mean()
    r = mse.clamp_min(torch.finfo(mse.dtype).tiny).sqrt()/b
    if code == DEFAULT_LOSS:
        return combine_relative_rmse(r)
    if code == 'L14':
        return r.square().mean().sqrt()
    if code == 'L15':
        return (r*b.sqrt()).amax()
    if code == 'L17':
        return (r*(1+b/b.mean())/2).amax()
    raise ValueError(code)


def train(run):
    torch.set_num_threads(1)
    files = [CONFIG, Path(__file__), ROOT/'src/gtca_default.py', ROOT/'configs/gtca_default.json',
             ROOT/'scripts/pyramid_losses.py', ARCHIVE/'manifest.json',
             BASE/'evaluation.json', BASE/'metrics.csv', BASE/'manifest.json']
    files.extend(ROOT/'src'/f'{m}.py' for m in ('gtca_shared_training','gtca_l11_study',
                 'gtca_crossfit','gtca_l11_models','ultra_speed_decoding/gtca_net',
                 'ultra_speed_decoding/temporal_components','ultra_speed_decoding/raw_sat'))
    configs = u.read_json(ARCHIVE/'manifest.json')['configs']
    if configs != u.read_json(BASE/'manifest.json')['configs'] or u.sha256(BASE/'metrics.csv') != u.read_json(BASE/'evaluation.json')['metrics']:
        raise ValueError('Unmatched single training')
    for name in DATASETS:
        files.extend(ARCHIVE/name/'reference'/f'{s}.json' for s in configs[name]['subjects'])
    record = dict(spec=SPEC,configs=configs,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                  hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    run.mkdir(parents=True,exist_ok=True)
    dest = run/'manifest.json'
    if dest.exists():
        if record != u.read_json(dest) or (run/'evaluation.json').exists():
            raise ValueError('Protocol changed or evaluated')
    else:
        u.write_json(dest,record)
    total = sum(len(c['subjects'])*len(c['seeds']) for c in configs.values())*len(SPEC['codes'])
    start,n,fresh = perf_counter(),0,0
    for name in DATASETS:
        torch.use_deterministic_algorithms(name=='ultra')
        ref,old,cfg,speeds = context(name)
        cfg = dict(cfg,target_scale_rad_s=SPEC['target_scale_rad_s'])
        assert cfg == configs[name] and cfg['updates']==SPEC['updates']
        for s in cfg['subjects']:
            data = pool(name,old,cfg,s,['train','val'])
            refs = u.read_json(ARCHIVE/name/'reference'/f'{s}.json')
            plans = {k:paired_inputs(name,ref,s,k,data['train'],speeds,cfg) for k in cfg['seeds']}
            folder = run/name/'fits'/s
            folder.mkdir(parents=True,exist_ok=True)
            for code in SPEC['codes']:
                for k in cfg['seeds']:
                    n += 1
                    target = folder/f'{code}_{k}.pt'
                    if target.exists():
                        continue
                    saved = fit(name,s,code,k,data,cfg,speeds,plans[k],refs,
                                factory=factory(SPEC['model']),direct=True,mixed_loss=loss)
                    saved['kind'] = SPEC['model']
                    with TemporaryDirectory(dir=folder) as tmp:
                        path = Path(tmp)/target.name
                        torch.save(saved,path)
                        path.rename(target)
                    fresh += 1
                if fresh:
                    print(name,s,code,n,total,f'ETA {(perf_counter()-start)/fresh*(total-n)/60:.1f} min',flush=True)
