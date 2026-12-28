"""Default mixed-speed GTCA training on the archived schedules of either dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
from src.gtca_default import DEFAULTS, DEFAULT_LOSS, CONFIG
from src.ultra_speed_decoding.l11_budget import SOURCE, ROOT, u, fit, pool, context, paired_inputs
import torch


def run_path(name, run_id):
    if name not in ('ultra','bham') or not run_id or Path(run_id).name!=run_id or run_id in ('.','..'):
        raise ValueError('Use a dataset and a standalone run name')
    return ROOT/DEFAULTS['output_root']/name/run_id


def train(run, name, check=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(name=='ultra')
    ref,old,cfg,speeds = context(name)
    cfg = dict(cfg,target_scale_rad_s=DEFAULTS['target_scale_rad_s'])
    parent = u.read_json(SOURCE/'manifest.json')
    if (SOURCE!=ROOT/DEFAULTS['reference'] or parent['configs'][name]!=cfg
            or any(cfg[k]!=DEFAULTS[k] for k in ('updates','validation_interval','batch_size',
                    'waveform_lr','waveform_gradient_clip','seeds'))):
        raise ValueError('Unpaired training conditions')
    files = [CONFIG, Path(__file__),ROOT/'src/gtca_default.py', ROOT/'src/ultra_speed_decoding/l11_budget.py',
             ROOT/'src/gtca_shared_training.py',ROOT/'src/gtca_crossfit.py',SOURCE/'manifest.json',
             ref/'manifest.json',ref/'metrics.csv' if name=='bham' else Path(old['dataset_manifest'])]
    for s in cfg['subjects']:
        path = SOURCE/name/'reference'/f'{s}.json'
        if u.sha256(path)!=parent['sha256'][path.relative_to(ROOT).as_posix()]:
            raise ValueError(path)
        files.append(path)
    record = dict(version=DEFAULTS['version'],dataset=name,config=cfg,loss=DEFAULT_LOSS,condition='mixed',
                  selection='first minimum equal-speed validation MSE',
                  correction='Holm over overall and speed comparisons separately within dataset',
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    manifest = run/'manifest.json'
    if check:
        print(name, DEFAULT_LOSS, cfg['updates'], 'steps', len(cfg['subjects']), 'subjects')
    elif manifest.exists():
        if u.read_json(manifest)!=record or (run/'summary.csv').exists():
            raise ValueError('Changed or completed experiment')
    else:
        run.mkdir(parents=True)
        u.write_json(manifest,record)
    for i,s in enumerate(cfg['subjects'][:1] if check else cfg['subjects'],1):
        data = pool(name,old,cfg,s,['train','val'])
        refs = u.read_json(SOURCE/name/'reference'/f'{s}.json')
        if any(not math.isfinite(refs[v]['rmse']) or refs[v]['rmse']<=0 for v in speeds):
            raise ValueError('Invalid training reference')
        for k in cfg['seeds'][:1] if check else cfg['seeds']:
            path = run/'fits'/s/f'{DEFAULT_LOSS}_{k}.pt'
            if not check and path.exists():
                continue
            plan = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)
            saved = fit(data,plan,refs,cfg,k,DEFAULT_LOSS,[cfg['updates']],speeds=speeds)
            if check:
                best = min(saved['history'], key=lambda row: row[2])
                if saved['loss']!=DEFAULT_LOSS or int(best[0]) not in saved['states']:
                    raise ValueError('Unexpected loss or selected step')
                print(s, k, 'best step', best[0], 'validation MSE', best[2])
                return
            saved['subject'] = s
            path.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                out = Path(tmp)/path.name
                torch.save(saved,out)
                out.rename(path)
        print(s,i*len(cfg['seeds']),'/',len(cfg['subjects'])*len(cfg['seeds']),flush=True)


def run_default(name, run_id, check=False, phase='all'):
    run = run_path(name,run_id)
    if check or phase in ('train','all'):
        train(run,name,check)
    if not check and phase in ('evaluate','all'):
        from src.gtca_default_evaluation import evaluate
        evaluate(run)
