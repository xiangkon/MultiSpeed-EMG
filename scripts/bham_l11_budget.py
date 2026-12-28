"""BHaM GTCA + L11 cumulative 5k, 10k and 15k direct rad/s fits."""
import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ultra_speed_decoding.l11_budget import SOURCE, ROOT, u, fit, pool, context, paired_inputs
import torch


def train(run):
    torch.set_num_threads(1)
    ref,old,cfg,speeds = context('bham')
    cfg = dict(cfg,target_scale_rad_s=1.)
    parent = u.read_json(SOURCE/'manifest.json')
    singles = ROOT/'outputs/BHaM_2026/speed_decoding/bham_direct_singles_v1_20261226'
    if parent['configs']['bham']!=cfg or u.read_json(singles/'manifest.json')['config']!=cfg:
        raise ValueError('Unpaired training conditions')
    files = [Path(__file__),ROOT/'src/ultra_speed_decoding/l11_budget.py',ROOT/'src/gtca_shared_training.py',
             SOURCE/'manifest.json',SOURCE/'selection.json',ref/'manifest.json',singles/'manifest.json',
             singles/'metrics.csv',singles/'evaluation.json']
    for s in cfg['subjects']:
        path = SOURCE/'bham/reference'/f'{s}.json'
        if u.sha256(path)!=parent['sha256'][path.relative_to(ROOT).as_posix()]:
            raise ValueError(path)
        files.append(path)
    limits = [5000,10000,15000]
    record = dict(version='bham_l11_budget_v1',config=cfg,loss='L11',condition='mixed',limits=limits,
                  single_run=singles.relative_to(ROOT).as_posix(),reference=SOURCE.relative_to(ROOT).as_posix(),
                  schedule='preserve paired 5000 steps, extend with first child stream of each seed',
                  selection='first minimum of equal-speed validation MSE in each prefix',
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    manifest = run/'manifest.json'
    if manifest.exists():
        if u.read_json(manifest)!=record or (run/'summary.csv').exists():
            raise ValueError('Changed or completed experiment')
    else:
        run.mkdir(parents=True)
        u.write_json(manifest,record)
    started = perf_counter()
    for i,s in enumerate(cfg['subjects'],1):
        data = pool('bham',old,cfg,s,['train','val'])
        refs = u.read_json(SOURCE/'bham/reference'/f'{s}.json')
        for k in cfg['seeds']:
            path = run/'fits'/s/f'L11_{k}.pt'
            if path.exists():
                continue
            plan = paired_inputs('bham',ref,s,k,data['train'],speeds,cfg)
            saved = fit(data,plan,refs,cfg,k,'L11',limits,speeds=speeds)
            saved['subject'] = s
            path.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                out = Path(tmp)/path.name
                torch.save(saved,out)
                out.rename(path)
        print(s,i*5,'/110',round(perf_counter()-started),'seconds',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['train','evaluate'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Use a run name')
    run = ROOT/'outputs/BHaM_2026/speed_decoding'/args.run_id
    if args.phase=='train':
        train(run)
    else:
        from src.bham_speed_decoding.l11_budget_evaluation import evaluate
        evaluate(run)
