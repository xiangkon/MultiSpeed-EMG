"""Matched single-speed direct RMSE controls for the selected Pyramid-GTCA model."""
import os
import sys
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_l11_study import ROOT,DATASETS,u,context,pool,Variant
from src.gtca_shared_training import array_hash,schedule
from src.k2muse_speed_decoding.training import fit
import torch

MIXED = ROOT/'outputs/gtca_l11_models/gtca_l11_direct_v1_20261225'
SINGLE = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/direct_rad_s/direct_v1_20261225_1429'


def factory(name,channels):
    return Variant('pyramid',target_scale=1.)


def train(run):
    torch.set_num_threads(1)
    parent = u.read_json(MIXED/'manifest.json')
    files = [Path(__file__),MIXED/'manifest.json',MIXED/'selection.json',MIXED/'evaluation.json',
             ROOT/'src/k2muse_speed_decoding/training.py',MIXED/'metrics.csv',SINGLE/'manifest.json']
    for f,h in parent['sha256'].items():
        if f.startswith('src/') and u.sha256(ROOT/f)!=h:
            raise ValueError(f)
    assert u.read_json(MIXED/'selection.json')['selected']=='pyramid'
    assert u.read_json(MIXED/'evaluation.json')['outputs']['metrics.csv']==u.sha256(MIXED/'metrics.csv')
    record = dict(version='pyramid_singles_v1',model='pyramid',loss='MSE',mixed=MIXED.relative_to(ROOT).as_posix(),
                  configs=parent['configs'],torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                  hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    manifest = run/'manifest.json'
    if manifest.exists():
        if u.read_json(manifest)!=record or (run/'summary.csv').exists():
            raise ValueError('Changed or completed study')
    else:
        run.mkdir(parents=True)
        u.write_json(manifest,record)
    start,n = perf_counter(),0
    for name in DATASETS:
        torch.use_deterministic_algorithms(name=='ultra')
        ref,old,cfg,speeds = context(name)
        cfg = dict(cfg,target_scale_rad_s=1.)
        if cfg!=parent['configs'][name]:
            raise ValueError(name)
        for s in cfg['subjects']:
            data = pool(name,old,cfg,s,['train','val'])
            for v in speeds:
                for k in cfg['seeds']:
                    n+=1
                    path = run/name/'fits'/s/f'{v}_{k}.pt'
                    if path.exists():
                        continue
                    saved = fit(data['train'],data['val'],'pyramid',v,k,cfg,speed_order=speeds,factory=factory)
                    saved['subject'] = s
                    if name=='ultra':
                        prior = u.read_json(SINGLE/f'gtca/fits/{s}/{v}/seed_{k}/result.json')
                        digest = array_hash(schedule([len(data['train'][v]['y'])],cfg['updates'],cfg['batch_size'],k))
                    else:
                        prior = torch.load(ref/f'fits/{s}/gtca_{v}_{k}.pt',weights_only=True,map_location='cpu')
                        digest = saved['schedule_sha256']
                    if digest!=prior['schedule_sha256'] or saved['state_dict']['target_scale'].item()!=1:
                        raise ValueError(path)
                    path.parent.mkdir(exist_ok=True,parents=True)
                    with TemporaryDirectory(dir=path.parent) as t:
                        tmp = Path(t)/path.name
                        torch.save(saved,tmp)
                        tmp.rename(path)
            print(name,s,n,'/400',round(perf_counter()-start),'seconds',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['train','evaluate'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Expected a run name')
    run = ROOT/'outputs/gtca_l11_models'/args.run_id
    if args.phase=='train':
        train(run)
    else:
        from src.pyramid_evaluation import evaluate
        evaluate(run,factory)
