"""Direct rad/s single-speed controls for the default BHaM GTCA study."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.gtca_crossfit import ROOT,b,u,context
from src.k2muse_speed_decoding.training import fit,predict,scores
from src.bham_speed_decoding.loss_evaluation import write_csv


def main(run):
    torch.set_num_threads(1)
    ref,old,cfg,speeds = context('bham')
    cfg = dict(cfg,target_scale_rad_s=1.)
    files = [ref/'manifest.json',Path(__file__),ROOT/'src/k2muse_speed_decoding/training.py']
    manifest = dict(config=cfg,version='bham_direct_singles_v1',loss='MSE',unit='rad/s',
                    hashes={p.relative_to(ROOT).as_posix():u.sha256(p) for p in files})
    meta = run/'manifest.json'
    if meta.exists():
        if u.read_json(meta)!=manifest or (run/'metrics.csv').exists():
            raise ValueError('Changed or finished study')
    else:
        run.mkdir(parents=True)
        u.write_json(meta,manifest)
    rows,hashes,largest = [],{},0.
    for part in ['train','test']:
        for i,s in enumerate(cfg['subjects'],1):
            data,_ = b.load(s,cfg,('train','val') if part=='train' else ('test',))
            for v in speeds:
                for k in cfg['seeds']:
                    key = (s,'gtca',v,k)
                    path = b.checkpoint(run,key)
                    name = path.relative_to(run).as_posix()
                    if part=='train':
                        if not path.exists():
                            saved = fit(data['train'],data['val'],'gtca',v,k,cfg,speed_order=speeds,factory=b.model)
                            saved['subject'] = s
                            path.parent.mkdir(exist_ok=True,parents=True)
                            with TemporaryDirectory(dir=path.parent) as tmp:
                                tmpfile = Path(tmp)/path.name
                                torch.save(saved,tmpfile)
                                tmpfile.rename(path)
                        hashes[name] = u.sha256(path)
                    elif hashes[name]!=u.sha256(path):
                        raise ValueError(path)
                    saved = torch.load(path,map_location='cpu',weights_only=True)
                    split = 'val' if part=='train' else 'test'
                    pred = predict(saved,data[split],speed_order=(v,),factory=b.model)[v]
                    stats = scores(data[split][v]['y'],pred)
                    if part=='train':
                        prior = torch.load(b.checkpoint(ref,key),map_location='cpu',weights_only=True)
                        best = min(saved['history'],key=lambda r:r[2])
                        if (saved['target_scale_rad_s']!=1 or saved['state_dict']['target_scale'].item()!=1
                            or saved['schedule_sha256']!=prior['schedule_sha256'] or saved['steps']!=5000
                            or saved['selected_step']!=best[0] or saved['validation_mse']!=best[2]
                            or any(not torch.equal(saved[f],prior[f]) for f in ('mean','scale'))):
                            raise ValueError(key)
                        np.testing.assert_allclose(best[2],stats['rmse']**2,rtol=1e-5,atol=1e-7)
                        largest = max(largest,abs(best[2]-stats['rmse']**2))
                    else:
                        rows.append(dict(subject=s,seed=k,speed=v,**stats))
            if part=='train':
                print(s,i*10,'/220',flush=True)
    write_csv(run/'metrics.csv',rows)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,max_validation_discrepancy=largest,
                                           metrics=u.sha256(run/'metrics.csv')))
    print(len(rows),largest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    a = parser.parse_args()
    if Path(a.run_id).name!=a.run_id or a.run_id in ('','.','..'):
        parser.error('Use a run name')
    main(b.OUT/a.run_id)
