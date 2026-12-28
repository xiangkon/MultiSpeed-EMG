"""Validate paired checkpoints and compare mixed RMSE to same-speed Pyramid fits."""
import csv
from pathlib import Path
import numpy as np
import torch
from src.pyramid_losses import (ROOT, BASE, SPEC, DATASETS, u, context, factory,
                                pool, paired_inputs)
from src.pyramid_evaluation import summarize
from src.gtca_shared_evaluation import predict, scores, write_csv


def audit(saved, s, k, code, plan):
    digest, mean, scale = plan
    hist = np.asarray(saved['history'])
    best = hist[hist[:,2].argmin()]
    state = saved['state_dict']
    if (tuple(saved[f] for f in ('subject','kind','seed','loss')) != (s,SPEC['model'],k,code)
            or saved['steps'] != SPEC['updates'] or saved['schedule_sha256'] != digest
            or saved['output_factor'] != 1. or state['target_scale'].item() != 1.
            or not np.isfinite(hist).all() or not np.array_equal(hist[:,0],np.arange(50,5001,50))
            or best[0] != saved['selected_step'] or best[2] != saved['validation_mse']):
        raise ValueError((s,k,code))
    np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
    np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
    np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
    return best[3:]


def evaluate(run):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    if (run/'evaluation.json').exists():
        raise ValueError('Already evaluated')
    for f,h in record['hashes'].items():
        if u.sha256(ROOT/f) != h:
            raise ValueError(f)
    with (BASE/'metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        base = {(r['dataset'],r['subject'],int(r['seed']),r['speed']):r for r in csv.DictReader(stream)}
    if len(base) != 400:
        raise ValueError('Incomplete baseline')
    rows, summary, hashes = [], [], {}
    net = factory(SPEC['model'])(target_scale=1.).cuda().eval()
    for name in DATASETS:
        torch.use_deterministic_algorithms(name=='ultra')
        ref,old,cfg,speeds = context(name)
        cfg = dict(cfg,target_scale_rad_s=1.)
        assert cfg == record['configs'][name]
        for split in ('val','test'):
            for s in cfg['subjects']:
                data = pool(name,old,cfg,s,['train','val'] if split=='val' else ['test'])
                for k in cfg['seeds']:
                    if split=='val':
                        plan = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)[1:]
                    else:
                        for v in speeds:
                            r = base[name,s,k,v]
                            assert len(data[split][v]['y']) == int(r['windows'])
                            rows.append(dict(dataset=name,subject=s,seed=k,speed=v,loss='L11',
                                             windows=int(r['windows']),single=float(r['single']),mixed=float(r['mixed'])))
                    for code in SPEC['codes']:
                        key = f'{name}/fits/{s}/{code}_{k}.pt'
                        saved = torch.load(run/key,map_location='cpu',weights_only=True)
                        if split=='val':
                            hashes[key] = u.sha256(run/key)
                            expected = audit(saved,s,k,code,plan)
                        elif hashes[key] != u.sha256(run/key):
                            raise ValueError(key)
                        pred = predict(net,saved['state_dict'],data[split],speeds,1.,name)
                        for j,v in enumerate(speeds):
                            stats = scores(data[split][v]['y'],pred[v])
                            if split=='val':
                                np.testing.assert_allclose(stats['rmse']**2,expected[j],rtol=1e-5,atol=1e-7)
                            else:
                                rows.append(dict(dataset=name,subject=s,seed=k,speed=v,loss=code,
                                                 windows=stats['windows'],single=float(base[name,s,k,v]['single']),
                                                 mixed=stats['rmse']))
        for code in ['L11',*SPEC['codes']]:
            subset = [r for r in rows if r['dataset']==name and r['loss']==code]
            result = summarize(subset,cfg,speeds,name)
            pct = [r['pct'] for r in result[:-1]]
            print(name,code,*[round(float(x),4) for x in pct],round(float(np.ptp(pct)),4),
                  round(float(result[-1]['mixed']),6),flush=True)
            for r in result:
                summary.append(dict(loss=code,**r))
    assert len(hashes)==1020 and len(rows)==2800 and len(summary)==49
    write_csv(run/'metrics.csv',rows)
    write_csv(run/'summary.csv',summary)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,evaluator=u.sha256(Path(__file__)),
                 metrics=u.sha256(run/'metrics.csv'),summary=u.sha256(run/'summary.csv')))
