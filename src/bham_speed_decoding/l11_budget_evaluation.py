"""Replay cumulative BHaM checkpoints and compare to frozen direct MSE singles."""
import csv
from pathlib import Path
import numpy as np
import torch
from src.ultra_speed_decoding.l11_budget import (u,b,ROOT,context,pool,paired_inputs,
                                                extended_schedule,array_hash)
from src.gtca_shared_evaluation import predict,scores,write_csv
from .analysis import signed_rank,holm


def evaluate(run):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    for p,h in record['hashes'].items():
        if u.sha256(ROOT/p)!=h:
            raise ValueError(p)
    cfg,limits = record['config'],record['limits']
    parent = ROOT/record['reference']
    previous = u.read_json(parent/'selection.json')['checkpoints']
    ref,old,_,speeds = context('bham')
    single = ROOT/record['single_run']
    if u.sha256(single/'metrics.csv')!=u.read_json(single/'evaluation.json')['metrics']:
        raise ValueError('Changed singles')
    with (single/'metrics.csv').open(encoding='utf-8-sig',newline='') as stream:
        singles = {(r['subject'],int(r['seed']),r['speed']):r for r in csv.DictReader(stream)}
    assert len(singles)==220
    net = b.GTCANet(target_scale=1.).cuda().eval()
    hashes,rows,diag = {},[],[]
    largest,same = 0.,0
    for split in ('val','test'):
        for s in cfg['subjects']:
            data = pool('bham',old,cfg,s,['train','val'] if split=='val' else ['test'])
            for k in cfg['seeds']:
                key = f'fits/{s}/L11_{k}.pt'
                path = run/key
                saved = torch.load(path,weights_only=True,map_location='cpu')
                hist = np.array(saved['history'])
                if split=='val':
                    hashes[key] = u.sha256(path)
                    prefix,digest,mean,scale = paired_inputs('bham',ref,s,k,data['train'],speeds,cfg)
                    sizes = [len(data['train'][v]['y']) for v in speeds]
                    draws = extended_schedule(sizes,max(limits),cfg['batch_size'],k,prefix)
                    prior_key = f'bham/fits/{s}/gtca_{k}.pt'
                    assert u.sha256(parent/prior_key)==previous[prior_key]
                    prior = torch.load(parent/prior_key,weights_only=True,map_location='cpu')
                    if (saved['subject']!=s or saved['seed']!=k or saved['loss']!='L11'
                        or digest!=saved['prefix_sha256'] or digest!=prior['schedule_sha256']
                        or saved['schedule_sha256']!=array_hash(draws) or not np.isfinite(hist).all()
                        or not np.array_equal(hist[:,0],np.arange(50,15001,50))):
                        raise ValueError(key)
                    np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
                    same+=int(prior['selected_step']==hist[:100,2].argmin()*50+50)
                    arr = np.array(saved['diagnostics']).reshape(3,100,3,2).sum(1)
                    np.testing.assert_allclose(arr[:,0].sum(1),5000)
                    diag.append(arr)
                elif u.sha256(path)!=hashes[key]:
                    raise ValueError(path)
                for limit in limits:
                    best = hist[hist[:limit//50,2].argmin()]
                    step = int(best[0])
                    state = saved['states'][step]
                    if split=='val':
                        assert state['target_scale'].item()==1
                        np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
                        np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
                    pred = predict(net,state,data[split],speeds,1.,'bham')
                    for j,v in enumerate(speeds):
                        stats = scores(data[split][v]['y'],pred[v])
                        if split=='val':
                            mse = stats['rmse']**2
                            np.testing.assert_allclose(mse,best[3+j],rtol=1e-5,atol=1e-7)
                            largest = max(largest,abs(mse-best[3+j]))
                        else:
                            a = singles[s,k,v]
                            assert stats['windows']==int(a['windows'])
                            np.testing.assert_allclose(stats['rmse']/stats['nrmse'],float(a['rmse'])/float(a['nrmse']),rtol=1e-9)
                            rows.append(dict(subject=s,seed=k,speed=v,limit=limit,step=step,
                                             single=float(a['rmse']),validation=np.sqrt(best[3+j]),**stats))
    assert len(rows)==660 and len(hashes)==110
    draws = np.random.default_rng(20261221).integers(22,size=(10000,22))
    summary,tests,grad = [],[],[]
    for j,v in enumerate(speeds):
        for i,limit in enumerate(limits):
            sub = [r for r in rows if r['speed']==v and r['limit']==limit]
            def values(field):
                return np.array([np.mean([r[field] for r in sub if r['subject']==s]) for s in cfg['subjects']])
            a,z = values('single'),values('rmse')
            lo,hi = np.percentile(100*(z[draws].mean(1)/a[draws].mean(1)-1),[2.5,97.5])
            steps = np.array([r['step'] for r in sub])
            summary.append(dict(speed=v,limit=limit,single=a.mean(),mixed=z.mean(),pct=100*(z.mean()/a.mean()-1),
                                low=lo,high=hi,n_increased=int((z>a).sum()),median=np.median(steps),
                                after_5k=int((steps>5000).sum()),after_10k=int((steps>10000).sum()),
                                val=values('validation').mean()))
            if i==0:
                base = z
            if limit==15000:
                for label,control in [('single',a),('mixed_5000',base)]:
                    tests.append(dict(speed=v,control=label,diff=(z-control).mean(),p=signed_rank(z-control)))
            count,norm,clip = np.sum(diag,axis=0)[i,:,j]
            grad.append(dict(speed=v,end=limit,peak_pct=count/5500,norm=norm/count,clip_pct=100*clip/count))
    for label in ('single','mixed_5000'):
        group = [r for r in tests if r['control']==label]
        for r,p in zip(group,holm([r['p'] for r in group])):
            r['holm'] = p
    outputs = {}
    for key,records in [('metrics',rows),('summary',summary),('paired',tests),('diagnostics',grad)]:
        file = run/f'{key}.csv'
        write_csv(file,records)
        outputs[key] = u.sha256(file)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,outputs=outputs,code=u.sha256(Path(__file__)),
                same_step_as_archive=same,max_validation_difference=largest))
    print('Matched archived steps',same,'max validation error',largest)
    for r in summary:
        print(r['speed'],r['limit'],r['mixed'],r['pct'])
