"""Replay selected nested checkpoints and compute paired speed and gradient summaries."""
import csv
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from .l11_budget import (ROOT, SINGLE, SOURCE, SPEC, LIMITS, SPEEDS, context, pool, paired_inputs,
                         schedule, array_hash, u, b)
from src.gtca_shared_evaluation import predict, scores, write_csv
from src.bham_speed_decoding.analysis import signed_rank, holm
from .gtca_ablation_evaluation import bootstrap_interval,BOOTSTRAP


def export_a0(run):
    """Translate audited 5k prefixes to the pending direct study checkpoint schema."""
    record = u.read_json(run/'manifest.json')
    verified = u.read_json(run/'evaluation.json')
    for file,h in record['hashes'].items():
        if u.sha256(ROOT/file)!=h:
            raise ValueError(file)
    if record['spec']!=SPEC or (SOURCE/'selection.json').exists():
        raise ValueError('Protocol mismatch or selection already frozen')
    _,old,_,speeds = context('ultra')
    cfg = record['config']
    for s in cfg['subjects']:
        data = pool('ultra',old,cfg,s,['train'])['train']
        scales = [float(np.sqrt(np.mean(data[v]['y']**2))) for v in speeds]
        for k in cfg['seeds']:
            key = f'fits/{s}/L11_{k}.pt'
            src = run/key
            if u.sha256(src)!=verified['hashes'][key]:
                raise ValueError(key)
            saved = torch.load(src,weights_only=True,map_location='cpu')
            hist = saved['history'][:100]
            best = min(hist,key=lambda r:r[2])
            dest = SOURCE/'ultra/fits'/s/f'gtca_{k}.pt'
            if dest.exists():
                if torch.load(dest,weights_only=True,map_location='cpu').get('prefix_source')!=u.sha256(src):
                    raise FileExistsError(dest)
                continue
            result = dict(subject=s,seed=k,kind='gtca',loss='L11',steps=5000,
                          schedule_sha256=saved['prefix_sha256'],selected_step=best[0],
                          validation_mse=best[2],history=hist,training_rms=scales,
                          state_dict=saved['states'][best[0]],output_factor=1.,
                          prefix_source=u.sha256(src),prefix_path=src.relative_to(ROOT).as_posix())
            dest.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                path = Path(temp)/dest.name
                torch.save(result,path)
                path.rename(dest)
    print('Verified 60 A0 prefixes')


def diagnostics(code,diag):
    rows = []
    for i in range(0,len(diag),100):
        bins = diag[i:i+100].sum(0)
        np.testing.assert_allclose(bins[0].sum(),5000)
        for j,v in enumerate(SPEEDS):
            n,mag,clipped = bins[:,j]
            rows.append(dict(loss=code,start=i*50+1,end=(i+100)*50,speed=v,
                             peak_count=n,norm_sum=mag,clipped=clipped))
    return rows


def evaluate(run):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref,old,_,speeds = context('ultra')
    record = u.read_json(run/'manifest.json')
    cfg = record['config']
    if record['spec']!=SPEC or any(u.sha256(ROOT/p)!=h for p,h in record['hashes'].items()):
        raise ValueError('Changed study')
    file = 'gtca/subject_metrics.csv'
    if u.sha256(SINGLE/file)!=u.read_json(SINGLE/'manifest.json')['evaluation_files'][file]:
        raise ValueError(file)
    with (SINGLE/file).open(encoding='utf-8-sig',newline='') as stream:
        singles = {(r['subject'],int(r['seed']),r['test_speed']):r for r in csv.DictReader(stream)
                   if r['condition']==r['test_speed'] and r['speed_bin']=='all'}
    if len(singles)!=180:
        raise ValueError('Single-speed scope')
    net = b.GTCANet(target_scale=1.).cuda().eval()
    rows,diag,hashes = [],[],{}
    largest = 0.
    for split in ['val','test']:
        for s in cfg['subjects']:
            data = pool('ultra',old,cfg,s,['train','val'] if split=='val' else ['test'])
            part = data[split]
            for k in cfg['seeds']:
                if split=='val':
                    _,digest,mean,scale = paired_inputs('ultra',ref,s,k,data['train'],speeds,cfg)
                    sizes = [len(data['train'][v]['y']) for v in speeds]
                for code,limits in LIMITS.items():
                    path = run/'fits'/s/f'{code}_{k}.pt'
                    key = path.relative_to(run).as_posix()
                    saved = torch.load(path,weights_only=True,map_location='cpu')
                    hist = np.array(saved['history'])
                    if split=='val':
                        hashes[key] = u.sha256(path)
                        if (saved['prefix_sha256']!=digest or saved['subject']!=s or saved['loss']!=code
                            or saved['seed']!=k or not np.isfinite(hist).all()
                            or saved['schedule_sha256']!=array_hash(schedule(sizes,max(limits),64,k))
                            or not np.array_equal(hist[:,0],np.arange(50,max(limits)+1,50))):
                            raise ValueError(path)
                        np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
                        for row in diagnostics(code,np.asarray(saved['diagnostics'])):
                            diag.append(dict(subject=s,seed=k,**row))
                    elif u.sha256(path)!=hashes[key]:
                        raise ValueError(path)
                    for limit in limits:
                        prefix = hist[hist[:,0]<=limit]
                        best = prefix[prefix[:,2].argmin()]
                        step = int(best[0])
                        state = saved['states'][step]
                        if state['target_scale'].item()!=1:
                            raise ValueError(path)
                        if split=='val':
                            np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
                            np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
                        pred = predict(net,state,part,speeds,1.,'ultra')
                        for j,v in enumerate(speeds):
                            y = part[v]['y']
                            stats = scores(y,pred[v])
                            if split=='val':
                                mse = stats['rmse']**2
                                np.testing.assert_allclose(mse,best[3+j],rtol=1e-5,atol=1e-7)
                                largest = max(largest,abs(mse-best[3+j]))
                            else:
                                a = singles[s,k,v]
                                np.testing.assert_allclose(float(a['target_rms']),np.sqrt(np.mean(y**2)),rtol=1e-8)
                                assert int(a['sample_count'])==len(y)
                                rows.append(dict(subject=s,seed=k,loss=code,limit=limit,speed=v,step=step,
                                                 val_rmse=np.sqrt(best[3+j]),single=float(a['rmse']),**stats))
    if len(rows)!=900:
        raise ValueError(len(rows))
    grad = []
    for code,limits in LIMITS.items():
        for end in range(5000,max(limits)+1,5000):
            for v in [*speeds,'all']:
                block = [r for r in diag if r['loss']==code and r['end']==end and v in (r['speed'],'all')]
                n = sum(r['peak_count'] for r in block)
                grad.append(dict(loss=code,end=end,speed=v,peak_pct=n/3000,mean_norm=sum(r['norm_sum'] for r in block)/n,
                                 clip_pct=100*sum(r['clipped'] for r in block)/n))
    summary,tests = [],[]
    for v in speeds:
        def subjects(sub,field):
            return np.array([np.mean([r[field] for r in sub if r['subject']==s]) for s in cfg['subjects']])
        for code,limits in LIMITS.items():
            for limit in limits:
                sub = [r for r in rows if r['speed']==v and r['loss']==code and r['limit']==limit]
                single,mixed = [subjects(sub,f) for f in ('single','rmse')]
                summary.append(dict(loss=code,limit=limit,speed=v,single=single.mean(),mixed=mixed.mean(),
                                    pct=100*(mixed.mean()/single.mean()-1),validation=subjects(sub,'val_rmse').mean(),
                                    median_step=np.median([r['step'] for r in sub]),
                                    after_5000=sum(r['step']>5000 for r in sub),
                                    after_10000=sum(r['step']>10000 for r in sub)))
                if code=='L11' and limit==5000:
                    control = mixed
                else:
                    delta = mixed-control
                    lo,hi = bootstrap_interval(delta,BOOTSTRAP)
                    tests.append(dict(loss=code,limit=limit,speed=v,diff=delta.mean(),low=lo,high=hi,p=signed_rank(delta)))
    for r,p in zip(tests,holm([r['p'] for r in tests])):
        r['holm'] = p
    outputs = {}
    for key,values in [('metrics',rows),('summary',summary),('diagnostics',grad),('paired',tests)]:
        write_csv(run/f'{key}.csv',values)
        outputs[key] = u.sha256(run/f'{key}.csv')
    u.write_json(run/'evaluation.json',dict(hashes=hashes,outputs=outputs,evaluator=u.sha256(Path(__file__)),
                                        max_validation_difference=largest))
    print('Validation error',largest)
    for r in summary:
        print(r['loss'],r['limit'],r['speed'],r['mixed'],r['pct'],r['after_5000'],r['after_10000'])
