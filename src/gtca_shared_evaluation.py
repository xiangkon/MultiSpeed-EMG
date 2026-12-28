"""Audit all checkpoints on validation before scoring the held-out cycles."""
from pathlib import Path
import numpy as np
import torch
from src.gtca_shared_training import ROOT, SPEC, context, b, u, pool, paired_inputs
from src.k2muse_speed_decoding.training import scores
from src.bham_speed_decoding.loss_evaluation import write_csv


def single(name,ref,old,s,v,k):
    if name=='bham':
        path = b.checkpoint(ref,(s,'gtca',v,k))
        saved = torch.load(path,map_location='cpu',weights_only=True)
        state = saved['state_dict']
        state['emg_mean'] = saved['mean'].reshape(1,2,1)
        state['emg_scale'] = saved['scale'].reshape(1,2,1)
        return path,state,saved['target_scale_rad_s'],saved['validation_mse']
    base = Path(old['shared_single_fits']['P05' if s=='P05' else 'others'])
    path = base/s/v/f'seed_{k}'/'equal.pt'
    saved = u.read_json(path.with_name('result.json'))
    if u.sha256(path)!=saved['files']['equal.pt']:
        raise ValueError(path)
    return path,torch.load(path,map_location='cpu',weights_only=True),1.,saved['validation_mse_rad_s_squared']


@torch.no_grad()
def predict(net,state,part,speeds,factor,name):
    net.load_state_dict(state)
    x = torch.as_tensor(np.concatenate([part[v]['x'] for v in speeds]),device='cuda')
    chunks = x.split(256) if name=='ultra' else [x]
    y = torch.cat([net(z).flatten()*factor for z in chunks]).cpu().numpy()
    return dict(zip(speeds,np.split(y,np.cumsum([len(part[v]['y']) for v in speeds])[:-1])))


def results(rows,cfg,speeds):
    table = {(r['subject'],r['seed'],r['loss'],r['speed']):r for r in rows}
    n = len(cfg['subjects'])
    if len(table)!=len(rows) or len(rows)!=n*len(cfg['seeds'])*len(speeds)*(1+len(SPEC['codes'])):
        raise ValueError('Incomplete grid')
    draws = np.random.default_rng(20261221).integers(n,size=(10000,n))
    def vector(code,v,field='rmse'):
        return np.array([np.mean([table[s,k,code,v][field] for k in cfg['seeds']]) for s in cfg['subjects']])
    summary = []
    for code in SPEC['codes']:
        group = []
        for v in speeds:
            a,z = vector('single',v),vector(code,v)
            lo,hi = np.percentile(100*(z[draws].mean(1)/a[draws].mean(1)-1),[2.5,97.5])
            group.append(dict(loss=code,speed=v,single=a.mean(),mixed=z.mean(),
                              pct=100*(z.mean()/a.mean()-1),low=lo,high=hi,
                              r2=vector(code,v,'r2').mean(),nrmse=vector(code,v,'nrmse').mean()))
        values = np.array([r['pct'] for r in group])
        for row in group:
            row.update(max_pct=values.max(),gap_pp=np.ptp(values),mean_pct=values.mean(),
                       meets_target=bool(values.max()<=10 and np.ptp(values)<=3))
        summary.extend(group)
    return summary


def evaluate(name,run):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(name=='ultra')
    ref,old,cfg,speeds = context(name)
    record = u.read_json(run/'manifest.json')
    if record['config']!=cfg or record['spec']!=SPEC:
        raise ValueError('Changed protocol')
    for file,digest in record['sha256'].items():
        if u.sha256(ROOT/file)!=digest:
            raise ValueError(file)
    net = b.GTCANet().cuda().eval()
    hashes = {}
    for split in ('val','test'):
        rows = []
        largest = 0.
        for s in cfg['subjects']:
            data = pool(name,old,cfg,s,['train','val'] if split=='val' else ['test'])
            part = data[split]
            for k in cfg['seeds']:
                if split=='val':
                    _,digest,mean,scale = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)
                for code in ['single',*SPEC['codes']]:
                    if code=='single':
                        predictions,expected = {},[]
                        for v in speeds:
                            path,state,factor,score = single(name,ref,old,s,v,k)
                            hashes[str(path.relative_to(ROOT))] = u.sha256(path)
                            predictions.update(predict(net,state,part,[v],factor,name))
                            expected.append(score)
                    else:
                        path = run/'fits'/s/f'{code}_{k}.pt'
                        saved = torch.load(path,map_location='cpu',weights_only=True)
                        state = saved['state_dict']
                        if split=='val':
                            hist = np.asarray(saved['history'])
                            best = hist[hist[:,2].argmin()]
                            if ((saved['subject'],saved['seed'],saved['loss'])!=(s,k,code)
                                or saved['schedule_sha256']!=digest or saved['steps']!=5000
                                or not np.array_equal(hist[:,0],np.arange(50,5001,50))
                                or not np.isfinite(hist).all() or saved['selected_step']!=best[0]
                                or saved['validation_mse']!=best[2]):
                                raise ValueError(path)
                            np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
                            np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
                            np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
                            expected = best[3:]
                            hashes[str(path.relative_to(ROOT))] = u.sha256(path)
                        elif hashes[str(path.relative_to(ROOT))]!=u.sha256(path):
                            raise ValueError(path)
                        predictions = predict(net,state,part,speeds,saved['output_factor'],name)
                    for j,v in enumerate(speeds):
                        stats = scores(part[v]['y'],predictions[v])
                        if split=='val':
                            mse = stats['rmse']**2
                            np.testing.assert_allclose(mse,expected[j],rtol=1e-5,atol=1e-7)
                            largest = max(largest,abs(mse-expected[j]))
                        rows.append(dict(subject=s,seed=k,loss=code,speed=v,**stats))
        summary = results(rows,cfg,speeds)
        print(name,split,len(rows),'max validation difference',largest,flush=True)
        if split=='val':
            validation = summary
            error = largest
        else:
            for row in summary:
                print(row['loss'],row['speed'],round(row['mixed'],6),round(row['pct'],4))
            for key,values in [('validation',validation),('metrics',rows),('summary',summary)]:
                write_csv(run/f'{key}.csv',values)
            u.write_json(run/'evaluation.json',dict(fits=hashes,max_validation_difference=error,
                         evaluation_sha256=u.sha256(Path(__file__)),outputs={p.name:u.sha256(p) for p in run.glob('*.csv')}))
