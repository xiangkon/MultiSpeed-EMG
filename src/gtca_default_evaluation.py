"""Compare the default mixed GTCA against frozen baselines on the same windows."""
from pathlib import Path
import numpy as np
import torch
from src.gtca_l11_evaluation import baselines,bootstrap_interval,BOOTSTRAP
from src.gtca_shared_evaluation import predict,scores,write_csv
from src.gtca_shared_training import u,ROOT,b,context,paired_inputs,pool
from src.bham_speed_decoding.analysis import signed_rank,holm
from src.gtca_default import DEFAULT_LOSS


def evaluate(run):
    torch.set_num_threads(1)
    record = u.read_json(run/'manifest.json')
    for file,digest in record['hashes'].items():
        if u.sha256(ROOT/file)!=digest:
            raise ValueError(file)
    name = record['dataset']
    if record['loss'] != DEFAULT_LOSS or name not in ('ultra','bham'):
        raise ValueError('Unexpected GTCA training protocol')
    torch.use_deterministic_algorithms(name=='ultra')
    ref,old,_,speeds = context(name)
    cfg = record['config']
    net = b.GTCANet(target_scale=1.).cuda().eval()
    hashes,rows,highest = {},[],0.
    for split in ('val','test'):
        for s in cfg['subjects']:
            data = pool(name,old,cfg,s,['train','val'] if split=='val' else ['test'])
            for k in cfg['seeds']:
                key = f'fits/{s}/{DEFAULT_LOSS}_{k}.pt'
                saved = torch.load(run/key,weights_only=True,map_location='cpu')
                hist = np.array(saved['history'])
                best = hist[hist[:,2].argmin()]
                state = saved['states'][int(best[0])]
                if split=='val':
                    hashes[key] = u.sha256(run/key)
                    _,digest,mean,scale = paired_inputs(name,ref,s,k,data['train'],speeds,cfg)
                    if (saved['prefix_sha256']!=digest or saved['seed']!=k or saved['subject']!=s
                            or saved['loss']!=DEFAULT_LOSS or state['target_scale'].item()!=1
                            or not np.array_equal(hist[:,0],np.arange(50,5001,50)) or not np.isfinite(hist).all()):
                        raise ValueError(key)
                    np.testing.assert_allclose(hist[:,2],hist[:,3:].mean(1))
                    np.testing.assert_array_equal(state['emg_mean'].numpy().ravel(),mean)
                    np.testing.assert_array_equal(state['emg_scale'].numpy().ravel(),scale)
                elif u.sha256(run/key)!=hashes[key]:
                    raise ValueError(key)
                pred = predict(net,state,data[split],speeds,1.,name)
                for j,v in enumerate(speeds):
                    stats = scores(data[split][v]['y'],pred[v])
                    if split=='val':
                        mse = stats['rmse']**2
                        np.testing.assert_allclose(mse,best[3+j],rtol=1e-5,atol=1e-7)
                        highest = max(highest,abs(mse-best[3+j]))
                    else:
                        rows.append(dict(subject=s,seed=k,speed=v,step=int(best[0]),**stats))
    lookup = {(r['subject'],str(r['seed']),r['speed']):r for r in rows}
    if len(lookup)!=len(rows) or len(rows)!=len(cfg['subjects'])*len(cfg['seeds'])*len(speeds):
        raise ValueError('Incomplete test matrix')
    controls = baselines(name,ref)
    def error(m,s,k,v):
        a = lookup[s,str(k),v]
        if m=='GTCA-Net':
            return a['rmse']
        r = controls[m][s,'mixed',str(k),v]
        if int(r.get('windows',r.get('sample_count')))!=a['windows']:
            raise ValueError((s,k,v))
        np.testing.assert_allclose(float(r['rmse'])/float(r['nrmse']),a['rmse']/a['nrmse'],rtol=1e-8)
        return float(r['rmse'])
    values = {m:np.array([[[error(m,s,k,v) for v in speeds] for k in cfg['seeds']]
                          for s in cfg['subjects']]).mean(1) for m in ['GTCA-Net',*controls]}
    summary,tests = [],[]
    for j,v in enumerate([*speeds,'overall']):
        col = {m:(x.mean(1) if v=='overall' else x[:,j]) for m,x in values.items()}
        for m,x in col.items():
            summary.append(dict(speed=v,model=m,rmse=x.mean()))
            if m!='GTCA-Net':
                diff = x-col['GTCA-Net']
                lo,hi = bootstrap_interval(diff,BOOTSTRAP)
                tests.append(dict(speed=v,baseline=m,diff=diff.mean(),low=lo,high=hi,
                                  reduction_pct=100*diff.mean()/x.mean(),improved=int((diff>0).sum()),p=signed_rank(diff)))
    for overall in (True,False):
        group = [r for r in tests if (r['speed']=='overall')==overall]
        for row,p in zip(group,holm([r['p'] for r in group])):
            row['holm'] = p
    outputs = {}
    for key,records in [('metrics',rows),('summary',summary),('paired',tests)]:
        file = run/f'{key}.csv'
        write_csv(file,records)
        outputs[key] = u.sha256(file)
    u.write_json(run/'evaluation.json',dict(hashes=hashes,outputs=outputs,max_validation_difference=highest,
                                          code=u.sha256(Path(__file__))))
    print('Validation discrepancy',highest)
    for r in summary:
        print(r['speed'],r['model'],r['rmse'])
    for r in tests:
        print(r['speed'],r['baseline'],*[round(float(v),7) for v in list(r.values())[2:]])
