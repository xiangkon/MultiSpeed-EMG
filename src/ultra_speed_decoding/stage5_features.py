"""Conditioned cross-cycle neighborhoods and held-out feature readouts."""
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import torch

from src.motion_decoding.models import fit_scaler, trial_weights
from . import stage4 as prior
from .mapping_evaluation import groups, metrics, local
from .stage5_data import ARCHIVE, CFG, SPEEDS, check_predictions

N = CFG['neighbors']


def condition(query, ref, restrict_accel=False, same_bin=False):
    direction = np.sign(ref['y'])==np.sign(query['y'])
    phase = abs(ref['phase']-query['phase'])
    available = (ref['speed_bin']>0)&direction&(abs(ref['theta']-query['theta'])<=np.deg2rad(N['angle_degrees']))
    available &= np.minimum(phase,1-phase)<=N['phase_distance']
    if query['split']=='train':
        available &= (ref['trial']!=query['trial'])|(ref['cycle_in_split']!=query['cycle_in_split'])
    if same_bin:
        available &= ref['speed_bin']==query['speed_bin']
    if restrict_accel:
        group = ref['acceleration'][direction&(ref['speed_bin']>0)]
        iqr = np.diff(np.percentile(group,[25,75]))[0]
        available &= abs(ref['acceleration']-query['acceleration'])<=N['acceleration_iqr_factor']*iqr
    same = ref['trial']==query['trial']
    return np.flatnonzero(available&same),np.flatnonzero(available&~same)


def sample_stratified(rng, pool, size, cycle):
    if size==len(pool):
        return pool
    _, strata, counts = np.unique(cycle[pool],return_inverse=True,return_counts=True)
    target = size*counts/len(pool)
    quota = target.astype(int)
    order = np.argsort(-(target-quota)+rng.random(len(quota))*1e-10)
    quota[order[:size-quota.sum()]] += 1
    return np.concatenate([rng.choice(pool[strata==k],n,replace=False) for k,n in enumerate(quota) if n])


def query_at(d, i, split):
    keys = ('theta','phase','y','trial','cycle_in_split','speed_bin','acceleration','trial_id','tick')
    return dict(split=split,**{k:d[k][i] for k in keys})


def estimate(dist, candidates):
    return candidates[np.argsort(dist[candidates],kind='stable')[:N['k']]]


def standardize(a,b):
    a,b = (x.reshape(len(x),-1) for x in (a,b))
    mu, sd, constant = fit_scaler(a)
    return (a-mu)/sd,np.where(constant,0.,(b-mu)/sd),dict(mean=mu.tolist(),scale=sd.tolist(),constant=np.flatnonzero(constant).tolist())


def fit_probe(tables, tag, tr, va, x, vx, local_pairs):
    balance = trial_weights(tr['trial'])*len(x)
    classifier = LogisticRegression(C=CFG['probe']['logistic_c'],max_iter=2000,tol=1e-6).fit(x,tr['trial'],sample_weight=balance)
    labels = classifier.predict(vx)
    confusion = confusion_matrix(va['trial'],labels,labels=SPEEDS)
    tables['trial_probe'].append(dict(**tag,balanced_accuracy=balanced_accuracy_score(va['trial'],labels),
        chance=1/3,majority=1/3,majority_class=tr['trial'][np.argmax(balance==balance.min())],
        **{f'{a}_as_{b}':confusion[i,j] for i,a in enumerate(SPEEDS) for j,b in enumerate(SPEEDS)}))
    mixed = {}
    for target, fit_domain in product(('signed','amplitude'),('mixed','within_trial','zero','train_mean')):
        ty,vy = [d['y'] if target=='signed' else abs(d['y']) for d in (tr,va)]
        if fit_domain=='mixed':
            prediction = Ridge(alpha=CFG['probe']['ridge_alpha']).fit(x,ty,sample_weight=balance).predict(vx)
            mixed[target] = prediction
        elif fit_domain=='within_trial':
            prediction = np.empty_like(vy)
            for speed in SPEEDS:
                t,v = (d['trial']==speed for d in (tr,va))
                prediction[v] = Ridge(alpha=CFG['probe']['ridge_alpha']).fit(x[t],ty[t]).predict(vx[v])
        else:
            prediction = np.full_like(vy,np.average(ty,weights=balance) if fit_domain=='train_mean' else 0.)
        for name, mask in groups(va,np.zeros(len(vy),bool)):
            if not mask.any():
                continue
            e = prediction[mask]-vy[mask]
            tables['probes'].append(dict(**tag,target=target,fit=fit_domain,group=name,n=int(mask.sum()),
                rmse=float(np.sqrt(np.mean(e**2))),mae=float(abs(e).mean()),bias=float(e.mean())))
        if target=='signed':
            for name, indices in local_pairs.items():
                tables['local_probe'].append(dict(**tag,fit=fit_domain,target=target,group=name,**local(va,prediction,indices)))
        else:
            for name, indices in local_pairs.items():
                i,j = indices.T
                dv = vy[j]-vy[i]
                dp = (prediction[j]-prediction[i])*np.sign(dv)
                tables['local_probe'].append(dict(**tag,fit=fit_domain,target=target,group=name,
                    n=len(i),windows=len(np.unique(indices)),cycles=len(set(zip(va['trial'][indices.ravel()],
                    va['cycle_in_split'][indices.ravel()]))),order=np.mean((dp>0)+.5*(dp==0)) if len(i) else np.nan,
                    gap_mae=np.mean(abs(dp-abs(dv))) if len(i) else np.nan,gap_bias=np.nan,amplified=np.nan,
                    compressed=np.nan,gap_rms=np.nan,gain_correct=np.nan))


def key(d, i):
    return f"{d['trial_id'][i]}/{d['cycle_in_split'][i]}/{d['tick'][i]}"


def fit_distance(tr,x):
    rng = np.random.default_rng(N['seed'])
    moving = np.flatnonzero(tr['speed_bin']>0)
    cycles = np.asarray([f'{a}/{b}' for a,b in zip(tr['trial'],tr['cycle_in_split'])])
    i,j = rng.choice(moving,(2,50000))
    keep = cycles[i]!=cycles[j]
    scale = np.median(np.linalg.norm(x[i[keep]]-x[j[keep]],axis=1)/np.sqrt(x.shape[1]))
    assert scale>0
    distances, dispersions = [], []
    for i in rng.choice(moving,min(450,len(moving)),replace=False):
        q = query_at(tr,i,'train')
        pools = condition(q,tr)
        if min(map(len,pools))<N['k']:
            continue
        d = cdist(x[i:i+1],x)[0]/(scale*np.sqrt(x.shape[1]))
        pool = sample_stratified(rng,pools[1],min(map(len,pools)),cycles)
        hits = estimate(d,pool)
        distances.extend(d[hits])
        dispersions.append(tr['y'][hits].std())
    return scale,np.quantile(distances,[.1,.2,.4,.6,.8]),np.quantile(dispersions,[.2,.4,.6,.8])


def neighborhood(tables, tag, tr, va, x, vx):
    scale, distance_bins, dispersion_bins = fit_distance(tr,x)
    speed_rms = np.sqrt(np.mean(tr['y'][tr['speed_bin']>0]**2))
    cuts = speed_rms*np.array(N['gap_in_train_rms'])
    tables['distance_fit'].append(dict(**tag,scale=scale,nearest_distance_edges=distance_bins.tolist(),
         dispersion_edges=dispersion_bins.tolist(),speed_rms=speed_rms,gap_thresholds=cuts.tolist()))
    all_dist = cdist(vx,x)/(scale*np.sqrt(x.shape[1]))
    cycles = np.asarray([f'{a}/{b}' for a,b in zip(tr['trial'],tr['cycle_in_split'])])
    records = []
    for i, dist in enumerate(all_dist):
        q = query_at(va,i,'validation')
        base = dict(**tag,query=i,query_key=key(va,i),trial=q['trial'],speed_bin=q['speed_bin'],direction=int(np.sign(q['y'])),
                    angle_degrees=np.rad2deg(q['theta']),phase=q['phase'],query_y=q['y'])
        for mode in ('main','all_pool','acceleration','same_bin','random'):
            pools = condition(q,tr,restrict_accel=mode=='acceleration',same_bin=mode=='same_bin') if q['speed_bin'] else ([],[])
            size = min(map(len,pools))
            excluded = 'stationary' if not q['speed_bin'] else ('same' if len(pools[0])<N['k'] else '')+(
                '+cross' if len(pools[1])<N['k'] else '')
            tables['query_coverage'].append(dict(**base,mode=mode,same_pool=len(pools[0]),cross_pool=len(pools[1]),
                eligible=size>=N['k'],reason=excluded))
            if size<N['k']:
                continue
            for role, pool in zip(('same','cross'),pools):
                rng = np.random.default_rng([N['seed'],i])
                reps = N['repeats'] if mode!='all_pool' else 1
                hit = []
                for _ in range(reps):
                    chosen = pool if mode=='all_pool' else sample_stratified(rng,pool,size,cycles)
                    hit.append(rng.choice(chosen,N['k'],replace=False) if mode=='random' else estimate(dist,chosen))
                hit = np.array(hit)
                ys = tr['y'][hit]
                signed = ys-q['y']
                ds = dist[hit]
                near = ds<=distance_bins[0]
                record = dict(**base,mode=mode,pool=role,n_candidates=len(pool),distance=ds.mean(),mae=abs(signed).mean(),
                    speed_bias=signed.mean(),speed_sd=ys.std(1).mean(),magnitude_bias=(abs(ys)-abs(q['y'])).mean(),
                    predicted_speed=ys.mean(),predicted_magnitude=abs(ys).mean(),
                    n_near=int(near.sum()),**{f'gap_{int(p*100)}':int((near&(abs(signed)>c)).sum()) for p,c in zip(N['gap_in_train_rms'],cuts)},
                    neighbor_keys='|'.join(','.join(key(tr,j) for j in row) for row in hit),
                    neighbor_distance='|'.join(','.join(f'{v:.6g}' for v in row) for row in ds),
                    neighbor_y='|'.join(','.join(f'{v:.6g}' for v in row) for row in ys))
                tables['neighbors'].append(record)
                if mode=='main' and role=='cross':
                    records.append(record)
                for b in np.unique(np.digitize(ds,distance_bins)):
                    at = np.digitize(ds,distance_bins)==b
                    tables['distance_gap'].append(dict(**tag,query=i,speed_bin=q['speed_bin'],mode=mode,pool=role,
                        distance_bin=b,n=int(at.sum()),distance=ds[at].mean(),gap=abs(signed[at]).mean()))
    return records,dispersion_bins,distance_bins


def residual_links(tables, person, tr, va, records, bins):
    idx = np.array([r['query'] for r in records],dtype=int)
    for seed,name in product(CFG['seeds'],('W200','M2')):
        path = prior.archived(name,person,seed)
        pred = check_predictions(path,va,legacy=name=='W200',original=True)
        for grouping in ('all','low'):
            subset = np.ones(len(idx),bool) if grouping=='all' else va['speed_bin'][idx]==1
            at = idx[subset]
            y,p = va['y'][at],pred[at]
            if len(at)<4:
                continue
            features = np.column_stack((np.ones(len(y)),rankdata(abs(y)),
                *(va['trial'][at]==s for s in SPEEDS[:-1]),y>0))
            def residual(a):
                a = rankdata(a)
                return a-features@np.linalg.lstsq(features,a,rcond=None)[0]
            for feature,target in product(('magnitude_bias','speed_sd','distance'),('absolute_error','magnitude_over','direction_mse')):
                xv = np.array([r[feature] for r in records])[subset]
                err = {'absolute_error':abs(p-y),'magnitude_over':np.maximum(abs(p)-abs(y),0),
                       'direction_mse':np.maximum(-4*p*y,0)}[target]
                rank_x,rank_y = residual(xv),residual(err)
                tables['residual_links'].append(dict(subject=person,seed=seed,model=name,group=grouping,
                    feature=feature,target=target,n=len(y),spearman=spearmanr(xv,err).statistic if xv.std() and err.std() else np.nan,
                    partial=np.corrcoef(rank_x,rank_y)[0,1] if rank_x.std() and rank_y.std() else np.nan))
            for field, edges in zip(('speed_sd','distance'),bins):
                by_bin = np.digitize([r[field] for r in records],edges)[subset]
                for b in np.unique(by_bin):
                    h = by_bin==b
                    tables['residual_bins'].append(dict(subject=person,seed=seed,model=name,group=grouping,field=field,
                        bin=b,n=int(h.sum()),absolute_mae=abs(p[h]-y[h]).mean(),direction=np.maximum(-4*p[h]*y[h],0).mean(),
                        over=np.maximum(abs(p[h])-abs(y[h]),0).mean(),over_mse=(np.maximum(abs(p[h])-abs(y[h]),0)**2).mean()))


@torch.no_grad()
def frozen(name, person, seed, meta, tr, va):
    model,_ = prior.make(name,meta,{},seed)
    folder = ARCHIVE/name/person/f'seed_{seed}'
    model.load_state_dict(torch.load(folder/'equal.pt',map_location='cpu',weights_only=True)['state_dict'])
    model.eval().cuda()
    values = []
    handle = (model.dropout if name=='W200' else model.head).register_forward_pre_hook(
        lambda _, args: values.append(args[0].cpu().numpy()))
    results = []
    for d in (tr,va):
        values.clear()
        inp = prior.tensor(name,dict(x=d['x'][..., -20:]),meta)
        pred = torch.cat([model(chunk)[:,0] for chunk in inp.split(256)]).cpu().numpy()
        if d is va:
            np.testing.assert_allclose(pred,check_predictions(folder,va),rtol=0,atol=1e-5)
        results.append(np.concatenate(values))
    handle.remove()
    return results


def analyze_person(root, person, meta, tr, va, pairs):
    tables = defaultdict(list)
    representations = [('A0','TD',-1,tr['x'][..., -20:],va['x'][..., -20:]),
                       ('A1','TD+',-1,tr['tdplus'],va['tdplus'])]
    for name,seed in product(('W200','M2'),CFG['seeds']):
        representations.append(('A3',name,seed,*frozen(name,person,seed,meta,tr,va)))
    stats = {}
    for exp,name,seed,a,b in representations:
        x,vx,fit = standardize(a,b)
        table = defaultdict(list)
        tag = dict(subject=person,experiment=exp,representation=name,seed=seed)
        fit_probe(table,tag,tr,va,x,vx,pairs)
        records, dispersion, distance = neighborhood(table,tag,tr,va,x,vx)
        if exp=='A0':
            residual_links(table,person,tr,va,records,(dispersion,distance))
        for mode,speed_bin,role in product(('main','all_pool','acceleration','same_bin','random'),range(1,4),('same','cross')):
            queries = [r for r in table['query_coverage'] if r['mode']==mode and r['speed_bin']==speed_bin]
            match = [r for r in table['neighbors'] if r['mode']==mode and r['speed_bin']==speed_bin and r['pool']==role]
            near = sum(r['n_near'] for r in match)
            tables['coverage'].append(dict(**tag,mode=mode,speed_bin=speed_bin,pool=role,n=len(match),total=len(queries),
                coverage=len(match)/len(queries) if queries else np.nan,near=near,
                **{f'gap_{p}':sum(r[f'gap_{p}'] for r in match)/near if near else np.nan for p in (10,25,50)},
                **{metric:np.mean([r[metric] for r in match]) if match else np.nan for metric in
                   ('distance','mae','speed_bias','speed_sd','magnitude_bias')}))
        for pool in ('same','cross'):
            nh = {r['query']:r['predicted_magnitude'] for r in table['neighbors'] if r['mode']=='main' and r['pool']==pool}
            for group,indices in pairs.items():
                supported = np.array([i in nh and j in nh for i,j in indices],dtype=bool)
                i,j = indices[supported].T
                dv = abs(va['y'][j])-abs(va['y'][i])
                dp = np.array([nh[k] for k in j])-np.array([nh[k] for k in i])
                tables['neighbor_local'].append(dict(**tag,pool=pool,group=group,n=len(i),eligible=len(indices),
                    order=np.mean((dp*dv>0)+.5*(dp==0)) if len(i) else np.nan,
                    gap_mae=np.mean(abs(dp-dv)) if len(i) else np.nan))
        stats[f'{exp}_{name}_{seed}'] = fit
        for group, rows in table.items():
            tables[group].extend(rows)
    path = root/person
    path.mkdir(parents=True)
    prior.atomic_json(path/'fit.json',dict(subject=person,training_windows=len(tr['y']),fits=stats))
    for label,rows in tables.items():
        prior.save(path/f'{label}.csv',rows)
    print('A diagnostics',person,flush=True)
