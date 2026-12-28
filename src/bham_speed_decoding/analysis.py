"""Audit the paired held-out predictions and aggregate scores by subject."""
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.k2muse_speed_decoding.training import scores
from src.ultra_speed_decoding.evaluation import holm
from .data import SPEEDS, ROOT
from .study import jobs, sha256

NAMES = {'gtca':'GTCA-Net','cnn_lstm':'CNN-LSTM','cnn':'CNN','mlp':'MLP'}
METRICS = ('rmse','nrmse','error_std','r2','r')


def signed_rank(delta):
    """Exact two-sided signed ranks via subset sums of doubled midranks."""
    x = np.asarray(delta)
    x = x[x != 0]
    ranks = np.rint(2*rankdata(abs(x))).astype(int)
    distribution = np.array([1], dtype=np.int64)
    for r in ranks:
        distribution = np.pad(distribution, (0,r)) + np.pad(distribution, (r,0))
    observed = abs(ranks @ np.sign(x))
    extreme = abs(2*np.arange(len(distribution))-ranks.sum()) >= observed
    return float(distribution[extreme].sum()/distribution.sum())


def verify_matrix(run):
    manifest = json.loads((run/'manifest.json').read_text())
    cfg = manifest['config']
    for name, digest in manifest['sha256'].items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'Changed input: {name}')
    with (run/'metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    lookup = {(r['subject'],r['model'],r['condition'],int(r['seed']),r['speed']):r for r in rows}
    expected = {(*key,v) for key in jobs(cfg) for v in SPEEDS}
    if set(lookup) != expected or len(rows) != len(expected):
        raise ValueError('Unexpected result matrix')
    values = defaultdict(list)
    windows = defaultdict(int)
    for s in cfg['subjects']:
        with np.load(run/'fits'/s/'predictions.npz') as predictions:
            for v in SPEEDS:
                t = predictions[v+'_time']
                test, = [c for c in manifest['splits'][s] if c['speed']==v and c['split']=='test']
                if (not np.allclose(np.diff(t),.02) or t[0] < test['start']+.4-1e-8
                        or t[-1] > test['end']-.2+1/3000):
                    raise ValueError((s,v,'window clock'))
                windows[v] += len(t)
                for m in NAMES:
                    for c in cfg['conditions']:
                        for seed in cfg['seeds']:
                            row = lookup[s,m,c,seed,v]
                            pred = predictions[f'{m}_{c}_{seed}_{v}']
                            y = predictions[v+'_y']
                            check = scores(y,pred)
                            if len(t)!=len(pred) or any(float(row[k]) != z for k,z in check.items()):
                                raise ValueError((s,m,c,seed,v))
                            values[m,c,v,s].append([check[k] for k in METRICS])
    print('Windows', dict(windows), 'verified rows', len(rows))
    for v in SPEEDS:
        print(v, [sum(c['windows'] for cycles in manifest['splits'].values() for c in cycles
                      if c['speed']==v and c['split']==split) for split in ('train','val')])
    group = {(m,c,v):np.array([np.mean(values[m,c,v,s], axis=0) for s in cfg['subjects']])
             for m in NAMES for c in cfg['conditions'] for v in SPEEDS}
    return group,cfg


def interval(samples, digits=3):
    low,high = np.percentile(samples,[2.5,97.5])
    return f'[{low:.{digits}f}, {high:.{digits}f}]'


def effects(group,cfg):
    n = len(cfg['subjects'])
    draws = np.random.default_rng(cfg['statistics_seed']).integers(n,size=(cfg['bootstrap'],n))
    def boot(x):
        return x[draws].mean(1)
    changes, families = {}, defaultdict(list)
    for m in NAMES:
        for v in SPEEDS:
            a,b = group[m,v,v][:,0],group[m,'mixed',v][:,0]
            delta = b-a
            percent = (b/a-1)*100
            ratio = (b.mean()/a.mean()-1)*100
            ratios = (boot(b)/boot(a)-1)*100
            changes[m,v] = (delta,percent,ratio,ratios)
            if v=='slow':
                families['slow_change'].append((m,'mixed','single',delta))
    for a,b in combinations(NAMES,2):
        for v in SPEEDS:
            for c in (v,'mixed'):
                families[c+'_'+v].append(('rmse',a,b,group[a,c,v][:,0]-group[b,c,v][:,0]))
        families['slow_delta'].append(('delta',a,b,changes[a,'slow'][0]-changes[b,'slow'][0]))
    tests = []
    for family, comparisons in families.items():
        p = [signed_rank(d) for *_,d in comparisons]
        for (measure,a,b,d),raw,adjusted in zip(comparisons,p,holm(p)):
            lo,hi = np.percentile(boot(d),[2.5,97.5])
            tests.append(dict(family=family,measure=measure,left=a,right=b,mean=d.mean(),
                              ci_low=lo,ci_high=hi,positive=int((d>0).sum()),p=raw,holm=adjusted))
    return changes,tests


def tables(group,changes,tests):
    print('MATRIX')
    for m,name in NAMES.items():
        for c in (*SPEEDS,'mixed'):
            cells = [' / '.join(f'{x:.3f}' for x in group[m,c,v].mean(0)) for v in SPEEDS]
            print('|',name,'|',{'slow':'60','fast':'120','mixed':'混训'}[c],'|',' | '.join(cells),'|')
    print('CHANGES')
    for m,name in NAMES.items():
        for v in SPEEDS:
            d,p,r,sim = changes[m,v]
            print(name,v, f'{d.mean():+.4f}', f'{r:+.2f}',interval(sim,2),
                  np.round(np.percentile(p,[25,50,75]),2),sum(p<10),sum(p>=10),sum(p>=20))
        _,_,a,bs = changes[m,'slow']
        _,_,b,bf = changes[m,'fast']
        print('gap',round(a-b,2),interval(bs-bf,2),'avg',round(np.mean(
            [group[m,'mixed',v][:,0].mean() for v in SPEEDS]),4))
    print('TESTS')
    for r in tests:
        print(r['family'],r['measure'],r['left'],r['right'],
              ' '.join(f'{r[k]:.5g}' for k in ('mean','ci_low','ci_high','positive','p','holm')))


def figure(group,changes,destination):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import PercentFormatter
    fig = Figure(figsize=(12,4.8), facecolor='white')
    FigureCanvasAgg(fig)
    left,right = fig.subplots(1,2)
    fig.subplots_adjust(left=.085,right=.976,wspace=.32,top=.79,bottom=.19)
    colors = ['#006e78','#b65628']
    for ax in (left,right):
        ax.spines[['right','top']].set_visible(False)
        ax.set_xticks(np.arange(4), NAMES.values())
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dfe5eb',lw=.7)
        ax.axhline(0,lw=.9,color='#485765')
    left.set_title('A   Change in slow-speed RMSE',loc='left',weight='bold',pad=15)
    right.set_title('B   Relative change by speed',loc='left',weight='bold',pad=15)
    left.set_ylabel('Mixed − single (rad/s)')
    right.set_ylabel('Change in group mean RMSE')
    right.yaxis.set_major_formatter(PercentFormatter(100))
    for i,m in enumerate(NAMES):
        d = changes[m,'slow'][0]
        left.scatter(i+np.linspace(-.19,.19,len(d)),np.sort(d),s=22,color='#68a9ae',alpha=.8,
                     edgecolor='white',lw=.5,label='Participant' if i==0 else None)
        left.plot([i-.23,i+.23],[d.mean()]*2,color='#153749',lw=2.6,label='Mean' if i==0 else None)
        for j,v in enumerate(SPEEDS):
            _,_,g,sim = changes[m,v]
            lo,hi = np.percentile(sim,[2.5,97.5])
            right.errorbar(i+(.12 if j else -.12),g,yerr=[[g-lo],[hi-g]],fmt='o',
                           color=colors[j],capsize=4,lw=1.6,label=['60°/s','120°/s'][j] if i==0 else None)
    right.axhline(10,color='#6c7784',ls='--',lw=1,label='10% threshold')
    for ax in (left,right):
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.095),ncol=3,frameon=False,fontsize=9)
    fig.text(.045,.947,'BHaM   /   Mixed vs. speed-specific training',fontsize=15,
             color='#153749',weight='bold',va='center')
    fig.text(.976,.947,'22 participants     •     5 seeds     •     95% paired bootstrap intervals',
             fontsize=9,color='#41556a',ha='right',va='center')
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=170)


def main(run):
    group,cfg = verify_matrix(run)
    changes,tests = effects(group,cfg)
    tables(group,changes,tests)
    target = run/'paired_tests.csv'
    if not target.exists():
        with target.open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(tests[0]))
            writer.writeheader()
            writer.writerows(tests)
    image = ROOT/'docs/report/figures'/f'{run.name}_changes.png'
    if not image.exists():
        figure(group,changes,image)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    main(parser.parse_args().run.resolve())
