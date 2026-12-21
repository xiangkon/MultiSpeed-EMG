"""Stage V report figures using person-level summaries."""
from collections import defaultdict
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import stage4 as prior
from .stage5_data import ROOT, CFG, check_predictions
from .stage5_evaluation import csv_rows, scope

COLORS = ['#555963','#007F8A','#B7602D','#8B75AB']
PEOPLE = CFG['subjects']


def mean(rows, column):
    values = np.array([float(r[column]) for r in rows])
    return np.nanmean(values) if np.isfinite(values).any() else np.nan


def by_person(rows, column):
    return np.array([mean([r for r in rows if r['subject']==p],column) for p in PEOPLE])


def ribbons(axis, x, ys, color, label):
    ys = np.asarray(ys).T
    group = []
    for row in ys:
        finite = row[np.isfinite(row)]
        if len(finite):
            rng = np.random.default_rng(41217)
            a = finite[rng.integers(0,len(finite),(10000,len(finite)))].mean(1)
            lo,hi = np.quantile(a,[.025,.975])
            group.append((finite.mean(),lo,hi))
        else:
            group.append((np.nan,np.nan,np.nan))
    values,lo,hi = np.asarray(group).T
    axis.fill_between(x,lo,hi,color=color,alpha=.15,linewidth=0)
    axis.plot(x,values,'o-',color=color,label=label,linewidth=1.3,markersize=3.5)


def save(fig, root, name):
    fig.savefig(root/f'{name}.png',dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def feature_window(run, root):
    fig, axes = plt.subplots(1,3,figsize=(10.4,3.1),layout='constrained')
    probes = csv_rows(run/'A/probes.csv')
    nearest = defaultdict(list)
    for person in PEOPLE:
        for row in csv_rows(run/'A'/person/'distance_gap.csv'):
            if row['representation'] in ('TD','TD+') and row['mode']=='main' and row['speed_bin']=='1':
                nearest[row['representation'],row['pool'],int(row['distance_bin']),person].append(row)
    def weighted(rows):
        return np.average([float(r['gap']) for r in rows],weights=[int(r['n']) for r in rows]) if rows else np.nan
    for color,(representation,pool) in zip(COLORS,product(('TD','TD+'),('same','cross'))):
        values = np.array([[weighted(nearest[representation,pool,b,p]) for b in range(6)] for p in PEOPLE])
        ribbons(axes[0],range(1,7),values,color,f'{representation} {pool}-trial')
    axes[0].set(xlabel='Training-derived distance bin',ylabel='Mean |velocity difference| (rad/s)',title='Low-speed matched neighbors')
    axes[0].legend(loc='best',fontsize=7)
    groups = ['low','slow_low','overall']
    for i,representation in enumerate(('TD','TD+')):
        for j,fit in enumerate(('mixed','within_trial')):
            offset = (2*i+j-1.5)*.14
            for k,g in enumerate(groups):
                panel = by_person([r for r in probes if r['representation']==representation and r['target']=='amplitude'
                                   and r['fit']==fit and r['group']==g],'rmse')
                axes[1].scatter(np.full(len(panel),k+offset),panel,color=COLORS[i],alpha=.42,s=9,marker='o' if j==0 else 's')
                axes[1].scatter(k+offset,np.nanmean(panel),color=COLORS[i],s=31,marker='o' if j==0 else 's',
                                label=f'{representation}, {fit.replace("_"," ")}' if k==0 else None)
    axes[1].set(ylabel='Amplitude RMSE (rad/s)',title='Ridge velocity readout',xticks=range(len(groups)),
                xticklabels=['Low','Slow-low','Overall'])
    axes[1].legend(loc='best',fontsize=7)
    metrics = csv_rows(run/'C/window_metrics.csv')
    widths = [100,200,400,600]
    for color,g in zip(COLORS,('low','high','slow','overall')):
        vals = np.array([by_person([r for r in metrics if r['model']==f'C{w}' and r['group']==g],'rmse') for w in widths]).T
        ribbons(axes[2],widths,100*(vals/vals[:,1:2]-1),color,g)
    axes[2].axhline(0,color='#B8BBC0',lw=.7)
    axes[2].set(xlabel='History (ms)',ylabel='RMSE change from 200 ms (%)',title='History by speed group',xticks=widths)
    axes[2].legend(loc='best',fontsize=7)
    save(fig,root,'stage5_features_history')


def gradient(run, root):
    fig, axes = plt.subplots(1,3,figsize=(10.1,3.0),layout='constrained')
    gradients = [r for r in csv_rows(run/'D/gradient.csv') if r['parameter_group']=='all']
    updates = [r for r in csv_rows(run/'D/update_projection.csv') if r['parameter_group']=='all']
    steps = CFG['diagnostic_steps']
    for color,model in zip(COLORS,('W200','M2')):
        vals = [by_person([r for r in gradients if r['model']==model and r['first']=='slow' and r['second']=='fast'
                          and int(r['step'])==s],'cosine') for s in steps]
        ribbons(axes[0],steps,np.array(vals).T,color,model)
    for color,clip in zip(COLORS,('1','5','none')):
        subset = [r for r in updates if r['model']=='W200' and r['clip']==clip and r['speed_group']=='slow']
        vals = [by_person([r for r in subset if int(r['step'])==s],'descent') for s in steps]
        ribbons(axes[1],steps,np.array(vals).T,color,clip)
    axes[0].axhline(0,color='#B8BBC0',lw=.7)
    axes[1].axhline(0,color='#B8BBC0',lw=.7)
    axes[0].set(xlabel='Training step',ylabel='Cosine',title='Slow–Fast gradient alignment')
    axes[1].set(xlabel='Training step',ylabel=r'$-g_\mathrm{Slow}^\top\Delta\theta$',title='W200 Adam update projection')
    endpoint = [r for r in csv_rows(run/'D/single_mixed.csv') if r['backbone']=='W200' and r['rule']=='endpoint' and r['metric']=='slow.rmse']
    gaps = np.array([by_person([r for r in endpoint if r['clip']==clip],'d_match') for clip in ('1','5','none')])
    for p in gaps.T:
        axes[2].plot(range(3),p,'o-',color='#A8ACB4',lw=.8,ms=3)
    axes[2].plot(range(3),np.nanmean(gaps,axis=1),'o-',color=COLORS[1],lw=1.7,ms=5)
    axes[2].axhline(0,color='#B8BBC0',lw=.7)
    axes[2].set(xticks=range(3),xticklabels=['1','5','None'],xlabel='Gradient clip',ylabel='Mixed − Single RMSE (rad/s)',title='Matched-exposure Slow endpoint')
    axes[0].legend(loc='best',fontsize=7)
    axes[1].legend(loc='best',fontsize=7,title='Clip')
    save(fig,root,'stage5_optimization')


def calibration_trace(run, root):
    fig, axes = plt.subplots(1,3,figsize=(11,3.1),layout='constrained')
    rows = csv_rows(run/'evaluation/calibration.csv')
    models = ('W200','M2','B5','B6')
    for color,model in zip(COLORS,models):
        vals = [(np.nanmean(by_person([r for r in rows if r['model']==model and r['rule']=='equal' and r['group']==str(i)],'actual')),
                 np.nanmean(by_person([r for r in rows if r['model']==model and r['rule']=='equal' and r['group']==str(i)],'predicted')))
                 for i in range(10)]
        axes[0].plot(*np.array(vals).T,'o-',color=color,label=model,markersize=3,lw=1.3)
    lo,hi = axes[0].get_xlim()
    axes[0].plot([max(lo,0),hi],[max(lo,0),hi],color='#ABACAF',ls='--',lw=.8)
    axes[0].set(xlabel='Actual mean |velocity| (rad/s)',ylabel='Predicted mean |velocity| (rad/s)',title='Training-decile calibration')
    axes[0].legend(loc='best',fontsize=7)
    ctx = prior.context(prior.M['spec'])
    _,valid,_ = prior.load(ctx,'P03')
    d = prior.combine(valid)
    for axis, trial in zip(axes[1:],('slow','fast')):
        at = d['trial']==trial
        t = d['time'][at]-d['time'][at][0]
        axis.plot(t,d['y'][at],color='#202128',lw=1.25,label='Actual')
        for color,model in zip(COLORS,models):
            if model in ('W200','M2'):
                folder = prior.archived(model,'P03',0)
                series = check_predictions(folder,d,legacy=model=='W200',original=True)
            else:
                folder = run/'fits'/model/'P03/seed_0'
                if not prior.completed(folder):
                    continue
                series = check_predictions(folder,d)
            axis.plot(t,series[at],color=color,lw=.85,alpha=.88,label=model)
        axis.set(xlabel='Validation time (s)',ylabel='Velocity (rad/s)',title=f'P03 seed 0 · {trial.title()}')
    axes[2].legend(loc='best',fontsize=7)
    save(fig,root,'stage5_calibration_sequences')


def figures(run):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.linewidth':.8,'legend.frameon':False})
    root = ROOT/'docs/report/figures'/run.name
    root.mkdir(parents=True,exist_ok=True)
    feature_window(run,root)
    gradient(run,root)
    calibration_trace(run,root)
