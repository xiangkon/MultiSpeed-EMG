"""Visual summary and within-model comparisons for the paired decoding study."""
import numpy as np

from .evaluation import Analysis, LABELS, NAMES, _interval, _p, _sign_flip, _table, holm


def _comparison(a):
    single = a.single.mean(0)
    mixed = a.mixed.mean(0)
    # Positive contrasts support excess slow-speed error. Ratios use group means.
    deltas = a.mixed[:, :, 0] - 1.1*a.single[:, :, 0]
    p = holm([_sign_flip(v)[0] for v in deltas.T])
    rates = 100*(a.mixed[a.draws].mean(1) / a.single[a.draws].mean(1) - 1)
    slow = []
    for m, name in enumerate(NAMES):
        def comparison(i):
            point = a.group[m, 0] - a.group[m, i]
            lo, hi = np.quantile(rates[:, m, 0]-rates[:, m, i], [.025, .975])
            return f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]'
        slow.append([name, f'{single[m,0]:.3f} → {mixed[m,0]:.3f}', f'{a.group[m,0]:+.2f}%',
                     _p(p[m]), comparison(1), comparison(2)])
    exceed = [name for m, name in enumerate(NAMES[1:], 1) if not a.within[m,0]]
    supported = [name for m, name in enumerate(NAMES[1:], 1) if p[m] < .05]
    at_risk = ('、'.join(exceed)+' 的慢速组均值增幅超过 10%。' if exceed else
               '三个基线的慢速组均值增幅均未超过 10%。')
    threshold = ('、'.join(supported)+' 通过超过 10% 的单侧检验。' if supported else
                 '校正后，三个基线均缺乏慢速增幅超过 10% 的充分证据。')
    widest = [name for m,name in enumerate(NAMES) if a.group[m].argmax()==0]
    slowest = ('、'.join(widest)+' 的三档增幅以慢速最大。' if widest else '四个模型的最大增幅均出现在常速或快速。')
    tail = _table(['模型', '慢速单训 → 混训 RMSE', '慢速增幅', '超过 10% 的 Holm p',
                   '慢速 − 常速 [95% CI]', '慢速 − 快速 [95% CI]'], slow)
    ranks = []
    for s, label in enumerate(LABELS):
        best = np.argmin(mixed[1:,s])+1
        comp = a.tests['mixed',s,'rmse',best]
        ranks.append([label, f'{mixed[0,s]:.3f}', NAMES[best], f'{mixed[best,s]:.3f}',
                      f'{comp["mean"]:+.3f}', f'{comp["positive"]}/{a.n}', _p(comp['p_holm'])])
    return '\n\n'.join([
        '## 慢速误差是否增加过多',
        at_risk + threshold + slowest,
        tail,
        'RMSE 单位为 rad/s，最后两列是组均值增幅之差，单位为百分点。正值表示慢速代价更大。'
        '置信区间按同一批受试者配对重采样。10% 是沿用 ULTra 的研究阈值。作为补充检验，'
        '对每人的慢速混训 RMSE 减去同速单训 RMSE 的 1.10 倍，以均值大于零为备择做精确符号翻转，'
        '在四个模型内做 Holm 校正，假设边界零假设下差值关于零对称。',
        '## GTCA-Net 与各档混训误差最低的基线',
        _table(['测试速度', 'GTCA-Net', '最低误差基线', '基线 RMSE', '基线 − GTCA-Net',
                'GTCA-Net 误差更低', '单侧 Holm p'], ranks),
        '以三种基线中组均值 RMSE 最低者作描述性参照，差值单位为 rad/s。'
        '校正结果来自该速度下全部 9 项混训精度比较。样本内排名与逐人配对检验分别报告。'
    ])


def _figure(a, seed_count, dest, subtitle=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    colors = ('#006F67','#BF551D','#4259A7','#88548B')
    ink = '#172F43'
    labels = ('Slow', 'Normal', 'Fast')
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), dpi=180)
    fig.subplots_adjust(left=.064, right=.985, top=.745, bottom=.195, wspace=.32)
    fig.text(.025,.932,'K2MUSE    /    Right knee angular velocity'+subtitle,fontsize=15,color=ink,weight='bold')
    fig.text(.98,.938,f'Trial 01     ·     {a.n} participants     ·     {seed_count} seed'+('s' if seed_count>1 else ''),
             ha='right',fontsize=10,color='#516B80')
    fig.legend([Line2D([],[],color=c,marker='o',lw=2) for c in colors], NAMES,
               ncols=4, frameon=False, loc='upper center', bbox_to_anchor=(.5,.916), fontsize=10)
    for k,ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DDE6EC',linewidth=.7)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#B5C5D1')
        ax.tick_params(colors='#344E63',labelsize=9,length=3)
        ax.set_title(('A    Slow-speed RMSE','B    Relative RMSE change','C    Mixed-training RMSE')[k],
                     loc='left', color=ink, weight='bold', fontsize=11.5, pad=12)
        if k==0:
            ax.set(xticks=[0,1], xticklabels=['Single speed','Mixed'],xlim=(-.13,1.13))
        else:
            ax.set(xticks=np.arange(3), xticklabels=labels,xlim=(-.45,2.45))
        ax.set_ylabel(('RMSE (rad/s)', 'Mixed vs. single speed', 'RMSE (rad/s)')[k],color=ink,fontsize=9.5)
    for j,c in enumerate(colors):
        avg = [a.single[:,j,0].mean(),a.mixed[:,j,0].mean()]
        axes[0].plot([0,1],avg,marker='o',color=c,ms=6,mec='white',mew=.8,lw=2.3,alpha=.94)
        for i in range(3):
            for k in (1,2):
                x = i+(j-1.5)*.17
                mix = a.mixed[:,j,i]
                val = a.group[j,i] if k==1 else mix.mean()
                low, high = _interval(mix,a.draws,a.single[:,j,i] if k==1 else None)
                axes[k].vlines(x,low,high,color=c,lw=1.6)
                axes[k].hlines([low,high],x-.032,x+.032,color=c,lw=1.2)
                axes[k].scatter(x,val,s=40,color=c,edgecolors='white',lw=.7,zorder=3)
    axes[1].axhline(0,c='#698298',lw=.8)
    axes[1].axhline(10,c='#7C4B20',ls='--',lw=1.2)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    axes[1].margins(y=.11)
    axes[0].margins(y=.15)
    axes[2].set_ylim(bottom=0)
    fig.text(.025,.049,'Points show participant means. Relative changes use ratios of means. Whiskers show paired 95% bootstrap intervals. The dashed line marks 10%.',
             fontsize=9,color='#41596C')
    fig.savefig(dest,format='png')
    plt.close(fig)


def overview(means, seed_count, file, subtitle=''):
    analysis = Analysis(means)
    _figure(analysis, seed_count, file, subtitle)
    return _comparison(analysis)


def plot_input_comparison(five_run, two_run, target):
    """Show mixed RMSE changes and paired differences in absolute increments."""
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .paired_inputs import _aligned, _comparisons
    from .evaluation import BOOTSTRAP_SEED, RESAMPLES

    five, two = _aligned(five_run, two_run)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(five), size=(RESAMPLES,len(five)))
    ix = np.arange(3)
    x, y = five[:, :, -1, :, 0], two[:, :, -1, :, 0]
    mixed = _comparisons(x, y, draws, percent=True)
    penalty = _comparisons(x-five[:, :, ix, ix, 0], y-two[:, :, ix, ix, 0], draws)
    ink, soft, pale = '#192F40', '#496476', '#EDF3F6'
    colors = ['#006F67', '#BF551D', '#4259A7', '#88548B']
    labels = ('Slow', 'Normal', 'Fast')
    fig, axes = plt.subplots(1,2,figsize=(12,6.9),dpi=175)
    fig.subplots_adjust(left=.207,right=.917,top=.788,bottom=.162,wspace=.36)
    fig.text(.032,.939,'K2MUSE    /    Expanded five-channel vs. original two-channel models',weight='bold',fontsize=15,color=ink)
    fig.text(.032,.889,'Right knee angular velocity     ·     19 participants     ·     5 seeds     ·     Matched test windows',fontsize=10,color=soft)
    for j,(rows,metric,ci,title,axis) in enumerate((
            (mixed,'percent','percent_ci','A    Mixed-training RMSE','Relative change (%)'),
            (penalty,'diff','ci','B    Mixed minus single RMSE','Difference in increments (rad/s)'))):
        ax=axes[j]
        limits = np.array([r[ci] for r in rows])
        lo,hi=min(limits.min(),0),max(limits.max(),0)
        span=hi-lo
        ax.set_xlim(lo-.045*span,hi+.045*span)
        ax.set_ylim(13.45,-.9)
        ax.set_yticks([])
        ax.tick_params(axis='x',colors=soft,length=3,labelsize=9)
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#B8C9D3')
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#DFE8ED',lw=.75)
        ax.axvline(0,color='#314C61',ls='--',lw=1.2,zorder=1)
        ax.set_title(title,color=ink,fontsize=11.5,weight='bold',loc='left',pad=12)
        ax.set_xlabel(axis,fontsize=10,color=ink)
        for s,speed in enumerate(labels):
            if s==1:
                ax.axhspan(4.1,8.9,color=pale,lw=0,zorder=-2)
            if not j:
                ax.text(-.54,5*s+1.5,speed,va='center',ha='left',transform=ax.get_yaxis_transform(),
                        color=ink,weight='bold',size=10.5)
            for m,name in enumerate(NAMES):
                pos=5*s+m
                row=rows[3*m+s]
                if not j:
                    ax.text(-.035,pos,name,va='center',ha='right',transform=ax.get_yaxis_transform(),
                            color=colors[m],fontsize=10,weight='bold' if m==0 else 'normal')
                low,high=row[ci]
                value=row[metric]
                ax.hlines(pos,low,high,lw=1.75,color=colors[m])
                ax.vlines([low,high],pos-.11,pos+.11,color=colors[m],lw=1.1)
                ax.scatter(value,pos,facecolors=colors[m] if row['holm']<.05 else 'white',
                           edgecolors=colors[m],s=39,linewidths=1.45,zorder=3)
                label=f'{value:+.1f}%' if not j else f'{value:+.3f}'
                ax.text(1.025,pos,label,ha='left',va='center',transform=ax.get_yaxis_transform(),
                        fontsize=9.3,color=ink)
    fig.text(.032,.052,'Negative values favor the expanded five-channel model. Lines show paired 95% bootstrap intervals. Filled markers indicate Holm-adjusted p < 0.05.',
             fontsize=9.2,color=soft)
    with Path(target).open('xb') as out:
        fig.savefig(out,format='png')
    plt.close(fig)
