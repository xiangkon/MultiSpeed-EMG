"""Plot paired trade-offs and preselected complete P02 test segments from saved results."""
import argparse
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .stage4 import ROOT, DEST, V, PEOPLE

BLUE,TEAL,GREY = '#46689b','#008079','#596372'
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':7.5,'axes.spines.right':False,
                     'axes.spines.top':False,'axes.linewidth':.6,'axes.labelcolor':'#253348',
                     'axes.edgecolor':'#697587','xtick.color':'#35445a','ytick.color':'#35445a',
                     'legend.frameon':False,'lines.linewidth':1.2,'axes.titlelocation':'left',
                     'axes.titlesize':8.5,'axes.titlepad':8,'axes.unicode_minus':False})


def export(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=400,facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    root = DEST/parser.parse_args().run/'V'
    out = ROOT/'docs/report/figures/scale_stage4'
    out.mkdir(parents=True,exist_ok=True)
    with (root/'evaluation/means.csv').open(encoding='utf-8-sig') as f:
        rows = {(r['model'],r['table'],r['metric']):r for r in csv.DictReader(f)}
    def value(n,k,kind='metrics',p='value'):
        return float(rows[n,kind,k][p])
    models = ['V0','V1']
    legend = [Line2D([],[],marker=m,color=c,label=n) for m,c,n in [('o',BLUE,'W200'),('s',TEAL,'M2+L4')]]
    people = PEOPLE+[p for p in V['subjects'] if p not in PEOPLE]
    fig,axes = plt.subplots(1,4,figsize=(7.2,3.42),sharey=True)
    fig.subplots_adjust(left=.083,right=.975,wspace=.22,top=.84,bottom=.19)
    for i,(ax,key,title) in enumerate(zip(axes,['slow.rmse','low.nrmse','low.rje','high.rmse'],
            ['Slow RMSE','低速 NRMSE','低速相对 $J_e$','高速 RMSE'])):
        vals = np.array([[value(n,key,p=p) for p in people] for n in models])
        d = 100*(vals[1]-vals[0])/vals[0]
        y = np.arange(11)
        ax.axhspan(5.5,10.5,color='#f0f5f6')
        ax.axvline(0,color=GREY,lw=.8)
        if i==3:
            ax.axvline(5,color='#ad633b',ls='--',lw=.8)
        ax.hlines(y,0,d,lw=1,color='#a9b8bf')
        for ids,marker,c in [(slice(6),'o',BLUE),(slice(6,None),'s',TEAL)]:
            ax.scatter(d[ids],y[ids],s=15,marker=marker,c=c,zorder=3)
        ax.set_title('abcd'[i]+'   '+title)
        ax.set_yticks(y,people)
        ax.set_ylim(10.6,-.6)
        ax.tick_params(length=2)
        ax.margins(x=.16)
    fig.text(.5,.065,'逐人相对变化 (%)     负值表示 M2+L4 误差较低',ha='center')
    fig.text(.085,.945,'开发组 6 人',color=BLUE)
    fig.text(.29,.945,'新确认组 5 人（浅色区）',color=TEAL)
    fig.text(.965,.945,'虚线标出高速组均值增幅上限 +5%',color='#9c5230',ha='right')
    export(fig,out,'paired')
    fig,axes = plt.subplots(2,2,figsize=(7.2,5.25))
    fig.subplots_adjust(top=.86,bottom=.106,left=.105,right=.97,wspace=.31,hspace=.51)
    fig.legend(handles=legend,loc='upper center',ncol=2)
    for i,ax in enumerate(axes[0]):
        key = ['rmse','nrmse'][i]
        for j,n in enumerate(models):
            v = [value(n,g+'.'+key) for g in ['low','medium','high']]
            ax.plot(np.arange(3),v,marker=['o','s'][j],ms=4,color=[BLUE,TEAL][j])
        ax.set_xticks(range(3),['低速','中速','高速'])
        ax.set_ylim(bottom=0)
        ax.set_title(['a   绝对误差','b   相对误差'][i])
        ax.set_ylabel(['RMSE (rad/s)','NRMSE'][i])
    ax = axes[1,0]
    for n,j in zip(models,[0,1]):
        x,y = [[value(n,str(b)+'.'+k,'calibration') for b in range(10)] for k in ('actual','predicted')]
        ax.plot(x,y,marker=['o','s'][j],ms=3,color=[BLUE,TEAL][j])
    ax.plot([0,max(x)],[0,max(x)],ls='--',color=GREY,lw=.8)
    ax.set_title('c   幅值分箱校准')
    ax.set_xlabel('真实幅值 (rad/s)')
    ax.set_ylabel('预测幅值 (rad/s)')
    ax = axes[1,1]
    for j,n in enumerate(models):
        ax.bar(np.arange(3)+(j-.5)*.36,[value(n,'low.'+k) for k in ['over','under','direction']],
               width=.34,color=[BLUE,TEAL][j])
    ax.set_xticks(np.arange(3),['幅值高估','幅值低估','方向反转'])
    ax.set_title('d   低速均方误差分解')
    ax.set_ylabel('MSE (rad/s)²')
    export(fig,out,'errors')
    d = dict(np.load(root/'test_predictions/P02.npz'))
    fig,axes = plt.subplots(2,1,figsize=(7.2,4.1))
    fig.subplots_adjust(top=.82,bottom=.13,left=.1,right=.97,hspace=.57)
    for i,(ax,t) in enumerate(zip(axes,['slow','fast'])):
        at = d['trial']==t
        times = d['time'][at]
        for key,c,l in [('y','#20262c','真实角速度'),('V0_0',BLUE,'W200'),('V1_0',TEAL,'M2+L4')]:
            ax.plot(times,d[key][at],color=c,lw=1.1 if key=='y' else .85,label=l)
        ax.set_title('ab'[i]+'   '+t.title())
        ax.set_ylabel('角速度 (rad/s)')
        ax.set_xlabel('原试次时间 (s)')
        ax.set_xlim(times[0],times[-1])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3)
    export(fig,out,'P02')


if __name__=='__main__':
    main()
