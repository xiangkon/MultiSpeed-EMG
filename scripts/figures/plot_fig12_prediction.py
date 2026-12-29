"""Select paired held-out examples. Run in pt with the archived 5k runs and CUDA."""
import argparse
import csv
import gzip
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace as Item

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
import numpy as np
from scipy.signal import savgol_filter
import torch

from plot_style import STYLE
from plot_fig11_model_performance import ROOT, BH_RUN, MODELS, DATASETS
from src.gtca_baseline_statistics import ABLATION, SINGLES, ULTRA, SPEEDS, checked_csv, read_json, sha256
from src.gtca_shared_training import context, pool
from src.gtca_shared_evaluation import predict
from src.gtca_ablations import load, selected, network, protocol, location
from src.ultra_speed_decoding.gtca_interval_baselines import (
    CONVOLUTIONAL, baseline_sources, reference_metrics, _load as frozen_ultra)
from src.ultra_speed_decoding.raw_sat_study import array_hash
from src.bham_speed_decoding.study import model as bh_model
from src.k2muse_speed_decoding.training import predict as bh_predict
from src.preprocessing.ultra_motion_ranges import load_trial

ARCHIVE = ULTRA.parent.parent
RAW = ROOT/"datasets/ULTra-MoCap"
SEEDS = range(5)
COLORS = ("#9066B1", "#DB812D", "#427EBE", "#008F7B")
INK = "#20374A"
STEMS = {"ultra":"Fig12a_ULTra_prediction", "bham":"Fig12b_BHaM_prediction"}


def read_csv(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def ultra_archive():
    # Frozen baseline runs from Figure 11. Same-speed tests only for single fits.
    archive = {}
    sources = [(name, (ARCHIVE/f).parent/"test_predictions.csv.gz")
               for name, f in CONVOLUTIONAL.items()]
    sources += [("MLP", p) for p in baseline_sources(ARCHIVE) if p.name=="test_predictions.csv"]
    sources.append((MODELS[-1], ULTRA/"gtca/test_predictions.csv.gz"))
    for name, path in sources:
        grouped = defaultdict(list)
        for r in read_csv(path):
            v, c = r["test_speed"], r["condition"]
            if c != v and (c != "mixed" or name == MODELS[-1]):
                continue
            key = r["subject"], int(r["seed"]), v, name, c
            grouped[key].append([float(r[a]) for a in ("time_seconds","actual_rad_s","predicted_rad_s")])
        for key, values in grouped.items():
            if key in archive:
                raise ValueError(key)
            archive[key] = np.array(values).T
    with np.load(reference_metrics(ARCHIVE)["P05"].parent/"p05_predictions.npz") as z:
        for v, sl in zip(SPEEDS["ultra"], np.split(np.arange(len(z["time_s"])),
                                                   np.cumsum(z["lengths"])[:-1]), strict=True):
            for m, k, c in product(MODELS[:-1], SEEDS, [v,"mixed"]):
                archive["P05",k,v,m,c] = z["time_s"][sl], z["actual_rad_s"][sl], z[f"{m}_{c}_{k}"][sl]
    return archive


def verify(y, prediction, record, key):
    residual = np.asarray(prediction, float)-np.asarray(y, float)
    rmse = np.sqrt(np.mean(residual**2))
    if len(y) != int(record.get("windows", record.get("sample_count"))):
        raise ValueError(key)
    np.testing.assert_allclose(rmse, float(record["rmse"]), atol=1e-6, rtol=1e-6, err_msg=str(key))
    return np.asarray(prediction, float)


@torch.no_grad()
def collect():
    torch.set_num_threads(1)
    configs, sources, _ = protocol()
    audit = read_json(ABLATION/"evaluation.json")
    full = {(r["dataset"],r["subject"],int(r["seed"]),r["speed"]):r
            for r in checked_csv(ABLATION/"metrics.csv", audit["outputs"]["metrics.csv"])
            if r["group"]=="Full"}
    singles = read_json(SINGLES/"evaluation.json")
    bh_single = {(r["subject"],int(r["seed"]),r["speed"]):r
                 for r in checked_csv(SINGLES/"metrics.csv", singles["metrics"])}
    bh_base = {(r["subject"],int(r["seed"]),r["speed"],r["model"],r["condition"]):r
               for r in read_csv(BH_RUN/"metrics.csv")}
    us = {(r["subject"],int(r["seed"]),r["test_speed"]):r
          for r in read_csv(ULTRA/"gtca/subject_metrics.csv")
          if r["speed_bin"]=="all" and r["test_speed"]==r["condition"]}
    base = frozen_ultra(ARCHIVE)
    stored = ultra_archive()
    net = network("Full",[0.,0.],[1.,1.],1.).cuda().eval()
    result = {}
    for name, cfg in configs.items():
        ref, old, _, speeds = context(name)
        torch.use_deterministic_algorithms(name=="ultra")
        if name=="ultra":
            ds = read_json(old["dataset_manifest"])
            config = read_json(RAW/"dataset_config.json")
            motion = config["effective_motion"]
            if (motion["review_status"]!="confirmed" or
                    sorted(set(motion["subjects"])-set(config["excluded_subjects"])) != cfg["subjects"]
                    or cfg["subjects"] != [f"P{i:02}" for i in range(2,14)]
                    or ds["source_dataset_config_sha256"] != sha256(RAW/"dataset_config.json")):
                raise ValueError("Motion scope changed")
        elif ref != BH_RUN or len(cfg["subjects"])!=22:
            raise ValueError("BHaM cohort")
        for s in cfg["subjects"]:
            part = pool(name,old,cfg,s,["test"])["test"]
            if name=="bham":
                with np.load(ref/"fits"/s/"predictions.npz") as z:
                    bh = dict(z)
            for v in speeds:
                t,y = part[v]["time"],part[v]["y"]
                if array_hash(t,y)!=audit["test_samples"][f"{name}/{s}/{v}"]:
                    raise ValueError((s,v))
                np.testing.assert_allclose(np.diff(t),.02,atol=1e-6)
                if name=="bham":
                    np.testing.assert_array_equal(t,bh[v+"_time"])
                    np.testing.assert_array_equal(y,bh[v+"_y"])
                    split, = [r for r in old["splits"][s] if r["speed"]==v and r["split"]=="test"]
                else:
                    split = ds["scope"][s][v]["splits"]["test"]
                result[name,s,v] = Item(name=name,s=s,v=v,t=t,y=y.astype(float),split=split,
                                        pred=np.empty((5,4,2,len(t))))
            for k in SEEDS:
                path, _ = location(ABLATION,sources,name,s,k,"Full")
                z, _ = load(path,audit["checkpoints"][path.relative_to(ROOT).as_posix()])
                step,state,_ = selected(z,"Full")
                mixed = predict(net,state,part,speeds,1.,name)
                for v in speeds:
                    d = result[name,s,v]
                    key = s,k,v
                    record = full[name,s,k,v]
                    if step!=int(record["step"]):
                        raise ValueError(key)
                    d.pred[k,3,1] = verify(d.y,mixed[v],record,key)
                    if name=="bham":
                        rel = f"fits/{s}/gtca_{v}_{k}.pt"
                        saved,_ = load(SINGLES/rel,singles["hashes"][rel])
                        pred = bh_predict(saved,part,speed_order=speeds,factory=bh_model)[v]
                        d.pred[k,3,0] = verify(d.y,pred,bh_single[key],key)
                    for i,m in enumerate(MODELS):
                        for j,c in enumerate((v,"mixed")):
                            if i==3 and (j or name=="bham"):
                                continue
                            if name=="ultra":
                                clock,target,pred = stored[s,k,v,m,c]
                                np.testing.assert_allclose(clock,d.t,atol=1e-7,rtol=0)
                                np.testing.assert_allclose(target,d.y,atol=1e-7,rtol=0)
                                row = us[key] if i==3 else base[m][s,c,str(k),v]
                            else:
                                code = m.lower().replace("-","_")
                                pred = bh[f"{code}_{c}_{k}_{v}"]
                                row = bh_base[s,k,v,code,c]
                            d.pred[k,i,j] = verify(d.y,pred,row,(key,m,c))
            print(name,s,"verified",flush=True)
    if len(result)!=80:
        raise ValueError("Expected 80 participant-speed pairs")
    return result


def intervals(d):
    """Peak-to-peak and trough-to-trough windows stay inside the original test split."""
    r = d.split
    if d.name=="bham":
        if not r["start"]<=d.t[0]<d.t[-1]<r["end"]:
            raise ValueError("Outside held-out cycle")
        return [(0,len(d.t),0,"held-out interior",str(r["cycle"]),r["start"],r["end"])]
    bounds = np.array(r["cycle_boundaries_seconds"])
    first = r["total_complete_cycles"]-r["cycle_count"]+1
    trial = load_trial(RAW,d.s,f"{d.s}_ElbowFlexion_{d.v.title()}")
    # Use the project's angle smoothing only to identify phases, never on the traces.
    angle = savgol_filter(trial["angle"],21,3)
    peaks = []
    for a,b in zip(bounds[:-1],bounds[1:]):
        ix = np.flatnonzero((trial["time"]>=a)&(trial["time"]<b))
        peaks.append(trial["time"][ix[np.argmax(angle[ix])]])
    windows = []
    for phase, points in [("extension",bounds),("flexion",peaks)]:
        for i in range(len(points)-1):
            for n in range(1,min(3,len(points)-i-1)+1):
                cuts = np.array(points[i:i+n+1])
                if cuts[0]<d.t[0] or cuts[-1]>d.t[-1]:
                    continue
                ix = np.searchsorted(d.t,cuts-1e-8)
                if any(not (min(d.y[l:h])<-.3 and max(d.y[l:h])>.3)
                       for l,h in zip(ix[:-1],ix[1:])):
                    continue
                ids = "-".join(map(str,range(first+i,first+i+n+1)))
                windows.append((ix[0],ix[-1],n,phase,ids,cuts[0],cuts[-1]))
    if not windows:
        return [(0,len(d.t),0,"test interior",f"{first}-{r['total_complete_cycles']}",
                 bounds[0],bounds[-1])]
    longest = max(w[2] for w in windows)
    return [w for w in windows if w[2]==longest]


def metrics(y,pred):
    mse = np.mean((pred-y)**2,axis=-1)
    rmse = np.sqrt(mse)
    return rmse, 1-mse/y.var(), 100*(rmse[...,1]/rmse[...,0]-1)


def candidates(data, name):
    records = [d for d in data.values() if d.name==name]
    speeds = SPEEDS[name]
    centers = {}
    for v in speeds:
        # Participant-level full-test medians, after averaging over five seeds.
        ref = [metrics(d.y,d.pred) for d in records if d.v==v]
        centers[v] = tuple(np.median([a[j].mean(0) for a in ref],axis=0) for j in range(3))
    by_key = defaultdict(lambda: defaultdict(list))
    for d in records:
        windows = intervals(d)
        print(d.s,d.v,"complete cycles",windows[0][2],"windows",len(windows))
        for i,j,n,phase,ids,a,b in windows:
            y = d.y[i:j]
            if not np.isfinite(y).all() or np.ptp(y)<.5:
                raise ValueError("Invalid test reference")
            # Penalize abrupt jumps in the reference; never alter the recordings.
            jump = np.max(np.abs(np.diff(y)))/np.ptp(y)
            for k in SEEDS:
                errors,r2,inc = metrics(y,d.pred[k,:,:,i:j])
                gaps = 1-errors[3]/errors[:3]
                # Positive margins favour GTCA, especially vs the closest baseline.
                margins = np.r_[gaps.min(axis=0),inc[:3].min()/100,-abs(inc[3])/100]
                med,med_r2,med_inc = centers[d.v]
                dist = (np.abs(errors/med-1).mean()+.3*np.abs(r2-med_r2).mean()
                        +.25*np.abs(inc-med_inc).mean()/100)
                agree = np.mean(np.sign(inc)==np.sign(med_inc))
                # Operational definition of a clear change or close agreement: 5%.
                passed = margins >= [.05,.05,.05,-.05]
                score = (np.clip(margins,-.8,.8) @ [1.,1.5,1.2,1.6] + .12*passed.sum()
                         +.25*np.clip(gaps,-1,1).mean()+.14*np.clip(r2[3],-1,1).mean()
                         +.09*agree-.12*dist-2*max(0,jump-.18))
                by_key[d.s,k][d.v].append(Item(d=d,k=k,i=i,j=j,n=n,phase=phase,ids=ids,
                    a=a,b=b,e=errors,r2=r2,inc=inc,dist=dist,agree=agree,jump=jump,
                    margins=margins,passed=passed,score=score))
    weights = np.array([.6]+[.4/(len(speeds)-1)]*(len(speeds)-1))
    def group(key,typical):
        choice = [max(by_key[key][v],key=lambda z:-z.dist if typical else z.score) for v in speeds]
        return Item(key=key,parts=choice,complete=min(z.n for z in choice),
                    score=weights@[z.score for z in choice],distance=np.mean([z.dist for z in choice]))
    ranked = sorted([group(key,False) for key in by_key],key=lambda g:(-g.complete,-g.score,g.key))
    typical = min((group(key,True) for key in by_key),
                  key=lambda g:(-g.complete,g.distance,g.key))
    eligible = [key for key,items in by_key.items()
                if min(items[v][0].n for v in speeds)==ranked[0].complete]
    print(name,"max-coverage subject-seeds",len(eligible),"meeting all criteria at every speed",
          sum(all(any(z.passed.all() for z in by_key[key][v]) for v in speeds) for key in eligible))
    return {**{f"rank_{i:02}":g for i,g in enumerate(ranked[:5],1)},"median":typical}


def report(name, groups):
    print(name,"subject seed score median_distance")
    for label,g in groups.items():
        print(label,*g.key,round(g.score,4),round(g.distance,4))
    print("speed model single_RMSE mixed_RMSE increase(%) single_R2 mixed_R2")
    for z in groups["rank_01"].parts:
        print(z.d.v,z.phase,z.ids,z.d.t[z.i],z.d.t[z.j-1],"trend agreement",z.agree)
        for m,model in enumerate(MODELS):
            print(f"{z.d.v:7} {model:9}",*(f"{x:8.4f}" for x in (*z.e[m],z.inc[m],*z.r2[m])))
        print("5% GTCA single/mixed advantage, all baseline rises >=5%, GTCA gap <=5%:",
              (z.margins >= [.05,.05,.05,-.05]).tolist())
    print("Ranking prioritizes cycle coverage, then slow speed (60%), GTCA advantage,",
          "small GTCA gap and baseline deterioration. Median control minimizes distance",
          "to participant medians at matched coverage. No split stitching.",flush=True)


def csv_rows(name,groups):
    for label,g in groups.items():
        for z in g.parts:
            d = z.d
            for i,m in enumerate(MODELS):
                yield dict(dataset=DATASETS[name],selection=label,subject=d.s,seed=z.k,
                           speed=d.v,start_s=d.t[z.i],last_sample_s=d.t[z.j-1],
                           samples=z.j-z.i,cycle_phase=z.phase,cycle_ids=z.ids,
                           complete_cycles=z.n,boundary_start_s=z.a,boundary_end_s=z.b,
                           model=m,single_rmse=z.e[i,0],mixed_rmse=z.e[i,1],
                           relative_increase_pct=z.inc[i],single_r2=z.r2[i,0],mixed_r2=z.r2[i,1],
                           speed_score=z.score,group_score=g.score,median_distance=g.distance,
                           speed_median_distance=z.dist,trend_agreement=z.agree,
                           reference_max_jump_fraction=z.jump,gtca_single_advantage=z.passed[0],
                           gtca_mixed_advantage=z.passed[1],all_baselines_worse=z.passed[2],
                           gtca_close=z.passed[3])


def draw(name,g):
    # Inches, to keep the same plotting dimensions for both datasets.
    n = len(g.parts)
    left, right, width, gap = 2.22, .22, 3.76, .49
    w = left+right+n*width+(n-1)*gap
    fig,axes = plt.subplots(4,n,figsize=(w,8.45),sharex="col",sharey="col")
    fig.subplots_adjust(left=left/w,right=1-right/w,top=.85,bottom=.088,
                        hspace=.105,wspace=gap/width)
    fig.text(.20/w,.945,DATASETS[name],fontsize=17,weight="bold",color=INK,va="center")
    fig.text(.26/w,.469,"Angular velocity (rad/s)",fontsize=13.5,color=INK,
             rotation=90,va="center",ha="center")
    for m,(model,c) in enumerate(zip(MODELS,COLORS)):
        pos = axes[m,0].get_position()
        fig.text(1.59/w,(pos.y0+pos.y1)/2,model,ha="right",va="center",color=c,
                 fontsize=12.4,weight="bold" if m==3 else "normal")
    for col,z in enumerate(g.parts):
        d = z.d
        sl = slice(z.i,z.j)
        x = d.t[sl]-d.t[z.i]
        y = d.y[sl]
        pred = d.pred[z.k,:,1,sl]
        lo,hi = min(y.min(),pred.min()),max(y.max(),pred.max())
        span = hi-lo
        axes[0,col].set_title(d.v.title(),pad=9,fontsize=14,weight="bold")
        axes[-1,col].set_xlabel("Time (s)",fontsize=12,labelpad=5)
        axes[0,col].set(xlim=(0,x[-1]),ylim=(lo-.09*span,hi+.34*span))
        axes[0,col].yaxis.set_major_locator(plt.MaxNLocator(nbins=4,integer=True))
        axes[0,col].xaxis.set_major_locator(plt.MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
        for m,c in enumerate(COLORS):
            ax = axes[m,col]
            ax.set_facecolor("#EFF9F7" if m==3 else "white")
            ax.grid(axis="x",color="#E0E8ED",lw=.65)
            ax.axhline(0,color="#B5C4CE",lw=.75,zorder=1)
            ax.fill_between(x,pred[m],y,color=c,alpha=.24,lw=0)
            ax.plot(x,pred[m],color=c,lw=1.45)
            ax.plot(x,y,ls=(0,(4,2)),color=INK,lw=1.55)
            rmse = np.sqrt(np.mean((y-pred[m])**2))
            np.testing.assert_allclose(rmse,z.e[m,1])
            ax.text(.976,.945,f"RMSE = {rmse:.2f} rad/s",color=c,weight="bold",
                    ha="right",va="top",transform=ax.transAxes,fontsize=10.2)
            ax.tick_params(labelsize=10, pad=4)
    handles = [Line2D([],[],color=INK,ls=(0,(4,2)),lw=1.7),
               tuple(Line2D([],[],color=c,lw=2.5) for c in COLORS),
               tuple(Patch(fc=c,alpha=.24) for c in COLORS)]
    fig.legend(handles,["Reference","Prediction","Absolute error"],ncol=3,
               handler_map={tuple:HandlerTuple(ndivide=None,pad=.04)},loc="center",
               bbox_to_anchor=(.55,.945),frameon=False,fontsize=12,handlelength=3.3,columnspacing=2)
    fig.canvas.draw()
    for ax in axes.flat:
        box = ax.get_tightbbox(fig.canvas.get_renderer())
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError("Axis outside figure")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"figures/Figure12")
    out = parser.parse_args().out
    if out.exists():
        parser.error("Choose a new output directory")
    data = collect()
    results = {k:candidates(data,k) for k in DATASETS}
    dest = out/"Fig12_candidates"
    dest.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({**STYLE,"axes.grid":False,"path.simplify":False,
                         "svg.hashsalt":"Fig12","svg.fonttype":"none","pdf.fonttype":42})
    rows = []
    for name,groups in results.items():
        report(name,groups)
        rows.extend(csv_rows(name,groups))
        for label,g in groups.items():
            fig = draw(name,g)
            stem = STEMS[name]
            if label=="rank_01":
                for ext in ("png","svg","pdf"):
                    fig.savefig(out/f"{stem}.{ext}",dpi=600)
                fig.savefig(out/f"{stem}_preview.png",dpi=150)
            s,k = g.key
            fig.savefig(dest/f"{DATASETS[name]}_{label}_{s}_seed{k}.png",dpi=100)
            plt.close(fig)
    with (out/"Fig12_selection_results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
