"""Figure 12 follow-up: rank held-out mixed predictions independently by speed."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_fig12_prediction import (ROOT, SEEDS, MODELS, DATASETS, SPEEDS, STEMS,
                                   STYLE, Item, collect, intervals, metrics, draw)

# Secondary illustration: allow at most 20% higher RMSE and 0.04 lower R²
# than the primary choice, then maximize the margin to the best baseline.
MAX_FACTOR, R2_GAP = 1.20, .04


def select(data, name, speed):
    cases = []
    for (dataset, subject, v), d in data.items():
        if (dataset,v) != (name,speed):
            continue
        for i,j,n,phase,ids,a,b in intervals(d):
            y = d.y[i:j]
            e,r2,inc = metrics(y,d.pred[:,:,:,i:j])
            for k in SEEDS:
                err = e[k,:,1]
                cases.append(Item(d=d,k=k,i=i,j=j,n=n,phase=phase,ids=ids,a=a,b=b,
                                  e=e[k],r2=r2[k],inc=inc[k],gt=err[-1],fit=r2[k,-1,1],
                                  margin=1-err[-1]/err[:3].min()))
    # Never borrow training/validation cycles. BHaM has only one test cycle.
    eligible = [z for z in cases if name=="bham" or z.n==3]
    ranked = sorted((z for z in eligible if z.margin>0),key=lambda z:(z.gt,-z.fit,-z.margin))
    if len(ranked)<5:
        raise ValueError((name,speed,len(ranked)))
    first = ranked[0]
    close = [z for z in ranked if z.gt<=first.gt*MAX_FACTOR and z.fit>=first.fit-R2_GAP]
    choice = {f"rank_{i:02}":z for i,z in enumerate(ranked[:5],1)}
    choice["contrast"] = max(close,key=lambda z:z.margin)
    print(name,speed,"screened",len(cases),"eligible",len(eligible),"GTCA best",len(ranked))
    print("choice subject seed first last | MLP CNN CNN-LSTM GTCA | R2_GTCA margin_pct")
    for label in ("rank_01","contrast"):
        z = choice[label]
        print(label,z.d.s,z.k,z.d.t[z.i],z.d.t[z.j-1],*map(lambda v:f"{v:.4f}",z.e[:,1]),
              f"{z.fit:.4f} {100*z.margin:.2f}",flush=True)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"figures/Figure12_by_speed")
    out = parser.parse_args().out
    if out.exists():
        parser.error("Choose a new output directory")
    data = collect()
    selections = {name:[select(data,name,v) for v in SPEEDS[name]] for name in DATASETS}
    dest = out/"Fig12_candidates"
    dest.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({**STYLE,"axes.grid":False,"path.simplify":False,
                         "svg.hashsalt":"Fig12_by_speed","svg.fonttype":"none","pdf.fonttype":42})
    rows = []
    for name,columns in selections.items():
        for label in columns[0]:
            parts = [col[label] for col in columns]
            fig = draw(name,Item(parts=parts))
            stem = STEMS[name]
            if label=="rank_01":
                for ext in ("png","svg","pdf"):
                    fig.savefig(out/f"{stem}.{ext}",dpi=600)
                fig.savefig(out/f"{stem}_preview.png",dpi=150)
            fig.savefig(dest/f"{DATASETS[name]}_{label}.png",dpi=105)
            plt.close(fig)
            for z in parts:
                d = z.d
                for m,model in enumerate(MODELS):
                    rows.append(dict(dataset=DATASETS[name],selection=label,subject=d.s,seed=z.k,
                                     speed=d.v,start_s=d.t[z.i],last_sample_s=d.t[z.j-1],
                                     samples=z.j-z.i,cycle_phase=z.phase,cycle_ids=z.ids,
                                     complete_cycles=z.n,boundary_start_s=z.a,boundary_end_s=z.b,
                                     model=model,single_rmse=z.e[m,0],mixed_rmse=z.e[m,1],
                                     relative_increase_pct=z.inc[m],single_r2=z.r2[m,0],
                                     mixed_r2=z.r2[m,1],gtca_rmse=z.gt,
                                     gtca_reduction_vs_best_baseline_pct=100*z.margin))
    with (out/"Fig12_selection_results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
