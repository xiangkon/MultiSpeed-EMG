"""BHaM follow-up: full held-out prediction support vs exploratory 80% windows."""
import csv
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_fig12_prediction import ROOT, SEEDS, MODELS, STYLE, collect, draw, metrics, Item


def screen(data, speed, fraction):
    best = {}
    for (name,s,v),d in data.items():
        if name != "bham" or v != speed:
            continue
        n = len(d.y)
        length = int(fraction*n)
        for i in range(n-length+1):
            j = i+length
            y = d.y[i:j]
            # Keep both directions and at least 85% of each signed peak.
            if min(y) > .85*min(d.y) or max(y) < .85*max(d.y):
                continue
            e,r,delta = metrics(y,d.pred[:,:,:,i:j])
            for k in SEEDS:
                gain = 1-e[k,3,1]/min(e[k,:3,1])
                if gain <= 0:
                    continue
                residual = d.pred[k,3,1,i:j]-y
                peak = np.max(np.abs(residual))
                diff_sd = np.std(np.diff(residual))
                # R2 first, penalize sharp residual changes and large local errors.
                score = r[k,3,1]-.05*peak-.25*diff_sd
                if s not in best or score > best[s].score:
                    best[s] = Item(d=d,k=k,i=i,j=j,e=e[k],r=r[k],delta=delta[k],
                                   gain=gain,peak=peak,diff_sd=diff_sd,score=score)
    return sorted(best.values(),key=lambda x:-x.score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure12_BHaM_review")
    out = parser.parse_args().out
    if out.exists():
        parser.error("Use a new output directory")
    data = collect()
    slow = screen(data,"slow",1.)[0]
    full = screen(data,"fast",1.)
    local = screen(data,"fast",.80)
    plt.rcParams.update({**STYLE,"axes.grid":False,"path.simplify":False,
                         "svg.hashsalt":"Fig12_BHaM_review","svg.fonttype":"none","pdf.fonttype":42})
    out.mkdir(parents=True)
    rows = []
    for label,fast in [("full",full[0]),("fast80",local[0]),("fast80_alt",local[1])]:
        group = Item(parts=[slow,fast])
        fig = draw("bham",group)
        stem = f"Fig12b_BHaM_{label}"
        for ext in ("png","svg","pdf"):
            fig.savefig(out/f"{stem}.{ext}",dpi=600)
        fig.savefig(out/f"{stem}_preview.png",dpi=140)
        plt.close(fig)
        for z in group.parts:
            d = z.d
            print(label,d.v,d.s,z.k,d.t[z.i],d.t[z.j-1],z.e[:,1],z.r[:,1],z.gain,z.peak)
            for m,model in enumerate(MODELS):
                rows.append(dict(selection=label,subject=d.s,speed=d.v,seed=z.k,cycle=d.split["cycle"],
                                 start_s=d.t[z.i],last_sample_s=d.t[z.j-1],samples=z.j-z.i,
                                 available_samples=len(d.t),full_start_s=d.t[0],full_end_s=d.t[-1],
                                 model=model,single_rmse=z.e[m,0],mixed_rmse=z.e[m,1],
                                 single_r2=z.r[m,0],mixed_r2=z.r[m,1],increase_pct=z.delta[m],
                                 gtca_vs_best_pct=100*z.gain,gtca_peak_abs_error=z.peak,
                                 gtca_diff_sd=z.diff_sd,score=z.score))
    with (out/"Fig12b_selection.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
