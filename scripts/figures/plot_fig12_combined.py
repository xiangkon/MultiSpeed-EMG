"""Reproduce the selected ULTra and BHaM panels with shared row labels."""
import csv
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from plot_fig12_prediction import ROOT, STYLE, INK, MODELS, Item, collect, draw, metrics


def selected(data, dataset, path, label):
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["selection"] == label
                and r.get("dataset", dataset).lower() == dataset]
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        r = group[0]
        d = data[dataset, r["subject"], r["speed"]]
        k = int(r["seed"])
        a = np.argmin(abs(d.t - float(r["start_s"])))
        b = a + int(r["samples"])
        np.testing.assert_allclose(d.t[[a,b-1]], [float(r["start_s"]),float(r["last_sample_s"])])
        e = metrics(d.y[a:b], d.pred[:,:,:,a:b])[0][k]
        assert [x["model"] for x in group] == list(MODELS)
        np.testing.assert_allclose(e[:,1], [float(x["mixed_rmse"]) for x in group], atol=1e-6)
        yield Item(d=d, i=a, j=b, k=k, e=e)


def transpose_panels(fig, parts):
    fig.set_size_inches(14.8, 12.6)
    grid = fig.add_gridspec(5, 4, left=.123, right=.99, bottom=.068, top=.894,
                            wspace=.095, hspace=.30)
    fig.texts[0].remove()
    ylabel, *models = fig.texts
    ylabel.set_position((.012, .481))
    fig.legends[0].set_bbox_to_anchor((.54,.973), transform=fig.transFigure)
    for col, label in enumerate(models):
        pos = grid[0,col].get_position(fig)
        label.set(position=((pos.x0+pos.x1)/2,.922), ha="center", fontsize=14)
        for row, part in enumerate(parts):
            ax = fig.axes[5*col+row]
            ax.set_position(grid[row,col].get_position(fig))
            ax.set_title("")
            ax.set_xlabel("")
            ax.tick_params(labelbottom=True, labelleft=col==0, pad=3)
            if col == 0:
                box = ax.get_position()
                fig.text(.096, (box.y0+box.y1)/2, part.d.v.title(), ha="right",
                         va="center", color=INK, weight="bold", fontsize=12)
    for first,last,title in [(0,2,"(a) ULTra"),(3,4,"(b) BHaM")]:
        y0, y1 = grid[last,0].get_position(fig).y0, grid[first,0].get_position(fig).y1
        fig.text(.034,(y0+y1)/2,title,rotation=90,ha="center",va="center",
                 weight="bold",fontsize=14,color=INK)
        fig.add_artist(Line2D([.047,.047],[y0,y1],transform=fig.transFigure,color="#AEC1CD",lw=1))
    fig.text(.556,.014,"Time (s)",ha="center",va="center",color=INK,fontsize=13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--transpose", action="store_true", help="Arrange speeds in rows and models in columns")
    args = parser.parse_args()
    out = args.out or ROOT/"figures"/("Figure12_transposed" if args.transpose else "Figure12_merged")
    if out.exists():
        parser.error("Choose a new output directory")
    data = collect()
    base = ROOT/"figures"
    parts = list(selected(data, "ultra", base/"Figure12_by_speed/Fig12_selection_results.csv", "rank_01"))
    parts.extend(selected(data, "bham", base/"Figure12_BHaM_review/Fig12b_selection.csv", "fast80_alt"))
    assert [p.d.v for p in parts] == ["slow","normal","fast","slow","fast"]
    plt.rcParams.update({**STYLE,"axes.grid":False,"path.simplify":False,"svg.fonttype":"none"})
    fig = draw("ultra", Item(parts=parts))
    if args.transpose:
        transpose_panels(fig, parts)
    else:
        original_layout(fig)
    fig.canvas.draw()
    out.mkdir(parents=True)
    for ext in ("png","svg"):
        fig.savefig(out/f"Fig12_prediction.{ext}",dpi=600,bbox_inches="tight",pad_inches=.045)
    plt.close(fig)


def original_layout(fig):
    fig.set_size_inches(18.4, 9.1)
    fig.subplots_adjust(left=.091, right=.99, top=.819, bottom=.08, wspace=.155)
    fig.texts[0].remove()
    ylabel,*models = fig.texts
    ylabel.set_position((.009,.4495))
    for m,t in enumerate(models):
        box = fig.axes[5*m].get_position()
        t.set_position((.069,(box.y0+box.y1)/2))
    fig.legends[0].set_bbox_to_anchor((.5,.97), transform=fig.transFigure)
    for start,end,title in [(0,2,"(a) ULTra"),(3,4,"(b) BHaM")]:
        x0,x1 = fig.axes[start].get_position().x0, fig.axes[end].get_position().x1
        fig.text((x0+x1)/2,.912,title,ha="center",va="center",weight="bold",fontsize=16,color=INK)
        fig.add_artist(Line2D([x0,x1],[.886,.886],transform=fig.transFigure,color="#AEC1CD",lw=1))


if __name__ == "__main__":
    main()
