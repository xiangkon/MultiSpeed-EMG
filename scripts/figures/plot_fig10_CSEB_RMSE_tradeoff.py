"""Figure 10. Compare A5 (MSE) with Full (CSEB) on the Figure 9 test sets."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.legend_handler import HandlerBase
import numpy as np

from plot_style import STYLE
from plot_fig09_RMSE_increase_MSE import ROOT, RUN, INK, LINE, GRID, COLORS
from src.gtca_baseline_statistics import SPEEDS, matrices

STEM = "Fig10_CSEB_RMSE_tradeoff"
PANELS = {"ultra": "(a)  ULTra", "bham": "(b)  BHaM"}
LOSSES = ("MSE", "CSEB Loss")
SIZE = (14.08, 5.5)
POINTS = (.315, .685)
ARROWS = (.087, .913)
LW, MS, CAP = 2.6, 7.0, .016
DASH = (0, (3.5, 3))
LABEL_SIZE, RANGE_SIZE = 11.7, 11.6
WHITE = dict(fc="white", ec="none", pad=1.1)


def measurements(dataset):
    # The project loader checks test sample alignment, participant coverage and
    # seeds 0..4, then averages seeds within each participant and speed.
    subjects, scores = matrices(dataset, RUN)
    single, mse = scores["A5"]
    paired, cseb = scores["Full"]
    np.testing.assert_array_equal(single, paired)
    ref, a5, full = (block[:, :, 0].mean(axis=0) for block in (single, mse, cseb))
    increases = 100 * (np.vstack([a5, full]) - ref) / ref
    spans = np.ptp(increases, axis=1)
    if spans[0] <= 0:
        raise ValueError("Range reduction requires a positive MSE range")
    reduction = 100 * (spans[0] - spans[1]) / spans[0]
    print(f"\n{dataset} n={len(subjects)} | group RMSE (rad/s) and relative increases")
    print("speed       single        A5       Full        MSE          CSEB Loss")
    for i, speed in enumerate(SPEEDS[dataset]):
        u, v = increases[:, i]
        print(f"{speed:7} {ref[i]:10.7f} {a5[i]:10.7f} {full[i]:10.7f}  "
              f"{u:6.2f}% ({u:.8f})   {v:6.2f}% ({v:.8f})")
    for name, span in zip(LOSSES, spans):
        print(f"{name} range: {span:.2f} pp ({span:.9f} pp)")
    print(f"Range reduction: {reduction:.2f}% ({reduction:.9f}%)")
    return increases, spans, reduction


def range_marker(ax, side, values, span):
    x, end = ARROWS[side], POINTS[side]
    low, high = values.min(), values.max()
    for level in (low, high):
        ax.plot([end, x], [level]*2, color=LINE, lw=1.05, ls=DASH, zorder=2)
        ax.plot([x-CAP, x+CAP], [level]*2, color=LINE, lw=1.25, zorder=3)
    ax.add_patch(FancyArrowPatch((x, low), (x, high), arrowstyle="<|-|>",
                 mutation_scale=11.5, lw=1.25, color=LINE, shrinkA=0, shrinkB=0, zorder=3))
    ax.text(x, high+.41, f"{span:.2f} pp", ha="center", va="bottom", color=INK,
            fontsize=RANGE_SIZE, weight="bold", bbox=WHITE, zorder=5)


def slope(ax, dataset, speed, y):
    color = COLORS[speed]
    ax.plot(POINTS, y, lw=LW, color=color, zorder=3)
    for side, (x, value) in enumerate(zip(POINTS, y)):
        sign = 2*side-1
        # Move text only. The two nearby ULTra endpoints keep their exact values.
        shift = 0
        if dataset == "ultra" and side:
            shift = {"normal": -.43, "fast": .83, "slow": -.62}[speed]
        close_pair = dataset == "ultra" and side and speed in ("normal", "fast")
        ax.plot(x, value, "o", color=color, ms=4.5 if close_pair else MS,
                mec="white", mew=.7, zorder=5)
        offset = .056 if shift else .029
        if shift:
            ax.plot([x+.009, x+.043, x+offset-.006], [value, value+shift, value+shift],
                    lw=1, color=color, zorder=4)
        ax.text(x+sign*offset, value+shift, f"{value:.2f}%", color=color,
                ha="left" if side else "right", va="center", weight="bold",
                fontsize=LABEL_SIZE, bbox=WHITE, zorder=5)


class RangeKey(HandlerBase):
    def create_artists(self, legend, handle, xd, yd, width, height, fontsize, trans):
        x = width/2-xd
        lo, hi = -yd-height*.2, -yd+height*1.2
        arrow = FancyArrowPatch((x, lo), (x, hi), arrowstyle="<|-|>", mutation_scale=8,
                                 lw=1.1, color=LINE, shrinkA=0, shrinkB=0, transform=trans)
        return [arrow, *(Line2D([x-4, x+4], [y, y], color=LINE, lw=1, transform=trans)
                         for y in (lo, hi))]


def draw(data):
    fig, axes = plt.subplots(1, 2, figsize=SIZE, dpi=150)
    fig.subplots_adjust(left=.069, right=.982, bottom=.122, top=.756, wspace=.137)
    for ax, (key, title) in zip(axes, PANELS.items()):
        increases, spans, reduction = data[key]
        ax.set(xlim=(0, 1), ylim=(0, 18), yticks=np.arange(0, 19, 3))
        ax.set_xticks(POINTS, LOSSES)
        ax.tick_params(axis="x", labelsize=13.5, pad=9)
        ax.tick_params(axis="y", labelsize=12.5, length=3, width=.75, pad=6)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.text(0, 1.091, title, transform=ax.transAxes, ha="left", va="center",
                color=INK, fontsize=16.5, weight="bold")
        ax.text(1, 1.091, f"Range reduction: {reduction:.2f}%", transform=ax.transAxes,
                ha="right", va="center", color=INK, fontsize=13, weight="bold")
        for side, values in enumerate(increases):
            range_marker(ax, side, values, spans[side])
        for speed, y in zip(SPEEDS[key], increases.T):
            slope(ax, key, speed, y)
    axes[0].set_ylabel("Relative increase in RMSE (%)", labelpad=12, fontsize=13.5)
    keys = [Line2D([], [], lw=LW, color=color, marker="o", ms=MS, mec="white", mew=.85)
            for color in COLORS.values()]
    marker = object()
    legend = fig.legend([*keys, marker], [s.title() for s in COLORS]+["Range (pp)"],
                        handler_map={marker: RangeKey()}, ncol=4, loc="center",
                        bbox_to_anchor=(.5, .944), columnspacing=2.2, handletextpad=.6,
                        fontsize=12.5, frameon=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [legend.get_window_extent(renderer)]
    for ax in axes:
        for text in ax.texts:
            patch = text.get_bbox_patch()
            box = (patch or text).get_window_extent(renderer)
            if any(box.overlaps(prev) for prev in boxes):
                raise ValueError(f"Overlapping label: {text.get_text()}")
            boxes.append(box)
        extent = ax.get_tightbbox(renderer)
        if not fig.bbox.contains(*extent.min) or not fig.bbox.contains(*extent.max):
            raise ValueError("Panel extends beyond canvas")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure10")
    out = parser.parse_args().out
    data = {name: measurements(name) for name in PANELS}
    with plt.rc_context({**STYLE, "axes.edgecolor": LINE, "axes.labelcolor": INK,
                         "xtick.color": LINE, "ytick.color": LINE, "text.color": INK,
                         "svg.hashsalt": STEM}):
        fig = draw(data)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
