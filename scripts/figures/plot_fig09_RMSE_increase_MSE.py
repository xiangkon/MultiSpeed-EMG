"""Figure 9. GTCA-Net A5 vs same-speed test RMSE, 5,000-step protocol."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import STYLE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gtca_baseline_statistics import BHAM, SPEEDS, matrices

STEM = "Fig09_RMSE_increase_MSE"
# The project loader uses this companion run to verify paired BHaM test samples.
# GTCA mixed scores come from the A5 rows of l13_5k_v1_20261226.
RUN = BHAM / "bham_direct_baselines_5k_v1_20261228"
PANELS = {
    "ultra": ("(a)  ULTra", (.123, .370, .617)),
    "bham": ("(b)  BHaM", (.180, .550)),
}
COLORS = {"slow": "#206AAA", "normal": "#248573", "fast": "#CC6019"}
INK, LINE, GRID = "#182F47", "#496076", "#D8E1EA"
WIDTH, RANGE_X = .154, .855
SIZE = (12.8, 4.85)


def increases(dataset):
    # matrices checks the cohort, record pairs and evaluation scope, then
    # averages seeds 0..4 within each subject and speed before returning.
    people, results = matrices(dataset, RUN)
    single, mixed = (block[:, :, 0].mean(axis=0) for block in results["A5"])
    change = 100 * (mixed - single) / single
    for speed, ref, current, pct in zip(SPEEDS[dataset], single, mixed, change):
        print(f"{dataset} n={len(people)} {speed}: single={ref:.10f}, "
              f"mixed={current:.10f}, increase={pct:.10f}%")
    print(f"{dataset} range={np.ptp(change):.10f} pp")
    return change


def draw(values):
    fig, axes = plt.subplots(1, 2, figsize=SIZE, dpi=150)
    fig.subplots_adjust(left=.081, right=.974, bottom=.139, top=.863, wspace=.152)
    bars, labels = [], []
    for ax, (key, (title, x)) in zip(axes, PANELS.items()):
        y = values[key]
        speeds = SPEEDS[key]
        ax.set_title(title, loc="left", fontsize=16.5, weight="bold", color=INK, pad=14)
        ax.set(xlim=(0, 1), ylim=(0, 20), yticks=np.arange(0, 21, 5))
        ax.set_xticks(x, [v.title() for v in speeds])
        ax.tick_params(axis="x", labelsize=13.5, pad=7)
        ax.tick_params(axis="y", labelsize=12.5, length=3, width=.75, pad=6)
        ax.grid(axis="y", color=GRID, lw=.7)
        bars.extend(ax.bar(x, y, width=WIDTH, color=[COLORS[v] for v in speeds], zorder=3))
        for center, pct in zip(x, y):
            labels.append(ax.text(center, pct+.35, f"{pct:.2f}%", fontsize=13,
                                  weight="bold", ha="center", va="bottom", color=INK))
        low, high = np.argmin(y), np.argmax(y)
        for idx in (low, high):
            ax.plot([x[idx]+WIDTH/2+.006, RANGE_X+.04], [y[idx]]*2,
                    color=LINE, lw=1.1, ls=(0, (4, 3)), zorder=4)
        ax.annotate("", (RANGE_X, y[high]), (RANGE_X, y[low]),
                    arrowprops=dict(arrowstyle="<|-|>", mutation_scale=14,
                                    color=INK, lw=1.45, shrinkA=.5, shrinkB=.5))
        labels.append(ax.text(RANGE_X, (y[low]+y[high])/2, f"Range\n{np.ptp(y):.2f} pp",
                              ha="center", va="center", linespacing=1.03, color=INK,
                              fontsize=12.5, weight="bold", zorder=6,
                              bbox=dict(fc="white", ec="none", pad=2)))
    axes[0].set_ylabel("Relative increase in RMSE (%)", labelpad=12, fontsize=13.5)
    fig.canvas.draw()
    widths = [bar.get_window_extent().width for bar in bars]
    np.testing.assert_allclose(widths, widths[0])
    boxes = [t.get_window_extent() for t in labels]
    for i, box in enumerate(boxes):
        if any(box.overlaps(other) for other in boxes[:i]):
            raise ValueError("Overlapping data labels")
    for ax in axes:
        box = ax.get_tightbbox(fig.canvas.get_renderer())
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError("Panel extends beyond the canvas")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure9")
    out = parser.parse_args().out
    values = {key: increases(key) for key in PANELS}
    with plt.rc_context({**STYLE, "axes.edgecolor": LINE, "axes.labelcolor": INK,
                         "xtick.color": LINE, "ytick.color": LINE, "svg.hashsalt": STEM}):
        fig = draw(values)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    main()
