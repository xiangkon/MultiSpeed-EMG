"""Compare the speed-wise RMSE increases of three 5k baselines under MSE and CSEB."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np

from plot_fig10_CSEB_RMSE_tradeoff import (
    COLORS, DASH, GRID, INK, LINE, LOSSES, LW, MS, POINTS, ROOT, RangeKey, STYLE,
)
from src.baseline_cseb_statistics import SPEEDS, measurements


RUN = ROOT/"outputs/baseline_cseb_5k/cseb_v1_20261230"
PNG = ROOT/"docs/report/figures/baseline_cseb_rmse_increase.png"
DATASETS = {"ultra": "ULTra", "bham": "BHaM"}
MODELS = {"cnn_lstm": "CNN-LSTM", "cnn": "CNN", "mlp": "MLP"}
SPEED_NAMES = {"slow": "Slow", "normal": "Normal", "fast": "Fast"}
THEME = {**STYLE, "axes.edgecolor": LINE, "axes.labelcolor": INK,
         "xtick.color": LINE, "ytick.color": LINE, "text.color": INK}


def label_levels(values, gap):
    """Separate close labels symmetrically, keeping endpoints at their exact RMSE ratios."""
    order = np.argsort(values)
    levels = values.copy()
    for i, j in zip(order, order[1:]):
        levels[j] = max(levels[j], levels[i] + gap)
    # Center each set of touching labels on the corresponding data.
    for group in np.split(order, np.flatnonzero(np.diff(levels[order]) > gap + 1e-8) + 1):
        levels[group] -= (levels[group] - values[group]).mean()
    return levels


def guide(ax, start, end, level, labels, **style):
    """Break horizontal guides at label boundaries in the final plot coordinates."""
    left, right = sorted((start, end))
    for box in labels:
        if not (box.ymin <= level <= box.ymax) or box.xmax <= left or box.xmin >= right:
            continue
        if left < box.xmin:
            ax.plot([left, box.xmin], [level, level], **style)
        left = box.xmax
    if left < right:
        ax.plot([left, right], [level, level], **style)


def annotate_side(ax, side, speeds, values, span, unit):
    sign = 2*side - 1
    x, arrow = POINTS[side], (.083, .917)[side]
    low, high = min(values), max(values)
    for level in (low, high):
        ax.plot([arrow-.016, arrow+.016], [level, level], color=LINE, lw=1.2, zorder=3)
    if span > 10*unit:
        ax.add_patch(FancyArrowPatch((arrow, low), (arrow, high), arrowstyle="<|-|>",
                     mutation_scale=11, lw=1.2, color=LINE, shrinkA=0, shrinkB=0, zorder=3))
    else:
        ax.plot([arrow, arrow], [low, high], lw=1.2, color=LINE, zorder=3)
    ax.text(arrow, high + 5*unit, f"{span:.2f} pp", ha="center", va="bottom",
            color=INK, fontsize=11.7, weight="bold", zorder=5)
    levels = label_levels(values, 17*unit)
    for i, (speed, value, label) in enumerate(zip(speeds, values, levels)):
        color = COLORS[speed]
        near = min(abs(value - np.delete(values, i))) < 8*unit
        ax.plot(x, value, "o", color=color, ms=4.8 if near else MS,
                mec="white", mew=.7, zorder=5)
        shifted = abs(label-value) > .1*unit
        offset = .061 if shifted else .03
        if shifted:
            ax.plot([x+sign*.009, x+sign*.045, x+sign*.053], [value, label, label],
                    lw=1, color=color, zorder=4)
        ax.text(x+sign*offset, label, f"{value:.2f}%", color=color,
                ha="left" if side else "right", va="center", weight="bold",
                fontsize=11.9, zorder=5)
    return [(arrow, x, low), (arrow, x, high)]


def draw(data):
    fig, axes = plt.subplots(3, 2, figsize=(14.08, 13.2), dpi=360)
    fig.subplots_adjust(left=.066, right=.981, bottom=.048, top=.899, wspace=.136, hspace=.45)
    for col, (name, dataset) in enumerate(DATASETS.items()):
        # Compare the three architectures on the same scale within each dataset.
        ticks = np.arange(0, 36, 5) if name == "ultra" else np.arange(0, 21, 4)
        for row, (key, model) in enumerate(MODELS.items()):
            ax = axes[row, col]
            stats = data[name][key]
            unit = np.ptp(ticks) / (ax.get_position().height * fig.get_figheight() * 72)
            if stats.increase.min() < ticks[0] or stats.increase.max() > ticks[-1]:
                raise ValueError(f"Review {name} scale before drawing new results")
            ax.set(xlim=(0, 1), ylim=(ticks[0], ticks[-1]), yticks=ticks)
            ax.set_xticks(POINTS, LOSSES)
            ax.tick_params(axis="x", labelsize=13.5, pad=8)
            ax.tick_params(axis="y", labelsize=12.5, length=3, width=.75, pad=6)
            ax.grid(False)
            if not col:
                ax.set_ylabel("Relative increase in RMSE (%)", labelpad=10, fontsize=13)
            letter = chr(ord("a") + 2*row + col)
            ax.text(0, 1.105, f"({letter})  {dataset}  ·  {model}", transform=ax.transAxes,
                    ha="left", va="center", color=INK, fontsize=15.2, weight="bold")
            change = "reduction" if stats.reduction >= 0 else "increase"
            ax.text(1, 1.105, f"Range {change}  {abs(stats.reduction):.2f}%",
                    transform=ax.transAxes, ha="right", va="center", color=INK,
                    fontsize=12.5, weight="bold")
            for speed, y in zip(SPEEDS[name], stats.increase.T, strict=True):
                ax.plot(POINTS, y, lw=LW, color=COLORS[speed], zorder=3)
            guides = []
            for i, values in enumerate(stats.increase):
                guides.extend(annotate_side(ax, i, SPEEDS[name], values, stats.ranges[i], unit))
            renderer = fig.canvas.get_renderer()
            labels = sorted((t.get_window_extent(renderer).padded(fig.dpi * 2 / 72)
                             .transformed(ax.transData.inverted()) for t in ax.texts),
                            key=lambda box: box.xmin)
            for y in ticks[1:]:
                guide(ax, 0, 1, y, labels, color=GRID, lw=.7, zorder=1)
            for start, end, y in guides:
                guide(ax, start, end, y, labels, color=LINE, lw=.95, ls=DASH, zorder=2)
    handles = [Line2D([], [], lw=LW, color=COLORS[v], marker="o", ms=MS, mec="white", mew=.85)
               for v in SPEED_NAMES]
    marker = object()
    legend = fig.legend([*handles, marker], [*SPEED_NAMES.values(), "Range (pp)"],
                        handler_map={marker: RangeKey()}, ncol=4, loc="center",
                        bbox_to_anchor=(.5, .974), columnspacing=2.3, handletextpad=.6,
                        fontsize=13.5, frameon=False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [legend.get_window_extent(renderer)]
    for ax in axes.flat:
        for text in ax.texts:
            box = (text.get_bbox_patch() or text).get_window_extent(renderer)
            if any(box.overlaps(other) for other in boxes):
                raise ValueError(f"Overlapping label {text.get_text()}")
            boxes.append(box)
        extent = ax.get_tightbbox(renderer)
        if not fig.bbox.contains(*extent.min) or not fig.bbox.contains(*extent.max):
            raise ValueError("Panel extends beyond canvas")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=PNG)
    args = parser.parse_args()
    data = {name: measurements(args.run, name) for name in DATASETS}
    for name, models in data.items():
        for key, stats in models.items():
            for i, speed in enumerate(SPEEDS[name]):
                a, b = stats.increase[:, i]
                print(f"{name} {key} {speed} {stats.single[i]:.5f} {stats.mixed[0,i]:.5f} "
                      f"{stats.mixed[1,i]:.5f} {a:.2f}% {b:.2f}% {b-a:+.2f} pp")
            print(f"Ranges (pp) {stats.ranges[0]:.2f} {stats.ranges[1]:.2f}  "
                  f"reduction {stats.reduction:.2f}%")
    with plt.rc_context(THEME):
        fig = draw(data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=360, format="png")
        plt.close(fig)


if __name__ == "__main__":
    main()
