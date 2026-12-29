"""Figure 2. Group-mean RMSE changes for the three 5,000-step baselines."""
import argparse
import csv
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

RUN = BHAM / "bham_direct_baselines_5k_v1_20261228"
STEM = Path(__file__).stem
MODELS = {
    "mlp": ("MLP", "#C5B4D6"),
    "cnn": ("CNN", "#F4C18C"),
    "cnn_lstm": ("CNN-LSTM", "#9FBFDE"),
}
PANELS = {
    "ultra": ("ULTra-MoCap", ("Slow", "Normal", "Fast"), 35),
    "bham": ("BHaM", ("60°/s", "120°/s"), 20),
}
BAR_STYLE = {
    **STYLE, "axes.edgecolor": "#718594", "grid.color": "#DFE6E9",
    "axes.titlesize": 14, "axes.labelsize": 12, "axes.labelweight": "bold",
    "xtick.labelsize": 12, "ytick.labelsize": 11, "legend.fontsize": 13,
    "xtick.major.pad": 8, "ytick.major.pad": 7, "grid.linewidth": 0.75,
}


def collect():
    rows = []
    for key, (dataset, labels, limit) in PANELS.items():
        # The report reader verifies test samples and averages five seeds per subject.
        people, values = matrices(key, RUN)
        if SPEEDS[key] != (("slow", "normal", "fast") if key == "ultra" else ("slow", "fast")):
            raise ValueError(f"Unexpected speed order for {dataset}")
        for i, speed in enumerate(labels):
            for model, (label, _) in MODELS.items():
                single, mixed = (a[:, i, 0].mean() for a in values[model])
                pct = 100 * (mixed / single - 1)
                if not 0 <= pct <= limit:
                    raise ValueError(f"Outside plot range: {dataset} {speed} {label} {pct}")
                rows.append(dict(dataset=dataset, n=len(people), speed=speed, model=label,
                                 single_rmse_rad_s=single, mixed_rmse_rad_s=mixed,
                                 relative_increase_pct=pct))
    return rows


def grid_around_labels(ax, labels):
    """Leave gaps in horizontal rules where percentages would cross them."""
    ax.grid(False)
    inverse = ax.transData.inverted()
    boxes = [t.get_window_extent().padded(3).transformed(inverse) for t in labels]
    for y in ax.get_yticks()[1:]:
        start, end = ax.get_xlim()
        for box in sorted(boxes, key=lambda b: b.x0):
            if box.y0 <= y <= box.y1:
                if start < box.x0:
                    ax.hlines(y, start, box.x0, color=BAR_STYLE["grid.color"], lw=0.75, zorder=0)
                start = max(start, box.x1)
        ax.hlines(y, start, end, color=BAR_STYLE["grid.color"], lw=0.75, zorder=0)


def draw(rows, audit):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.35), sharey=False)
    fig.subplots_adjust(left=0.069, right=0.98, bottom=0.112, top=0.785, wspace=0.13)
    annotations = []
    for ax, letter, (dataset, speeds, limit) in zip(axes, "ab", PANELS.values()):
        data = [r for r in rows if r["dataset"] == dataset]
        heights = np.array([r["relative_increase_pct"] for r in data]).reshape(len(speeds), 3)
        # Identical x spans give identical physical widths, even with fewer groups.
        centers = np.linspace(-1, 1, 3) if len(speeds) == 3 else np.array([-0.67, 0.67])
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(0, limit)
        ax.set_yticks(range(0, limit + 1, 5))
        ax.set_xticks(centers, speeds)
        ax.set_title(f"({letter}) {dataset} (n = {data[0]['n']})", pad=14)
        for j, (label, color) in enumerate(MODELS.values()):
            bars = ax.bar(centers + (j - 1) * 0.268, heights[:, j], width=0.234,
                          color=color, edgecolor="none", label=label)
            annotations.extend(ax.bar_label(bars, fmt="%.1f%%", padding=4,
                                            fontsize=10.5, color="#343F48"))
    axes[0].set_ylabel("Relative increase in RMSE (%)", labelpad=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.992), columnspacing=2.5, handlelength=1.65,
               handletextpad=0.65)
    fig.canvas.draw()
    for ax in axes:
        grid_around_labels(ax, ax.texts)
    fig.canvas.draw()
    if [len(ax.patches) for ax in axes] != [9, 6]:
        raise ValueError("Unexpected bar count")
    widths = [p.get_window_extent().width for ax in axes for p in ax.patches]
    np.testing.assert_allclose(widths, widths[0])
    np.testing.assert_allclose(axes[0].bbox.bounds[1:], axes[1].bbox.bounds[1:])
    boxes = [t.get_window_extent() for t in annotations]
    for i, box in enumerate(boxes):
        if box.y1 >= axes[0].bbox.y1 or box.count_overlaps(boxes[:i]):
            raise ValueError("Check bar label spacing")
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--audit", action="store_true",
                        help="Run nature-figure alignment checks with skill scripts on PYTHONPATH")
    args = parser.parse_args()
    rows = collect()
    with plt.rc_context(BAR_STYLE):
        fig = draw(rows, args.audit)
        (args.out / "data").mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out / f"{STEM}.png", dpi=600)
        fig.savefig(args.out / f"{STEM}.svg")
        fig.savefig(args.out / f"{STEM}.pdf")
        plt.close(fig)
    with (args.out / "data" / f"{STEM}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["dataset"], r["speed"], r["model"], f"{r['relative_increase_pct']:.2f}%")


if __name__ == "__main__":
    main()
